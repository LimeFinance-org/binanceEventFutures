"""
LimeEvent Multi-Account Web Server & Admin Panel (`https://event-live.limefinance.org`).
- Public Read-Only CORS-enabled API (`/api/accounts`, `/api/users`, `/api/state`, `/api/health`)
  consumed by both the standalone dashboard (`/`) and `https://www.limefinance.org/live`.
  Strictly ZERO secrets or credentials exposed on any public route.
- Admin Backend (`/admin` & `/admin/api/*`) protected by the EXACT same Google Authenticator TOTP
  secret (`ADMIN_TOTP_SECRET`), 12-hour HMAC cookie (`admin_token`), and 8-per-IP / 30-global
  15-minute login rate limiter as `https://www.limefinance.org/live/admin`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from hub_crypto import (
    load_admin_totp_secret,
    make_admin_token,
    totp_verify,
    verify_admin_token,
)
from hub_store import HubStore, compute_event_drawdown_from_pnls, compute_event_sizing

BASE_DIR = Path(os.environ.get("LIME_HUB_DIR", Path(__file__).resolve().parent))
DB_PATH = BASE_DIR / "data" / "hub.db"
AVATAR_DIR = BASE_DIR / "data" / "avatars"
STATIC_DIR = BASE_DIR / "static"
PUBLIC_API_ORIGIN = os.environ.get("LIME_HUB_PUBLIC_ORIGIN", "https://event-live.limefinance.org").rstrip("/")
ENGINE_CFG_PATH = BASE_DIR / "engine_config.json"
ADMIN_AUTH_ENV = BASE_DIR / "admin_auth.env"
GATEWAY_URL = f"http://127.0.0.1:{int(os.environ.get('LIME_HUB_GATEWAY_PORT', '8788'))}"
HOST = os.environ.get("LIME_HUB_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("LIME_HUB_WEB_PORT", "8787"))

ADMIN_LOGIN_WINDOW_SEC = 900
ADMIN_LOGIN_PER_IP_LIMIT = 8
ADMIN_LOGIN_GLOBAL_LIMIT = 30

ALLOWED_CORS_ORIGINS = {
    "https://www.limefinance.org",
    "https://limefinance.org",
    "https://event-live.limefinance.org",
    "https://event.limefinance.org",
}


def utc8_today_start(now_sec: int) -> int:
    tz_offset = 8 * 3600
    return ((now_sec + tz_offset) // 86400) * 86400 - tz_offset


BOT_SOURCES = ("bot_v7", "bot_1s", "bot")

DEFAULT_ENGINE_CFG: dict[str, Any] = {
    "global_trading_enabled": True,
    "v7_engine_enabled": True,
    "v7_horizons": [10, 30],
    "v8_meta_mode": "meta_blend_epi_s15",
    "v8_meta_blend_alpha": 0.50,
    "v8_live_prem_parity_fix": True,
    "v7_adaptive_daily": 50,
    "v7_adaptive_daily_30m": 20,
    "v7_adaptive_window_hours": 48,
    "v7_threshold": 0.590,
    "v7_min_threshold": 0.590,
    "v7_min_threshold_30m": 0.580,
    "v7_max_slots_60m": 1,
    "v7_max_slots_30m": 1,
    "v7_reserve_slots_for_1s": 1,
    "v7_cross_horizon_cooldown_sec": 900,
    "v7_cross_horizon_blocks_10m": False,
    "v7_shadow_veto_thr": -0.15,
    "v7_max_same_dir_lead_bps": 6.0,
    "micro_account_max_open_1_below_usdt": 0.0,
    "cross_engine_opp_mutex_enabled": True,
    "cross_engine_opp_mutex_min_rem_sec": 180,
    "shadow_1s_engine_enabled": False,
    "shadow_1s_mark_fallback_enabled": False,
    "shadow_1s_tracker_version": "v23",
    "shadow_1s_threshold": 1.20,
    "shadow_1s_min_lead_bps": 12.0,
    "shadow_1s_cooldown_override_sec": 120,
    "shadow_1s_max_ws_jitter_ms": 450,
    "shadow_1s_horizon_m": 10,
    "shadow_1s_sniper_enabled": True,
    "shadow_1s_sniper_fire_ms": 840,
    "shadow_1s_sniper_max_bbo_age_ms": 250,
    "shadow_1s_sniper_accounts": [],
    "min_const_live": 5,
    "weekend_halt_enabled": True,
    "funding_blackout_enabled": True,
    "funding_blackout_pre_sec": 15,
    "funding_blackout_post_sec": 55,
}

_LAST_GOOD_ENGINE_CFG: dict[str, Any] | None = None


def load_engine_cfg() -> dict[str, Any]:
    global _LAST_GOOD_ENGINE_CFG
    if ENGINE_CFG_PATH.exists():
        try:
            raw = json.loads(ENGINE_CFG_PATH.read_text(encoding="utf-8"))
            cfg = dict(DEFAULT_ENGINE_CFG)
            if isinstance(raw, dict):
                cfg.update(raw)
            _LAST_GOOD_ENGINE_CFG = dict(cfg)
            return cfg
        except Exception:
            if _LAST_GOOD_ENGINE_CFG is not None:
                return dict(_LAST_GOOD_ENGINE_CFG)
    return dict(DEFAULT_ENGINE_CFG)


def save_engine_cfg(cfg: dict[str, Any]) -> None:
    global _LAST_GOOD_ENGINE_CFG
    tmp = ENGINE_CFG_PATH.with_suffix(ENGINE_CFG_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp, ENGINE_CFG_PATH)
    _LAST_GOOD_ENGINE_CFG = dict(cfg)


def compute_stats(rows: list[dict[str, Any]], initial_balance: float = 0.0) -> tuple[dict[str, Any], dict[int, dict[str, float]]]:
    """Compute account statistics. Manual (`source == 'account'`) orders are excluded from win-rate, streak, realized PnL, ROI, drawdown, and equity metrics."""
    wins = losses = ties = 0
    pnl_sum = 0.0
    stake_sum = 0.0
    btc_n = btc_w = eth_n = eth_w = 0
    long_n = long_w = short_n = short_w = 0
    v7_n = v7_w = s1_n = s1_w = man_n = man_w = 0
    man_pnl = 0.0
    cur_streak = 0
    cur_streak_type = ""
    max_win_streak = 0
    max_loss_streak = 0
    peak = 0.0
    max_dd = 0.0
    running = 0.0

    chrono = list(reversed(rows))
    equity: list[dict[str, Any]] = []
    cum_by_id: dict[int, dict[str, float]] = {}

    for i, r in enumerate(chrono):
        res = str(r.get("result") or "").upper()
        p = float(r.get("pnl") or 0.0)
        st = float(r.get("order_amount") or 5.0)
        is_win = res == "ITM"
        is_tie = res == "TIE"
        src = str(r.get("source") or "account")
        is_bot = src in BOT_SOURCES
        sym = str(r.get("symbol") or "").upper()
        direction = str(r.get("direction") or "").upper()

        if src == "bot_v7":
            v7_n += 1
            if is_win:
                v7_w += 1
        elif src in ("bot_1s", "bot"):
            s1_n += 1
            if is_win:
                s1_w += 1
        else:
            man_n += 1
            man_pnl += p
            if is_win:
                man_w += 1

        if is_bot:
            if is_win:
                wins += 1
            elif is_tie:
                ties += 1
            else:
                losses += 1

            pnl_sum += p
            stake_sum += st
            running += p
            if running > peak:
                peak = running
            if peak - running > max_dd:
                max_dd = peak - running

            if sym == "BTCUSDT":
                btc_n += 1
                if is_win:
                    btc_w += 1
            elif sym == "ETHUSDT":
                eth_n += 1
                if is_win:
                    eth_w += 1

            if direction == "LONG":
                long_n += 1
                if is_win:
                    long_w += 1
            else:
                short_n += 1
                if is_win:
                    short_w += 1

            if not is_tie:
                st_type = "WIN" if is_win else "LOSS"
                if st_type == cur_streak_type:
                    cur_streak += 1
                else:
                    cur_streak_type = st_type
                    cur_streak = 1
                if cur_streak_type == "WIN" and cur_streak > max_win_streak:
                    max_win_streak = cur_streak
                elif cur_streak_type == "LOSS" and cur_streak > max_loss_streak:
                    max_loss_streak = cur_streak

            equity.append({
                "n": len(equity) + 1,
                "ts": int(r.get("open_ts") or 0),
                "sym": sym,
                "dir": direction,
                "res": "WIN" if is_win else ("TIE" if is_tie else "LOSS"),
                "pnl": round(p, 2),
                "cum": round(running, 2),
                "balance": round((initial_balance + running) if initial_balance > 0 else running, 2),
            })

        denom = wins + losses
        cum_roi_pct = round((running / initial_balance) * 100.0, 2) if initial_balance > 0 else (round((running / stake_sum) * 100.0, 2) if stake_sum > 0 else 0.0)
        cum_wr_pct = round((wins / denom) * 100.0, 2) if denom > 0 else 0.0
        oid = int(r.get("order_id") or r.get("id") or i)
        cum_by_id[oid] = {
            "cum_pnl": round(running, 2),
            "cum_roi_pct": cum_roi_pct,
            "cum_wr_pct": cum_wr_pct,
        }

    total = wins + losses + ties
    denom_all = wins + losses
    roi_pct = round((pnl_sum / initial_balance) * 100.0, 2) if initial_balance > 0 else (round((pnl_sum / stake_sum) * 100.0, 2) if stake_sum > 0 else 0.0)
    stats = {
        "total": total,
        "manual_count": man_n,
        "manual_pnl": round(man_pnl, 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate_pct": round((wins / denom_all) * 100.0, 2) if denom_all > 0 else 0.0,
        "pnl": round(pnl_sum, 2),
        "stake_sum": round(stake_sum, 2),
        "roi_pct": roi_pct,
        "max_dd": round(max_dd, 2),
        "btc": {"n": btc_n, "wins": btc_w, "wr": round((btc_w / btc_n) * 100.0, 2) if btc_n > 0 else 0.0},
        "eth": {"n": eth_n, "wins": eth_w, "wr": round((eth_w / eth_n) * 100.0, 2) if eth_n > 0 else 0.0},
        "long": {"n": long_n, "wins": long_w, "wr": round((long_w / long_n) * 100.0, 2) if long_n > 0 else 0.0},
        "short": {"n": short_n, "wins": short_w, "wr": round((short_w / short_n) * 100.0, 2) if short_n > 0 else 0.0},
        "by_strategy": {
            "v7": {"n": v7_n, "wins": v7_w, "wr": round((v7_w / v7_n) * 100.0, 2) if v7_n > 0 else 0.0},
            "shadow_1s": {"n": s1_n, "wins": s1_w, "wr": round((s1_w / s1_n) * 100.0, 2) if s1_n > 0 else 0.0},
            "manual": {"n": man_n, "wins": man_w, "wr": round((man_w / man_n) * 100.0, 2) if man_n > 0 else 0.0, "pnl": round(man_pnl, 2)},
        },
        "streak": {
            "type": cur_streak_type,
            "count": cur_streak,
            "max_win": max_win_streak,
            "max_loss": max_loss_streak,
        },
        "equity": equity,
    }
    return stats, cum_by_id


def strategy_label(acc: dict[str, Any], engine_cfg: dict[str, Any] | None = None) -> str:
    ecfg = load_engine_cfg() if engine_cfg is None else engine_cfg
    parts = []
    if acc.get("v7_enabled") and ecfg.get("v7_engine_enabled", True) is not False:
        parts.append("V8.3")
    if acc.get("shadow_1s_enabled") and bool(ecfg.get("shadow_1s_engine_enabled", False)):
        parts.append("1s V3")
    return " + ".join(parts) if parts else "暂停"


def compute_account_display_sizing(
    acc: dict[str, Any],
    rt: dict[str, Any],
    ong: list[dict[str, Any]],
    settled: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    ongoing_locked = sum(float(x.get("order_amount") or 0.0) for x in ong)
    equity_base = max(0.0, float(rt.get("available_usdt") or 0.0) + ongoing_locked)
    bot_settled = [x for x in settled if str(x.get("source") or "account") in BOT_SOURCES]
    chrono = sorted(
        bot_settled,
        key=lambda x: (float(x.get("expire_ts") or x.get("open_ts") or 0.0), int(x.get("order_id") or 0)),
    )
    event_dd, _, _ = compute_event_drawdown_from_pnls([float(x.get("pnl") or 0.0) for x in chrono])
    sym_limits = rt.get("symbol_limits") if isinstance(rt.get("symbol_limits"), dict) else {}
    btc_sz = compute_event_sizing(
        acc=acc, equity_base=equity_base, event_dd=event_dd,
        symbol="BTCUSDT", sym_info=sym_limits.get("BTCUSDT"),
    )
    eth_sz = compute_event_sizing(
        acc=acc, equity_base=equity_base, event_dd=event_dd,
        symbol="ETHUSDT", sym_info=sym_limits.get("ETHUSDT"),
    )
    mode = btc_sz["mode"]
    display_stake = float(btc_sz["stake"])
    info = {
        "mode": mode,
        "order_pct": float(acc.get("order_pct") if acc.get("order_pct") is not None else 3.0),
        "equity_base": round(equity_base, 2),
        "event_dd": round(event_dd, 2),
        "dd_pct": round(float(btc_sz["dd"]) * 100.0, 2),
        "dd_brake": float(btc_sz["dd_brake"]),
        "base_stake": round(float(btc_sz["raw_stake"]), 2),
        "btc_stake": float(btc_sz["stake"]),
        "eth_stake": float(eth_sz["stake"]),
        "btc_max": float(btc_sz["sym_max"]),
        "eth_max": float(eth_sz["sym_max"]),
    }
    return display_stake, info


def build_public_account_summary(
    store: HubStore,
    acc: dict[str, Any],
    *,
    return_details: bool = False,
    engine_cfg: dict[str, Any] | None = None,
) -> Any:
    aid = int(acc["id"])
    rt = store.get_kv(f"acc_state:{aid}", {}) or {}
    ong = (store.get_kv(f"acc_ongoing:{aid}", {}) or {}).get("rows") or []
    deployed_at = float(acc.get("deployed_at_ts") or 0.0)
    settled = store.get_settled_orders(aid, min_open_ts=deployed_at, limit=1000)
    init_bal = float(acc.get("initial_balance") or 0.0)
    stats, cum_by_id = compute_stats(settled, initial_balance=init_bal)
    eff_bal = float(rt.get("effective_balance_usdt") or rt.get("wallet_usdt") or 0.0)
    event_pnl = stats["pnl"]
    event_equity = round((init_bal + event_pnl) if init_bal > 0 else event_pnl, 2)
    display_stake, sizing_info = compute_account_display_sizing(acc, rt, ong, settled)
    av_hash = str(rt.get("avatar_hash") or "")
    av_file = str(rt.get("avatar_file") or "")
    avatar_url = f"{PUBLIC_API_ORIGIN}/api/avatar/{acc['slug']}?v={av_hash}" if (av_hash and av_file) else ""
    ecfg_cur = load_engine_cfg() if engine_cfg is None else engine_cfg
    raw_cfg_hs = ecfg_cur.get("v7_horizons")
    cfg_hs = [int(x) for x in (raw_cfg_hs if raw_cfg_hs is not None else [10])]
    eff_horizons = [int(h) for h in (acc.get("v7_horizons") or [10]) if int(h) in cfg_hs]
    summary = {
        "id": aid,
        "slug": acc["slug"],
        "name": acc["name"],
        "avatar_url": avatar_url,
        "binance_nickname": str(rt.get("binance_nickname") or ""),
        "enabled": bool(acc["enabled"]),
        "visible": bool(acc["visible"]),
        "initial_balance": init_bal,
        "order_amount": display_stake,
        "fixed_order_amount": float(acc["order_amount"]),
        "effective_order_amount": display_stake,
        "sizing_mode": sizing_info["mode"],
        "order_pct": sizing_info["order_pct"],
        "sizing_info": sizing_info,
        "v7_enabled": bool(acc["v7_enabled"]),
        "v7_horizons": eff_horizons,
        "shadow_1s_enabled": bool(acc["shadow_1s_enabled"]),
        "shadow_1s_unlock_balance": 0.0,
        "shadow_1s_unlocked": bool(acc["shadow_1s_enabled"]) and bool(ecfg_cur.get("shadow_1s_engine_enabled", False)),
        "strategy_label": strategy_label(acc, ecfg_cur),
        "wallet_usdt": float(rt.get("wallet_usdt") or 0.0),
        "available_usdt": float(rt.get("available_usdt") or 0.0),
        "effective_balance_usdt": eff_bal,
        "event_equity": event_equity,
        "auth_ok": bool(rt.get("auth_ok", False)),
        "last_sync_ts": int(rt.get("last_sync_ts") or 0),
        "ongoing_count": len(ong),
        "settled_count": stats["total"],
        "wins": stats["wins"],
        "losses": stats["losses"],
        "win_rate_pct": stats["win_rate_pct"],
        "pnl": event_pnl,
        "realized_pnl": event_pnl,
        "roi_pct": stats["roi_pct"],
        "deployed_at_ts": deployed_at,
    }
    if return_details:
        return summary, rt, ong, settled, stats, cum_by_id
    return summary


def build_public_state(store: HubStore, account_key: str = "") -> dict[str, Any]:
    now = int(time.time())
    market = store.get_kv("market", {}) or {}
    v7_rt = store.get_kv("v7_runtime", {}) or {}
    visible_accs = store.list_accounts(include_creds=False, only_visible=True)

    if not visible_accs:
        return {
            "ok": True,
            "server_ts": now,
            "accounts": [],
            "selected": None,
            "account": None,
            "market": market,
            "v7_runtime": v7_rt,
            "ongoing": [],
            "settled": [],
            "stats": compute_stats([], 0.0)[0],
            "today_stats": compute_stats([], 0.0)[0],
            "balance_history": [],
        }

    # Resolve selected account (default to first visible account)
    target = None
    if account_key:
        for a in visible_accs:
            if a["slug"] == account_key or a["name"] == account_key or str(a["id"]) == account_key:
                target = a
                break
    if target is None:
        target = visible_accs[0]

    aid = int(target["id"])
    deployed_at = float(target.get("deployed_at_ts") or 0.0)
    init_bal = float(target.get("initial_balance") or 0.0)
    summaries = []
    rt: dict[str, Any] = {}
    ong_all: list[dict[str, Any]] = []
    settled_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    cum_by_id: dict[int, dict[str, float]] = {}
    ecfg_cur = load_engine_cfg()
    selected_summary: dict[str, Any] | None = None
    for a in visible_accs:
        if int(a["id"]) == aid:
            s, rt, ong_all, settled_rows, stats, cum_by_id = build_public_account_summary(store, a, return_details=True, engine_cfg=ecfg_cur)
            selected_summary = s
            summaries.append(s)
        else:
            summaries.append(build_public_account_summary(store, a, engine_cfg=ecfg_cur))

    raw_ongoing = [o for o in ong_all if float(o.get("open_ts") or 0) >= deployed_at]
    today_cut = utc8_today_start(now)
    today_rows = [r for r in settled_rows if float(r.get("open_ts") or 0) >= today_cut]
    today_stats, _ = compute_stats(today_rows, initial_balance=init_bal)

    clean_settled = []
    for r in settled_rows:
        oid = int(r["order_id"])
        cum = cum_by_id.get(oid, {})
        res_u = str(r.get("result") or "").upper()
        clean_settled.append({
            "id": oid,
            "symbol": r["symbol"],
            "direction": r["direction"],
            "horizon_m": int(r["horizon_m"]),
            "order_amount": float(r["order_amount"]),
            "payout_ratio": float(r["payout_ratio"]),
            "open_ts": float(r["open_ts"]),
            "expire_ts": float(r["expire_ts"]),
            "open_price": r["open_price"],
            "close_price": r["close_price"],
            "settlement_amount": r["settlement_amount"],
            "pnl": float(r["pnl"] or 0.0),
            "result": res_u,
            "win": res_u == "ITM",
            "source": r["source"],
            "score": r["signal_score"],
            "lead_bps": r["lead_bps"],
            "cum_pnl": cum.get("cum_pnl", 0.0),
            "cum_roi_pct": cum.get("cum_roi_pct", 0.0),
            "cum_wr_pct": cum.get("cum_wr_pct", 0.0),
        })

    # Build pure bot Event Contract equity curve strictly from automated settled orders
    # since deployed_at_ts — completely isolated from manual orders, regular U-M futures PnL & transfers.
    base_b = round(init_bal, 2) if init_bal > 0 else 0.0
    history_series: list[dict[str, Any]] = []
    bot_settled_rows = [r for r in settled_rows if str(r.get("source") or "account") in BOT_SOURCES]
    if bot_settled_rows:
        chrono_settled = sorted(
            bot_settled_rows,
            key=lambda x: (float(x.get("expire_ts") or x.get("open_ts") or 0.0), int(x.get("order_id") or 0)),
        )
        first_pt_ts = int(float(chrono_settled[0].get("expire_ts") or chrono_settled[0].get("open_ts") or now))
        start_ts = int(deployed_at) if deployed_at > 0 else int(float(chrono_settled[0].get("open_ts") or first_pt_ts))
        if start_ts > first_pt_ts:
            start_ts = int(float(chrono_settled[0].get("open_ts") or first_pt_ts))
        history_series.append({
            "ts": start_ts,
            "time": datetime.fromtimestamp(start_ts + 8 * 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "balance": base_b,
            "pnl": 0.0,
            "wallet": base_b,
        })
        run_pnl = 0.0
        for r in chrono_settled:
            run_pnl += float(r.get("pnl") or 0.0)
            pt_ts = int(float(r.get("expire_ts") or r.get("open_ts") or start_ts))
            val = round(base_b + run_pnl, 2)
            pnl_r = round(run_pnl, 2)
            if history_series and history_series[-1]["ts"] == pt_ts:
                history_series[-1]["balance"] = val
                history_series[-1]["pnl"] = pnl_r
                history_series[-1]["wallet"] = val
            else:
                history_series.append({
                    "ts": pt_ts,
                    "time": datetime.fromtimestamp(pt_ts + 8 * 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "balance": val,
                    "pnl": pnl_r,
                    "wallet": val,
                })
        if history_series and now > history_series[-1]["ts"] + 60:
            last = history_series[-1]
            history_series.append({
                "ts": now,
                "time": datetime.fromtimestamp(now + 8 * 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "balance": last["balance"],
                "pnl": last["pnl"],
                "wallet": last["wallet"],
            })
    if len(history_series) > 720:
        step = (len(history_series) - 1) / 719.0
        history_series = [history_series[round(i * step)] for i in range(720)]

    if selected_summary is None:
        selected_summary = summaries[0]
    return {
        "ok": True,
        "server_ts": now,
        "accounts": summaries,
        "selected": selected_summary["slug"],
        "account": {
            **selected_summary,
            "max_open_orders": int(rt.get("max_open_orders") or target.get("max_open_orders") or 5),
            "actual_daily_loss": float(rt.get("actual_daily_loss") or 0.0),
            "max_daily_loss": float(rt.get("max_daily_loss") or target.get("max_daily_loss_usdt") or 100.0),
            "auth_msg": str(rt.get("auth_msg") or ""),
            "notes": str(target.get("notes") or ""),
        },
        "market": market,
        "v7_runtime": v7_rt,
        "ongoing": raw_ongoing,
        "settled": clean_settled,
        "stats": stats,
        "today_stats": today_stats,
        "balance_history": history_series,
    }


def make_app(store: HubStore) -> web.Application:
    def cors_headers(request: web.Request, *, public: bool = True) -> dict[str, str]:
        origin = request.headers.get("Origin", "")
        hdrs = {
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        }
        if public:
            hdrs["Access-Control-Allow-Origin"] = origin if origin in ALLOWED_CORS_ORIGINS else "*"
            hdrs["Access-Control-Allow-Methods"] = "GET, OPTIONS"
            hdrs["Access-Control-Allow-Headers"] = "Content-Type"
        return hdrs

    @web.middleware
    async def cors_middleware(request: web.Request, handler):
        if request.method == "OPTIONS" and request.path.startswith("/api/"):
            return web.Response(status=204, headers=cors_headers(request, public=True))
        resp = await handler(request)
        if request.path.startswith("/api/"):
            for k, v in cors_headers(request, public=True).items():
                if k == "Cache-Control" and request.path.startswith("/api/avatar/"):
                    continue
                resp.headers[k] = v
        return resp

    def get_totp_secret() -> str:
        return load_admin_totp_secret(ADMIN_AUTH_ENV)

    def is_admin(request: web.Request) -> bool:
        secret = get_totp_secret()
        token = request.cookies.get("admin_token", "")
        return verify_admin_token(secret, token)

    def client_ip_hash(request: web.Request) -> str:
        ip = (
            request.headers.get("CF-Connecting-IP")
            or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.remote or "unknown")
        )
        return hashlib.sha256(ip[:128].encode("utf-8")).hexdigest()

    public_cache: dict[str, tuple[float, bytes, bytes]] = {}
    PUBLIC_CACHE_TTL_SEC = 1.5

    def invalidate_public_cache() -> None:
        public_cache.clear()

    def send_cached_json(request: web.Request, cache_key: str, builder) -> web.Response:
        now_m = time.monotonic()
        entry = public_cache.get(cache_key)
        if entry is None or (now_m - entry[0]) >= PUBLIC_CACHE_TTL_SEC:
            raw = json.dumps(builder(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            gz = gzip.compress(raw, compresslevel=5) if len(raw) >= 512 else b""
            if len(public_cache) > 64:
                public_cache.clear()
            entry = (now_m, raw, gz)
            public_cache[cache_key] = entry
        _, raw, gz = entry
        ae = request.headers.get("Accept-Encoding", "")
        if gz and "gzip" in ae.lower():
            return web.Response(
                body=gz,
                content_type="application/json",
                charset="utf-8",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return web.Response(
            body=raw,
            content_type="application/json",
            charset="utf-8",
            headers={"Vary": "Accept-Encoding"},
        )

    async def notify_trader_reload() -> None:
        invalidate_public_cache()
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.post(f"{GATEWAY_URL}/internal/reload", timeout=aiohttp.ClientTimeout(total=3.0)):
                    pass
        except Exception:
            pass

    # ---- Public Routes ----

    async def handle_index(request: web.Request) -> web.Response:
        p = STATIC_DIR / "index.html"
        if not p.exists():
            return web.Response(text="Dashboard UI not installed", status=500)
        return web.Response(text=p.read_text(encoding="utf-8"), content_type="text/html", charset="utf-8", headers={"Cache-Control": "no-store"})

    async def handle_logo(request: web.Request) -> web.StreamResponse:
        p = STATIC_DIR / "logo.png"
        if p.exists():
            return web.FileResponse(p, headers={"Cache-Control": "public, max-age=86400"})
        return web.Response(status=404)

    async def handle_health(request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "ts": int(time.time()), "service": "lime-event-hub"})

    async def handle_public_accounts(request: web.Request) -> web.Response:
        def _build() -> dict[str, Any]:
            accs = store.list_accounts(include_creds=False, only_visible=True)
            ecfg_cur = load_engine_cfg()
            payload = [build_public_account_summary(store, a, engine_cfg=ecfg_cur) for a in accs]
            return {"ok": True, "server_ts": int(time.time()), "accounts": payload, "users": payload}
        return send_cached_json(request, "accounts", _build)

    avatar_mem_cache: dict[str, tuple[bytes, str, str]] = {}

    async def handle_public_avatar(request: web.Request) -> web.StreamResponse:
        slug = (request.match_info.get("slug") or "").strip()
        if not slug:
            return web.Response(status=404)
        accs = store.list_accounts(include_creds=False)
        target = next((a for a in accs if a["slug"] == slug or str(a["id"]) == slug), None)
        if not target:
            return web.Response(status=404)
        aid = int(target["id"])
        rt = store.get_kv(f"acc_state:{aid}", {}) or {}
        av_file = str(rt.get("avatar_file") or "").strip()
        ctype = str(rt.get("avatar_content_type") or "image/jpeg")
        if not av_file or "/" in av_file or "\\" in av_file or ".." in av_file:
            return web.Response(status=404)
        cached = avatar_mem_cache.get(av_file)
        if cached is None:
            fpath = AVATAR_DIR / av_file
            if not fpath.is_file():
                return web.Response(status=404)
            raw = fpath.read_bytes()
            etag = f'W/"{hashlib.sha1(raw).hexdigest()[:16]}"'
            if len(avatar_mem_cache) > 64:
                avatar_mem_cache.clear()
            cached = (raw, ctype, etag)
            avatar_mem_cache[av_file] = cached
        raw, ctype, etag = cached
        has_v = bool(request.query.get("v"))
        cc = "public, max-age=604800, immutable" if has_v else "public, max-age=3600, stale-while-revalidate=86400"
        hdrs = {
            "Cache-Control": cc,
            "ETag": etag,
            "Access-Control-Allow-Origin": "*",
            "X-Content-Type-Options": "nosniff",
        }
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers=hdrs)
        return web.Response(body=raw, content_type=ctype, headers=hdrs)

    async def handle_public_state(request: web.Request) -> web.Response:
        acc_key = (request.query.get("account") or request.query.get("user") or "").strip()
        return send_cached_json(request, f"state:{acc_key}", lambda: build_public_state(store, acc_key))

    # ---- Admin Routes (Same TOTP secret & login flow as Live /admin) ----

    async def handle_admin_page(request: web.Request) -> web.Response:
        p = STATIC_DIR / "admin.html"
        if not p.exists():
            return web.Response(text="Admin UI not installed", status=500)
        return web.Response(text=p.read_text(encoding="utf-8"), content_type="text/html", charset="utf-8", headers={"Cache-Control": "no-store"})

    async def handle_admin_login(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "请求格式错误"}, status=400)
        ip_cnt = store.increment_rate_limit("ip:" + client_ip_hash(request), ADMIN_LOGIN_WINDOW_SEC)
        gl_cnt = store.increment_rate_limit("global:login", ADMIN_LOGIN_WINDOW_SEC)
        if ip_cnt > ADMIN_LOGIN_PER_IP_LIMIT:
            return web.json_response({"ok": False, "error": "验证码尝试次数过多，请 15 分钟后再试"}, status=429)
        if gl_cnt > ADMIN_LOGIN_GLOBAL_LIMIT:
            return web.json_response({"ok": False, "error": "后台登录尝试过多，已暂停 15 分钟，请稍后再试"}, status=429)
        secret = get_totp_secret()
        code = str(body.get("code") or "").strip()
        if not secret or not totp_verify(secret, code):
            return web.json_response({"ok": False, "error": "验证码错误"}, status=401)
        token = make_admin_token(secret)
        resp = web.json_response({"ok": True})
        resp.set_cookie(
            "admin_token",
            token,
            max_age=604800,
            path="/",
            httponly=True,
            samesite="Lax",
            secure=(request.headers.get("X-Forwarded-Proto") == "https" or request.scheme == "https"),
        )
        return resp

    async def handle_admin_logout(request: web.Request) -> web.Response:
        resp = web.json_response({"ok": True})
        resp.del_cookie("admin_token", path="/")
        return resp

    async def handle_admin_list_accounts(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        accs = store.list_accounts(include_creds=True)
        ecfg_cur = load_engine_cfg()
        enriched = []
        for a in accs:
            aid = int(a["id"])
            rt = store.get_kv(f"acc_state:{aid}", {}) or {}
            ong = (store.get_kv(f"acc_ongoing:{aid}", {}) or {}).get("rows") or []
            settled = store.get_settled_orders(aid, min_open_ts=float(a.get("deployed_at_ts") or 0.0), limit=1000)
            stats, _ = compute_stats(settled, initial_balance=float(a.get("initial_balance") or 0.0))
            display_stake, sizing_info = compute_account_display_sizing(a, rt, ong, settled)
            av_hash = str(rt.get("avatar_hash") or "")
            av_file = str(rt.get("avatar_file") or "")
            enriched.append({
                **a,
                "runtime": {
                    "auth_ok": bool(rt.get("auth_ok", False)),
                    "auth_msg": str(rt.get("auth_msg") or ""),
                    "avatar_url": f"{PUBLIC_API_ORIGIN}/api/avatar/{a['slug']}?v={av_hash}" if (av_hash and av_file) else "",
                    "binance_nickname": str(rt.get("binance_nickname") or ""),
                    "wallet_usdt": float(rt.get("wallet_usdt") or 0.0),
                    "available_usdt": float(rt.get("available_usdt") or 0.0),
                    "effective_balance_usdt": float(rt.get("effective_balance_usdt") or 0.0),
                    "effective_order_amount": display_stake,
                    "sizing_info": sizing_info,
                    "shadow_1s_unlocked": bool(a["shadow_1s_enabled"]) and bool(ecfg_cur.get("shadow_1s_engine_enabled", False)),
                    "ongoing_count": len(ong),
                    "last_sync_ts": int(rt.get("last_sync_ts") or 0),
                },
                "stats": {
                    "total": stats["total"],
                    "wins": stats["wins"],
                    "losses": stats["losses"],
                    "win_rate_pct": stats["win_rate_pct"],
                    "pnl": stats["pnl"],
                },
            })
        return web.json_response({
            "ok": True,
            "accounts": enriched,
            "engine_config": ecfg_cur,
            "market": store.get_kv("market", {}) or {},
            "v7_runtime": store.get_kv("v7_runtime", {}) or {},
            "recent_signals": store.get_recent_signals(limit=30),
        })

    async def handle_admin_upsert_account(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            acc = store.upsert_account(body)
            await notify_trader_reload()
            return web.json_response({"ok": True, "account": acc})
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    async def handle_admin_toggle_account(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            key = body.get("id") or body.get("slug") or body.get("name")
            field = str(body.get("field") or "enabled")
            val = body.get("value")
            acc = store.toggle_account_field(key, field, value=val if val is not None else None)
            await notify_trader_reload()
            return web.json_response({"ok": True, "account": acc})
        except (ValueError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def handle_admin_reorder(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            store.reorder_accounts(int(body["from"]), int(body["to"]))
            await notify_trader_reload()
            return web.json_response({"ok": True})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def handle_admin_delete(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            key = body.get("id") or body.get("slug") or body.get("name")
            ok = store.delete_account(key)
            await notify_trader_reload()
            return web.json_response({"ok": ok})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def handle_admin_reset_start(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            key = body.get("id") or body.get("slug") or body.get("name")
            acc = store.reset_account_start(key)
            await notify_trader_reload()
            return web.json_response({"ok": True, "account": acc})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def handle_admin_test_creds(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            async with aiohttp.ClientSession() as sess:
                async with sess.post(f"{GATEWAY_URL}/internal/test-creds", json=body, timeout=aiohttp.ClientTimeout(total=12.0)) as r:
                    data = await r.json()
                    return web.json_response(data, status=r.status)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

    async def handle_admin_engine_config(request: web.Request) -> web.Response:
        if not is_admin(request):
            return web.json_response({"error": "未登录"}, status=401)
        try:
            body = await request.json()
            cfg = load_engine_cfg()
            for k in ("global_trading_enabled", "v7_engine_enabled", "v8_live_prem_parity_fix", "v7_cross_horizon_blocks_10m", "shadow_1s_engine_enabled", "shadow_1s_sniper_enabled", "shadow_1s_mark_fallback_enabled", "cross_engine_opp_mutex_enabled", "weekend_halt_enabled", "funding_blackout_enabled"):
                if k in body and body[k] is not None:
                    cfg[k] = bool(body[k])
            for k in ("v7_adaptive_daily", "v7_adaptive_daily_30m", "v7_adaptive_window_hours", "v7_cross_horizon_cooldown_sec", "v7_reserve_slots_for_1s", "cross_engine_opp_mutex_min_rem_sec", "shadow_1s_horizon_m", "shadow_1s_sniper_fire_ms", "shadow_1s_sniper_max_bbo_age_ms", "shadow_1s_cooldown_override_sec", "min_const_live", "shadow_1s_max_ws_jitter_ms", "v7_max_slots_60m", "v7_max_slots_30m", "funding_blackout_pre_sec", "funding_blackout_post_sec"):
                if k in body and body[k] is not None:
                    v_int = int(body[k])
                    if k in ("cross_engine_opp_mutex_min_rem_sec", "funding_blackout_pre_sec", "funding_blackout_post_sec"):
                        v_int = max(0, v_int)
                    elif k in ("v7_adaptive_daily", "v7_adaptive_daily_30m"):
                        v_int = max(1, v_int)
                    cfg[k] = v_int
            for k in ("v7_threshold", "v7_min_threshold", "v7_min_threshold_30m", "v8_meta_blend_alpha", "shadow_1s_threshold", "shadow_1s_min_lead_bps", "shadow_1s_liq_veto_usd", "shadow_1s_w_perp", "shadow_1s_c_chase", "shadow_1s_c_perp_ex", "shadow_1s_vol_exp_pow", "shadow_1s_max_mom10_bps", "shadow_1s_max_mom60_bps", "shadow_1s_min_bin_ratio", "v7_shadow_veto_thr", "v7_max_same_dir_lead_bps", "micro_account_max_open_1_below_usdt"):
                if k in body and body[k] is not None:
                    v_flt = float(body[k])
                    if k in ("v7_max_same_dir_lead_bps", "micro_account_max_open_1_below_usdt"):
                        v_flt = max(0.0, v_flt)
                    elif k in ("v7_threshold", "v7_min_threshold", "v7_min_threshold_30m"):
                        v_flt = min(0.95, max(0.50, v_flt))
                    cfg[k] = v_flt
            if "v8_meta_mode" in body and body["v8_meta_mode"] is not None:
                cfg["v8_meta_mode"] = str(body["v8_meta_mode"]).strip()
            if "shadow_1s_tracker_version" in body and body["shadow_1s_tracker_version"] is not None:
                cfg["shadow_1s_tracker_version"] = str(body["shadow_1s_tracker_version"]).strip()
            if "v7_horizons" in body and isinstance(body["v7_horizons"], list):
                valid_hs = sorted({int(x) for x in body["v7_horizons"] if int(x) in (10, 30, 60)})
                cfg["v7_horizons"] = valid_hs
            if "shadow_1s_sniper_accounts" in body and isinstance(body["shadow_1s_sniper_accounts"], list):
                cfg["shadow_1s_sniper_accounts"] = [str(x).strip() for x in body["shadow_1s_sniper_accounts"] if str(x).strip()]
            save_engine_cfg(cfg)
            await notify_trader_reload()
            return web.json_response({"ok": True, "engine_config": cfg})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app = web.Application(middlewares=[cors_middleware])
    app.router.add_get("/", handle_index)
    app.router.add_get("/logo.png", handle_logo)
    app.router.add_get("/favicon.ico", handle_logo)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/accounts", handle_public_accounts)
    app.router.add_get("/api/users", handle_public_accounts)
    app.router.add_get("/api/state", handle_public_state)
    app.router.add_get("/api/avatar/{slug}", handle_public_avatar)

    app.router.add_get("/admin", handle_admin_page)
    app.router.add_get("/admin/", handle_admin_page)
    app.router.add_post("/admin/api/login", handle_admin_login)
    app.router.add_post("/admin/api/logout", handle_admin_logout)
    app.router.add_get("/admin/api/accounts", handle_admin_list_accounts)
    app.router.add_post("/admin/api/accounts", handle_admin_upsert_account)
    app.router.add_post("/admin/api/accounts/toggle", handle_admin_toggle_account)
    app.router.add_post("/admin/api/accounts/reorder", handle_admin_reorder)
    app.router.add_post("/admin/api/accounts/delete", handle_admin_delete)
    app.router.add_post("/admin/api/accounts/reset-start", handle_admin_reset_start)
    app.router.add_post("/admin/api/test-creds", handle_admin_test_creds)
    app.router.add_post("/admin/api/engine-config", handle_admin_engine_config)
    return app


def main() -> None:
    store = HubStore(DB_PATH)
    app = make_app(store)
    print(f"LimeEvent Multi-Account Web & Admin listening on http://{HOST}:{PORT}", flush=True)
    web.run_app(app, host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
