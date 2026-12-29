"""
LimeEvent Multi-Account Zero-Delay Parallel Execution Hub & Shared 1s Shadow Engine.

Architecture:
  - Single shared 8-constituent + @markPrice@1s WebSocket feed (`feeds_1s.py`) running 24/7.
  - Continuous 1s Shadow-Index physics signal detector (`bot_1s`) in-process.
  - Loopback zero-delay signal gateway (`http://127.0.0.1:8788/internal/signal`) receiving
    signals from the shared V7 6-Family engine (`hub_v7_engine.py`).
  - Multi-Account Runtime Pool (`AccountRuntime` per configured account in `hub.db`):
      * Hot-reloaded instantaneously via `/internal/reload` whenever the Admin panel changes
        credentials, switches, stake, or strategy selections — zero service restart needed.
      * Every account keeps warm keep-alive TLS connections to www.binance.com (~22ms RTT).
      * When ANY signal fires (V7 or 1s Shadow), ALL eligible accounts execute concurrently via
        `asyncio.gather(*tasks, return_exceptions=True)` on the exact same event-loop tick —
        strictly ZERO sequential delay between accounts!
      * Each account has completely independent risk limits, cooldown timers, balance checks,
        and 5-order cap.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import html as html_lib
import json
import os
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np

from binance_event_client import AuthExpiredError, BinanceApiError, BinanceEventClient
from feeds_1s import (
    DynamicV2AssetTracker,
    DynamicV22AssetTracker,
    DynamicV23AssetTracker,
    OnlineAssetTracker,
    QuietMicroV3Tracker,
    Shadow1sFeedState,
    V3MicroFeedState,
    load_v3_warmup_jsonl,
    load_warmup_jsonl,
    poll_mexc_bbo,
    poll_v3_l2_regime,
    save_v3_warmup_jsonl,
    save_warmup_jsonl,
    utc_str,
    ws_binance_futures_mark,
    ws_binance_spot,
    ws_binance_v3_micro,
    ws_bitget,
    ws_bybit,
    ws_bybit_v3_micro,
    ws_coinbase,
    ws_gate_v3_perp_trades,
    ws_gateio,
    ws_kucoin,
    ws_okx,
    ws_okx_v3_perp_trades,
)
from hub_crypto import normalize_credentials
from hub_store import HubStore, compute_event_sizing

BASE_DIR = Path(os.environ.get("LIME_HUB_DIR", Path(__file__).resolve().parent))
DATA_DIR = BASE_DIR / "data"
LOG_DIR = DATA_DIR / "logs"
AVATAR_DIR = DATA_DIR / "avatars"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
AVATAR_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "hub.db"
WARMUP_PATH = DATA_DIR / "warmup_1s.jsonl"
WARMUP_V3_PATH = DATA_DIR / "warmup_1s_v3.jsonl.gz"
ENGINE_CFG_PATH = BASE_DIR / "engine_config.json"
TG_ALERT_ENV_PATH = BASE_DIR / "telegram_alert.env"
GATEWAY_HOST = "127.0.0.1"
GATEWAY_PORT = int(os.environ.get("LIME_HUB_GATEWAY_PORT", "8788"))
TZ_CN = timezone(timedelta(hours=8))


def cn_str(ts: float | None = None) -> str:
    t = time.time() if ts is None else float(ts)
    return datetime.fromtimestamp(t, tz=TZ_CN).strftime("%Y-%m-%d %H:%M:%S")


def load_telegram_alert_cfg() -> tuple[str, str, int]:
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_ALERT_CHAT_ID", "").strip()
    remind_sec = int(os.environ.get("TG_ALERT_REMIND_SEC", "1800") or "1800")
    if TG_ALERT_ENV_PATH.exists():
        try:
            for raw in TG_ALERT_ENV_PATH.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k == "TG_BOT_TOKEN" and v:
                    token = v
                elif k == "TG_ALERT_CHAT_ID" and v:
                    chat_id = v
                elif k == "TG_ALERT_REMIND_SEC" and v:
                    try:
                        remind_sec = max(60, int(v))
                    except Exception:
                        pass
        except Exception:
            pass
    return token, chat_id, remind_sec


def load_telegram_order_cfg() -> tuple[str, str, int | None]:
    token = os.environ.get("TG_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_ORDER_CHAT_ID", "").strip()
    thread_raw = os.environ.get("TG_ORDER_THREAD_ID", "").strip()
    if TG_ALERT_ENV_PATH.exists():
        try:
            for raw in TG_ALERT_ENV_PATH.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k == "TG_BOT_TOKEN" and v:
                    token = v
                elif k == "TG_ORDER_CHAT_ID" and v:
                    chat_id = v
                elif k == "TG_ORDER_THREAD_ID" and v:
                    thread_raw = v
        except Exception:
            pass
    thread_id = int(thread_raw) if thread_raw and thread_raw.lstrip("-").isdigit() else None
    return token, chat_id, thread_id


async def send_telegram_order_html(session: aiohttp.ClientSession, html_text: str) -> bool:
    token, chat_id, thread_id = load_telegram_order_cfg()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if thread_id is not None:
        payload["message_thread_id"] = thread_id
    for attempt in range(2):
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10.0)) as resp:
                if resp.status == 200:
                    print(f"[{utc_str(time.time())}] [TG ORDER] Pushed to chat={chat_id} thread={thread_id}", flush=True)
                    return True
                body = await resp.text()
                print(f"[{utc_str(time.time())}] [TG ORDER WARN] try={attempt+1} HTTP {resp.status}: {body[:160]}", flush=True)
        except Exception as exc:
            print(f"[{utc_str(time.time())}] [TG ORDER ERR] try={attempt+1} {exc}", flush=True)
        if attempt == 0:
            await asyncio.sleep(1.0)
    return False


async def send_telegram_alert(session: aiohttp.ClientSession, text: str) -> bool:
    token, chat_id, _ = load_telegram_alert_cfg()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10.0)) as resp:
            if resp.status == 200:
                print(f"[{utc_str(time.time())}] [TG ALERT] Sent to chat_id={chat_id}", flush=True)
                return True
            body = await resp.text()
            print(f"[{utc_str(time.time())}] [TG ALERT WARN] HTTP {resp.status}: {body[:160]}", flush=True)
            return False
    except Exception as exc:
        print(f"[{utc_str(time.time())}] [TG ALERT ERR] {exc}", flush=True)
        return False

HORIZON_MAP = {
    10: "TEN_MINUTE",
    30: "THIRTY_MINUTE",
    60: "ONE_HOUR",
    1440: "ONE_DAY",
}

DEFAULT_ENGINE_CONFIG: dict[str, Any] = {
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
    # Same-direction extreme 8-venue constituent lead chasing guard for bot_v7 (<= 0 disables)
    "v7_max_same_dir_lead_bps": 6.0,
    # Optional micro-account 1-slot cap below equity threshold (0.0 disables)
    "micro_account_max_open_1_below_usdt": 0.0,
    # Cross-engine same-symbol opposite-direction mutex lock (blocks hedging across bot_v7 & bot_1s)
    "cross_engine_opp_mutex_enabled": True,
    "cross_engine_opp_mutex_min_rem_sec": 180,
    "shadow_1s_engine_enabled": False,
    "shadow_1s_mark_fallback_enabled": False,
    "shadow_1s_tracker_version": "v23",
    "shadow_1s_w_perp": 0.50,
    "shadow_1s_c_chase": 0.22,
    "shadow_1s_c_perp_ex": 0.0,
    "shadow_1s_vol_exp_pow": 0.35,
    "shadow_1s_liq_veto_usd": 50000.0,
    "shadow_1s_threshold": 1.20,
    "shadow_1s_min_lead_bps": 12.0,
    "shadow_1s_max_abs_lead_bps": 5.0,
    "shadow_1s_cooldown_override_sec": 120,
    "shadow_1s_max_ws_jitter_ms": 450,
    "shadow_1s_horizon_m": 10,
    # Pre-boundary sniper (fires at T + fire_ms using ONLY <=now arrived BBO):
    "shadow_1s_sniper_enabled": True,
    "shadow_1s_sniper_fire_ms": 840,
    "shadow_1s_sniper_max_bbo_age_ms": 250,
    # Empty list = all enabled accounts; set e.g. ["k1"] for single-account canary
    "shadow_1s_sniper_accounts": [],
    # Optional passive-telemetry filters (0.0 = DISABLED by default to avoid overfitting!)
    "shadow_1s_max_mom10_bps": 0.0,
    "shadow_1s_max_mom60_bps": 0.0,
    "shadow_1s_min_bin_ratio": 0.0,
    "min_const_live": 5,
    # Binance official schedule guards (keep signal detection 24/7, skip live order placement only):
    # 1) Weekly weekend market close effective 2026-12-26 08:00 UTC+8 (= Sat 00:00 UTC -> Mon 00:00 UTC)
    "weekend_halt_enabled": True,
    # 2) Daily 00:00 / 08:00 / 16:00 (UTC & UTC+8 identical) funding-hour order-state lag blackout
    "funding_blackout_enabled": True,
    "funding_blackout_pre_sec": 15,
    "funding_blackout_post_sec": 55,
}

# Effective timestamp of Binance weekly weekend market close: 2026-12-26 08:00:00 UTC+8 = 2026-12-26 00:00:00 UTC
WEEKEND_HALT_EFFECTIVE_TS = int(datetime(2026, 12, 26, 0, 0, 0, tzinfo=timezone.utc).timestamp())


def check_trading_schedule_blackout(
    now_ts: float,
    horizon_m: int = 0,
    cfg: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """
    Return `(block_code, detail)` when live order placement must be suppressed while signal detection keeps running:
      1. Binance weekly weekend close (Sat 08:00 UTC+8 -> Mon 08:00 UTC+8, i.e. Sat 00:00 UTC -> Mon 00:00 UTC),
         plus pre-close cutoff for contracts whose settlement crosses into Sat 08:00 UTC+8.
      2. Daily 00:00 / 08:00 / 16:00 (both UTC and UTC+8) funding-settlement delay windows (`[-pre_sec, +post_sec)`).
    Returns `("", "")` when normal live placement is permitted.
    """
    ecfg = cfg or DEFAULT_ENGINE_CONFIG
    dt_utc = datetime.fromtimestamp(now_ts, tz=timezone.utc)

    if bool(ecfg.get("weekend_halt_enabled", True)):
        # Inside Sat 00:00 UTC .. Mon 00:00 UTC (= Sat 08:00 UTC+8 .. Mon 08:00 UTC+8)
        if now_ts >= WEEKEND_HALT_EFFECTIVE_TS and dt_utc.weekday() in (5, 6):
            return "WEEKEND_HALT", "Sat08:00-Mon08:00_UTC+8_market_closed"
        # Friday UTC (= Sat 00:00..07:59 UTC+8): block orders whose expiry crosses past Sat 08:00 UTC+8 close
        if horizon_m > 0 and dt_utc.weekday() == 4:
            sat_close_ts = (dt_utc.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).timestamp()
            if sat_close_ts >= WEEKEND_HALT_EFFECTIVE_TS and (now_ts + float(horizon_m) * 60.0) > sat_close_ts:
                return "WEEKEND_CUTOFF", f"{int(horizon_m)}m_expiry_crosses_Sat08:00_UTC+8"

    if bool(ecfg.get("funding_blackout_enabled", True)):
        pre_s = max(0.0, float(ecfg.get("funding_blackout_pre_sec", 15)))
        post_s = max(0.0, float(ecfg.get("funding_blackout_post_sec", 55)))
        sec_in_8h = now_ts % 28800.0
        if sec_in_8h < post_s or sec_in_8h >= (28800.0 - pre_s):
            nearest_ts = round(now_ts / 28800.0) * 28800.0
            nearest_cn = datetime.fromtimestamp(nearest_ts, tz=TZ_CN).strftime("%H:00")
            return "FUNDING_BLACKOUT", f"{nearest_cn}_UTC+8(-{int(pre_s)}s/+{int(post_s)}s)"

    return "", ""


_LAST_GOOD_ENGINE_CFG: dict[str, Any] | None = None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_engine_config() -> dict[str, Any]:
    global _LAST_GOOD_ENGINE_CFG
    if not ENGINE_CFG_PATH.exists():
        cfg = dict(DEFAULT_ENGINE_CONFIG)
        try:
            _atomic_write_json(ENGINE_CFG_PATH, cfg)
        except Exception:
            pass
        _LAST_GOOD_ENGINE_CFG = dict(cfg)
        return cfg
    try:
        raw = json.loads(ENGINE_CFG_PATH.read_text(encoding="utf-8"))
        cfg = dict(DEFAULT_ENGINE_CONFIG)
        if isinstance(raw, dict):
            cfg.update(raw)
        _LAST_GOOD_ENGINE_CFG = dict(cfg)
        return cfg
    except Exception:
        if _LAST_GOOD_ENGINE_CFG is not None:
            return dict(_LAST_GOOD_ENGINE_CFG)
        return dict(DEFAULT_ENGINE_CONFIG)


def append_1s_audit(
    ts: float,
    symbol: str,
    direction: str,
    sig: dict[str, Any],
    threshold: float,
    action: str,
    detail: str = "",
) -> None:
    try:
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        p = LOG_DIR / f"shadow_1s_audit_{day}.csv"
        new_file = not p.exists()
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow([
                    "time_utc", "symbol", "direction", "idx_price", "score",
                    "lead_bps", "med_bps", "perp_bps", "sig10_bps", "n_live",
                    "threshold", "action", "detail",
                ])
            w.writerow([
                utc_str(ts), symbol, direction, f"{sig.get('idx', 0.0):.4f}",
                f"{sig.get('score', 0.0):+.4f}", f"{sig.get('lead_bps', 0.0):+.2f}",
                f"{sig.get('med_bps', 0.0):+.2f}", f"{sig.get('perp_bps', 0.0):+.2f}",
                f"{sig.get('sig10_bps', 0.0):.2f}", int(sig.get("n_live", 0)),
                f"{threshold:.3f}", action, detail[:240],
            ])
    except Exception:
        pass


class AccountRuntime:
    """Independent per-account runtime holding live balances, open orders, cooldowns, and Binance client."""

    def __init__(self, acc: dict[str, Any], store: HubStore, session: aiohttp.ClientSession):
        self.store = store
        self.session = session
        self.acc: dict[str, Any] = acc
        self.account_id: int = int(acc["id"])
        self.slug: str = str(acc["slug"])
        self.name: str = str(acc["name"])
        self.client = BinanceEventClient(acc.get("creds") or {}, session)
        self.trade_lock = asyncio.Lock()
        self._auth_alert_active: bool = False
        self._last_auth_alert_ts: float = 0.0
        self._last_auth_retry_ts: float = 0.0
        self._last_auth_persist_ts: float = 0.0
        self._last_persisted_auth_msg: str = ""

        prev_state = self.store.get_kv(f"acc_state:{self.account_id}", {}) or {}
        prev_auth_ok = prev_state.get("auth_ok")
        if not self.client.has_credentials:
            self.auth_ok = False
            self.auth_msg = "未配置凭证"
        elif prev_auth_ok is False:
            # Preserve known-expired state across restarts so expired accounts never sneak into boot fanout
            self.auth_ok = False
            self.auth_msg = str(prev_state.get("auth_msg") or "凭证已失效")
            self._last_persisted_auth_msg = self.auth_msg
        else:
            self.auth_ok = True
            self.auth_msg = "initializing"
        self.account_state: dict[str, Any] = {
            "account_id": self.account_id,
            "slug": self.slug,
            "name": self.name,
            "wallet_usdt": 0.0,
            "available_usdt": 0.0,
            "margin_usdt": 0.0,
            "unrealized_profit": 0.0,
            "effective_balance_usdt": 0.0,
            "max_open_orders": 5,
            "max_daily_loss": 200.0,
            "actual_daily_loss": 0.0,
            "cooling_end_ts": None,
            "registered": True,
            "auth_ok": self.auth_ok,
            "auth_msg": self.auth_msg,
            "last_sync_ts": 0,
            "avatar_source_url": str(prev_state.get("avatar_source_url") or ""),
            "avatar_hash": str(prev_state.get("avatar_hash") or ""),
            "avatar_file": str(prev_state.get("avatar_file") or ""),
            "avatar_content_type": str(prev_state.get("avatar_content_type") or ""),
            "binance_nickname": str(prev_state.get("binance_nickname") or ""),
        }
        self.avail_symbols: dict[str, dict[str, Any]] = {}
        self.ongoing_rows: list[dict[str, Any]] = []
        self.prev_ongoing_ids: set[int] = set()
        self.pending_reservations: list[dict[str, Any]] = []
        self.recent_bot_orders: list[dict[str, Any]] = []
        self.last_fire_v7: dict[tuple[str, int], float] = {}
        self.last_fire_v7_asset_dir: dict[tuple[str, str], float] = {}
        self.last_fire_1s: dict[str, float] = {}
        self._restore_recent_cooldowns()
        self.full_synced: bool = False
        self.last_closed_sync: float = 0.0
        self.last_avail_sync: float = 0.0
        self.last_profile_sync: float = 0.0
        self.last_hist_min: int = -1

    def _restore_recent_cooldowns(self, lookback_sec: float = 3600.0) -> None:
        """Restore recent accepted placements from hub.db so service restarts never wipe active cooldowns or opp_mutex."""
        try:
            now_f = time.time()
            rows = self.store.conn.execute(
                """
                SELECT ts, engine, symbol, direction, horizon_m
                FROM bot_placements
                WHERE account_id=? AND success=1 AND ts>=?
                ORDER BY ts ASC
                """,
                (int(self.account_id), now_f - float(lookback_sec)),
            ).fetchall()
            for r in rows:
                ts_f = float(r["ts"] or 0.0)
                eng = str(r["engine"] or "")
                sym = str(r["symbol"] or "").upper()
                d = str(r["direction"] or "").upper()
                hm = int(r["horizon_m"] or 10)
                if not sym or ts_f <= 0.0:
                    continue
                if eng == "bot_1s":
                    self.last_fire_1s[sym] = max(self.last_fire_1s.get(sym, 0.0), ts_f)
                elif eng == "bot_v7":
                    self.last_fire_v7[(sym, hm)] = max(self.last_fire_v7.get((sym, hm), 0.0), ts_f)
                    self.last_fire_v7_asset_dir[(sym, d)] = max(self.last_fire_v7_asset_dir.get((sym, d), 0.0), ts_f)
                    self.last_fire_v7_asset_dir[(sym, d, hm)] = max(self.last_fire_v7_asset_dir.get((sym, d, hm), 0.0), ts_f)
                exp_ts = ts_f + float(hm) * 60.0
                if exp_ts > now_f and eng in ("bot_1s", "bot_v7"):
                    self.recent_bot_orders.append({
                        "engine": eng,
                        "symbol": sym,
                        "direction": d,
                        "expire_ts": exp_ts,
                        "ts": ts_f,
                    })
        except Exception as exc:
            print(f"[{utc_str(time.time())}] [{self.slug}][WARN] restore_recent_cooldowns failed: {exc}", flush=True)

    def update_config(self, acc: dict[str, Any]) -> None:
        old_tok = (self.acc.get("creds") or {}).get("x_token")
        new_tok = (acc.get("creds") or {}).get("x_token")
        self.acc = acc
        self.slug = str(acc["slug"])
        self.name = str(acc["name"])
        self.account_state["slug"] = self.slug
        self.account_state["name"] = self.name
        self.client.update_credentials(acc.get("creds") or {})
        if new_tok and new_tok != old_tok:
            self.auth_ok = True
            self.auth_msg = "credential_updated"
            self.full_synced = False
            self.last_profile_sync = 0.0
            self._last_auth_alert_ts = 0.0
            self._last_auth_retry_ts = 0.0
            self._last_persisted_auth_msg = ""
        elif not new_tok:
            self.auth_ok = False
            self.auth_msg = "未配置凭证"
            self.account_state["auth_ok"] = False
            self.account_state["auth_msg"] = self.auth_msg
            self._persist_kv()
        if not bool(acc.get("enabled", False)):
            self._auth_alert_active = False
            self._last_auth_alert_ts = 0.0

    def effective_balance(self) -> float:
        ongoing_locked = sum(float(x.get("order_amount") or 0.0) for x in self.ongoing_rows)
        return round(float(self.account_state.get("wallet_usdt") or 0.0) + ongoing_locked, 4)

    def _persist_kv(self) -> None:
        self.account_state["effective_balance_usdt"] = self.effective_balance()
        self.account_state["shadow_1s_unlocked"] = bool(self.acc.get("shadow_1s_enabled", False))
        self.store.set_kv(f"acc_state:{self.account_id}", self.account_state)

    async def _notify_auth_expired(self, where: str, err_detail: str, is_reminder: bool = False) -> None:
        tag = "🔁 凭证仍未恢复提醒" if is_reminder else "⚠️ 事件合约凭证失效告警"
        run_status = "自动下单中（已暂停下单，等待更新凭证）" if self.acc.get("enabled", True) else "当前已暂停下单"
        msg = (
            f"{tag}\n\n"
            f"账户：{self.name} (/{self.slug})\n"
            f"状态：{run_status}\n"
            f"触发接口：{where}\n"
            f"原因：{err_detail[:220]}\n"
            f"时间：{cn_str()} (UTC+8)\n\n"
            f"请前往后台更新币安凭证：\n"
            f"https://www.limefinance.org/live/admin"
        )
        await send_telegram_alert(self.session, msg)

    async def _notify_auth_recovered(self) -> None:
        eff = self.effective_balance()
        avail = float(self.account_state.get("available_usdt") or 0.0)
        msg = (
            f"✅ 事件合约凭证已恢复正常\n\n"
            f"账户：{self.name} (/{self.slug})\n"
            f"当前权益：{eff:.2f} USDT（可用 {avail:.2f} U）\n"
            f"时间：{cn_str()} (UTC+8)"
        )
        await send_telegram_alert(self.session, msg)

    def _handle_api_err(self, where: str, exc: Exception) -> None:
        now = int(time.time())
        now_f = time.time()
        if isinstance(exc, AuthExpiredError):
            was_ok = self.auth_ok
            self.auth_ok = False
            self.auth_msg = f"凭证已失效 ({exc})"
            self.account_state["auth_ok"] = False
            self.account_state["auth_msg"] = self.auth_msg
            # Only flush SQLite when state flips or >= 60s elapsed to prevent WAL bloat blocking T.840s loop
            if was_ok or self.auth_msg != self._last_persisted_auth_msg or (now_f - self._last_auth_persist_ts) >= 60.0:
                self._persist_kv()
                self._last_auth_persist_ts = now_f
                self._last_persisted_auth_msg = self.auth_msg
            print(f"[{utc_str(now)}] [{self.slug}][AUTH ERROR] {where}: {exc}", flush=True)
            if self.client.has_credentials and bool(self.acc.get("enabled", False)):
                _, _, remind_sec = load_telegram_alert_cfg()
                if (not self._auth_alert_active) or ((now_f - self._last_auth_alert_ts) >= remind_sec):
                    is_rem = self._auth_alert_active
                    self._auth_alert_active = True
                    self._last_auth_alert_ts = now_f
                    asyncio.create_task(self._notify_auth_expired(where, str(exc), is_reminder=is_rem))
        else:
            print(f"[{utc_str(now)}] [{self.slug}][API WARN] {where}: {exc}", flush=True)

    async def sync_profile(self) -> None:
        if not self.client.has_credentials:
            return
        try:
            prof = await self.client.get_user_profile()
            avatar_src = str(prof.get("avatar") or "").strip()
            nick = str(prof.get("displayName") or "").strip()
            if nick:
                self.account_state["binance_nickname"] = nick
            if avatar_src and avatar_src.startswith("https://"):
                av_hash = hashlib.sha1(avatar_src.encode("utf-8")).hexdigest()[:12]
                cur_file = str(self.account_state.get("avatar_file") or "")
                need_dl = (
                    av_hash != self.account_state.get("avatar_hash")
                    or not cur_file
                    or not (AVATAR_DIR / cur_file).exists()
                )
                if need_dl:
                    async with self.session.get(avatar_src, timeout=aiohttp.ClientTimeout(total=10.0)) as resp:
                        if resp.status == 200:
                            raw = await resp.read()
                            if 64 <= len(raw) <= 3 * 1024 * 1024:
                                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                                if "png" in ctype or avatar_src.lower().endswith(".png"):
                                    ctype, ext = "image/png", "png"
                                elif "webp" in ctype or avatar_src.lower().endswith(".webp"):
                                    ctype, ext = "image/webp", "webp"
                                else:
                                    ctype, ext = "image/jpeg", "jpg"
                                fname = f"acc_{self.account_id}_{av_hash}.{ext}"
                                fpath = AVATAR_DIR / fname
                                tmp_path = AVATAR_DIR / f".{fname}.tmp"
                                tmp_path.write_bytes(raw)
                                os.replace(tmp_path, fpath)
                                for old in AVATAR_DIR.glob(f"acc_{self.account_id}_*"):
                                    if old.name != fname:
                                        try:
                                            old.unlink()
                                        except Exception:
                                            pass
                                self.account_state["avatar_source_url"] = avatar_src
                                self.account_state["avatar_hash"] = av_hash
                                self.account_state["avatar_file"] = fname
                                self.account_state["avatar_content_type"] = ctype
                                print(f"[{utc_str(time.time())}] [{self.slug}][AVATAR] Cached {fname} ({len(raw)}B)", flush=True)
            self._persist_kv()
            self.last_profile_sync = time.time()
        except Exception as exc:
            self.last_profile_sync = time.time() - 21000.0  # retry in ~10m on transient failure
            print(f"[{utc_str(time.time())}] [{self.slug}][PROFILE WARN] {exc}", flush=True)

    async def sync_available_symbols(self) -> None:
        if not self.client.has_credentials:
            return
        try:
            items = await self.client.get_available_symbols()
            parsed: dict[str, dict[str, Any]] = {}
            for it in items:
                sym = str(it.get("symbolName") or "").upper()
                ratios: dict[str, dict[str, float]] = {}
                for r in it.get("symbolRatioList") or []:
                    inc = str(r.get("timeIncrement") or "")
                    ratios[inc] = {
                        "LONG": float(r.get("payoutRatioLong") or 0.80),
                        "SHORT": float(r.get("payoutRatioShort") or 0.80),
                    }
                parsed[sym] = {
                    "min": float(it.get("minOrderAmount") or 5.0),
                    "max": float(it.get("maxOrderAmount") or 100.0),
                    "tick": float(it.get("orderAmountTickSize") or 1.0),
                    "ratios": ratios,
                }
            if parsed:
                self.avail_symbols = parsed
                self.account_state["symbol_limits"] = {
                    s: {"min": v["min"], "max": v["max"], "tick": v["tick"]}
                    for s, v in parsed.items()
                    if s in ("BTCUSDT", "ETHUSDT")
                }
            self.last_avail_sync = time.time()
            self._persist_kv()
        except Exception as exc:
            self._handle_api_err("available-symbol", exc)

    async def sync_closed_full(self, max_pages: int = 10) -> int:
        if not self.client.has_credentials:
            return 0
        total_upserted = 0
        try:
            for page in range(1, max_pages + 1):
                data = await self.client.get_closed_orders(page=page, rows=50)
                rows = data.get("rows") or []
                if not rows:
                    break
                total_upserted += self.store.upsert_closed_orders(self.account_id, rows)
                total = int(data.get("total") or 0)
                if page * 50 >= total or len(rows) < 50:
                    break
            self.full_synced = True
            self.last_closed_sync = time.time()
            print(f"[{utc_str(time.time())}] [{self.slug}][SYNC] Full closed sync: {total_upserted} orders", flush=True)
        except Exception as exc:
            self._handle_api_err("closed-full", exc)
        return total_upserted

    async def sync_closed_recent(self) -> None:
        if not self.client.has_credentials:
            return
        try:
            data = await self.client.get_closed_orders(page=1, rows=30)
            rows = data.get("rows") or []
            if rows:
                self.store.upsert_closed_orders(self.account_id, rows)
            self.last_closed_sync = time.time()
        except Exception as exc:
            self._handle_api_err("closed-recent", exc)

    async def sync_fast(self) -> list[dict[str, Any]]:
        if not self.client.has_credentials:
            self.auth_ok = False
            self.auth_msg = "未配置凭证"
            self.account_state["auth_ok"] = False
            self.account_state["auth_msg"] = self.auth_msg
            self._persist_kv()
            return []
        now = int(time.time())
        try:
            bal, setting, ong_data = await asyncio.gather(
                self.client.get_futures_balance("USDT"),
                self.client.get_user_setting(),
                self.client.get_ongoing_orders(page=1, rows=20),
            )
            self.auth_ok = True
            self.auth_msg = "ok"
            if bal:
                self.account_state["wallet_usdt"] = round(float(bal.get("walletBalance") or 0.0), 4)
                self.account_state["available_usdt"] = round(float(bal.get("availableBalance") or 0.0), 4)
                self.account_state["margin_usdt"] = round(float(bal.get("marginBalance") or 0.0), 4)
                self.account_state["unrealized_profit"] = round(float(bal.get("unrealizedProfit") or 0.0), 4)
            if setting:
                self.account_state["max_open_orders"] = int(setting.get("maxOpenOrderCount") or 5)
                self.account_state["max_daily_loss"] = float(setting.get("maxDailyLoss") or 200.0)
                self.account_state["actual_daily_loss"] = float(setting.get("actualDailyLoss") or 0.0)
                cool_end = setting.get("coolingEndTime")
                self.account_state["cooling_end_ts"] = int(cool_end / 1000) if cool_end else None
                self.account_state["registered"] = bool(setting.get("registered", True))

            res_block = ong_data.get("result") or {}
            rows = res_block.get("rows") or []
            server_ms = int(ong_data.get("serverTime") or int(time.time() * 1000))
            open_ids = self.store.sync_ongoing_orders(self.account_id, rows)
            src_map = self.store.get_order_sources(self.account_id, open_ids)

            ongoing_clean = []
            for o in rows:
                oid = int(o["id"])
                inc_ms = int(o.get("timeIncrements") or 600000)
                open_ts = float(o.get("openTime") or 0) / 1000.0
                src_info = src_map.get(oid, {})
                ongoing_clean.append({
                    "id": oid,
                    "symbol": str(o.get("symbolName") or "").upper(),
                    "direction": str(o.get("direction") or "").upper(),
                    "order_amount": float(o.get("orderAmount") or 5.0),
                    "payout_ratio": float(o.get("payoutRatio") or 0.80),
                    "horizon_m": max(1, int(round(inc_ms / 60000.0))),
                    "open_ts": open_ts,
                    "expire_ts": open_ts + inc_ms / 1000.0,
                    "open_price": float(o["openPrice"]) if o.get("openPrice") is not None else None,
                    "status": str(o.get("status") or "OPEN"),
                    "source": src_info.get("source") or "account",
                    "score": src_info.get("score"),
                    "lead_bps": src_info.get("lead_bps"),
                })

            cur_ids = set(open_ids)
            disappeared = self.prev_ongoing_ids - cur_ids
            self.prev_ongoing_ids = cur_ids
            self.ongoing_rows = ongoing_clean

            self.account_state["auth_ok"] = True
            self.account_state["auth_msg"] = "ok"
            self.account_state["last_sync_ts"] = now
            sync_cutoff = time.time() - 0.15
            # Never evict still-in-flight place_order reservations (prevents 150ms race breaching 5-slot cap!)
            self.pending_reservations = [
                r for r in self.pending_reservations
                if r.get("in_flight") or r["ts"] > sync_cutoff
            ]
            self._persist_kv()
            if self._auth_alert_active:
                self._auth_alert_active = False
                self._last_auth_alert_ts = 0.0
                asyncio.create_task(self._notify_auth_recovered())
            self.store.set_kv(f"acc_ongoing:{self.account_id}", {
                "server_ts": round(server_ms / 1000.0, 3),
                "updated_ts": now,
                "rows": ongoing_clean,
            })

            # Record 1-minute equity history point for trend chart
            cur_min_ts = (now // 60) * 60
            if cur_min_ts > self.last_hist_min:
                self.last_hist_min = cur_min_ts
                ongoing_amt = sum(float(x.get("order_amount") or 0.0) for x in ongoing_clean)
                eff = self.effective_balance()
                init_bal = float(self.acc.get("initial_balance") or 0.0)
                settled_pnl = round(eff - init_bal, 4) if init_bal > 0 else 0.0
                self.store.record_balance_point(
                    self.account_id,
                    cur_min_ts,
                    float(self.account_state.get("wallet_usdt") or 0.0),
                    ongoing_amt,
                    eff,
                    settled_pnl,
                )

            if disappeared:
                await asyncio.sleep(0.4)
                await self.sync_closed_recent()
            return ongoing_clean
        except Exception as exc:
            self._handle_api_err("sync-fast", exc)
            return self.ongoing_rows

    def _get_payout_ratio(self, symbol: str, direction: str, time_inc: str) -> float:
        info = self.avail_symbols.get(symbol.upper())
        if info:
            r = info.get("ratios", {}).get(time_inc, {}).get(direction.upper())
            if r and r > 0:
                return float(r)
        return 0.80 if time_inc == "TEN_MINUTE" else 0.85

    async def _post_place_reconcile(
        self,
        pid: int,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        lead_bps: float,
        before_ids: set[int],
        send_ts: float = 0.0,
        trigger_tag: str = "",
        idx_price: float = 0.0,
    ) -> None:
        try:
            await asyncio.sleep(0.25)
            updated = await self.sync_fast()
            matched = False
            for row in updated:
                oid = int(row["id"])
                if oid not in before_ids and row["symbol"] == symbol and row["direction"] == direction and int(row["horizon_m"]) == int(horizon_m):
                    self.store.mark_order_as_bot(self.account_id, oid, score, lead_bps, engine=engine)
                    self.store.update_placement_order_id(pid, oid)
                    row["source"] = engine
                    row["score"] = score
                    row["lead_bps"] = lead_bps
                    matched = True
                    # Live slippage & lock-in boundary audit for 1s sniper verification
                    if engine == "bot_1s" and send_ts > 0.0 and row.get("open_ts") and row.get("open_price"):
                        open_ts_v = float(row["open_ts"])
                        open_px_v = float(row["open_price"])
                        wait_s = open_ts_v - send_ts
                        sgn = 1.0 if direction == "LONG" else -1.0
                        slip_bp = (sgn * (open_px_v - idx_price) / idx_price * 10000.0) if idx_price > 0.0 else 0.0
                        slip_warn = " [SNIPER_SLIP_OVER]" if (trigger_tag.startswith("sniper") and wait_s > 0.999) else ""
                        print(
                            f"[{utc_str(time.time())}] [{self.slug}][1s LOCK AUDIT] {symbol} {direction:5s} "
                            f"trig={trigger_tag or 'mark'} send_frac=.{int((send_ts % 1.0) * 1000):03d} "
                            f"wait={wait_s:.3f}s slip={slip_bp:+.2f}bp open={open_px_v:.2f} idx={idx_price:.2f}{slip_warn}",
                            flush=True,
                        )
                    break
            if matched:
                self.store.set_kv(f"acc_ongoing:{self.account_id}", {
                    "server_ts": time.time(),
                    "updated_ts": int(time.time()),
                    "rows": updated,
                })
        finally:
            self.pending_reservations = [r for r in self.pending_reservations if r.get("pid") != pid]

    async def try_place_order(
        self,
        *,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        lead_bps: float = 0.0,
        med_bps: float = 0.0,
        perp_bps: float = 0.0,
        n_live: int = 8,
        idx_price: float = 0.0,
        engine_cfg: dict[str, Any] | None = None,
        v7_cur_thr: float | None = None,
        trigger_tag: str = "",
        signal_ts: float | None = None,
    ) -> dict[str, Any]:
        """Zero-delay per-account eligibility check and concurrent Binance place-order."""
        t0 = time.perf_counter()
        now_f = time.time()
        cur_sec = int(now_f)
        acc = self.acc
        ecfg = engine_cfg or {}
        symbol = symbol.upper()
        direction = direction.upper()
        h_int = int(horizon_m)

        if not bool(acc.get("enabled", False)):
            return {"account": self.slug, "accepted": False, "reason": "account_disabled"}
        if symbol not in (acc.get("symbols") or ["BTCUSDT", "ETHUSDT"]):
            return {"account": self.slug, "accepted": False, "reason": "symbol_disabled"}

        cd_sec = 120
        if engine == "bot_v7":
            if not bool(ecfg.get("v7_engine_enabled", True)):
                return {"account": self.slug, "accepted": False, "reason": "v7_engine_paused"}
            if not bool(acc.get("v7_enabled", False)):
                return {"account": self.slug, "accepted": False, "reason": "v7_disabled"}
            raw_cfg_hs = ecfg.get("v7_horizons")
            cfg_hs = [int(x) for x in (raw_cfg_hs if raw_cfg_hs is not None else [10])]
            if h_int not in cfg_hs:
                return {"account": self.slug, "accepted": False, "reason": f"engine_horizon_{h_int}m_disabled"}
            raw_acc_hs = acc.get("v7_horizons")
            acc_hs = [int(x) for x in (raw_acc_hs if raw_acc_hs is not None else [10, 30, 60])]
            if h_int not in acc_hs:
                return {"account": self.slug, "accepted": False, "reason": f"horizon_{h_int}m_disabled"}
            cd_sec = int(acc.get("v7_cooldown_sec") or 120)
        elif engine == "bot_1s":
            if not bool(ecfg.get("shadow_1s_engine_enabled", False)):
                return {"account": self.slug, "accepted": False, "reason": "shadow_1s_engine_paused"}
            if not bool(acc.get("shadow_1s_enabled", False)):
                return {"account": self.slug, "accepted": False, "reason": "shadow_1s_disabled"}
            ecfg_cd = int(ecfg.get("shadow_1s_cooldown_override_sec") or 0)
            cd_sec = ecfg_cd if ecfg_cd > 0 else int(acc.get("shadow_1s_cooldown_sec") or 120)

        # Pre-RTT reference timestamp for cooldowns: for bot_v7 use exact signal minute epoch when provided
        # (falls back to pre-RTT now_f) so HTTP RTT + :00 phase jitter never cause false rejections.
        cd_ref_ts = float(signal_ts) if (engine == "bot_v7" and signal_ts is not None and float(signal_ts) > 0.0) else now_f

        time_inc = HORIZON_MAP.get(h_int, "TEN_MINUTE")
        payout = self._get_payout_ratio(symbol, direction, time_inc)
        order_amt = float(acc.get("order_amount") or 5.0)
        sizing: dict[str, Any] = {"mode": str(acc.get("sizing_mode") or "fixed"), "stake": order_amt}

        async with self.trade_lock:
            reason = ""
            if not self.client.has_credentials:
                reason = "no_credentials"
            elif not self.auth_ok:
                reason = "auth_expired"
            elif not self.account_state.get("registered", True):
                reason = "account_not_registered"
            elif self.account_state.get("cooling_end_ts") and cur_sec < int(self.account_state["cooling_end_ts"]):
                reason = "binance_cooling_period"
            else:
                self.pending_reservations = [
                    r for r in self.pending_reservations
                    if (r.get("in_flight") and (now_f - r["ts"]) < 25.0) or ((not r.get("in_flight")) and (now_f - r["ts"]) < 15.0)
                ]
                # Event contracts cannot be closed early; retain accepted bot orders until actual expire_ts
                # so prolonged sync_fast failures or source='account' tagging misses never breach cross_engine_opp_mutex.
                self.recent_bot_orders = [
                    r for r in self.recent_bot_orders
                    if float(r.get("expire_ts") or 0.0) > now_f
                ]
                res_usdt = sum(float(r["amt"]) for r in self.pending_reservations)
                in_flt_tot = len(self.pending_reservations)
                # Filter out expired orders if sync_fast hit 500/429 (prevents ghost positions locking all 5 slots!)
                active_ongoing = [
                    x for x in self.ongoing_rows
                    if not x.get("expire_ts") or float(x["expire_ts"]) > now_f
                ]
                # Dedicated Event Contract equity base (isolates UM futures margin & stays constant across same-second fanout)
                ongoing_locked = sum(float(x.get("order_amount") or 0.0) for x in active_ongoing)
                avail_now = float(self.account_state.get("available_usdt") or 0.0)
                equity_base = max(0.0, avail_now + ongoing_locked)
                avail_eff = avail_now - res_usdt

                # Pure Event Contract realized drawdown soft brake (immune to transfers & UM futures uPnL)
                deployed_at = float(acc.get("deployed_at_ts") or 0.0)
                event_dd, _, _ = self.store.get_event_drawdown(self.account_id, min_open_ts=deployed_at)
                sym_info = self.avail_symbols.get(symbol)
                s1_aplus = 2.60 if str(ecfg.get("shadow_1s_tracker_version") or "v23").lower() == "v3" else 1.45
                sizing = compute_event_sizing(
                    acc=acc,
                    equity_base=equity_base,
                    event_dd=event_dd,
                    symbol=symbol,
                    sym_info=sym_info,
                    engine=engine,
                    score=score,
                    v7_cur_thr=v7_cur_thr,
                    avail_eff=avail_eff,
                    concurrent_locked=ongoing_locked + res_usdt,
                    s1_aplus_thr=s1_aplus,
                )
                order_amt = float(sizing["stake"])

                max_open_eff = int(self.account_state.get("max_open_orders") or 5)
                micro_cap_raw = ecfg.get("micro_account_max_open_1_below_usdt")
                micro_cap_thr = max(0.0, float(micro_cap_raw if micro_cap_raw is not None else 0.0))
                if micro_cap_thr > 0.0 and equity_base < micro_cap_thr:
                    max_open_eff = min(max_open_eff, 1)
                open_total = len(active_ongoing) + in_flt_tot
                daily_loss = float(self.account_state.get("actual_daily_loss") or 0.0)
                binance_max_dl = float(self.account_state.get("max_daily_loss") or 0.0)
                # V8 5-slot slow-horizon throttling + per-horizon/cross-horizon anti-stacking lock
                max_60m = int(ecfg.get("v7_max_slots_60m", 1) if ecfg.get("v7_max_slots_60m") is not None else 1)
                max_30m = int(ecfg.get("v7_max_slots_30m", 1) if ecfg.get("v7_max_slots_30m") is not None else 1)
                s1_active_for_acc = bool(ecfg.get("shadow_1s_engine_enabled", False)) and bool(acc.get("shadow_1s_enabled", False))
                resv_1s_raw = ecfg.get("v7_reserve_slots_for_1s")
                resv_1s = int(resv_1s_raw if resv_1s_raw is not None else 1) if s1_active_for_acc else 0
                xh_cd_raw = ecfg.get("v7_cross_horizon_cooldown_sec")
                xh_cd = int(xh_cd_raw if xh_cd_raw is not None else 900)
                xh_blocks_10m = bool(ecfg.get("v7_cross_horizon_blocks_10m", False))
                v7_cd_tol = min(5.0, cd_sec * 0.1) if cd_sec > 0 else 0.0
                v7_xh_tol = min(5.0, xh_cd * 0.1) if xh_cd > 0 else 0.0
                s1_cd_tol = min(0.5, cd_sec * 0.05) if cd_sec > 0 else 0.0
                # Count only bot_v7 open slots for slow-horizon caps & reserve_slots_for_1s so 1s V3 (30m) cannot starve V8!
                open_v7_h = (
                    sum(1 for x in active_ongoing if x.get("source") == "bot_v7" and int(x.get("horizon_m") or 0) == h_int)
                    + sum(1 for r in self.pending_reservations if r.get("engine") == "bot_v7" and int(r.get("horizon_m") or 0) == h_int)
                )
                open_v7 = (
                    sum(1 for x in active_ongoing if x.get("source") == "bot_v7")
                    + sum(1 for r in self.pending_reservations if r.get("engine") == "bot_v7")
                )
                in_flt_same_v7 = any(
                    r.get("engine") == "bot_v7"
                    and r.get("symbol") == symbol
                    and r.get("direction") == direction
                    and (xh_blocks_10m or int(r.get("horizon_m") or 0) == h_int)
                    for r in self.pending_reservations
                )
                in_flt_same_v7_stream = any(
                    r.get("engine") == "bot_v7" and r.get("symbol") == symbol and int(r.get("horizon_m") or 0) == h_int
                    for r in self.pending_reservations
                )
                in_flt_same_1s = any(
                    r.get("engine") == "bot_1s" and r.get("symbol") == symbol
                    for r in self.pending_reservations
                )

                # Cross-engine same-symbol opposite-direction mutex lock (prevents bot_1s vs bot_v7 vig cannibalization)
                opp_mutex_on = bool(ecfg.get("cross_engine_opp_mutex_enabled", True))
                opp_min_rem_raw = ecfg.get("cross_engine_opp_mutex_min_rem_sec")
                opp_min_rem = max(0.0, float(opp_min_rem_raw if opp_min_rem_raw is not None else 180.0))
                opp_conflict = ""
                if opp_mutex_on and engine in ("bot_v7", "bot_1s"):
                    for x in active_ongoing:
                        x_src = str(x.get("source") or "account")
                        if x_src == "bot":
                            x_src = "bot_1s"
                        if (
                            x_src in ("bot_v7", "bot_1s")
                            and x_src != engine
                            and str(x.get("symbol") or "").upper() == symbol
                            and str(x.get("direction") or "").upper() != direction
                        ):
                            rem_s = (float(x["expire_ts"]) - now_f) if x.get("expire_ts") else float(x.get("horizon_m") or 10) * 60.0
                            if rem_s > opp_min_rem:
                                opp_conflict = f"cross_engine_opp_mutex({x_src}:{str(x.get('direction')).upper()},rem={int(round(rem_s))}s>{int(round(opp_min_rem))}s)"
                                break
                    if not opp_conflict:
                        for r in self.pending_reservations:
                            r_eng = str(r.get("engine") or "")
                            if r_eng == "bot":
                                r_eng = "bot_1s"
                            if (
                                r_eng in ("bot_v7", "bot_1s")
                                and r_eng != engine
                                and str(r.get("symbol") or "").upper() == symbol
                                and str(r.get("direction") or "").upper() != direction
                            ):
                                rem_s = (float(r.get("ts") or now_f) + float(r.get("horizon_m") or 10) * 60.0) - now_f
                                if rem_s > opp_min_rem:
                                    opp_conflict = f"cross_engine_opp_mutex(inflight:{r_eng}:{str(r.get('direction')).upper()},rem={int(round(rem_s))}s>{int(round(opp_min_rem))}s)"
                                    break
                    if not opp_conflict:
                        for r in self.recent_bot_orders:
                            r_eng = str(r.get("engine") or "")
                            if r_eng == "bot":
                                r_eng = "bot_1s"
                            if (
                                r_eng in ("bot_v7", "bot_1s")
                                and r_eng != engine
                                and str(r.get("symbol") or "").upper() == symbol
                                and str(r.get("direction") or "").upper() != direction
                            ):
                                rem_s = float(r.get("expire_ts") or 0.0) - now_f
                                if rem_s > opp_min_rem:
                                    opp_conflict = f"cross_engine_opp_mutex(recent:{r_eng}:{str(r.get('direction')).upper()},rem={int(round(rem_s))}s>{int(round(opp_min_rem))}s)"
                                    break

                # Same-direction extreme 8-venue constituent lead chasing guard for bot_v7
                # Only enforce when live constituent telemetry is healthy (n_live >= min_const_live).
                max_v7_lead_raw = ecfg.get("v7_max_same_dir_lead_bps", 6.0)
                max_v7_lead = float(max_v7_lead_raw) if max_v7_lead_raw is not None else 6.0
                min_live_guard = int(ecfg.get("min_const_live") or 5)
                signed_lead_v7 = float(lead_bps) if direction == "LONG" else -float(lead_bps)

                v7_last_stream = self.last_fire_v7.get((symbol, h_int), 0.0)
                v7_cd_dt = cd_ref_ts - v7_last_stream
                if xh_blocks_10m:
                    v7_last_ad = max(
                        self.last_fire_v7_asset_dir.get((symbol, direction), 0.0),
                        self.last_fire_v7_asset_dir.get((symbol, direction, h_int), 0.0),
                    )
                else:
                    v7_last_ad = self.last_fire_v7_asset_dir.get((symbol, direction, h_int), 0.0)
                v7_xh_dt = cd_ref_ts - v7_last_ad
                s1_last_sym = self.last_fire_1s.get(symbol, 0.0)
                s1_cd_dt = cd_ref_ts - s1_last_sym

                if opp_conflict:
                    reason = opp_conflict
                elif engine == "bot_v7" and max_v7_lead > 0.0 and int(n_live) >= min_live_guard and signed_lead_v7 >= max_v7_lead:
                    reason = f"v7_chase_lead_guard({signed_lead_v7:+.2f}bp>={max_v7_lead:.1f}bp)"
                elif engine == "bot_v7" and cd_sec > 0 and (
                    in_flt_same_v7_stream or (v7_last_stream > 0.0 and v7_cd_dt < max(0.0, cd_sec - v7_cd_tol))
                ):
                    reason = f"cooldown({cd_sec}s,dt={v7_cd_dt:.1f}s)" if not in_flt_same_v7_stream else f"cooldown({cd_sec}s,in_flight)"
                elif engine == "bot_1s" and cd_sec > 0 and (
                    in_flt_same_1s or (s1_last_sym > 0.0 and s1_cd_dt < max(0.0, cd_sec - s1_cd_tol))
                ):
                    reason = f"cooldown({cd_sec}s,dt={s1_cd_dt:.1f}s)" if not in_flt_same_1s else f"cooldown({cd_sec}s,in_flight)"
                elif open_total >= max_open_eff:
                    reason = f"max_open_reached({open_total}>={max_open_eff})"
                elif engine == "bot_v7" and resv_1s > 0 and open_v7 >= max(1, max_open_eff - resv_1s):
                    reason = f"reserve_slots_for_1s(v7:{open_v7}>={max(1, max_open_eff - resv_1s)})"
                elif engine == "bot_v7" and xh_cd > 0 and (
                    in_flt_same_v7 or (v7_last_ad > 0.0 and v7_xh_dt < max(0.0, xh_cd - v7_xh_tol))
                ):
                    reason = f"cross_horizon_cd({xh_cd}s,dt={v7_xh_dt:.1f}s)" if not in_flt_same_v7 else f"cross_horizon_cd({xh_cd}s,in_flight)"
                elif engine == "bot_v7" and h_int == 60 and max_60m > 0 and open_v7_h >= max_60m:
                    reason = f"horizon_slot_cap(v7_60m:{open_v7_h}>={max_60m})"
                elif engine == "bot_v7" and h_int == 30 and max_30m > 0 and open_v7_h >= max_30m:
                    reason = f"horizon_slot_cap(v7_30m:{open_v7_h}>={max_30m})"
                elif sizing["insufficient"]:
                    reason = f"insufficient_balance({avail_eff:.2f}<{sizing['sym_min']:.2f})"
                elif binance_max_dl > 0 and daily_loss >= binance_max_dl:
                    reason = f"binance_daily_loss_limit({daily_loss:.2f}>={binance_max_dl:.2f})"

            if reason:
                self.store.log_signal(
                    account_id=self.account_id, ts=float(cur_sec), engine=engine, symbol=symbol,
                    direction=direction, horizon_m=horizon_m, score=score, lead_bps=lead_bps,
                    med_bps=med_bps, perp_bps=perp_bps, n_live=n_live, idx_price=idx_price,
                    action="SKIP_RISK", detail=reason,
                )
                print(f"[{utc_str(cur_sec)}] [{self.slug}][RISK SKIP:{engine}] {symbol} {horizon_m}m {direction} | {reason}", flush=True)
                return {"account": self.slug, "accepted": False, "reason": reason}

            before_ids = {int(x["id"]) for x in self.ongoing_rows}
            res_token = {
                "ts": time.time(),
                "amt": order_amt,
                "engine": engine,
                "symbol": symbol,
                "direction": direction,
                "horizon_m": int(horizon_m),
                "pid": None,
                "in_flight": True,
            }
            self.pending_reservations.append(res_token)

        # Fire place-order IMMEDIATELY with ZERO delay!
        send_ts_actual = time.time()
        try:
            res = await self.client.place_order(
                symbol_name=symbol,
                direction=direction,
                order_amount=order_amt,
                time_increments=time_inc,
                payout_ratio=payout,
                wallet_type="UM",
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            res_token["in_flight"] = False
            # Update cooldown ONLY on confirmed acceptance, using PRE-RTT reference timestamp (`cd_ref_ts`)
            # so HTTP RTT never pushes exact :00 minute signals across the 120s / 600s boundary!
            if engine == "bot_v7":
                self.last_fire_v7[(symbol, h_int)] = cd_ref_ts
                self.last_fire_v7_asset_dir[(symbol, direction)] = cd_ref_ts
                self.last_fire_v7_asset_dir[(symbol, direction, h_int)] = cd_ref_ts
            elif engine == "bot_1s":
                self.last_fire_1s[symbol] = cd_ref_ts
            self.recent_bot_orders.append({
                "engine": engine,
                "symbol": symbol,
                "direction": direction,
                "expire_ts": send_ts_actual + float(h_int) * 60.0,
                "ts": time.time(),
            })

            trig_suffix = f" trig={trigger_tag} frac=.{int((send_ts_actual % 1.0) * 1000):03d}" if trigger_tag else ""
            pid = self.store.log_placement(
                account_id=self.account_id, ts=float(time.time()), engine=engine,
                symbol=symbol, direction=direction, horizon_m=horizon_m,
                order_amount=order_amt, payout_ratio=payout,
                score=score, lead_bps=lead_bps, med_bps=med_bps, perp_bps=perp_bps,
                n_live=n_live, idx_price=idx_price, rtt_ms=round(lat_ms, 1),
                success=True, code=str(res.get("code") or "000000"), message=f"ok ({lat_ms:.0f}ms){trig_suffix}",
            )
            res_token["pid"] = pid
            res_token["ts"] = time.time()
            sz_tag = (
                f"mode={sizing.get('mode','fixed')} E={sizing.get('equity_base',0):.0f} "
                f"dd={sizing.get('dd',0)*100:.1f}% brk={sizing.get('dd_brake',1):.2f} cm={sizing.get('conf_mult',1):.2f}"
                + (" [cash_floor]" if sizing.get("downgraded") else "")
            )
            self.store.log_signal(
                account_id=self.account_id, ts=float(cur_sec), engine=engine, symbol=symbol,
                direction=direction, horizon_m=horizon_m, score=score, lead_bps=lead_bps,
                med_bps=med_bps, perp_bps=perp_bps, n_live=n_live, idx_price=idx_price,
                action="PLACED", detail=f"{order_amt:.0f}U payout={payout} rtt={lat_ms:.0f}ms {sz_tag}{trig_suffix}",
            )
            print(
                f"[{utc_str(time.time())}] [{self.slug}][PLACED:{engine}] {symbol} {horizon_m}m {direction:5s} "
                f"{order_amt:.0f}U ({payout*100:.0f}%) | score={score:.4f} | {sz_tag}{trig_suffix} | rtt={lat_ms:.0f}ms",
                flush=True,
            )
            asyncio.create_task(
                self._post_place_reconcile(
                    pid, engine, symbol, direction, horizon_m, score, lead_bps, before_ids,
                    send_ts=send_ts_actual, trigger_tag=trigger_tag, idx_price=idx_price,
                )
            )
            return {
                "account": self.slug,
                "account_id": self.account_id,
                "name": self.name,
                "order_amount": order_amt,
                "payout_ratio": payout,
                "accepted": True,
                "latency_ms": round(lat_ms, 1),
                "placement_id": pid,
            }
        except Exception as exc:
            res_token["in_flight"] = False
            if res_token in self.pending_reservations:
                self.pending_reservations.remove(res_token)
            # On ambiguous network timeout / 5xx (non-auth, non-explicit API rejection), apply 30s protective
            # cooldown so a filled-but-timed-out order cannot be duplicated before sync_fast reconciles it!
            if not isinstance(exc, (AuthExpiredError, BinanceApiError)):
                now_err = time.time()
                guard_sec = 30.0
                if engine == "bot_v7":
                    k_cd = (symbol, int(horizon_m))
                    self.last_fire_v7[k_cd] = max(self.last_fire_v7.get(k_cd, 0.0), now_err - max(cd_sec - guard_sec, 0.0))
                elif engine == "bot_1s":
                    self.last_fire_1s[symbol] = max(self.last_fire_1s.get(symbol, 0.0), now_err - max(cd_sec - guard_sec, 0.0))
            code = exc.code if isinstance(exc, BinanceApiError) else ("401" if isinstance(exc, AuthExpiredError) else "ERR")
            self.store.log_placement(
                account_id=self.account_id, ts=float(time.time()), engine=engine,
                symbol=symbol, direction=direction, horizon_m=horizon_m,
                order_amount=order_amt, payout_ratio=payout,
                score=score, lead_bps=lead_bps, med_bps=med_bps, perp_bps=perp_bps,
                n_live=n_live, idx_price=idx_price, rtt_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                success=False, code=str(code), message=str(exc)[:240],
            )
            self.store.log_signal(
                account_id=self.account_id, ts=float(cur_sec), engine=engine, symbol=symbol,
                direction=direction, horizon_m=horizon_m, score=score, lead_bps=lead_bps,
                med_bps=med_bps, perp_bps=perp_bps, n_live=n_live, idx_price=idx_price,
                action="FAIL", detail=str(exc)[:240],
            )
            self._handle_api_err(f"place-order:{engine}", exc)
            return {"account": self.slug, "accepted": False, "reason": str(exc)[:200]}


class MultiAccountHub:
    def __init__(self, store: HubStore):
        self.store = store
        self.engine_cfg: dict[str, Any] = load_engine_config()
        self.runtimes: dict[int, AccountRuntime] = {}
        self.session: aiohttp.ClientSession | None = None
        self.feed_state: Shadow1sFeedState | None = None
        self.v7_status: dict[str, Any] = {"ready": False, "updated_ts": 0}
        self.last_sig_info: dict[str, dict[str, Any]] = {}
        self.last_near_log_1s: dict[str, int] = {"btc": -10**9, "eth": -10**9}
        self.last_low_lead_log_1s: dict[str, int] = {"btc": -10**9, "eth": -10**9}
        self.last_global_1s_emit: dict[str, int] = {"btc": -10**9, "eth": -10**9}
        self.started_ts: int = int(time.time())

    def reload_accounts_from_db(self) -> int:
        assert self.session is not None
        rows = self.store.list_accounts(include_creds=True)
        seen: set[int] = set()
        for acc in rows:
            aid = int(acc["id"])
            seen.add(aid)
            if aid in self.runtimes:
                self.runtimes[aid].update_config(acc)
            else:
                rt = AccountRuntime(acc, self.store, self.session)
                self.runtimes[aid] = rt
                print(f"[{utc_str(time.time())}] [HUB] Loaded account id={aid} slug={acc['slug']} enabled={acc['enabled']} v7={acc['v7_enabled']} 1s={acc['shadow_1s_enabled']}", flush=True)
        for dead_id in list(self.runtimes.keys()):
            if dead_id not in seen:
                print(f"[{utc_str(time.time())}] [HUB] Removed account id={dead_id}", flush=True)
                del self.runtimes[dead_id]
        return len(self.runtimes)

    async def dispatch_signal_parallel(
        self,
        *,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        lead_bps: float = 0.0,
        med_bps: float = 0.0,
        perp_bps: float = 0.0,
        n_live: int = 8,
        idx_price: float = 0.0,
        engine_cfg: dict[str, Any] | None = None,
        v7_cur_thr: float | None = None,
        trigger_tag: str = "",
        only_account_slugs: list[str] | None = None,
        signal_ts: float | None = None,
    ) -> dict[str, Any]:
        """Fan-out a detected signal to ALL eligible accounts simultaneously via asyncio.gather."""
        t0 = time.perf_counter()
        self.engine_cfg = load_engine_config()
        if not bool(self.engine_cfg.get("global_trading_enabled", True)):
            return {"ok": True, "dispatched": 0, "placed": 0, "reason": "global_paused", "results": []}

        # Keep signal detection 24/7 uninterrupted; suppress ONLY live order placement during
        # Binance weekend market close and 00:00 / 08:00 / 16:00 top-of-hour blackout windows.
        now_f = time.time()
        blk_code, blk_detail = check_trading_schedule_blackout(now_f, int(horizon_m), self.engine_cfg)
        if blk_code:
            cur_sec = int(now_f)
            trig_s = f" [{trigger_tag}]" if trigger_tag else ""
            self.store.log_signal(
                account_id=None,
                ts=float(cur_sec),
                engine=engine,
                symbol=symbol.upper(),
                direction=direction.upper(),
                horizon_m=int(horizon_m),
                score=score,
                lead_bps=lead_bps,
                med_bps=med_bps,
                perp_bps=perp_bps,
                n_live=n_live,
                idx_price=idx_price,
                action=f"SKIP_{blk_code}",
                detail=f"{blk_detail}{trig_s}",
            )
            print(
                f"[{utc_str(cur_sec)}] [SCHEDULE SKIP:{engine}]{trig_s} {symbol.upper()} {int(horizon_m)}m {direction.upper()} "
                f"| score={score:.4f} | {blk_code}: {blk_detail}",
                flush=True,
            )
            return {
                "ok": True,
                "engine": engine,
                "dispatched": 0,
                "placed": 0,
                "reason": f"{blk_code}:{blk_detail}",
                "results": [],
            }

        rts = list(self.runtimes.values())
        if only_account_slugs:
            allow_set = {str(s).strip().lower() for s in only_account_slugs if str(s).strip()}
            if allow_set:
                rts = [rt for rt in rts if rt.slug.lower() in allow_set]
        if not rts:
            return {"ok": True, "dispatched": 0, "placed": 0, "results": []}

        if v7_cur_thr is None or float(v7_cur_thr) <= 0.0:
            v7_thr_pct = self.v7_status.get(f"threshold_{int(horizon_m)}m_pct")
            if v7_thr_pct is None or float(v7_thr_pct) <= 0.0:
                v7_thr_pct = self.v7_status.get("threshold_pct")
            v7_cur_thr = (float(v7_thr_pct) / 100.0) if (v7_thr_pct is not None and float(v7_thr_pct) > 0.0) else 0.625
        else:
            v7_cur_thr = float(v7_cur_thr)

        coros = [
            rt.try_place_order(
                engine=engine,
                symbol=symbol,
                direction=direction,
                horizon_m=horizon_m,
                score=score,
                lead_bps=lead_bps,
                med_bps=med_bps,
                perp_bps=perp_bps,
                n_live=n_live,
                idx_price=idx_price,
                engine_cfg=self.engine_cfg,
                v7_cur_thr=v7_cur_thr,
                trigger_tag=trigger_tag,
                signal_ts=signal_ts,
            )
            for rt in rts
        ]
        raw_results = await asyncio.gather(*coros, return_exceptions=True)
        results: list[dict[str, Any]] = []
        placed_items: list[tuple[AccountRuntime, dict[str, Any]]] = []
        placed = 0
        for rt, r in zip(rts, raw_results):
            if isinstance(r, Exception):
                results.append({"accepted": False, "reason": str(r)})
            else:
                results.append(r)
                if r.get("accepted"):
                    placed += 1
                    placed_items.append((rt, r))
        fanout_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if placed_items and self.session is not None:
            asyncio.create_task(
                self._notify_tg_new_order(
                    engine=engine,
                    symbol=symbol,
                    direction=direction,
                    horizon_m=horizon_m,
                    score=score,
                    idx_price=idx_price,
                    placed_items=placed_items,
                )
            )
        return {
            "ok": True,
            "engine": engine,
            "dispatched": len(rts),
            "placed": placed,
            "fanout_ms": fanout_ms,
            "results": results,
        }

    async def _notify_tg_new_order(
        self,
        *,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        idx_price: float,
        placed_items: list[tuple[AccountRuntime, dict[str, Any]]],
    ) -> None:
        if self.session is None:
            return
        try:
            # Wait briefly so Binance ongoing-order sync captures the exact locked openPrice & openTime
            await asyncio.sleep(1.5)
            now_ts = time.time()
            is_long = str(direction).upper() == "LONG"
            dir_icon = "🟢" if is_long else "🔴"
            dir_cn = "看涨 LONG" if is_long else "看跌 SHORT"
            is_v3_lbl = str(self.engine_cfg.get("shadow_1s_tracker_version") or "v23").lower() == "v3"
            s1_short_lbl = "1s V3静默" if is_v3_lbl else "1s V2.3狙击"
            s1_full_lbl = "1s V3 静默微结构" if is_v3_lbl else "1s V2.3 亚秒狙击"
            s1_tag_lbl = "1s V3" if is_v3_lbl else "1s V2.3"
            short_eng = "V8.3八家族" if engine == "bot_v7" else s1_short_lbl
            eng_name = "V8.3 八家族" if engine == "bot_v7" else s1_full_lbl
            payout_pct = int(round(float(placed_items[0][1].get("payout_ratio") or (0.80 if horizon_m == 10 else 0.85)) * 100))

            # Try to read exact locked open_price / open_ts / expire_ts from the freshest ongoing order
            lock_px = idx_price
            open_ts = now_ts
            expire_ts = now_ts + horizon_m * 60.0
            for rt, _ in placed_items:
                matched = [
                    o for o in rt.ongoing_rows
                    if o.get("symbol") == symbol
                    and o.get("direction") == str(direction).upper()
                    and abs(float(o.get("open_ts") or 0.0) - now_ts) <= 30.0
                ]
                if matched:
                    newest = max(matched, key=lambda x: float(x.get("open_ts") or 0.0))
                    if newest.get("open_price"):
                        lock_px = float(newest["open_price"])
                    if newest.get("open_ts"):
                        open_ts = float(newest["open_ts"])
                    if newest.get("expire_ts"):
                        expire_ts = float(newest["expire_ts"])
                    break

            open_str = cn_str(open_ts)
            exp_hm = datetime.fromtimestamp(expire_ts, tz=TZ_CN).strftime("%H:%M:%S")
            px_str = f"{lock_px:,.2f}" if lock_px and lock_px > 0 else "--"
            if engine == "bot_v7":
                sig_str = f"置信度 <code>{score * 100:.1f}%</code>"
            else:
                sig_str = f"信号强度 <code>{'+' if score >= 0 else ''}{score:.2f}</code>"

            lines = [
                f"{dir_icon} <b>[{short_eng}] 实盘信号 · {html_lib.escape(symbol)} {dir_cn}</b>",
                f"📌 引擎：<code>{eng_name}</code> · <b>{int(horizon_m)}m</b>（赔率 {payout_pct}%）",
                f"🕒 开仓：<code>{open_str}</code> → 结算 <code>{exp_hm}</code>",
                f"💲 锁仓指数价：<code>{px_str}</code> · {sig_str}",
                "",
                "🎯 <b>信号准确率统计</b>",
            ]

            sig_events = self.store.get_settled_signal_events(limit=2000)
            if not sig_events:
                lines.append("• 暂无已结算信号")
            else:
                last_s = sig_events[0]
                l_tag = "✅" if last_s["won"] else "❌"
                l_eng = "V8.3" if last_s["source"] == "bot_v7" else s1_tag_lbl
                l_sym = str(last_s["symbol"]).replace("USDT", "")
                l_dir = "多" if last_s["direction"] == "LONG" else "空"
                l_hor = int(last_s["horizon_m"])
                if last_s.get("open_price") and last_s.get("close_price"):
                    l_px = f"（<code>{last_s['open_price']:,.2f}</code> → <code>{last_s['close_price']:,.2f}</code>）"
                else:
                    l_px = ""
                lines.append(f"• 上一信号：{l_tag} [{l_eng}] {l_sym}{l_dir} {l_hor}m{l_px}")

                total = len(sig_events)
                wins = sum(1 for x in sig_events if x["won"])
                losses = total - wins
                wr = (wins / total * 100.0) if total > 0 else 0.0
                recent20 = sig_events[:20]
                r20_w = sum(1 for x in recent20 if x["won"])
                r20_wr = (r20_w / len(recent20) * 100.0) if recent20 else 0.0
                lines.append(
                    f"• 综合胜率：<b>{wr:.1f}%</b>（{wins}胜 / {losses}负）｜近{len(recent20)}单 <b>{r20_wr:.1f}%</b>"
                )

                v7_ev = [x for x in sig_events if x["source"] == "bot_v7"]
                s1_ev = [x for x in sig_events if x["source"] == "bot_1s"]
                parts = []
                if v7_ev:
                    v7_w = sum(1 for x in v7_ev if x["won"])
                    parts.append(f"V8.3 <b>{v7_w / len(v7_ev) * 100.0:.1f}%</b>（{v7_w}/{len(v7_ev)}）")
                if s1_ev:
                    s1_w = sum(1 for x in s1_ev if x["won"])
                    parts.append(f"{s1_tag_lbl} <b>{s1_w / len(s1_ev) * 100.0:.1f}%</b>（{s1_w}/{len(s1_ev)}）")
                if parts:
                    lines.append("• 分引擎：" + " ｜ ".join(parts))

            lines.append("")
            lines.append('🔗 <a href="https://www.limefinance.org/live">查看 LimeFinance 实盘监控面板</a>')
            await send_telegram_order_html(self.session, "\n".join(lines))
        except Exception as exc:
            print(f"[{utc_str(time.time())}] [TG ORDER NOTIFY ERR] {exc}", flush=True)

    async def start_internal_gateway(self) -> web.AppRunner:
        async def handle_signal(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"ok": False, "reason": "bad_json"}, status=400)
            sig_ts_raw = body.get("signal_ts")
            sig_ts_val: float | None = None
            if sig_ts_raw is not None and sig_ts_raw != "":
                try:
                    sig_ts_val = float(sig_ts_raw)
                except (TypeError, ValueError):
                    sig_ts_val = None
            n_live_raw = body.get("n_live")
            n_live_val = int(n_live_raw) if n_live_raw is not None else 8
            cur_thr_raw = body.get("cur_thr")
            cur_thr_val: float | None = None
            if cur_thr_raw is not None and cur_thr_raw != "":
                try:
                    cur_thr_val = float(cur_thr_raw)
                except (TypeError, ValueError):
                    cur_thr_val = None
            res = await self.dispatch_signal_parallel(
                engine=str(body.get("engine") or "bot_v7"),
                symbol=str(body.get("symbol") or ""),
                direction=str(body.get("direction") or ""),
                horizon_m=int(body.get("horizon_m") or 10),
                score=float(body.get("score") or 0.0),
                lead_bps=float(body.get("lead_bps") or 0.0),
                med_bps=float(body.get("med_bps") or 0.0),
                perp_bps=float(body.get("perp_bps") or 0.0),
                n_live=n_live_val,
                idx_price=float(body.get("idx_price") or 0.0),
                v7_cur_thr=cur_thr_val,
                signal_ts=sig_ts_val,
            )
            return web.json_response(res)

        async def handle_v7_status(request: web.Request) -> web.Response:
            try:
                body = await request.json()
                body["updated_ts"] = int(time.time())
                self.v7_status = body
                self.store.set_kv("v7_runtime", body)
            except Exception:
                return web.json_response({"ok": False}, status=400)
            return web.json_response({"ok": True})

        async def handle_bbo(request: web.Request) -> web.Response:
            fs = self.feed_state
            if fs is None:
                return web.json_response({"ok": False, "mids": {}, "v8_mids": {}, "shadow": {}})
            now_ms = int(time.time() * 1000)
            mids: dict[str, float] = {}
            for ws_v, ext_k in (("cb_usd", "cb"), ("okx", "okx"), ("kc", "kc"), ("bg", "bg")):
                for a in ("btc", "eth"):
                    px = fs.mid.get((ws_v, a), np.nan)
                    upd = fs.upd_ms.get((ws_v, a), 0)
                    if np.isfinite(px) and upd > 0 and (now_ms - upd) <= 30000:
                        mids[f"{ext_k}_{a}"] = float(px)
            # Full V8 Phase-B live WS cross-venue mids (with cb_usd fallback -> cb)
            v8_mids: dict[str, float] = {}
            for a in ("btc", "eth"):
                for ws_v, dst_k in (
                    ("bin", "bin"),
                    ("okx", "okx"),
                    ("kc", "kc"),
                    ("bg", "bg"),
                    ("byb", "byb_spot"),
                    ("byb_perp", "byb_perp"),
                    ("okx_perp", "okx_swap"),
                ):
                    px = fs.mid.get((ws_v, a), np.nan)
                    upd = fs.upd_ms.get((ws_v, a), 0)
                    if np.isfinite(px) and upd > 0 and (now_ms - upd) <= 30000:
                        v8_mids[f"{a}_{dst_k}"] = float(px)
                # Prefer cb_usd (100% live on Tokyo node), fallback to cb
                cb_px = fs.mid.get(("cb_usd", a), np.nan)
                cb_upd = fs.upd_ms.get(("cb_usd", a), 0)
                if not (np.isfinite(cb_px) and cb_upd > 0 and (now_ms - cb_upd) <= 30000):
                    cb_px = fs.mid.get(("cb", a), np.nan)
                    cb_upd = fs.upd_ms.get(("cb", a), 0)
                if np.isfinite(cb_px) and cb_upd > 0 and (now_ms - cb_upd) <= 180000:
                    v8_mids[f"{a}_cb"] = float(cb_px)

            shadow = {
                a: {
                    "score": round(float(self.last_sig_info.get(a, {}).get("score", 0.0)), 5),
                    "lead_bps": round(float(self.last_sig_info.get(a, {}).get("lead_bps", 0.0)), 3),
                    "unanimous": round(float(self.last_sig_info.get(a, {}).get("unanimous", 0.0)), 4),
                    "n_live": int(self.last_sig_info.get(a, {}).get("n_live", 0)),
                    "ts": int(self.last_sig_info.get(a, {}).get("ts", 0)),
                }
                for a in ("btc", "eth")
            }
            return web.json_response({"ok": True, "mids": mids, "v8_mids": v8_mids, "shadow": shadow})

        async def handle_reload(request: web.Request) -> web.Response:
            self.engine_cfg = load_engine_config()
            n = self.reload_accounts_from_db()
            # Trigger immediate background sync for any newly added / updated account
            async def _quick_sync():
                await asyncio.gather(
                    *(rt.sync_available_symbols() for rt in self.runtimes.values() if not rt.avail_symbols),
                    *(rt.sync_profile() for rt in self.runtimes.values() if rt.last_profile_sync == 0.0),
                    *(rt.sync_fast() for rt in self.runtimes.values()),
                    return_exceptions=True,
                )
            asyncio.create_task(_quick_sync())
            return web.json_response({"ok": True, "accounts": n})

        async def handle_test_creds(request: web.Request) -> web.Response:
            assert self.session is not None
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"ok": False, "error": "无效 JSON"}, status=400)
            creds = normalize_credentials(body.get("creds") if "creds" in body else body)
            if not creds.get("x_token") and body.get("account_id"):
                existing = self.store.get_account(int(body["account_id"]), include_creds=True)
                if existing:
                    creds = existing.get("creds") or {}
            if not creds.get("x_token"):
                return web.json_response({"ok": False, "error": "缺少 x-token 凭证"}, status=400)
            probe = BinanceEventClient(creds, self.session, timeout_sec=10.0)
            try:
                bal, setting, ong = await asyncio.gather(
                    probe.get_futures_balance("USDT"),
                    probe.get_user_setting(),
                    probe.get_ongoing_orders(page=1, rows=20),
                )
                wallet = round(float((bal or {}).get("walletBalance") or 0.0), 4)
                avail = round(float((bal or {}).get("availableBalance") or 0.0), 4)
                ong_rows = (ong.get("result") or {}).get("rows") or []
                ongoing_amt = sum(float(x.get("orderAmount") or 0.0) for x in ong_rows)
                eff = round(wallet + ongoing_amt, 4)
                return web.json_response({
                    "ok": True,
                    "wallet_usdt": wallet,
                    "available_usdt": avail,
                    "ongoing_count": len(ong_rows),
                    "effective_balance_usdt": eff,
                    "max_open_orders": int((setting or {}).get("maxOpenOrderCount") or 5),
                    "registered": bool((setting or {}).get("registered", True)),
                })
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

        async def handle_status(request: web.Request) -> web.Response:
            blk_code, blk_detail = check_trading_schedule_blackout(time.time(), 0, self.engine_cfg)
            return web.json_response({
                "ok": True,
                "engine_config": self.engine_cfg,
                "schedule_blocked": bool(blk_code),
                "schedule_code": blk_code,
                "schedule_detail": blk_detail,
                "v7_status": self.v7_status,
                "accounts": [
                    {
                        "id": rt.account_id,
                        "slug": rt.slug,
                        "name": rt.name,
                        "enabled": bool(rt.acc.get("enabled")),
                        "v7_enabled": bool(rt.acc.get("v7_enabled")),
                        "shadow_1s_enabled": bool(rt.acc.get("shadow_1s_enabled")),
                        "shadow_1s_unlocked": bool(rt.acc.get("shadow_1s_enabled")) and bool(self.engine_cfg.get("shadow_1s_engine_enabled", False)),
                        "auth_ok": rt.auth_ok,
                        "available_usdt": rt.account_state.get("available_usdt", 0.0),
                        "effective_balance_usdt": rt.effective_balance(),
                        "ongoing_count": len(rt.ongoing_rows),
                    }
                    for rt in self.runtimes.values()
                ],
            })

        app = web.Application()
        app.router.add_post("/internal/signal", handle_signal)
        app.router.add_post("/internal/v7_status", handle_v7_status)
        app.router.add_get("/internal/bbo", handle_bbo)
        app.router.add_post("/internal/reload", handle_reload)
        app.router.add_post("/internal/test-creds", handle_test_creds)
        app.router.add_get("/internal/status", handle_status)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, GATEWAY_HOST, GATEWAY_PORT)
        await site.start()
        print(f"[{utc_str(time.time())}] [HUB GATEWAY] Listening on http://{GATEWAY_HOST}:{GATEWAY_PORT}", flush=True)
        return runner

    async def sync_loop(self) -> None:
        while True:
            try:
                self.engine_cfg = load_engine_config()
                self.reload_accounts_from_db()
                rts = list(self.runtimes.values())
                if rts:
                    now = time.time()
                    # Run initial full syncs and available-symbol refreshes ONLY for healthy (auth_ok) accounts
                    init_tasks = []
                    for rt in rts:
                        if not rt.client.has_credentials or not rt.auth_ok:
                            continue
                        if not rt.avail_symbols or (now - rt.last_avail_sync) >= 90.0:
                            init_tasks.append(rt.sync_available_symbols())
                        if not rt.full_synced:
                            init_tasks.append(rt.sync_closed_full(max_pages=10))
                        if rt.last_profile_sync == 0.0 or (now - rt.last_profile_sync) >= 21600.0:
                            init_tasks.append(rt.sync_profile())
                    if init_tasks:
                        await asyncio.gather(*init_tasks, return_exceptions=True)

                    # Fast 3s sync for healthy accounts; 120s low-frequency recovery probe for 401-expired accounts
                    fast_tasks = []
                    for rt in rts:
                        if not rt.client.has_credentials:
                            continue
                        if rt.auth_ok:
                            fast_tasks.append(rt.sync_fast())
                        elif (now - rt._last_auth_retry_ts) >= 120.0:
                            rt._last_auth_retry_ts = now
                            fast_tasks.append(rt.sync_fast())
                    if fast_tasks:
                        await asyncio.gather(*fast_tasks, return_exceptions=True)

                    # Periodic closed orders sync every 12s ONLY for healthy accounts
                    closed_tasks = [
                        rt.sync_closed_recent()
                        for rt in rts
                        if rt.client.has_credentials and rt.auth_ok and (time.time() - rt.last_closed_sync) >= 12.0
                    ]
                    if closed_tasks:
                        await asyncio.gather(*closed_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[{utc_str(time.time())}] [SYNC LOOP WARN] {exc}", flush=True)
            await asyncio.sleep(3.0)

    async def run(self) -> None:
        cfg_init = self.engine_cfg
        s1_ver = str(cfg_init.get("shadow_1s_tracker_version") or "v23").lower()
        is_v3 = s1_ver == "v3"
        liq_veto_usd = float(cfg_init.get("shadow_1s_liq_veto_usd", 50000.0))
        if s1_ver == "v21":
            trackers = {"btc": DynamicV2AssetTracker("btc"), "eth": DynamicV2AssetTracker("eth")}
            tr_desc = "DynamicV2AssetTracker (V2.1)"
        elif s1_ver == "v22":
            trackers = {
                "btc": DynamicV22AssetTracker("btc", liq_veto_usd=liq_veto_usd),
                "eth": DynamicV22AssetTracker("eth", liq_veto_usd=liq_veto_usd),
            }
            tr_desc = f"DynamicV22AssetTracker (V2.2 liqVeto=${liq_veto_usd:,.0f})"
        else:
            # Always keep DynamicV23AssetTracker warm for V8.3 /internal/bbo shadow veto & lead telemetry!
            v23_kw = dict(
                w_perp=float(cfg_init.get("shadow_1s_w_perp", 0.50)),
                c_chase=float(cfg_init.get("shadow_1s_c_chase", 0.22)),
                c_perp_ex=float(cfg_init.get("shadow_1s_c_perp_ex", 0.0)),
                vol_exp_pow=float(cfg_init.get("shadow_1s_vol_exp_pow", 0.35)),
                liq_veto_usd=liq_veto_usd,
            )
            trackers = {
                "btc": DynamicV23AssetTracker("btc", **v23_kw),
                "eth": DynamicV23AssetTracker("eth", **v23_kw),
            }
            tr_desc = (
                f"DynamicV23AssetTracker (wp={v23_kw['w_perp']}, ch={v23_kw['c_chase']}, "
                f"pEx={v23_kw['c_perp_ex']}, vp={v23_kw['vol_exp_pow']}, liqVeto=${liq_veto_usd:,.0f})"
            )
        warmed = load_warmup_jsonl(WARMUP_PATH, trackers)
        v3_feed: V3MicroFeedState | None = None
        v3_trackers: dict[str, QuietMicroV3Tracker] = {}
        v3_ring: deque[dict] = deque(maxlen=7200)
        v3_warmed = 0
        if is_v3:
            v3_thr_i = float(cfg_init.get("shadow_1s_threshold") or 2.0)
            v3_lead_i = float(cfg_init.get("shadow_1s_max_abs_lead_bps") if cfg_init.get("shadow_1s_max_abs_lead_bps") is not None else 5.0)
            v3_h_i = int(cfg_init.get("shadow_1s_horizon_m") or 30)
            v3_feed = V3MicroFeedState()
            v3_trackers = {
                "btc": QuietMicroV3Tracker("btc", score_thr=v3_thr_i, max_abs_lead_bps=v3_lead_i, horizon_m=v3_h_i),
                "eth": QuietMicroV3Tracker("eth", score_thr=v3_thr_i, max_abs_lead_bps=v3_lead_i, horizon_m=v3_h_i),
            }
            loaded_v3 = load_v3_warmup_jsonl(WARMUP_V3_PATH, v3_trackers)
            v3_ring.extend(loaded_v3)
            v3_warmed = len(loaded_v3)
            # Pre-seed v3_feed.l2_hist from newest warmed row so restart never drops to 4/6 pillars during first 60s!
            for _wr in reversed(loaded_v3):
                _l2_seed = {k: float(v) for k, v in _wr.items() if k.startswith("l2_") and isinstance(v, (int, float))}
                if len(_l2_seed) >= 6:
                    _seed_ts = int(_wr.get("ts_sec") or time.time()) - 60
                    v3_feed.l2_hist.append((_seed_ts, _l2_seed))
                    break
            tr_desc = (
                f"QuietMicroV3Tracker/B14 (thr={v3_thr_i:.2f}, |lead|<={v3_lead_i:.1f}bp, "
                f"h={v3_h_i}m, v3_warm={v3_warmed}) + V2.3 shadow veto telemetry"
            )
        state = Shadow1sFeedState()
        self.feed_state = state
        ring: deque[dict] = deque(maxlen=1800)
        if WARMUP_PATH.exists():
            try:
                with WARMUP_PATH.open("r", encoding="utf-8") as _wf:
                    for _ln in _wf:
                        if _ln.strip():
                            ring.append(json.loads(_ln))
            except Exception:
                pass

        connector = aiohttp.TCPConnector(limit=128, limit_per_host=64, ttl_dns_cache=300, keepalive_timeout=60)
        async with aiohttp.ClientSession(connector=connector) as session:
            self.session = session
            n_acc = self.reload_accounts_from_db()
            hub_title = "1s V3 Quiet-Microstructure (B14)" if is_v3 else "1s V2.3 Sub-Second Sniper"
            print(
                f"=== LimeEvent Multi-Account Zero-Delay Hub & {hub_title} Engine ===\n"
                f"  Base Dir    : {BASE_DIR}\n"
                f"  Accounts    : {n_acc} loaded\n"
                f"  Warm-Start  : {warmed} V2/veto rows | {v3_warmed} V3 rows ({tr_desc})\n",
                flush=True,
            )
            gw_runner = await self.start_internal_gateway()
            tasks = [
                asyncio.create_task(ws_binance_futures_mark(session, state)),
                asyncio.create_task(ws_binance_spot(session, state)),
                asyncio.create_task(ws_bybit(session, state, "spot")),
                asyncio.create_task(ws_bybit(session, state, "linear")),
                asyncio.create_task(ws_okx(session, state)),
                asyncio.create_task(ws_coinbase(session, state)),
                asyncio.create_task(ws_gateio(session, state)),
                asyncio.create_task(ws_kucoin(session, state)),
                asyncio.create_task(ws_bitget(session, state)),
                asyncio.create_task(poll_mexc_bbo(session, state)),
                asyncio.create_task(self.sync_loop()),
            ]
            if is_v3 and v3_feed is not None:
                tasks.extend([
                    asyncio.create_task(ws_binance_v3_micro(session, v3_feed)),
                    asyncio.create_task(ws_bybit_v3_micro(session, v3_feed)),
                    asyncio.create_task(ws_okx_v3_perp_trades(session, v3_feed)),
                    asyncio.create_task(ws_gate_v3_perp_trades(session, v3_feed)),
                    asyncio.create_task(poll_v3_l2_regime(session, v3_feed, interval_sec=60.0)),
                ])

            await asyncio.sleep(4.0)
            state.mark_event = asyncio.Event()
            # Track the latest evaluated Binance @markPrice@1s integer second per asset
            # so evaluation triggers the exact millisecond a fresh index tick arrives
            # (eliminating stale t-1 index race conditions and cutting lock lag from +2s -> +1s).
            last_eval_sec: dict[str, int] = {
                "btc": int(state.fut_idx_event_sec.get("btc") or 0),
                "eth": int(state.fut_idx_event_sec.get("eth") or 0),
            }
            delta_ring: dict[str, deque[int]] = {"btc": deque(maxlen=60), "eth": deque(maxlen=60)}
            last_sniper_emit: dict[str, int] = {"btc": -10**9, "eth": -10**9}
            last_v3_sec = int(time.time())
            last_ring_sec = int(time.time())
            last_mkt_write = 0.0
            last_warmup_save = time.time()
            last_hb = time.time()

            def _passes_optional_filters(sig_d: dict[str, Any], direction: str, signed_lead: float, cfg_d: dict[str, Any]) -> tuple[bool, str]:
                """Optional hot-configurable filters (all 0.0 = OFF by default to prevent overfitting!)."""
                sgn = 1.0 if direction == "LONG" else -1.0
                max_m10 = float(cfg_d.get("shadow_1s_max_mom10_bps") or 0.0)
                max_m60 = float(cfg_d.get("shadow_1s_max_mom60_bps") or 0.0)
                min_br = float(cfg_d.get("shadow_1s_min_bin_ratio") or 0.0)
                sm10 = sgn * float(sig_d.get("mom10_bps") or 0.0)
                sm60 = sgn * float(sig_d.get("mom60_bps") or 0.0)
                sbg = sgn * float(sig_d.get("bin_gap_bps") or 0.0)
                if max_m10 > 0.0 and sm10 > max_m10:
                    return False, f"mom10={sm10:+.1f}bp>{max_m10:.1f}"
                if max_m60 > 0.0 and sm60 > max_m60:
                    return False, f"mom60={sm60:+.1f}bp>{max_m60:.1f}"
                if min_br > 0.0 and sbg < (min_br * signed_lead):
                    return False, f"bin_gap={sbg:+.1f}bp<{min_br:.2f}*{signed_lead:.1f}"
                return True, f"m10={sm10:+.1f} m60={sm60:+.1f} bg={sbg:+.1f}"

            async def _subsecond_sniper_loop() -> None:
                """
                Zero-parameter pre-boundary sniper: wakes once per second at T + fire_ms (default T.870s),
                evaluates read-only `peek_subsecond()` using ONLY <=now arrived 8-venue BBO + latest official idx,
                and fires ~130ms before the T+1.000s Binance whole-second lock-in boundary (cutting ~0.94s wait -> ~0.09s).
                """
                last_sniper_sec = int(time.time())
                while True:
                    try:
                        cfg_s = self.engine_cfg
                        fire_ms = int(cfg_s.get("shadow_1s_sniper_fire_ms") or 840)
                        fire_ms = max(650, min(940, fire_ms))
                        max_bbo_age_s = int(cfg_s.get("shadow_1s_sniper_max_bbo_age_ms") or 250)
                        now_s = time.time()
                        cur_s = int(now_s)
                        target_t = (cur_s if (cur_s > last_sniper_sec and (now_s - cur_s) * 1000.0 < fire_ms) else (cur_s + 1)) + fire_ms / 1000.0
                        sleep_d = target_t - time.time()
                        if sleep_d > 0.002:
                            await asyncio.sleep(sleep_d)

                        fire_now = time.time()
                        fire_sec = int(fire_now)
                        if fire_sec <= last_sniper_sec:
                            await asyncio.sleep(0.05)
                            continue
                        last_sniper_sec = fire_sec

                        cfg_s = self.engine_cfg
                        if not (bool(cfg_s.get("shadow_1s_engine_enabled", False)) and bool(cfg_s.get("shadow_1s_sniper_enabled", True))):
                            continue
                        thr_s = float(cfg_s.get("shadow_1s_threshold") or 1.20)
                        min_lead_s = float(cfg_s.get("shadow_1s_min_lead_bps") if cfg_s.get("shadow_1s_min_lead_bps") is not None else 12.0)
                        min_live_s = int(cfg_s.get("min_const_live") or 5)
                        h_s = int(cfg_s.get("shadow_1s_horizon_m") or 10)
                        sniper_accs = cfg_s.get("shadow_1s_sniper_accounts") or []
                        if not isinstance(sniper_accs, list):
                            sniper_accs = []

                        now_ms_s = int(fire_now * 1000)
                        row_s = state.snapshot_row(fire_sec)
                        # Compute live .840s cross-asset lead_raw for both assets (replaces stale 783ms-old last_lead_raw!)
                        live_leads_s = {
                            k_a: trackers[k_a].peek_lead_raw(row_s)
                            for k_a in ("btc", "eth")
                        }
                        for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                            if len(delta_ring[a]) < 3:
                                continue
                            idx_age = now_ms_s - int(state.fut_idx_recv_ms.get(a) or 0)
                            bbo_age = now_ms_s - state.latest_const_upd_ms(a)
                            core_age = state.core_bbo_age_ms(a, now_ms_s)
                            if idx_age > 1300 or bbo_age > max_bbo_age_s or core_age > max(max_bbo_age_s * 4, 1500):
                                continue
                            if is_v3 and a in v3_trackers:
                                max_abs_ld_s = float(cfg_s.get("shadow_1s_max_abs_lead_bps") if cfg_s.get("shadow_1s_max_abs_lead_bps") is not None else 5.0)
                                v3_trackers[a].score_thr = thr_s
                                v3_trackers[a].max_abs_lead_bps = max_abs_ld_s
                                v3_trackers[a].horizon_m = h_s
                                sig_p = v3_trackers[a].peek_subsecond(row_s)
                                if (
                                    sig_p is None
                                    or sig_p.get("n_live", 0) < min_live_s
                                    or sig_p.get("n_pillars", 0) < 5
                                    or abs(float(sig_p.get("lead_bps") or 0.0)) > max_abs_ld_s
                                    or abs(float(sig_p.get("score") or 0.0)) < thr_s
                                ):
                                    continue
                                direction = str(sig_p["direction"])
                                target_lock_sec = fire_sec + 1
                                if (target_lock_sec - self.last_global_1s_emit[a]) < 3 or (target_lock_sec - last_sniper_emit[a]) < 3:
                                    continue
                                # Avoid hammering cooldown RISK SKIP logs/SQLite every 3s while accounts cool down
                                v3_cd_eff = int(cfg_s.get("shadow_1s_cooldown_override_sec") or 0)
                                ready_any_v3 = any(
                                    bool(rt.acc.get("enabled"))
                                    and bool(rt.acc.get("shadow_1s_enabled"))
                                    and rt.auth_ok
                                    and (not sniper_accs or rt.slug in sniper_accs)
                                    and (fire_now - rt.last_fire_1s.get(sym, 0.0)) >= max(0.0, (v3_cd_eff if v3_cd_eff > 0 else int(rt.acc.get("shadow_1s_cooldown_sec") or 120)) - 1.0)
                                    for rt in self.runtimes.values()
                                )
                                if not ready_any_v3:
                                    last_sniper_emit[a] = target_lock_sec
                                    continue
                                last_sniper_emit[a] = target_lock_sec
                                if not sniper_accs:
                                    self.last_global_1s_emit[a] = target_lock_sec
                                trig_tag = f"v3_b14@{fire_ms}ms"
                                p_summary = f"p={sig_p.get('n_pillars',0)}/6 " + ",".join(
                                    f"{k[2:5]}={v:+.2f}" for k, v in (sig_p.get("pillars") or {}).items() if np.isfinite(v)
                                )

                                async def _fanout_v3(
                                    sym_v=sym,
                                    dir_v=direction,
                                    sig_v=dict(sig_p),
                                    h_v=h_s,
                                    thr_v=thr_s,
                                    ts_v=fire_now,
                                    tag_v=trig_tag,
                                    accs_v=list(sniper_accs),
                                    idx_a=idx_age,
                                    bbo_a=bbo_age,
                                    ps=p_summary,
                                ):
                                    res = await self.dispatch_signal_parallel(
                                        engine="bot_1s",
                                        symbol=sym_v,
                                        direction=dir_v,
                                        horizon_m=h_v,
                                        score=float(sig_v["score"]),
                                        lead_bps=float(sig_v["lead_bps"]),
                                        med_bps=0.0,
                                        perp_bps=0.0,
                                        n_live=int(sig_v["n_live"]),
                                        idx_price=float(sig_v["idx"]),
                                        trigger_tag=tag_v,
                                        only_account_slugs=accs_v or None,
                                    )
                                    reason_s = str(res.get("reason") or "")
                                    if reason_s.startswith(("WEEKEND_", "FUNDING_")):
                                        act = f"SKIP_{reason_s.split(':', 1)[0]}"
                                        det = f"{tag_v} {reason_s} idx_age={idx_a}ms bbo_age={bbo_a}ms {ps}"
                                    else:
                                        act = f"PLACED({res.get('placed', 0)}/{res.get('dispatched', 0)})"
                                        det = f"{tag_v} fanout={res.get('fanout_ms', 0)}ms idx_age={idx_a}ms bbo_age={bbo_a}ms {ps}"
                                    append_1s_audit(ts_v, sym_v, dir_v, sig_v, thr_v, act, det)

                                asyncio.create_task(_fanout_v3())
                                continue

                            oa = "eth" if a == "btc" else "btc"
                            oth_lr = live_leads_s[oa] if np.isfinite(live_leads_s[oa]) else trackers[oa].last_lead_raw
                            sig_p = trackers[a].peek_subsecond(row_s, other_lead_raw=oth_lr)
                            if sig_p is None or sig_p["n_live"] < min_live_s or abs(sig_p["score"]) < thr_s:
                                continue
                            direction = "LONG" if sig_p["score"] >= 0.0 else "SHORT"
                            signed_lead = sig_p["lead_bps"] if direction == "LONG" else -sig_p["lead_bps"]
                            if signed_lead < min_lead_s:
                                continue
                            if sig_p.get("liq_vetoed", False):
                                if (fire_sec - self.last_low_lead_log_1s[a]) >= 10:
                                    self.last_low_lead_log_1s[a] = fire_sec
                                    l_usd = float(sig_p.get("liq_same10_usd") or 0.0)
                                    append_1s_audit(fire_now, sym, direction, sig_p, thr_s, "SKIP_LIQ_VETO", f"sniper@{fire_ms}ms liq10=${l_usd:,.0f}")
                                    print(
                                        f"[{utc_str(fire_now)}] [1s LIQ_VETO] {sym} {direction:5s} "
                                        f"sc={sig_p['score']:+.3f} ld={sig_p['lead_bps']:+.1f}bp liq10=${l_usd:,.0f}",
                                        flush=True,
                                    )
                                continue
                            ok_f, f_det = _passes_optional_filters(sig_p, direction, signed_lead, cfg_s)
                            if not ok_f:
                                continue
                            target_lock_sec = fire_sec + 1
                            if (target_lock_sec - self.last_global_1s_emit[a]) < 3 or (target_lock_sec - last_sniper_emit[a]) < 3:
                                continue

                            last_sniper_emit[a] = target_lock_sec
                            if not sniper_accs:
                                # Full-account sniper mode: prevent T+1.06s @markPrice@1s path from double-firing
                                self.last_global_1s_emit[a] = target_lock_sec

                            trig_tag = f"sniper@{fire_ms}ms"

                            async def _fanout_sniper(
                                sym_v=sym,
                                dir_v=direction,
                                sig_v=dict(sig_p),
                                h_v=h_s,
                                thr_v=thr_s,
                                ts_v=fire_now,
                                tag_v=trig_tag,
                                accs_v=list(sniper_accs),
                                idx_a=idx_age,
                                bbo_a=bbo_age,
                                fd=f_det,
                            ):
                                res = await self.dispatch_signal_parallel(
                                    engine="bot_1s",
                                    symbol=sym_v,
                                    direction=dir_v,
                                    horizon_m=h_v,
                                    score=sig_v["score"],
                                    lead_bps=sig_v["lead_bps"],
                                    med_bps=sig_v["med_bps"],
                                    perp_bps=sig_v["perp_bps"],
                                    n_live=sig_v["n_live"],
                                    idx_price=sig_v["idx"],
                                    trigger_tag=tag_v,
                                    only_account_slugs=accs_v or None,
                                )
                                reason_s = str(res.get("reason") or "")
                                if reason_s.startswith(("WEEKEND_", "FUNDING_")):
                                    act = f"SKIP_{reason_s.split(':', 1)[0]}"
                                    det = f"{tag_v} {reason_s} idx_age={idx_a}ms bbo_age={bbo_a}ms {fd}"
                                else:
                                    act = f"PLACED({res.get('placed', 0)}/{res.get('dispatched', 0)})"
                                    det = f"{tag_v} fanout={res.get('fanout_ms', 0)}ms idx_age={idx_a}ms bbo_age={bbo_a}ms {fd}"
                                append_1s_audit(ts_v, sym_v, dir_v, sig_v, thr_v, act, det)

                            asyncio.create_task(_fanout_sniper())
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        print(f"[{utc_str(time.time())}] [SNIPER LOOP WARN] {exc}", flush=True)
                        await asyncio.sleep(0.2)

            sniper_task = asyncio.create_task(_subsecond_sniper_loop())
            tasks.append(sniper_task)

            try:
                while True:
                    try:
                        await asyncio.wait_for(state.mark_event.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    state.mark_event.clear()

                    now = time.time()
                    now_ms = int(now * 1000)
                    cur_sec = int(now)
                    cfg = self.engine_cfg
                    thr = float(cfg.get("shadow_1s_threshold") or 1.20)
                    min_lead_bps = float(cfg.get("shadow_1s_min_lead_bps") if cfg.get("shadow_1s_min_lead_bps") is not None else 12.0)
                    max_ws_jitter_ms = int(cfg.get("shadow_1s_max_ws_jitter_ms") or 450)
                    min_live = int(cfg.get("min_const_live") or 5)
                    h_1s = int(cfg.get("shadow_1s_horizon_m") or 10)
                    s1_global_on = bool(cfg.get("shadow_1s_engine_enabled", False))
                    mark_fb_on = bool(cfg.get("shadow_1s_mark_fallback_enabled", False))

                    # Event-driven per-asset 1s V2 evaluation right upon @markPrice@1s arrival
                    for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                        ev_sec = int(state.fut_idx_event_sec.get(a) or 0)
                        if ev_sec <= 0 or ev_sec <= last_eval_sec[a]:
                            continue
                        last_eval_sec[a] = ev_sec

                        recv_ms = int(state.fut_idx_recv_ms.get(a) or now_ms)
                        e_ms = int(state.fut_idx_ms.get(a) or (ev_sec * 1000))
                        e_delta_ms = recv_ms - e_ms
                        delta_ring[a].append(e_delta_ms)
                        base_delta_ms = min(delta_ring[a])
                        ws_jitter_ms = max(0, (now_ms - e_ms) - base_delta_ms)
                        recv_age_ms = max(0, now_ms - recv_ms)

                        row_a = state.snapshot_row(ev_sec)
                        oa = "eth" if a == "btc" else "btc"
                        sig = trackers[a].step(row_a, other_lead_raw=trackers[oa].last_lead_raw)
                        if sig is None:
                            continue
                        sig["ts"] = ev_sec
                        sig["ws_jitter_ms"] = ws_jitter_ms
                        sig["recv_age_ms"] = recv_age_ms
                        sig["e_delta_ms"] = e_delta_ms
                        self.last_sig_info[a] = sig

                        if (not is_v3) and s1_global_on and sig["n_live"] >= min_live and abs(sig["score"]) >= thr:
                            direction = "LONG" if sig["score"] >= 0.0 else "SHORT"
                            signed_lead_bps = sig["lead_bps"] if direction == "LONG" else -sig["lead_bps"]

                            if len(delta_ring[a]) < 3 or recv_age_ms > 350 or ws_jitter_ms > max_ws_jitter_ms:
                                if len(delta_ring[a]) >= 3 and (ev_sec - self.last_low_lead_log_1s[a]) >= 10:
                                    self.last_low_lead_log_1s[a] = ev_sec
                                    det = f"recv_age={recv_age_ms}ms ws_jitter={ws_jitter_ms}ms>{max_ws_jitter_ms}ms"
                                    append_1s_audit(now, sym, direction, sig, thr, "SKIP_STALE_WS", det)
                                    print(
                                        f"[{utc_str(now)}] [1s SKIP_STALE_WS] {sym} {direction:5s} "
                                        f"score={sig['score']:+.2f} lead={sig['lead_bps']:+.1f}bp | {det}",
                                        flush=True,
                                    )
                            elif signed_lead_bps < min_lead_bps:
                                if (ev_sec - self.last_low_lead_log_1s[a]) >= 10:
                                    self.last_low_lead_log_1s[a] = ev_sec
                                    det = f"signed_lead={signed_lead_bps:+.2f}bp<{min_lead_bps:.1f}bp jitter={ws_jitter_ms}ms"
                                    append_1s_audit(now, sym, direction, sig, thr, "SKIP_LOW_LEAD", det)
                                    print(
                                        f"[{utc_str(now)}] [1s SKIP_LOW_LEAD] {sym} {direction:5s} "
                                        f"score={sig['score']:+.2f} lead={sig['lead_bps']:+.1f}bp (min={min_lead_bps:.1f}bp) "
                                        f"ws_delta={e_delta_ms}ms jitter={ws_jitter_ms}ms",
                                        flush=True,
                                    )
                            elif sig.get("liq_vetoed", False):
                                if (ev_sec - self.last_low_lead_log_1s[a]) >= 10:
                                    self.last_low_lead_log_1s[a] = ev_sec
                                    l_usd = float(sig.get("liq_same10_usd") or 0.0)
                                    append_1s_audit(now, sym, direction, sig, thr, "SKIP_LIQ_VETO", f"mark@60ms liq10=${l_usd:,.0f}")
                                    print(
                                        f"[{utc_str(now)}] [1s LIQ_VETO] {sym} {direction:5s} "
                                        f"sc={sig['score']:+.3f} ld={sig['lead_bps']:+.1f}bp liq10=${l_usd:,.0f}",
                                        flush=True,
                                    )
                            elif (ev_sec - self.last_global_1s_emit[a]) >= 3:
                                if not mark_fb_on:
                                    if (ev_sec - self.last_low_lead_log_1s[a]) >= 10:
                                        self.last_low_lead_log_1s[a] = ev_sec
                                        append_1s_audit(now, sym, direction, sig, thr, "SKIP_MARK_FALLBACK_DISABLED", f"sniper_only ws_delta={e_delta_ms}ms")
                                    continue
                                ok_f, f_det = _passes_optional_filters(sig, direction, signed_lead_bps, cfg)
                                if not ok_f:
                                    if (ev_sec - self.last_low_lead_log_1s[a]) >= 10:
                                        self.last_low_lead_log_1s[a] = ev_sec
                                        append_1s_audit(now, sym, direction, sig, thr, "SKIP_FILTER", f"mark@60ms {f_det}")
                                    continue
                                # Debounce global dispatch per 3s (per-account cooldown is strictly independent!)
                                self.last_global_1s_emit[a] = ev_sec

                                async def _fanout_1s(
                                    sym_v=sym,
                                    dir_v=direction,
                                    sig_v=dict(sig),
                                    h_v=h_1s,
                                    thr_v=thr,
                                    ts_v=now,
                                    j_ms=ws_jitter_ms,
                                    ed_ms=e_delta_ms,
                                    fd=f_det,
                                ):
                                    res = await self.dispatch_signal_parallel(
                                        engine="bot_1s",
                                        symbol=sym_v,
                                        direction=dir_v,
                                        horizon_m=h_v,
                                        score=sig_v["score"],
                                        lead_bps=sig_v["lead_bps"],
                                        med_bps=sig_v["med_bps"],
                                        perp_bps=sig_v["perp_bps"],
                                        n_live=sig_v["n_live"],
                                        idx_price=sig_v["idx"],
                                        trigger_tag="mark@60ms",
                                    )
                                    reason_s = str(res.get("reason") or "")
                                    if reason_s.startswith(("WEEKEND_", "FUNDING_")):
                                        act = f"SKIP_{reason_s.split(':', 1)[0]}"
                                        det = f"mark@60ms {reason_s} ws_delta={ed_ms}ms jitter={j_ms}ms {fd}"
                                    else:
                                        act = f"PLACED({res.get('placed', 0)}/{res.get('dispatched', 0)})"
                                        det = f"mark@60ms fanout={res.get('fanout_ms', 0)}ms ws_delta={ed_ms}ms jitter={j_ms}ms {fd}"
                                    append_1s_audit(ts_v, sym_v, dir_v, sig_v, thr_v, act, det)

                                asyncio.create_task(_fanout_1s())
                        elif sig["n_live"] >= min_live and abs(sig["score"]) >= max(0.45, thr - 0.10) and (ev_sec - self.last_near_log_1s[a]) >= 30:
                            self.last_near_log_1s[a] = ev_sec
                            direction = "LONG" if sig["score"] >= 0.0 else "SHORT"
                            append_1s_audit(now, sym, direction, sig, thr, "NEAR_THRESHOLD", f"ws_delta={e_delta_ms}ms")

                    # Record one synchronized 1s snapshot per second for warmup persistence
                    both_sec = min(last_eval_sec["btc"], last_eval_sec["eth"])
                    if both_sec > last_ring_sec:
                        last_ring_sec = both_sec
                        ring.append(state.snapshot_row(both_sec))
                    elif cur_sec > last_ring_sec + 1:
                        last_ring_sec = cur_sec
                        ring.append(state.snapshot_row(cur_sec))

                    # Step QuietMicroV3Tracker strictly once per second using consumed sidecar accumulators
                    if is_v3 and v3_feed is not None:
                        v3_sec = both_sec if both_sec > last_v3_sec else (cur_sec if cur_sec > last_v3_sec else 0)
                        if v3_sec > last_v3_sec:
                            last_v3_sec = v3_sec
                            row_v3 = v3_feed.consume_second_row(v3_sec, state.snapshot_row(v3_sec))
                            v3_ring.append(row_v3)
                            v3_max_ld = float(cfg.get("shadow_1s_max_abs_lead_bps") if cfg.get("shadow_1s_max_abs_lead_bps") is not None else 5.0)
                            for a_v in ("btc", "eth"):
                                tr_v = v3_trackers[a_v]
                                tr_v.score_thr = thr
                                tr_v.max_abs_lead_bps = v3_max_ld
                                tr_v.horizon_m = h_1s
                                tr_v.step(row_v3)

                    if now - last_mkt_write >= 2.0:
                        last_mkt_write = now
                        row = state.snapshot_row(cur_sec)
                        blk_code, blk_detail = check_trading_schedule_blackout(now, 0, cfg)
                        v3_b_sc = float(v3_trackers["btc"].last_score) if (is_v3 and np.isfinite(v3_trackers["btc"].last_score)) else 0.0
                        v3_e_sc = float(v3_trackers["eth"].last_score) if (is_v3 and np.isfinite(v3_trackers["eth"].last_score)) else 0.0
                        self.store.set_kv("market", {
                            "ts": cur_sec,
                            "btc_idx": None if not np.isfinite(row["btc_idx"]) else round(float(row["btc_idx"]), 4),
                            "eth_idx": None if not np.isfinite(row["eth_idx"]) else round(float(row["eth_idx"]), 4),
                            "btc_n_live": int(row["btc_n_const_live"]),
                            "eth_n_live": int(row["eth_n_const_live"]),
                            "btc_score": round(v3_b_sc if is_v3 else float(self.last_sig_info.get("btc", {}).get("score", 0.0)), 4),
                            "eth_score": round(v3_e_sc if is_v3 else float(self.last_sig_info.get("eth", {}).get("score", 0.0)), 4),
                            "v3_btc_score": round(v3_b_sc, 4) if is_v3 else None,
                            "v3_eth_score": round(v3_e_sc, 4) if is_v3 else None,
                            "v3_btc_pillars": int(v3_trackers["btc"].last_n_pillars) if is_v3 else 0,
                            "v3_eth_pillars": int(v3_trackers["eth"].last_n_pillars) if is_v3 else 0,
                            "v3_warm_rows": len(v3_ring) if is_v3 else 0,
                            "v7_ready": bool(self.v7_status.get("ready", False)),
                            "v7_threshold_pct": self.v7_status.get("threshold_pct"),
                            "v7_top_conf_pct": self.v7_status.get("top_conf_pct"),
                            "v7_eval_ms": self.v7_status.get("eval_ms"),
                            "v7_updated_ts": self.v7_status.get("updated_ts", 0),
                            "shadow_1s_threshold": thr,
                            "shadow_1s_min_lead_bps": min_lead_bps,
                            "shadow_1s_tracker_version": s1_ver,
                            "schedule_blocked": bool(blk_code),
                            "schedule_code": blk_code,
                            "schedule_detail": blk_detail,
                            "uptime_sec": cur_sec - self.started_ts,
                        })

                    if now - last_warmup_save >= 120.0:
                        last_warmup_save = now
                        save_warmup_jsonl(WARMUP_PATH, list(ring))
                        if is_v3 and v3_ring:
                            save_v3_warmup_jsonl(WARMUP_V3_PATH, list(v3_ring))

                    if now - last_hb >= 60.0:
                        last_hb = now
                        row = state.snapshot_row(cur_sec)
                        b_px = row["btc_idx"] if np.isfinite(row["btc_idx"]) else 0.0
                        e_px = row["eth_idx"] if np.isfinite(row["eth_idx"]) else 0.0
                        b_lag = int(self.last_sig_info.get("btc", {}).get("e_delta_ms", 0))
                        e_lag = int(self.last_sig_info.get("eth", {}).get("e_delta_ms", 0))
                        acc_summary = " | ".join(
                            f"{rt.slug}:{'ON' if rt.acc.get('enabled') else 'OFF'}(bal={rt.effective_balance():.1f}U,open={len(rt.ongoing_rows)},v7={int(rt.acc.get('v7_enabled',0))},1s={int(bool(rt.acc.get('shadow_1s_enabled',0)))})"
                            for rt in self.runtimes.values()
                        )
                        blk_code, _ = check_trading_schedule_blackout(now, 0, cfg)
                        sched_tag = f" | [NO_ORDER:{blk_code}]" if blk_code else ""
                        if is_v3:
                            max_ld_hb = float(cfg.get("shadow_1s_max_abs_lead_bps") if cfg.get("shadow_1s_max_abs_lead_bps") is not None else 5.0)
                            pb_n = int(v3_trackers["btc"].last_n_pillars)
                            pe_n = int(v3_trackers["eth"].last_n_pillars)
                            sb = v3_trackers["btc"].last_score
                            se = v3_trackers["eth"].last_score
                            sb_s = f"{sb:+.2f}" if np.isfinite(sb) else "nan"
                            se_s = f"{se:+.2f}" if np.isfinite(se) else "nan"
                            s1_mode_tag = (
                                f"1sV3>={thr:.2f}&|ld|<={max_ld_hb:.0f}bp({h_1s}m,{pb_n}/{pe_n}p,B:{sb_s}/E:{se_s})"
                                if s1_global_on
                                else f"1sV3:OFF(>={thr:.2f}&|ld|<={max_ld_hb:.0f}bp)"
                            )
                        else:
                            s1_mode_tag = (
                                f"1sV2.3>={thr:.2f}&{min_lead_bps:.0f}bp({'sniper+mark' if mark_fb_on else 'sniper'})"
                                if s1_global_on
                                else f"1sV2.3:OFF(>={thr:.2f}&{min_lead_bps:.0f}bp)"
                            )
                        t10_s = self.v7_status.get("threshold_10m_pct", self.v7_status.get("threshold_pct", "-"))
                        t30_s = self.v7_status.get("threshold_30m_pct")
                        v8_thr_lbl = f"10m:{t10_s}%/30m:{t30_s}%" if t30_s is not None else f"{t10_s}%"
                        print(
                            f"[{utc_str(now)}] [HUB HB] BTC={b_px:.2f}({row['btc_n_const_live']}/8,{b_lag}ms) ETH={e_px:.2f}({row['eth_n_const_live']}/8,{e_lag}ms) "
                            f"| {s1_mode_tag} | V8.3={v8_thr_lbl}({self.v7_status.get('eval_ms', '-')}ms){sched_tag} | {acc_summary}",
                            flush=True,
                        )
            finally:
                save_warmup_jsonl(WARMUP_PATH, list(ring))
                if is_v3 and v3_ring:
                    save_v3_warmup_jsonl(WARMUP_V3_PATH, list(v3_ring))
                await gw_runner.cleanup()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


def main() -> None:
    store = HubStore(DB_PATH)
    try:
        hub = MultiAccountHub(store)
        asyncio.run(hub.run())
    except KeyboardInterrupt:
        print("\nLimeEvent Hub stopped cleanly.", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
