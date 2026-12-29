"""
24/7 Test Server Dual-Track 1m + 1s Champion vs Challenger Paper-Trading Arena (isolated test node).

HARD SAFETY LOCK:
  - Pure simulation ONLY (`Paper5SlotAccount`): imports ZERO Binance order-placement clients,
    ZERO credentials, ZERO keys, ZERO production endpoints!
  - Runs Track A (Champion: active production V8.1 `:00.06s` 10/30/60m + 1s V2.1 DynWt @ T.870s)
    and Track B (Challenger: V8.2 `meta_blend_epi_s15` 10/30m + live L2 `prem_open` parity fix +
    `reserve_slots_for_1s=2` + 1s V2.3 Vol-Ignition / Spot-Perp-Sync / Multi-Scale Anti-Chase &
    Cross-Exch Liquidation Climax Veto @ T.840s)
    simultaneously on the EXACT SAME live 8-exchange WebSocket + REST streams!
  - Enforces exact Binance `max_open_orders = 5` FIFO slot cap, per-stream cooldown,
    10m 80% / 30m&60m 85% payout, and tie == LOSS on BOTH tracks.
  - Audits EVERY trade simultaneously across FOUR real official `@markPrice@1s` lock-in latencies:
      * `+0s`, `+1s`, `+2s`, `+3s` (where `+1s` matches event-driven Binance order lock-in!).

Outputs under `/opt/lime_event_test/data/arena/`:
  - `arena_summary.json`     : Live side-by-side Champion vs Challenger scoreboard (updated every 15s)
  - `champion_trades.csv`    : Settled Champion trades with +0s/+1s/+2s/+3s audit
  - `challenger_trades.csv`  : Settled Challenger trades with +0s/+1s/+2s/+3s audit
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import PAYOUT_BY_HORIZON, STAKE_PER_TRADE, SYMBOLS
from feeds_1s import (
    ALL_GAP_VENUES,
    CONST_VENUES,
    DynamicV2AssetTracker,
    DynamicV22AssetTracker,
    DynamicV23AssetTracker,
    OnlineAssetTracker,
    Shadow1sFeedState,
    load_warmup_jsonl,
    poll_mexc_bbo,
    save_warmup_jsonl,
    utc_str,
    ws_binance_futures_mark,
    ws_binance_spot,
    ws_bitget,
    ws_bybit,
    ws_coinbase,
    ws_gateio,
    ws_kucoin,
    ws_okx,
)
from features import (
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
)
from models_core import DualRepSuperEnsemble

# Import shared 1m state/REST helpers from hub_v7_engine (read-only market data ONLY, zero trading!)
from hub_v7_engine import (
    DEPTH_BANDS,
    FAPI_REST,
    MP_SPECS,
    CausalAdaptiveThreshold,
    LiveMultiSourceState,
    backfill_7d_macro_klines,
    binance_ws_depth_loop,
    binance_ws_market_loop,
    evaluate_v7_sync,
    patch_long_horizon_macro_features,
    refresh_1s_spot_micro,
    refresh_binance_core_klines,
    refresh_clock_and_funding,
    refresh_external_constituents,
    refresh_metrics_and_depth,
    refresh_multipair,
    rest_get,
)

# Optional V8 challenger modules
try:
    from features_v8 import (
        build_v8_extra_features,
        build_v8_forward_magnitude_features,
        build_v8_gbdt_features,
        build_v8_linear_features,
    )
    from fast_eval_engine import (
        extract_phase_a_context,
        fast_predict_head_logits_pair,
        patch_phase_b_exact,
    )
    from v8_model_bundle import V8SuperEnsemble
    HAS_V8 = True
except Exception as _v8_err:
    print(f"[Arena] V8 modules unavailable ({_v8_err}), running V7.1 fallback on Challenger.", flush=True)
    HAS_V8 = False

ARENA_DIR = BASE_DIR / "data" / "arena"
ARENA_DIR.mkdir(parents=True, exist_ok=True)
WARMUP_1S_PATH = BASE_DIR / "data" / "warmup_1s.jsonl"
DEP_CACHE_PATH = ARENA_DIR / "v7_dep_cache.json"
CHAMP_AUDIT_PATH = ARENA_DIR / "champion_v7_audit.csv"
CHAMP_MODEL_DIR = BASE_DIR / "models_champion"
CHALL_MODEL_DIR = BASE_DIR / "models_challenger"
CHALL_CFG_PATH = BASE_DIR / "challenger_config.json"
EPS = 1e-12


def load_arena_dep_cache(state: LiveMultiSourceState, cur_min: int) -> int:
    if not DEP_CACHE_PATH.exists():
        return 0
    loaded = 0
    try:
        data = json.loads(DEP_CACHE_PATH.read_text(encoding="utf-8"))
        for sym in SYMBOLS:
            sym_map = data.get(sym) or {}
            for m_str, vals in sym_map.items():
                m = int(m_str)
                if cur_min - 180 <= m <= cur_min and isinstance(vals, dict):
                    state.rows[sym][m].update({k: float(v) for k, v in vals.items() if v is not None})
                    loaded += 1
        s1_map = data.get("s1_rows") or {}
        for m_str, vals in s1_map.items():
            m = int(m_str)
            if cur_min - 90 <= m <= cur_min and isinstance(vals, dict):
                state.s1_rows[m].update({k: float(v) for k, v in vals.items() if v is not None})
    except Exception:
        pass
    return loaded


def save_arena_dep_cache(state: LiveMultiSourceState, cur_min: int) -> None:
    try:
        out: dict[str, Any] = {s: {} for s in SYMBOLS}
        dep_keys = [f"dep_{side}{tag}" for tag, _ in DEPTH_BANDS for side in ("bid", "ask")]
        for sym in SYMBOLS:
            for m, r in state.rows[sym].items():
                if cur_min - 150 <= m <= cur_min and "dep_bid02" in r:
                    out[sym][str(m)] = {k: float(r[k]) for k in dep_keys if k in r and np.isfinite(r[k])}
        out["s1_rows"] = {
            str(m): {k: float(v) for k, v in r.items() if np.isfinite(v)}
            for m, r in state.s1_rows.items()
            if cur_min - 60 <= m <= cur_min and r
        }
        tmp = DEP_CACHE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        os.replace(tmp, DEP_CACHE_PATH)
    except Exception:
        pass


def append_champ_v7_audit(eval_ts: float, sg: dict[str, Any], threshold: float, status: str, eval_ms: float) -> None:
    try:
        new_file = not CHAMP_AUDIT_PATH.exists()
        with CHAMP_AUDIT_PATH.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow([
                    "eval_time_utc", "symbol", "horizon_m", "direction", "entry_price",
                    "raw_z", "epi_mult", "vol_mult", "prob_up", "confidence", "threshold",
                    "status", "eval_ms",
                ])
            w.writerow([
                utc_str(eval_ts), sg["symbol"], sg["horizon"], sg["direction"],
                f"{sg['entry_price']:.4f}", f"{sg.get('raw_z', 0.0):.5f}",
                f"{sg.get('epi_mult', 1.0):.4f}", f"{sg.get('vol_mult', 1.0):.4f}",
                f"{sg['prob_up']:.5f}", f"{sg['confidence']:.5f}", f"{threshold:.5f}",
                status, f"{eval_ms:.0f}",
            ])
    except Exception:
        pass


# DynamicV2AssetTracker is imported directly from feeds_1s so Test Arena & Prod stay 100% identical!


async def refresh_v8_cross_venue(
    session: aiohttp.ClientSession,
    v8_rows: dict[int, dict[str, float]],
    limit: int = 4,
    fetch_dvol: bool = False,
    timeout_s: float = 4.0,
) -> None:
    """Fetch clean V8 cross-venue 1m candles (byb_spot, byb_perp, okx_swap) + hourly Deribit DVOL (NO cb_usdt!)."""
    async def one_asset(asset: str):
        a = asset.lower()
        try:
            u_bs = f"https://api.bybit.com/v5/market/kline?category=spot&symbol={asset}USDT&interval=1&limit={min(limit, 1000)}"
            js = await rest_get(session, u_bs, timeout_s)
            for r in ((js.get("result") or {}).get("list") or []):
                m = int(r[0]) // 60000
                v8_rows[m][f"byb_spot_{a}_high"] = float(r[2])
                v8_rows[m][f"byb_spot_{a}_low"] = float(r[3])
                v8_rows[m][f"byb_spot_{a}_close"] = float(r[4])
                v8_rows[m][f"byb_spot_{a}_qv"] = float(r[6])
        except Exception:
            pass
        try:
            u_bp = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={asset}USDT&interval=1&limit={min(limit, 1000)}"
            js = await rest_get(session, u_bp, timeout_s)
            for r in ((js.get("result") or {}).get("list") or []):
                m = int(r[0]) // 60000
                v8_rows[m][f"byb_perp_{a}_high"] = float(r[2])
                v8_rows[m][f"byb_perp_{a}_low"] = float(r[3])
                v8_rows[m][f"byb_perp_{a}_close"] = float(r[4])
                v8_rows[m][f"byb_perp_{a}_qv"] = float(r[6])
        except Exception:
            pass
        try:
            u_os = f"https://www.okx.com/api/v5/market/candles?instId={asset}-USDT-SWAP&bar=1m&limit={min(limit, 300)}"
            js = await rest_get(session, u_os, timeout_s)
            for r in (js.get("data") or []):
                m = int(r[0]) // 60000
                v8_rows[m][f"okx_swap_{a}_high"] = float(r[2])
                v8_rows[m][f"okx_swap_{a}_low"] = float(r[3])
                v8_rows[m][f"okx_swap_{a}_close"] = float(r[4])
                v8_rows[m][f"okx_swap_{a}_qv"] = float(r[7])
        except Exception:
            pass
        if fetch_dvol:
            try:
                now_ms = int(time.time() * 1000)
                st_ms = now_ms - 48 * 3600 * 1000
                u_dv = (
                    f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
                    f"?currency={asset}&resolution=3600&start_timestamp={st_ms}&end_timestamp={now_ms}"
                )
                js = await rest_get(session, u_dv, 6.0)
                for r in ((js.get("result") or {}).get("data") or []):
                    # Align hourly DVOL strictly to hour close (+59m) matching historical cache causality!
                    m_close = int(r[0]) // 60000 + 59
                    v8_rows[m_close][f"dvol_{a}_close"] = float(r[4])
                    v8_rows[m_close][f"dvol_{a}_hl"] = max(0.0, float(r[2]) - float(r[3]))
            except Exception:
                pass

    await asyncio.gather(one_asset("BTC"), one_asset("ETH"))


def v8_df_from_store(v8_rows: dict[int, dict[str, float]], up_to_min: int, max_minutes: int = 1650) -> pd.DataFrame:
    if not v8_rows:
        return pd.DataFrame()
    lo = up_to_min - max_minutes
    mins = [m for m in v8_rows if lo <= m <= up_to_min]
    if not mins:
        return pd.DataFrame()
    grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
    df = pd.DataFrame([v8_rows.get(m, {}) for m in grid], index=grid, dtype=np.float32)
    # Forward fill hourly DVOL up to 90m and 1m candles up to 5m
    dvol_cols = [c for c in df.columns if c.startswith("dvol_")]
    other_cols = [c for c in df.columns if not c.startswith("dvol_")]
    if dvol_cols:
        df[dvol_cols] = df[dvol_cols].ffill(limit=90)
    if other_cols:
        df[other_cols] = df[other_cols].ffill(limit=5)
    return df


@dataclass
class PendingPaperOrder:
    order_id: str
    track: str
    engine: str
    symbol: str
    direction: str
    horizon_m: int
    payout: float
    stake: float
    fire_ts: float
    fire_sec: int
    signal_sec: int
    trigger_idx: float
    score: float
    lead_bps: float
    eval_ms: float
    entry_px: dict[int, float] = field(default_factory=dict)
    settle_px: dict[int, float] = field(default_factory=dict)

    @property
    def expire_sec_slot(self) -> int:
        return self.fire_sec + 1 + self.horizon_m * 60


class Paper5SlotAccount:
    """Strict 1:1 Binance Event Contract 5-Slot FIFO Paper Account with Multi-Latency (+0/+1/+2/+3s) Settlement."""

    def __init__(
        self,
        name: str,
        csv_path: Path,
        *,
        max_open_orders: int = 5,
        max_slots_by_horizon: dict[int, int] | None = None,
        reserve_slots_for_10m: int = 0,
        reserve_slots_for_1s: int = 0,
        v7_cooldown_sec: int = 120,
        v7_cross_horizon_cooldown_sec: int = 0,
        s1_cooldown_sec: int = 180,
        same_dir_only_per_sym: bool = False,
        label: str = "",
    ):
        self.name = name
        self.label = label or name
        self.csv_path = csv_path
        self.max_open_orders = max_open_orders
        self.max_slots_by_horizon = max_slots_by_horizon or {}
        self.reserve_slots_for_10m = reserve_slots_for_10m
        self.reserve_slots_for_1s = reserve_slots_for_1s
        self.v7_cooldown_sec = v7_cooldown_sec
        self.v7_cross_horizon_cooldown_sec = v7_cross_horizon_cooldown_sec
        self.s1_cooldown_sec = s1_cooldown_sec
        self.same_dir_only_per_sym = same_dir_only_per_sym

        self.open_orders: list[PendingPaperOrder] = []
        self.last_fire_v7: dict[tuple[str, int], float] = {}
        self.last_fire_v7_asset_dir: dict[tuple[str, str], float] = {}
        self.last_fire_1s: dict[str, float] = {}
        self.sniper_opened = 0
        self.seq = 0
        self.started_ts = time.time()
        self.rej_slot = 0
        self.rej_resv_1s = 0
        self.rej_cd = 0
        self.rej_hcap = 0
        self.rej_veto = 0
        self.rej_liq_veto = 0
        self.eval_ms_hist: deque[float] = deque(maxlen=200)
        self.trigger_phase_ms_hist: deque[float] = deque(maxlen=200)

        self.stats: dict[str, Any] = {
            "opened": 0,
            "settled": 0,
            "longs": 0,
            "by_engine": {"bot_v7": {"n": 0, "w1": 0, "pnl1": 0.0}, "bot_1s": {"n": 0, "w1": 0, "pnl1": 0.0}},
            "by_delay": {f"d{d}": {"wins": 0, "losses": 0, "pnl": 0.0, "slip_sum": 0.0} for d in (0, 1, 2, 3)},
        }
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "order_id", "fire_utc", "fire_phase_ms", "engine", "symbol", "direction", "horizon_m",
                    "score", "lead_bps", "eval_ms", "trigger_idx",
                    "ep0", "sp0", "w0", "ep1", "sp1", "w1", "slip1_bp",
                    "ep2", "sp2", "w2", "slip2_bp", "ep3", "sp3", "w3",
                ])

    def _active_slot_orders(self, now_sec: int) -> list[PendingPaperOrder]:
        return [o for o in self.open_orders if o.expire_sec_slot > now_sec]

    def record_eval_latency(self, eval_ms: float, phase_ms: float) -> None:
        self.eval_ms_hist.append(float(eval_ms))
        self.trigger_phase_ms_hist.append(float(phase_ms))

    def try_place(
        self,
        *,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        lead_bps: float,
        trigger_idx: float,
        eval_ms: float = 0.0,
        trigger_tag: str = "",
        signal_sec: int | None = None,
        idx_ring: dict[str, dict[int, float]] | None = None,
    ) -> tuple[bool, str]:
        now = time.time()
        now_sec = int(now)
        sig_sec = int(signal_sec) if signal_sec is not None else now_sec
        active = self._active_slot_orders(now_sec)

        if engine == "bot_v7":
            if (now - self.last_fire_v7.get((symbol, horizon_m), 0.0)) < self.v7_cooldown_sec:
                self.rej_cd += 1
                return False, "cooldown"
            if self.v7_cross_horizon_cooldown_sec > 0 and (
                now - self.last_fire_v7_asset_dir.get((symbol, direction), 0.0)
            ) < self.v7_cross_horizon_cooldown_sec:
                self.rej_cd += 1
                return False, f"cross_horizon_cd({self.v7_cross_horizon_cooldown_sec}s)"
        else:
            if (now - self.last_fire_1s.get(symbol, 0.0)) < self.s1_cooldown_sec:
                self.rej_cd += 1
                return False, "cooldown"

        if len(active) >= self.max_open_orders:
            self.rej_slot += 1
            return False, "max_open_5"

        if engine == "bot_v7" and self.reserve_slots_for_1s > 0:
            open_v7 = sum(1 for o in active if o.engine == "bot_v7")
            if open_v7 >= max(1, self.max_open_orders - self.reserve_slots_for_1s):
                self.rej_resv_1s += 1
                return False, f"reserve_for_1s(v7:{open_v7})"

        if self.reserve_slots_for_10m > 0 and horizon_m > 10:
            slow_n = sum(1 for o in active if o.horizon_m > 10)
            if slow_n >= (self.max_open_orders - self.reserve_slots_for_10m):
                self.rej_hcap += 1
                return False, "reserve_10m"

        if horizon_m in self.max_slots_by_horizon:
            h_n = sum(1 for o in active if o.horizon_m == horizon_m)
            if h_n >= self.max_slots_by_horizon[horizon_m]:
                self.rej_hcap += 1
                return False, f"hcap_{horizon_m}m"

        if self.same_dir_only_per_sym:
            if any(o.symbol == symbol and o.direction != direction for o in active):
                self.rej_veto += 1
                return False, "opp_dir_open"

        self.seq += 1
        oid = f"{self.name}_{self.seq:05d}"
        pay = PAYOUT_BY_HORIZON.get(horizon_m, 0.80)
        order = PendingPaperOrder(
            order_id=oid, track=self.name, engine=engine, symbol=symbol, direction=direction,
            horizon_m=horizon_m, payout=pay, stake=STAKE_PER_TRADE,
            fire_ts=now, fire_sec=now_sec, signal_sec=sig_sec, trigger_idx=trigger_idx,
            score=score, lead_bps=lead_bps, eval_ms=eval_ms,
        )
        # Align ep0 strictly to `ring[fire_sec]` so every delay d in (0,1,2,3) enforces exact
        # `settle_sec - entry_sec == horizon_m * 60` (eliminating 601s/602s drift if V8.2 slips past :01.000s!).
        # If `fire_sec` has not arrived in `idx_ring` yet (e.g., at :01.005 before @markPrice@1s arrives),
        # leave `entry_px[0]` unset so `on_second_tick` fills it from `ring[fire_sec]` moments later.
        a_key = "eth" if symbol.startswith("ETH") else "btc"
        ring_a = idx_ring.get(a_key) if idx_ring is not None else None
        if ring_a is not None and now_sec in ring_a:
            order.entry_px[0] = float(ring_a[now_sec])
        elif sig_sec == now_sec:
            order.entry_px[0] = trigger_idx
        self.open_orders.append(order)
        self.stats["opened"] += 1
        if engine == "bot_v7":
            self.last_fire_v7[(symbol, horizon_m)] = now
            self.last_fire_v7_asset_dir[(symbol, direction)] = now
        else:
            self.last_fire_1s[symbol] = now
            if trigger_tag.startswith("sniper"):
                self.sniper_opened += 1
        t_lbl = f" trig={trigger_tag}" if trigger_tag else ""
        lag_lbl = f" sig_lag={now_sec - sig_sec}s" if now_sec != sig_sec else ""
        print(
            f"[{utc_str(now)}] [{self.name.upper():10s}][{engine:6s}] {symbol} {horizon_m:2d}m {direction:5s} "
            f"sc={score:+.4f} lead={lead_bps:+.1f}bp idx={trigger_idx:.2f} open={len(active)+1}/5 "
            f"eval={eval_ms:.0f}ms phase={(now%60)*1000:.0f}ms{t_lbl}{lag_lbl}",
            flush=True,
        )
        return True, oid

    def on_second_tick(self, sec_ts: int, idx_ring: dict[str, dict[int, float]]) -> None:
        still_open: list[PendingPaperOrder] = []
        for o in self.open_orders:
            ring = idx_ring["eth" if o.symbol.startswith("ETH") else "btc"]
            h_sec = o.horizon_m * 60
            for d in (0, 1, 2, 3):
                e_t = o.fire_sec + d
                s_t = e_t + h_sec
                if d not in o.entry_px and e_t in ring:
                    o.entry_px[d] = ring[e_t]
                if d not in o.settle_px and s_t in ring:
                    o.settle_px[d] = ring[s_t]
            if (3 in o.settle_px and 1 in o.entry_px) or (sec_ts >= o.fire_sec + h_sec + 15):
                self._finalize_order(o)
            else:
                still_open.append(o)
        self.open_orders = still_open

    def _finalize_order(self, o: PendingPaperOrder) -> None:
        is_l = o.direction == "LONG"
        self.stats["settled"] += 1
        if is_l:
            self.stats["longs"] += 1

        res_d: dict[int, tuple[float, float, int, float]] = {}
        for d in (0, 1, 2, 3):
            ep = o.entry_px.get(d, o.trigger_idx)
            sp = o.settle_px.get(d, o.settle_px.get(1, o.settle_px.get(0, ep)))
            win = int((sp > ep) if is_l else (sp < ep))
            slip = ((ep - o.trigger_idx) / o.trigger_idx * 10000.0) if is_l else ((o.trigger_idx - ep) / o.trigger_idx * 10000.0)
            res_d[d] = (ep, sp, win, slip)
            bd = self.stats["by_delay"][f"d{d}"]
            if win:
                bd["wins"] += 1
                bd["pnl"] += o.stake * o.payout
            else:
                bd["losses"] += 1
                bd["pnl"] -= o.stake
            bd["slip_sum"] += slip

        be = self.stats["by_engine"].setdefault(o.engine, {"n": 0, "w1": 0, "pnl1": 0.0})
        be["n"] += 1
        be["w1"] += res_d[1][2]
        be["pnl1"] += (o.stake * o.payout) if res_d[1][2] else (-o.stake)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                o.order_id, utc_str(o.fire_ts), round((o.fire_ts % 60.0) * 1000.0, 1),
                o.engine, o.symbol, o.direction, o.horizon_m,
                round(o.score, 5), round(o.lead_bps, 2), round(o.eval_ms, 1), round(o.trigger_idx, 4),
                round(res_d[0][0], 4), round(res_d[0][1], 4), res_d[0][2],
                round(res_d[1][0], 4), round(res_d[1][1], 4), res_d[1][2], round(res_d[1][3], 2),
                round(res_d[2][0], 4), round(res_d[2][1], 4), res_d[2][2], round(res_d[2][3], 2),
                round(res_d[3][0], 4), round(res_d[3][1], 4), res_d[3][2],
            ])

    def summary_dict(self) -> dict[str, Any]:
        elapsed_d = max((time.time() - self.started_ts) / 86400.0, 1e-4)
        s = self.stats["settled"]
        out_delays = {}
        for d in (0, 1, 2, 3):
            bd = self.stats["by_delay"][f"d{d}"]
            n = bd["wins"] + bd["losses"]
            out_delays[f"+{d}s"] = {
                "wins": bd["wins"], "losses": bd["losses"],
                "wr_pct": round(bd["wins"] / n * 100.0, 2) if n > 0 else 0.0,
                "pnl": round(bd["pnl"], 2),
                "roi_pct": round(bd["pnl"] / (n * STAKE_PER_TRADE) * 100.0, 2) if n > 0 else 0.0,
                "avg_slip_bp": round(bd["slip_sum"] / n, 2) if n > 0 else 0.0,
            }
        return {
            "track": self.name,
            "label": self.label,
            "elapsed_hours": round(elapsed_d * 24.0, 3),
            "opened": self.stats["opened"],
            "sniper_opened": self.sniper_opened,
            "open_now": len(self._active_slot_orders(int(time.time()))),
            "settled": s,
            "projected_per_day": round(self.stats["opened"] / elapsed_d, 1),
            "long_pct": round(self.stats["longs"] / s * 100.0, 1) if s > 0 else 50.0,
            "rej_slot": self.rej_slot,
            "rej_resv_1s": self.rej_resv_1s,
            "rej_cd": self.rej_cd,
            "rej_hcap": self.rej_hcap,
            "rej_veto": self.rej_veto,
            "rej_liq_veto": self.rej_liq_veto,
            "avg_v7_eval_ms": round(float(np.mean(self.eval_ms_hist)), 1) if self.eval_ms_hist else 0.0,
            "avg_v7_phase_ms": round(float(np.mean(self.trigger_phase_ms_hist)), 1) if self.trigger_phase_ms_hist else 0.0,
            "by_engine": self.stats["by_engine"],
            "by_delay": out_delays,
        }


def l2_impact_mid(book, imn_usd: float = 25000.0) -> float:
    """Strictly mirror-antisymmetric Futures impact mid (`0.5*(impact_bid + impact_ask)`) from LocalL2OrderBook (<0.1ms)."""
    if book is None or not getattr(book, "ready", False) or not book.bids or not book.asks:
        return float("nan")
    try:
        bids = sorted(book.bids.items(), key=lambda kv: -kv[0])
        asks = sorted(book.asks.items(), key=lambda kv: kv[0])
        if not bids or not asks:
            return float("nan")

        def _vwap(levels):
            rem = imn_usd
            notl_sum = 0.0
            qty_sum = 0.0
            for p, q in levels:
                if p <= 0.0 or q <= 0.0:
                    continue
                lv_usd = p * q
                take = min(rem, lv_usd)
                notl_sum += take
                qty_sum += take / p
                rem -= take
                if rem <= 1e-6:
                    break
            if qty_sum > 0.0:
                return notl_sum / qty_sum
            return float(levels[0][0])

        ib = _vwap(bids)
        ia = _vwap(asks)
        if np.isfinite(ib) and np.isfinite(ia) and ib > 0.0 and ia > 0.0:
            return 0.5 * (ib + ia)
        return 0.5 * (float(bids[0][0]) + float(asks[0][0]))
    except Exception:
        return float("nan")


def load_challenger_cfg() -> dict[str, Any]:
    default = {
        "champion_label": "V8.1 + 1s V2.1 @ T.870s",
        "challenger_label": "V8.2 + 1s V2.3 @ T.840s",
        # Track B (Challenger: V8.2 + 1s V2.3)
        "s1_tracker_version": "v23",
        "s1_w_perp": 0.50,
        "s1_c_chase": 0.22,
        "s1_c_perp_ex": 0.0,
        "s1_vol_exp_pow": 0.35,
        "s1_score_thr": 0.85,
        "s1_min_lead_bps": 8.0,
        "s1_min_unanimous": 0.0,
        "s1_cooldown_sec": 120,
        "s1_liq_veto_usd": 50000.0,
        "s1_sniper_enabled": True,
        "s1_sniper_fire_ms": 840,
        "s1_sniper_max_bbo_age_ms": 250,
        "v8_horizons": [10, 30],
        "v8_meta_mode": "meta_blend_epi_s15",
        "v8_meta_blend_alpha": 0.50,
        "v8_live_prem_parity_fix": True,
        "v8_adaptive_daily": 70,
        "v8_adaptive_window_hours": 48,
        "v8_min_threshold": 0.585,
        "v8_fallback_threshold": 0.585,
        "v8_max_slots_by_horizon": {"30": 1},
        "v8_cross_horizon_cooldown_sec": 600,
        "v8_reserve_slots_for_10m": 0,
        "v8_reserve_slots_for_1s": 2,
        "dual_veto_shadow_thr": -0.15,
        "same_dir_only_per_sym": False,
    }
    if CHALL_CFG_PATH.exists():
        try:
            default.update(json.loads(CHALL_CFG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return default


async def backfill_24h_metrics_and_mp(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    timeout_s: float = 15.0,
) -> None:
    """
    Bootstrap full 24h+ 5m Futures metrics (`limit=300` = 1,500m) and 1,000m multipair klines
    so Test Champion matches a 24h+ warm Prod engine from minute 1 (zero cold-start lag on
    6h/24h OI, Long/Short ratio, and cross-pair rolling z-scores).
    """
    async def one_met(sym: str):
        try:
            oi, ta, tp, gl, tk = await asyncio.gather(
                rest_get(session, f"{FAPI_REST}/futures/data/openInterestHist?symbol={sym}&period=5m&limit=300", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortAccountRatio?symbol={sym}&period=5m&limit=300", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortPositionRatio?symbol={sym}&period=5m&limit=300", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=300", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=300", timeout_s),
            )
            for x in oi:
                m = int(x["timestamp"]) // 60000 + 4
                state.rows[sym][m]["met_oi"] = float(x["sumOpenInterest"])
                state.rows[sym][m]["met_oi_val"] = float(x["sumOpenInterestValue"])
            for x in ta:
                state.rows[sym][int(x["timestamp"]) // 60000 + 4]["met_top_acct_ls"] = float(x["longShortRatio"])
            for x in tp:
                state.rows[sym][int(x["timestamp"]) // 60000 + 4]["met_top_pos_ls"] = float(x["longShortRatio"])
            for x in gl:
                state.rows[sym][int(x["timestamp"]) // 60000 + 4]["met_global_ls"] = float(x["longShortRatio"])
            for x in tk:
                state.rows[sym][int(x["timestamp"]) // 60000 + 4]["met_taker_ls"] = float(x["buySellRatio"])
        except Exception:
            pass

    async def one_mp(sym: str, base_u: str, pref: str):
        try:
            kl = await rest_get(session, f"{base_u}?symbol={sym}&interval=1m&limit=1000", timeout_s)
            for r in kl:
                m = int(r[0]) // 60000
                state.mp_rows[m].update({
                    f"{pref}_open": float(r[1]), f"{pref}_close": float(r[4]),
                    f"{pref}_quote_volume": float(r[7]), f"{pref}_taker_buy_quote_volume": float(r[10]),
                })
        except Exception:
            pass

    await asyncio.gather(
        *(one_met(s) for s in SYMBOLS),
        *(one_mp(s, u, p) for s, u, p in MP_SPECS),
    )


def prepare_v8_phase_a_sync(
    state: LiveMultiSourceState,
    v8_rows: dict[int, dict[str, float]],
    target_min: int,
    state_1s: Shadow1sFeedState,
) -> dict[str, Any] | None:
    """
    Attack #1 Phase A (runs off-critical-path at `:48s`!):
    Pre-builds full 1,650-row V8 feature tables + scalar `pre_ctx` baselines for `target_min`!
    Tracks EVERY transient key injected into `target_min` (even when `target_min` already exists
    due to 5m `+4m` metrics at `:x4`/`:x9`!) and restores exact prior state in `finally` so
    `state` stays 100% untainted for Champion parity with Prod.
    """
    prev_m = target_min - 1
    added_sym_keys: list[tuple[str, str]] = []
    added_mp_keys: list[str] = []
    sym_was_absent = {sym: (target_min not in state.rows[sym]) for sym in ("BTCUSDT", "ETHUSDT")}
    mp_was_absent = target_min not in state.mp_rows
    try:
        # Ensure placeholder row at target_min exists using latest live WS prices
        for sym, a in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            r_prev = state.rows[sym].get(prev_m, {})
            idx_now = float(state_1s.fut_idx.get(a) or r_prev.get("idx_close") or 0.0)
            mark_now = float(state_1s.fut_mark.get(a) or r_prev.get("mark_close") or idx_now)
            prem_now = (mark_now / idx_now - 1.0) if (idx_now > 0.0 and np.isfinite(mark_now)) else float(r_prev.get("prem_close") or 0.0)
            if not np.isfinite(idx_now) or idx_now <= 0.0:
                return None
            row_t = state.rows[sym][target_min]
            if "idx_open" not in row_t:
                row_t["idx_open"] = idx_now
                added_sym_keys.append((sym, "idx_open"))
            if "prem_open" not in row_t:
                row_t["prem_open"] = prem_now
                added_sym_keys.append((sym, "prem_open"))
            mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
            mk_k = f"{mk_p}_open"
            if mk_k not in state.mp_rows[target_min]:
                state.mp_rows[target_min][mk_k] = mark_now
                added_mp_keys.append(mk_k)

        df_b = state.asset_df("BTCUSDT", target_min)
        df_e = state.asset_df("ETHUSDT", target_min)
        if len(df_b) < 260 or len(df_e) < 260:
            return None
        df_mp = state.mp_df(target_min)
        df_ext = state.ext_df(target_min)
        df_s1 = state.s1_df(target_min)
        df_v8 = v8_df_from_store(v8_rows, target_min)

        Xb_l, mb, _, _ = build_v8_linear_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
        Xe_l, me, _, _ = build_v8_linear_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
        Xb_g = build_v8_gbdt_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
        Xe_g = build_v8_gbdt_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
        Mb_row = build_v8_forward_magnitude_features("BTCUSDT", df_b, mb["sig10"], df_v8)[-1:, :].copy()
        Me_row = build_v8_forward_magnitude_features("ETHUSDT", df_e, me["sig10"], df_v8)[-1:, :].copy()
        patch_long_horizon_macro_features(state, "BTCUSDT", target_min, Xb_l, Xb_g, Mb_row)
        patch_long_horizon_macro_features(state, "ETHUSDT", target_min, Xe_l, Xe_g, Me_row)

        ctx_b = extract_phase_a_context("BTCUSDT", df_b, df_e, float(mb["sig10"].iloc[-1]), float(me["sig10"].iloc[-1]), df_mp, df_ext, df_s1, df_v8)
        ctx_e = extract_phase_a_context("ETHUSDT", df_e, df_b, float(me["sig10"].iloc[-1]), float(mb["sig10"].iloc[-1]), df_mp, df_ext, df_s1, df_v8)

        return {
            "target_min": target_min,
            "lin_map": {c: i for i, c in enumerate(Xb_l.columns)},
            "gbdt_map": {c: i for i, c in enumerate(Xb_g.columns)},
            "xbl": Xb_l.iloc[-1].values.astype(np.float32).copy(),
            "xel": Xe_l.iloc[-1].values.astype(np.float32).copy(),
            "xbg": Xb_g.iloc[-1].values.astype(np.float32).copy(),
            "xeg": Xe_g.iloc[-1].values.astype(np.float32).copy(),
            "ctx_b": ctx_b,
            "ctx_e": ctx_e,
            "mag_b": Mb_row,
            "mag_e": Me_row,
            "sig_b": np.array([float(mb["sig10"].iloc[-1])], dtype=np.float64),
            "sig_e": np.array([float(me["sig10"].iloc[-1])], dtype=np.float64),
            "spoof_b": float(Xb_g["sym_spoof_abs10"].iloc[-1]) if "sym_spoof_abs10" in Xb_g.columns else 0.0,
            "spoof_e": float(Xe_g["sym_spoof_abs10"].iloc[-1]) if "sym_spoof_abs10" in Xe_g.columns else 0.0,
            "iv_rv_b": float(Xb_g["sym_v8_iv_rv_ratio"].iloc[-1]) if "sym_v8_iv_rv_ratio" in Xb_g.columns else 0.0,
            "iv_rv_e": float(Xe_g["sym_v8_iv_rv_ratio"].iloc[-1]) if "sym_v8_iv_rv_ratio" in Xe_g.columns else 0.0,
            "log_sig_b": float(Xb_g["sym_log_sig10"].iloc[-1]) if "sym_log_sig10" in Xb_g.columns else -6.0,
            "log_sig_e": float(Xe_g["sym_log_sig10"].iloc[-1]) if "sym_log_sig10" in Xe_g.columns else -6.0,
        }
    finally:
        for sym, k in added_sym_keys:
            row_t = state.rows[sym].get(target_min)
            if row_t is not None:
                row_t.pop(k, None)
        for sym, was_abs in sym_was_absent.items():
            if was_abs and not state.rows[sym].get(target_min):
                state.rows[sym].pop(target_min, None)
        for k in added_mp_keys:
            row_m = state.mp_rows.get(target_min)
            if row_m is not None:
                row_m.pop(k, None)
        if mp_was_absent and not state.mp_rows.get(target_min):
            state.mp_rows.pop(target_min, None)


def execute_v8_phase_b_sync(
    v8_models: dict[int, V8SuperEnsemble],
    pa: dict[str, Any],
    idx_b: float, prem_b: float, mark_b: float,
    idx_e: float, prem_e: float, mark_e: float,
    live_mids: dict[str, float],
    *,
    emit_horizons: tuple[int, ...] = (10, 30, 60),
    meta_mode_override: str | None = None,
    meta_alpha_override: float | None = None,
    patch_live_fut_s1: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Attack #1 Phase B critical path (<0.15s!): exact opening-tick patch + batched 8-family inference!"""
    t0 = time.perf_counter()
    xbl, xel = pa["xbl"].copy(), pa["xel"].copy()
    xbg, xeg = pa["xbg"].copy(), pa["xeg"].copy()
    ctx_b, ctx_e = dict(pa["ctx_b"]), dict(pa["ctx_e"])

    # Inject live WS `:59.95s` cross-venue mids so zero REST lag on external prices!
    for a, ctx_own, ctx_oth in (("btc", ctx_b, ctx_e), ("eth", ctx_e, ctx_b)):
        if np.isfinite(live_mids.get(f"{a}_bin", np.nan)):
            ctx_own["spot_prev"] = live_mids[f"{a}_bin"]
            ctx_oth["o_spot_prev"] = live_mids[f"{a}_bin"]
            if patch_live_fut_s1:
                ctx_own["s1_c59"] = live_mids[f"{a}_bin"]
        # Preserve genuine t-1 fut_prev so impact_1s_push_snr is NOT zeroed out by l2_impact_mid!
        for k in ("cb", "okx", "kc", "bg", "byb_spot", "byb_perp", "okx_swap"):
            v_live = live_mids.get(f"{a}_{k}", np.nan)
            if np.isfinite(v_live) and v_live > 0:
                ctx_own[f"px_own_{k}"] = v_live
                ctx_oth[f"px_oth_{k}"] = v_live

    patch_phase_b_exact(
        xbl, xbg, pa["lin_map"], pa["gbdt_map"],
        idx_open=idx_b, prem_open=prem_b, mark_open=mark_b,
        o_idx_open=idx_e, o_prem_open=prem_e, o_mark_open=mark_e, ctx=ctx_b,
    )
    patch_phase_b_exact(
        xel, xeg, pa["lin_map"], pa["gbdt_map"],
        idx_open=idx_e, prem_open=prem_e, mark_open=mark_e,
        o_idx_open=idx_b, o_prem_open=prem_b, o_mark_open=mark_b, ctx=ctx_e,
    )

    z_lin_d, z_nl_d, z_dual_d, std_heads_d = {}, {}, {}, {}
    for h, mdl in v8_models.items():
        li = [pa["lin_map"][c] for c in mdl.lin_feature_names]
        gi = [pa["gbdt_map"][c] for c in mdl.gbdt_feature_names]
        hb, he = fast_predict_head_logits_pair(mdl, xbl[li][None, :], xel[li][None, :], xbg[gi][None, :], xeg[gi][None, :])
        zlb, znb, zdb, shb = mdl.combine_components(hb)
        zle, zne, zde, she = mdl.combine_components(he)
        z_lin_d[h] = {"BTCUSDT": float(zlb[0]), "ETHUSDT": float(zle[0])}
        z_nl_d[h] = {"BTCUSDT": float(znb[0]), "ETHUSDT": float(zne[0])}
        z_dual_d[h] = {"BTCUSDT": float(zdb[0]), "ETHUSDT": float(zde[0])}
        std_heads_d[h] = {"BTCUSDT": shb, "ETHUSDT": she}

    z_dual_n = {
        h: {sym: z_dual_d[h][sym] / max(getattr(v8_models[h], "z_dual_std", 1.0), 1e-6) for sym in ("BTCUSDT", "ETHUSDT")}
        for h in v8_models
    }

    emit_set = set(int(h) for h in emit_horizons)
    signals = []
    for h in sorted(v8_models.keys()):
        if h not in emit_set:
            continue
        mdl = v8_models[h]
        old_mode, old_alpha = mdl.meta_mode, mdl.meta_blend_alpha
        try:
            if meta_mode_override is not None:
                mdl.meta_mode = str(meta_mode_override)
            if meta_alpha_override is not None:
                mdl.meta_blend_alpha = float(meta_alpha_override)
            v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
            mag_m = getattr(mdl, "mag_model", None)
            for sym in ("BTCUSDT", "ETHUSDT"):
                osym = "ETHUSDT" if sym == "BTCUSDT" else "BTCUSDT"
                zf = z_dual_d[h][sym]
                if h == 10 and 30 in z_dual_d:
                    zf += 0.14 * z_dual_d[30][sym] + (0.05 * z_dual_d[60][sym] if 60 in z_dual_d else 0.0)
                elif h == 30 and 10 in z_dual_d:
                    zf += 0.15 * z_dual_d[10][sym] + (0.08 * z_dual_d[60][sym] if 60 in z_dual_d else 0.0)
                elif h == 60 and 30 in z_dual_d:
                    zf += 0.15 * z_dual_d[30][sym]

                epi_m_arr, epi_gap_arr = mdl.epistemic_multiplier(
                    np.array([z_lin_d[h][sym]], dtype=np.float64),
                    np.array([z_nl_d[h][sym]], dtype=np.float64),
                )
                epi_m, epi_gap = float(epi_m_arr[0]), float(epi_gap_arr[0])
                vm = 1.0
                if mag_m is not None and v_alpha != 0.0:
                    mr = pa["mag_b"] if sym == "BTCUSDT" else pa["mag_e"]
                    sr = pa["sig_b"] if sym == "BTCUSDT" else pa["sig_e"]
                    vm = float(mag_m.vol_multiplier(mr, sr, sym, alpha=v_alpha)[0])

                zf_mod = zf * epi_m * vm
                prob_up = mdl.predict_calibrated_prob(
                    zf_mod, epi_gap, std_heads_d[h][sym],
                    xh_10_n=z_dual_n.get(10, {}).get(sym, 0.0),
                    xh_30_n=z_dual_n.get(30, {}).get(sym, 0.0),
                    xasset_n=z_dual_n[h][osym],
                    spoof=pa["spoof_b"] if sym == "BTCUSDT" else pa["spoof_e"],
                    iv_rv=pa["iv_rv_b"] if sym == "BTCUSDT" else pa["iv_rv_e"],
                    log_sig=pa["log_sig_b"] if sym == "BTCUSDT" else pa["log_sig_e"],
                )
                conf = max(prob_up, 1.0 - prob_up)
                signals.append({
                    "symbol": sym,
                    "horizon": h,
                    "prob_up": prob_up,
                    "confidence": conf,
                    "direction": "LONG" if prob_up >= 0.5 else "SHORT",
                    "entry_price": idx_b if sym == "BTCUSDT" else idx_e,
                })
        finally:
            mdl.meta_mode = old_mode
            mdl.meta_blend_alpha = old_alpha

    eval_ms = (time.perf_counter() - t0) * 1000.0
    return signals, eval_ms


def evaluate_both_tracks_phase_b_sync(
    v8_models: dict[int, V8SuperEnsemble],
    pa: dict[str, Any],
    idx_b: float, mark_b: float, prem_b_v81: float, prem_b_v82: float,
    idx_e: float, mark_e: float, prem_e_v81: float, prem_e_v82: float,
    live_mids: dict[str, float],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]], float]:
    """Run Track A (Champion V8.1) and Track B (Challenger V8.2) sequentially on shared V8 weights (thread-safe!)."""
    sigs_v81, ms_v81 = execute_v8_phase_b_sync(
        v8_models, pa,
        idx_b, prem_b_v81, mark_b, idx_e, prem_e_v81, mark_e, live_mids,
        emit_horizons=(10, 30, 60),
        meta_mode_override="meta_pure_epi",
        meta_alpha_override=0.0,
        patch_live_fut_s1=False,
    )
    v82_hs = tuple(int(h) for h in (cfg.get("v8_horizons") or [10, 30]))
    sigs_v82, ms_v82 = execute_v8_phase_b_sync(
        v8_models, pa,
        idx_b, prem_b_v82, mark_b, idx_e, prem_e_v82, mark_e, live_mids,
        emit_horizons=v82_hs,
        meta_mode_override=str(cfg.get("v8_meta_mode", "meta_blend_epi_s15")),
        meta_alpha_override=float(cfg.get("v8_meta_blend_alpha", 0.50)),
        patch_live_fut_s1=bool(cfg.get("v8_live_prem_parity_fix", True)),
    )
    return sigs_v81, ms_v81, sigs_v82, ms_v82


async def run_arena() -> None:
    # Tighter 2ms GIL switch interval so asyncio 1s WebSocket wakeups never stall during background 1m Pandas work
    sys.setswitchinterval(0.002)
    cfg = load_challenger_cfg()
    hcap_chall = {int(k): int(v) for k, v in (cfg.get("v8_max_slots_by_horizon") or {"30": 1}).items()}
    v82_hs = [int(h) for h in (cfg.get("v8_horizons") or [10, 30])]

    # Track A (Champion): Active Production V8.1 + 1s V2.1 @ T.870s
    champ_acc = Paper5SlotAccount(
        "champion", ARENA_DIR / "champion_trades.csv",
        label=str(cfg.get("champion_label", "V8.1 + 1s V2.1 @ T.870s")),
        max_open_orders=5,
        max_slots_by_horizon={60: 1, 30: 1},
        reserve_slots_for_10m=0,
        reserve_slots_for_1s=0,
        v7_cooldown_sec=120,
        v7_cross_horizon_cooldown_sec=600,
        s1_cooldown_sec=180,
    )
    # Track B (Challenger): V8.2 + 1s V2.3 @ T.840s
    chall_acc = Paper5SlotAccount(
        "challenger", ARENA_DIR / "challenger_trades.csv",
        label=str(cfg.get("challenger_label", "V8.2 + 1s V2.3 @ T.840s")),
        max_open_orders=5,
        max_slots_by_horizon=hcap_chall,
        reserve_slots_for_10m=int(cfg.get("v8_reserve_slots_for_10m", 0)),
        reserve_slots_for_1s=int(cfg.get("v8_reserve_slots_for_1s", 2)),
        v7_cooldown_sec=120,
        v7_cross_horizon_cooldown_sec=int(cfg.get("v8_cross_horizon_cooldown_sec", 600)),
        s1_cooldown_sec=int(cfg.get("s1_cooldown_sec", 120)),
        same_dir_only_per_sym=bool(cfg.get("same_dir_only_per_sym", False)),
    )

    # Load shared V8 8-family weights ONCE (~180MB RAM, shared thread-safely by Track A V8.1 & Track B V8.2!)
    v8_models: dict[int, V8SuperEnsemble] = {}
    if HAS_V8:
        for h in (10, 30, 60):
            if (CHALL_MODEL_DIR / f"live_v8_{h}m.pkl").exists():
                v8_models[h] = V8SuperEnsemble.load(CHALL_MODEL_DIR / f"live_v8_{h}m")

    champ_adapt = CausalAdaptiveThreshold(
        target_daily=70, n_streams=6, fallback_threshold=0.595,
        persist_path=ARENA_DIR / "champ_v81_adapt.npy", min_threshold=0.595,
        window_hours=48,
    )
    chall_adapt = CausalAdaptiveThreshold(
        target_daily=int(cfg.get("v8_adaptive_daily", 70)), n_streams=2 * len(v82_hs),
        fallback_threshold=float(cfg.get("v8_fallback_threshold", 0.585)),
        persist_path=ARENA_DIR / "chall_v82_adapt.npy",
        min_threshold=float(cfg.get("v8_min_threshold", 0.585)),
        window_hours=int(cfg.get("v8_adaptive_window_hours", 48)),
    )

    # 1s trackers: Champion (V2.1 DynWt) vs Challenger (V2.3 Vol-Ignition + Spot-Perp-Sync + Multi-Scale Anti-Chase + Liq Climax Veto)
    tr_champ = {"btc": DynamicV2AssetTracker("btc"), "eth": DynamicV2AssetTracker("eth")}
    liq_veto_usd = float(cfg.get("s1_liq_veto_usd", 50000.0))
    s1_ver = str(cfg.get("s1_tracker_version", "v23")).lower()
    if s1_ver == "v22":
        tr_chall = {
            "btc": DynamicV22AssetTracker("btc", liq_veto_usd=liq_veto_usd),
            "eth": DynamicV22AssetTracker("eth", liq_veto_usd=liq_veto_usd),
        }
        s1_chall_desc = f"1s V2.2 Perp50({cfg['s1_score_thr']}, {cfg['s1_min_lead_bps']}bp, cd={cfg['s1_cooldown_sec']}s, liqVeto=${liq_veto_usd:,.0f})"
    else:
        v23_kw = dict(
            w_perp=float(cfg.get("s1_w_perp", 0.50)),
            c_chase=float(cfg.get("s1_c_chase", 0.22)),
            c_perp_ex=float(cfg.get("s1_c_perp_ex", 0.0)),
            vol_exp_pow=float(cfg.get("s1_vol_exp_pow", 0.35)),
            liq_veto_usd=liq_veto_usd,
        )
        tr_chall = {
            "btc": DynamicV23AssetTracker("btc", **v23_kw),
            "eth": DynamicV23AssetTracker("eth", **v23_kw),
        }
        s1_chall_desc = (
            f"1s V2.3 VolIgn(wp={v23_kw['w_perp']}, ch={v23_kw['c_chase']}, pEx={v23_kw['c_perp_ex']}, "
            f"vp={v23_kw['vol_exp_pow']}, thr={cfg['s1_score_thr']}, {cfg['s1_min_lead_bps']}bp, "
            f"cd={cfg['s1_cooldown_sec']}s, liqVeto=${liq_veto_usd:,.0f})"
        )
    warmed = 0
    warmup_ring: deque[dict] = deque(maxlen=1800)
    if WARMUP_1S_PATH.exists():
        try:
            with WARMUP_1S_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    warmup_ring.append(r)
                    lb_a, le_a = tr_champ["btc"].last_lead_raw, tr_champ["eth"].last_lead_raw
                    tr_champ["btc"].step(r, le_a)
                    tr_champ["eth"].step(r, lb_a)
                    lb_b, le_b = tr_chall["btc"].last_lead_raw, tr_chall["eth"].last_lead_raw
                    tr_chall["btc"].step(r, le_b)
                    tr_chall["eth"].step(r, lb_b)
                    warmed += 1
        except Exception:
            pass

    state_1s = Shadow1sFeedState()
    state_1m = LiveMultiSourceState()
    v8_rows: dict[int, dict[str, float]] = defaultdict(dict)
    idx_ring: dict[str, dict[int, float]] = {"btc": {}, "eth": {}}
    last_pmk_bp: dict[str, float] = {"btc": 0.0, "eth": 0.0}

    print(
        f"=== LimeEvent Test Server Dual-Track 1m+1s Arena (Champion V8.1 vs Challenger V8.2) ===\n"
        f"  Warm-Start : {warmed} 1s rows | V8 Weights={list(v8_models)}m\n"
        f"  Track A Champion   : V8.1 (pure_epi, 10/30/60m, buf={len(champ_adapt.buf)}, thr={champ_adapt.current_threshold()*100:.2f}%, hcap={{60:1,30:1}}) "
        f"+ 1s V2.1 DynWt(0.70, 10.0bp, cd=180s) @ T.870s\n"
        f"  Track B Challenger : V8.2 ({cfg.get('v8_meta_mode')} a={cfg.get('v8_meta_blend_alpha')}, {v82_hs}m, livePremFix={cfg.get('v8_live_prem_parity_fix')}, "
        f"buf={len(chall_adapt.buf)}, thr={chall_adapt.current_threshold()*100:.2f}%, hcap={hcap_chall}, resv1s={cfg.get('v8_reserve_slots_for_1s')}) "
        f"+ {s1_chall_desc} @ T.{cfg.get('s1_sniper_fire_ms', 840)}ms\n",
        flush=True,
    )

    connector = aiohttp.TCPConnector(limit=80, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        # 1. Start ALL live WebSocket streams immediately
        ws_tasks = [
            asyncio.create_task(ws_binance_futures_mark(session, state_1s)),
            asyncio.create_task(ws_binance_spot(session, state_1s)),
            asyncio.create_task(ws_bybit(session, state_1s, "spot")),
            asyncio.create_task(ws_bybit(session, state_1s, "linear")),
            asyncio.create_task(ws_okx(session, state_1s)),
            asyncio.create_task(ws_coinbase(session, state_1s)),
            asyncio.create_task(ws_gateio(session, state_1s)),
            asyncio.create_task(ws_kucoin(session, state_1s)),
            asyncio.create_task(ws_bitget(session, state_1s)),
            asyncio.create_task(poll_mexc_bbo(session, state_1s)),
            asyncio.create_task(binance_ws_market_loop(session, state_1m)),
            asyncio.create_task(binance_ws_depth_loop(session, state_1m)),
        ]

        # 2. Bootstrap 1m historical windows (1,500m core + 7D macro + L2 dep cache + multipair + external + V8 cross-venue + DVOL)
        clock_offset = await refresh_clock_and_funding(session, state_1m, 0.0)
        _, macro_counts = await asyncio.gather(
            refresh_binance_core_klines(session, state_1m, limit=1500, timeout_s=15.0),
            backfill_7d_macro_klines(session, state_1m, idx_minutes=10200, flow_minutes=4500),
        )
        boot_min = int((time.time() - clock_offset) // 60)
        dep_warm = load_arena_dep_cache(state_1m, boot_min)
        s1_preload = [refresh_1s_spot_micro(session, state_1m, boot_min - k, timeout_s=6.0) for k in range(1, 16)]
        await asyncio.gather(
            backfill_24h_metrics_and_mp(session, state_1m, timeout_s=15.0),
            refresh_external_constituents(session, state_1m, limit=280, timeout_s=12.0),
            refresh_v8_cross_venue(session, v8_rows, limit=280, fetch_dvol=True, timeout_s=12.0),
            refresh_metrics_and_depth(session, state_1m, use_ws_book=False, timeout_s=12.0),
            *s1_preload,
        )
        print(
            f"[{utc_str(time.time())}] [Arena Bootstrap] 1m+V8+7D+DVOL Ready! "
            f"clock_offset={clock_offset:+.2f}s | 7d_macro={macro_counts} | dep_cache_rows={dep_warm} | s1_warm=15m",
            flush=True,
        )

        # Shared state between 1s event loop and 1m Two-Phase scheduler
        phase_a_cache: dict[str, Any] = {"ready_min": -1, "data": None}
        fired_min = boot_min
        refreshed_min = boot_min
        last_meta_ts = time.time()
        last_dvol_ts = time.time()

        async def _background_1m_scheduler():
            nonlocal clock_offset, refreshed_min, last_meta_ts, last_dvol_ts
            while True:
                try:
                    srv_now = time.time() - clock_offset
                    cur_min = int(srv_now // 60)
                    sec_in = srv_now % 60.0

                    # A. Shared Phase A at :51.5s for UPCOMING cur_min + 1 (force-overwrite cur_min BBO so zero 58s lag!)
                    if v8_models and sec_in >= 51.5 and sec_in < 57.5 and phase_a_cache["ready_min"] < cur_min + 1:
                        target_m = cur_min + 1
                        phase_a_cache["ready_min"] = target_m
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state_1m, limit=2, timeout_s=2.5),
                            refresh_multipair(session, state_1m, limit=2, timeout_s=2.5),
                            return_exceptions=True,
                        )
                        now_ms_p = int(time.time() * 1000)
                        ext_c = state_1m.ext_rows[cur_min]
                        v8_c = v8_rows[cur_min]
                        for ws_v, ext_k in (("cb_usd", "cb"), ("okx", "okx"), ("kc", "kc"), ("bg", "bg")):
                            for a in ("btc", "eth"):
                                px_b = state_1s.mid.get((ws_v, a), np.nan)
                                upd_b = state_1s.upd_ms.get((ws_v, a), 0)
                                if np.isfinite(px_b) and upd_b > 0 and (now_ms_p - upd_b) <= 30000:
                                    px_f = float(px_b)
                                    k_ext = f"{ext_k}_{a}"
                                    ext_c[f"{k_ext}_close"] = px_f
                                    ext_c.setdefault(f"{k_ext}_open", px_f)
                                    ext_c[f"{k_ext}_high"] = max(float(ext_c.get(f"{k_ext}_high", px_f)), px_f)
                                    ext_c[f"{k_ext}_low"] = min(float(ext_c.get(f"{k_ext}_low", px_f)), px_f)
                        for ws_v, v8_k in (("byb", "byb_spot"), ("byb_perp", "byb_perp"), ("okx_perp", "okx_swap")):
                            for a in ("btc", "eth"):
                                px_b = state_1s.mid.get((ws_v, a), np.nan)
                                upd_b = state_1s.upd_ms.get((ws_v, a), 0)
                                if np.isfinite(px_b) and upd_b > 0 and (now_ms_p - upd_b) <= 30000:
                                    px_f = float(px_b)
                                    v8_c[f"{v8_k}_{a}_close"] = px_f
                                    v8_c[f"{v8_k}_{a}_high"] = max(float(v8_c.get(f"{v8_k}_{a}_high", px_f)), px_f)
                                    v8_c[f"{v8_k}_{a}_low"] = min(float(v8_c.get(f"{v8_k}_{a}_low", px_f)), px_f)
                        pa_data = await asyncio.to_thread(prepare_v8_phase_a_sync, state_1m, v8_rows, target_m, state_1s)
                        phase_a_cache["data"] = pa_data

                    # B. Background 1m REST refresh at :02.0s (updates state_1m & v8_rows for next minute's Phase A)
                    if cur_min > refreshed_min and sec_in >= 2.0:
                        refreshed_min = cur_min
                        if (time.time() - last_meta_ts) >= 1200.0:
                            last_meta_ts = time.time()
                            clock_offset = await refresh_clock_and_funding(session, state_1m, clock_offset)
                        need_dv = (time.time() - last_dvol_ts) >= 600.0
                        if need_dv:
                            last_dvol_ts = time.time()
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state_1m, limit=3, timeout_s=4.5, expect_min=cur_min),
                            refresh_multipair(session, state_1m, limit=3, timeout_s=4.0),
                            refresh_external_constituents(session, state_1m, limit=4, timeout_s=4.0),
                            refresh_v8_cross_venue(session, v8_rows, limit=4, fetch_dvol=need_dv, timeout_s=4.0),
                            refresh_1s_spot_micro(session, state_1m, cur_min - 1, timeout_s=4.0),
                            refresh_metrics_and_depth(session, state_1m, use_ws_book=True, timeout_s=4.0),
                        )
                        now_ms_bbo = int(time.time() * 1000)
                        ext_r = state_1m.ext_rows[cur_min - 1]
                        for ws_v, ext_k in (("cb_usd", "cb"), ("okx", "okx"), ("kc", "kc"), ("bg", "bg")):
                            for a in ("btc", "eth"):
                                px_bbo = state_1s.mid.get((ws_v, a), np.nan)
                                upd_bbo = state_1s.upd_ms.get((ws_v, a), 0)
                                if np.isfinite(px_bbo) and upd_bbo > 0 and (now_ms_bbo - upd_bbo) <= 30000:
                                    k_ext = f"{ext_k}_{a}"
                                    col_c = f"{k_ext}_close"
                                    if col_c not in ext_r:
                                        px_f = float(px_bbo)
                                        ext_r[col_c] = px_f
                                        if f"{k_ext}_open" not in ext_r:
                                            ext_r[f"{k_ext}_open"] = px_f
                                            ext_r[f"{k_ext}_high"] = px_f
                                            ext_r[f"{k_ext}_low"] = px_f
                        save_arena_dep_cache(state_1m, cur_min)
                        state_1m.trim(cur_min)
                        cut_v8 = cur_min - 1700
                        for old_m in [m for m in v8_rows if m < cut_v8]:
                            del v8_rows[old_m]
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    print(f"[{utc_str(time.time())}] [Arena 1m Loop Warn] {e}", flush=True)
                await asyncio.sleep(0.15)

        m1_task = asyncio.create_task(_background_1m_scheduler())

        state_1s.mark_event = asyncio.Event()
        last_ev = {
            "btc": int(state_1s.fut_idx_event_sec.get("btc") or 0),
            "eth": int(state_1s.fut_idx_event_sec.get("eth") or 0),
        }
        delta_ring = {"btc": deque(maxlen=60), "eth": deque(maxlen=60)}
        last_champ_1s_emit: dict[str, int] = {"btc": -10**9, "eth": -10**9}
        last_chall_1s_emit: dict[str, int] = {"btc": -10**9, "eth": -10**9}
        last_ring_sec = int(time.time())
        last_warmup_save = time.time()
        last_summary = 0.0

        async def _champ_v21_sniper_loop():
            """Track A Champion: Active Production 1s V2.1 @ T.870s."""
            last_sn_sec = int(time.time())
            fire_ms = 870
            while True:
                try:
                    now_s = time.time()
                    cur_s = int(now_s)
                    target_t = (cur_s if (cur_s > last_sn_sec and (now_s - cur_s) * 1000.0 < fire_ms) else (cur_s + 1)) + fire_ms / 1000.0
                    sleep_d = target_t - time.time()
                    if sleep_d > 0.002:
                        await asyncio.sleep(sleep_d)
                    fire_now = time.time()
                    fire_sec = int(fire_now)
                    if fire_sec <= last_sn_sec:
                        await asyncio.sleep(0.05)
                        continue
                    last_sn_sec = fire_sec
                    now_ms_s = int(fire_now * 1000)
                    row_s = state_1s.snapshot_row(fire_sec)
                    for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                        if len(delta_ring[a]) < 3:
                            continue
                        idx_age = now_ms_s - int(state_1s.fut_idx_recv_ms.get(a) or 0)
                        bbo_age = now_ms_s - state_1s.latest_const_upd_ms(a)
                        if idx_age > 1350 or bbo_age > 450:
                            continue
                        oa = "eth" if a == "btc" else "btc"
                        sig_p = tr_champ[a].peek_subsecond(row_s, other_lead_raw=tr_champ[oa].last_lead_raw)
                        if sig_p is None or sig_p["n_live"] < 5 or abs(sig_p["score"]) < 0.70:
                            continue
                        d_v = "LONG" if sig_p["score"] >= 0 else "SHORT"
                        s_lead = sig_p["lead_bps"] if d_v == "LONG" else -sig_p["lead_bps"]
                        if s_lead < 10.0:
                            continue
                        target_lock_sec = fire_sec + 1
                        if (target_lock_sec - last_champ_1s_emit[a]) < 3:
                            continue
                        last_champ_1s_emit[a] = target_lock_sec
                        champ_acc.try_place(
                            engine="bot_1s", symbol=sym, direction=d_v, horizon_m=10,
                            score=sig_p["score"], lead_bps=sig_p["lead_bps"],
                            trigger_idx=sig_p["idx"], eval_ms=float(bbo_age),
                            trigger_tag="sniper@870ms",
                            signal_sec=fire_sec, idx_ring=idx_ring,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(f"[{utc_str(time.time())}] [Arena Champ Sniper Warn] {exc}", flush=True)
                    await asyncio.sleep(0.2)

        async def _chall_v22_sniper_loop():
            """Track B Challenger: 1s V2.2 Perp50 NetEdge + Liq Climax Veto @ T.840s with tight jitter guard."""
            last_sn_sec = int(time.time())
            fire_ms = max(650, min(920, int(cfg.get("s1_sniper_fire_ms", 840))))
            max_bbo_age = int(cfg.get("s1_sniper_max_bbo_age_ms", 250))
            while True:
                try:
                    now_s = time.time()
                    cur_s = int(now_s)
                    target_t = (cur_s if (cur_s > last_sn_sec and (now_s - cur_s) * 1000.0 < fire_ms) else (cur_s + 1)) + fire_ms / 1000.0
                    sleep_d = target_t - time.time()
                    if sleep_d > 0.002:
                        await asyncio.sleep(sleep_d)
                    fire_now = time.time()
                    fire_sec = int(fire_now)
                    if fire_sec <= last_sn_sec:
                        await asyncio.sleep(0.05)
                        continue
                    last_sn_sec = fire_sec
                    if not bool(cfg.get("s1_sniper_enabled", True)):
                        continue
                    now_ms_s = int(fire_now * 1000)
                    row_s = state_1s.snapshot_row(fire_sec)
                    live_leads_c = {k_a: tr_chall[k_a].peek_lead_raw(row_s) for k_a in ("btc", "eth")}
                    for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                        if len(delta_ring[a]) < 3:
                            continue
                        idx_age = now_ms_s - int(state_1s.fut_idx_recv_ms.get(a) or 0)
                        bbo_age = now_ms_s - state_1s.latest_const_upd_ms(a)
                        core_age = state_1s.core_bbo_age_ms(a, now_ms_s)
                        if idx_age > 1300 or bbo_age > max_bbo_age or core_age > max(max_bbo_age * 4, 1500):
                            continue
                        oa = "eth" if a == "btc" else "btc"
                        oth_lr = live_leads_c[oa] if np.isfinite(live_leads_c[oa]) else tr_chall[oa].last_lead_raw
                        sig_p = tr_chall[a].peek_subsecond(row_s, other_lead_raw=oth_lr)
                        if sig_p is None or sig_p["n_live"] < 5 or abs(sig_p["score"]) < float(cfg["s1_score_thr"]):
                            continue
                        d_v = "LONG" if sig_p["score"] >= 0 else "SHORT"
                        s_lead = sig_p["lead_bps"] if d_v == "LONG" else -sig_p["lead_bps"]
                        s_unan = sig_p["unanimous"] if d_v == "LONG" else -sig_p["unanimous"]
                        if s_lead < float(cfg["s1_min_lead_bps"]) or s_unan < float(cfg.get("s1_min_unanimous", 0.0)):
                            continue
                        if sig_p.get("liq_vetoed", False):
                            chall_acc.rej_liq_veto += 1
                            print(
                                f"[{utc_str(fire_now)}] [CHALLENGER][1s_LIQ_VETO] {sym} {d_v:5s} sc={sig_p['score']:+.3f} "
                                f"ld={sig_p['lead_bps']:+.1f}bp liq10=${sig_p.get('liq_same10_usd',0):,.0f}",
                                flush=True,
                            )
                            continue
                        target_lock_sec = fire_sec + 1
                        if (target_lock_sec - last_chall_1s_emit[a]) < 3:
                            continue
                        last_chall_1s_emit[a] = target_lock_sec
                        chall_acc.try_place(
                            engine="bot_1s", symbol=sym, direction=d_v, horizon_m=10,
                            score=sig_p["score"], lead_bps=sig_p["lead_bps"],
                            trigger_idx=sig_p["idx"], eval_ms=float(bbo_age),
                            trigger_tag=f"sniper@{fire_ms}ms",
                            signal_sec=fire_sec, idx_ring=idx_ring,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(f"[{utc_str(time.time())}] [Arena Chall Sniper Warn] {exc}", flush=True)
                    await asyncio.sleep(0.2)

        champ_sniper_task = asyncio.create_task(_champ_v21_sniper_loop())
        chall_sniper_task = asyncio.create_task(_chall_v22_sniper_loop())

        try:
            while True:
                try:
                    await asyncio.wait_for(state_1s.mark_event.wait(), timeout=0.4)
                except asyncio.TimeoutError:
                    pass
                state_1s.mark_event.clear()

                now = time.time()
                now_ms = int(now * 1000)
                new_min_ready = None

                for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                    ev_sec = int(state_1s.fut_idx_event_sec.get(a) or 0)
                    if ev_sec <= 0 or ev_sec <= last_ev[a]:
                        continue
                    last_ev[a] = ev_sec
                    idx_v = float(state_1s.fut_idx.get(a, np.nan))
                    if np.isfinite(idx_v) and idx_v > 0:
                        idx_ring[a][ev_sec] = idx_v
                        if len(idx_ring[a]) > 7500:
                            cut = ev_sec - 7200
                            for old_k in [k for k in idx_ring[a] if k < cut]:
                                del idx_ring[a][old_k]

                    if (ev_sec % 60) == 0:
                        new_min_ready = ev_sec // 60

                    recv_ms = int(state_1s.fut_idx_recv_ms.get(a) or now_ms)
                    e_ms = int(state_1s.fut_idx_ms.get(a) or (ev_sec * 1000))
                    delta_ring[a].append(recv_ms - e_ms)
                    ws_jitter = max(0, (now_ms - e_ms) - min(delta_ring[a]))
                    recv_age = max(0, now_ms - recv_ms)

                    row_a = state_1s.snapshot_row(ev_sec)
                    oa = "eth" if a == "btc" else "btc"
                    sig_c = tr_champ[a].step(row_a, other_lead_raw=tr_champ[oa].last_lead_raw)
                    sig_v22 = tr_chall[a].step(row_a, other_lead_raw=tr_chall[oa].last_lead_raw)
                    fresh_ok = len(delta_ring[a]) >= 3 and recv_age <= 350 and ws_jitter <= 450

                    # Track A Champion 1s V2.1 (@markPrice@1s fallback if T.870s sniper didn't fire)
                    if sig_c is not None and sig_c["n_live"] >= 5 and abs(sig_c["score"]) >= 0.70:
                        d_c = "LONG" if sig_c["score"] >= 0 else "SHORT"
                        s_lead = sig_c["lead_bps"] if d_c == "LONG" else -sig_c["lead_bps"]
                        if s_lead >= 10.0:
                            if not fresh_ok:
                                print(
                                    f"[{utc_str(now)}] [CHAMPION  ][1s_SKIP] {sym} {d_c:5s} sc={sig_c['score']:+.3f} "
                                    f"ld={sig_c['lead_bps']:+.1f}bp recv_age={recv_age}ms jitter={ws_jitter}ms",
                                    flush=True,
                                )
                            elif (ev_sec - last_champ_1s_emit[a]) >= 3:
                                last_champ_1s_emit[a] = ev_sec
                                champ_acc.try_place(
                                    engine="bot_1s", symbol=sym, direction=d_c, horizon_m=10,
                                    score=sig_c["score"], lead_bps=sig_c["lead_bps"],
                                    trigger_idx=sig_c["idx"], eval_ms=float(ws_jitter),
                                    trigger_tag="mark@60ms",
                                    signal_sec=ev_sec, idx_ring=idx_ring,
                                )

                    # Track B Challenger 1s V2.2 (@markPrice@1s fallback if T.840s sniper didn't fire)
                    if sig_v22 is not None and sig_v22["n_live"] >= 5 and abs(sig_v22["score"]) >= float(cfg["s1_score_thr"]):
                        d_v = "LONG" if sig_v22["score"] >= 0 else "SHORT"
                        s_lead = sig_v22["lead_bps"] if d_v == "LONG" else -sig_v22["lead_bps"]
                        s_unan = sig_v22["unanimous"] if d_v == "LONG" else -sig_v22["unanimous"]
                        if s_lead >= float(cfg["s1_min_lead_bps"]) and s_unan >= float(cfg.get("s1_min_unanimous", 0.0)):
                            if sig_v22.get("liq_vetoed", False):
                                chall_acc.rej_liq_veto += 1
                            elif not fresh_ok:
                                print(
                                    f"[{utc_str(now)}] [CHALLENGER][1s_SKIP] {sym} {d_v:5s} sc={sig_v22['score']:+.3f} "
                                    f"ld={sig_v22['lead_bps']:+.1f}bp recv_age={recv_age}ms jitter={ws_jitter}ms",
                                    flush=True,
                                )
                            elif (ev_sec - last_chall_1s_emit[a]) >= 3:
                                last_chall_1s_emit[a] = ev_sec
                                chall_acc.try_place(
                                    engine="bot_1s", symbol=sym, direction=d_v, horizon_m=10,
                                    score=sig_v22["score"], lead_bps=sig_v22["lead_bps"],
                                    trigger_idx=sig_v22["idx"], eval_ms=float(ws_jitter),
                                    trigger_tag="mark@60ms",
                                    signal_sec=ev_sec, idx_ring=idx_ring,
                                )

                # Dual-Track Phase B Trigger at EXACT `:00.05s` (once both BTC & ETH `:00` ticks arrive!)
                if (
                    v8_models
                    and new_min_ready is not None
                    and new_min_ready > fired_min
                    and phase_a_cache["ready_min"] == new_min_ready
                    and phase_a_cache["data"] is not None
                    and int(state_1s.fut_idx_event_sec.get("btc") or 0) >= new_min_ready * 60
                    and int(state_1s.fut_idx_event_sec.get("eth") or 0) >= new_min_ready * 60
                ):
                    fired_min = new_min_ready
                    idx_b = float(state_1s.fut_idx.get("btc", np.nan))
                    idx_e = float(state_1s.fut_idx.get("eth", np.nan))
                    mark_b = float(state_1s.fut_mark.get("btc", idx_b))
                    mark_e = float(state_1s.fut_mark.get("eth", idx_e))

                    # Track A (V8.1 legacy): prem = mark/idx - 1 (exact active prod parity)
                    prem_b_v81 = (mark_b / idx_b - 1.0) if (idx_b > 0 and np.isfinite(mark_b)) else 0.0
                    prem_e_v81 = (mark_e / idx_e - 1.0) if (idx_e > 0 and np.isfinite(mark_e)) else 0.0

                    # Track B (V8.2 live parity fix): prem = LocalL2OrderBook impact mid / idx - 1 (restores non-zero prem_vs_mark_ema_snr!)
                    fut_mid_b = l2_impact_mid(state_1m.books.get("BTCUSDT"), imn_usd=25000.0)
                    fut_mid_e = l2_impact_mid(state_1m.books.get("ETHUSDT"), imn_usd=25000.0)
                    use_fix = bool(cfg.get("v8_live_prem_parity_fix", True))
                    prem_b_v82 = (fut_mid_b / idx_b - 1.0) if (use_fix and idx_b > 0 and np.isfinite(fut_mid_b)) else prem_b_v81
                    prem_e_v82 = (fut_mid_e / idx_e - 1.0) if (use_fix and idx_e > 0 and np.isfinite(fut_mid_e)) else prem_e_v81
                    last_pmk_bp["btc"] = (prem_b_v82 - prem_b_v81) * 10000.0
                    last_pmk_bp["eth"] = (prem_e_v82 - prem_e_v81) * 10000.0

                    snap_m = state_1s.snapshot_row(new_min_ready * 60)
                    live_mids: dict[str, float] = {
                        "btc_bin_fut": fut_mid_b,
                        "eth_bin_fut": fut_mid_e,
                    }
                    for a in ("btc", "eth"):
                        live_mids[f"{a}_bin"] = float(snap_m.get(f"{a}_bin_mid") or np.nan)
                        live_mids[f"{a}_cb"] = float(snap_m.get(f"{a}_cb_usd_mid") or snap_m.get(f"{a}_cb_mid") or np.nan)
                        live_mids[f"{a}_okx"] = float(snap_m.get(f"{a}_okx_mid") or np.nan)
                        live_mids[f"{a}_kc"] = float(snap_m.get(f"{a}_kc_mid") or np.nan)
                        live_mids[f"{a}_bg"] = float(snap_m.get(f"{a}_bg_mid") or np.nan)
                        live_mids[f"{a}_byb_spot"] = float(snap_m.get(f"{a}_byb_mid") or np.nan)
                        live_mids[f"{a}_byb_perp"] = float(snap_m.get(f"{a}_byb_perp_mid") or np.nan)
                        live_mids[f"{a}_okx_swap"] = float(snap_m.get(f"{a}_okx_perp_mid") or np.nan)

                    sigs_v81, ms_v81, sigs_v82, ms_v82 = await asyncio.to_thread(
                        evaluate_both_tracks_phase_b_sync,
                        v8_models, phase_a_cache["data"],
                        idx_b, mark_b, prem_b_v81, prem_b_v82,
                        idx_e, mark_e, prem_e_v81, prem_e_v82,
                        live_mids, cfg,
                    )
                    ph_ms = (time.time() % 60.0) * 1000.0
                    champ_acc.record_eval_latency(ms_v81, ph_ms)
                    chall_acc.record_eval_latency(ms_v82, ph_ms)

                    # Track A Champion V8.1 decision
                    th_v81 = champ_adapt.current_threshold()
                    eval_epoch = float(new_min_ready * 60)
                    for sg in sorted(sigs_v81, key=lambda x: (-x["confidence"], x["horizon"])):
                        if sg["confidence"] < th_v81:
                            append_champ_v7_audit(eval_epoch, sg, th_v81, "BELOW_THRESHOLD", ms_v81)
                            continue
                        a_k = "eth" if sg["symbol"].startswith("ETH") else "btc"
                        sh_sc = tr_champ[a_k].last_score
                        sgn = 1.0 if sg["direction"] == "LONG" else -1.0
                        if (sgn * sh_sc) < -0.15:
                            champ_acc.rej_veto += 1
                            append_champ_v7_audit(eval_epoch, sg, th_v81, "SKIP:SHADOW_VETO", ms_v81)
                            continue
                        ok_p, det_p = champ_acc.try_place(
                            engine="bot_v7", symbol=sg["symbol"], direction=sg["direction"],
                            horizon_m=sg["horizon"], score=sg["confidence"], lead_bps=tr_champ[a_k].last_lead_raw * 10000.0,
                            trigger_idx=sg["entry_price"], eval_ms=ms_v81,
                            signal_sec=new_min_ready * 60, idx_ring=idx_ring,
                        )
                        append_champ_v7_audit(eval_epoch, sg, th_v81, "PLACED" if ok_p else f"SKIP:{det_p}", ms_v81)
                    if sigs_v81:
                        champ_adapt.observe([sg["confidence"] for sg in sigs_v81])

                    # Track B Challenger V8.2 decision
                    th_v82 = chall_adapt.current_threshold()
                    veto_thr = float(cfg.get("dual_veto_shadow_thr", -0.15))
                    for sg in sorted(sigs_v82, key=lambda x: (-x["confidence"], x["horizon"])):
                        if sg["confidence"] < th_v82:
                            continue
                        a_k = "eth" if sg["symbol"].startswith("ETH") else "btc"
                        sh_sc = tr_chall[a_k].last_score
                        sgn = 1.0 if sg["direction"] == "LONG" else -1.0
                        if (sgn * sh_sc) < veto_thr:
                            chall_acc.rej_veto += 1
                            continue
                        chall_acc.try_place(
                            engine="bot_v7", symbol=sg["symbol"], direction=sg["direction"],
                            horizon_m=sg["horizon"], score=sg["confidence"], lead_bps=tr_chall[a_k].last_lead_raw * 10000.0,
                            trigger_idx=sg["entry_price"], eval_ms=ms_v82,
                            signal_sec=new_min_ready * 60, idx_ring=idx_ring,
                        )
                    if sigs_v82:
                        chall_adapt.observe([sg["confidence"] for sg in sigs_v82])

                    # Clean minute telemetry log every 15 minutes (or first 3 minutes after boot)
                    if (new_min_ready % 15 == 0) or (new_min_ready - boot_min <= 3):
                        top1 = max((s["confidence"] for s in sigs_v81), default=0.5)
                        top2 = max((s["confidence"] for s in sigs_v82), default=0.5)
                        p_b10 = next((s["prob_up"] for s in sigs_v82 if s["symbol"] == "BTCUSDT" and s["horizon"] == 10), 0.5)
                        p_e10 = next((s["prob_up"] for s in sigs_v82 if s["symbol"] == "ETHUSDT" and s["horizon"] == 10), 0.5)
                        print(
                            f"[{utc_str(now)}] [ARENA 1m SYNC] phase={ph_ms:.0f}ms | "
                            f"V8.1({ms_v81:.1f}ms top={top1*100:.2f}% thr={th_v81*100:.2f}%) | "
                            f"V8.2({ms_v82:.1f}ms top={top2*100:.2f}% thr={th_v82*100:.2f}% pUP_B10={p_b10*100:.1f}% E10={p_e10*100:.1f}% "
                            f"pmk_bp=B:{last_pmk_bp['btc']:+.2f}/E:{last_pmk_bp['eth']:+.2f})",
                            flush=True,
                        )

                cur_s = int(now)
                champ_acc.on_second_tick(cur_s, idx_ring)
                chall_acc.on_second_tick(cur_s, idx_ring)

                both_sec = min(last_ev["btc"], last_ev["eth"])
                if both_sec > last_ring_sec:
                    last_ring_sec = both_sec
                    warmup_ring.append(state_1s.snapshot_row(both_sec))
                elif cur_s > last_ring_sec + 1:
                    last_ring_sec = cur_s
                    warmup_ring.append(state_1s.snapshot_row(cur_s))

                if now - last_warmup_save >= 120.0:
                    last_warmup_save = now
                    save_warmup_jsonl(WARMUP_1S_PATH, list(warmup_ring))

                if now - last_summary >= 15.0:
                    last_summary = now
                    summary = {
                        "updated_utc": utc_str(now),
                        "v82_live_pmk_bp": {k: round(v, 3) for k, v in last_pmk_bp.items()},
                        "champion": champ_acc.summary_dict(),
                        "challenger": chall_acc.summary_dict(),
                    }
                    tmp = (ARENA_DIR / "arena_summary.json").with_suffix(".tmp")
                    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                    os.replace(tmp, ARENA_DIR / "arena_summary.json")
        finally:
            save_warmup_jsonl(WARMUP_1S_PATH, list(warmup_ring))
            champ_sniper_task.cancel()
            chall_sniper_task.cancel()
            m1_task.cancel()
            for t in ws_tasks:
                t.cancel()
            await asyncio.gather(champ_sniper_task, chall_sniper_task, m1_task, *ws_tasks, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(run_arena())
    except KeyboardInterrupt:
        print("\nArena stopped cleanly.", flush=True)
