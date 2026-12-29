"""
LimeEvent K1 Dedicated V7 6-Family Mirror-Symmetric Zero-Delay Live Signal Engine.

Runs on the live execution server via the project virtualenv:
  - Loads trained V7 Dual-Representation 6-Family Super-Ensemble heads (`10m`, `30m`, `60m`).
  - Loads pre-warmed causal 7-day adaptive threshold buffer (`v7/data/python_v7_adaptive_confs_1m.npy`).
  - Maintains live Binance Futures `/market/stream` (`@markPrice@1s`, `@aggTrade`) + `/public/stream` (`@depth@100ms` L2 book).
  - Evaluates immediately at minute boundary (`sec >= 0.4`, zero unnecessary sleep), ranks triggered signals
    by highest calibrated confidence first, and immediately fires them over loopback to `http://127.0.0.1:8788/internal/place`.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

BASE_DIR = Path(os.environ.get("LIME_HUB_DIR", Path(__file__).resolve().parent))
V7_DIR = BASE_DIR / "v7"
sys.path.insert(0, str(V7_DIR))

from config import MODEL_DIR, SYMBOLS  # noqa: E402
from features import (  # noqa: E402
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
)
from models_core import DualRepSuperEnsemble  # noqa: E402

try:
    from features_v8 import (  # noqa: E402
        build_v8_forward_magnitude_features,
        build_v8_gbdt_features,
        build_v8_linear_features,
    )
    from fast_eval_engine import (  # noqa: E402
        extract_phase_a_context,
        fast_predict_head_logits_pair,
        patch_phase_b_exact,
    )
    from v8_model_bundle import V8SuperEnsemble  # noqa: E402
    HAS_V8 = True
except Exception as _v8_imp_err:
    HAS_V8 = False
    _V8_IMP_ERR = str(_v8_imp_err)

try:
    _V83_RES = Path(__file__).resolve().parent.parent / "research_v83"
    if _V83_RES.exists() and str(_V83_RES) not in sys.path:
        sys.path.insert(0, str(_V83_RES))
    from features_v83 import (  # noqa: E402
        build_v83_forward_magnitude_features,
        build_v83_gbdt_features,
        build_v83_linear_features,
    )
    from fast_eval_v83 import (  # noqa: E402
        SPOT_1S_STREAM_SPECS,
        Spot1sWsAccumulator,
        extract_phase_a_context_v83,
        fast_predict_head_logits_pair_v83,
        is_binance_active_session,
        l2_official_premium_index,
        patch_phase_b_v83_exact,
    )
    from v83_model_bundle import V83SuperEnsemble  # noqa: E402
    HAS_V83 = True
except Exception:
    HAS_V83 = False
    Spot1sWsAccumulator = None  # type: ignore
    SPOT_1S_STREAM_SPECS = {}

    def is_binance_active_session(ts_epoch: float, horizon_m: int = 0) -> bool:
        dt_utc = datetime.fromtimestamp(float(ts_epoch), tz=timezone.utc)
        if dt_utc.weekday() in (5, 6):
            return False
        sec_in_8h = float(ts_epoch) % 28800.0
        return not (sec_in_8h < 55.0 or sec_in_8h >= (28800.0 - 15.0))

    def l2_official_premium_index(book: Any, idx_price: float, imn_usd: float = 25000.0) -> float:
        return float("nan")

CONFIG_PATH = BASE_DIR / "engine_config.json"
ADAPT_PATH = V7_DIR / "data" / "python_v7_adaptive_confs_1m.npy"
ADAPT_PATH_V8 = V7_DIR / "data" / "python_v8_adaptive_confs_1m.npy"
ADAPT_PATH_V82 = V7_DIR / "data" / "python_v82_adaptive_confs_1m.npy"
ADAPT_PATH_V83 = V7_DIR / "data" / "python_v83_adaptive_confs_1m.npy"
ADAPT_PATH_V83_30M = V7_DIR / "data" / "python_v83_adaptive_confs_30m.npy"
DEP_CACHE_PATH = V7_DIR / "data" / "v7_dep_cache.json"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
GATEWAY_URL = f"http://127.0.0.1:{int(os.environ.get('LIME_HUB_GATEWAY_PORT', '8788'))}"

FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"
FAPI_WS_MARKET = "wss://fstream.binance.com/market/stream?streams="
FAPI_WS_PUBLIC = "wss://fstream.binance.com/public/stream?streams="
SPOT_WS_COMBINED = "wss://stream.binance.com:9443/stream?streams="
EPS = 1e-12
DEPTH_BANDS = (("02", 0.002), ("10", 0.01), ("20", 0.02), ("30", 0.03), ("40", 0.04), ("50", 0.05))


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def should_observe_adaptive(eval_epoch: float, cfg: dict[str, Any] | None = None) -> bool:
    """
    Freeze CausalAdaptiveThreshold observation during Binance weekend market close
    (Sat 00:00 UTC -> Mon 00:00 UTC = Sat 08:00 UTC+8 -> Mon 08:00 UTC+8) and 8h
    funding settlement blackout windows so dead-market / anomalous predictions do
    not pollute the rolling 48h weekday adaptive threshold buffer.
    """
    ecfg = cfg or {}
    dt_utc = datetime.fromtimestamp(float(eval_epoch), tz=timezone.utc)
    if bool(ecfg.get("weekend_halt_enabled", True)) and dt_utc.weekday() in (5, 6):
        return False
    if bool(ecfg.get("funding_blackout_enabled", True)):
        pre_raw = ecfg.get("funding_blackout_pre_sec")
        post_raw = ecfg.get("funding_blackout_post_sec")
        pre_s = max(0.0, float(pre_raw if pre_raw is not None else 15.0))
        post_s = max(0.0, float(post_raw if post_raw is not None else 55.0))
        sec_in_8h = float(eval_epoch) % 28800.0
        if sec_in_8h < post_s or sec_in_8h >= (28800.0 - pre_s):
            return False
    return True


def _resolve_v7_horizons(cfg: dict[str, Any] | None, default: tuple[int, ...] = (10,)) -> list[int]:
    ecfg = cfg or {}
    raw = ecfg.get("v7_horizons")
    if raw is None or not isinstance(raw, list):
        return list(default)
    return sorted({int(x) for x in raw if int(x) in (10, 30, 60)})


def append_v7_audit(eval_ts: float, sg: dict[str, Any], threshold: float, status: str, eval_ms: float, detail: str = "") -> None:
    try:
        day = datetime.fromtimestamp(eval_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        p = LOG_DIR / f"v7_signal_audit_{day}.csv"
        new_file = not p.exists()
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow([
                    "eval_time_utc", "symbol", "horizon_m", "direction", "entry_price",
                    "raw_z", "epi_mult", "vol_mult", "prob_up", "confidence", "threshold",
                    "status", "eval_ms", "depth_ms", "detail",
                ])
            w.writerow([
                utc_str(eval_ts), sg["symbol"], sg["horizon"], sg["direction"],
                f"{sg['entry_price']:.4f}", f"{sg.get('raw_z', 0.0):.5f}",
                f"{sg.get('epi_mult', 1.0):.4f}", f"{sg.get('vol_mult', 1.0):.4f}",
                f"{sg['prob_up']:.5f}", f"{sg['confidence']:.5f}", f"{threshold:.5f}",
                status, f"{eval_ms:.0f}", int(sg.get("depth_ms", 0)), detail[:200],
            ])
    except Exception:
        pass


_LAST_GOOD_CFG: dict[str, Any] = {}


def load_cfg() -> dict[str, Any]:
    global _LAST_GOOD_CFG
    try:
        parsed = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            _LAST_GOOD_CFG = dict(parsed)
            return parsed
    except Exception:
        pass
    return dict(_LAST_GOOD_CFG)


class LocalL2OrderBook:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.last_update_id: int = -1
        self.ready: bool = False
        self.last_event_ms: int = 0
        self.resync_needed: bool = False

    def load_snapshot(self, book: dict) -> None:
        self.bids = {float(p): float(q) for p, q in book.get("bids", []) if float(q) > 0}
        self.asks = {float(p): float(q) for p, q in book.get("asks", []) if float(q) > 0}
        self.last_update_id = int(book.get("lastUpdateId", -1))
        self.ready = bool(self.bids and self.asks and self.last_update_id > 0)
        self.resync_needed = False

    def apply_diff(self, data: dict) -> bool:
        if not self.ready:
            return False
        u_first = int(data.get("U", 0))
        u_last = int(data.get("u", 0))
        pu = int(data.get("pu", -1))
        if u_last <= self.last_update_id:
            return True
        if not ((u_first <= self.last_update_id + 1 <= u_last) or pu == self.last_update_id):
            self.ready = False
            self.resync_needed = True
            return False
        for p_s, q_s in data.get("b", []):
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q
        for p_s, q_s in data.get("a", []):
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q
        self.last_update_id = u_last
        self.last_event_ms = int(data.get("T") or data.get("E") or int(time.time() * 1000))
        return True

    def compute_12level_notional(self) -> dict[str, float] | None:
        if not self.ready or not self.bids or not self.asks:
            return None
        best_bid = max(self.bids.keys())
        best_ask = min(self.asks.keys())
        mid = 0.5 * (best_bid + best_ask)
        if mid <= 0.0:
            return None
        snap = {}
        min_b = mid * 0.95
        max_a = mid * 1.05
        bid_items = [(p, p * q) for p, q in self.bids.items() if p >= min_b]
        ask_items = [(p, p * q) for p, q in self.asks.items() if p <= max_a]
        for tag, pct in DEPTH_BANDS:
            lo = mid * (1.0 - pct)
            hi = mid * (1.0 + pct)
            snap[f"dep_bid{tag}"] = sum(notl for p, notl in bid_items if p >= lo)
            snap[f"dep_ask{tag}"] = sum(notl for p, notl in ask_items if p <= hi)
        return snap


class CausalAdaptiveThreshold:
    def __init__(
        self,
        target_daily: int,
        n_streams: int,
        fallback_threshold: float,
        persist_path: Path,
        min_threshold: float = 0.590,
        window_hours: int = 168,
    ):
        self.target_daily = int(target_daily)
        self.n_streams = max(1, int(n_streams))
        self.fallback_threshold = float(fallback_threshold)
        self.min_threshold = float(min_threshold)
        self.window_hours = max(6, int(window_hours))
        self.max_len = int(round((self.window_hours / 24.0) * 1440 * self.n_streams))
        self.persist_path = persist_path
        self.buf: deque[float] = deque(maxlen=self.max_len)
        self._last_save_ts = 0.0
        if persist_path.exists():
            try:
                arr = np.load(persist_path)
                for v in arr[-self.max_len:]:
                    if np.isfinite(v):
                        self.buf.append(float(v))
            except Exception:
                pass

    def set_window_hours(self, window_hours: int) -> None:
        wh = max(6, int(window_hours))
        if wh == self.window_hours:
            return
        self.window_hours = wh
        self.max_len = int(round((wh / 24.0) * 1440 * self.n_streams))
        self.buf = deque(list(self.buf)[-self.max_len:], maxlen=self.max_len)

    def set_n_streams(self, n_streams: int) -> None:
        ns = max(1, int(n_streams))
        if ns == self.n_streams:
            return
        self.n_streams = ns
        self.max_len = int(round((self.window_hours / 24.0) * 1440 * self.n_streams))
        self.buf = deque(list(self.buf)[-self.max_len:], maxlen=self.max_len)

    def current_threshold(self) -> float:
        if self.target_daily <= 0 or len(self.buf) < max(200, 120 * self.n_streams):
            return max(self.min_threshold, self.fallback_threshold)
        desired = self.target_daily * (len(self.buf) / float(1440 * self.n_streams))
        q = max(0.0, min(0.9999, 1.0 - desired / float(len(self.buf))))
        raw_thr = float(np.quantile(np.fromiter(self.buf, dtype=np.float32), q))
        return max(self.min_threshold, raw_thr)

    def observe(self, confs: list[float]) -> None:
        for c in confs:
            if np.isfinite(c):
                self.buf.append(float(c))
        if (time.time() - self._last_save_ts) >= 300.0 and len(self.buf) > 0:
            try:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.persist_path.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    np.save(f, np.fromiter(self.buf, dtype=np.float32))
                os.replace(tmp, self.persist_path)
                self._last_save_ts = time.time()
            except Exception:
                pass


class LiveMultiSourceState:
    def __init__(self, max_minutes: int = 1650, macro_max_minutes: int = 10300):
        self.max_minutes = max_minutes
        self.macro_max_minutes = macro_max_minutes
        self.rows: dict[str, dict[int, dict]] = {s: defaultdict(dict) for s in SYMBOLS}
        # Lightweight 7-day (~10,300m) history buffer for exact 2D/3D/7D macro features with zero eval_ms penalty
        self.macro_bars: dict[str, dict[int, dict[str, float]]] = {s: defaultdict(dict) for s in SYMBOLS}
        self.mp_rows: dict[int, dict] = defaultdict(dict)
        self.ext_rows: dict[int, dict] = defaultdict(dict)
        self.s1_rows: dict[int, dict] = defaultdict(dict)
        self.v8_rows: dict[int, dict[str, float]] = defaultdict(dict)
        self.funding: dict[str, list[dict]] = {s: [] for s in SYMBOLS}
        self.books: dict[str, LocalL2OrderBook] = {s: LocalL2OrderBook(s) for s in SYMBOLS}
        self.ws_agg_accum: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS}
        self.live_idx: dict[str, float] = {s: np.nan for s in SYMBOLS}
        self.live_mark: dict[str, float] = {s: np.nan for s in SYMBOLS}
        self.live_mark_sec: dict[str, int] = {s: 0 for s in SYMBOLS}
        self.s1_ws = Spot1sWsAccumulator() if Spot1sWsAccumulator is not None else None
        self.mark_event: asyncio.Event | None = None
        self.last_eval_min: int = -1

    def on_ws_mark_price(self, data: dict) -> None:
        sym = str(data.get("s", "")).upper()
        if sym not in self.rows:
            return
        ev_ms = int(data.get("E", 0))
        m = ev_ms // 60000
        if m < 25_000_000:
            return
        idx_p = float(data.get("i", 0.0))
        mark_p = float(data.get("p", 0.0))
        if idx_p <= 0.0 or mark_p <= 0.0:
            return
        prem = (mark_p / idx_p) - 1.0
        row = self.rows[sym][m]
        if "idx_open" not in row:
            row["idx_open"] = idx_p
        if "prem_open" not in row:
            row["prem_open"] = prem
        row["idx_high"] = max(row.get("idx_high", idx_p), idx_p)
        row["idx_low"] = min(row.get("idx_low", idx_p), idx_p)
        # Never overwrite real Binance Impact-Mid premiumIndexKlines (`prem_close/high/low`) with smooth mark/idx-1!
        row["_ws_prem"] = prem
        if "prem_high" not in row:
            row["prem_high"] = prem
        if "prem_low" not in row:
            row["prem_low"] = prem
        mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
        if f"{mk_p}_open" not in self.mp_rows[m]:
            self.mp_rows[m][f"{mk_p}_open"] = mark_p
        row["idx_close"] = idx_p
        if "prem_close" not in row:
            row["prem_close"] = prem
        row["mark_close"] = mark_p
        row["_live_idx"] = idx_p
        self.live_idx[sym] = idx_p
        self.live_mark[sym] = mark_p
        self.live_mark_sec[sym] = ev_ms // 1000
        if self.mark_event is not None:
            self.mark_event.set()

    def on_ws_agg_trade(self, data: dict) -> None:
        sym = str(data.get("s", "")).upper()
        if sym not in self.rows:
            return
        t_ms = int(data.get("T", 0))
        m = t_ms // 60000
        if m < 25_000_000:
            return
        px = float(data.get("p", 0.0))
        qty = float(data.get("q", 0.0))
        if px <= 0.0 or qty <= 0.0:
            return
        notl = px * qty
        buyer_maker = bool(data.get("m", False))
        acc = self.ws_agg_accum[sym].get(m)
        if acc is None:
            acc = [px, px, px, px, qty, notl, 1.0, 0.0 if buyer_maker else qty, 0.0 if buyer_maker else notl]
            self.ws_agg_accum[sym][m] = acc
        else:
            if px > acc[1]:
                acc[1] = px
            if px < acc[2]:
                acc[2] = px
            acc[3] = px
            acc[4] += qty
            acc[5] += notl
            acc[6] += 1.0
            if not buyer_maker:
                acc[7] += qty
                acc[8] += notl
        row = self.rows[sym][m]
        row["fut_open"] = acc[0]
        row["fut_high"] = acc[1]
        row["fut_low"] = acc[2]
        row["fut_close"] = acc[3]
        row["fut_volume"] = acc[4]
        row["fut_quote_volume"] = acc[5]
        row["fut_count"] = acc[6]
        row["fut_taker_buy_volume"] = acc[7]
        row["fut_taker_buy_quote_volume"] = acc[8]

    def on_ws_depth(self, data: dict) -> None:
        sym = str(data.get("s", "")).upper()
        book = self.books.get(sym)
        if book is None or not book.apply_diff(data):
            return
        ev_ms = book.last_event_ms
        m = ev_ms // 60000
        if m < 25_000_000:
            return
        sec_in_min = (ev_ms % 60000) / 1000.0
        row = self.rows[sym][m]
        if (
            sec_in_min >= 58.0
            or (sec_in_min >= 52.0 and (ev_ms - int(row.get("_depth_ms") or 0)) >= 5000)
            or ("dep_bid02" not in row and sec_in_min >= 25.0)
        ):
            snap = book.compute_12level_notional()
            if snap:
                row.update(snap)
                row["_depth_ms"] = ev_ms
            if sec_in_min >= 58.0:
                idx_now = float(self.live_idx.get(sym, np.nan))
                p_dz = l2_official_premium_index(book, idx_now, imn_usd=25000.0)
                if np.isfinite(p_dz):
                    row["_live_l2_prem"] = p_dz

    def trim(self, cur_min: int) -> None:
        cut = cur_min - self.max_minutes
        macro_cut = cur_min - self.macro_max_minutes
        for s in SYMBOLS:
            for m in [k for k in self.rows[s] if k < cut]:
                del self.rows[s][m]
            for m in [k for k in self.macro_bars[s] if k < macro_cut]:
                del self.macro_bars[s][m]
            for m in [k for k in self.ws_agg_accum[s] if k < cur_min - 10]:
                del self.ws_agg_accum[s][m]
        for store in (self.mp_rows, self.ext_rows, self.s1_rows, self.v8_rows):
            for m in [k for k in store if k < cut]:
                del store[m]

    def _dict_to_df(self, store: dict[int, dict], up_to_min: int, ffill_lim: int = 5) -> pd.DataFrame:
        if not store:
            return pd.DataFrame()
        lo_bound = up_to_min - self.max_minutes
        mins = [m for m in list(store.keys()) if lo_bound <= m <= up_to_min]
        if not mins:
            return pd.DataFrame()
        grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
        # Thread-safe shallow copy snapshot of each minute dict (prevents WS concurrent mutation races)
        rows_snap = []
        for m in grid:
            r_raw = store.get(m)
            rows_snap.append(dict(list(r_raw.items())) if r_raw else {})
        df = pd.DataFrame(rows_snap, index=grid, dtype=np.float32)
        return df.ffill(limit=ffill_lim) if ffill_lim > 0 else df

    def mp_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.mp_rows, up_to_min, ffill_lim=5)

    def ext_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.ext_rows, up_to_min, ffill_lim=5)

    def s1_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.s1_rows, up_to_min, ffill_lim=2)

    def v8_df(self, up_to_min: int) -> pd.DataFrame:
        if not self.v8_rows:
            return pd.DataFrame()
        lo_bound = up_to_min - self.max_minutes
        mins = [m for m in list(self.v8_rows.keys()) if lo_bound <= m <= up_to_min]
        if not mins:
            return pd.DataFrame()
        grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
        df = pd.DataFrame([dict(self.v8_rows.get(m, {})) for m in grid], index=grid, dtype=np.float32)
        dvol_cols = [c for c in df.columns if c.startswith("dvol_")]
        other_cols = [c for c in df.columns if not c.startswith("dvol_")]
        if dvol_cols:
            df[dvol_cols] = df[dvol_cols].ffill(limit=90)
        if other_cols:
            df[other_cols] = df[other_cols].ffill(limit=5)
        return df

    def asset_df(self, symbol: str, up_to_min: int) -> pd.DataFrame:
        buf = self.rows[symbol]
        lo_bound = up_to_min - self.max_minutes
        mins = [m for m in list(buf.keys()) if lo_bound <= m <= up_to_min]
        if not mins:
            return pd.DataFrame()
        grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
        rows_snap = []
        for m in grid:
            r_raw = buf.get(m)
            rows_snap.append(dict(list(r_raw.items())) if r_raw else {})
        df = pd.DataFrame(rows_snap, index=grid)
        expected = [
            "idx_open", "idx_high", "idx_low", "idx_close",
            "fut_open", "fut_high", "fut_low", "fut_close", "fut_volume", "fut_quote_volume", "fut_count", "fut_taker_buy_volume", "fut_taker_buy_quote_volume",
            "spot_open", "spot_high", "spot_low", "spot_close", "spot_volume", "spot_quote_volume", "spot_count", "spot_taker_buy_volume", "spot_taker_buy_quote_volume",
            "prem_open", "prem_high", "prem_low", "prem_close", "mark_close",
            "met_oi", "met_oi_val", "met_top_acct_ls", "met_top_pos_ls", "met_global_ls", "met_taker_ls",
            "dep_bid02", "dep_ask02", "dep_bid10", "dep_ask10", "dep_bid20", "dep_ask20",
            "dep_bid30", "dep_ask30", "dep_bid40", "dep_ask40", "dep_bid50", "dep_ask50",
        ]
        for c in expected:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32) if c in df.columns else np.float32(np.nan)
        met_cols = [c for c in expected if c.startswith("met_")]
        dep_cols = [c for c in expected if c.startswith("dep_")]
        df[met_cols] = df[met_cols].ffill(limit=15)
        df[dep_cols] = df[dep_cols].ffill(limit=10)
        df["timestamp_utc"] = pd.to_datetime(df.index.values * 60, unit="s", utc=True)
        return df

    def funding_df(self, symbol: str) -> pd.DataFrame:
        return pd.DataFrame(self.funding[symbol]) if self.funding[symbol] else pd.DataFrame()


MP_SPECS = [
    ("BTCFDUSD", SPOT_REST + "/api/v3/klines", "sp_btcfdusd"),
    ("BTCUSDC", SPOT_REST + "/api/v3/klines", "sp_btcusdc"),
    ("ETHFDUSD", SPOT_REST + "/api/v3/klines", "sp_ethfdusd"),
    ("ETHUSDC", SPOT_REST + "/api/v3/klines", "sp_ethusdc"),
    ("ETHBTC", SPOT_REST + "/api/v3/klines", "sp_ethbtc"),
    ("FDUSDUSDT", SPOT_REST + "/api/v3/klines", "fx_fdusd"),
    ("USDCUSDT", SPOT_REST + "/api/v3/klines", "fx_usdc"),
    ("BTCUSDC", FAPI_REST + "/fapi/v1/klines", "fu_btcusdc"),
    ("ETHUSDC", FAPI_REST + "/fapi/v1/klines", "fu_ethusdc"),
    ("SOLUSDT", FAPI_REST + "/fapi/v1/klines", "fu_sol"),
    ("BTCDOMUSDT", FAPI_REST + "/fapi/v1/klines", "fu_btcdom"),
]


async def rest_get(session: aiohttp.ClientSession, url: str, timeout_s: float = 4.0):
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
        resp.raise_for_status()
        return await resp.json()


async def refresh_binance_core_klines(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    limit: int = 3,
    timeout_s: float = 4.0,
    expect_min: int | None = None,
) -> None:
    async def one_sym(sym: str):
        idx_k, fut_k, spot_k, prem_k, mark_k = await asyncio.gather(
            rest_get(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines?pair={sym}&interval=1m&limit={limit}", timeout_s),
            rest_get(session, f"{FAPI_REST}/fapi/v1/klines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
            rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
            rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndexKlines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
            rest_get(session, f"{FAPI_REST}/fapi/v1/markPriceKlines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
        )
        # If Binance REST cache hasn't rolled over to expect_min yet, retry once after 350ms
        if expect_min is not None:
            idx_max_m = max((int(r[0]) // 60000 for r in idx_k), default=-1)
            fut_max_m = max((int(r[0]) // 60000 for r in fut_k), default=-1)
            if idx_max_m < expect_min or fut_max_m < expect_min:
                await asyncio.sleep(0.35)
                idx_k, fut_k, spot_k, prem_k, mark_k = await asyncio.gather(
                    rest_get(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines?pair={sym}&interval=1m&limit={limit}", timeout_s),
                    rest_get(session, f"{FAPI_REST}/fapi/v1/klines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
                    rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
                    rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndexKlines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
                    rest_get(session, f"{FAPI_REST}/fapi/v1/markPriceKlines?symbol={sym}&interval=1m&limit={limit}", timeout_s),
                )

        idx_has_new = expect_min is None or any(int(r[0]) // 60000 >= expect_min for r in idx_k)
        for r in idx_k:
            m = int(r[0]) // 60000
            row = state.rows[sym][m]
            o_v, h_v, l_v, c_v = float(r[1]), float(r[2]), float(r[3]), float(r[4])
            # Never erase a sharper WS spike on prev_min if REST hasn't rolled over yet
            if (not idx_has_new) and expect_min is not None and m == expect_min - 1 and "idx_high" in row:
                row["idx_open"] = o_v
                row["idx_high"] = max(float(row["idx_high"]), h_v)
                row["idx_low"] = min(float(row["idx_low"]), l_v)
            else:
                row.update({"idx_open": o_v, "idx_high": h_v, "idx_low": l_v, "idx_close": c_v})
            state.macro_bars[sym][m]["idx_close"] = c_v
        for r in fut_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "fut_open": float(r[1]), "fut_high": float(r[2]), "fut_low": float(r[3]), "fut_close": float(r[4]),
                "fut_volume": float(r[5]), "fut_quote_volume": float(r[7]), "fut_count": float(r[8]),
                "fut_taker_buy_volume": float(r[9]), "fut_taker_buy_quote_volume": float(r[10]),
            })
            state.macro_bars[sym][m].update({
                "fut_volume": float(r[5]),
                "fut_quote_volume": float(r[7]),
                "fut_taker_buy_quote_volume": float(r[10]),
            })
        for r in spot_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "spot_open": float(r[1]), "spot_high": float(r[2]), "spot_low": float(r[3]), "spot_close": float(r[4]),
                "spot_volume": float(r[5]), "spot_quote_volume": float(r[7]), "spot_count": float(r[8]),
                "spot_taker_buy_volume": float(r[9]), "spot_taker_buy_quote_volume": float(r[10]),
            })
            state.macro_bars[sym][m].update({
                "spot_quote_volume": float(r[7]),
                "spot_taker_buy_quote_volume": float(r[10]),
            })
        for r in prem_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({"prem_open": float(r[1]), "prem_high": float(r[2]), "prem_low": float(r[3]), "prem_close": float(r[4])})
        for r in mark_k:
            m = int(r[0]) // 60000
            state.rows[sym][m]["mark_close"] = float(r[4])
            mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
            state.mp_rows[m][f"{mk_p}_open"] = float(r[1])

    await asyncio.gather(*(one_sym(s) for s in SYMBOLS))


async def _fetch_paginated_klines(
    session: aiohttp.ClientSession,
    url_base: str,
    query_prefix: str,
    total_bars: int,
    max_per_req: int,
    timeout_s: float = 10.0,
) -> list:
    out: list = []
    end_ms: int | None = None
    while len(out) < total_bars:
        lim = min(max_per_req, total_bars - len(out))
        u = f"{url_base}?{query_prefix}&interval=1m&limit={lim}"
        if end_ms is not None:
            u += f"&endTime={end_ms}"
        batch = await rest_get(session, u, timeout_s)
        if not batch:
            break
        out = batch + out
        if len(batch) < lim:
            break
        end_ms = int(batch[0][0]) - 1
    return out[-total_bars:]


async def backfill_7d_macro_klines(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    idx_minutes: int = 10200,
    flow_minutes: int = 4500,
) -> dict[str, int]:
    """
    Paginated bootstrap backfill of 7-day (10,200m) index prices + 3-day (4,500m) futures/spot flows
    so 2D (`idx_ret_2880`/`idx_z_2880`), 3D (`mac_comb_flow_3d`/`mac_vs_fvwap_3d_vn`/`mtf_ret3_1440`),
    and 7D (`vol7d`/`sym_vol_ratio_1d_7d`) features are 100% populated from minute 1 without slowing eval_ms!
    """
    counts: dict[str, int] = {}

    async def one_sym(sym: str):
        idx_k, fut_k, spot_k = await asyncio.gather(
            _fetch_paginated_klines(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines", f"pair={sym}", idx_minutes, 1500),
            _fetch_paginated_klines(session, f"{FAPI_REST}/fapi/v1/klines", f"symbol={sym}", flow_minutes, 1500),
            _fetch_paginated_klines(session, f"{SPOT_REST}/api/v3/klines", f"symbol={sym}", flow_minutes, 1000),
        )
        mb = state.macro_bars[sym]
        for r in idx_k:
            mb[int(r[0]) // 60000]["idx_close"] = float(r[4])
        for r in fut_k:
            mb[int(r[0]) // 60000].update({
                "fut_volume": float(r[5]),
                "fut_quote_volume": float(r[7]),
                "fut_taker_buy_quote_volume": float(r[10]),
            })
        for r in spot_k:
            mb[int(r[0]) // 60000].update({
                "spot_quote_volume": float(r[7]),
                "spot_taker_buy_quote_volume": float(r[10]),
            })
        counts[sym] = len(mb)

    await asyncio.gather(*(one_sym(s) for s in SYMBOLS))
    return counts


async def refresh_clock_and_funding(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    prev_offset: float = 0.0,
) -> float:
    """Refresh Binance server clock_offset and 8h fundingRate history (called at startup + every 20 min)."""
    new_offset = prev_offset
    try:
        t0 = time.time()
        st_js = await rest_get(session, f"{FAPI_REST}/fapi/v1/time", 5.0)
        cand = 0.5 * (t0 + time.time()) - float(st_js["serverTime"]) / 1000.0
        if abs(cand) < 60.0:
            new_offset = cand
    except Exception:
        pass

    async def one_fund(sym: str):
        try:
            fr = await rest_get(session, f"{FAPI_REST}/fapi/v1/fundingRate?symbol={sym}&limit=30", 8.0)
            if isinstance(fr, list) and fr:
                state.funding[sym] = [
                    {"calc_time": int(x["fundingTime"]), "last_funding_rate": float(x["fundingRate"])}
                    for x in fr
                ]
        except Exception:
            pass

    await asyncio.gather(*(one_fund(s) for s in SYMBOLS))
    return new_offset


def patch_long_horizon_macro_features(
    state: LiveMultiSourceState,
    sym: str,
    eval_min: int,
    X_lin: pd.DataFrame,
    X_gbdt: pd.DataFrame,
    M_row: np.ndarray,
) -> None:
    """
    Compute exact 2D (2880m), 3D (4320m), and 7D (10080m) rolling features from the lightweight
    10,200-minute `state.macro_bars[sym]` up to strictly finalized bar `eval_min - 1` (zero lookahead!)
    in < 2ms, avoiding 6x DataFrame overhead on the main 1,650-row feature pipeline.
    """
    mb = state.macro_bars.get(sym)
    if not mb:
        return
    last_m = eval_min - 1
    first_m = last_m - 10090
    if last_m not in mb:
        return

    n = last_m - first_m + 1
    ic = np.full(n, np.nan, dtype=np.float64)
    fv = np.full(n, np.nan, dtype=np.float64)
    fqv = np.full(n, np.nan, dtype=np.float64)
    ftb = np.full(n, np.nan, dtype=np.float64)
    sqv = np.full(n, np.nan, dtype=np.float64)
    stb = np.full(n, np.nan, dtype=np.float64)

    for m, d in mb.items():
        if first_m <= m <= last_m:
            idx = m - first_m
            if "idx_close" in d:
                ic[idx] = d["idx_close"]
            if "fut_volume" in d:
                fv[idx] = d["fut_volume"]
                fqv[idx] = d["fut_quote_volume"]
                ftb[idx] = d["fut_taker_buy_quote_volume"]
            if "spot_quote_volume" in d:
                sqv[idx] = d["spot_quote_volume"]
                stb[idx] = d["spot_taker_buy_quote_volume"]

    if not np.isfinite(ic[-1]) or ic[-1] <= 0.0:
        return

    lp = np.log(np.maximum(ic, 1e-9))
    r1 = np.diff(lp)  # length n - 1, aligned so r1[-1] = lp[-1] - lp[-2]

    def _safe_std(arr: np.ndarray, min_p: int) -> float:
        ok = arr[np.isfinite(arr)]
        if len(ok) < min_p:
            return np.nan
        return float(np.std(ok, ddof=1))

    v60 = _safe_std(r1[-60:], 20)
    v1440 = _safe_std(r1[-1440:], 180)
    v7d = _safe_std(r1[-10080:], 1440)
    vol60 = max(v60, 1e-5) if np.isfinite(v60) else np.nan
    vol1440 = max(v1440, 1e-5) if np.isfinite(v1440) else np.nan
    vol7d = max(v7d, 1e-5) if np.isfinite(v7d) else np.nan

    lin_updates: dict[str, float] = {}
    gbdt_updates: dict[str, float] = {}

    # 1. 2D (2880m): idx_ret_2880 & idx_z_2880
    if n > 2880 and np.isfinite(lp[-2881]):
        lin_updates["idx_ret_2880"] = float(lp[-1] - lp[-2881])
    w2880 = ic[-2880:]
    ok2880 = w2880[np.isfinite(w2880)]
    if len(ok2880) >= 720:
        lin_updates["idx_z_2880"] = float((ic[-1] - np.mean(ok2880)) / max(float(np.std(ok2880, ddof=1)), 1e-8))

    # 2. 3D (4320m): mtf_ret3_1440_vn, mtf_signed_eff3_1440, sym_mtf_eff3_1440
    if n > 4320 and np.isfinite(lp[-4321]) and np.isfinite(vol60):
        ret_3d = float(lp[-1] - lp[-4321])
        r3_vn = float(np.clip(ret_3d / (vol60 * np.sqrt(4320.0)), -8.0, 8.0))
        lin_updates["mtf_ret3_1440_vn"] = r3_vn
        gbdt_updates["mtf_ret3_1440_vn"] = r3_vn

        ar_3d = np.abs(r1[-4320:])
        ok_ar = ar_3d[np.isfinite(ar_3d)]
        if len(ok_ar) >= 1440:
            eff_3d = float(np.clip(abs(ret_3d) / max(float(np.sum(ok_ar)), 1e-8), 0.0, 1.0))
            s_eff_3d = float(np.sign(ret_3d) * eff_3d)
            lin_updates["mtf_signed_eff3_1440"] = s_eff_3d
            gbdt_updates["mtf_signed_eff3_1440"] = s_eff_3d
            gbdt_updates["sym_mtf_eff3_1440"] = eff_3d

    # 3. 3D (4320m) Institutional Orderflow & VWAP: mac_comb_flow_3d, mac_vs_fvwap_3d_vn
    fqv_3d = fqv[-4320:]
    ftb_3d = ftb[-4320:]
    fv_3d = fv[-4320:]
    sqv_3d = sqv[-4320:]
    stb_3d = stb[-4320:]
    ok_f = np.isfinite(fqv_3d) & np.isfinite(ftb_3d) & np.isfinite(fv_3d)
    ok_s = np.isfinite(sqv_3d) & np.isfinite(stb_3d)
    if ok_f.sum() >= 1080 and ok_s.sum() >= 1080:
        f_fl = float(np.sum(2.0 * ftb_3d[ok_f] - fqv_3d[ok_f]) / max(float(np.sum(fqv_3d[ok_f])), 1e-9))
        s_fl = float(np.sum(2.0 * stb_3d[ok_s] - sqv_3d[ok_s]) / max(float(np.sum(sqv_3d[ok_s])), 1e-9))
        comb_3d = 0.5 * (f_fl + s_fl)
        lin_updates["mac_comb_flow_3d"] = comb_3d
        gbdt_updates["mac_comb_flow_3d"] = comb_3d
    if ok_f.sum() >= 1080 and np.isfinite(vol1440):
        vw_3d = float(np.sum(fqv_3d[ok_f]) / max(float(np.sum(fv_3d[ok_f])), 1e-9))
        if vw_3d > 0.0:
            vs_vw = float(np.clip(np.log(max(ic[-1], 1e-9) / max(vw_3d, 1e-9)) / (vol1440 * np.sqrt(4320.0)), -8.0, 8.0))
            lin_updates["mac_vs_fvwap_3d_vn"] = vs_vw
            gbdt_updates["mac_vs_fvwap_3d_vn"] = vs_vw

    # 4. 7D (10080m) Volatility Ratio: sym_vol_ratio_1d_7d + ForwardMagnitudeModel col #9
    if np.isfinite(vol1440) and np.isfinite(vol7d):
        vr_1d_7d = float(np.clip(vol1440 / vol7d, 0.25, 4.0))
        gbdt_updates["sym_vol_ratio_1d_7d"] = vr_1d_7d
        if M_row is not None and M_row.shape[1] > 9:
            M_row[0, 9] = np.float32(vr_1d_7d)

    # 5. 7D (10080m) Demeaned Funding Window Modulator (`v8_mod_fund_carry_win`) from 30D `state.funding[sym]`!
    # Matches features.py::attach_funding_rate (`fmin = calc_time // 60000`, `.shift(1)` => strictly `<= eval_min - 1`)!
    fund_list = state.funding.get(sym) or []
    if fund_list:
        f_by_min: dict[int, float] = {}
        for x in fund_list:
            fm = int(x["calc_time"]) // 60000
            if fm <= last_m:
                f_by_min[fm] = float(x["last_funding_rate"])
        if f_by_min:
            f_mins = np.array(sorted(f_by_min.keys()), dtype=np.int64)
            f_vals = np.array([f_by_min[m] for m in f_mins], dtype=np.float64)
            m_grid = np.arange(last_m - 10079, last_m + 1, dtype=np.int64)
            pos_idx = np.searchsorted(f_mins, m_grid, side="right") - 1
            valid_f = pos_idx >= 0
            if valid_f.sum() >= 480:
                fr_series = f_vals[pos_idx[valid_f]]
                fr_cur = float(fr_series[-1])
                fr_dem = fr_cur - float(np.mean(fr_series))
                mod_8h = float(eval_min % 480)
                dist_8h = min(mod_8h, 480.0 - mod_8h)
                fund_win = float(np.exp(-0.5 * (dist_8h / 15.0) ** 2))
                fcw = float(np.clip(-fr_dem * 10000.0 * fund_win, -6.0, 6.0))
                lin_updates["v8_mod_fund_carry_win"] = fcw
                gbdt_updates["v8_mod_fund_carry_win"] = fcw

    last_idx_l = X_lin.index[-1]
    for col, val in lin_updates.items():
        if col in X_lin.columns and np.isfinite(val):
            X_lin.at[last_idx_l, col] = np.float32(val)
    last_idx_g = X_gbdt.index[-1]
    for col, val in gbdt_updates.items():
        if col in X_gbdt.columns and np.isfinite(val):
            X_gbdt.at[last_idx_g, col] = np.float32(val)


async def refresh_multipair(session: aiohttp.ClientSession, state: LiveMultiSourceState, limit: int = 3, timeout_s: float = 3.5) -> None:
    async def one_mp(sym: str, base_u: str, pref: str):
        try:
            kl = await rest_get(session, f"{base_u}?symbol={sym}&interval=1m&limit={limit}", timeout_s)
            for r in kl:
                m = int(r[0]) // 60000
                state.mp_rows[m].update({
                    f"{pref}_open": float(r[1]), f"{pref}_close": float(r[4]),
                    f"{pref}_quote_volume": float(r[7]), f"{pref}_taker_buy_quote_volume": float(r[10]),
                })
        except Exception:
            pass
    await asyncio.gather(*(one_mp(s, u, p) for s, u, p in MP_SPECS))


async def refresh_external_constituents(session: aiohttp.ClientSession, state: LiveMultiSourceState, limit: int = 4, timeout_s: float = 3.0) -> None:
    async def pull_one(asset: str, venue: str):
        a = asset.lower()
        try:
            if venue == "okx":
                js = await rest_get(session, f"https://www.okx.com/api/v5/market/candles?instId={asset}-USDT&bar=1m&limit={min(limit, 300)}", timeout_s)
                for x in js.get("data") or []:
                    m = int(x[0]) // 60000
                    state.ext_rows[m].update({f"okx_{a}_open": float(x[1]), f"okx_{a}_high": float(x[2]), f"okx_{a}_low": float(x[3]), f"okx_{a}_close": float(x[4]), f"okx_{a}_qv": float(x[7])})
            elif venue == "cb":
                js = await rest_get(session, f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?granularity=60", timeout_s)
                if isinstance(js, list):
                    for x in js[:limit]:
                        m = int(x[0]) // 60
                        state.ext_rows[m].update({f"cb_{a}_open": float(x[3]), f"cb_{a}_high": float(x[2]), f"cb_{a}_low": float(x[1]), f"cb_{a}_close": float(x[4]), f"cb_{a}_qv": float(x[5]) * float(x[4])})
            elif venue == "kc":
                now_s = int(time.time())
                js = await rest_get(session, f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={asset}-USDT&startAt={now_s - limit*65}", timeout_s)
                for x in (js.get("data") or [])[:limit]:
                    m = int(x[0]) // 60
                    state.ext_rows[m].update({f"kc_{a}_open": float(x[1]), f"kc_{a}_high": float(x[3]), f"kc_{a}_low": float(x[4]), f"kc_{a}_close": float(x[2]), f"kc_{a}_qv": float(x[6])})
            elif venue == "bs":
                js = await rest_get(session, f"https://www.bitstamp.net/api/v2/ohlc/{a}usd/?step=60&limit={min(limit, 1000)}", timeout_s)
                for x in ((js.get("data") or {}).get("ohlc") or []):
                    m = int(x["timestamp"]) // 60
                    state.ext_rows[m].update({f"bs_{a}_open": float(x["open"]), f"bs_{a}_high": float(x["high"]), f"bs_{a}_low": float(x["low"]), f"bs_{a}_close": float(x["close"]), f"bs_{a}_qv": float(x["volume"]) * float(x["close"])})
            elif venue == "bg":
                js = await rest_get(session, f"https://api.bitget.com/api/v2/spot/market/candles?symbol={asset}USDT&granularity=1min&limit={min(limit, 200)}", timeout_s)
                for x in js.get("data") or []:
                    m = int(x[0]) // 60000
                    state.ext_rows[m].update({f"bg_{a}_open": float(x[1]), f"bg_{a}_high": float(x[2]), f"bg_{a}_low": float(x[3]), f"bg_{a}_close": float(x[4]), f"bg_{a}_qv": float(x[6])})
        except Exception:
            pass

    await asyncio.gather(*(pull_one(asset, v) for asset in ("BTC", "ETH") for v in ("okx", "cb", "kc", "bs", "bg")))


async def refresh_1s_spot_micro(session: aiohttp.ClientSession, state: LiveMultiSourceState, prev_min: int, timeout_s: float = 3.0) -> None:
    s_ms = prev_min * 60000
    e_ms = s_ms + 59999

    async def one_1s(sym: str, pref: str, fx_only: bool = False):
        try:
            kl = await rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1s&startTime={s_ms}&endTime={e_ms}&limit=60", timeout_s)
            if kl and len(kl) < 58:
                await asyncio.sleep(0.25)
                kl2 = await rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1s&startTime={s_ms}&endTime={e_ms}&limit=60", timeout_s)
                if kl2 and len(kl2) >= len(kl):
                    kl = kl2
            if not kl or len(kl) < 10:
                return
            c = np.array([float(r[4]) for r in kl], dtype=np.float64)
            if len(c) < 60:
                c = np.pad(c, (60 - len(c), 0), mode="edge")
            if fx_only:
                state.s1_rows[prev_min].update({f"{pref}_c59": float(c[-1]), f"{pref}_ret5s": float(np.log(max(c[-1], EPS) / max(c[-6], EPS)))})
                return
            o = np.array([float(r[1]) for r in kl], dtype=np.float64)
            v = np.array([float(r[5]) for r in kl], dtype=np.float64)
            qv = np.array([float(r[7]) for r in kl], dtype=np.float64)
            cnt = np.array([float(r[8]) for r in kl], dtype=np.float64)
            tb = np.array([float(r[10]) for r in kl], dtype=np.float64)
            if len(qv) < 60:
                pad_n = 60 - len(qv)
                o = np.pad(o, (pad_n, 0), mode="edge")
                v = np.pad(v, (pad_n, 0))
                qv = np.pad(qv, (pad_n, 0))
                cnt = np.pad(cnt, (pad_n, 0))
                tb = np.pad(tb, (pad_n, 0))
            sg = 2.0 * tb - qv
            R = np.empty(60, dtype=np.float64)
            R[0] = np.log(max(c[0], EPS) / max(o[0], EPS))
            R[1:] = np.log(np.maximum(c[1:], EPS) / np.maximum(c[:-1], EPS))
            rv2 = float(np.sum(R * R))
            rv1s = float(np.sqrt(max(rv2, 0.0)))
            bv = float((np.pi / 2.0) * (60.0 / 59.0) * np.sum(np.abs(R[1:]) * np.abs(R[:-1])))
            jump = float(np.clip((rv2 - bv) / max(rv2, EPS), 0.0, 1.0))
            semivar = float((np.sum(np.where(R > 0, R * R, 0.0)) - np.sum(np.where(R < 0, R * R, 0.0))) / max(rv2, EPS))
            v5 = float(v[-5:].sum())
            qv5 = float(qv[-5:].sum())
            v15 = float(v[-15:].sum())
            qv15 = float(qv[-15:].sum())
            vwap5 = (qv5 / v5) if v5 > EPS else float(c[-1])
            vwap15 = (qv15 / v15) if v15 > EPS else float(c[-1])
            qv_tot = max(float(qv.sum()), EPS)
            cnt_tot = max(float(cnt.sum()), 1.0)
            state.s1_rows[prev_min].update({
                f"{pref}_c59": float(c[-1]),
                f"{pref}_vwap5s": float(vwap5),
                f"{pref}_vwap15s": float(vwap15),
                f"{pref}_ret3s": float(np.log(max(c[-1], EPS) / max(c[-4], EPS))),
                f"{pref}_ret5s": float(np.log(max(c[-1], EPS) / max(c[-6], EPS))),
                f"{pref}_ret10s": float(np.log(max(c[-1], EPS) / max(c[-11], EPS))),
                f"{pref}_ret15s": float(np.log(max(c[-1], EPS) / max(c[-16], EPS))),
                f"{pref}_ret30s": float(np.log(max(c[-1], EPS) / max(c[-31], EPS))),
                f"{pref}_flow5s": float(sg[-5:].sum() / max(qv5, EPS)),
                f"{pref}_flow15s": float(sg[-15:].sum() / max(qv15, EPS)),
                f"{pref}_flow_first45s": float(sg[:45].sum() / max(float(qv[:45].sum()), EPS)),
                f"{pref}_qv5s_share": float(qv5 / qv_tot),
                f"{pref}_cnt5s_share": float(float(cnt[-5:].sum()) / cnt_tot),
                f"{pref}_rv1s": rv1s,
                f"{pref}_jump1s": jump,
                f"{pref}_semivar1s": semivar,
            })
        except Exception:
            pass

    await asyncio.gather(
        one_1s("BTCUSDT", "s1_btc"),
        one_1s("ETHUSDT", "s1_eth"),
        one_1s("BTCFDUSD", "s1_btcfd"),
        one_1s("ETHFDUSD", "s1_ethfd"),
        one_1s("FDUSDUSDT", "s1_fxfd", fx_only=True),
    )


async def resync_orderbook(session: aiohttp.ClientSession, state: LiveMultiSourceState, sym: str) -> None:
    try:
        book = await rest_get(session, f"{FAPI_REST}/fapi/v1/depth?symbol={sym}&limit=1000", 6.0)
        state.books[sym].load_snapshot(book)
        prev_min = int(time.time() // 60) - 1
        snap = state.books[sym].compute_12level_notional()
        if snap:
            state.rows[sym][prev_min].update(snap)
            state.rows[sym][prev_min]["_depth_ms"] = int(time.time() * 1000)
    except Exception:
        pass


async def refresh_metrics_and_depth(session: aiohttp.ClientSession, state: LiveMultiSourceState, use_ws_book: bool = True, timeout_s: float = 3.5) -> None:
    prev_min = int(time.time() // 60) - 1

    async def one_sym(sym: str):
        try:
            oi, ta, tp, gl, tk = await asyncio.gather(
                rest_get(session, f"{FAPI_REST}/futures/data/openInterestHist?symbol={sym}&period=5m&limit=30", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortAccountRatio?symbol={sym}&period=5m&limit=30", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortPositionRatio?symbol={sym}&period=5m&limit=30", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=30", timeout_s),
                rest_get(session, f"{FAPI_REST}/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=30", timeout_s),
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
        if use_ws_book and state.books[sym].ready:
            if "dep_bid02" not in state.rows[sym][prev_min]:
                snap = state.books[sym].compute_12level_notional()
                if snap:
                    state.rows[sym][prev_min].update(snap)
                    state.rows[sym][prev_min]["_depth_ms"] = state.books[sym].last_event_ms
        else:
            await resync_orderbook(session, state, sym)

    await asyncio.gather(*(one_sym(s) for s in SYMBOLS))


async def binance_ws_market_loop(session: aiohttp.ClientSession, state: LiveMultiSourceState) -> None:
    streams = [f"{s.lower()}@{ch}" for s in SYMBOLS for ch in ("markPrice@1s", "aggTrade")]
    ws_url = FAPI_WS_MARKET + "/".join(streams)
    attempt = 0
    while True:
        try:
            async with session.ws_connect(ws_url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                print(f"[{utc_str(time.time())}] [V7] Binance /market/stream connected", flush=True)
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        data = payload.get("data", payload)
                        ev = data.get("e")
                        if ev == "markPriceUpdate":
                            state.on_ws_mark_price(data)
                        elif ev == "aggTrade":
                            state.on_ws_agg_trade(data)
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [V7] /market/stream err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def binance_ws_depth_loop(session: aiohttp.ClientSession, state: LiveMultiSourceState) -> None:
    streams = [f"{s.lower()}@depth@100ms" for s in SYMBOLS]
    ws_url = FAPI_WS_PUBLIC + "/".join(streams)
    attempt = 0
    while True:
        try:
            async with session.ws_connect(ws_url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                print(f"[{utc_str(time.time())}] [V7] Binance /public/stream depth connected", flush=True)
                await asyncio.gather(*(resync_orderbook(session, state, s) for s in SYMBOLS))
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        data = payload.get("data", payload)
                        if data.get("e") == "depthUpdate":
                            state.on_ws_depth(data)
                            sym = str(data.get("s", "")).upper()
                            if sym in state.books and state.books[sym].resync_needed:
                                state.books[sym].resync_needed = False
                                asyncio.create_task(resync_orderbook(session, state, sym))
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [V7] /public/stream err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def binance_ws_spot_1s_loop(session: aiohttp.ClientSession, state: LiveMultiSourceState) -> None:
    """In-process Binance Spot `@kline_1s` WS accumulator eliminating 1-minute `s1_*` lag at Phase B."""
    if state.s1_ws is None or not SPOT_1S_STREAM_SPECS:
        return
    streams = [f"{s.lower()}@kline_1s" for s in SPOT_1S_STREAM_SPECS]
    ws_url = SPOT_WS_COMBINED + "/".join(streams)
    attempt = 0
    while True:
        try:
            async with session.ws_connect(ws_url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                print(f"[{utc_str(time.time())}] [V8.3] Binance Spot @kline_1s WS connected ({len(streams)} pairs)", flush=True)
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        data = payload.get("data", payload)
                        if data.get("e") == "kline" and "k" in data:
                            sym = str(data.get("s", "")).upper()
                            fin_m = state.s1_ws.on_kline_1s(sym, data["k"])
                            if fin_m is not None:
                                fin_vals = state.s1_ws.finalized.get(fin_m)
                                if fin_vals:
                                    state.s1_rows[fin_m].update(fin_vals)
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [V8.3] Spot @kline_1s WS err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


def evaluate_v7_sync(
    models: dict[int, DualRepSuperEnsemble],
    state: LiveMultiSourceState,
    eval_min: int,
    allowed_horizons: list[int],
) -> list[dict[str, Any]]:
    df_b = state.asset_df("BTCUSDT", eval_min)
    df_e = state.asset_df("ETHUSDT", eval_min)
    if len(df_b) < 260 or len(df_e) < 260:
        return []
    df_mp = state.mp_df(eval_min)
    df_ext = state.ext_df(eval_min)
    df_s1 = state.s1_df(eval_min)

    Xb_l, mb, _, _ = build_v6_linear_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1)
    Xe_l, me, _, _ = build_v6_linear_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1)
    Xb_g = build_v6_spoof_free_gbdt_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1)
    Xe_g = build_v6_spoof_free_gbdt_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1)
    Mb_row = build_forward_magnitude_features(df_b, mb["sig10"])[-1:, :].copy()
    Me_row = build_forward_magnitude_features(df_e, me["sig10"])[-1:, :].copy()
    patch_long_horizon_macro_features(state, "BTCUSDT", eval_min, Xb_l, Xb_g, Mb_row)
    patch_long_horizon_macro_features(state, "ETHUSDT", eval_min, Xe_l, Xe_g, Me_row)
    sig_row = {
        "BTCUSDT": np.array([float(mb["sig10"].iloc[-1])], dtype=np.float64),
        "ETHUSDT": np.array([float(me["sig10"].iloc[-1])], dtype=np.float64),
    }
    mag_row = {"BTCUSDT": Mb_row, "ETHUSDT": Me_row}

    raw_z, z_lin_d, z_nl_d = {}, {}, {}
    for h, mdl in models.items():
        xb_l_row = Xb_l[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32)
        xe_l_row = Xe_l[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32)
        xb_g_row = Xb_g[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32)
        xe_g_row = Xe_g[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32)

        hb = mdl.predict_head_logits(xb_l_row, xb_g_row, "BTCUSDT")
        he = mdl.predict_head_logits(xe_l_row, xe_g_row, "ETHUSDT")
        if hasattr(mdl, "combine_components"):
            zlb, znb, zdb = mdl.combine_components(hb)
            zle, zne, zde = mdl.combine_components(he)
            z_lin_d[h] = {"BTCUSDT": float(zlb[0]), "ETHUSDT": float(zle[0])}
            z_nl_d[h] = {"BTCUSDT": float(znb[0]), "ETHUSDT": float(zne[0])}
            raw_z[h] = {"BTCUSDT": float(zdb[0]), "ETHUSDT": float(zde[0])}
        else:
            z_lin_d[h] = {"BTCUSDT": 0.0, "ETHUSDT": 0.0}
            z_nl_d[h] = {"BTCUSDT": 0.0, "ETHUSDT": 0.0}
            raw_z[h] = {
                "BTCUSDT": float(mdl.combine_raw_score(hb)[0]),
                "ETHUSDT": float(mdl.combine_raw_score(he)[0]),
            }

    signals = []
    for h in sorted(models.keys()):
        if h not in allowed_horizons:
            continue
        mdl = models[h]
        v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
        mag_m = getattr(mdl, "mag_model", None)
        for sym in ("BTCUSDT", "ETHUSDT"):
            zf = raw_z[h][sym]
            if h == 10 and 30 in raw_z:
                zf += 0.14 * raw_z[30][sym] + (0.05 * raw_z[60][sym] if 60 in raw_z else 0.0)
            elif h == 30 and 10 in raw_z:
                zf += 0.15 * raw_z[10][sym] + (0.08 * raw_z[60][sym] if 60 in raw_z else 0.0)
            elif h == 60 and 30 in raw_z:
                zf += 0.15 * raw_z[30][sym]

            epi_m = 1.0
            if hasattr(mdl, "epistemic_multiplier"):
                epi_m = float(mdl.epistemic_multiplier(
                    np.array([z_lin_d[h][sym]], dtype=np.float64),
                    np.array([z_nl_d[h][sym]], dtype=np.float64),
                )[0])
            vm = 1.0
            if mag_m is not None and v_alpha != 0.0:
                vm = float(mag_m.vol_multiplier(mag_row[sym], sig_row[sym], sym, alpha=v_alpha)[0])

            zf_mod = zf * epi_m * vm
            z_u = np.array([[zf_mod / max(getattr(mdl, "z_scale_std", 1.0), 1e-6)]], dtype=np.float64)
            prob_up = float(mdl.calibrator.predict_proba(z_u)[0, 1]) if mdl.calibrator is not None else float(1.0 / (1.0 + np.exp(-zf_mod)))
            conf = max(prob_up, 1.0 - prob_up)
            entry_px = state.rows[sym].get(eval_min, {}).get("idx_open") or state.rows[sym].get(eval_min, {}).get("_live_idx")
            depth_ms = state.rows[sym].get(eval_min - 1, {}).get("_depth_ms", 0)
            if entry_px is not None:
                signals.append({
                    "symbol": sym,
                    "horizon": h,
                    "raw_z": zf,
                    "epi_mult": epi_m,
                    "vol_mult": vm,
                    "prob_up": prob_up,
                    "confidence": conf,
                    "direction": "LONG" if prob_up >= 0.5 else "SHORT",
                    "entry_price": float(entry_px),
                    "depth_ms": int(depth_ms),
                })
    return signals


def load_dep_cache(state: LiveMultiSourceState, cur_min: int) -> int:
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


def save_dep_cache(state: LiveMultiSourceState, cur_min: int) -> None:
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


async def refresh_v8_cross_venue(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    limit: int = 4,
    fetch_dvol: bool = False,
    timeout_s: float = 4.0,
) -> None:
    """Fetch clean V8 cross-venue 1m candles (byb_spot, byb_perp, okx_swap) + strictly causal hourly Deribit DVOL (NO cb_usdt!)."""
    async def one_asset(asset: str):
        a = asset.lower()
        try:
            u_bs = f"https://api.bybit.com/v5/market/kline?category=spot&symbol={asset}USDT&interval=1&limit={min(limit, 1000)}"
            js = await rest_get(session, u_bs, timeout_s)
            for r in ((js.get("result") or {}).get("list") or []):
                m = int(r[0]) // 60000
                state.v8_rows[m][f"byb_spot_{a}_high"] = float(r[2])
                state.v8_rows[m][f"byb_spot_{a}_low"] = float(r[3])
                state.v8_rows[m][f"byb_spot_{a}_close"] = float(r[4])
                state.v8_rows[m][f"byb_spot_{a}_qv"] = float(r[6])
        except Exception:
            pass
        try:
            u_bp = f"https://api.bybit.com/v5/market/kline?category=linear&symbol={asset}USDT&interval=1&limit={min(limit, 1000)}"
            js = await rest_get(session, u_bp, timeout_s)
            for r in ((js.get("result") or {}).get("list") or []):
                m = int(r[0]) // 60000
                state.v8_rows[m][f"byb_perp_{a}_high"] = float(r[2])
                state.v8_rows[m][f"byb_perp_{a}_low"] = float(r[3])
                state.v8_rows[m][f"byb_perp_{a}_close"] = float(r[4])
                state.v8_rows[m][f"byb_perp_{a}_qv"] = float(r[6])
        except Exception:
            pass
        try:
            u_os = f"https://www.okx.com/api/v5/market/candles?instId={asset}-USDT-SWAP&bar=1m&limit={min(limit, 300)}"
            js = await rest_get(session, u_os, timeout_s)
            for r in (js.get("data") or []):
                m = int(r[0]) // 60000
                state.v8_rows[m][f"okx_swap_{a}_high"] = float(r[2])
                state.v8_rows[m][f"okx_swap_{a}_low"] = float(r[3])
                state.v8_rows[m][f"okx_swap_{a}_close"] = float(r[4])
                state.v8_rows[m][f"okx_swap_{a}_qv"] = float(r[7])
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
                    m_close = int(r[0]) // 60000 + 59
                    state.v8_rows[m_close][f"dvol_{a}_close"] = float(r[4])
                    state.v8_rows[m_close][f"dvol_{a}_hl"] = max(0.0, float(r[2]) - float(r[3]))
            except Exception:
                pass

    await asyncio.gather(one_asset("BTC"), one_asset("ETH"))


async def backfill_24h_metrics_and_mp(
    session: aiohttp.ClientSession,
    state: LiveMultiSourceState,
    timeout_s: float = 15.0,
) -> None:
    """Bootstrap 25h 5m Futures metrics (`limit=300`) and 1,000m multipair klines so V8 starts 100% warm."""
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


def prepare_v8_phase_a_sync(state: LiveMultiSourceState, target_min: int, use_v83: bool = False) -> dict[str, Any] | None:
    """
    V8 Phase A (off-critical-path at `:53s`):
    Pre-builds full 1,650-row V8 feature tables + 7D macro patch + scalar `pre_ctx` baselines for `target_min`.
    Strictly tracks & restores EVERY transiently inserted placeholder key in `finally` (immune to `:x4`/`:x9` 5m metric rows!).
    """
    prev_m = target_min - 1
    added_sym_keys: list[tuple[str, str]] = []
    added_mp_keys: list[str] = []
    sym_was_absent = {sym: (target_min not in state.rows[sym]) for sym in SYMBOLS}
    mp_was_absent = target_min not in state.mp_rows
    try:
        for sym in SYMBOLS:
            r_prev = state.rows[sym].get(prev_m, {})
            idx_now = float(state.live_idx.get(sym) if np.isfinite(state.live_idx.get(sym, np.nan)) else (r_prev.get("idx_close") or 0.0))
            mark_now = float(state.live_mark.get(sym) if np.isfinite(state.live_mark.get(sym, np.nan)) else (r_prev.get("mark_close") or idx_now))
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
        df_v8 = state.v8_df(target_min)

        if use_v83 and HAS_V83:
            Xb_l, mb, _, _ = build_v83_linear_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xe_l, me, _, _ = build_v83_linear_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xb_g = build_v83_gbdt_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xe_g = build_v83_gbdt_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
            Mb_row = build_v83_forward_magnitude_features("BTCUSDT", df_b, mb["sig10"], df_v8)[-1:, :].copy()
            Me_row = build_v83_forward_magnitude_features("ETHUSDT", df_e, me["sig10"], df_v8)[-1:, :].copy()
        else:
            Xb_l, mb, _, _ = build_v8_linear_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xe_l, me, _, _ = build_v8_linear_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xb_g = build_v8_gbdt_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1, df_v8)
            Xe_g = build_v8_gbdt_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1, df_v8)
            Mb_row = build_v8_forward_magnitude_features("BTCUSDT", df_b, mb["sig10"], df_v8)[-1:, :].copy()
            Me_row = build_v8_forward_magnitude_features("ETHUSDT", df_e, me["sig10"], df_v8)[-1:, :].copy()
        patch_long_horizon_macro_features(state, "BTCUSDT", target_min, Xb_l, Xb_g, Mb_row)
        patch_long_horizon_macro_features(state, "ETHUSDT", target_min, Xe_l, Xe_g, Me_row)

        ctx_fn = extract_phase_a_context_v83 if HAS_V83 else extract_phase_a_context
        ctx_b = ctx_fn("BTCUSDT", df_b, df_e, float(mb["sig10"].iloc[-1]), float(me["sig10"].iloc[-1]), df_mp, df_ext, df_s1, df_v8)
        ctx_e = ctx_fn("ETHUSDT", df_e, df_b, float(me["sig10"].iloc[-1]), float(mb["sig10"].iloc[-1]), df_mp, df_ext, df_s1, df_v8)

        return {
            "target_min": target_min,
            "use_v83": bool(use_v83 and HAS_V83),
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
            "clv_disp_b": float(Xb_g["sym_v83_clv8_disp"].iloc[-1]) if "sym_v83_clv8_disp" in Xb_g.columns else 0.0,
            "clv_disp_e": float(Xe_g["sym_v83_clv8_disp"].iloc[-1]) if "sym_v83_clv8_disp" in Xe_g.columns else 0.0,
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


def l2_impact_mid(book: Any, imn_usd: float = 25000.0) -> float:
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


def execute_v8_phase_b_sync(
    v8_models: dict[int, Any],
    pa: dict[str, Any],
    idx_b: float,
    prem_b: float,
    mark_b: float,
    idx_e: float,
    prem_e: float,
    mark_e: float,
    live_mids: dict[str, float],
    depth_ms_map: dict[str, int],
    allowed_horizons: list[int],
    meta_mode: str = "meta_blend_epi_s15",
    meta_blend_alpha: float = 0.50,
    patch_live_fut_s1: bool = True,
    ws_prev_closes: dict[str, dict[str, float]] | None = None,
    s1_final: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Phase B critical path (<0.08s!): `:00` tick + official L2 prem_open + `:59.999s` fut/idx/s1 patch + inference."""
    t0 = time.perf_counter()
    xbl, xel = pa["xbl"].copy(), pa["xel"].copy()
    xbg, xeg = pa["xbg"].copy(), pa["xeg"].copy()
    ctx_b, ctx_e = dict(pa["ctx_b"]), dict(pa["ctx_e"])

    spot_live: dict[str, float] = {}
    bs_live: dict[str, float] = {}
    for a, ctx_own, ctx_oth in (("btc", ctx_b, ctx_e), ("eth", ctx_e, ctx_b)):
        v_bin = live_mids.get(f"{a}_bin", np.nan)
        if np.isfinite(v_bin) and v_bin > 0.0:
            spot_live[a] = float(v_bin)
            if not HAS_V83:
                ctx_own["spot_prev"] = float(v_bin)
                ctx_oth["o_spot_prev"] = float(v_bin)
            if patch_live_fut_s1:
                ctx_own["s1_c59"] = float(v_bin)
        v_bs = live_mids.get(f"{a}_bs", np.nan)
        if np.isfinite(v_bs) and v_bs > 0.0:
            bs_live[a] = float(v_bs)
        for k in ("cb", "okx", "kc", "bg", "bs", "byb_spot", "byb_perp", "okx_swap"):
            v_live = live_mids.get(f"{a}_{k}", np.nan)
            if np.isfinite(v_live) and v_live > 0.0:
                ctx_own[f"px_own_{k}"] = float(v_live)
                ctx_oth[f"px_oth_{k}"] = float(v_live)

    prev_b = (ws_prev_closes or {}).get("BTCUSDT") or {}
    prev_e = (ws_prev_closes or {}).get("ETHUSDT") or {}
    if HAS_V83:
        patch_phase_b_v83_exact(
            xbl, xbg, pa["lin_map"], pa["gbdt_map"],
            idx_open=idx_b, prem_open=prem_b, mark_open=mark_b,
            o_idx_open=idx_e, o_prem_open=prem_e, o_mark_open=mark_e, ctx=ctx_b,
            s1_final=s1_final if patch_live_fut_s1 else None,
            fut_prev_live=prev_b.get("fut_close") if patch_live_fut_s1 else None,
            idx_prev_live=prev_b.get("idx_close") if patch_live_fut_s1 else None,
            prem_prev_live=prev_b.get("prem_close") if patch_live_fut_s1 else None,
            spot_prev_live=spot_live.get("btc") if patch_live_fut_s1 else None,
            o_spot_prev_live=spot_live.get("eth") if patch_live_fut_s1 else None,
            o_idx_prev_live=prev_e.get("idx_close") if patch_live_fut_s1 else None,
            o_prem_prev_live=prev_e.get("prem_close") if patch_live_fut_s1 else None,
            bs_own_live=bs_live.get("btc") if patch_live_fut_s1 else None,
            bs_oth_live=bs_live.get("eth") if patch_live_fut_s1 else None,
        )
        patch_phase_b_v83_exact(
            xel, xeg, pa["lin_map"], pa["gbdt_map"],
            idx_open=idx_e, prem_open=prem_e, mark_open=mark_e,
            o_idx_open=idx_b, o_prem_open=prem_b, o_mark_open=mark_b, ctx=ctx_e,
            s1_final=s1_final if patch_live_fut_s1 else None,
            fut_prev_live=prev_e.get("fut_close") if patch_live_fut_s1 else None,
            idx_prev_live=prev_e.get("idx_close") if patch_live_fut_s1 else None,
            prem_prev_live=prev_e.get("prem_close") if patch_live_fut_s1 else None,
            spot_prev_live=spot_live.get("eth") if patch_live_fut_s1 else None,
            o_spot_prev_live=spot_live.get("btc") if patch_live_fut_s1 else None,
            o_idx_prev_live=prev_b.get("idx_close") if patch_live_fut_s1 else None,
            o_prem_prev_live=prev_b.get("prem_close") if patch_live_fut_s1 else None,
            bs_own_live=bs_live.get("eth") if patch_live_fut_s1 else None,
            bs_oth_live=bs_live.get("btc") if patch_live_fut_s1 else None,
        )
    else:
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

    pred_pair_fn = fast_predict_head_logits_pair_v83 if HAS_V83 else fast_predict_head_logits_pair
    z_lin_d, z_nl_d, z_dual_d, std_heads_d = {}, {}, {}, {}
    for h, mdl in v8_models.items():
        li = [pa["lin_map"][c] for c in mdl.lin_feature_names]
        gi = [pa["gbdt_map"][c] for c in mdl.gbdt_feature_names]
        hb, he = pred_pair_fn(mdl, xbl[li][None, :], xel[li][None, :], xbg[gi][None, :], xeg[gi][None, :])
        is_v83_mdl = getattr(mdl, "MODEL_VERSION", "") == "V8.3"
        if is_v83_mdl:
            zlb, znb, zdb, shb = mdl.combine_components(hb, symbol="BTCUSDT")
            zle, zne, zde, she = mdl.combine_components(he, symbol="ETHUSDT")
        else:
            zlb, znb, zdb, shb = mdl.combine_components(hb)
            zle, zne, zde, she = mdl.combine_components(he)
        z_lin_d[h] = {"BTCUSDT": float(zlb[0]), "ETHUSDT": float(zle[0])}
        z_nl_d[h] = {"BTCUSDT": float(znb[0]), "ETHUSDT": float(zne[0])}
        z_dual_d[h] = {"BTCUSDT": float(zdb[0]), "ETHUSDT": float(zde[0])}
        std_heads_d[h] = {"BTCUSDT": shb, "ETHUSDT": she}

    z_dual_n = {}
    for h, mdl in v8_models.items():
        z_dual_n[h] = {}
        for sym in ("BTCUSDT", "ETHUSDT"):
            sd_sym = getattr(mdl, "z_dual_std_by_sym", {}).get(sym, getattr(mdl, "z_dual_std", 1.0))
            z_dual_n[h][sym] = z_dual_d[h][sym] / max(float(sd_sym), 1e-6)

    signals = []
    for h in sorted(v8_models.keys()):
        if h not in allowed_horizons:
            continue
        mdl = v8_models[h]
        is_v83_mdl = getattr(mdl, "MODEL_VERSION", "") == "V8.3"
        old_mode = getattr(mdl, "meta_mode", "meta_pure_epi")
        old_alpha = float(getattr(mdl, "meta_blend_alpha", 0.50))
        try:
            if (not is_v83_mdl) and meta_mode:
                mdl.meta_mode = str(meta_mode)
                mdl.meta_blend_alpha = float(meta_blend_alpha)
            v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
            mag_m = getattr(mdl, "mag_model", None)
            for sym in ("BTCUSDT", "ETHUSDT"):
                osym = "ETHUSDT" if sym == "BTCUSDT" else "BTCUSDT"
                zf = z_dual_d[h][sym]
                if is_v83_mdl:
                    other_h = 30 if h == 10 else 10
                    if other_h in z_dual_d:
                        zf += float(getattr(mdl, "xh_cross_weight", 0.14)) * z_dual_d[other_h][sym]
                    epi_m_arr, epi_gap_arr = mdl.epistemic_multiplier(
                        np.array([z_lin_d[h][sym]], dtype=np.float64),
                        np.array([z_nl_d[h][sym]], dtype=np.float64),
                        symbol=sym,
                    )
                else:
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
                if is_v83_mdl:
                    other_h = 30 if h == 10 else 10
                    prob_up = mdl.predict_calibrated_prob(
                        zf_mod, epi_gap, std_heads_d[h][sym],
                        symbol=sym,
                        xh_10_n=z_dual_n.get(10, {}).get(sym, 0.0),
                        xh_30_n=z_dual_n.get(30, {}).get(sym, 0.0),
                        xh_other_n=z_dual_n.get(other_h, {}).get(sym, 0.0),
                        xasset_n=z_dual_n[h][osym],
                        spoof=pa["spoof_b"] if sym == "BTCUSDT" else pa["spoof_e"],
                        iv_rv=pa["iv_rv_b"] if sym == "BTCUSDT" else pa["iv_rv_e"],
                        log_sig=pa["log_sig_b"] if sym == "BTCUSDT" else pa["log_sig_e"],
                        clv_disp=pa.get("clv_disp_b", 0.0) if sym == "BTCUSDT" else pa.get("clv_disp_e", 0.0),
                    )
                else:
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
                    "raw_z": zf,
                    "epi_mult": epi_m,
                    "vol_mult": vm,
                    "prob_up": prob_up,
                    "confidence": conf,
                    "direction": "LONG" if prob_up >= 0.5 else "SHORT",
                    "entry_price": float(idx_b if sym == "BTCUSDT" else idx_e),
                    "depth_ms": int(depth_ms_map.get(sym, 0)),
                })
        finally:
            mdl.meta_mode = old_mode
            mdl.meta_blend_alpha = old_alpha

    eval_ms = (time.perf_counter() - t0) * 1000.0
    return signals, eval_ms


async def run_v7_engine() -> None:
    sys.setswitchinterval(0.002)
    cfg = load_cfg()
    allowed_h = _resolve_v7_horizons(cfg, default=(10,))

    # Auto-detect V8.3 -> V8 8-Family Challenger bundles; fall back seamlessly to V7.1 if absent
    v83_hs = [h for h in (10, 30) if (MODEL_DIR / f"live_v83_{h}m.pkl").exists()]
    v8_hs = [h for h in (10, 30, 60) if (MODEL_DIR / f"live_v8_{h}m.pkl").exists()]
    use_v83 = bool(HAS_V83 and len(v83_hs) == 2)
    use_v8 = bool(HAS_V8 and len(v8_hs) == 3)
    if use_v83 or use_v8:
        meta_mode = str(cfg.get("v8_meta_mode", "meta_blend_epi_s15"))
        meta_alpha = float(cfg.get("v8_meta_blend_alpha", 0.50))
        live_fix = bool(cfg.get("v8_live_prem_parity_fix", True))
        if use_v83:
            v8_models = {h: V83SuperEnsemble.load(MODEL_DIR / f"live_v83_{h}m") for h in v83_hs}
            eng_ver = "V8.3"
            loaded_hs = v83_hs
            adapt_path = ADAPT_PATH_V83
            adapt_path_30m = ADAPT_PATH_V83_30M
            meta_desc = "meta_v83_monolgbm_hybrid"
        else:
            v8_models = {h: V8SuperEnsemble.load(MODEL_DIR / f"live_v8_{h}m") for h in v8_hs}
            eng_ver = "V8.2"
            loaded_hs = v8_hs
            adapt_path = ADAPT_PATH_V82 if meta_mode == "meta_blend_epi_s15" else ADAPT_PATH_V8
            adapt_path_30m = V7_DIR / "data" / "python_v82_adaptive_confs_30m.npy"
            meta_desc = f"{meta_mode} a={meta_alpha:.2f}"
        wh_cfg = int(cfg.get("v7_adaptive_window_hours", 48))
        adapt_10 = CausalAdaptiveThreshold(
            target_daily=int(cfg.get("v7_adaptive_daily", 50)),
            n_streams=2,
            fallback_threshold=float(cfg.get("v7_threshold", 0.590)),
            persist_path=adapt_path,
            min_threshold=float(cfg.get("v7_min_threshold", 0.590)),
            window_hours=wh_cfg,
        )
        adapt_30 = CausalAdaptiveThreshold(
            target_daily=int(cfg.get("v7_adaptive_daily_30m", 20)),
            n_streams=2,
            fallback_threshold=float(cfg.get("v7_min_threshold_30m", 0.580)),
            persist_path=adapt_path_30m,
            min_threshold=float(cfg.get("v7_min_threshold_30m", 0.580)),
            window_hours=wh_cfg,
        )
        adapt_by_h: dict[int, CausalAdaptiveThreshold] = {10: adapt_10, 30: adapt_30}
        print(
            f"=== LimeEvent Hub Shared {eng_ver} 8-Family Two-Phase (<0.2s) Zero-Delay Engine ===\n"
            f"  Loaded Models : {eng_ver} {loaded_hs}m (emit={allowed_h}m, meta={meta_desc}, livePremFix={live_fix})\n"
            f"  Adaptive 10m  : {len(adapt_10.buf)} rows ({adapt_10.window_hours}h, {adapt_path.name}) | target={adapt_10.target_daily}/d | cur_thr={adapt_10.current_threshold()*100:.2f}% (floor={adapt_10.min_threshold*100:.2f}%)\n"
            f"  Adaptive 30m  : {len(adapt_30.buf)} rows ({adapt_30.window_hours}h, {adapt_path_30m.name}) | target={adapt_30.target_daily}/d | cur_thr={adapt_30.current_threshold()*100:.2f}% (floor={adapt_30.min_threshold*100:.2f}%)\n"
            f"  Veto / Caps   : shadow_veto={float(cfg.get('v7_shadow_veto_thr', -0.15)):+.2f} | 30m<={int(cfg.get('v7_max_slots_30m', 1))}, resv1s={int(cfg.get('v7_reserve_slots_for_1s', 1))}, xh_cd={int(cfg.get('v7_cross_horizon_cooldown_sec', 900))}s, xh_blk10={bool(cfg.get('v7_cross_horizon_blocks_10m', False))}\n"
            f"  Gateway URL   : {GATEWAY_URL}\n",
            flush=True,
        )
        await _run_v8_two_phase_loop(v8_models, adapt_by_h, allowed_h)
        return

    hs_to_load = [h for h in (10, 30, 60) if (MODEL_DIR / f"live_super_{h}m.pkl").exists()]
    if not hs_to_load:
        raise FileNotFoundError(f"No V8 or V7 models in {MODEL_DIR}")
    models = {h: DualRepSuperEnsemble.load(MODEL_DIR / f"live_super_{h}m") for h in hs_to_load}
    adapt = CausalAdaptiveThreshold(
        target_daily=int(cfg.get("v7_adaptive_daily", 100)),
        n_streams=2 * len(allowed_h),
        fallback_threshold=float(cfg.get("v7_threshold", 0.598)),
        persist_path=ADAPT_PATH,
        min_threshold=float(cfg.get("v7_min_threshold", 0.590)),
    )
    print(
        f"=== LimeEvent Hub Shared V7.1 Full-Antisym Zero-Delay Engine (Fallback) ===\n"
        f"  Loaded Models : {hs_to_load}m (allowed={allowed_h})\n"
        f"  Adaptive Buf  : {len(adapt.buf)} rows | cur_thr={adapt.current_threshold()*100:.2f}% (floor={adapt.min_threshold*100:.2f}%)\n"
        f"  Gateway URL   : {GATEWAY_URL}\n",
        flush=True,
    )

    state = LiveMultiSourceState()
    last_fire_ts: dict[tuple[str, int], float] = {}
    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300, keepalive_timeout=60)

    async with aiohttp.ClientSession(connector=connector) as session:
        async def post_status(payload: dict[str, Any]) -> None:
            try:
                async with session.post(f"{GATEWAY_URL}/internal/v7_status", json=payload, timeout=aiohttp.ClientTimeout(total=2.0)):
                    pass
            except Exception:
                pass

        await post_status({"ready": False, "stage": "bootstrapping", "horizons": allowed_h})

        clock_offset = await refresh_clock_and_funding(session, state, prev_offset=0.0)
        last_meta_refresh_ts = time.time()
        print(f"[V7 Bootstrap] Clock offset = {clock_offset:+.2f}s | funding rows = { {s: len(state.funding[s]) for s in SYMBOLS} }", flush=True)

        _, macro_counts = await asyncio.gather(
            refresh_binance_core_klines(session, state, limit=1500, timeout_s=12.0),
            backfill_7d_macro_klines(session, state, idx_minutes=10200, flow_minutes=4500),
        )
        srv_now = time.time() - clock_offset
        boot_min = int(srv_now // 60)
        dep_warm = load_dep_cache(state, boot_min)
        # Preload recent 15 minutes of 1s spot micro so s1 rolling features are immediately warm on startup
        s1_preload = [refresh_1s_spot_micro(session, state, boot_min - k, timeout_s=6.0) for k in range(1, 16)]
        await asyncio.gather(
            refresh_multipair(session, state, limit=300, timeout_s=10.0),
            refresh_external_constituents(session, state, limit=280, timeout_s=10.0),
            refresh_metrics_and_depth(session, state, use_ws_book=False, timeout_s=10.0),
            *s1_preload,
        )
        print(
            f"[{utc_str(time.time())}] [V7 Bootstrap] Ready! "
            f"(7d_macro={macro_counts}, dep_cache_rows={dep_warm}, s1_warm=15m)",
            flush=True,
        )

        bg_tasks = [
            asyncio.create_task(binance_ws_market_loop(session, state)),
            asyncio.create_task(binance_ws_depth_loop(session, state)),
            asyncio.create_task(binance_ws_spot_1s_loop(session, state)),
        ]

        await post_status({
            "ready": True,
            "stage": "running",
            "horizons": allowed_h,
            "threshold_pct": round(adapt.current_threshold() * 100.0, 2),
            "adaptive_rows": len(adapt.buf),
            "last_eval_ts": int(time.time()),
        })

        try:
            while True:
                now = time.time() - clock_offset
                cur_min = int(now // 60)
                if cur_min > state.last_eval_min and (now % 60.0) >= 1.50:
                    state.last_eval_min = cur_min
                    t_start = time.perf_counter()
                    cfg = load_cfg()
                    allowed_h = _resolve_v7_horizons(cfg, default=(10,))
                    v7_global_on = bool(cfg.get("v7_engine_enabled", True))
                    adapt.target_daily = int(cfg.get("v7_adaptive_daily", 35))
                    adapt.fallback_threshold = float(cfg.get("v7_threshold", 0.590))
                    adapt.min_threshold = float(cfg.get("v7_min_threshold", 0.590))
                    adapt.set_n_streams(2 * max(1, len(allowed_h)))

                    # Refresh fundingRate & Binance server clock_offset every 20 minutes to prevent long-run drift
                    if (time.time() - last_meta_refresh_ts) >= 1200.0:
                        last_meta_refresh_ts = time.time()
                        try:
                            clock_offset = await refresh_clock_and_funding(session, state, prev_offset=clock_offset)
                            print(
                                f"[{utc_str(time.time())}] [V7 Periodic Refresh] clock_offset={clock_offset:+.2f}s | "
                                f"funding_latest={ {s: (state.funding[s][-1]['last_funding_rate'] if state.funding[s] else None) for s in SYMBOLS} }",
                                flush=True,
                            )
                        except Exception as e:
                            print(f"[{utc_str(now)}] [V7] Clock/funding refresh warn: {e}", flush=True)

                    try:
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state, limit=3, timeout_s=4.5, expect_min=cur_min),
                            refresh_multipair(session, state, limit=3, timeout_s=4.0),
                            refresh_external_constituents(session, state, limit=4, timeout_s=4.0),
                            refresh_1s_spot_micro(session, state, cur_min - 1, timeout_s=4.0),
                            refresh_metrics_and_depth(session, state, use_ws_book=True, timeout_s=4.0),
                        )
                    except Exception as e:
                        print(f"[{utc_str(now)}] [V7] Refresh warn: {e}", flush=True)

                    # Patch any missing constituent close from live 8-venue WS BBO in k1_trader (exact local parity)
                    try:
                        async with session.get(f"{GATEWAY_URL}/internal/bbo", timeout=aiohttp.ClientTimeout(total=0.5)) as rb:
                            if rb.status == 200:
                                mids = (await rb.json()).get("mids") or {}
                                ext_r = state.ext_rows[cur_min - 1]
                                for k, px in mids.items():
                                    col = f"{k}_close"
                                    if col not in ext_r:
                                        ext_r[col] = float(px)
                                        if f"{k}_open" not in ext_r:
                                            ext_r[f"{k}_open"] = float(px)
                                            ext_r[f"{k}_high"] = float(px)
                                            ext_r[f"{k}_low"] = float(px)
                    except Exception:
                        pass

                    try:
                        sigs = await asyncio.to_thread(evaluate_v7_sync, models, state, cur_min, allowed_h)
                    except Exception as e:
                        print(f"[{utc_str(now)}] [V7] Eval error: {e}", flush=True)
                        sigs = []

                    th_now = adapt.current_threshold()
                    eval_ms_pre = (time.perf_counter() - t_start) * 1000.0
                    eval_epoch = float(cur_min * 60)

                    # Sort highest-confidence signals first (prefer shorter horizon on tie) so limited balance takes best edge first!
                    ordered = sorted(sigs, key=lambda x: (-x["confidence"], x["horizon"]))

                    for sg in ordered:
                        if sg["confidence"] < th_now:
                            append_v7_audit(eval_epoch, sg, th_now, "BELOW_THRESHOLD", eval_ms_pre)
                            continue
                        if not v7_global_on:
                            append_v7_audit(eval_epoch, sg, th_now, "ENGINE_PAUSED", eval_ms_pre, "v7_engine_enabled=false")
                            continue
                        payload = {
                            "engine": "bot_v7",
                            "symbol": sg["symbol"],
                            "direction": sg["direction"],
                            "horizon_m": sg["horizon"],
                            "score": round(float(sg["confidence"]), 5),
                            "idx_price": float(sg["entry_price"]),
                            "signal_ts": eval_epoch,
                        }
                        try:
                            async with session.post(f"{GATEWAY_URL}/internal/signal", json=payload, timeout=aiohttp.ClientTimeout(total=12.0)) as r:
                                ack = await r.json()
                            placed_n = int(ack.get("placed") or 0)
                            disp_n = int(ack.get("dispatched") or 0)
                            st_tag = "PLACED" if placed_n > 0 else "FANOUT_SKIP"
                            det = f"placed={placed_n}/{disp_n} fanout={ack.get('fanout_ms', 0)}ms"
                            append_v7_audit(eval_epoch, sg, th_now, st_tag, eval_ms_pre, det)
                            print(
                                f"[{utc_str(time.time())}] [V7 FANOUT] {sg['symbol']} {sg['horizon']}m {sg['direction']:5s} "
                                f"conf={sg['confidence']*100:.2f}% (thr={th_now*100:.2f}%) -> {det}",
                                flush=True,
                            )
                        except Exception as e:
                            append_v7_audit(eval_epoch, sg, th_now, "ERROR", eval_ms_pre, str(e))
                            print(f"[{utc_str(time.time())}] [V7 FANOUT ERR] {e}", flush=True)

                    if sigs and should_observe_adaptive(eval_epoch, cfg):
                        adapt.observe([sg["confidence"] for sg in sigs])
                    save_dep_cache(state, cur_min)
                    eval_ms = (time.perf_counter() - t_start) * 1000.0
                    top_conf = max((sg["confidence"] for sg in sigs), default=0.0)
                    await post_status({
                        "ready": True,
                        "stage": "running",
                        "horizons": allowed_h,
                        "threshold_pct": round(th_now * 100.0, 2),
                        "top_conf_pct": round(top_conf * 100.0, 2),
                        "eval_ms": round(eval_ms, 0),
                        "adaptive_rows": len(adapt.buf),
                        "last_eval_ts": int(time.time()),
                    })
                    state.trim(cur_min)

                srv_now_s = time.time() - clock_offset
                next_boundary = (int(srv_now_s // 60) + 1) * 60 + 1.52
                await asyncio.sleep(max(0.05, min(2.0, next_boundary - srv_now_s)))
        finally:
            for t in bg_tasks:
                t.cancel()
            await asyncio.gather(*bg_tasks, return_exceptions=True)


async def _run_v8_two_phase_loop(
    v8_models: dict[int, Any],
    adapt: CausalAdaptiveThreshold | dict[int, CausalAdaptiveThreshold],
    allowed_h: list[int],
) -> None:
    """
    Production V8.0 Two-Phase (<0.2s) Event-Driven Engine:
      - `:52.5s–:53.0s` (off-critical-path): Phase A full 1,650-row V8 feature build + 7D macro + scalar pre_ctx.
      - `:00.05s` (event-driven on Binance @markPrice@1s): <0.1s Phase B exact tick patch + 8-family batched
        mirror-antisym inference + live 1s V2 Shadow Conflict Veto + immediate loopback fanout to hub_trader.
      - `:02.0s` (post-minute background): Finalize closed bar OHLCV/1s-micro/ext/v8/DVOL/L2 + persist caches.
    """
    adapt_by_h: dict[int, CausalAdaptiveThreshold] = adapt if isinstance(adapt, dict) else {10: adapt}
    state = LiveMultiSourceState()
    state.mark_event = asyncio.Event()
    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300, keepalive_timeout=60)

    async with aiohttp.ClientSession(connector=connector) as session:
        async def post_status(payload: dict[str, Any]) -> None:
            try:
                async with session.post(f"{GATEWAY_URL}/internal/v7_status", json=payload, timeout=aiohttp.ClientTimeout(total=2.0)):
                    pass
            except Exception:
                pass

        async def fetch_bbo(timeout_s: float = 0.08) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, Any]]]:
            try:
                async with session.get(f"{GATEWAY_URL}/internal/bbo", timeout=aiohttp.ClientTimeout(total=timeout_s)) as rb:
                    if rb.status == 200:
                        js = await rb.json()
                        return (js.get("mids") or {}), (js.get("v8_mids") or {}), (js.get("shadow") or {})
            except Exception:
                pass
            return {}, {}, {}

        def patch_bbo_into_minute(
            target_m: int,
            mids: dict[str, float],
            v8_mids: dict[str, float],
            *,
            overwrite: bool = False,
        ) -> None:
            ext_r = state.ext_rows[target_m]
            for k, px in mids.items():
                col = f"{k}_close"
                if overwrite or (col not in ext_r):
                    px_f = float(px)
                    ext_r[col] = px_f
                    if f"{k}_open" not in ext_r:
                        ext_r[f"{k}_open"] = px_f
                        ext_r[f"{k}_high"] = px_f
                        ext_r[f"{k}_low"] = px_f
                    elif overwrite:
                        ext_r[f"{k}_high"] = max(float(ext_r.get(f"{k}_high", px_f)), px_f)
                        ext_r[f"{k}_low"] = min(float(ext_r.get(f"{k}_low", px_f)), px_f)
            v8_r = state.v8_rows[target_m]
            for a in ("btc", "eth"):
                for k in ("byb_spot", "byb_perp", "okx_swap"):
                    px = v8_mids.get(f"{a}_{k}")
                    col = f"{k}_{a}_close"
                    if px is not None and (overwrite or col not in v8_r):
                        px_f = float(px)
                        v8_r[col] = px_f
                        if f"{k}_{a}_high" not in v8_r:
                            v8_r[f"{k}_{a}_high"] = px_f
                            v8_r[f"{k}_{a}_low"] = px_f
                        elif overwrite:
                            v8_r[f"{k}_{a}_high"] = max(float(v8_r.get(f"{k}_{a}_high", px_f)), px_f)
                            v8_r[f"{k}_{a}_low"] = min(float(v8_r.get(f"{k}_{a}_low", px_f)), px_f)

        eng_ver = "V8.3" if any(getattr(m, "MODEL_VERSION", "") == "V8.3" for m in v8_models.values()) else "V8.2"
        await post_status({"ready": False, "stage": "bootstrapping", "engine_version": eng_ver, "horizons": allowed_h})

        bg_tasks = [
            asyncio.create_task(binance_ws_market_loop(session, state)),
            asyncio.create_task(binance_ws_depth_loop(session, state)),
            asyncio.create_task(binance_ws_spot_1s_loop(session, state)),
        ]

        clock_offset = await refresh_clock_and_funding(session, state, prev_offset=0.0)
        last_meta_refresh_ts = time.time()
        last_dvol_refresh_ts = time.time()

        _, macro_counts = await asyncio.gather(
            refresh_binance_core_klines(session, state, limit=1500, timeout_s=15.0),
            backfill_7d_macro_klines(session, state, idx_minutes=10200, flow_minutes=4500),
        )
        srv_now = time.time() - clock_offset
        boot_min = int(srv_now // 60)
        dep_warm = load_dep_cache(state, boot_min)
        s1_preload = [refresh_1s_spot_micro(session, state, boot_min - k, timeout_s=6.0) for k in range(1, 16)]
        await asyncio.gather(
            backfill_24h_metrics_and_mp(session, state, timeout_s=15.0),
            refresh_external_constituents(session, state, limit=280, timeout_s=12.0),
            refresh_v8_cross_venue(session, state, limit=280, fetch_dvol=True, timeout_s=12.0),
            refresh_metrics_and_depth(session, state, use_ws_book=False, timeout_s=12.0),
            *s1_preload,
        )
        state.last_eval_min = boot_min
        print(
            f"[{utc_str(time.time())}] [V8 Bootstrap] Ready! clock_offset={clock_offset:+.2f}s | "
            f"7d_macro={macro_counts} | dep_cache_rows={dep_warm} | s1_warm=15m | 24h_met+dvol=OK",
            flush=True,
        )

        adapt_10_init = adapt_by_h[10]
        adapt_30_init = adapt_by_h.get(30)
        init_status = {
            "ready": True,
            "stage": "running",
            "engine_version": eng_ver,
            "horizons": allowed_h,
            "threshold_pct": round(adapt_10_init.current_threshold() * 100.0, 2),
            "threshold_10m_pct": round(adapt_10_init.current_threshold() * 100.0, 2),
            "adaptive_rows": len(adapt_10_init.buf),
            "last_eval_ts": int(time.time()),
        }
        if adapt_30_init is not None and 30 in allowed_h:
            init_status["threshold_30m_pct"] = round(adapt_30_init.current_threshold() * 100.0, 2)
            init_status["adaptive_rows_30m"] = len(adapt_30_init.buf)
        await post_status(init_status)

        phase_a_cache: dict[str, Any] = {"ready_min": -1, "data": None}
        finalized_min = boot_min
        eval_count = 0
        veto_count = 0
        last_pmk_bp: dict[str, float] = {"btc": 0.0, "eth": 0.0}

        async def dispatch_v8_signals(
            eval_min: int,
            sigs: list[dict[str, Any]],
            infer_ms: float,
            shadow: dict[str, dict[str, Any]],
            tag: str = "PHASE_B",
            cur_allowed_h: list[int] | None = None,
        ) -> None:
            nonlocal eval_count, veto_count
            eval_count += 1
            cfg = load_cfg()
            eff_allowed_h = cur_allowed_h if cur_allowed_h is not None else _resolve_v7_horizons(cfg, default=(10, 30))
            v7_global_on = bool(cfg.get("v7_engine_enabled", True))
            wh_now = int(cfg.get("v7_adaptive_window_hours", 48))

            a10 = adapt_by_h[10]
            a10.target_daily = int(cfg.get("v7_adaptive_daily", 50))
            a10.fallback_threshold = float(cfg.get("v7_threshold", 0.590))
            a10.min_threshold = float(cfg.get("v7_min_threshold", 0.590))
            a10.set_window_hours(wh_now)
            a10.set_n_streams(2)

            a30 = adapt_by_h.get(30)
            if a30 is not None:
                a30.target_daily = int(cfg.get("v7_adaptive_daily_30m", 20))
                fl30 = float(cfg.get("v7_min_threshold_30m", 0.580))
                a30.fallback_threshold = fl30
                a30.min_threshold = fl30
                a30.set_window_hours(wh_now)
                a30.set_n_streams(2)

            veto_thr = float(cfg.get("v7_shadow_veto_thr", -0.15))
            min_live_v8 = int(cfg.get("min_const_live") or 5)

            th_10 = a10.current_threshold()
            th_30 = a30.current_threshold() if a30 is not None else th_10
            th_by_h = {10: th_10, 30: th_30}
            eval_epoch = float(eval_min * 60)
            phase_ms = (time.time() % 60.0) * 1000.0
            now_sec = int(time.time())
            # Strictly 10m-first priority so 30m never starves higher-turnover 10m slots,
            # and highest confidence first within each horizon.
            ordered = sorted(sigs, key=lambda x: (0 if int(x["horizon"]) == 10 else 1, int(x["horizon"]), -float(x["confidence"])))

            fired_any = False
            for sg in ordered:
                h_sg = int(sg["horizon"])
                th_now_h = th_by_h.get(h_sg, th_10)
                if sg["confidence"] < th_now_h:
                    append_v7_audit(eval_epoch, sg, th_now_h, "BELOW_THRESHOLD", infer_ms, tag)
                    continue
                if not v7_global_on:
                    append_v7_audit(eval_epoch, sg, th_now_h, "ENGINE_PAUSED", infer_ms, "v7_engine_enabled=false")
                    continue

                # Dual-Engine Live 1s V2 Shadow Conflict Veto & Fresh Constituent Lead Telemetry
                a_k = "eth" if sg["symbol"].startswith("ETH") else "btc"
                sh = shadow.get(a_k) or {}
                sh_ts = int(sh.get("ts") or 0)
                sh_n = int(sh.get("n_live") or 0)
                sh_sc = float(sh.get("score") or 0.0)
                sh_fresh = (sh_ts > 0 and (now_sec - sh_ts) <= 5 and sh_n >= min_live_v8)
                sgn = 1.0 if sg["direction"] == "LONG" else -1.0
                if sh_fresh and (sgn * sh_sc) < veto_thr:
                    veto_count += 1
                    v_det = f"1s_sc={sh_sc:+.3f} lead={float(sh.get('lead_bps') or 0.0):+.1f}bp thr={veto_thr:+.2f}"
                    append_v7_audit(eval_epoch, sg, th_now_h, "VETO_1S_CONFLICT", infer_ms, v_det)
                    print(
                        f"[{utc_str(time.time())}] [V8 VETO] {sg['symbol']} {h_sg}m {sg['direction']:5s} "
                        f"conf={sg['confidence']*100:.2f}% vetoed ({v_det})",
                        flush=True,
                    )
                    continue

                fired_any = True
                payload = {
                    "engine": "bot_v7",
                    "symbol": sg["symbol"],
                    "direction": sg["direction"],
                    "horizon_m": h_sg,
                    "score": round(float(sg["confidence"]), 5),
                    "cur_thr": round(float(th_now_h), 5),
                    "lead_bps": round(float(sh.get("lead_bps") or 0.0), 2) if sh_fresh else 0.0,
                    "n_live": sh_n if sh_fresh else 0,
                    "idx_price": float(sg["entry_price"]),
                    "signal_ts": eval_epoch,
                }
                try:
                    async with session.post(f"{GATEWAY_URL}/internal/signal", json=payload, timeout=aiohttp.ClientTimeout(total=12.0)) as r:
                        ack = await r.json()
                    placed_n = int(ack.get("placed") or 0)
                    disp_n = int(ack.get("dispatched") or 0)
                    st_tag = "PLACED" if placed_n > 0 else "FANOUT_SKIP"
                    det = f"placed={placed_n}/{disp_n} fanout={ack.get('fanout_ms', 0)}ms phase={phase_ms:.0f}ms {tag}"
                    append_v7_audit(eval_epoch, sg, th_now_h, st_tag, infer_ms, det)
                    print(
                        f"[{utc_str(time.time())}] [V8 FANOUT] {sg['symbol']} {h_sg}m {sg['direction']:5s} "
                        f"conf={sg['confidence']*100:.2f}% (thr={th_now_h*100:.2f}%) infer={infer_ms:.1f}ms phase={phase_ms:.0f}ms -> {det}",
                        flush=True,
                    )
                except Exception as e:
                    append_v7_audit(eval_epoch, sg, th_now_h, "ERROR", infer_ms, str(e))
                    print(f"[{utc_str(time.time())}] [V8 FANOUT ERR] {e}", flush=True)

            obs_ok = should_observe_adaptive(eval_epoch, cfg)
            if sigs and obs_ok:
                for h_obs in eff_allowed_h:
                    ad_h = adapt_by_h.get(int(h_obs))
                    if ad_h is None:
                        continue
                    h_confs = [float(sg["confidence"]) for sg in sigs if int(sg["horizon"]) == int(h_obs)]
                    if h_confs:
                        ad_h.observe(h_confs)
            top_conf = max((sg["confidence"] for sg in sigs), default=0.0)
            if eval_count <= 5 or (eval_count % 10 == 0) or fired_any:
                b10 = next((s["prob_up"] for s in sigs if s["symbol"] == "BTCUSDT" and s["horizon"] == 10), 0.5)
                e10 = next((s["prob_up"] for s in sigs if s["symbol"] == "ETHUSDT" and s["horizon"] == 10), 0.5)
                frz_tag = "" if obs_ok else " [ADAPT_FROZEN]"
                if 30 in eff_allowed_h and a30 is not None:
                    b30 = next((s["prob_up"] for s in sigs if s["symbol"] == "BTCUSDT" and s["horizon"] == 30), 0.5)
                    e30 = next((s["prob_up"] for s in sigs if s["symbol"] == "ETHUSDT" and s["horizon"] == 30), 0.5)
                    thr_log = (
                        f"thr10={th_10*100:.2f}%(td={a10.target_daily},buf={len(a10.buf)}) "
                        f"thr30={th_30*100:.2f}%(td={a30.target_daily},buf={len(a30.buf)})"
                    )
                    pup_log = f"pUP10m B={b10:.4f}/E={e10:.4f} pUP30m B={b30:.4f}/E={e30:.4f}"
                else:
                    thr_log = f"thr={th_10*100:.2f}% (td={a10.target_daily}, buf={len(a10.buf)})"
                    pup_log = f"pUP10m BTC={b10:.4f} ETH={e10:.4f}"
                print(
                    f"[{utc_str(time.time())}] [{eng_ver} EVAL #{eval_count}] ({tag}) infer={infer_ms:.1f}ms phase={phase_ms:.0f}ms | "
                    f"top={top_conf*100:.2f}% {thr_log}{frz_tag} | "
                    f"{pup_log} | pmk_bp=B:{last_pmk_bp['btc']:+.2f}/E:{last_pmk_bp['eth']:+.2f} | vetos={veto_count}",
                    flush=True,
                )
            st_payload = {
                "ready": True,
                "stage": "running",
                "engine_version": eng_ver,
                "horizons": eff_allowed_h,
                "threshold_pct": round(th_10 * 100.0, 2),
                "threshold_10m_pct": round(th_10 * 100.0, 2),
                "top_conf_pct": round(top_conf * 100.0, 2),
                "eval_ms": round(infer_ms, 1),
                "phase_ms": round(phase_ms, 1),
                "pmk_bp": {"btc": round(last_pmk_bp["btc"], 3), "eth": round(last_pmk_bp["eth"], 3)},
                "veto_count": veto_count,
                "adaptive_rows": len(a10.buf),
                "last_eval_ts": int(time.time()),
            }
            if 30 in eff_allowed_h and a30 is not None:
                st_payload["threshold_30m_pct"] = round(th_30 * 100.0, 2)
                st_payload["adaptive_rows_30m"] = len(a30.buf)
            await post_status(st_payload)

        async def _v8_maint_and_phase_a() -> None:
            nonlocal clock_offset, last_meta_refresh_ts, last_dvol_refresh_ts, finalized_min
            while True:
                try:
                    srv_now = time.time() - clock_offset
                    cur_min = int(srv_now // 60)
                    sec_in = srv_now % 60.0

                    # 1. Post-minute finalization (runs at :02.0s, completely OFF the :00.05s critical path!)
                    if cur_min > finalized_min and sec_in >= 2.0:
                        finalized_min = cur_min
                        if (time.time() - last_meta_refresh_ts) >= 1200.0:
                            last_meta_refresh_ts = time.time()
                            clock_offset = await refresh_clock_and_funding(session, state, prev_offset=clock_offset)
                            print(
                                f"[{utc_str(time.time())}] [V8 Periodic Refresh] clock_offset={clock_offset:+.2f}s | "
                                f"funding_latest={ {s: (state.funding[s][-1]['last_funding_rate'] if state.funding[s] else None) for s in SYMBOLS} }",
                                flush=True,
                            )
                        need_dv = (time.time() - last_dvol_refresh_ts) >= 600.0
                        if need_dv:
                            last_dvol_refresh_ts = time.time()
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state, limit=3, timeout_s=4.5, expect_min=cur_min),
                            refresh_multipair(session, state, limit=3, timeout_s=4.0),
                            refresh_external_constituents(session, state, limit=4, timeout_s=4.0),
                            refresh_v8_cross_venue(session, state, limit=4, fetch_dvol=need_dv, timeout_s=4.0),
                            refresh_1s_spot_micro(session, state, cur_min - 1, timeout_s=4.0),
                            refresh_metrics_and_depth(session, state, use_ws_book=True, timeout_s=4.0),
                        )
                        mids, v8_mids, shadow = await fetch_bbo(timeout_s=0.4)
                        patch_bbo_into_minute(cur_min - 1, mids, v8_mids)

                        # Cold-start minute-1 fallback if Phase A wasn't prepared before :00 (e.g. booted at :55s)
                        if cur_min > state.last_eval_min:
                            state.last_eval_min = cur_min
                            use_v83_fb = any(getattr(m, "MODEL_VERSION", "") == "V8.3" for m in v8_models.values())
                            pa_fb = await asyncio.to_thread(prepare_v8_phase_a_sync, state, cur_min, use_v83_fb)
                            if pa_fb is not None:
                                rb = state.rows["BTCUSDT"].get(cur_min, {})
                                re = state.rows["ETHUSDT"].get(cur_min, {})
                                idx_b = float(rb.get("idx_open") or state.live_idx["BTCUSDT"])
                                idx_e = float(re.get("idx_open") or state.live_idx["ETHUSDT"])
                                mark_b = float(state.mp_rows.get(cur_min, {}).get("mk_btc_open") or state.live_mark["BTCUSDT"] or idx_b)
                                mark_e = float(state.mp_rows.get(cur_min, {}).get("mk_eth_open") or state.live_mark["ETHUSDT"] or idx_e)
                                cfg_fb = load_cfg()
                                use_fix_fb = bool(cfg_fb.get("v8_live_prem_parity_fix", True))
                                prem_b_mk = (mark_b / idx_b - 1.0) if idx_b > 0 else 0.0
                                prem_e_mk = (mark_e / idx_e - 1.0) if idx_e > 0 else 0.0
                                prem_b_dz_fb = l2_official_premium_index(state.books.get("BTCUSDT"), idx_b, imn_usd=25000.0)
                                prem_e_dz_fb = l2_official_premium_index(state.books.get("ETHUSDT"), idx_e, imn_usd=25000.0)
                                fut_b_fb = l2_impact_mid(state.books.get("BTCUSDT"), imn_usd=25000.0)
                                fut_e_fb = l2_impact_mid(state.books.get("ETHUSDT"), imn_usd=25000.0)
                                prem_b = float(rb.get("prem_open")) if rb.get("prem_open") is not None else (
                                    prem_b_dz_fb if (use_fix_fb and np.isfinite(prem_b_dz_fb)) else (
                                        (fut_b_fb / idx_b - 1.0) if (use_fix_fb and idx_b > 0 and np.isfinite(fut_b_fb)) else prem_b_mk
                                    )
                                )
                                prem_e = float(re.get("prem_open")) if re.get("prem_open") is not None else (
                                    prem_e_dz_fb if (use_fix_fb and np.isfinite(prem_e_dz_fb)) else (
                                        (fut_e_fb / idx_e - 1.0) if (use_fix_fb and idx_e > 0 and np.isfinite(fut_e_fb)) else prem_e_mk
                                    )
                                )
                                last_pmk_bp["btc"] = (prem_b - prem_b_mk) * 10000.0
                                last_pmk_bp["eth"] = (prem_e - prem_e_mk) * 10000.0
                                v8_mids_fb = dict(v8_mids)
                                if np.isfinite(fut_b_fb) and fut_b_fb > 0.0:
                                    v8_mids_fb["btc_bin_fut"] = fut_b_fb
                                if np.isfinite(fut_e_fb) and fut_e_fb > 0.0:
                                    v8_mids_fb["eth_bin_fut"] = fut_e_fb
                                dmap = {s: int(state.rows[s].get(cur_min - 1, {}).get("_depth_ms", 0)) for s in SYMBOLS}
                                fb_allowed_h = _resolve_v7_horizons(cfg_fb, default=tuple(allowed_h))
                                sigs_fb, ms_fb = await asyncio.to_thread(
                                    execute_v8_phase_b_sync,
                                    v8_models, pa_fb, idx_b, prem_b, mark_b, idx_e, prem_e, mark_e, v8_mids_fb, dmap, fb_allowed_h,
                                    str(cfg_fb.get("v8_meta_mode", "meta_blend_epi_s15")),
                                    float(cfg_fb.get("v8_meta_blend_alpha", 0.50)),
                                    use_fix_fb,
                                )
                                await dispatch_v8_signals(cur_min, sigs_fb, ms_fb, shadow, tag="FALLBACK", cur_allowed_h=fb_allowed_h)

                        save_dep_cache(state, cur_min)
                        state.trim(cur_min)

                    # 2. Pre-minute Phase A at :55.0s–:55.5s for upcoming cur_min + 1 (5s safety margin > 0.8s build!)
                    if 55.0 <= sec_in < 58.5 and phase_a_cache["ready_min"] < cur_min + 1:
                        target_m = cur_min + 1
                        phase_a_cache["ready_min"] = target_m
                        phase_a_cache["data"] = None
                        # Light refresh of partial cur_min spot/multipair + live WS cross-venue BBO before Phase A
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state, limit=2, timeout_s=2.5),
                            refresh_multipair(session, state, limit=2, timeout_s=2.5),
                            return_exceptions=True,
                        )
                        mids_p, v8_mids_p, _ = await fetch_bbo(timeout_s=0.3)
                        # Force-overwrite partial cur_min REST candles (which were frozen at :02.0s!) with live :52.5s BBO
                        patch_bbo_into_minute(cur_min, mids_p, v8_mids_p, overwrite=True)
                        use_v83_pa = any(getattr(m, "MODEL_VERSION", "") == "V8.3" for m in v8_models.values())
                        pa_data = await asyncio.to_thread(prepare_v8_phase_a_sync, state, target_m, use_v83_pa)
                        phase_a_cache["data"] = pa_data
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    print(f"[{utc_str(time.time())}] [V8 Maint Warn] {e}", flush=True)
                await asyncio.sleep(0.15)

        maint_task = asyncio.create_task(_v8_maint_and_phase_a())

        try:
            while True:
                try:
                    await asyncio.wait_for(state.mark_event.wait(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass
                state.mark_event.clear()

                target_m = int(phase_a_cache["ready_min"])
                pa_data = phase_a_cache["data"]
                if target_m <= state.last_eval_min or pa_data is None or pa_data.get("target_min") != target_m:
                    continue

                target_sec = target_m * 60
                btc_sec = int(state.live_mark_sec.get("BTCUSDT") or 0)
                eth_sec = int(state.live_mark_sec.get("ETHUSDT") or 0)
                srv_now = time.time() - clock_offset
                both_arrived = (btc_sec >= target_sec and eth_sec >= target_sec)
                one_timeout = (srv_now >= target_sec + 0.85 and (btc_sec >= target_sec or eth_sec >= target_sec))
                if not (both_arrived or one_timeout):
                    continue

                state.last_eval_min = target_m
                idx_b = float(state.live_idx.get("BTCUSDT", np.nan))
                idx_e = float(state.live_idx.get("ETHUSDT", np.nan))
                mark_b = float(state.live_mark.get("BTCUSDT", idx_b))
                mark_e = float(state.live_mark.get("ETHUSDT", idx_e))
                if not (np.isfinite(idx_b) and idx_b > 0 and np.isfinite(idx_e) and idx_e > 0):
                    continue
                use_v83_run = any(getattr(m, "MODEL_VERSION", "") == "V8.3" for m in v8_models.values())
                cfg_pb = load_cfg()
                use_fix_pb = bool(cfg_pb.get("v8_live_prem_parity_fix", True))
                prem_b_mk = (mark_b / idx_b - 1.0) if np.isfinite(mark_b) else 0.0
                prem_e_mk = (mark_e / idx_e - 1.0) if np.isfinite(mark_e) else 0.0
                prem_b_dz = l2_official_premium_index(state.books.get("BTCUSDT"), idx_b, imn_usd=25000.0)
                prem_e_dz = l2_official_premium_index(state.books.get("ETHUSDT"), idx_e, imn_usd=25000.0)
                fut_mid_b = l2_impact_mid(state.books.get("BTCUSDT"), imn_usd=25000.0)
                fut_mid_e = l2_impact_mid(state.books.get("ETHUSDT"), imn_usd=25000.0)
                prem_b = prem_b_dz if (use_fix_pb and np.isfinite(prem_b_dz)) else (
                    (fut_mid_b / idx_b - 1.0) if (use_fix_pb and idx_b > 0 and np.isfinite(fut_mid_b)) else prem_b_mk
                )
                prem_e = prem_e_dz if (use_fix_pb and np.isfinite(prem_e_dz)) else (
                    (fut_mid_e / idx_e - 1.0) if (use_fix_pb and idx_e > 0 and np.isfinite(fut_mid_e)) else prem_e_mk
                )
                last_pmk_bp["btc"] = (prem_b - prem_b_mk) * 10000.0
                last_pmk_bp["eth"] = (prem_e - prem_e_mk) * 10000.0

                _, v8_mids, shadow = await fetch_bbo(timeout_s=0.06)
                v8_mids_pb = dict(v8_mids)
                if np.isfinite(fut_mid_b) and fut_mid_b > 0.0:
                    v8_mids_pb["btc_bin_fut"] = fut_mid_b
                if np.isfinite(fut_mid_e) and fut_mid_e > 0.0:
                    v8_mids_pb["eth_bin_fut"] = fut_mid_e
                prev_m_pb = target_m - 1
                ws_prev_pb = {}
                for s in SYMBOLS:
                    r_p = state.rows[s].get(prev_m_pb, {})
                    d_p = {
                        k: float(r_p.get(k))
                        for k in ("fut_close", "idx_close", "prem_close")
                        if r_p.get(k) is not None
                    }
                    # Prefer fresh :58..:59.999s L2 dead-zone prem over :55s REST-frozen prem_close
                    if r_p.get("_live_l2_prem") is not None and np.isfinite(float(r_p["_live_l2_prem"])):
                        d_p["prem_close"] = float(r_p["_live_l2_prem"])
                    ws_prev_pb[s] = d_p
                s1_fin_pb = state.s1_ws.get_minute_s1(prev_m_pb) if state.s1_ws is not None else dict(state.s1_rows.get(prev_m_pb, {}))
                if s1_fin_pb:
                    state.s1_rows[prev_m_pb].update(s1_fin_pb)
                dmap = {s: int(state.rows[s].get(prev_m_pb, {}).get("_depth_ms", 0)) for s in SYMBOLS}
                pb_allowed_h = _resolve_v7_horizons(cfg_pb, default=tuple(allowed_h))
                sigs, infer_ms = await asyncio.to_thread(
                    execute_v8_phase_b_sync,
                    v8_models, pa_data, idx_b, prem_b, mark_b, idx_e, prem_e, mark_e, v8_mids_pb, dmap, pb_allowed_h,
                    str(cfg_pb.get("v8_meta_mode", "meta_blend_epi_s15")),
                    float(cfg_pb.get("v8_meta_blend_alpha", 0.50)),
                    use_fix_pb,
                    ws_prev_pb,
                    s1_fin_pb,
                )
                await dispatch_v8_signals(target_m, sigs, infer_ms, shadow, tag="PHASE_B", cur_allowed_h=pb_allowed_h)
        finally:
            maint_task.cancel()
            for t in bg_tasks:
                t.cancel()
            await asyncio.gather(maint_task, *bg_tasks, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(run_v7_engine())
    except KeyboardInterrupt:
        print("\nV8 live engine stopped cleanly.", flush=True)
