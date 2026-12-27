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

CONFIG_PATH = BASE_DIR / "engine_config.json"
ADAPT_PATH = V7_DIR / "data" / "python_v7_adaptive_confs_1m.npy"
DEP_CACHE_PATH = V7_DIR / "data" / "v7_dep_cache.json"
LOG_DIR = BASE_DIR / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
GATEWAY_URL = f"http://127.0.0.1:{int(os.environ.get('LIME_HUB_GATEWAY_PORT', '8788'))}"

FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"
FAPI_WS_MARKET = "wss://fstream.binance.com/market/stream?streams="
FAPI_WS_PUBLIC = "wss://fstream.binance.com/public/stream?streams="
EPS = 1e-12
DEPTH_BANDS = (("02", 0.002), ("10", 0.01), ("20", 0.02), ("30", 0.03), ("40", 0.04), ("50", 0.05))


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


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


def load_cfg() -> dict[str, Any]:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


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
    ):
        self.target_daily = int(target_daily)
        self.n_streams = max(1, int(n_streams))
        self.fallback_threshold = float(fallback_threshold)
        self.min_threshold = float(min_threshold)
        self.max_len = 7 * 1440 * self.n_streams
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
        self.funding: dict[str, list[dict]] = {s: [] for s in SYMBOLS}
        self.books: dict[str, LocalL2OrderBook] = {s: LocalL2OrderBook(s) for s in SYMBOLS}
        self.ws_agg_accum: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS}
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
        row["prem_high"] = max(row.get("prem_high", prem), prem)
        row["prem_low"] = min(row.get("prem_low", prem), prem)
        mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
        if f"{mk_p}_open" not in self.mp_rows[m]:
            self.mp_rows[m][f"{mk_p}_open"] = mark_p
        row["idx_close"] = idx_p
        row["prem_close"] = prem
        row["mark_close"] = mark_p
        row["_live_idx"] = idx_p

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
        if sec_in_min >= 58.0 or ("dep_bid02" not in row and sec_in_min >= 25.0):
            snap = book.compute_12level_notional()
            if snap:
                row.update(snap)
                row["_depth_ms"] = ev_ms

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
        for store in (self.mp_rows, self.ext_rows, self.s1_rows):
            for m in [k for k in store if k < cut]:
                del store[m]

    def _dict_to_df(self, store: dict[int, dict], up_to_min: int, ffill_lim: int = 5) -> pd.DataFrame:
        if not store:
            return pd.DataFrame()
        lo_bound = up_to_min - self.max_minutes
        mins = [m for m in store if lo_bound <= m <= up_to_min]
        if not mins:
            return pd.DataFrame()
        grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
        df = pd.DataFrame([store.get(m, {}) for m in grid], index=grid, dtype=np.float32)
        return df.ffill(limit=ffill_lim) if ffill_lim > 0 else df

    def mp_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.mp_rows, up_to_min, ffill_lim=5)

    def ext_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.ext_rows, up_to_min, ffill_lim=5)

    def s1_df(self, up_to_min: int) -> pd.DataFrame:
        return self._dict_to_df(self.s1_rows, up_to_min, ffill_lim=2)

    def asset_df(self, symbol: str, up_to_min: int) -> pd.DataFrame:
        buf = self.rows[symbol]
        lo_bound = up_to_min - self.max_minutes
        mins = [m for m in buf if lo_bound <= m <= up_to_min]
        if not mins:
            return pd.DataFrame()
        grid = pd.RangeIndex(min(mins), up_to_min + 1, name="minute")
        df = pd.DataFrame([buf.get(m, {}) for m in grid], index=grid)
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
            qv = np.array([float(r[7]) for r in kl], dtype=np.float64)
            tb = np.array([float(r[10]) for r in kl], dtype=np.float64)
            if len(qv) < 60:
                o = np.pad(o, (60 - len(o), 0), mode="edge")
                qv = np.pad(qv, (60 - len(qv), 0))
                tb = np.pad(tb, (60 - len(tb), 0))
            sg = 2.0 * tb - qv
            R = np.empty(60, dtype=np.float64)
            R[0] = np.log(max(c[0], EPS) / max(o[0], EPS))
            R[1:] = np.log(np.maximum(c[1:], EPS) / np.maximum(c[:-1], EPS))
            rv2 = float(np.sum(R * R))
            bv = float((np.pi / 2.0) * (60.0 / 59.0) * np.sum(np.abs(R[1:]) * np.abs(R[:-1])))
            jump = float(np.clip((rv2 - bv) / max(rv2, EPS), 0.0, 1.0))
            semivar = float((np.sum(np.where(R > 0, R * R, 0.0)) - np.sum(np.where(R < 0, R * R, 0.0))) / max(rv2, EPS))
            state.s1_rows[prev_min].update({
                f"{pref}_c59": float(c[-1]),
                f"{pref}_ret3s": float(np.log(max(c[-1], EPS) / max(c[-4], EPS))),
                f"{pref}_ret5s": float(np.log(max(c[-1], EPS) / max(c[-6], EPS))),
                f"{pref}_ret15s": float(np.log(max(c[-1], EPS) / max(c[-16], EPS))),
                f"{pref}_flow5s": float(sg[-5:].sum() / max(qv[-5:].sum(), EPS)),
                f"{pref}_flow15s": float(sg[-15:].sum() / max(qv[-15:].sum(), EPS)),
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

    last_idx_l = X_lin.index[-1]
    for col, val in lin_updates.items():
        if col in X_lin.columns and np.isfinite(val):
            X_lin.at[last_idx_l, col] = np.float32(val)
    last_idx_g = X_gbdt.index[-1]
    for col, val in gbdt_updates.items():
        if col in X_gbdt.columns and np.isfinite(val):
            X_gbdt.at[last_idx_g, col] = np.float32(val)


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


async def run_v7_engine() -> None:
    hs_to_load = [h for h in (10, 30, 60) if (MODEL_DIR / f"live_super_{h}m.pkl").exists()]
    if not hs_to_load:
        raise FileNotFoundError(f"No V7 models in {MODEL_DIR}")
    models = {h: DualRepSuperEnsemble.load(MODEL_DIR / f"live_super_{h}m") for h in hs_to_load}
    cfg = load_cfg()
    allowed_h = [int(x) for x in (cfg.get("v7_horizons") or [10, 30, 60])]
    adapt = CausalAdaptiveThreshold(
        target_daily=int(cfg.get("v7_adaptive_daily", 100)),
        n_streams=2 * len(allowed_h),
        fallback_threshold=float(cfg.get("v7_threshold", 0.598)),
        persist_path=ADAPT_PATH,
        min_threshold=float(cfg.get("v7_min_threshold", 0.590)),
    )
    print(
        f"=== LimeEvent Hub Shared V7.1 Full-Antisym Zero-Delay Engine ===\n"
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
                    allowed_h = [10, 30, 60]
                    v7_global_on = bool(cfg.get("v7_engine_enabled", True))
                    adapt.target_daily = int(cfg.get("v7_adaptive_daily", 100))
                    adapt.fallback_threshold = float(cfg.get("v7_threshold", 0.598))
                    adapt.min_threshold = float(cfg.get("v7_min_threshold", 0.590))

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

                    if sigs:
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


if __name__ == "__main__":
    try:
        asyncio.run(run_v7_engine())
    except KeyboardInterrupt:
        print("\nV7 live engine stopped cleanly.", flush=True)
