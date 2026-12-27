"""
Production V7 Pure-Python Async Event-Driven WebSocket Real-Time Trader & Paper Trader
for BTCUSDT & ETHUSDT Binance Event Contracts (Index-Price Settled).

Combines:
  1. V7 Dual-Representation 6-Family Mirror-Symmetric Super-Ensemble:
     - Representation A (441 linear + Core-SNR): `bohn_full` + `bohn_core`
     - Representation B (198 Spoof-Free Bell-Depth + MPB Flow-Reaction + MTF/Macro + Symmetric Regime),
       Mirror-Symmetric + Antisymmetric TTA: `CatBoost` + `XGBoost` + `LightGBM` + `BaggedAntiSymMLP`
     - Cross-Horizon Consensus (`10m + 30m + 60m`)
     - Causal Forward-Volatility Surprise Adjustment (`ForwardMagnitudeModel`)
     - Causal Linear-vs-NonLinear Epistemic Disagreement Gating (`LinNL-Gap`)
     - 1-D Unit-Variance Causal Platt Calibration -> exact calibrated P(UP).
  2. Split Binance Futures 2026 WebSockets + Live 8-Constituent Shadow-Index WebSockets:
     - `wss://fstream.binance.com/market/stream`: `@markPrice@1s` + `@aggTrade`
     - `wss://fstream.binance.com/public/stream`: `@depth@100ms` (`pu` verified synchronized L2 book)
     - Live 8-exchange constituent spot & external perp WS feeds (Binance, Bybit, OKX, Coinbase, Gate, KuCoin, Bitget, MEXC)
       providing `< 100ms` freshness for both `--mode 1m` fallback and `--mode 1s-flash` sub-minute scanning.
  3. Causal 7-Day Adaptive Threshold, 1/4 Fractional Kelly Sizing & Pluggable Zero-Latency Execution:
     - Default safe mode: `PaperOnlyOrderExecutor` (never sends real orders).
     - Live zero-latency API mode: pass `--api-url https://...` (with optional `--api-token`) to plug in
       `CustomApiOrderExecutor` protected by `RiskGuard` (max concurrent positions, daily loss circuit breaker, idempotency).

Usage:
  python live_paper_trader.py --mode 1m --threshold 0.598 --proxy direct
  python live_paper_trader.py --mode 1m --adaptive-daily 100 --kelly-sizing --proxy direct
  python live_paper_trader.py --mode 1s-flash --threshold 0.635 --cooldown-sec 180 --proxy direct
  python live_paper_trader.py --mode 1m --adaptive-daily 100 --api-url http://127.0.0.1:9000/order --max-daily-loss 150
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

from config import MODEL_DIR, PAYOUT_BY_HORIZON, PROJECT_DIR, STAKE_PER_TRADE, SYMBOLS
from features import (
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
)
from models_core import DualRepSuperEnsemble
from order_executor import (
    CustomApiOrderExecutor,
    EventContractOrderExecutor,
    OrderRequest,
    PaperOnlyOrderExecutor,
    RiskGuard,
)

FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"
FAPI_WS_MARKET = "wss://fstream.binance.com/market/stream?streams="
FAPI_WS_PUBLIC = "wss://fstream.binance.com/public/stream?streams="
OUT_DIR = PROJECT_DIR / "paper_trading"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
DEPTH_BANDS = (("02", 0.002), ("10", 0.01), ("20", 0.02), ("30", 0.03), ("40", 0.04), ("50", 0.05))


def utc_ts_str(epoch_sec: float) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class LocalL2OrderBook:
    """Exact Binance Futures L2 orderbook synchronized via REST snapshot + `@depth@100ms` diff stream (`pu` verified)."""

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
    """
    Strictly causal trailing 7-day rolling quantile threshold controller.
    Automatically maintains ~`target_daily` trades/day across quiet and volatile regimes without future peek.
    """

    def __init__(
        self,
        target_daily: int,
        n_streams: int,
        fallback_threshold: float,
        window_days: int = 7,
        persist_path: Path | None = None,
        min_threshold: float = 0.590,
    ):
        self.target_daily = int(target_daily)
        self.n_streams = max(1, int(n_streams))
        self.fallback_threshold = float(fallback_threshold)
        self.min_threshold = float(min_threshold)
        self.window_days = int(window_days)
        self.max_len = self.window_days * 1440 * self.n_streams
        self.persist_path = persist_path
        self.buf: deque[float] = deque(maxlen=self.max_len)
        self._last_save_ts = 0.0
        if persist_path is not None and persist_path.exists():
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
        return max(self.min_threshold, float(np.quantile(np.fromiter(self.buf, dtype=np.float32), q)))

    def observe(self, confs: list[float]) -> None:
        for c in confs:
            if np.isfinite(c):
                self.buf.append(float(c))
        if self.persist_path is not None and (time.time() - self._last_save_ts) >= 300.0 and len(self.buf) > 0:
            try:
                tmp = self.persist_path.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    np.save(f, np.fromiter(self.buf, dtype=np.float32))
                os.replace(tmp, self.persist_path)
                self._last_save_ts = time.time()
            except Exception:
                pass


def compute_kelly_stake(conf: float, payout: float, base_stake: float, enabled: bool) -> float:
    if not enabled:
        return float(base_stake)
    f_star = max(0.0, conf - (1.0 - conf) / max(payout, 1e-6))
    mult = float(np.clip(f_star / 0.08, 0.5, 3.0))
    return round(float(base_stake) * mult, 2)


class LiveMultiSourceState:
    """Maintains strictly causal 1-minute ring buffers + live WebSocket L2 orderbooks + 8-venue BBO state."""

    def __init__(self, max_minutes: int = 1650, macro_max_minutes: int = 10300):
        self.max_minutes = max_minutes
        self.macro_max_minutes = macro_max_minutes
        self.rows: dict[str, dict[int, dict]] = {s: defaultdict(dict) for s in SYMBOLS}
        self.macro_bars: dict[str, dict[int, dict[str, float]]] = {s: defaultdict(dict) for s in SYMBOLS}
        self.mp_rows: dict[int, dict] = defaultdict(dict)
        self.ext_rows: dict[int, dict] = defaultdict(dict)
        self.s1_rows: dict[int, dict] = defaultdict(dict)
        self.funding: dict[str, list[dict]] = {s: [] for s in SYMBOLS}
        self.books: dict[str, LocalL2OrderBook] = {s: LocalL2OrderBook(s) for s in SYMBOLS}
        self.ws_agg_accum: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS}
        self.latest_ws_mark_min: dict[str, int] = {s: -1 for s in SYMBOLS}
        self.latest_ws_flow_min: dict[str, int] = {s: -1 for s in SYMBOLS}
        self.last_eval_min: int = -1
        self.shadow_state = None  # Attached dynamically when 8-exchange shadow WS is enabled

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
        row["_live_mark"] = mark_p
        row["_live_prem"] = prem
        if m > self.latest_ws_mark_min[sym]:
            self.latest_ws_mark_min[sym] = m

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
        if m > self.latest_ws_flow_min[sym]:
            self.latest_ws_flow_min[sym] = m

    def on_ws_depth(self, data: dict) -> None:
        sym = str(data.get("s", "")).upper()
        book = self.books.get(sym)
        if book is None:
            return
        if not book.apply_diff(data):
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

    def patch_live_shadow_bbo(self, target_min: int, overwrite: bool = False) -> dict[str, float]:
        """
        Inject sub-second live 8-constituent WS BBOs into `ext_rows[target_min]` (fallback in 1m mode,
        live overwrite in 1s-flash mode) and compute instantaneous shadow-index gap in bps.
        """
        gaps_bp = {"BTCUSDT": 0.0, "ETHUSDT": 0.0}
        sh = self.shadow_state
        if sh is None:
            return gaps_bp
        now_ms = int(time.time() * 1000)
        ext_r = self.ext_rows[target_min]
        for sym, a in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            # Map WS venues -> external feature prefixes (use cb_usd for Coinbase USD feature alignment!)
            mapping = (("cb_usd", "cb"), ("okx", "okx"), ("kc", "kc"), ("bg", "bg"))
            for ws_v, ext_k in mapping:
                px = sh.mid.get((ws_v, a), np.nan)
                upd = sh.upd_ms.get((ws_v, a), 0)
                if np.isfinite(px) and upd > 0 and (now_ms - upd) <= 30000:
                    col = f"{ext_k}_{a}_close"
                    if overwrite or col not in ext_r:
                        ext_r[col] = float(px)
                        if f"{ext_k}_{a}_open" not in ext_r:
                            ext_r[f"{ext_k}_{a}_open"] = float(px)
                            ext_r[f"{ext_k}_{a}_high"] = float(px)
                            ext_r[f"{ext_k}_{a}_low"] = float(px)
            # Compute live 8-constituent shadow median vs live Futures indexPrice
            spot_mids = []
            for v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc"):
                px = sh.mid.get((v, a), np.nan)
                upd = sh.upd_ms.get((v, a), 0)
                max_st = 180000 if v == "cb" else 30000
                if np.isfinite(px) and upd > 0 and (now_ms - upd) <= max_st:
                    spot_mids.append(float(px))
            live_idx = self.rows[sym].get(target_min + 1, {}).get("_live_idx") or self.rows[sym].get(target_min + 1, {}).get("idx_open")
            if spot_mids and live_idx and live_idx > 0:
                gaps_bp[sym] = (float(np.median(spot_mids)) / float(live_idx) - 1.0) * 10000.0
        return gaps_bp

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


async def rest_get(session: aiohttp.ClientSession, url: str, proxy: str | None = None, timeout_s: float = 12.0):
    async with session.get(url, proxy=proxy, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
        resp.raise_for_status()
        return await resp.json()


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


async def refresh_external_constituents(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None, limit: int = 5) -> None:
    """Concurrently refresh Coinbase, OKX, KuCoin, Bitstamp, Bitget 1m constituent spot candles."""
    async def pull(asset: str):
        a = asset.lower()
        try:
            js = await rest_get(session, f"https://www.okx.com/api/v5/market/candles?instId={asset}-USDT&bar=1m&limit={min(limit, 300)}", proxy, 8.0)
            for x in js.get("data") or []:
                m = int(x[0]) // 60000
                state.ext_rows[m].update({f"okx_{a}_open": float(x[1]), f"okx_{a}_high": float(x[2]), f"okx_{a}_low": float(x[3]), f"okx_{a}_close": float(x[4]), f"okx_{a}_qv": float(x[7])})
        except Exception:
            pass
        try:
            js = await rest_get(session, f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?granularity=60", proxy, 8.0)
            if isinstance(js, list):
                for x in js[:limit]:
                    m = int(x[0]) // 60
                    state.ext_rows[m].update({f"cb_{a}_open": float(x[3]), f"cb_{a}_high": float(x[2]), f"cb_{a}_low": float(x[1]), f"cb_{a}_close": float(x[4]), f"cb_{a}_qv": float(x[5]) * float(x[4])})
        except Exception:
            pass
        try:
            now_s = int(time.time())
            js = await rest_get(session, f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={asset}-USDT&startAt={now_s - limit*65}", proxy, 8.0)
            for x in (js.get("data") or [])[:limit]:
                m = int(x[0]) // 60
                state.ext_rows[m].update({f"kc_{a}_open": float(x[1]), f"kc_{a}_high": float(x[3]), f"kc_{a}_low": float(x[4]), f"kc_{a}_close": float(x[2]), f"kc_{a}_qv": float(x[6])})
        except Exception:
            pass
        try:
            js = await rest_get(session, f"https://www.bitstamp.net/api/v2/ohlc/{a}usd/?step=60&limit={min(limit, 1000)}", proxy, 8.0)
            for x in ((js.get("data") or {}).get("ohlc") or []):
                m = int(x["timestamp"]) // 60
                state.ext_rows[m].update({f"bs_{a}_open": float(x["open"]), f"bs_{a}_high": float(x["high"]), f"bs_{a}_low": float(x["low"]), f"bs_{a}_close": float(x["close"]), f"bs_{a}_qv": float(x["volume"]) * float(x["close"])})
        except Exception:
            pass
        try:
            js = await rest_get(session, f"https://api.bitget.com/api/v2/spot/market/candles?symbol={asset}USDT&granularity=1min&limit={min(limit, 200)}", proxy, 8.0)
            for x in js.get("data") or []:
                m = int(x[0]) // 60000
                state.ext_rows[m].update({f"bg_{a}_open": float(x[1]), f"bg_{a}_high": float(x[2]), f"bg_{a}_low": float(x[3]), f"bg_{a}_close": float(x[4]), f"bg_{a}_qv": float(x[6])})
        except Exception:
            pass

    await asyncio.gather(pull("BTC"), pull("ETH"))


async def refresh_1s_spot_micro(session: aiohttp.ClientSession, state: LiveMultiSourceState, prev_min: int, proxy: str | None) -> None:
    """Pull exact 60 1-second spot bars of `prev_min` from Binance Spot `/api/v3/klines?interval=1s`."""
    s_ms = prev_min * 60000
    e_ms = s_ms + 59999

    async def one_1s(sym: str, pref: str, fx_only: bool = False):
        try:
            kl = await rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1s&startTime={s_ms}&endTime={e_ms}&limit=60", proxy, 6.0)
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


async def refresh_multipair(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None, limit: int = 3) -> None:
    async def one_mp(sym: str, base_u: str, pref: str):
        try:
            kl = await rest_get(session, f"{base_u}?symbol={sym}&interval=1m&limit={limit}", proxy, 8.0)
            for r in kl:
                m = int(r[0]) // 60000
                state.mp_rows[m].update({
                    f"{pref}_open": float(r[1]), f"{pref}_close": float(r[4]),
                    f"{pref}_quote_volume": float(r[7]), f"{pref}_taker_buy_quote_volume": float(r[10]),
                })
        except Exception:
            pass

    await asyncio.gather(*(one_mp(s, u, p) for s, u, p in MP_SPECS))


async def resync_orderbook(session: aiohttp.ClientSession, state: LiveMultiSourceState, sym: str, proxy: str | None) -> None:
    try:
        book = await rest_get(session, f"{FAPI_REST}/fapi/v1/depth?symbol={sym}&limit=1000", proxy, 8.0)
        state.books[sym].load_snapshot(book)
        prev_min = int(time.time() // 60) - 1
        snap = state.books[sym].compute_12level_notional()
        if snap:
            state.rows[sym][prev_min].update(snap)
            state.rows[sym][prev_min]["_depth_ms"] = int(time.time() * 1000)
        print(f"[{utc_ts_str(time.time())}] L2 orderbook synced: {sym} updateId={state.books[sym].last_update_id}", flush=True)
    except Exception as e:
        print(f"[{utc_ts_str(time.time())}] L2 resync failed ({sym}): {e}", flush=True)


async def refresh_metrics_and_depth(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None, use_ws_book: bool = True) -> None:
    prev_min = int(time.time() // 60) - 1
    for sym in SYMBOLS:
        try:
            oi, ta, tp, gl, tk = await asyncio.gather(
                rest_get(session, f"{FAPI_REST}/futures/data/openInterestHist?symbol={sym}&period=5m&limit=30", proxy),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortAccountRatio?symbol={sym}&period=5m&limit=30", proxy),
                rest_get(session, f"{FAPI_REST}/futures/data/topLongShortPositionRatio?symbol={sym}&period=5m&limit=30", proxy),
                rest_get(session, f"{FAPI_REST}/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=30", proxy),
                rest_get(session, f"{FAPI_REST}/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=30", proxy),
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
            await resync_orderbook(session, state, sym, proxy)


async def refresh_binance_core_klines(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None, limit: int = 3) -> None:
    for sym in SYMBOLS:
        idx_k, fut_k, spot_k, prem_k, mark_k = await asyncio.gather(
            rest_get(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines?pair={sym}&interval=1m&limit={limit}", proxy),
            rest_get(session, f"{FAPI_REST}/fapi/v1/klines?symbol={sym}&interval=1m&limit={limit}", proxy),
            rest_get(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1m&limit={limit}", proxy),
            rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndexKlines?symbol={sym}&interval=1m&limit={limit}", proxy),
            rest_get(session, f"{FAPI_REST}/fapi/v1/markPriceKlines?symbol={sym}&interval=1m&limit={limit}", proxy),
        )
        for r in idx_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({"idx_open": float(r[1]), "idx_high": float(r[2]), "idx_low": float(r[3]), "idx_close": float(r[4])})
            state.macro_bars[sym][m]["idx_close"] = float(r[4])
        for r in fut_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "fut_open": float(r[1]), "fut_high": float(r[2]), "fut_low": float(r[3]), "fut_close": float(r[4]),
                "fut_volume": float(r[5]), "fut_quote_volume": float(r[7]), "fut_count": float(r[8]),
                "fut_taker_buy_volume": float(r[9]), "fut_taker_buy_quote_volume": float(r[10]),
            })
            state.macro_bars[sym][m].update({
                "fut_volume": float(r[5]), "fut_quote_volume": float(r[7]), "fut_taker_buy_quote_volume": float(r[10]),
            })
        for r in spot_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "spot_open": float(r[1]), "spot_high": float(r[2]), "spot_low": float(r[3]), "spot_close": float(r[4]),
                "spot_volume": float(r[5]), "spot_quote_volume": float(r[7]), "spot_count": float(r[8]),
                "spot_taker_buy_volume": float(r[9]), "spot_taker_buy_quote_volume": float(r[10]),
            })
            state.macro_bars[sym][m].update({
                "spot_quote_volume": float(r[7]), "spot_taker_buy_quote_volume": float(r[10]),
            })
        for r in prem_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({"prem_open": float(r[1]), "prem_high": float(r[2]), "prem_low": float(r[3]), "prem_close": float(r[4])})
        for r in mark_k:
            m = int(r[0]) // 60000
            state.rows[sym][m]["mark_close"] = float(r[4])
            mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
            state.mp_rows[m][f"{mk_p}_open"] = float(r[1])


async def binance_ws_market_loop(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> None:
    """Binance Futures 2026 `/market/stream`: `@markPrice@1s` + `@aggTrade`."""
    streams = [f"{s.lower()}@{ch}" for s in SYMBOLS for ch in ("markPrice@1s", "aggTrade")]
    ws_url = FAPI_WS_MARKET + "/".join(streams)
    attempt = 0
    while True:
        try:
            async with session.ws_connect(ws_url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                print(f"[{utc_ts_str(time.time())}] Binance Futures /market/stream connected ({len(streams)} streams)", flush=True)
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
            delay = min(60, 1 << min(6, attempt))
            attempt += 1
            print(f"[{utc_ts_str(time.time())}] Binance /market/stream error ({e}); reconnecting in {delay}s...", flush=True)
            await asyncio.sleep(delay)


async def binance_ws_depth_loop(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> None:
    """Binance Futures 2026 `/public/stream`: `@depth@100ms` synchronized local L2 orderbook (`pu` verified)."""
    streams = [f"{s.lower()}@depth@100ms" for s in SYMBOLS]
    ws_url = FAPI_WS_PUBLIC + "/".join(streams)
    attempt = 0
    while True:
        try:
            async with session.ws_connect(ws_url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                print(f"[{utc_ts_str(time.time())}] Binance Futures /public/stream connected ({len(streams)} depth streams)", flush=True)
                await asyncio.gather(*(resync_orderbook(session, state, s, proxy) for s in SYMBOLS))
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        payload = json.loads(msg.data)
                        data = payload.get("data", payload)
                        if data.get("e") == "depthUpdate":
                            state.on_ws_depth(data)
                            sym = str(data.get("s", "")).upper()
                            if sym in state.books and state.books[sym].resync_needed:
                                state.books[sym].resync_needed = False
                                asyncio.create_task(resync_orderbook(session, state, sym, proxy))
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(60, 1 << min(6, attempt))
            attempt += 1
            print(f"[{utc_ts_str(time.time())}] Binance /public/stream error ({e}); reconnecting in {delay}s...", flush=True)
            await asyncio.sleep(delay)


def start_shadow_ws_tasks(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> list[asyncio.Task]:
    """Attach live 8-constituent shadow-index WebSocket feeds lazily (avoids circular import with recorder)."""
    from record_1s_shadow_index import (
        Shadow1sState,
        poll_mexc_bbo,
        ws_binance_spot,
        ws_bitget,
        ws_bybit,
        ws_coinbase,
        ws_gateio,
        ws_kucoin,
        ws_okx,
    )
    sh = Shadow1sState()
    state.shadow_state = sh
    return [
        asyncio.create_task(ws_binance_spot(session, sh, proxy)),
        asyncio.create_task(ws_bybit(session, sh, "spot", proxy)),
        asyncio.create_task(ws_bybit(session, sh, "linear", proxy)),
        asyncio.create_task(ws_okx(session, sh, proxy)),
        asyncio.create_task(ws_coinbase(session, sh, proxy)),
        asyncio.create_task(ws_gateio(session, sh, proxy)),
        asyncio.create_task(ws_kucoin(session, sh, proxy)),
        asyncio.create_task(ws_bitget(session, sh, proxy)),
        asyncio.create_task(poll_mexc_bbo(session, sh, proxy)),
    ]


async def _fetch_paginated_klines(session: aiohttp.ClientSession, url_base: str, query_prefix: str, total_bars: int, max_per_req: int, proxy: str | None) -> list:
    out: list = []
    end_ms: int | None = None
    while len(out) < total_bars:
        lim = min(max_per_req, total_bars - len(out))
        u = f"{url_base}?{query_prefix}&interval=1m&limit={lim}"
        if end_ms is not None:
            u += f"&endTime={end_ms}"
        batch = await rest_get(session, u, proxy, 10.0)
        if not batch:
            break
        out = batch + out
        if len(batch) < lim:
            break
        end_ms = int(batch[0][0]) - 1
    return out[-total_bars:]


async def refresh_clock_and_funding(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None, prev_offset: float = 0.0) -> float:
    clock_offset = prev_offset
    try:
        t0 = time.time()
        st_js = await rest_get(session, f"{FAPI_REST}/fapi/v1/time", proxy, 6.0)
        t1 = time.time()
        cand = 0.5 * (t0 + t1) - float(st_js["serverTime"]) / 1000.0
        if abs(cand) < 60.0:
            clock_offset = cand
    except Exception:
        pass
    for sym in SYMBOLS:
        try:
            fr = await rest_get(session, f"{FAPI_REST}/fapi/v1/fundingRate?symbol={sym}&limit=30", proxy)
            if isinstance(fr, list) and fr:
                state.funding[sym] = [{"calc_time": int(x["fundingTime"]), "last_funding_rate": float(x["fundingRate"])} for x in fr]
        except Exception:
            pass
    return clock_offset


async def bootstrap_history(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> float:
    print("[Bootstrap] Syncing Binance server clock & fetching 7D macro + 1500m core klines, 5 constituent exchanges, metrics, L2 depth & funding...", flush=True)
    clock_offset = await refresh_clock_and_funding(session, state, proxy, prev_offset=0.0)
    print(f"[Bootstrap] Local - Binance clock offset = {clock_offset:+.2f}s (auto-compensated)", flush=True)
    await refresh_binance_core_klines(session, state, proxy, limit=1500)
    for sym in SYMBOLS:
        try:
            idx_k, fut_k, spot_k = await asyncio.gather(
                _fetch_paginated_klines(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines", f"pair={sym}", 10200, 1500, proxy),
                _fetch_paginated_klines(session, f"{FAPI_REST}/fapi/v1/klines", f"symbol={sym}", 4500, 1500, proxy),
                _fetch_paginated_klines(session, f"{SPOT_REST}/api/v3/klines", f"symbol={sym}", 4500, 1000, proxy),
            )
            mb = state.macro_bars[sym]
            for r in idx_k:
                mb[int(r[0]) // 60000]["idx_close"] = float(r[4])
            for r in fut_k:
                mb[int(r[0]) // 60000].update({"fut_volume": float(r[5]), "fut_quote_volume": float(r[7]), "fut_taker_buy_quote_volume": float(r[10])})
            for r in spot_k:
                mb[int(r[0]) // 60000].update({"spot_quote_volume": float(r[7]), "spot_taker_buy_quote_volume": float(r[10])})
        except Exception as e:
            print(f"[Bootstrap] 7D macro backfill warn ({sym}): {e}", flush=True)
    srv_now = time.time() - clock_offset
    await asyncio.gather(
        refresh_multipair(session, state, proxy, limit=300),
        refresh_external_constituents(session, state, proxy, limit=280),
        refresh_metrics_and_depth(session, state, proxy, use_ws_book=False),
        refresh_1s_spot_micro(session, state, int(srv_now // 60) - 1, proxy),
    )
    mc = {s: len(state.macro_bars[s]) for s in SYMBOLS}
    print(f"[Bootstrap] All V7.1 multi-source buffers ready! (7d_macro={mc})", flush=True)
    return clock_offset


def evaluate_live_portfolio(
    models: dict[int, DualRepSuperEnsemble],
    state: LiveMultiSourceState,
    eval_min: int,
    shadow_gaps_bp: dict[str, float] | None = None,
    include_60m: bool = True,
) -> list[dict]:
    """Run V7 6-Family Mirror-Symmetric Super-Ensemble + ForwardMagnitudeModel + Epistemic LinNL-Gap + Cross-Horizon Consensus."""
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
    try:
        from live_hub.hub_v7_engine import patch_long_horizon_macro_features
        patch_long_horizon_macro_features(state, "BTCUSDT", eval_min, Xb_l, Xb_g, Mb_row)
        patch_long_horizon_macro_features(state, "ETHUSDT", eval_min, Xe_l, Xe_g, Me_row)
    except Exception:
        pass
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
        if h == 60 and (not include_60m) and len(models) > 1:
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
            entry_px = state.rows[sym].get(eval_min, {}).get("idx_open")
            depth_ms = state.rows[sym].get(eval_min - 1, {}).get("_depth_ms", 0)
            if entry_px is not None:
                signals.append({
                    "symbol": sym,
                    "horizon": h,
                    "raw_z": zf,
                    "epi_mult": epi_m,
                    "vol_mult": vm,
                    "shadow_gap_bp": float((shadow_gaps_bp or {}).get(sym, 0.0)),
                    "prob_up": prob_up,
                    "confidence": conf,
                    "direction": "LONG" if prob_up >= 0.5 else "SHORT",
                    "entry_price": float(entry_px),
                    "depth_ms": int(depth_ms),
                })
    return signals


def save_pending_atomic(pending_path: Path, pending: list[dict]) -> None:
    tmp = pending_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["entry_ts", "settle_ts", "symbol", "horizon", "direction", "stake_usdt", "prob_up", "confidence", "entry_price", "order_id"])
        for tr in pending:
            w.writerow([
                f"{tr['entry_ts']:.3f}", f"{tr['settle_ts']:.3f}", tr["symbol"], tr["horizon"],
                tr["direction"], f"{tr.get('stake_usdt', STAKE_PER_TRADE):.2f}",
                f"{tr['prob_up']:.6f}", f"{tr['confidence']:.6f}", f"{tr['entry_price']:.6f}", tr.get("order_id", ""),
            ])
    os.replace(tmp, pending_path)


def load_pending(pending_path: Path) -> list[dict]:
    if not pending_path.exists():
        return []
    out = []
    with open(pending_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "entry_ts": float(row["entry_ts"]),
                "settle_ts": float(row["settle_ts"]),
                "symbol": row["symbol"],
                "horizon": int(row["horizon"]),
                "direction": row["direction"],
                "stake_usdt": float(row.get("stake_usdt") or STAKE_PER_TRADE),
                "prob_up": float(row["prob_up"]),
                "confidence": float(row["confidence"]),
                "entry_price": float(row["entry_price"]),
                "order_id": row.get("order_id", ""),
            })
    return out


def append_audit(audit_csv: Path, eval_ts: float, sg: dict, threshold: float, status: str) -> None:
    new_file = not audit_csv.exists()
    with open(audit_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow([
                "eval_time_utc", "symbol", "horizon_m", "entry_price", "raw_z", "epi_mult", "vol_mult",
                "shadow_gap_bp", "prob_up", "confidence", "threshold", "status", "depth_ms",
            ])
        w.writerow([
            utc_ts_str(eval_ts), sg["symbol"], sg["horizon"], f"{sg['entry_price']:.4f}",
            f"{sg['raw_z']:.5f}", f"{sg.get('epi_mult', 1.0):.4f}", f"{sg['vol_mult']:.4f}",
            f"{sg.get('shadow_gap_bp', 0.0):+.2f}", f"{sg['prob_up']:.5f}",
            f"{sg['confidence']:.5f}", f"{threshold:.4f}", status, sg["depth_ms"],
        ])


async def dispatch_signal(
    executor: EventContractOrderExecutor,
    sg: dict,
    entry_ts: float,
    settle_ts: float,
    stake_usdt: float,
    pending: list[dict],
    pending_csv: Path,
    audit_csv: Path,
    threshold: float,
    tag: str,
) -> bool:
    req = OrderRequest(
        symbol=sg["symbol"],
        horizon_m=sg["horizon"],
        direction=sg["direction"],
        stake_usdt=stake_usdt,
        confidence=sg["confidence"],
        prob_up=sg["prob_up"],
        entry_index_price=sg["entry_price"],
        trigger_ts=entry_ts,
        meta={"epi_mult": sg.get("epi_mult", 1.0), "vol_mult": sg["vol_mult"], "shadow_gap_bp": sg.get("shadow_gap_bp", 0.0)},
    )
    ack = await executor.submit_order(req, pending)
    if not ack.accepted:
        append_audit(audit_csv, entry_ts, sg, threshold, f"REJECTED:{ack.reason}")
        print(f"[{utc_ts_str(entry_ts)}] REJECT {sg['symbol']} {sg['horizon']}m {sg['direction']} ({ack.reason})", flush=True)
        return False
    pending.append({
        **sg,
        "entry_ts": entry_ts,
        "settle_ts": settle_ts,
        "stake_usdt": stake_usdt,
        "order_id": ack.exchange_order_id or ack.client_order_id,
    })
    save_pending_atomic(pending_csv, pending)
    append_audit(audit_csv, entry_ts, sg, threshold, tag)
    print(
        f"[{utc_ts_str(entry_ts)}] {tag} {sg['symbol']} {sg['horizon']}m {sg['direction']} "
        f"stake={stake_usdt:.2f} px={sg['entry_price']:.2f} conf={sg['confidence']*100:.2f}% "
        f"epi={sg.get('epi_mult',1.0):.2f} vmult={sg['vol_mult']:.2f} gap={sg.get('shadow_gap_bp',0.0):+.2f}bp "
        f"ack={ack.latency_ms:.1f}ms pending={len(pending)}",
        flush=True,
    )
    return True


async def run_paper_trader(
    mode: str,
    threshold: float,
    adaptive_daily: int,
    kelly_sizing: bool,
    base_stake: float,
    cooldown_sec: int,
    submin_interval: float,
    only_10m: bool,
    include_60m: bool,
    use_ws: bool,
    use_shadow_ws: bool,
    api_url: str | None,
    api_token: str | None,
    max_open: int,
    max_daily_loss: float,
    proxy: str | None,
) -> None:
    hs_to_load = [10] if only_10m else [h for h in (10, 30, 60) if (MODEL_DIR / f"live_super_{h}m.pkl").exists()]
    if not hs_to_load:
        raise FileNotFoundError(f"No saved V7 live models found in {MODEL_DIR}. Run `python train_and_backtest.py` first.")
    models = {h: DualRepSuperEnsemble.load(MODEL_DIR / f"live_super_{h}m") for h in hs_to_load}

    trades_csv = OUT_DIR / f"python_v7_paper_trades_{mode}.csv"
    pending_csv = OUT_DIR / f"python_v7_pending_{mode}.csv"
    audit_csv = OUT_DIR / f"python_v7_signal_audit_{mode}.csv"
    adapt_npy = OUT_DIR / f"python_v7_adaptive_confs_{mode}.npy"

    if not trades_csv.exists():
        with open(trades_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "entry_time_utc", "symbol", "horizon_m", "direction", "stake_usdt", "prob_up",
                "confidence", "entry_price", "settle_time_utc", "settle_price", "result", "pnl", "order_id",
            ])

    traded_horizons = [h for h in models if (h != 60 or include_60m or len(models) == 1)]
    traded_streams = 2 * len(traded_horizons)
    adaptive_ctrl = CausalAdaptiveThreshold(
        target_daily=adaptive_daily,
        n_streams=traded_streams,
        fallback_threshold=threshold,
        window_days=7,
        persist_path=adapt_npy,
    )

    if api_url:
        headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
        guard = RiskGuard(max_open_positions=max_open, max_open_per_symbol=max(1, max_open // 2), max_daily_loss_usdt=max_daily_loss, min_stake_usdt=1.0, max_stake_usdt=base_stake * 4.0)
        executor: EventContractOrderExecutor = CustomApiOrderExecutor(api_url, auth_headers=headers, risk_guard=guard)
        exec_label = f"LIVE CustomApiOrderExecutor ({api_url}, max_open={max_open}, max_loss={max_daily_loss})"
    else:
        executor = PaperOnlyOrderExecutor()
        exec_label = "PaperOnlyOrderExecutor (safe simulation, zero real orders)"

    pending = load_pending(pending_csv)
    print(
        f"=== V7 Event-Driven WebSocket 6-Family Mirror-Symmetric Trader ===\n"
        f"  Mode         : {mode} ({'1m boundary' if mode == '1m' else f'sub-minute {submin_interval}s flash scan'})\n"
        f"  Binance WS   : {'ENABLED (split /market/stream + /public/stream L2)' if use_ws else 'DISABLED (REST fallback)'}\n"
        f"  8-Exch Shadow: {'ENABLED (8 live constituent BBO WebSockets)' if (use_ws and use_shadow_ws) else 'DISABLED'}\n"
        f"  Loaded Heads : {list(models.keys())}m (6-Family Mirror-Sym + AntiSymMLP + LinNL-Gap + ForwardMag)\n"
        f"  Threshold    : {'Causal 7d Adaptive @ ' + str(adaptive_daily) + '/d (fallback ' + f'{threshold*100:.2f}%)' if adaptive_daily > 0 else f'Fixed {threshold*100:.2f}%'}\n"
        f"  Sizing       : {'1/4 Fractional Kelly [0.5x..3.0x] base=' + str(base_stake) if kelly_sizing else f'Flat {base_stake:.2f} USDT'}\n"
        f"  Executor     : {exec_label}\n"
        f"  Cooldown     : {cooldown_sec}s | Recovered Pending: {len(pending)}\n"
        f"  CSV Log      : {trades_csv}\n",
        flush=True,
    )

    state = LiveMultiSourceState()
    last_fire_ts: dict[tuple[str, int], float] = {}

    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        clock_offset = await bootstrap_history(session, state, proxy)
        last_meta_refresh_ts = time.time()
        bg_tasks: list[asyncio.Task] = []
        if use_ws:
            bg_tasks.append(asyncio.create_task(binance_ws_market_loop(session, state, proxy)))
            bg_tasks.append(asyncio.create_task(binance_ws_depth_loop(session, state, proxy)))
            if use_shadow_ws:
                bg_tasks.extend(start_shadow_ws_tasks(session, state, proxy))

        try:
            while True:
                now = time.time() - clock_offset
                cur_min = int(now // 60)

                if cur_min > state.last_eval_min and (now % 60) >= 1.2:
                    state.last_eval_min = cur_min
                    if (time.time() - last_meta_refresh_ts) >= 1200.0:
                        last_meta_refresh_ts = time.time()
                        clock_offset = await refresh_clock_and_funding(session, state, proxy, prev_offset=clock_offset)
                    try:
                        await asyncio.gather(
                            refresh_binance_core_klines(session, state, proxy, limit=3),
                            refresh_multipair(session, state, proxy, limit=3),
                            refresh_external_constituents(session, state, proxy, limit=4),
                            refresh_1s_spot_micro(session, state, cur_min - 1, proxy),
                            refresh_metrics_and_depth(session, state, proxy, use_ws_book=use_ws),
                        )
                    except Exception as e:
                        print(f"[{utc_ts_str(now)}] Minute refresh error: {e}", flush=True)

                    gaps_bp = state.patch_live_shadow_bbo(cur_min - 1, overwrite=False)
                    if mode == "1m":
                        try:
                            sigs = evaluate_live_portfolio(models, state, cur_min, shadow_gaps_bp=gaps_bp, include_60m=include_60m)
                        except Exception as e:
                            print(f"[{utc_ts_str(now)}] Evaluate error: {e}", flush=True)
                            sigs = []
                        th_now = adaptive_ctrl.current_threshold()
                        for sg in sigs:
                            key = (sg["symbol"], sg["horizon"])
                            if sg["confidence"] < th_now:
                                append_audit(audit_csv, cur_min * 60.0, sg, th_now, "BELOW_THRESHOLD")
                                continue
                            if (now - last_fire_ts.get(key, 0.0)) < cooldown_sec:
                                append_audit(audit_csv, cur_min * 60.0, sg, th_now, "COOLDOWN")
                                continue
                            stake = compute_kelly_stake(sg["confidence"], PAYOUT_BY_HORIZON[sg["horizon"]], base_stake, kelly_sizing)
                            ok = await dispatch_signal(
                                executor, sg, cur_min * 60.0, (cur_min + sg["horizon"]) * 60.0,
                                stake, pending, pending_csv, audit_csv, th_now, "OPEN",
                            )
                            if ok:
                                last_fire_ts[key] = now
                        adaptive_ctrl.observe([sg["confidence"] for sg in sigs])
                    state.trim(cur_min)

                if mode == "1s-flash" and state.last_eval_min == cur_min:
                    try:
                        if use_ws and all("_live_idx" in state.rows[s].get(cur_min, {}) for s in SYMBOLS):
                            for sym in SYMBOLS:
                                r = state.rows[sym][cur_min]
                                r["idx_open"] = r["_live_idx"]
                                r["prem_open"] = r["_live_prem"]
                                mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
                                state.mp_rows[cur_min][f"{mk_p}_open"] = r["_live_mark"]
                                if state.books[sym].ready:
                                    snap = state.books[sym].compute_12level_notional()
                                    if snap:
                                        state.rows[sym][cur_min - 1].update(snap)
                                        state.rows[sym][cur_min - 1]["_depth_ms"] = state.books[sym].last_event_ms
                        else:
                            pi_list = await asyncio.gather(
                                *(rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={s}", proxy, 4.0) for s in SYMBOLS)
                            )
                            for pi in pi_list:
                                sym = pi["symbol"]
                                idx_now = float(pi["indexPrice"])
                                mark_now = float(pi["markPrice"])
                                state.rows[sym][cur_min]["idx_open"] = idx_now
                                state.rows[sym][cur_min]["prem_open"] = (mark_now / max(idx_now, EPS)) - 1.0
                                mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
                                state.mp_rows[cur_min][f"{mk_p}_open"] = mark_now

                        # Inject sub-second live 8-constituent BBOs right into t-1 external slot!
                        gaps_bp = state.patch_live_shadow_bbo(cur_min - 1, overwrite=True)
                        sigs = evaluate_live_portfolio(models, state, cur_min, shadow_gaps_bp=gaps_bp, include_60m=include_60m)
                        th_now = adaptive_ctrl.current_threshold()
                        for sg in sigs:
                            key = (sg["symbol"], sg["horizon"])
                            if sg["confidence"] >= th_now and (now - last_fire_ts.get(key, 0.0)) >= cooldown_sec:
                                stake = compute_kelly_stake(sg["confidence"], PAYOUT_BY_HORIZON[sg["horizon"]], base_stake, kelly_sizing)
                                ok = await dispatch_signal(
                                    executor, sg, now, now + sg["horizon"] * 60.0,
                                    stake, pending, pending_csv, audit_csv, th_now, "FLASH_OPEN",
                                )
                                if ok:
                                    last_fire_ts[key] = now
                    except Exception:
                        pass

                # Settle matured contracts using exact live / historical Binance Futures Index Price (ties = LOSS!)
                if pending:
                    still_pending = []
                    changed = False
                    for tr in pending:
                        if (time.time() - clock_offset) >= tr["settle_ts"]:
                            try:
                                if mode == "1m":
                                    s_min = int(round(tr["settle_ts"] / 60.0))
                                    end_px = state.rows[tr["symbol"]].get(s_min, {}).get("idx_open")
                                else:
                                    live_r = state.rows[tr["symbol"]].get(cur_min, {})
                                    if use_ws and "_live_idx" in live_r:
                                        end_px = float(live_r["_live_idx"])
                                    else:
                                        pi = await rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={tr['symbol']}", proxy, 5.0)
                                        end_px = float(pi["indexPrice"])
                            except Exception:
                                end_px = None
                            if end_px is None:
                                still_pending.append(tr)
                                continue
                            payout = PAYOUT_BY_HORIZON[tr["horizon"]]
                            stake = float(tr.get("stake_usdt", STAKE_PER_TRADE))
                            win = (end_px > tr["entry_price"]) if tr["direction"] == "LONG" else (end_px < tr["entry_price"])
                            pnl = stake * payout if win else -stake
                            res_str = "WIN" if win else "LOSS"
                            executor.on_settle(pnl, time.time())
                            with open(trades_csv, "a", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerow([
                                    utc_ts_str(tr["entry_ts"]), tr["symbol"], tr["horizon"], tr["direction"],
                                    f"{stake:.2f}", f"{tr['prob_up']:.5f}", f"{tr['confidence']:.5f}", f"{tr['entry_price']:.4f}",
                                    utc_ts_str(tr["settle_ts"]), f"{end_px:.4f}", res_str, f"{pnl:.2f}", tr.get("order_id", ""),
                                ])
                            print(
                                f"[{utc_ts_str(time.time())}] SETTLE {tr['symbol']} {tr['horizon']}m {tr['direction']} "
                                f"stake={stake:.2f} {tr['entry_price']:.2f} -> {end_px:.2f} | {res_str} ({pnl:+.2f})",
                                flush=True,
                            )
                            changed = True
                        else:
                            still_pending.append(tr)
                    if changed:
                        pending = still_pending
                        save_pending_atomic(pending_csv, pending)

                srv_now_s = time.time() - clock_offset
                sleep_s = submin_interval if mode == "1s-flash" else max(0.5, ((int(srv_now_s // 60) + 1) * 60 + 1.5) - srv_now_s)
                await asyncio.sleep(sleep_s)
        finally:
            for t in bg_tasks:
                t.cancel()
            await asyncio.gather(*bg_tasks, return_exceptions=True)
            if isinstance(executor, CustomApiOrderExecutor):
                await executor.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["1m", "1s-flash"], default="1m", help="'1m' exact minute-boundary or '1s-flash' sub-minute scanner")
    parser.add_argument("--threshold", type=float, default=0.598, help="Fixed or warm-up fallback confidence threshold")
    parser.add_argument("--adaptive-daily", type=int, default=0, help="Causal 7d rolling target orders/day (e.g. 100; 0 = fixed threshold)")
    parser.add_argument("--kelly-sizing", action="store_true", help="Enable 1/4 Fractional Kelly tiered sizing [0.5x..3.0x base stake]")
    parser.add_argument("--base-stake", type=float, default=STAKE_PER_TRADE, help="Base stake in USDT per contract")
    parser.add_argument("--cooldown-sec", type=int, default=120, help="Per-(symbol, horizon) cooldown in seconds")
    parser.add_argument("--submin-interval", type=float, default=3.0, help="Scan interval in seconds for 1s-flash mode")
    parser.add_argument("--only-10m", action="store_true", help="Only trade 10-minute contracts")
    parser.add_argument("--no-60m", action="store_true", help="Exclude 60-minute contracts (trade 10m + 30m only; default trades all 6 streams)")
    parser.add_argument("--no-ws", action="store_true", help="Disable live WebSocket streams and fall back to REST polling")
    parser.add_argument("--no-shadow-ws", action="store_true", help="Disable 8-constituent shadow-index WebSockets")
    parser.add_argument("--api-url", type=str, default=None, help="Zero-latency live execution webhook URL (omit for safe PaperOnly mode)")
    parser.add_argument("--api-token", type=str, default=None, help="Optional Bearer token for --api-url")
    parser.add_argument("--max-open", type=int, default=8, help="RiskGuard max concurrent open positions (live API mode)")
    parser.add_argument("--max-daily-loss", type=float, default=150.0, help="RiskGuard daily loss circuit breaker in USDT")
    parser.add_argument("--proxy", type=str, default="direct", help="HTTP proxy URL (e.g. http://127.0.0.1:7890) or 'direct'")
    args = parser.parse_args()
    proxy = None if args.proxy.lower() == "direct" else args.proxy
    asyncio.run(run_paper_trader(
        mode=args.mode,
        threshold=args.threshold,
        adaptive_daily=args.adaptive_daily,
        kelly_sizing=args.kelly_sizing,
        base_stake=args.base_stake,
        cooldown_sec=args.cooldown_sec,
        submin_interval=args.submin_interval,
        only_10m=args.only_10m,
        include_60m=not args.no_60m,
        use_ws=not args.no_ws,
        use_shadow_ws=not args.no_shadow_ws,
        api_url=args.api_url,
        api_token=args.api_token,
        max_open=args.max_open,
        max_daily_loss=args.max_daily_loss,
        proxy=proxy,
    ))


if __name__ == "__main__":
    main()
