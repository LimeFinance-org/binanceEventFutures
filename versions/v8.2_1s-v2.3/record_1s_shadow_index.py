"""
24/7 Local Lightweight 1-Second Real Binance Futures IndexPrice & 8-Constituent Shadow-Index Recorder.

Records genuine 1-second snapshots for BTCUSDT & ETHUSDT directly from live WebSocket feeds:
  - Binance Futures (`wss://fstream.binance.com`):
      * `@markPrice@1s`   -> REAL official Binance Futures Index Price (`indexPrice`), `markPrice`, `fundingRate`
      * `@aggTrade`       -> Exact 1-second futures taker buy/sell notional flow & VWAP
      * `@depth@100ms`    -> Exact synchronized in-memory L2 orderbook (`pu` sequence verified) -> 12-level depth notional
  - ALL 8 Official Binance BTC/ETH Index Constituent Spot Exchanges (verified via `/fapi/v1/constituents`):
      1. Binance Spot (`@bookTicker`)
      2. Bybit Spot (`orderbook.1`) + Bybit Linear Perp (`tickers`)
      3. OKX Spot (`bbo-tbt`) + OKX Swap (`bbo-tbt`)
      4. Coinbase Exchange (`BTC-USDT`, `ETH-USDT` `ticker`)
      5. Gate.io Spot (`spot.book_ticker` `BTC_USDT`, `ETH_USDT`)
      6. KuCoin Spot (`/market/ticker:BTC-USDT,ETH-USDT`)
      7. Bitget Spot (`ticker` `BTCUSDT`, `ETHUSDT`)
      8. MEXC Spot (lightweight 1s REST `/api/v3/ticker/bookTicker`, avoids binary protobuf overhead)

Storage:
  - Flushes compressed daily Parquet parts to `data/recorded_1s/shadow_1s_YYYY-MM-DD.parquet` (~40-60 MB/day).
  - Strictly zero synthetic settlement prices: every recorded `idx_price` is Binance's genuine live Futures Index Price.

Usage:
  python record_1s_shadow_index.py                     # Run 24/7 continuous local recording
  python record_1s_shadow_index.py --duration-sec 45   # 45-second connectivity & data quality smoke test
  python record_1s_shadow_index.py --proxy http://127.0.0.1:7890
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

from config import DATA_DIR, SYMBOLS
from live_paper_trader import DEPTH_BANDS, LocalL2OrderBook

REC_DIR = DATA_DIR / "recorded_1s"
REC_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
NEAR_DEPTH_BANDS = (("005", 0.0005), ("010", 0.0010))
ALL_DEPTH_BANDS = NEAR_DEPTH_BANDS + tuple(DEPTH_BANDS)
BYB_DEPTH_BANDS = (("001", 0.0001), ("002", 0.0002), ("005", 0.0005), ("010", 0.0010), ("020", 0.0020))
BYB_TOP_RANKS = (1, 5, 20, 50, 200)
GATE_SPOT_TOP_RANKS = (1, 5, 20, 50)
OKX_SWAP_CTVAL = {"btc": 0.01, "eth": 0.1}  # Official OKX SWAP contract size in base coin
COINM_USD_PER_CONT = {"btc": 100.0, "eth": 10.0}  # Official Binance COIN-M USD per contract
GATE_QUANTO_MULT = {"btc": 0.0001, "eth": 0.01}  # Official Gate.io USDT perp base coin per contract
BYB_EVENT_SPECS = (
    ("BTCUSDT-1MIN-UP", "btc", "1m", "up"),
    ("BTCUSDT-1MIN-DOWN", "btc", "1m", "dn"),
    ("BTCUSDT-5MIN-UP", "btc", "5m", "up"),
    ("BTCUSDT-5MIN-DOWN", "btc", "5m", "dn"),
    ("BTCUSDT-15MIN-UP", "btc", "15m", "up"),
    ("BTCUSDT-15MIN-DOWN", "btc", "15m", "dn"),
    ("ETHUSDT-1MIN-UP", "eth", "1m", "up"),
    ("ETHUSDT-1MIN-DOWN", "eth", "1m", "dn"),
    ("ETHUSDT-5MIN-UP", "eth", "5m", "up"),
    ("ETHUSDT-5MIN-DOWN", "eth", "5m", "dn"),
    ("ETHUSDT-15MIN-UP", "eth", "15m", "up"),
    ("ETHUSDT-15MIN-DOWN", "eth", "15m", "dn"),
)
FLOAT64_SUFFIXES = ("_idx", "_mark", "_fut_last", "_spot_last", "_mid", "_shadow_med", "_oi_qv")
INT64_COLS = ("ts_sec", "sn840_snap_ms")
SN840_VENUES = (
    "bin", "byb", "okx", "cb", "cb_usd", "gate", "kc", "bg", "mexc",
    "byb_perp", "okx_perp",
)
SN840_OFFSET_SEC = 0.840


class BybitEventBook:
    """Single-sided payout odds orderbook for Bybit V5 Event Contracts (`orderbook.25.{sym}` `r`: [[odds, sz_usdt], ...])."""

    def __init__(self):
        self.levels: dict[float, float] = {}
        self.ready: bool = False
        self.last_ms: int = 0

    def reset(self) -> None:
        self.levels.clear()
        self.ready = False
        self.last_ms = 0

    def apply(self, msg_type: str, data: dict, ts_ms: int) -> None:
        is_snap = (msg_type == "snapshot") or (int(data.get("u") or 0) == 1)
        rows = data.get("r") or []
        if is_snap:
            self.levels = {}
            for o_s, sz_s in rows:
                o, sz = float(o_s), float(sz_s)
                if o > 0.0 and sz > 0.0:
                    self.levels[o] = sz
            self.ready = bool(self.levels)
        else:
            if not self.ready:
                return
            for o_s, sz_s in rows:
                o, sz = float(o_s), float(sz_s)
                if sz <= 0.0:
                    self.levels.pop(o, None)
                elif o > 0.0:
                    self.levels[o] = sz
        if self.levels:
            self.last_ms = ts_ms

    def best_quote(self) -> tuple[float, float]:
        if not self.ready or not self.levels:
            return np.nan, np.nan
        best_o = max(self.levels.keys())
        return best_o, self.levels[best_o]


class BybitL2Book:
    """Lightweight L2 orderbook (50/200/400 levels; supports Bybit snapshot/delta and Gate OBU full/delta)."""

    def __init__(self, max_levels: int = 200, qty_mult: float = 1.0):
        self.max_levels = int(max_levels)
        self.qty_mult = float(qty_mult)
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.ready: bool = False
        self.last_ms: int = 0

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.ready = False
        self.last_ms = 0

    def apply(self, msg_type: str, data: dict, ts_ms: int) -> tuple[float, float, float, float] | None:
        if msg_type == "gate_obu":
            is_snap = bool(data.get("full", False))
        else:
            is_snap = (msg_type == "snapshot") or (int(data.get("u") or 0) == 1)
        if is_snap:
            self.bids = {}
            self.asks = {}
            for p_s, q_s in data.get("b") or []:
                q = float(q_s)
                if q > 0.0:
                    self.bids[float(p_s)] = q
            for p_s, q_s in data.get("a") or []:
                q = float(q_s)
                if q > 0.0:
                    self.asks[float(p_s)] = q
            self.ready = bool(self.bids and self.asks)
        else:
            if not self.ready:
                return None
            for p_s, q_s in data.get("b") or []:
                p, q = float(p_s), float(q_s)
                if q <= 0.0:
                    self.bids.pop(p, None)
                else:
                    self.bids[p] = q
            for p_s, q_s in data.get("a") or []:
                p, q = float(p_s), float(q_s)
                if q <= 0.0:
                    self.asks.pop(p, None)
                else:
                    self.asks[p] = q
            # Prevent unbounded accumulation of stale deep price keys across long 24/7 sessions
            prune_lim = self.max_levels + 80
            if len(self.bids) > prune_lim:
                top_b = sorted(self.bids.keys(), reverse=True)[: self.max_levels + 20]
                self.bids = {p: self.bids[p] for p in top_b}
            if len(self.asks) > prune_lim:
                top_a = sorted(self.asks.keys())[: self.max_levels + 20]
                self.asks = {p: self.asks[p] for p in top_a}
        if not self.bids or not self.asks:
            return None
        self.last_ms = ts_ms
        bb = max(self.bids.keys())
        ba = min(self.asks.keys())
        return bb, ba, self.bids[bb] * self.qty_mult, self.asks[ba] * self.qty_mult

    def compute_depth_snapshot(self, ranks: tuple[int, ...] = BYB_TOP_RANKS) -> dict[str, float] | None:
        if not self.ready or not self.bids or not self.asks:
            return None
        sorted_b = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[: self.max_levels]
        sorted_a = sorted(self.asks.items(), key=lambda x: x[0])[: self.max_levels]
        bb, ba = sorted_b[0][0], sorted_a[0][0]
        mid = 0.5 * (bb + ba)
        if mid <= 0.0:
            return None
        qm = self.qty_mult
        b_notl = [(p, p * q * qm) for p, q in sorted_b]
        a_notl = [(p, p * q * qm) for p, q in sorted_a]
        out: dict[str, float] = {}
        for k in ranks:
            bk = sum(notl for _, notl in b_notl[:k])
            ak = sum(notl for _, notl in a_notl[:k])
            totk = bk + ak
            out[f"top{k}_imb"] = ((bk - ak) / totk) if totk > 0.0 else 0.0
        for tag, pct in BYB_DEPTH_BANDS:
            lo = mid * (1.0 - pct)
            hi = mid * (1.0 + pct)
            out[f"bid{tag}"] = sum(notl for p, notl in b_notl if p >= lo)
            out[f"ask{tag}"] = sum(notl for p, notl in a_notl if p <= hi)
        out["ob_bid_tot"] = sum(notl for _, notl in b_notl)
        out["ob_ask_tot"] = sum(notl for _, notl in a_notl)
        out["ob200_bid_tot"] = out["ob_bid_tot"]
        out["ob200_ask_tot"] = out["ob_ask_tot"]
        b_span_bp = (mid - sorted_b[-1][0]) / mid * 10000.0
        a_span_bp = (sorted_a[-1][0] - mid) / mid * 10000.0
        out["ob_span_bps"] = float(min(max(0.0, b_span_bp), max(0.0, a_span_bp)))
        return out


# Backward-compatible alias
BybitL2Book50 = BybitL2Book


def _apply_compact_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep int64 timestamps & float64 prices/OI at full precision; store flow/depth/ratio/spread cols as float32."""
    for col in df.columns:
        if col == "ts_sec":
            df[col] = df[col].astype("int64")
        elif col in INT64_COLS:
            # Backward-compatible int64 (legacy rows before sn840 have NaN -> fill sentinel -1)
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype("int64")
        elif col.endswith(FLOAT64_SUFFIXES):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Always keep *_sn840_bbo_age_ms as uniform int32 with sentinel -1 (prevents float32/int32 split across shards)
            if col.endswith("_sn840_bbo_age_ms"):
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype("int32")
            elif (col.endswith("_age_ms") or col.endswith("_n_const_live")) and not df[col].isna().any():
                df[col] = df[col].astype("int32")
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


def compute_book_micro_snapshot(book: LocalL2OrderBook) -> dict[str, float] | None:
    """Single-pass L2 orderbook snapshot: BBO imbalance, spread_bps, ultra-near (±5/10bp) + 12-level depth notional."""
    if not book.ready or not book.bids or not book.asks:
        return None
    best_bid = max(book.bids.keys())
    best_ask = min(book.asks.keys())
    mid = 0.5 * (best_bid + best_ask)
    if mid <= 0.0:
        return None
    bid1_q = float(book.bids.get(best_bid, 0.0))
    ask1_q = float(book.asks.get(best_ask, 0.0))
    bbo_tot = bid1_q + ask1_q
    snap: dict[str, float] = {
        "bbo_imb": ((bid1_q - ask1_q) / bbo_tot) if bbo_tot > 0.0 else 0.0,
        "fut_spread_bps": (best_ask - best_bid) / mid * 10000.0,
    }
    min_b = mid * 0.95
    max_a = mid * 1.05
    bid_items = [(p, p * q) for p, q in book.bids.items() if p >= min_b]
    ask_items = [(p, p * q) for p, q in book.asks.items() if p <= max_a]
    for tag, pct in ALL_DEPTH_BANDS:
        lo = mid * (1.0 - pct)
        hi = mid * (1.0 + pct)
        snap[f"dep_bid{tag}"] = sum(notl for p, notl in bid_items if p >= lo)
        snap[f"dep_ask{tag}"] = sum(notl for p, notl in ask_items if p <= hi)
    return snap


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Shadow1sState:
    """In-memory sub-second state for BTC & ETH across Binance Futures + 8 official constituent spot venues + Bybit/OKX perps."""

    def __init__(self):
        self.assets = ("btc", "eth")
        # Live Binance Futures Index/Mark/Funding
        self.fut_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.fut_mark: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.fut_fund: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.fut_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}

        # Live L2 Orderbooks (Binance Futures)
        self.books: dict[str, LocalL2OrderBook] = {s: LocalL2OrderBook(s) for s in SYMBOLS}

        # 1-second Futures aggTrade rolling accumulators: [qv, tbqv, cnt, last_px, max_qv]
        self.agg_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0, 0.0, 0.0] for a in self.assets}

        # 1-second Binance Futures forceOrder (liquidation) accumulators: [sell_qv (long liq), buy_qv (short liq), cnt]
        self.liq_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0] for a in self.assets}

        # 1-second Binance Spot aggTrade accumulators: [qv, tbqv, cnt, last_px, max_qv]
        self.spot_agg_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0, 0.0, 0.0] for a in self.assets}

        # 1-second Coinbase ticker trade accumulators (deduplicated by trade_id): [qv, tbqv, cnt]
        self.cb_agg_sec: dict[tuple[str, str], list[float]] = {
            (v, a): [0.0, 0.0, 0.0] for v in ("cb", "cb_usd") for a in self.assets
        }
        self.cb_last_tid: dict[tuple[str, str], int] = {
            (v, a): -1 for v in ("cb", "cb_usd") for a in self.assets
        }

        # Live BBO mid-prices, spreads, BBO imbalance, top-of-book notional & timestamps (ms) across all 17 venues
        self.venues = (
            "bin", "byb", "okx", "cb", "cb_usd", "gate", "kc", "bg", "mexc",
            "byb_perp", "okx_perp", "gate_perp",
            "krk_usd", "krk_usdt", "bstp_usd", "cdc_usd", "bfx_usd",
        )
        self.mid: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.spread_bps: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.imb: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.top_qv: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.upd_ms: dict[tuple[str, str], int] = {(v, a): 0 for v in self.venues for a in self.assets}

        # Gate.io official Futures index/mark (float64 for Gate INDEX event contracts!), OI, funding, L2 OBU, trades, USDC
        self.gate_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_mark: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.gate_prem: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_oi_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_fund: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_fund_ind: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_fut_books: dict[str, BybitL2Book] = {
            a: BybitL2Book(max_levels=400, qty_mult=GATE_QUANTO_MULT[a]) for a in self.assets
        }
        self.gate_spot_books: dict[str, BybitL2Book] = {
            a: BybitL2Book(max_levels=50, qty_mult=1.0) for a in self.assets
        }
        # Gate Spot & Futures trade accumulators: [qv_usdt, tbqv_usdt, cnt, max_qv_usdt]
        self.gate_tr_sec: dict[tuple[str, str], list[float]] = {
            (cat, a): [0.0, 0.0, 0.0, 0.0] for cat in ("gate_spot", "gate_perp") for a in self.assets
        }
        # Gate Spot USDC pairs + FX peg
        self.gate_usdc_fx: float = np.nan
        self.gate_usdc_fx_ms: int = 0
        self.gate_usdc_mid: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_usdc_spread_bps: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_usdc_imb: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_usdc_top_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.gate_usdc_upd_ms: dict[str, int] = {"btc": 0, "eth": 0}

        # OKX official index (float64), SWAP OI (float64 USD), spot & swap trades, SWAP liquidations
        self.okx_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.okx_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.okx_oi_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.okx_tr_sec: dict[tuple[str, str], list[float]] = {
            (cat, a): [0.0, 0.0, 0.0, 0.0] for cat in ("okx", "okx_perp") for a in self.assets
        }
        # OKX SWAP liquidations: [sell_qv (long liq), buy_qv (short liq), cnt]
        self.okx_liq_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0] for a in self.assets}

        # Bybit Linear official index/mark (float64 for Bybit Odds settlement!), basis, OI (USDT), and funding rate
        self.byb_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_mark: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.byb_perp_prem: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_oi_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_fund: dict[str, float] = {"btc": np.nan, "eth": np.nan}

        # Bybit 200-level L2 books (spot & linear), trade flows (spot/linear/inverse), liquidations (linear/inverse), inverse ticker
        self.byb_books: dict[tuple[str, str], BybitL2Book] = {
            (cat, a): BybitL2Book(max_levels=200) for cat in ("byb", "byb_perp") for a in self.assets
        }
        # Bybit Spot zero-fee MM USDC pairs (BTCUSDC/ETHUSDC/USDCUSDT) 50-level books + FX + BBO + trades
        self.byb_usdc_books: dict[str, BybitL2Book] = {
            k: BybitL2Book(max_levels=50) for k in ("btc", "eth", "usdcusdt")
        }
        self.byb_usdc_fx: float = np.nan
        self.byb_usdc_fx_ms: int = 0
        self.byb_usdc_mid: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_usdc_spread_bps: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_usdc_imb: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_usdc_top_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_usdc_upd_ms: dict[str, int] = {"btc": 0, "eth": 0}
        # Trade accumulators: [qv_usd, tbqv_usd, cnt, max_qv_usd]
        self.byb_tr_sec: dict[tuple[str, str], list[float]] = {
            (cat, a): [0.0, 0.0, 0.0, 0.0] for cat in ("byb", "byb_perp", "byb_inv", "byb_usdc") for a in self.assets
        }
        # Full-firehose allLiquidation accumulators: [buy_qv_usd, sell_qv_usd, cnt]
        self.byb_liq_sec: dict[tuple[str, str], list[float]] = {
            (cat, a): [0.0, 0.0, 0.0] for cat in ("byb", "byb_inv") for a in self.assets
        }
        # Bybit Inverse (BTCUSD / ETHUSD) official index/mark (float64), BBO & derivatives state ($1/contract)
        self.byb_inv_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_mark: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.byb_inv_mid: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_spread_bps: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_imb: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_top_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_upd_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.byb_inv_prem: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_oi_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.byb_inv_fund: dict[str, float] = {"btc": np.nan, "eth": np.nan}

        # Bybit V5 Event Contracts (Bybit Odds Up_Down 1m/5m/15m) live payout odds & top liquidity
        self.byb_ev_books: dict[str, BybitEventBook] = {sym: BybitEventBook() for sym, _, _, _ in BYB_EVENT_SPECS}
        self.byb_ev_upd_ms: dict[str, int] = {"btc": 0, "eth": 0}

        # Binance zero-fee MM spot pairs (USDC & FDUSD) + FX conversion rates (USDCUSDT / FDUSDUSDT)
        self.fx_mid: dict[str, float] = {"usdc": np.nan, "fdusd": np.nan}
        self.fx_upd_ms: dict[str, int] = {"usdc": 0, "fdusd": 0}
        self.alt_quotes = ("usdc", "fdusd")
        self.alt_mid: dict[tuple[str, str], float] = {(q, a): np.nan for q in self.alt_quotes for a in self.assets}
        self.alt_spread_bps: dict[tuple[str, str], float] = {(q, a): np.nan for q in self.alt_quotes for a in self.assets}
        self.alt_imb: dict[tuple[str, str], float] = {(q, a): np.nan for q in self.alt_quotes for a in self.assets}
        self.alt_top_qv: dict[tuple[str, str], float] = {(q, a): np.nan for q in self.alt_quotes for a in self.assets}
        self.alt_upd_ms: dict[tuple[str, str], int] = {(q, a): 0 for q in self.alt_quotes for a in self.assets}
        # 1-second Binance USDC spot aggTrade accumulators: [qv_usdc, tbqv_usdc, cnt, max_qv_usdc]
        self.usdc_agg_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0, 0.0] for a in self.assets}

        # Binance COIN-M (dstream) BBO & forceOrder liquidations (USD notional: BTC=$100/cont, ETH=$10/cont)
        self.cm_mid: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.cm_spread_bps: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.cm_imb: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.cm_top_qv: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.cm_upd_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.cm_liq_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0] for a in self.assets}  # [sell_usd, buy_usd, cnt]

    def update_fx(self, quote: str, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            self.fx_mid[quote] = 0.5 * (bid + ask)
            self.fx_upd_ms[quote] = ts_ms if ts_ms else int(time.time() * 1000)

    def update_alt_spot_bbo(
        self,
        quote: str,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_qty: float | None = None,
        ask_qty: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.alt_mid[(quote, asset)] = mid
            self.alt_spread_bps[(quote, asset)] = (ask - bid) / mid * 10000.0
            self.alt_upd_ms[(quote, asset)] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_qty is not None and ask_qty is not None and bid_qty >= 0.0 and ask_qty >= 0.0:
                tot_q = bid_qty + ask_qty
                self.alt_imb[(quote, asset)] = ((bid_qty - ask_qty) / tot_q) if tot_q > 0.0 else 0.0
                self.alt_top_qv[(quote, asset)] = bid * bid_qty + ask * ask_qty

    def update_gate_usdc_fx(self, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            self.gate_usdc_fx = 0.5 * (bid + ask)
            self.gate_usdc_fx_ms = ts_ms if ts_ms else int(time.time() * 1000)

    def update_gate_usdc_bbo(
        self,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_qty: float | None = None,
        ask_qty: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.gate_usdc_mid[asset] = mid
            self.gate_usdc_spread_bps[asset] = (ask - bid) / mid * 10000.0
            self.gate_usdc_upd_ms[asset] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_qty is not None and ask_qty is not None and bid_qty >= 0.0 and ask_qty >= 0.0:
                tot_q = bid_qty + ask_qty
                self.gate_usdc_imb[asset] = ((bid_qty - ask_qty) / tot_q) if tot_q > 0.0 else 0.0
                self.gate_usdc_top_qv[asset] = bid * bid_qty + ask * ask_qty

    def record_gate_trade(self, cat: str, asset: str, notl_usdt: float, is_buy: bool) -> None:
        if notl_usdt <= 0.0:
            return
        acc = self.gate_tr_sec[(cat, asset)]
        acc[0] += notl_usdt
        if is_buy:
            acc[1] += notl_usdt
        acc[2] += 1.0
        if notl_usdt > acc[3]:
            acc[3] = notl_usdt

    def record_okx_trade(self, cat: str, asset: str, notl_usdt: float, is_buy: bool) -> None:
        if notl_usdt <= 0.0:
            return
        acc = self.okx_tr_sec[(cat, asset)]
        acc[0] += notl_usdt
        if is_buy:
            acc[1] += notl_usdt
        acc[2] += 1.0
        if notl_usdt > acc[3]:
            acc[3] = notl_usdt

    def record_okx_liq(self, asset: str, notl_usdt: float, side: str) -> None:
        if notl_usdt <= 0.0:
            return
        acc = self.okx_liq_sec[asset]
        s = side.lower()
        if s == "sell":
            acc[0] += notl_usdt  # long liquidation
        elif s == "buy":
            acc[1] += notl_usdt  # short liquidation
        acc[2] += 1.0

    def update_byb_usdc_fx(self, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            self.byb_usdc_fx = 0.5 * (bid + ask)
            self.byb_usdc_fx_ms = ts_ms if ts_ms else int(time.time() * 1000)

    def update_byb_usdc_bbo(
        self,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_qty: float | None = None,
        ask_qty: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.byb_usdc_mid[asset] = mid
            self.byb_usdc_spread_bps[asset] = (ask - bid) / mid * 10000.0
            self.byb_usdc_upd_ms[asset] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_qty is not None and ask_qty is not None and bid_qty >= 0.0 and ask_qty >= 0.0:
                tot_q = bid_qty + ask_qty
                self.byb_usdc_imb[asset] = ((bid_qty - ask_qty) / tot_q) if tot_q > 0.0 else 0.0
                self.byb_usdc_top_qv[asset] = bid * bid_qty + ask * ask_qty

    def update_byb_inv_bbo(
        self,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_usd: float | None = None,
        ask_usd: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.byb_inv_mid[asset] = mid
            self.byb_inv_spread_bps[asset] = (ask - bid) / mid * 10000.0
            self.byb_inv_upd_ms[asset] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_usd is not None and ask_usd is not None and bid_usd >= 0.0 and ask_usd >= 0.0:
                tot = bid_usd + ask_usd
                self.byb_inv_imb[asset] = ((bid_usd - ask_usd) / tot) if tot > 0.0 else 0.0
                self.byb_inv_top_qv[asset] = tot

    def record_byb_trade(self, cat: str, asset: str, notl_usd: float, side: str) -> None:
        if notl_usd <= 0.0:
            return
        acc = self.byb_tr_sec[(cat, asset)]
        acc[0] += notl_usd
        if side == "Buy":
            acc[1] += notl_usd
        acc[2] += 1.0
        if notl_usd > acc[3]:
            acc[3] = notl_usd

    def record_byb_liq(self, cat: str, asset: str, notl_usd: float, side: str) -> None:
        """
        Bybit V5 `allLiquidation` field `S` is the liquidated position side:
          - S == 'Buy'  -> long position liquidated  -> forced SELL -> acc[1] (`*_liq_sell_qv1s`)
          - S == 'Sell' -> short position liquidated -> forced BUY  -> acc[0] (`*_liq_buy_qv1s`)
        Inverted case-insensitively to match Binance `@forceOrder` & OKX `liquidation-orders`.
        """
        if notl_usd <= 0.0:
            return
        acc = self.byb_liq_sec[(cat, asset)]
        s_up = str(side).strip().upper()
        if s_up == "SELL":
            acc[0] += notl_usd
        elif s_up == "BUY":
            acc[1] += notl_usd
        acc[2] += 1.0

    def update_coinm_bbo(
        self,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_cont: float | None = None,
        ask_cont: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.cm_mid[asset] = mid
            self.cm_spread_bps[asset] = (ask - bid) / mid * 10000.0
            self.cm_upd_ms[asset] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_cont is not None and ask_cont is not None and bid_cont >= 0.0 and ask_cont >= 0.0:
                tot_c = bid_cont + ask_cont
                self.cm_imb[asset] = ((bid_cont - ask_cont) / tot_c) if tot_c > 0.0 else 0.0
                self.cm_top_qv[asset] = tot_c * COINM_USD_PER_CONT[asset]

    def update_bbo(
        self,
        venue: str,
        asset: str,
        bid: float,
        ask: float,
        ts_ms: int | None = None,
        bid_qty: float | None = None,
        ask_qty: float | None = None,
    ) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.mid[(venue, asset)] = mid
            self.spread_bps[(venue, asset)] = (ask - bid) / mid * 10000.0
            self.upd_ms[(venue, asset)] = ts_ms if ts_ms else int(time.time() * 1000)
            if bid_qty is not None and ask_qty is not None and bid_qty >= 0.0 and ask_qty >= 0.0:
                tot_q = bid_qty + ask_qty
                self.imb[(venue, asset)] = ((bid_qty - ask_qty) / tot_q) if tot_q > 0.0 else 0.0
                self.top_qv[(venue, asset)] = bid * bid_qty + ask * ask_qty

    def record_cb_trade(self, venue: str, asset: str, trade_id: int, price: float, last_size: float, side: str) -> None:
        """Record deduplicated Coinbase ticker trade (Coinbase ticker `side` is empirically taker side: 'buy'=taker buy)."""
        if trade_id <= 0 or price <= 0.0 or last_size <= 0.0:
            return
        key = (venue, asset)
        if trade_id <= self.cb_last_tid[key]:
            return
        self.cb_last_tid[key] = trade_id
        notl = price * last_size
        acc = self.cb_agg_sec[key]
        acc[0] += notl
        if side == "buy":
            acc[1] += notl
        acc[2] += 1.0

    def snapshot_sn840(self) -> dict[str, float | int]:
        """
        Lightweight non-destructive in-memory snapshot taken at `(T-1).840s` (160ms before integer second `T`),
        to be attached onto the immediately following `T.001s` row (`ts_sec = T`) without altering main flush timing.
        Eliminates the 160ms sub-second lookahead bias in offline `T.840s` 1s sniper backtests.
        """
        now_ms = int(time.time() * 1000)
        snap: dict[str, float | int] = {"sn840_snap_ms": now_ms}
        for a in self.assets:
            idx_p = self.fut_idx[a]
            mk_p = self.fut_mark[a]
            # Explicitly capture official idx at .840s (float64 via _idx suffix) to eliminate 2.5% flush-delay ambiguity
            snap[f"{a}_sn840_idx"] = idx_p
            snap[f"{a}_sn840_prem"] = (
                (mk_p / idx_p - 1.0) if (np.isfinite(idx_p) and idx_p > 0.0 and np.isfinite(mk_p)) else np.nan
            )
            latest_const_upd = 0
            for v in SN840_VENUES:
                upd = self.upd_ms[(v, a)]
                max_stale = 180000 if v == "cb" else 30000
                if upd > 0 and (now_ms - upd) <= max_stale:
                    snap[f"{a}_{v}_sn840_mid"] = self.mid[(v, a)]
                    if v != "byb_perp" and v != "okx_perp" and upd > latest_const_upd:
                        latest_const_upd = upd
                else:
                    snap[f"{a}_{v}_sn840_mid"] = np.nan
            snap[f"{a}_sn840_bbo_age_ms"] = (now_ms - latest_const_upd) if latest_const_upd > 0 else -1
            # Non-destructive partial-second cross-exchange forced-liquidation totals up to .840s
            # (Binance: [sell, buy, cnt]; Bybit: [buy, sell, cnt]; OKX: [sell, buy, cnt])
            bin_ls, bin_lb, _ = self.liq_sec[a]
            byb_lb, byb_ls, _ = self.byb_liq_sec[("byb", a)]
            okx_ls, okx_lb, _ = self.okx_liq_sec[a]
            snap[f"{a}_sn840_liq_buy_qv1s"] = float(bin_lb + byb_lb + okx_lb)
            snap[f"{a}_sn840_liq_sell_qv1s"] = float(bin_ls + byb_ls + okx_ls)
        return snap

    def _empty_sn840(self) -> dict[str, float | int]:
        snap: dict[str, float | int] = {"sn840_snap_ms": -1}
        for a in self.assets:
            snap[f"{a}_sn840_idx"] = np.nan
            snap[f"{a}_sn840_prem"] = np.nan
            for v in SN840_VENUES:
                snap[f"{a}_{v}_sn840_mid"] = np.nan
            snap[f"{a}_sn840_bbo_age_ms"] = -1
            snap[f"{a}_sn840_liq_buy_qv1s"] = np.nan
            snap[f"{a}_sn840_liq_sell_qv1s"] = np.nan
        return snap

    def snapshot_row(self, sec_ts: int, sn840: dict[str, float | int] | None = None) -> dict:
        now_ms = int(time.time() * 1000)
        usdc_fx = self.fx_mid["usdc"]
        fdusd_fx = self.fx_mid["fdusd"]
        byb_usdc_fx = self.byb_usdc_fx
        gate_usdc_fx = self.gate_usdc_fx
        row: dict[str, float | int] = {
            "ts_sec": sec_ts,
            "usdcusdt_mid": usdc_fx,
            "fdusdusdt_mid": fdusd_fx,
            "byb_usdcusdt_mid": byb_usdc_fx,
            "gate_usdcusdt_mid": gate_usdc_fx,
        }
        row.update(sn840 if sn840 is not None else self._empty_sn840())
        for sym, a in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            idx_p = self.fut_idx[a]
            mk_p = self.fut_mark[a]
            row[f"{a}_idx"] = idx_p
            row[f"{a}_mark"] = mk_p
            row[f"{a}_prem"] = (mk_p / idx_p - 1.0) if (np.isfinite(idx_p) and idx_p > 0 and np.isfinite(mk_p)) else np.nan
            row[f"{a}_fund"] = self.fut_fund[a]
            row[f"{a}_idx_age_ms"] = (now_ms - self.fut_idx_ms[a]) if self.fut_idx_ms[a] > 0 else -1

            # 1-second Futures aggTrade flow (consume & reset)
            qv, tbqv, cnt, lpx, fmax = self.agg_sec[a]
            self.agg_sec[a] = [0.0, 0.0, 0.0, lpx, 0.0]
            row[f"{a}_fut_qv1s"] = qv
            row[f"{a}_fut_flow1s"] = ((2.0 * tbqv - qv) / qv) if qv > 0.0 else 0.0
            row[f"{a}_fut_cnt1s"] = cnt
            row[f"{a}_fut_last"] = lpx if lpx > 0.0 else np.nan
            row[f"{a}_fut_max_qv1s"] = fmax
            row[f"{a}_byb_idx"] = self.byb_idx[a]
            row[f"{a}_byb_mark"] = self.byb_mark[a]
            row[f"{a}_byb_idx_age_ms"] = (now_ms - self.byb_idx_ms[a]) if self.byb_idx_ms[a] > 0 else -1
            row[f"{a}_byb_prem"] = self.byb_perp_prem[a]
            row[f"{a}_byb_oi_qv"] = self.byb_oi_qv[a]
            row[f"{a}_byb_fund"] = self.byb_fund[a]

            # 1-second Futures forceOrder liquidations (consume & reset)
            liq_sell, liq_buy, liq_cnt = self.liq_sec[a]
            self.liq_sec[a] = [0.0, 0.0, 0.0]
            row[f"{a}_liq_sell_qv1s"] = liq_sell
            row[f"{a}_liq_buy_qv1s"] = liq_buy
            row[f"{a}_liq_cnt1s"] = liq_cnt

            # 1-second Binance Spot aggTrade flow (consume & reset)
            sqv, stbq, scnt, slpx, smax = self.spot_agg_sec[a]
            self.spot_agg_sec[a] = [0.0, 0.0, 0.0, slpx, 0.0]
            row[f"{a}_spot_qv1s"] = sqv
            row[f"{a}_spot_flow1s"] = ((2.0 * stbq - sqv) / sqv) if sqv > 0.0 else 0.0
            row[f"{a}_spot_cnt1s"] = scnt
            row[f"{a}_spot_last"] = slpx if slpx > 0.0 else np.nan
            row[f"{a}_spot_max_qv1s"] = smax

            # 1-second Coinbase ticker trade flow (cb_usd & cb)
            for cb_v in ("cb_usd", "cb"):
                cqv, ctbq, ccnt = self.cb_agg_sec[(cb_v, a)]
                self.cb_agg_sec[(cb_v, a)] = [0.0, 0.0, 0.0]
                row[f"{a}_{cb_v}_qv1s"] = cqv
                row[f"{a}_{cb_v}_flow1s"] = ((2.0 * ctbq - cqv) / cqv) if cqv > 0.0 else 0.0
                row[f"{a}_{cb_v}_cnt1s"] = ccnt

            # Ultra-near (±5bp, ±10bp) + 12-level L2 orderbook depth & BBO micro-imbalance/spread
            snap = compute_book_micro_snapshot(self.books[sym])
            if snap:
                row[f"{a}_bbo_imb"] = snap["bbo_imb"]
                row[f"{a}_fut_spread_bps"] = snap["fut_spread_bps"]
                for tag, _ in ALL_DEPTH_BANDS:
                    row[f"{a}_bid{tag}"] = snap[f"dep_bid{tag}"]
                    row[f"{a}_ask{tag}"] = snap[f"dep_ask{tag}"]
                row[f"{a}_book_age_ms"] = now_ms - self.books[sym].last_event_ms
            else:
                row[f"{a}_bbo_imb"] = np.nan
                row[f"{a}_fut_spread_bps"] = np.nan
                for tag, _ in ALL_DEPTH_BANDS:
                    row[f"{a}_bid{tag}"] = np.nan
                    row[f"{a}_ask{tag}"] = np.nan
                row[f"{a}_book_age_ms"] = -1

            # All 11 venues: lossless mid, spread_bps, age_ms, BBO imbalance, top-of-book notional
            spot_mids = []
            for v in self.venues:
                upd = self.upd_ms[(v, a)]
                age_ms = (now_ms - upd) if upd > 0 else -1
                max_stale = 180000 if v == "cb" else 30000
                m_px = self.mid[(v, a)] if upd > 0 else np.nan
                sp_bps = self.spread_bps[(v, a)] if upd > 0 else np.nan
                v_imb = self.imb[(v, a)] if upd > 0 else np.nan
                v_tqv = self.top_qv[(v, a)] if upd > 0 else np.nan
                row[f"{a}_{v}_mid"] = m_px
                row[f"{a}_{v}_spread_bps"] = sp_bps
                row[f"{a}_{v}_age_ms"] = age_ms
                row[f"{a}_{v}_imb"] = v_imb
                row[f"{a}_{v}_top_qv"] = v_tqv
                if v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc") and upd > 0 and age_ms <= max_stale and np.isfinite(m_px):
                    spot_mids.append(m_px)
            # Shadow constituent median (robust outlier-trimmed live spot index!)
            row[f"{a}_n_const_live"] = len(spot_mids)
            row[f"{a}_shadow_med"] = float(np.median(spot_mids)) if spot_mids else np.nan

            # Binance zero-fee MM spot pairs (USDC & FDUSD) converted to USDT equivalent
            for q_tag, fx_val in (("usdc", usdc_fx), ("fdusd", fdusd_fx)):
                q_upd = self.alt_upd_ms[(q_tag, a)]
                q_age = (now_ms - q_upd) if q_upd > 0 else -1
                raw_mid = self.alt_mid[(q_tag, a)] if q_upd > 0 else np.nan
                raw_tqv = self.alt_top_qv[(q_tag, a)] if q_upd > 0 else np.nan
                fx_ok = np.isfinite(fx_val) and fx_val > 0.0
                row[f"{a}_{q_tag}_eq_mid"] = (raw_mid * fx_val) if (fx_ok and np.isfinite(raw_mid)) else np.nan
                row[f"{a}_{q_tag}_spread_bps"] = self.alt_spread_bps[(q_tag, a)] if q_upd > 0 else np.nan
                row[f"{a}_{q_tag}_imb"] = self.alt_imb[(q_tag, a)] if q_upd > 0 else np.nan
                row[f"{a}_{q_tag}_top_qv"] = (raw_tqv * fx_val) if (fx_ok and np.isfinite(raw_tqv)) else np.nan
                row[f"{a}_{q_tag}_age_ms"] = q_age

            # Binance USDC spot 1s aggTrade (converted to USDT equivalent)
            uqv, utbq, ucnt, umax = self.usdc_agg_sec[a]
            self.usdc_agg_sec[a] = [0.0, 0.0, 0.0, 0.0]
            ufx = usdc_fx if (np.isfinite(usdc_fx) and usdc_fx > 0.0) else 1.0
            row[f"{a}_usdc_qv1s"] = uqv * ufx
            row[f"{a}_usdc_flow1s"] = ((2.0 * utbq - uqv) / uqv) if uqv > 0.0 else 0.0
            row[f"{a}_usdc_cnt1s"] = ucnt
            row[f"{a}_usdc_max_qv1s"] = umax * ufx

            # Binance COIN-M (BTCUSD_PERP / ETHUSD_PERP) BBO & liquidations
            cm_upd = self.cm_upd_ms[a]
            row[f"{a}_cm_mid"] = self.cm_mid[a] if cm_upd > 0 else np.nan
            row[f"{a}_cm_spread_bps"] = self.cm_spread_bps[a] if cm_upd > 0 else np.nan
            row[f"{a}_cm_imb"] = self.cm_imb[a] if cm_upd > 0 else np.nan
            row[f"{a}_cm_top_qv"] = self.cm_top_qv[a] if cm_upd > 0 else np.nan
            row[f"{a}_cm_age_ms"] = (now_ms - cm_upd) if cm_upd > 0 else -1
            cm_ls, cm_lb, cm_lc = self.cm_liq_sec[a]
            self.cm_liq_sec[a] = [0.0, 0.0, 0.0]
            row[f"{a}_cm_liq_sell_qv1s"] = cm_ls
            row[f"{a}_cm_liq_buy_qv1s"] = cm_lb
            row[f"{a}_cm_liq_cnt1s"] = cm_lc

            # Bybit V5 publicTrade flows across spot, linear perp, inverse perp, and zero-fee USDC spot
            for cat in ("byb", "byb_perp", "byb_inv"):
                bqv, btbq, bcnt, bmax = self.byb_tr_sec[(cat, a)]
                self.byb_tr_sec[(cat, a)] = [0.0, 0.0, 0.0, 0.0]
                row[f"{a}_{cat}_qv1s"] = bqv
                row[f"{a}_{cat}_flow1s"] = ((2.0 * btbq - bqv) / bqv) if bqv > 0.0 else 0.0
                row[f"{a}_{cat}_cnt1s"] = bcnt
                row[f"{a}_{cat}_max_qv1s"] = bmax

            # Bybit Spot zero-fee USDC pair BBO (converted to USDT eq) & 1s active trade flow
            bu_upd = self.byb_usdc_upd_ms[a]
            bu_fx_ok = np.isfinite(byb_usdc_fx) and byb_usdc_fx > 0.0
            bu_fx_use = byb_usdc_fx if bu_fx_ok else (usdc_fx if (np.isfinite(usdc_fx) and usdc_fx > 0.0) else np.nan)
            bu_raw_mid = self.byb_usdc_mid[a] if bu_upd > 0 else np.nan
            bu_raw_tqv = self.byb_usdc_top_qv[a] if bu_upd > 0 else np.nan
            row[f"{a}_byb_usdc_eq_mid"] = (bu_raw_mid * bu_fx_use) if (np.isfinite(bu_fx_use) and np.isfinite(bu_raw_mid)) else np.nan
            row[f"{a}_byb_usdc_spread_bps"] = self.byb_usdc_spread_bps[a] if bu_upd > 0 else np.nan
            row[f"{a}_byb_usdc_imb"] = self.byb_usdc_imb[a] if bu_upd > 0 else np.nan
            row[f"{a}_byb_usdc_top_qv"] = (bu_raw_tqv * bu_fx_use) if (np.isfinite(bu_fx_use) and np.isfinite(bu_raw_tqv)) else np.nan
            row[f"{a}_byb_usdc_age_ms"] = (now_ms - bu_upd) if bu_upd > 0 else -1
            bu_qv, bu_tbq, bu_cnt, bu_max = self.byb_tr_sec[("byb_usdc", a)]
            self.byb_tr_sec[("byb_usdc", a)] = [0.0, 0.0, 0.0, 0.0]
            bu_tr_fx = bu_fx_use if np.isfinite(bu_fx_use) else 1.0
            row[f"{a}_byb_usdc_qv1s"] = bu_qv * bu_tr_fx
            row[f"{a}_byb_usdc_flow1s"] = ((2.0 * bu_tbq - bu_qv) / bu_qv) if bu_qv > 0.0 else 0.0
            row[f"{a}_byb_usdc_cnt1s"] = bu_cnt
            row[f"{a}_byb_usdc_max_qv1s"] = bu_max * bu_tr_fx

            # Bybit V5 allLiquidation (linear -> byb_liq_*, inverse -> byb_inv_liq_*)
            for cat in ("byb", "byb_inv"):
                lb, ls, lc = self.byb_liq_sec[(cat, a)]
                self.byb_liq_sec[(cat, a)] = [0.0, 0.0, 0.0]
                row[f"{a}_{cat}_liq_buy_qv1s"] = lb
                row[f"{a}_{cat}_liq_sell_qv1s"] = ls
                row[f"{a}_{cat}_liq_cnt1s"] = lc

            # Bybit V5 200-level L2 orderbook depths (rank imbalances + ±1/2/5/10/20bp + 200-level total + span_bps)
            for cat in ("byb", "byb_perp"):
                bsnap = self.byb_books[(cat, a)].compute_depth_snapshot()
                if bsnap:
                    for k in BYB_TOP_RANKS:
                        row[f"{a}_{cat}_top{k}_imb"] = bsnap[f"top{k}_imb"]
                    for tag, _ in BYB_DEPTH_BANDS:
                        row[f"{a}_{cat}_bid{tag}"] = bsnap[f"bid{tag}"]
                        row[f"{a}_{cat}_ask{tag}"] = bsnap[f"ask{tag}"]
                    row[f"{a}_{cat}_ob200_bid_tot"] = bsnap["ob200_bid_tot"]
                    row[f"{a}_{cat}_ob200_ask_tot"] = bsnap["ob200_ask_tot"]
                    row[f"{a}_{cat}_ob_span_bps"] = bsnap["ob_span_bps"]
                else:
                    for k in BYB_TOP_RANKS:
                        row[f"{a}_{cat}_top{k}_imb"] = np.nan
                    for tag, _ in BYB_DEPTH_BANDS:
                        row[f"{a}_{cat}_bid{tag}"] = np.nan
                        row[f"{a}_{cat}_ask{tag}"] = np.nan
                    row[f"{a}_{cat}_ob200_bid_tot"] = np.nan
                    row[f"{a}_{cat}_ob200_ask_tot"] = np.nan
                    row[f"{a}_{cat}_ob_span_bps"] = np.nan

            # Bybit Inverse (BTCUSD / ETHUSD) official index/mark (float64), BBO, prem, OI (USD), funding rate
            bi_upd = self.byb_inv_upd_ms[a]
            row[f"{a}_byb_inv_idx"] = self.byb_inv_idx[a]
            row[f"{a}_byb_inv_mark"] = self.byb_inv_mark[a]
            row[f"{a}_byb_inv_idx_age_ms"] = (now_ms - self.byb_inv_idx_ms[a]) if self.byb_inv_idx_ms[a] > 0 else -1
            row[f"{a}_byb_inv_mid"] = self.byb_inv_mid[a] if bi_upd > 0 else np.nan
            row[f"{a}_byb_inv_spread_bps"] = self.byb_inv_spread_bps[a] if bi_upd > 0 else np.nan
            row[f"{a}_byb_inv_imb"] = self.byb_inv_imb[a] if bi_upd > 0 else np.nan
            row[f"{a}_byb_inv_top_qv"] = self.byb_inv_top_qv[a] if bi_upd > 0 else np.nan
            row[f"{a}_byb_inv_age_ms"] = (now_ms - bi_upd) if bi_upd > 0 else -1
            row[f"{a}_byb_inv_prem"] = self.byb_inv_prem[a]
            row[f"{a}_byb_inv_oi_qv"] = self.byb_inv_oi_qv[a]
            row[f"{a}_byb_inv_fund"] = self.byb_inv_fund[a]

            # Bybit V5 Event Contracts (Bybit Odds 1m/5m/15m Up/Down) live best payout odds & liquidity (USDT)
            ev_upd = self.byb_ev_upd_ms[a]
            row[f"{a}_byb_ev_age_ms"] = (now_ms - ev_upd) if ev_upd > 0 else -1
            for ev_sym, ev_a, ev_tf, ev_sd in BYB_EVENT_SPECS:
                if ev_a != a:
                    continue
                b_o, b_sz = self.byb_ev_books[ev_sym].best_quote()
                row[f"{a}_byb_ev_{ev_tf}_{ev_sd}_odds"] = b_o
                row[f"{a}_byb_ev_{ev_tf}_{ev_sd}_sz"] = b_sz

            # Gate.io official Futures index/mark (float64 for Gate INDEX event contracts!), OI, funding, trades, OBU, USDC
            row[f"{a}_gate_idx"] = self.gate_idx[a]
            row[f"{a}_gate_mark"] = self.gate_mark[a]
            row[f"{a}_gate_idx_age_ms"] = (now_ms - self.gate_idx_ms[a]) if self.gate_idx_ms[a] > 0 else -1
            row[f"{a}_gate_prem"] = self.gate_prem[a]
            row[f"{a}_gate_oi_qv"] = self.gate_oi_qv[a]
            row[f"{a}_gate_fund"] = self.gate_fund[a]
            row[f"{a}_gate_fund_ind"] = self.gate_fund_ind[a]

            for gcat in ("gate_spot", "gate_perp"):
                gqv, gtbq, gcnt, gmax = self.gate_tr_sec[(gcat, a)]
                self.gate_tr_sec[(gcat, a)] = [0.0, 0.0, 0.0, 0.0]
                row[f"{a}_{gcat}_qv1s"] = gqv
                row[f"{a}_{gcat}_flow1s"] = ((2.0 * gtbq - gqv) / gqv) if gqv > 0.0 else 0.0
                row[f"{a}_{gcat}_cnt1s"] = gcnt
                row[f"{a}_{gcat}_max_qv1s"] = gmax

            gf_snap = self.gate_fut_books[a].compute_depth_snapshot(ranks=BYB_TOP_RANKS)
            if gf_snap:
                for k in BYB_TOP_RANKS:
                    row[f"{a}_gate_perp_top{k}_imb"] = gf_snap[f"top{k}_imb"]
                for tag, _ in BYB_DEPTH_BANDS:
                    row[f"{a}_gate_perp_bid{tag}"] = gf_snap[f"bid{tag}"]
                    row[f"{a}_gate_perp_ask{tag}"] = gf_snap[f"ask{tag}"]
                row[f"{a}_gate_perp_ob_bid_tot"] = gf_snap["ob_bid_tot"]
                row[f"{a}_gate_perp_ob_ask_tot"] = gf_snap["ob_ask_tot"]
                row[f"{a}_gate_perp_ob_span_bps"] = gf_snap["ob_span_bps"]
            else:
                for k in BYB_TOP_RANKS:
                    row[f"{a}_gate_perp_top{k}_imb"] = np.nan
                for tag, _ in BYB_DEPTH_BANDS:
                    row[f"{a}_gate_perp_bid{tag}"] = np.nan
                    row[f"{a}_gate_perp_ask{tag}"] = np.nan
                row[f"{a}_gate_perp_ob_bid_tot"] = np.nan
                row[f"{a}_gate_perp_ob_ask_tot"] = np.nan
                row[f"{a}_gate_perp_ob_span_bps"] = np.nan

            gs_snap = self.gate_spot_books[a].compute_depth_snapshot(ranks=GATE_SPOT_TOP_RANKS)
            if gs_snap:
                for k in GATE_SPOT_TOP_RANKS:
                    row[f"{a}_gate_spot_top{k}_imb"] = gs_snap[f"top{k}_imb"]
                for tag, _ in BYB_DEPTH_BANDS:
                    row[f"{a}_gate_spot_bid{tag}"] = gs_snap[f"bid{tag}"]
                    row[f"{a}_gate_spot_ask{tag}"] = gs_snap[f"ask{tag}"]
                row[f"{a}_gate_spot_ob_bid_tot"] = gs_snap["ob_bid_tot"]
                row[f"{a}_gate_spot_ob_ask_tot"] = gs_snap["ob_ask_tot"]
                row[f"{a}_gate_spot_ob_span_bps"] = gs_snap["ob_span_bps"]
            else:
                for k in GATE_SPOT_TOP_RANKS:
                    row[f"{a}_gate_spot_top{k}_imb"] = np.nan
                for tag, _ in BYB_DEPTH_BANDS:
                    row[f"{a}_gate_spot_bid{tag}"] = np.nan
                    row[f"{a}_gate_spot_ask{tag}"] = np.nan
                row[f"{a}_gate_spot_ob_bid_tot"] = np.nan
                row[f"{a}_gate_spot_ob_ask_tot"] = np.nan
                row[f"{a}_gate_spot_ob_span_bps"] = np.nan

            gu_upd = self.gate_usdc_upd_ms[a]
            gu_fx_use = gate_usdc_fx if (np.isfinite(gate_usdc_fx) and gate_usdc_fx > 0.0) else (usdc_fx if (np.isfinite(usdc_fx) and usdc_fx > 0.0) else np.nan)
            gu_raw_mid = self.gate_usdc_mid[a] if gu_upd > 0 else np.nan
            gu_raw_tqv = self.gate_usdc_top_qv[a] if gu_upd > 0 else np.nan
            row[f"{a}_gate_usdc_eq_mid"] = (gu_raw_mid * gu_fx_use) if (np.isfinite(gu_fx_use) and np.isfinite(gu_raw_mid)) else np.nan
            row[f"{a}_gate_usdc_spread_bps"] = self.gate_usdc_spread_bps[a] if gu_upd > 0 else np.nan
            row[f"{a}_gate_usdc_imb"] = self.gate_usdc_imb[a] if gu_upd > 0 else np.nan
            row[f"{a}_gate_usdc_top_qv"] = (gu_raw_tqv * gu_fx_use) if (np.isfinite(gu_fx_use) and np.isfinite(gu_raw_tqv)) else np.nan
            row[f"{a}_gate_usdc_age_ms"] = (now_ms - gu_upd) if gu_upd > 0 else -1

            # OKX official index (float64), SWAP OI (USD float64), spot & swap trades, SWAP liquidations
            row[f"{a}_okx_idx"] = self.okx_idx[a]
            row[f"{a}_okx_idx_age_ms"] = (now_ms - self.okx_idx_ms[a]) if self.okx_idx_ms[a] > 0 else -1
            row[f"{a}_okx_oi_qv"] = self.okx_oi_qv[a]
            for ocat in ("okx", "okx_perp"):
                oqv, otbq, ocnt, omax = self.okx_tr_sec[(ocat, a)]
                self.okx_tr_sec[(ocat, a)] = [0.0, 0.0, 0.0, 0.0]
                row[f"{a}_{ocat}_qv1s"] = oqv
                row[f"{a}_{ocat}_flow1s"] = ((2.0 * otbq - oqv) / oqv) if oqv > 0.0 else 0.0
                row[f"{a}_{ocat}_cnt1s"] = ocnt
                row[f"{a}_{ocat}_max_qv1s"] = omax
            ols, olb, olc = self.okx_liq_sec[a]
            self.okx_liq_sec[a] = [0.0, 0.0, 0.0]
            row[f"{a}_okx_liq_sell_qv1s"] = ols
            row[f"{a}_okx_liq_buy_qv1s"] = olb
            row[f"{a}_okx_liq_cnt1s"] = olc
        return row


async def _resync_binance_book(session: aiohttp.ClientSession, state: Shadow1sState, sym: str, proxy: str | None) -> None:
    try:
        async with session.get(f"https://fapi.binance.com/fapi/v1/depth?symbol={sym}&limit=1000", proxy=proxy, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                state.books[sym].load_snapshot(await r.json())
    except Exception:
        pass


async def ws_binance_futures_market(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Binance Futures /market/stream: `@markPrice@1s` + `@aggTrade` + `@forceOrder` (liquidations)."""
    streams = (
        "btcusdt@markPrice@1s/ethusdt@markPrice@1s/"
        "btcusdt@aggTrade/ethusdt@aggTrade/"
        "btcusdt@forceOrder/ethusdt@forceOrder"
    )
    url = f"wss://fstream.binance.com/market/stream?streams={streams}"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    data = json.loads(msg.data)
                    data = data.get("data", data)
                    ev = data.get("e")
                    if ev == "forceOrder":
                        o = data.get("o") or {}
                        sym = str(o.get("s", "")).upper()
                        a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                        if not a:
                            continue
                        px = float(o.get("ap") or 0.0) or float(o.get("p") or 0.0)
                        qty = float(o.get("z") or 0.0) or float(o.get("l") or 0.0) or float(o.get("q") or 0.0)
                        notl = px * qty
                        side = str(o.get("S", "")).upper()
                        lacc = state.liq_sec[a]
                        if side == "SELL":
                            lacc[0] += notl
                        elif side == "BUY":
                            lacc[1] += notl
                        lacc[2] += 1.0
                        continue
                    sym = str(data.get("s", "")).upper()
                    a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                    if not a:
                        continue
                    if ev == "markPriceUpdate":
                        state.fut_idx[a] = float(data.get("i", "nan"))
                        state.fut_mark[a] = float(data.get("p", "nan"))
                        state.fut_fund[a] = float(data.get("r", "nan"))
                        state.fut_idx_ms[a] = int(data.get("E", int(time.time() * 1000)))
                    elif ev == "aggTrade":
                        px = float(data.get("p", 0.0))
                        qty = float(data.get("q", 0.0))
                        notl = px * qty
                        acc = state.agg_sec[a]
                        acc[0] += notl
                        if not bool(data.get("m", False)):
                            acc[1] += notl
                        acc[2] += 1.0
                        acc[3] = px
                        if notl > acc[4]:
                            acc[4] = notl
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_fut_mkt] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_binance_futures_depth(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Binance Futures /public/stream: `@depth@100ms` synchronized local L2 orderbook (`pu` verified)."""
    streams = "btcusdt@depth@100ms/ethusdt@depth@100ms"
    url = f"wss://fstream.binance.com/public/stream?streams={streams}"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                await asyncio.gather(*(_resync_binance_book(session, state, s, proxy) for s in SYMBOLS))
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    data = json.loads(msg.data)
                    data = data.get("data", data)
                    if data.get("e") == "depthUpdate":
                        sym = str(data.get("s", "")).upper()
                        book = state.books.get(sym)
                        if book is not None and not book.apply_diff(data) and book.resync_needed:
                            book.resync_needed = False
                            asyncio.create_task(_resync_binance_book(session, state, sym, proxy))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_fut_dep] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def _seed_binance_fx(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Seed USDCUSDT & FDUSDUSDT FX pegs immediately on startup so eq_mid is non-NaN from second 1."""
    url = 'https://api.binance.com/api/v3/ticker/bookTicker?symbols=["USDCUSDT","FDUSDUSDT"]'
    try:
        async with session.get(url, proxy=proxy, timeout=aiohttp.ClientTimeout(total=6)) as r:
            if r.status == 200:
                rows = await r.json()
                for d in rows if isinstance(rows, list) else []:
                    s = str(d.get("symbol", "")).upper()
                    if s == "USDCUSDT":
                        state.update_fx("usdc", float(d["bidPrice"]), float(d["askPrice"]))
                    elif s == "FDUSDUSDT":
                        state.update_fx("fdusd", float(d["bidPrice"]), float(d["askPrice"]))
    except Exception:
        pass


async def ws_binance_spot(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Binance Spot combined stream: USDT/USDC/FDUSD BBO + FX pegs + USDT/USDC aggTrade."""
    streams = (
        "btcusdt@bookTicker/ethusdt@bookTicker/"
        "btcusdt@aggTrade/ethusdt@aggTrade/"
        "btcusdc@bookTicker/ethusdc@bookTicker/"
        "btcfdusd@bookTicker/ethfdusd@bookTicker/"
        "usdcusdt@bookTicker/fdusdusdt@bookTicker/"
        "btcusdc@aggTrade/ethusdc@aggTrade"
    )
    url = f"wss://stream.binance.com:9443/stream?streams={streams}"
    attempt = 0
    while True:
        try:
            await _seed_binance_fx(session, state, proxy)
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    raw = json.loads(msg.data)
                    st_name = str(raw.get("stream", ""))
                    d = raw.get("data", raw)
                    sym = str(d.get("s", "")).upper()
                    if sym == "USDCUSDT":
                        if "b" in d and "a" in d:
                            state.update_fx("usdc", float(d["b"]), float(d["a"]))
                        continue
                    if sym == "FDUSDUSDT":
                        if "b" in d and "a" in d:
                            state.update_fx("fdusd", float(d["b"]), float(d["a"]))
                        continue
                    a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                    if not a:
                        continue
                    is_agg = (d.get("e") == "aggTrade") or ("@aggTrade" in st_name)
                    if sym.endswith("USDT"):
                        if is_agg:
                            px = float(d.get("p", 0.0))
                            qty = float(d.get("q", 0.0))
                            notl = px * qty
                            sacc = state.spot_agg_sec[a]
                            sacc[0] += notl
                            if not bool(d.get("m", False)):
                                sacc[1] += notl
                            sacc[2] += 1.0
                            sacc[3] = px
                            if notl > sacc[4]:
                                sacc[4] = notl
                        elif "b" in d and "a" in d:
                            bq = float(d["B"]) if d.get("B") is not None else None
                            aq = float(d["A"]) if d.get("A") is not None else None
                            state.update_bbo("bin", a, float(d["b"]), float(d["a"]), bid_qty=bq, ask_qty=aq)
                    elif sym.endswith("USDC"):
                        if is_agg:
                            px = float(d.get("p", 0.0))
                            qty = float(d.get("q", 0.0))
                            notl = px * qty
                            uacc = state.usdc_agg_sec[a]
                            uacc[0] += notl
                            if not bool(d.get("m", False)):
                                uacc[1] += notl
                            uacc[2] += 1.0
                            if notl > uacc[3]:
                                uacc[3] = notl
                        elif "b" in d and "a" in d:
                            bq = float(d["B"]) if d.get("B") is not None else None
                            aq = float(d["A"]) if d.get("A") is not None else None
                            state.update_alt_spot_bbo("usdc", a, float(d["b"]), float(d["a"]), bid_qty=bq, ask_qty=aq)
                    elif sym.endswith("FDUSD"):
                        if "b" in d and "a" in d:
                            bq = float(d["B"]) if d.get("B") is not None else None
                            aq = float(d["A"]) if d.get("A") is not None else None
                            state.update_alt_spot_bbo("fdusd", a, float(d["b"]), float(d["a"]), bid_qty=bq, ask_qty=aq)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_spot] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_binance_coinm(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Binance COIN-M (dstream): `btcusd_perp`/`ethusd_perp` `@bookTicker` & `@forceOrder` liquidations."""
    streams = (
        "btcusd_perp@bookTicker/ethusd_perp@bookTicker/"
        "btcusd_perp@forceOrder/ethusd_perp@forceOrder"
    )
    url = f"wss://dstream.binance.com/stream?streams={streams}"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    raw = json.loads(msg.data)
                    d = raw.get("data", raw)
                    ev = d.get("e")
                    if ev == "forceOrder":
                        o = d.get("o") or {}
                        sym = str(o.get("s", "")).upper()
                        a = "eth" if sym.startswith("ETHUSD") else ("btc" if sym.startswith("BTCUSD") else "")
                        if not a:
                            continue
                        qty_c = float(o.get("z") or 0.0) or float(o.get("l") or 0.0) or float(o.get("q") or 0.0)
                        notl_usd = qty_c * COINM_USD_PER_CONT[a]
                        side = str(o.get("S", "")).upper()
                        cacc = state.cm_liq_sec[a]
                        if side == "SELL":
                            cacc[0] += notl_usd
                        elif side == "BUY":
                            cacc[1] += notl_usd
                        cacc[2] += 1.0
                    elif ev == "bookTicker" or ("b" in d and "a" in d):
                        sym = str(d.get("s", "")).upper()
                        a = "eth" if sym.startswith("ETHUSD") else ("btc" if sym.startswith("BTCUSD") else "")
                        if not a:
                            continue
                        bc = float(d["B"]) if d.get("B") is not None else None
                        ac = float(d["A"]) if d.get("A") is not None else None
                        ts_ms = int(d.get("E") or d.get("T") or int(time.time() * 1000))
                        state.update_coinm_bbo(a, float(d["b"]), float(d["a"]), ts_ms=ts_ms, bid_cont=bc, ask_cont=ac)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_coinm] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def _seed_bybit_usdc_fx(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Seed Bybit Spot USDCUSDT FX peg on startup so byb_usdc_eq_mid is non-NaN from second 1."""
    url = "https://api.bybit.com/v5/market/tickers?category=spot&symbol=USDCUSDT"
    try:
        async with session.get(url, proxy=proxy, timeout=aiohttp.ClientTimeout(total=6)) as r:
            if r.status == 200:
                js = await r.json()
                lst = ((js.get("result") or {}).get("list")) or []
                if lst and isinstance(lst[0], dict):
                    bb = float(lst[0].get("bid1Price") or 0.0)
                    ba = float(lst[0].get("ask1Price") or 0.0)
                    if bb > 0.0 and ba > 0.0:
                        state.update_byb_usdc_fx(bb, ba)
    except Exception:
        pass


async def ws_bybit(session: aiohttp.ClientSession, state: Shadow1sState, category: str, proxy: str | None) -> None:
    """
    Bybit V5 public WebSocket across all 3 categories:
      - spot    : orderbook.200 + publicTrade (BTCUSDT/ETHUSDT) + orderbook.50 (BTCUSDC/ETHUSDC/USDCUSDT) + publicTrade (BTCUSDC/ETHUSDC)
      - linear  : tickers (indexPrice/markPrice float64) + orderbook.200 + publicTrade + allLiquidation (BTCUSDT/ETHUSDT)
      - inverse : tickers (indexPrice/markPrice float64) + publicTrade + allLiquidation (BTCUSD/ETHUSD, $1/contract)
    """
    url = f"wss://stream.bybit.com/v5/public/{category}"
    if category == "spot":
        venue = "byb"
        args = [
            "orderbook.200.BTCUSDT", "orderbook.200.ETHUSDT",
            "publicTrade.BTCUSDT", "publicTrade.ETHUSDT",
            "orderbook.50.BTCUSDC", "orderbook.50.ETHUSDC", "orderbook.50.USDCUSDT",
            "publicTrade.BTCUSDC", "publicTrade.ETHUSDC",
        ]
    elif category == "linear":
        venue = "byb_perp"
        args = [
            "tickers.BTCUSDT", "tickers.ETHUSDT",
            "orderbook.200.BTCUSDT", "orderbook.200.ETHUSDT",
            "publicTrade.BTCUSDT", "publicTrade.ETHUSDT",
            "allLiquidation.BTCUSDT", "allLiquidation.ETHUSDT",
        ]
    else:  # inverse
        venue = "byb_inv"
        args = [
            "tickers.BTCUSD", "tickers.ETHUSD",
            "publicTrade.BTCUSD", "publicTrade.ETHUSD",
            "allLiquidation.BTCUSD", "allLiquidation.ETHUSD",
        ]
    cache: dict[str, dict[str, float]] = {"btc": {}, "eth": {}}
    attempt = 0
    while True:
        try:
            if category == "spot":
                await _seed_bybit_usdc_fx(session, state, proxy)
                for a in ("btc", "eth"):
                    state.byb_books[("byb", a)].reset()
                for k in ("btc", "eth", "usdcusdt"):
                    state.byb_usdc_books[k].reset()
            elif category == "linear":
                for a in ("btc", "eth"):
                    state.byb_books[("byb_perp", a)].reset()
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({"op": "subscribe", "args": args})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    topic = str(js.get("topic", ""))
                    d = js.get("data")
                    if not d or not topic:
                        continue
                    ts_ms = int(js.get("ts") or int(time.time() * 1000))
                    msg_type = str(js.get("type", ""))

                    # Handle Bybit Spot zero-fee USDC / USDCUSDT channels first
                    if category == "spot" and topic.endswith("USDCUSDT"):
                        if topic.startswith("orderbook."):
                            bbo = state.byb_usdc_books["usdcusdt"].apply(msg_type, d, ts_ms)
                            if bbo is not None:
                                state.update_byb_usdc_fx(bbo[0], bbo[1], ts_ms)
                        continue
                    if category == "spot" and (topic.endswith("BTCUSDC") or topic.endswith("ETHUSDC")):
                        a_u = "eth" if topic.endswith("ETHUSDC") else "btc"
                        if topic.startswith("orderbook."):
                            bbo = state.byb_usdc_books[a_u].apply(msg_type, d, ts_ms)
                            if bbo is not None:
                                bb, ba, bq, aq = bbo
                                state.update_byb_usdc_bbo(a_u, bb, ba, ts_ms, bq, aq)
                        elif topic.startswith("publicTrade."):
                            items = d if isinstance(d, list) else [d]
                            for tr in items:
                                if not isinstance(tr, dict) or bool(tr.get("BT", False)):
                                    continue
                                side = str(tr.get("S", ""))
                                notl_usdc = float(tr.get("p") or 0.0) * float(tr.get("v") or 0.0)
                                state.record_byb_trade("byb_usdc", a_u, notl_usdc, side)
                        continue

                    a = "eth" if ("ETHUSDT" in topic or "ETHUSD" in topic) else ("btc" if ("BTCUSDT" in topic or "BTCUSD" in topic) else "")
                    if not a:
                        continue

                    if topic.startswith("orderbook.200.") and category in ("spot", "linear"):
                        bbo = state.byb_books[(venue, a)].apply(msg_type, d, ts_ms)
                        if bbo is not None:
                            bb, ba, bq, aq = bbo
                            state.update_bbo(venue, a, bb, ba, ts_ms, bq, aq)
                    elif topic.startswith("publicTrade."):
                        items = d if isinstance(d, list) else [d]
                        for tr in items:
                            if not isinstance(tr, dict) or bool(tr.get("BT", False)):
                                continue
                            side = str(tr.get("S", ""))
                            v_val = float(tr.get("v") or 0.0)
                            if category == "inverse":
                                notl = v_val  # Bybit inverse: 1 contract = $1 USD
                            else:
                                notl = float(tr.get("p") or 0.0) * v_val
                            state.record_byb_trade(venue, a, notl, side)
                    elif topic.startswith("allLiquidation."):
                        items = d if isinstance(d, list) else [d]
                        liq_cat = "byb_inv" if category == "inverse" else "byb"
                        for liq in items:
                            if not isinstance(liq, dict):
                                continue
                            side = str(liq.get("S", ""))
                            v_val = float(liq.get("v") or 0.0)
                            if category == "inverse":
                                notl = v_val  # Bybit inverse: $1 USD per contract
                            else:
                                notl = float(liq.get("p") or 0.0) * v_val
                            state.record_byb_liq(liq_cat, a, notl, side)
                    elif topic.startswith("tickers."):
                        if category == "linear":
                            has_ix = "indexPrice" in d and d["indexPrice"] not in (None, "")
                            has_mk = "markPrice" in d and d["markPrice"] not in (None, "")
                            for k_src, k_dst in (
                                ("bid1Price", "b"),
                                ("bid1Size", "bq"),
                                ("ask1Price", "a"),
                                ("ask1Size", "aq"),
                                ("markPrice", "mk"),
                                ("indexPrice", "ix"),
                                ("openInterestValue", "oi_qv"),
                                ("fundingRate", "fund"),
                            ):
                                if k_src in d and d[k_src] not in (None, ""):
                                    cache[a][k_dst] = float(d[k_src])
                            if has_ix:
                                state.byb_idx[a] = cache[a]["ix"]
                                state.byb_idx_ms[a] = ts_ms
                            if has_mk:
                                state.byb_mark[a] = cache[a]["mk"]
                            # Prefer orderbook.200 BBO once ready; fallback to tickers BBO during warmup
                            if not state.byb_books[("byb_perp", a)].ready and "b" in cache[a] and "a" in cache[a]:
                                state.update_bbo(venue, a, cache[a]["b"], cache[a]["a"], ts_ms, cache[a].get("bq"), cache[a].get("aq"))
                            if "mk" in cache[a] and "ix" in cache[a] and cache[a]["ix"] > 0:
                                state.byb_perp_prem[a] = cache[a]["mk"] / cache[a]["ix"] - 1.0
                            if "oi_qv" in cache[a]:
                                state.byb_oi_qv[a] = cache[a]["oi_qv"]
                            if "fund" in cache[a]:
                                state.byb_fund[a] = cache[a]["fund"]
                        elif category == "inverse":
                            has_ix = "indexPrice" in d and d["indexPrice"] not in (None, "")
                            has_mk = "markPrice" in d and d["markPrice"] not in (None, "")
                            for k_src, k_dst in (
                                ("bid1Price", "b"),
                                ("bid1Size", "bq"),
                                ("ask1Price", "a"),
                                ("ask1Size", "aq"),
                                ("markPrice", "mk"),
                                ("indexPrice", "ix"),
                                ("openInterest", "oi_usd"),
                                ("openInterestValue", "oi_coin"),
                                ("fundingRate", "fund"),
                            ):
                                if k_src in d and d[k_src] not in (None, ""):
                                    cache[a][k_dst] = float(d[k_src])
                            if has_ix:
                                state.byb_inv_idx[a] = cache[a]["ix"]
                                state.byb_inv_idx_ms[a] = ts_ms
                            if has_mk:
                                state.byb_inv_mark[a] = cache[a]["mk"]
                            if "b" in cache[a] and "a" in cache[a]:
                                state.update_byb_inv_bbo(a, cache[a]["b"], cache[a]["a"], ts_ms, cache[a].get("bq"), cache[a].get("aq"))
                            if "mk" in cache[a] and "ix" in cache[a] and cache[a]["ix"] > 0:
                                state.byb_inv_prem[a] = cache[a]["mk"] / cache[a]["ix"] - 1.0
                            # Store inverse OI in true USD notional (openInterest = USD contracts for both BTCUSD & ETHUSD)
                            if "oi_usd" in cache[a]:
                                state.byb_inv_oi_qv[a] = cache[a]["oi_usd"]
                            elif "oi_coin" in cache[a] and "mk" in cache[a]:
                                state.byb_inv_oi_qv[a] = cache[a]["oi_coin"] * cache[a]["mk"]
                            if "fund" in cache[a]:
                                state.byb_inv_fund[a] = cache[a]["fund"]
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bybit_{category}] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bybit_event(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Bybit V5 Event Contracts public WS (`orderbook.25.{sym}` for all 12 BTC/ETH 1m/5m/15m Up_Down contracts)."""
    url = "wss://stream.bybit.com/v5/public/event"
    sym_to_asset = {sym: a for sym, a, _, _ in BYB_EVENT_SPECS}
    topics = [f"orderbook.25.{sym}" for sym, _, _, _ in BYB_EVENT_SPECS]
    attempt = 0
    while True:
        try:
            for bk in state.byb_ev_books.values():
                bk.reset()
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                for i in range(0, len(topics), 10):
                    await ws.send_json({"op": "subscribe", "args": topics[i : i + 10]})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    topic = str(js.get("topic", ""))
                    if not topic.startswith("orderbook.25."):
                        continue
                    d = js.get("data")
                    if not isinstance(d, dict):
                        continue
                    sym = str(d.get("s") or topic[len("orderbook.25."):]).upper()
                    bk = state.byb_ev_books.get(sym)
                    if bk is None:
                        continue
                    ts_ms = int(js.get("ts") or int(time.time() * 1000))
                    bk.apply(str(js.get("type", "")), d, ts_ms)
                    a = sym_to_asset.get(sym)
                    if a:
                        state.byb_ev_upd_ms[a] = int(time.time() * 1000)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bybit_event] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_kraken(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Kraken v2 public ticker WebSocket (BTC/USD, BTC/USDT, ETH/USD, ETH/USDT) — Bybit & western index constituent."""
    url = "wss://ws.kraken.com/v2"
    sub = {
        "method": "subscribe",
        "params": {
            "channel": "ticker",
            "symbol": ["BTC/USD", "BTC/USDT", "ETH/USD", "ETH/USDT"],
            "snapshot": True,
        },
    }
    sym_map = {
        "BTC/USD": ("krk_usd", "btc"),
        "BTC/USDT": ("krk_usdt", "btc"),
        "ETH/USD": ("krk_usd", "eth"),
        "ETH/USDT": ("krk_usdt", "eth"),
    }
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("channel") != "ticker":
                        continue
                    rows = js.get("data") or []
                    now_ms = int(time.time() * 1000)
                    for item in rows:
                        if not isinstance(item, dict):
                            continue
                        pair = sym_map.get(str(item.get("symbol", "")).upper())
                        if pair is None:
                            continue
                        bb = item.get("bid")
                        ba = item.get("ask")
                        if bb is None or ba is None:
                            continue
                        bq = float(item["bid_qty"]) if item.get("bid_qty") not in (None, "") else None
                        aq = float(item["ask_qty"]) if item.get("ask_qty") not in (None, "") else None
                        state.update_bbo(pair[0], pair[1], float(bb), float(ba), now_ms, bq, aq)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS kraken] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_okx(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """OKX v5 public WS: BBO + official index-tickers (float64) + spot/swap trades + SWAP OI + SWAP liquidations."""
    url = "wss://ws.okx.com:8443/ws/v5/public"
    sub = {
        "op": "subscribe",
        "args": [
            {"channel": "bbo-tbt", "instId": "BTC-USDT"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT"},
            {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT-SWAP"},
            {"channel": "index-tickers", "instId": "BTC-USDT"},
            {"channel": "index-tickers", "instId": "ETH-USDT"},
            {"channel": "trades", "instId": "BTC-USDT"},
            {"channel": "trades", "instId": "ETH-USDT"},
            {"channel": "trades", "instId": "BTC-USDT-SWAP"},
            {"channel": "trades", "instId": "ETH-USDT-SWAP"},
            {"channel": "open-interest", "instId": "BTC-USDT-SWAP"},
            {"channel": "open-interest", "instId": "ETH-USDT-SWAP"},
            {"channel": "liquidation-orders", "instType": "SWAP"},
        ],
    }
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    ch = str(arg.get("channel", ""))
                    rows = js.get("data") or []
                    if not ch or not rows:
                        continue
                    if ch == "liquidation-orders":
                        for row in rows:
                            inst_r = str(row.get("instId", "")).upper()
                            if inst_r not in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
                                continue
                            a_l = "eth" if inst_r.startswith("ETH") else "btc"
                            mult = OKX_SWAP_CTVAL[a_l]
                            details = row.get("details")
                            items = details if isinstance(details, list) else [row]
                            for det in items:
                                if not isinstance(det, dict):
                                    continue
                                px = float(det.get("bkPx") or det.get("px") or 0.0)
                                sz = float(det.get("sz") or 0.0)
                                side = str(det.get("side") or "")
                                if px > 0.0 and sz > 0.0:
                                    state.record_okx_liq(a_l, px * sz * mult, side)
                        continue
                    inst = str(arg.get("instId", "")).upper()
                    if not inst:
                        continue
                    a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                    if not a:
                        continue
                    if ch == "bbo-tbt":
                        venue = "okx_perp" if inst.endswith("-SWAP") else "okx"
                        d0 = rows[0]
                        bs = d0.get("bids") or []
                        asks = d0.get("asks") or []
                        if bs and asks:
                            mult = OKX_SWAP_CTVAL[a] if venue == "okx_perp" else 1.0
                            bq = float(bs[0][1]) * mult if len(bs[0]) > 1 else None
                            aq = float(asks[0][1]) * mult if len(asks[0]) > 1 else None
                            state.update_bbo(venue, a, float(bs[0][0]), float(asks[0][0]), int(d0.get("ts") or time.time() * 1000), bq, aq)
                    elif ch == "index-tickers":
                        d0 = rows[0]
                        ix = d0.get("idxPx")
                        if ix not in (None, ""):
                            state.okx_idx[a] = float(ix)
                            state.okx_idx_ms[a] = int(d0.get("ts") or time.time() * 1000)
                    elif ch == "open-interest":
                        d0 = rows[0]
                        oi_usd = d0.get("oiUsd")
                        if oi_usd not in (None, ""):
                            state.okx_oi_qv[a] = float(oi_usd)
                    elif ch == "trades":
                        cat = "okx_perp" if inst.endswith("-SWAP") else "okx"
                        mult = OKX_SWAP_CTVAL[a] if cat == "okx_perp" else 1.0
                        for tr in rows:
                            if not isinstance(tr, dict):
                                continue
                            px = float(tr.get("px") or 0.0)
                            sz = float(tr.get("sz") or 0.0)
                            if px > 0.0 and sz > 0.0:
                                state.record_okx_trade(cat, a, px * sz * mult, str(tr.get("side", "")).lower() == "buy")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS okx] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_coinbase(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    url = "wss://ws-feed.exchange.coinbase.com"
    sub = {"type": "subscribe", "product_ids": ["BTC-USDT", "ETH-USDT", "BTC-USD", "ETH-USD"], "channels": ["ticker"]}
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("type") != "ticker":
                        continue
                    pid = str(js.get("product_id", ""))
                    a = "eth" if pid.startswith("ETH") else ("btc" if pid.startswith("BTC") else "")
                    venue = "cb" if pid.endswith("-USDT") else ("cb_usd" if pid.endswith("-USD") else "")
                    bb, ba = js.get("best_bid"), js.get("best_ask")
                    if a and venue and bb and ba:
                        bq = float(js["best_bid_size"]) if js.get("best_bid_size") not in (None, "") else None
                        aq = float(js["best_ask_size"]) if js.get("best_ask_size") not in (None, "") else None
                        state.update_bbo(venue, a, float(bb), float(ba), bid_qty=bq, ask_qty=aq)
                    if a and venue and js.get("trade_id") and js.get("last_size") and js.get("price"):
                        state.record_cb_trade(
                            venue, a,
                            int(js["trade_id"]),
                            float(js["price"]),
                            float(js["last_size"]),
                            str(js.get("side") or "").lower(),
                        )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS coinbase] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def _seed_gate_usdc_fx(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Seed Gate Spot USDC_USDT FX peg on startup so gate_usdc_eq_mid is non-NaN from second 1."""
    url = "https://api.gateio.ws/api/v4/spot/tickers?currency_pair=USDC_USDT"
    try:
        async with session.get(url, proxy=proxy, timeout=aiohttp.ClientTimeout(total=6)) as r:
            if r.status == 200:
                arr = await r.json()
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    bb = float(arr[0].get("highest_bid") or 0.0)
                    ba = float(arr[0].get("lowest_ask") or 0.0)
                    if bb > 0.0 and ba > 0.0:
                        state.update_gate_usdc_fx(bb, ba)
    except Exception:
        pass


async def ws_gateio(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Gate.io Spot v4 WS: USDT/USDC BBO + spot.trades + 50-level spot.obu."""
    url = "wss://api.gateio.ws/ws/v4/"
    attempt = 0
    while True:
        try:
            await _seed_gate_usdc_fx(session, state, proxy)
            for a in ("btc", "eth"):
                state.gate_spot_books[a].reset()
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                now_s = int(time.time())
                await ws.send_json({
                    "time": now_s,
                    "channel": "spot.book_ticker",
                    "event": "subscribe",
                    "payload": ["BTC_USDT", "ETH_USDT", "BTC_USDC", "ETH_USDC", "USDC_USDT"],
                })
                await ws.send_json({
                    "time": now_s,
                    "channel": "spot.trades",
                    "event": "subscribe",
                    "payload": ["BTC_USDT", "ETH_USDT"],
                })
                await ws.send_json({
                    "time": now_s,
                    "channel": "spot.obu",
                    "event": "subscribe",
                    "payload": ["ob.BTC_USDT.50", "ob.ETH_USDT.50"],
                })
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("event") != "update":
                        continue
                    ch = str(js.get("channel", ""))
                    res = js.get("result")
                    if not res:
                        continue
                    if ch == "spot.book_ticker" and isinstance(res, dict):
                        pair = str(res.get("s", "")).upper()
                        bb, ba = res.get("b"), res.get("a")
                        if not bb or not ba:
                            continue
                        ts_ms = int(res.get("t") or time.time() * 1000)
                        if pair == "USDC_USDT":
                            state.update_gate_usdc_fx(float(bb), float(ba), ts_ms)
                            continue
                        a = "eth" if pair.startswith("ETH_") else ("btc" if pair.startswith("BTC_") else "")
                        if not a:
                            continue
                        bq = float(res["B"]) if res.get("B") not in (None, "") else None
                        aq = float(res["A"]) if res.get("A") not in (None, "") else None
                        if pair.endswith("_USDT"):
                            state.update_bbo("gate", a, float(bb), float(ba), ts_ms, bq, aq)
                        elif pair.endswith("_USDC"):
                            state.update_gate_usdc_bbo(a, float(bb), float(ba), ts_ms, bq, aq)
                    elif ch == "spot.trades":
                        items = res if isinstance(res, list) else [res]
                        for tr in items:
                            if not isinstance(tr, dict):
                                continue
                            pair = str(tr.get("currency_pair", "")).upper()
                            a = "eth" if pair.startswith("ETH_") else ("btc" if pair.startswith("BTC_") else "")
                            if not a:
                                continue
                            px = float(tr.get("price") or 0.0)
                            amt = float(tr.get("amount") or 0.0)
                            if px > 0.0 and amt > 0.0:
                                state.record_gate_trade("gate_spot", a, px * amt, str(tr.get("side", "")).lower() == "buy")
                    elif ch == "spot.obu" and isinstance(res, dict):
                        s_name = str(res.get("s", "")).upper()
                        a = "eth" if "ETH_USDT" in s_name else ("btc" if "BTC_USDT" in s_name else "")
                        if a:
                            ts_ms = int(res.get("t") or time.time() * 1000)
                            state.gate_spot_books[a].apply("gate_obu", res, ts_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS gateio] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_gateio_futures(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """
    Gate.io USDT Futures v4 WS:
      - futures.tickers (1.00s): official index_price/mark_price (float64 for Gate INDEX event contracts!), OI, funding
      - futures.book_ticker: millisecond perp BBO
      - futures.trades: 1s perp active orderflow (signed contract size)
      - futures.obu (400 levels): deep L2 rank imbalances & micro-distance bands
    """
    url = "wss://fx-ws.gateio.ws/v4/ws/usdt"
    attempt = 0
    while True:
        try:
            for a in ("btc", "eth"):
                state.gate_fut_books[a].reset()
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                now_s = int(time.time())
                for ch, pl in (
                    ("futures.tickers", ["BTC_USDT", "ETH_USDT"]),
                    ("futures.book_ticker", ["BTC_USDT", "ETH_USDT"]),
                    ("futures.trades", ["BTC_USDT", "ETH_USDT"]),
                    ("futures.obu", ["ob.BTC_USDT.400", "ob.ETH_USDT.400"]),
                ):
                    await ws.send_json({"time": now_s, "channel": ch, "event": "subscribe", "payload": pl})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("event") != "update":
                        continue
                    ch = str(js.get("channel", ""))
                    res = js.get("result")
                    if not res:
                        continue
                    if ch == "futures.tickers":
                        items = res if isinstance(res, list) else [res]
                        for tk in items:
                            if not isinstance(tk, dict):
                                continue
                            c_name = str(tk.get("contract", "")).upper()
                            a = "eth" if c_name == "ETH_USDT" else ("btc" if c_name == "BTC_USDT" else "")
                            if not a:
                                continue
                            ts_ms = int(tk.get("t") or js.get("time_ms") or time.time() * 1000)
                            ix = float(tk["index_price"]) if tk.get("index_price") not in (None, "") else np.nan
                            mk = float(tk["mark_price"]) if tk.get("mark_price") not in (None, "") else np.nan
                            if np.isfinite(ix) and ix > 0.0:
                                state.gate_idx[a] = ix
                                state.gate_idx_ms[a] = ts_ms
                            if np.isfinite(mk) and mk > 0.0:
                                state.gate_mark[a] = mk
                            if np.isfinite(ix) and ix > 0.0 and np.isfinite(mk):
                                state.gate_prem[a] = mk / ix - 1.0
                            if tk.get("total_size") not in (None, "") and np.isfinite(mk) and mk > 0.0:
                                state.gate_oi_qv[a] = float(tk["total_size"]) * GATE_QUANTO_MULT[a] * mk
                            if tk.get("funding_rate") not in (None, ""):
                                state.gate_fund[a] = float(tk["funding_rate"])
                            if tk.get("funding_rate_indicative") not in (None, ""):
                                state.gate_fund_ind[a] = float(tk["funding_rate_indicative"])
                    elif ch == "futures.book_ticker" and isinstance(res, dict):
                        c_name = str(res.get("s", "")).upper()
                        a = "eth" if c_name == "ETH_USDT" else ("btc" if c_name == "BTC_USDT" else "")
                        bb, ba = res.get("b"), res.get("a")
                        if a and bb and ba:
                            mult = GATE_QUANTO_MULT[a]
                            bq = float(res["B"]) * mult if res.get("B") not in (None, "") else None
                            aq = float(res["A"]) * mult if res.get("A") not in (None, "") else None
                            ts_ms = int(res.get("t") or time.time() * 1000)
                            state.update_bbo("gate_perp", a, float(bb), float(ba), ts_ms, bq, aq)
                    elif ch == "futures.trades":
                        items = res if isinstance(res, list) else [res]
                        for tr in items:
                            if not isinstance(tr, dict):
                                continue
                            c_name = str(tr.get("contract", "")).upper()
                            a = "eth" if c_name == "ETH_USDT" else ("btc" if c_name == "BTC_USDT" else "")
                            if not a:
                                continue
                            px = float(tr.get("price") or 0.0)
                            sz = float(tr.get("size") or 0.0)
                            if px > 0.0 and sz != 0.0:
                                notl = px * abs(sz) * GATE_QUANTO_MULT[a]
                                state.record_gate_trade("gate_perp", a, notl, is_buy=(sz > 0.0))
                    elif ch == "futures.obu" and isinstance(res, dict):
                        s_name = str(res.get("s", "")).upper()
                        a = "eth" if "ETH_USDT" in s_name else ("btc" if "BTC_USDT" in s_name else "")
                        if a:
                            ts_ms = int(res.get("t") or time.time() * 1000)
                            state.gate_fut_books[a].apply("gate_obu", res, ts_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS gateio_fut] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bitstamp(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Bitstamp public WS (BTC/USD, ETH/USD BBO) — Bybit USD index constituent."""
    url = "wss://ws.bitstamp.net"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                for ch in ("order_book_btcusd", "order_book_ethusd"):
                    await ws.send_json({"event": "bts:subscribe", "data": {"channel": ch}})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("event") != "data":
                        continue
                    ch = str(js.get("channel", ""))
                    a = "eth" if "ethusd" in ch else ("btc" if "btcusd" in ch else "")
                    d = js.get("data") or {}
                    bs = d.get("bids") or []
                    asks = d.get("asks") or []
                    if a and bs and asks:
                        state.update_bbo(
                            "bstp_usd", a,
                            float(bs[0][0]), float(asks[0][0]),
                            int(time.time() * 1000),
                            float(bs[0][1]), float(asks[0][1]),
                        )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bitstamp] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_cryptocom(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Crypto.com Exchange public WS (BTC_USD, ETH_USD ticker BBO) — Bybit BTCUSD 21% constituent."""
    url = "wss://stream.crypto.com/exchange/v1/market"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({"id": 1, "method": "subscribe", "params": {"channels": ["ticker.BTC_USD", "ticker.ETH_USD"]}})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("method") == "public/heartbeat":
                        await ws.send_json({"id": js.get("id"), "method": "public/respond-heartbeat"})
                        continue
                    res = js.get("result") or {}
                    inst = str(res.get("instrument_name", "")).upper()
                    rows = res.get("data") or []
                    if not inst or not rows:
                        continue
                    a = "eth" if inst.startswith("ETH_") else ("btc" if inst.startswith("BTC_") else "")
                    d0 = rows[0]
                    bb, ba = d0.get("b"), d0.get("k")
                    if a and bb not in (None, "") and ba not in (None, ""):
                        bq = float(d0["bs"]) if d0.get("bs") not in (None, "") else None
                        aq = float(d0["ks"]) if d0.get("ks") not in (None, "") else None
                        state.update_bbo("cdc_usd", a, float(bb), float(ba), int(time.time() * 1000), bq, aq)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS cryptocom] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bitfinex(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Bitfinex v2 public ticker WS (tBTCUSD, tETHUSD BBO)."""
    url = "wss://api-pub.bitfinex.com/ws/2"
    attempt = 0
    while True:
        try:
            cmap: dict[int, str] = {}
            async with session.ws_connect(url, proxy=proxy, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                for sym in ("tBTCUSD", "tETHUSD"):
                    await ws.send_json({"event": "subscribe", "channel": "ticker", "symbol": sym})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if isinstance(js, dict):
                        if js.get("event") == "subscribed" and "chanId" in js:
                            sym = str(js.get("symbol", "")).upper()
                            if "ETH" in sym:
                                cmap[int(js["chanId"])] = "eth"
                            elif "BTC" in sym:
                                cmap[int(js["chanId"])] = "btc"
                        continue
                    if isinstance(js, list) and len(js) >= 2 and isinstance(js[1], list) and len(js[1]) >= 4:
                        a = cmap.get(int(js[0]))
                        if a:
                            arr = js[1]
                            state.update_bbo(
                                "bfx_usd", a,
                                float(arr[0]), float(arr[2]),
                                int(time.time() * 1000),
                                float(arr[1]), float(arr[3]),
                            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bitfinex] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_kucoin(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    attempt = 0
    while True:
        try:
            async with session.post("https://api.kucoin.com/api/v1/bullet-public", proxy=proxy, timeout=aiohttp.ClientTimeout(total=10)) as r:
                tok_js = await r.json()
            data = tok_js["data"]
            token = data["token"]
            srv = data["instanceServers"][0]
            ws_url = f"{srv['endpoint']}?token={token}&connectId={int(time.time()*1000)}"
            ping_s = max(5.0, float(srv.get("pingInterval", 18000)) / 2000.0)
            async with session.ws_connect(ws_url, proxy=proxy, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({"id": 1, "type": "subscribe", "topic": "/market/ticker:BTC-USDT,ETH-USDT", "response": True})
                last_ping = time.time()
                async for msg in ws:
                    if time.time() - last_ping >= ping_s:
                        await ws.send_json({"id": int(time.time()), "type": "ping"})
                        last_ping = time.time()
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("type") != "message":
                        continue
                    topic = str(js.get("topic", ""))
                    d = js.get("data") or {}
                    a = "eth" if "ETH-USDT" in topic else ("btc" if "BTC-USDT" in topic else "")
                    bb, ba = d.get("bestBid"), d.get("bestAsk")
                    if a and bb and ba:
                        bq = float(d["bestBidSize"]) if d.get("bestBidSize") not in (None, "") else None
                        aq = float(d["bestAskSize"]) if d.get("bestAskSize") not in (None, "") else None
                        state.update_bbo("kc", a, float(bb), float(ba), int(d.get("time") or time.time() * 1000), bq, aq)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS kucoin] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bitget(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    url = "wss://ws.bitget.com/v2/ws/public"
    sub = {
        "op": "subscribe",
        "args": [
            {"instType": "SPOT", "channel": "ticker", "instId": "BTCUSDT"},
            {"instType": "SPOT", "channel": "ticker", "instId": "ETHUSDT"},
        ],
    }
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    if msg.data == "pong":
                        continue
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    inst = str(arg.get("instId", ""))
                    rows = js.get("data") or []
                    if not inst or not rows:
                        continue
                    a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                    d0 = rows[0]
                    bb, ba = d0.get("bidPr"), d0.get("askPr")
                    if a and bb and ba:
                        bq = float(d0["bidSz"]) if d0.get("bidSz") not in (None, "") else None
                        aq = float(d0["askSz"]) if d0.get("askSz") not in (None, "") else None
                        state.update_bbo("bg", a, float(bb), float(ba), int(d0.get("ts") or time.time() * 1000), bq, aq)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bitget] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def poll_mexc_bbo(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Lightweight 1s JSON bookTicker poll for MEXC Spot (official BTC constituent)."""
    while True:
        try:
            async with session.get("https://api.mexc.com/api/v3/ticker/bookTicker?symbol=BTCUSDT", proxy=proxy, timeout=aiohttp.ClientTimeout(total=4)) as r1:
                if r1.status == 200:
                    d1 = await r1.json()
                    bq1 = float(d1["bidQty"]) if d1.get("bidQty") not in (None, "") else None
                    aq1 = float(d1["askQty"]) if d1.get("askQty") not in (None, "") else None
                    state.update_bbo("mexc", "btc", float(d1["bidPrice"]), float(d1["askPrice"]), bid_qty=bq1, ask_qty=aq1)
            async with session.get("https://api.mexc.com/api/v3/ticker/bookTicker?symbol=ETHUSDT", proxy=proxy, timeout=aiohttp.ClientTimeout(total=4)) as r2:
                if r2.status == 200:
                    d2 = await r2.json()
                    bq2 = float(d2["bidQty"]) if d2.get("bidQty") not in (None, "") else None
                    aq2 = float(d2["askQty"]) if d2.get("askQty") not in (None, "") else None
                    state.update_bbo("mexc", "eth", float(d2["bidPrice"]), float(d2["askPrice"]), bid_qty=bq2, ask_qty=aq2)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(1.0)


def flush_rows_to_parquet(rows: list[dict], out_dir: Path) -> Path | None:
    """Flush 1s snapshots into hourly UTC Parquet shards (`shadow_1s_YYYY-MM-DD_HH.parquet`) to cap RAM/IO on 2C4G."""
    if not rows:
        return None
    df_new = pd.DataFrame(rows)
    df_new["_hour"] = [
        datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d_%H")
        for ts in df_new["ts_sec"].tolist()
    ]
    last_path: Path | None = None
    for hour_str, grp in df_new.groupby("_hour", sort=True):
        grp_clean = _apply_compact_dtypes(grp.drop(columns=["_hour"]).reset_index(drop=True))
        out_path = out_dir / f"shadow_1s_{hour_str}.parquet"
        if out_path.exists():
            try:
                df_old = pd.read_parquet(out_path)
                df_all = (
                    pd.concat([df_old, grp_clean], ignore_index=True, sort=False)
                    .drop_duplicates(subset=["ts_sec"], keep="last")
                    .sort_values("ts_sec")
                    .reset_index(drop=True)
                )
                del df_old
            except Exception as exc:
                rescue = out_dir / f"shadow_1s_{hour_str}_rescue_{int(time.time())}.parquet"
                grp_clean.to_parquet(rescue, engine="pyarrow", compression="snappy", index=False)
                print(
                    f"[{utc_str(time.time())}] [WARN] Failed reading {out_path.name} ({exc}); "
                    f"preserved historical file and wrote batch to {rescue.name}",
                    flush=True,
                )
                last_path = rescue
                continue
        else:
            df_all = grp_clean.drop_duplicates(subset=["ts_sec"], keep="last").sort_values("ts_sec").reset_index(drop=True)
        df_all = _apply_compact_dtypes(df_all)
        tmp_path = out_path.with_suffix(".parquet.tmp")
        df_all.to_parquet(tmp_path, engine="pyarrow", compression="snappy", index=False)
        tmp_path.replace(out_path)
        del df_all
        last_path = out_path
    gc.collect()
    return last_path


async def run_recorder(duration_sec: int, flush_interval: int, proxy: str | None) -> None:
    state = Shadow1sState()
    stop_event = asyncio.Event()
    start_ts = time.time()
    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_event.set)
    except (NotImplementedError, RuntimeError):
        pass

    print(
        f"=== 1s 8-Constituent Real Futures-Index Shadow Recorder ===\n"
        f"  Output Dir : {REC_DIR}\n"
        f"  Venues     : Binance(Fut+Spot), Bybit(Spot+Perp), OKX(Spot+Swap), Coinbase(USDT), Gate.io, KuCoin, Bitget, MEXC\n"
        f"  Duration   : {'continuous (24/7)' if duration_sec <= 0 else f'{duration_sec}s smoke test'}\n",
        flush=True,
    )

    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(ws_binance_futures_market(session, state, proxy)),
            asyncio.create_task(ws_binance_futures_depth(session, state, proxy)),
            asyncio.create_task(ws_binance_spot(session, state, proxy)),
            asyncio.create_task(ws_binance_coinm(session, state, proxy)),
            asyncio.create_task(ws_bybit(session, state, "spot", proxy)),
            asyncio.create_task(ws_bybit(session, state, "linear", proxy)),
            asyncio.create_task(ws_bybit(session, state, "inverse", proxy)),
            asyncio.create_task(ws_bybit_event(session, state, proxy)),
            asyncio.create_task(ws_kraken(session, state, proxy)),
            asyncio.create_task(ws_okx(session, state, proxy)),
            asyncio.create_task(ws_coinbase(session, state, proxy)),
            asyncio.create_task(ws_gateio(session, state, proxy)),
            asyncio.create_task(ws_gateio_futures(session, state, proxy)),
            asyncio.create_task(ws_bitstamp(session, state, proxy)),
            asyncio.create_task(ws_cryptocom(session, state, proxy)),
            asyncio.create_task(ws_bitfinex(session, state, proxy)),
            asyncio.create_task(ws_kucoin(session, state, proxy)),
            asyncio.create_task(ws_bitget(session, state, proxy)),
            asyncio.create_task(poll_mexc_bbo(session, state, proxy)),
        ]

        buf: list[dict] = []
        last_sec = int(time.time())
        last_flush = time.time()
        last_log = time.time()
        sn840_pending: dict[str, float | int] | None = None
        sn840_target_sec: int = -1

        try:
            while not stop_event.is_set():
                now = time.time()
                if duration_sec > 0 and (now - start_ts) >= duration_sec:
                    break
                cur_sec = int(now)
                if cur_sec > last_sec:
                    last_sec = cur_sec
                    snap840 = sn840_pending if sn840_target_sec == cur_sec else None
                    sn840_pending = None
                    row = state.snapshot_row(cur_sec, sn840=snap840)
                    buf.append(row)

                    if now - last_log >= 15.0:
                        last_log = now
                        b_gap = ((row["btc_shadow_med"] / row["btc_idx"] - 1.0) * 10000.0) if (np.isfinite(row["btc_shadow_med"]) and np.isfinite(row["btc_idx"])) else np.nan
                        e_gap = ((row["eth_shadow_med"] / row["eth_idx"] - 1.0) * 10000.0) if (np.isfinite(row["eth_shadow_med"]) and np.isfinite(row["eth_idx"])) else np.nan
                        live_v = [v for v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc") if np.isfinite(row[f"btc_{v}_mid"])]
                        sn_ms = int(row.get("sn840_snap_ms", -1))
                        sn_dt = (cur_sec * 1000 - sn_ms) if sn_ms > 0 else -1
                        print(
                            f"[{utc_str(cur_sec)}] BTC idx={row['btc_idx']:.2f} ({row['btc_n_const_live']}/8: {','.join(live_v)}) gap={b_gap:+.2f}bp "
                            f"imb={row['btc_bbo_imb']:+.2f} sp={row['btc_fut_spread_bps']:.2f}bp spot={row['btc_spot_qv1s']:.0f}({row['btc_spot_flow1s']:+.2f}) liq={int(row['btc_liq_cnt1s'])} "
                            f"sn840={sn_dt}ms | ETH idx={row['eth_idx']:.2f} ({row['eth_n_const_live']}/8) gap={e_gap:+.2f}bp spot={row['eth_spot_qv1s']:.0f} | buf={len(buf)}",
                            flush=True,
                        )

                    if now - last_flush >= flush_interval and buf:
                        p = flush_rows_to_parquet(buf, REC_DIR)
                        buf.clear()
                        last_flush = now
                        if p:
                            print(f"[{utc_str(cur_sec)}] Flushed -> {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)

                # Capture lightweight T.840s snapshot for the immediately following row (ts_sec = last_sec + 1)
                # WITHOUT changing the main T.001s flush schedule.
                now2 = time.time()
                next_sec = last_sec + 1
                sn_time = last_sec + SN840_OFFSET_SEC
                if sn840_target_sec < next_sec and sn_time <= now2 < next_sec:
                    sn840_pending = state.snapshot_sn840()
                    sn840_target_sec = next_sec

                now3 = time.time()
                next_wake = sn_time if sn840_target_sec < next_sec else (next_sec + 0.001)
                sleep_s = next_wake - now3
                await asyncio.sleep(sleep_s if sleep_s > 0.002 else 0.001)
        finally:
            if buf:
                p = flush_rows_to_parquet(buf, REC_DIR)
                if p:
                    print(f"[{utc_str(time.time())}] Final flush -> {p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-sec", type=int, default=0, help="Run duration in seconds (0 = continuous 24/7)")
    parser.add_argument("--flush-sec", type=int, default=60, help="Parquet flush interval in seconds")
    parser.add_argument("--proxy", type=str, default="direct", help="HTTP proxy URL or 'direct'")
    args = parser.parse_args()
    proxy = None if args.proxy.lower() == "direct" else args.proxy
    try:
        asyncio.run(run_recorder(args.duration_sec, args.flush_sec, proxy))
    except KeyboardInterrupt:
        print("\nRecorder stopped cleanly by user.", flush=True)


if __name__ == "__main__":
    main()
