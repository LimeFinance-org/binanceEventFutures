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
SPREAD_VENUES = ("bin", "byb", "okx", "cb_usd", "byb_perp", "okx_perp")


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

        # 1-second Futures aggTrade rolling accumulators (reset every second on flush)
        self.agg_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0, 0.0] for a in self.assets}  # [qv, tbqv, cnt, last_px]

        # 1-second Binance Futures forceOrder (liquidation) accumulators: [sell_qv (long liq), buy_qv (short liq), cnt]
        self.liq_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0] for a in self.assets}

        # 1-second Binance Spot aggTrade accumulators: [qv, tbqv, cnt]
        self.spot_agg_sec: dict[str, list[float]] = {a: [0.0, 0.0, 0.0] for a in self.assets}

        # Live BBO mid-prices & timestamps (ms) across all 8 official constituent spot venues + Coinbase USD + 2 external perps
        self.venues = ("bin", "byb", "okx", "cb", "cb_usd", "gate", "kc", "bg", "mexc", "byb_perp", "okx_perp")
        self.mid: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.spread_bps: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in self.assets}
        self.upd_ms: dict[tuple[str, str], int] = {(v, a): 0 for v in self.venues for a in self.assets}

        # Bybit Perp instantaneous index/mark basis
        self.byb_perp_prem: dict[str, float] = {"btc": np.nan, "eth": np.nan}

    def update_bbo(self, venue: str, asset: str, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            mid = 0.5 * (bid + ask)
            self.mid[(venue, asset)] = mid
            self.spread_bps[(venue, asset)] = (ask - bid) / mid * 10000.0
            self.upd_ms[(venue, asset)] = ts_ms if ts_ms else int(time.time() * 1000)

    def snapshot_row(self, sec_ts: int) -> dict:
        now_ms = int(time.time() * 1000)
        row: dict[str, float | int] = {"ts_sec": sec_ts}
        for sym, a in (("BTCUSDT", "btc"), ("ETHUSDT", "eth")):
            idx_p = self.fut_idx[a]
            mk_p = self.fut_mark[a]
            row[f"{a}_idx"] = idx_p
            row[f"{a}_mark"] = mk_p
            row[f"{a}_prem"] = (mk_p / idx_p - 1.0) if (np.isfinite(idx_p) and idx_p > 0 and np.isfinite(mk_p)) else np.nan
            row[f"{a}_fund"] = self.fut_fund[a]
            row[f"{a}_idx_age_ms"] = (now_ms - self.fut_idx_ms[a]) if self.fut_idx_ms[a] > 0 else -1

            # 1-second Futures aggTrade flow (consume & reset)
            qv, tbqv, cnt, lpx = self.agg_sec[a]
            self.agg_sec[a] = [0.0, 0.0, 0.0, lpx]
            row[f"{a}_fut_qv1s"] = qv
            row[f"{a}_fut_flow1s"] = ((2.0 * tbqv - qv) / qv) if qv > 0.0 else 0.0
            row[f"{a}_fut_cnt1s"] = cnt
            row[f"{a}_fut_last"] = lpx if lpx > 0.0 else np.nan
            row[f"{a}_byb_prem"] = self.byb_perp_prem[a]

            # 1-second Futures forceOrder liquidations (consume & reset)
            liq_sell, liq_buy, liq_cnt = self.liq_sec[a]
            self.liq_sec[a] = [0.0, 0.0, 0.0]
            row[f"{a}_liq_sell_qv1s"] = liq_sell
            row[f"{a}_liq_buy_qv1s"] = liq_buy
            row[f"{a}_liq_cnt1s"] = liq_cnt

            # 1-second Binance Spot aggTrade flow (consume & reset)
            sqv, stbq, scnt = self.spot_agg_sec[a]
            self.spot_agg_sec[a] = [0.0, 0.0, 0.0]
            row[f"{a}_spot_qv1s"] = sqv
            row[f"{a}_spot_flow1s"] = ((2.0 * stbq - sqv) / sqv) if sqv > 0.0 else 0.0
            row[f"{a}_spot_cnt1s"] = scnt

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

            # All 8 constituent spot venues + Coinbase USD + 2 external perps
            spot_mids = []
            for v in self.venues:
                m_px = self.mid[(v, a)]
                sp_bps = self.spread_bps[(v, a)]
                upd = self.upd_ms[(v, a)]
                max_stale = 180000 if v == "cb" else 30000
                if upd <= 0 or (now_ms - upd) > max_stale:
                    m_px = np.nan
                    sp_bps = np.nan
                row[f"{a}_{v}_mid"] = m_px
                if v in SPREAD_VENUES:
                    row[f"{a}_{v}_spread_bps"] = sp_bps
                if v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc") and np.isfinite(m_px):
                    spot_mids.append(m_px)
            # Shadow constituent median (robust outlier-trimmed live spot index!)
            row[f"{a}_n_const_live"] = len(spot_mids)
            row[f"{a}_shadow_med"] = float(np.median(spot_mids)) if spot_mids else np.nan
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


async def ws_binance_spot(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    """Binance Spot combined stream: `@bookTicker` (BBO + spread) + `@aggTrade` (spot volume & taker net flow)."""
    streams = "btcusdt@bookTicker/ethusdt@bookTicker/btcusdt@aggTrade/ethusdt@aggTrade"
    url = f"wss://stream.binance.com:9443/stream?streams={streams}"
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
                    st_name = str(raw.get("stream", ""))
                    d = raw.get("data", raw)
                    sym = str(d.get("s", "")).upper()
                    a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                    if not a:
                        continue
                    if d.get("e") == "aggTrade" or "@aggTrade" in st_name:
                        px = float(d.get("p", 0.0))
                        qty = float(d.get("q", 0.0))
                        notl = px * qty
                        sacc = state.spot_agg_sec[a]
                        sacc[0] += notl
                        if not bool(d.get("m", False)):
                            sacc[1] += notl
                        sacc[2] += 1.0
                    elif "b" in d and "a" in d:
                        state.update_bbo("bin", a, float(d["b"]), float(d["a"]))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_spot] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bybit(session: aiohttp.ClientSession, state: Shadow1sState, category: str, proxy: str | None) -> None:
    # category: "spot" or "linear"
    url = f"wss://stream.bybit.com/v5/public/{category}"
    venue = "byb" if category == "spot" else "byb_perp"
    args = ["orderbook.1.BTCUSDT", "orderbook.1.ETHUSDT"] if category == "spot" else ["tickers.BTCUSDT", "tickers.ETHUSDT"]
    cache: dict[str, dict[str, float]] = {"btc": {}, "eth": {}}
    attempt = 0
    while True:
        try:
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
                    a = "eth" if "ETHUSDT" in topic else ("btc" if "BTCUSDT" in topic else "")
                    if not a:
                        continue
                    ts_ms = int(js.get("ts") or int(time.time() * 1000))
                    if category == "spot":
                        bs = d.get("b") or []
                        asks = d.get("a") or []
                        if bs:
                            cache[a]["b"] = float(bs[0][0])
                        if asks:
                            cache[a]["a"] = float(asks[0][0])
                        if "b" in cache[a] and "a" in cache[a]:
                            state.update_bbo(venue, a, cache[a]["b"], cache[a]["a"], ts_ms)
                    else:
                        for k_src, k_dst in (("bid1Price", "b"), ("ask1Price", "a"), ("markPrice", "mk"), ("indexPrice", "ix")):
                            if k_src in d and d[k_src]:
                                cache[a][k_dst] = float(d[k_src])
                        if "b" in cache[a] and "a" in cache[a]:
                            state.update_bbo(venue, a, cache[a]["b"], cache[a]["a"], ts_ms)
                        if "mk" in cache[a] and "ix" in cache[a] and cache[a]["ix"] > 0:
                            state.byb_perp_prem[a] = cache[a]["mk"] / cache[a]["ix"] - 1.0
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bybit_{category}] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_okx(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    url = "wss://ws.okx.com:8443/ws/v5/public"
    sub = {
        "op": "subscribe",
        "args": [
            {"channel": "bbo-tbt", "instId": "BTC-USDT"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT"},
            {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT-SWAP"},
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
                    inst = str(arg.get("instId", ""))
                    rows = js.get("data") or []
                    if not inst or not rows:
                        continue
                    a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                    venue = "okx_perp" if inst.endswith("-SWAP") else "okx"
                    d0 = rows[0]
                    bs = d0.get("bids") or []
                    asks = d0.get("asks") or []
                    if a and bs and asks:
                        state.update_bbo(venue, a, float(bs[0][0]), float(asks[0][0]), int(d0.get("ts") or time.time() * 1000))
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
                        state.update_bbo(venue, a, float(bb), float(ba))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS coinbase] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_gateio(session: aiohttp.ClientSession, state: Shadow1sState, proxy: str | None) -> None:
    url = "wss://api.gateio.ws/ws/v4/"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, proxy=proxy, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({
                    "time": int(time.time()),
                    "channel": "spot.book_ticker",
                    "event": "subscribe",
                    "payload": ["BTC_USDT", "ETH_USDT"],
                })
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("event") != "update":
                        continue
                    res = js.get("result") or {}
                    pair = str(res.get("s", ""))
                    a = "eth" if pair.startswith("ETH") else ("btc" if pair.startswith("BTC") else "")
                    bb, ba = res.get("b"), res.get("a")
                    if a and bb and ba:
                        state.update_bbo("gate", a, float(bb), float(ba), int(res.get("t") or time.time() * 1000))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS gateio] err: {e} (retry {delay}s)", flush=True)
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
                        state.update_bbo("kc", a, float(bb), float(ba), int(d.get("time") or time.time() * 1000))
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
                        state.update_bbo("bg", a, float(bb), float(ba), int(d0.get("ts") or time.time() * 1000))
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
                    state.update_bbo("mexc", "btc", float(d1["bidPrice"]), float(d1["askPrice"]))
            async with session.get("https://api.mexc.com/api/v3/ticker/bookTicker?symbol=ETHUSDT", proxy=proxy, timeout=aiohttp.ClientTimeout(total=4)) as r2:
                if r2.status == 200:
                    d2 = await r2.json()
                    state.update_bbo("mexc", "eth", float(d2["bidPrice"]), float(d2["askPrice"]))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(1.0)


def flush_rows_to_parquet(rows: list[dict], out_dir: Path) -> Path | None:
    if not rows:
        return None
    df_new = pd.DataFrame(rows)
    df_new["_day"] = [
        datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        for ts in df_new["ts_sec"].tolist()
    ]
    last_path: Path | None = None
    for day_str, grp in df_new.groupby("_day", sort=True):
        grp_clean = grp.drop(columns=["_day"]).reset_index(drop=True)
        out_path = out_dir / f"shadow_1s_{day_str}.parquet"
        if out_path.exists():
            try:
                df_old = pd.read_parquet(out_path)
                df_all = (
                    pd.concat([df_old, grp_clean], ignore_index=True, sort=False)
                    .drop_duplicates(subset=["ts_sec"], keep="last")
                    .sort_values("ts_sec")
                    .reset_index(drop=True)
                )
            except Exception as exc:
                rescue = out_dir / f"shadow_1s_{day_str}_rescue_{int(time.time())}.parquet"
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
        tmp_path = out_path.with_suffix(".parquet.tmp")
        df_all.to_parquet(tmp_path, engine="pyarrow", compression="snappy", index=False)
        tmp_path.replace(out_path)
        last_path = out_path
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
            asyncio.create_task(ws_bybit(session, state, "spot", proxy)),
            asyncio.create_task(ws_bybit(session, state, "linear", proxy)),
            asyncio.create_task(ws_okx(session, state, proxy)),
            asyncio.create_task(ws_coinbase(session, state, proxy)),
            asyncio.create_task(ws_gateio(session, state, proxy)),
            asyncio.create_task(ws_kucoin(session, state, proxy)),
            asyncio.create_task(ws_bitget(session, state, proxy)),
            asyncio.create_task(poll_mexc_bbo(session, state, proxy)),
        ]

        buf: list[dict] = []
        last_sec = int(time.time())
        last_flush = time.time()
        last_log = time.time()

        try:
            while not stop_event.is_set():
                now = time.time()
                if duration_sec > 0 and (now - start_ts) >= duration_sec:
                    break
                cur_sec = int(now)
                if cur_sec > last_sec:
                    last_sec = cur_sec
                    row = state.snapshot_row(cur_sec)
                    buf.append(row)

                    if now - last_log >= 15.0:
                        last_log = now
                        b_gap = ((row["btc_shadow_med"] / row["btc_idx"] - 1.0) * 10000.0) if (np.isfinite(row["btc_shadow_med"]) and np.isfinite(row["btc_idx"])) else np.nan
                        e_gap = ((row["eth_shadow_med"] / row["eth_idx"] - 1.0) * 10000.0) if (np.isfinite(row["eth_shadow_med"]) and np.isfinite(row["eth_idx"])) else np.nan
                        live_v = [v for v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc") if np.isfinite(row[f"btc_{v}_mid"])]
                        print(
                            f"[{utc_str(cur_sec)}] BTC idx={row['btc_idx']:.2f} ({row['btc_n_const_live']}/8: {','.join(live_v)}) gap={b_gap:+.2f}bp "
                            f"imb={row['btc_bbo_imb']:+.2f} sp={row['btc_fut_spread_bps']:.2f}bp spot={row['btc_spot_qv1s']:.0f}({row['btc_spot_flow1s']:+.2f}) liq={int(row['btc_liq_cnt1s'])} | "
                            f"ETH idx={row['eth_idx']:.2f} ({row['eth_n_const_live']}/8) gap={e_gap:+.2f}bp spot={row['eth_spot_qv1s']:.0f} | buf={len(buf)}",
                            flush=True,
                        )

                    if now - last_flush >= flush_interval and buf:
                        p = flush_rows_to_parquet(buf, REC_DIR)
                        buf.clear()
                        last_flush = now
                        if p:
                            print(f"[{utc_str(cur_sec)}] Flushed -> {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)

                await asyncio.sleep(max(0.02, (last_sec + 1.0) - time.time()))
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
