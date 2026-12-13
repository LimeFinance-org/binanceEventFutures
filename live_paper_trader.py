"""
Production V5 Pure-Python Async Real-Time Paper Trader for BTCUSDT & ETHUSDT Event Contracts.
Replaces original Java `mpb-websocket-paper.jar` with the V5 Dual-Representation 5-Family Super-Ensemble.

Capabilities:
  - Streams/polls real-time multi-source data concurrently:
      1. Binance Futures & Spot: `indexPriceKlines`, `klines`, `premiumIndexKlines`, `markPriceKlines`,
         `1s` Spot & Zero-Fee `FDUSD` klines (`interval=1s`), 1000-level Orderbook Depth, 5m OI/L-S Metrics, 8h Funding, Multi-Pair.
      2. 5 External Index-Constituent Spot Exchanges: Coinbase (`BTC-USD/ETH-USD`), OKX (`BTC-USDT/ETH-USDT`),
         KuCoin, Bitstamp, and Bitget.
  - Evaluates BOTH `10m` (80% payout, primary) and `30m` (85% payout) `DualRepSuperEnsemble` models
    (`Bohning Full + Bohning Core + CatBoost + XGBoost + LightGBM` + Cross-Horizon Consensus + Arb-Spread Calibration) in <15ms.
  - Supports TWO execution modes:
      * `--mode 1m`       : Exact 1-minute boundary mode (`th=0.598` -> ~100 orders/day @ 63.30% OOS accuracy).
      * `--mode 1s-flash` : Sub-minute flash-dislocation mode polling live `/fapi/v1/premiumIndex` every few seconds
                            with per-symbol cooldown (`th=0.638` -> targets ~70% precision tail across 60x denser intra-minute ticks).

Usage:
  python live_paper_trader.py --mode 1m --threshold 0.598 --proxy direct
  python live_paper_trader.py --mode 1s-flash --threshold 0.638 --cooldown-sec 180 --proxy direct
"""

import argparse
import asyncio
import csv
import time
from collections import defaultdict
from datetime import datetime, timezone

import aiohttp
import numpy as np
import pandas as pd

from config import MODEL_DIR, PAYOUT_BY_HORIZON, PROJECT_DIR, STAKE_PER_TRADE, SYMBOLS
from features import build_v5_linear_features, build_v5_spoof_free_gbdt_features
from models_core import DualRepSuperEnsemble

FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"
OUT_DIR = PROJECT_DIR / "paper_trading"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-12


def utc_ts_str(epoch_sec: float) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class LiveMultiSourceState:
    """Maintains strictly causal 1-minute ring buffers across Binance, MultiPair, 5 Constituent Exchanges, and 1s Micro."""

    def __init__(self, max_minutes: int = 1650):
        self.max_minutes = max_minutes
        self.rows: dict[str, dict[int, dict]] = {s: defaultdict(dict) for s in SYMBOLS}
        self.mp_rows: dict[int, dict] = defaultdict(dict)
        self.ext_rows: dict[int, dict] = defaultdict(dict)
        self.s1_rows: dict[int, dict] = defaultdict(dict)
        self.funding: dict[str, list[dict]] = {s: [] for s in SYMBOLS}
        self.last_eval_min: int = -1

    def trim(self, cur_min: int) -> None:
        cut = cur_min - self.max_minutes
        for s in SYMBOLS:
            for m in [k for k in self.rows[s] if k < cut]:
                del self.rows[s][m]
        for store in (self.mp_rows, self.ext_rows, self.s1_rows):
            for m in [k for k in store if k < cut]:
                del store[m]

    def _dict_to_df(self, store: dict[int, dict], up_to_min: int, ffill_lim: int = 5) -> pd.DataFrame:
        if not store:
            return pd.DataFrame()
        mins = [m for m in store if m <= up_to_min]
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
        mins = [m for m in buf if m <= up_to_min]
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
        # OKX
        try:
            js = await rest_get(session, f"https://www.okx.com/api/v5/market/candles?instId={asset}-USDT&bar=1m&limit={min(limit, 300)}", proxy, 8.0)
            for x in js.get("data") or []:
                m = int(x[0]) // 60000
                state.ext_rows[m].update({f"okx_{a}_open": float(x[1]), f"okx_{a}_high": float(x[2]), f"okx_{a}_low": float(x[3]), f"okx_{a}_close": float(x[4]), f"okx_{a}_qv": float(x[7])})
        except Exception:
            pass
        # Coinbase
        try:
            js = await rest_get(session, f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?granularity=60", proxy, 8.0)
            if isinstance(js, list):
                for x in js[:limit]:
                    m = int(x[0]) // 60
                    state.ext_rows[m].update({f"cb_{a}_open": float(x[3]), f"cb_{a}_high": float(x[2]), f"cb_{a}_low": float(x[1]), f"cb_{a}_close": float(x[4]), f"cb_{a}_qv": float(x[5]) * float(x[4])})
        except Exception:
            pass
        # KuCoin
        try:
            now_s = int(time.time())
            js = await rest_get(session, f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={asset}-USDT&startAt={now_s - limit*65}", proxy, 8.0)
            for x in (js.get("data") or [])[:limit]:
                m = int(x[0]) // 60
                state.ext_rows[m].update({f"kc_{a}_open": float(x[1]), f"kc_{a}_high": float(x[3]), f"kc_{a}_low": float(x[4]), f"kc_{a}_close": float(x[2]), f"kc_{a}_qv": float(x[6])})
        except Exception:
            pass
        # Bitstamp
        try:
            js = await rest_get(session, f"https://www.bitstamp.net/api/v2/ohlc/{a}usd/?step=60&limit={min(limit, 1000)}", proxy, 8.0)
            for x in ((js.get("data") or {}).get("ohlc") or []):
                m = int(x["timestamp"]) // 60
                state.ext_rows[m].update({f"bs_{a}_open": float(x["open"]), f"bs_{a}_high": float(x["high"]), f"bs_{a}_low": float(x["low"]), f"bs_{a}_close": float(x["close"]), f"bs_{a}_qv": float(x["volume"]) * float(x["close"])})
        except Exception:
            pass
        # Bitget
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


async def refresh_metrics_and_depth(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> None:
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
                m = int(x["timestamp"]) // 60000
                state.rows[sym][m]["met_oi"] = float(x["sumOpenInterest"])
                state.rows[sym][m]["met_oi_val"] = float(x["sumOpenInterestValue"])
            for x in ta:
                state.rows[sym][int(x["timestamp"]) // 60000]["met_top_acct_ls"] = float(x["longShortRatio"])
            for x in tp:
                state.rows[sym][int(x["timestamp"]) // 60000]["met_top_pos_ls"] = float(x["longShortRatio"])
            for x in gl:
                state.rows[sym][int(x["timestamp"]) // 60000]["met_global_ls"] = float(x["longShortRatio"])
            for x in tk:
                state.rows[sym][int(x["timestamp"]) // 60000]["met_taker_ls"] = float(x["buySellRatio"])
        except Exception:
            pass

        try:
            book = await rest_get(session, f"{FAPI_REST}/fapi/v1/depth?symbol={sym}&limit=1000", proxy, 8.0)
            bids = [(float(p), float(q)) for p, q in book["bids"]]
            asks = [(float(p), float(q)) for p, q in book["asks"]]
            if bids and asks:
                mid = 0.5 * (bids[0][0] + asks[0][0])
                bands = [("02", 0.002), ("10", 0.01), ("20", 0.02), ("30", 0.03), ("40", 0.04), ("50", 0.05)]
                snap = {}
                for tag, pct in bands:
                    snap[f"dep_bid{tag}"] = sum(p * q for p, q in bids if p >= mid * (1.0 - pct))
                    snap[f"dep_ask{tag}"] = sum(p * q for p, q in asks if p <= mid * (1.0 + pct))
                state.rows[sym][prev_min].update(snap)
        except Exception:
            pass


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
        for r in fut_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "fut_open": float(r[1]), "fut_high": float(r[2]), "fut_low": float(r[3]), "fut_close": float(r[4]),
                "fut_volume": float(r[5]), "fut_quote_volume": float(r[7]), "fut_count": float(r[8]),
                "fut_taker_buy_volume": float(r[9]), "fut_taker_buy_quote_volume": float(r[10]),
            })
        for r in spot_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({
                "spot_open": float(r[1]), "spot_high": float(r[2]), "spot_low": float(r[3]), "spot_close": float(r[4]),
                "spot_volume": float(r[5]), "spot_quote_volume": float(r[7]), "spot_count": float(r[8]),
                "spot_taker_buy_volume": float(r[9]), "spot_taker_buy_quote_volume": float(r[10]),
            })
        for r in prem_k:
            m = int(r[0]) // 60000
            state.rows[sym][m].update({"prem_open": float(r[1]), "prem_high": float(r[2]), "prem_low": float(r[3]), "prem_close": float(r[4])})
        for r in mark_k:
            m = int(r[0]) // 60000
            state.rows[sym][m]["mark_close"] = float(r[4])
            mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
            state.mp_rows[m][f"{mk_p}_open"] = float(r[1])


async def bootstrap_history(session: aiohttp.ClientSession, state: LiveMultiSourceState, proxy: str | None) -> None:
    print("[Bootstrap] Fetching 1000m historical klines, 5 constituent exchanges, metrics, depth & funding...", flush=True)
    await refresh_binance_core_klines(session, state, proxy, limit=1000)
    for sym in SYMBOLS:
        fr = await rest_get(session, f"{FAPI_REST}/fapi/v1/fundingRate?symbol={sym}&limit=30", proxy)
        state.funding[sym] = [{"calc_time": int(x["fundingTime"]), "last_funding_rate": float(x["fundingRate"])} for x in fr]
    await asyncio.gather(
        refresh_multipair(session, state, proxy, limit=240),
        refresh_external_constituents(session, state, proxy, limit=250),
        refresh_metrics_and_depth(session, state, proxy),
        refresh_1s_spot_micro(session, state, int(time.time() // 60) - 1, proxy),
    )
    print("[Bootstrap] All V5 multi-source buffers ready!", flush=True)


def evaluate_live_portfolio(
    models: dict[int, DualRepSuperEnsemble],
    state: LiveMultiSourceState,
    eval_min: int,
) -> list[dict]:
    """Run V5 Dual-Representation Super-Ensemble + Cross-Horizon Consensus across BTC & ETH."""
    df_b = state.asset_df("BTCUSDT", eval_min)
    df_e = state.asset_df("ETHUSDT", eval_min)
    if len(df_b) < 260 or len(df_e) < 260:
        return []
    df_mp = state.mp_df(eval_min)
    df_ext = state.ext_df(eval_min)
    df_s1 = state.s1_df(eval_min)

    Xb_l, _, _, _ = build_v5_linear_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1)
    Xe_l, _, _, _ = build_v5_linear_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1)
    Xb_g = build_v5_spoof_free_gbdt_features("BTCUSDT", df_b, df_e, state.funding_df("BTCUSDT"), df_mp, df_ext, df_s1)
    Xe_g = build_v5_spoof_free_gbdt_features("ETHUSDT", df_e, df_b, state.funding_df("ETHUSDT"), df_mp, df_ext, df_s1)

    raw_z = {}
    for h, mdl in models.items():
        xb_l_row = Xb_l[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32)
        xe_l_row = Xe_l[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32)
        xb_g_row = Xb_g[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32)
        xe_g_row = Xe_g[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32)
        raw_z[h] = {
            "BTCUSDT": float(mdl.combine_raw_score(mdl.predict_head_logits(xb_l_row, xb_g_row, "BTCUSDT"))[0]),
            "ETHUSDT": float(mdl.combine_raw_score(mdl.predict_head_logits(xe_l_row, xe_g_row, "ETHUSDT"))[0]),
        }

    signals = []
    for h in sorted(models.keys()):
        if h == 60 and len(models) > 1:
            continue
        mdl = models[h]
        for sym in ("BTCUSDT", "ETHUSDT"):
            zf = raw_z[h][sym]
            if h == 10 and 30 in raw_z:
                zf += 0.14 * raw_z[30][sym] + (0.05 * raw_z[60][sym] if 60 in raw_z else 0.0)
            elif h == 30 and 10 in raw_z:
                zf += 0.15 * raw_z[10][sym] + (0.08 * raw_z[60][sym] if 60 in raw_z else 0.0)

            z_u = np.array([[zf / max(getattr(mdl, "z_scale_std", 1.0), 1e-6)]], dtype=np.float64)
            prob_up = float(mdl.calibrator.predict_proba(z_u)[0, 1]) if mdl.calibrator is not None else float(1.0 / (1.0 + np.exp(-zf)))
            conf = max(prob_up, 1.0 - prob_up)
            entry_px = state.rows[sym].get(eval_min, {}).get("idx_open")
            if entry_px is not None:
                signals.append({
                    "symbol": sym,
                    "horizon": h,
                    "prob_up": prob_up,
                    "confidence": conf,
                    "direction": "LONG" if prob_up >= 0.5 else "SHORT",
                    "entry_price": float(entry_px),
                })
    return signals


async def run_paper_trader(mode: str, threshold: float, cooldown_sec: int, submin_interval: float, only_10m: bool, proxy: str | None) -> None:
    hs_to_load = [10] if only_10m else [h for h in (10, 30, 60) if (MODEL_DIR / f"live_super_{h}m.pkl").exists()]
    if not hs_to_load:
        raise FileNotFoundError(f"No saved V5 live models found in {MODEL_DIR}. Run `python train_and_backtest.py` first.")
    models = {h: DualRepSuperEnsemble.load(MODEL_DIR / f"live_super_{h}m") for h in hs_to_load}

    trades_csv = OUT_DIR / f"python_v5_paper_trades_{mode}.csv"
    if not trades_csv.exists():
        with open(trades_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "entry_time_utc", "symbol", "horizon_m", "direction", "prob_up",
                "confidence", "entry_price", "settle_time_utc", "settle_price", "result", "pnl",
            ])

    print(
        f"=== V5 Dual-Rep Super-Ensemble Paper Trader ===\n"
        f"  Mode         : {mode} ({'1m boundary' if mode == '1m' else f'sub-minute {submin_interval}s flash scan'})\n"
        f"  Loaded Heads : {list(models.keys())}m (5 families/horizon + cross-horizon consensus)\n"
        f"  Threshold    : {threshold*100:.2f}% | Cooldown: {cooldown_sec}s\n"
        f"  CSV Log      : {trades_csv}\n",
        flush=True,
    )

    state = LiveMultiSourceState()
    pending: list[dict] = []
    last_fire_ts: dict[tuple[str, int], float] = {}

    async with aiohttp.ClientSession() as session:
        await bootstrap_history(session, state, proxy)

        while True:
            now = time.time()
            cur_min = int(now // 60)

            # Every new minute, refresh completed bars + external constituents + 1s spot micro + depth/metrics
            if cur_min > state.last_eval_min and (now % 60) >= 1.2:
                state.last_eval_min = cur_min
                try:
                    await asyncio.gather(
                        refresh_binance_core_klines(session, state, proxy, limit=3),
                        refresh_multipair(session, state, proxy, limit=3),
                        refresh_external_constituents(session, state, proxy, limit=4),
                        refresh_1s_spot_micro(session, state, cur_min - 1, proxy),
                        refresh_metrics_and_depth(session, state, proxy),
                    )
                except Exception as e:
                    print(f"[{utc_ts_str(now)}] Minute refresh error: {e}", flush=True)

                if mode == "1m":
                    sigs = evaluate_live_portfolio(models, state, cur_min)
                    for sg in sigs:
                        key = (sg["symbol"], sg["horizon"])
                        if sg["confidence"] >= threshold and (now - last_fire_ts.get(key, 0.0)) >= cooldown_sec:
                            last_fire_ts[key] = now
                            pending.append({
                                **sg,
                                "entry_ts": cur_min * 60.0,
                                "settle_ts": (cur_min + sg["horizon"]) * 60.0,
                            })
                            print(
                                f"[{utc_ts_str(cur_min*60)}] OPEN {sg['symbol']} {sg['horizon']}m {sg['direction']} "
                                f"px={sg['entry_price']:.2f} conf={sg['confidence']*100:.2f}% pending={len(pending)}",
                                flush=True,
                            )
                state.trim(cur_min)

            # In `1s-flash` mode, inject real-time instantaneous indexPrice & markPrice at exact second `now`!
            if mode == "1s-flash" and state.last_eval_min == cur_min:
                try:
                    pi_list = await asyncio.gather(
                        *(rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={s}", proxy, 4.0) for s in SYMBOLS)
                    )
                    for pi in pi_list:
                        sym = pi["symbol"]
                        idx_now = float(pi["indexPrice"])
                        mark_now = float(pi["markPrice"])
                        prem_now = (mark_now / max(idx_now, EPS)) - 1.0
                        state.rows[sym][cur_min]["idx_open"] = idx_now
                        state.rows[sym][cur_min]["prem_open"] = prem_now
                        mk_p = "mk_eth" if sym.startswith("ETH") else "mk_btc"
                        state.mp_rows[cur_min][f"{mk_p}_open"] = mark_now

                    sigs = evaluate_live_portfolio(models, state, cur_min)
                    for sg in sigs:
                        key = (sg["symbol"], sg["horizon"])
                        if sg["confidence"] >= threshold and (now - last_fire_ts.get(key, 0.0)) >= cooldown_sec:
                            last_fire_ts[key] = now
                            pending.append({
                                **sg,
                                "entry_ts": now,
                                "settle_ts": now + sg["horizon"] * 60.0,
                            })
                            print(
                                f"[{utc_ts_str(now)}] FLASH OPEN {sg['symbol']} {sg['horizon']}m {sg['direction']} "
                                f"px={sg['entry_price']:.2f} conf={sg['confidence']*100:.2f}% pending={len(pending)}",
                                flush=True,
                            )
                except Exception:
                    pass

            # Settle matured paper contracts using exact live / historical indexPrice
            if pending:
                still_pending = []
                for tr in pending:
                    if time.time() >= tr["settle_ts"]:
                        try:
                            if mode == "1m":
                                s_min = int(round(tr["settle_ts"] / 60.0))
                                end_px = state.rows[tr["symbol"]].get(s_min, {}).get("idx_open")
                            else:
                                pi = await rest_get(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={tr['symbol']}", proxy, 5.0)
                                end_px = float(pi["indexPrice"])
                        except Exception:
                            end_px = None
                        if end_px is None:
                            still_pending.append(tr)
                            continue
                        payout = PAYOUT_BY_HORIZON[tr["horizon"]]
                        win = (end_px > tr["entry_price"]) if tr["direction"] == "LONG" else (end_px < tr["entry_price"])
                        pnl = STAKE_PER_TRADE * payout if win else -STAKE_PER_TRADE
                        res_str = "WIN" if win else "LOSS"
                        with open(trades_csv, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([
                                utc_ts_str(tr["entry_ts"]), tr["symbol"], tr["horizon"], tr["direction"],
                                f"{tr['prob_up']:.5f}", f"{tr['confidence']:.5f}", f"{tr['entry_price']:.4f}",
                                utc_ts_str(tr["settle_ts"]), f"{end_px:.4f}", res_str, f"{pnl:.2f}",
                            ])
                        print(
                            f"[{utc_ts_str(time.time())}] SETTLE {tr['symbol']} {tr['horizon']}m {tr['direction']} "
                            f"{tr['entry_price']:.2f} -> {end_px:.2f} | {res_str} ({pnl:+.2f})",
                            flush=True,
                        )
                    else:
                        still_pending.append(tr)
                pending = still_pending

            sleep_s = submin_interval if mode == "1s-flash" else max(0.5, ((int(time.time() // 60) + 1) * 60 + 1.3) - time.time())
            await asyncio.sleep(sleep_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["1m", "1s-flash"], default="1m", help="'1m' exact minute-boundary or '1s-flash' sub-minute high-precision scanner")
    parser.add_argument("--threshold", type=float, default=0.598, help="Confidence threshold (0.598 for ~100/d 1m mode; 0.638 for ~70% precision 1s-flash mode)")
    parser.add_argument("--cooldown-sec", type=int, default=120, help="Per-(symbol, horizon) cooldown in seconds")
    parser.add_argument("--submin-interval", type=float, default=3.0, help="Polling interval in seconds for 1s-flash mode")
    parser.add_argument("--only-10m", action="store_true", help="Only trade 10-minute contracts")
    parser.add_argument("--proxy", type=str, default="direct", help="HTTP proxy URL (e.g. http://127.0.0.1:7890) or 'direct'")
    args = parser.parse_args()
    proxy = None if args.proxy.lower() == "direct" else args.proxy
    asyncio.run(run_paper_trader(args.mode, args.threshold, args.cooldown_sec, args.submin_interval, args.only_10m, proxy))


if __name__ == "__main__":
    main()
