"""
Standalone Virgin Blind Vault-2 Downloader (2026-12-09 .. 2026-12-26 UTC, ~18 days).

Downloads all 6 multi-source datasets matching `data/cache/` schema into
`research_v82/vault2_data/` WITHOUT touching existing `data/cache/` files.
STRICT ANTI-SNOOPING: Only builds & verifies data coverage; zero modeling/evaluation here.
"""

from __future__ import annotations

import io
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))

from config import VISION_BASE
from download_data import KLINE_COLS, parse_kline_zip, download_metrics, download_book_depth
from download_spot_1s_micro import PAIRS_FULL, PAIRS_FX, parse_and_agg_1s_zip

OUT_DIR = PROJ_DIR / "research_v82" / "vault2_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2026-12-09"
END_DATE = "2026-12-26"


def make_sess(pool: int = 24) -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


SESSION = make_sess(32)


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            if now < self.next_t:
                wait = self.next_t - now
                self.next_t += self.interval
            else:
                wait = 0.0
                self.next_t = now + self.interval
        if wait > 0:
            time.sleep(wait)


def get_json_retry(sess: requests.Session, url: str, lim: RateLimiter | None = None, tries: int = 6):
    for attempt in range(tries):
        if lim is not None:
            lim.acquire()
        try:
            r = sess.get(url, timeout=15)
            if r.status_code in (429, 418) or r.status_code >= 500:
                time.sleep(0.7 * (attempt + 1))
                continue
            js = r.json()
            if isinstance(js, dict) and str(js.get("code", js.get("retCode", ""))) in ("50011", "429", "10006", "429000", "40015"):
                time.sleep(0.7 * (attempt + 1))
                continue
            return js
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_zip(url: str) -> bytes | None:
    try:
        r = SESSION.get(url, timeout=25)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content
    except Exception:
        return None


def date_list(d0: str, d1: str) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    out = []
    while a <= b:
        out.append(a.isoformat())
        a += timedelta(days=1)
    return out


def dl_daily_klines(symbol: str, market: str, dtype: str, keep_cols: list[str], prefix: str, dates: list[str]) -> pd.DataFrame:
    urls = [
        f"{VISION_BASE}/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{d}.zip"
        if market == "spot"
        else f"{VISION_BASE}/data/futures/um/daily/{dtype}/{symbol}/1m/{symbol}-1m-{d}.zip"
        for d in dates
    ]
    frames = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for raw in ex.map(fetch_zip, urls):
            if raw:
                df = parse_kline_zip(raw, keep_cols)
                if df is not None and len(df) > 0:
                    frames.append(df)
    if not frames:
        raise RuntimeError(f"Empty {symbol} {market} {dtype}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    return out


def dl_funding_rest(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows = []
    cur = start_ms
    while cur < end_ms:
        js = get_json_retry(SESSION, f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={cur}&endTime={end_ms}&limit=1000")
        if not js or not isinstance(js, list):
            break
        for x in js:
            rows.append({
                "calc_time": int(x["fundingTime"]),
                "funding_interval_hours": 8,
                "last_funding_rate": float(x["fundingRate"]),
            })
        nxt = int(js[-1]["fundingTime"]) + 1
        if nxt <= cur or len(js) < 1000:
            break
        cur = nxt
    df = pd.DataFrame(rows).drop_duplicates("calc_time").sort_values("calc_time")
    return df


def build_core_1m(dates: list[str]) -> tuple[pd.RangeIndex, int, int]:
    print("[1/5] Downloading Binance Core 1m + Metrics + BookDepth + Funding...", flush=True)
    grids = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        t0 = time.time()
        df_idx = dl_daily_klines(sym, "futures", "indexPriceKlines", ["open_time", "open", "high", "low", "close"], "idx", dates)
        df_fut = dl_daily_klines(sym, "futures", "klines", ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"], "fut", dates)
        df_spot = dl_daily_klines(sym, "spot", "klines", ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"], "spot", dates)
        df_prem = dl_daily_klines(sym, "futures", "premiumIndexKlines", ["open_time", "open", "high", "low", "close"], "prem", dates)
        df_mark = dl_daily_klines(sym, "futures", "markPriceKlines", ["open_time", "close"], "mark", dates)
        df_met = download_metrics(sym, dates)
        df_dep = download_book_depth(sym, dates)

        m_min, m_max = int(df_idx.index.min()), int(df_idx.index.max())
        grid = pd.DataFrame(index=pd.RangeIndex(m_min, m_max + 1, name="minute"))
        df = grid.join([df_idx, df_fut, df_spot, df_prem, df_mark, df_met, df_dep], how="left")
        met_cols = [c for c in df.columns if c.startswith("met_")]
        dep_cols = [c for c in df.columns if c.startswith("dep_")]
        df[met_cols] = df[met_cols].ffill(limit=15)
        df[dep_cols] = df[dep_cols].ffill(limit=3)
        df["timestamp_utc"] = pd.to_datetime(df.index.values * 60, unit="s", utc=True)
        df.to_parquet(OUT_DIR / f"{sym}_1m.parquet", engine="pyarrow", compression="snappy")

        # Funding from 2026-12-01 through end
        f_start = int(pd.Timestamp("2026-12-01 00:00:00", tz="UTC").timestamp() * 1000)
        f_end = int((m_max + 120) * 60 * 1000)
        df_f = dl_funding_rest(sym, f_start, f_end)
        df_f.to_parquet(OUT_DIR / f"{sym}_funding.parquet", engine="pyarrow", index=False)
        print(f"  [{sym}] {len(df):,} rows ({df['timestamp_utc'].iloc[0]} -> {df['timestamp_utc'].iloc[-1]}), funding={len(df_f)} in {time.time()-t0:.1f}s", flush=True)
        grids.append((m_min, m_max))

    m_min = max(g[0] for g in grids)
    m_max = min(g[1] for g in grids)
    return pd.RangeIndex(m_min, m_max + 1, name="minute"), m_min * 60, m_max * 60


def build_multipair(base_idx: pd.RangeIndex, dates: list[str]) -> None:
    print("[2/5] Downloading Multipair 1m...", flush=True)
    t0 = time.time()
    specs = [
        ("BTCFDUSD",   "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_btcfdusd"),
        ("BTCUSDC",    "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_btcusdc"),
        ("ETHFDUSD",   "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethfdusd"),
        ("ETHUSDC",    "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethusdc"),
        ("ETHBTC",     "spot",    "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "sp_ethbtc"),
        ("BTCUSDC",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_btcusdc"),
        ("ETHUSDC",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_ethusdc"),
        ("SOLUSDT",    "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_sol"),
        ("BTCDOMUSDT", "futures", "klines",          ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"], "fu_btcdom"),
        ("BTCUSDT",    "futures", "markPriceKlines", ["open_time", "open", "high", "low"],                                     "mk_btc"),
        ("ETHUSDT",    "futures", "markPriceKlines", ["open_time", "open", "high", "low"],                                     "mk_eth"),
    ]
    frames = []
    for sym, mkt, dt, cols, pref in specs:
        try:
            df = dl_daily_klines(sym, mkt, dt, cols, pref, dates)
            frames.append(df.reindex(base_idx))
        except Exception as e:
            print(f"  [mp {pref}] warn: {e}", flush=True)
    out = pd.concat(frames, axis=1)
    out.to_parquet(OUT_DIR / "multipair_1m.parquet", engine="pyarrow", compression="snappy")
    print(f"  multipair_1m.parquet: {out.shape} in {time.time()-t0:.1f}s", flush=True)


def build_spot_1s_micro(base_idx: pd.RangeIndex, dates: list[str]) -> None:
    print("[3/5] Downloading Spot 1s Micro -> 1m...", flush=True)
    t0 = time.time()
    frames = []
    for sym, pref, fx_only in [(s, p, False) for s, p in PAIRS_FULL] + [(s, p, True) for s, p in PAIRS_FX]:
        urls = [f"{VISION_BASE}/data/spot/daily/klines/{sym}/1s/{sym}-1s-{d}.zip" for d in dates]
        parts = []
        with ThreadPoolExecutor(max_workers=10) as ex:
            for raw in ex.map(fetch_zip, urls):
                if raw:
                    df = parse_and_agg_1s_zip(raw, pref, fx_only=fx_only)
                    if df is not None and len(df) > 0:
                        parts.append(df)
        if parts:
            d = pd.concat(parts, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
            frames.append(d.reindex(base_idx))
            print(f"  [{pref}] {len(d):,} rows", flush=True)
    out = pd.concat(frames, axis=1).astype(np.float32)
    out.to_parquet(OUT_DIR / "spot_1s_micro_1m.parquet", engine="pyarrow", compression="snappy")
    print(f"  spot_1s_micro_1m.parquet: {out.shape} in {time.time()-t0:.1f}s", flush=True)


def build_external_spot(base_idx: pd.RangeIndex, start_sec: int, end_sec: int) -> None:
    print("[4/5] Downloading 5 External Spot Constituents...", flush=True)
    t0 = time.time()
    sess = make_sess(24)

    def dl_kc(asset: str):
        lim = RateLimiter(16.0)
        step = 1500 * 60
        chunks = [(s, min(s + step - 60, end_sec)) for s in range(start_sec, end_sec + 1, step)]
        rows = []
        for s, e in chunks:
            js = get_json_retry(sess, f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={asset}-USDT&startAt={s}&endAt={e+60}", lim)
            for x in ((js or {}).get("data") or []):
                rows.append((int(x[0]) // 60, float(x[1]), float(x[3]), float(x[4]), float(x[2]), float(x[6])))
        p = f"kc_{asset.lower()}"
        return pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)

    def dl_bs(asset: str):
        lim = RateLimiter(14.0)
        step = 1000 * 60
        chunks = list(range(start_sec, end_sec + 1, step))
        rows = []
        for s in chunks:
            js = get_json_retry(sess, f"https://www.bitstamp.net/api/v2/ohlc/{asset.lower()}usd/?step=60&limit=1000&start={s}", lim)
            for x in (((js or {}).get("data") or {}).get("ohlc") or []):
                rows.append((int(x["timestamp"]) // 60, float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]), float(x["volume"]) * float(x["close"])))
        p = f"bs_{asset.lower()}"
        return pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)

    def dl_cb(asset: str):
        lim = RateLimiter(9.0)
        step = 300 * 60
        chunks = [(s, min(s + step - 60, end_sec)) for s in range(start_sec, end_sec + 1, step)]
        rows = []
        def f1(se):
            s, e = se
            s_iso = datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            e_iso = datetime.fromtimestamp(e, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            js = get_json_retry(sess, f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?granularity=60&start={s_iso}&end={e_iso}", lim)
            return [(int(x[0]) // 60, float(x[3]), float(x[2]), float(x[1]), float(x[4]), float(x[5]) * float(x[4])) for x in js] if isinstance(js, list) else []
        with ThreadPoolExecutor(max_workers=6) as ex:
            for r in ex.map(f1, chunks):
                rows.extend(r)
        p = f"cb_{asset.lower()}"
        return pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)

    def dl_okx(asset: str, lim: RateLimiter):
        step = 300 * 60
        after_list = [min(s + step, end_sec + 60) * 1000 for s in range(start_sec, end_sec + 1, step)]
        rows = []
        def f1(af):
            js = get_json_retry(sess, f"https://www.okx.com/api/v5/market/history-candles?instId={asset}-USDT&bar=1m&after={af}&limit=300", lim)
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7])) for x in ((js or {}).get("data") or [])]
        with ThreadPoolExecutor(max_workers=6) as ex:
            for r in ex.map(f1, after_list):
                rows.extend(r)
        p = f"okx_{asset.lower()}"
        return pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)

    def dl_bg(asset: str, lim: RateLimiter):
        step = 200 * 60
        end_list = [min(s + step - 60, end_sec) * 1000 for s in range(start_sec, end_sec + 1, step)]
        rows = []
        def f1(et):
            js = get_json_retry(sess, f"https://api.bitget.com/api/v2/spot/market/history-candles?symbol={asset}USDT&granularity=1min&endTime={et}&limit=200", lim)
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])) for x in ((js or {}).get("data") or [])]
        with ThreadPoolExecutor(max_workers=8) as ex:
            for r in ex.map(f1, end_list):
                rows.extend(r)
        p = f"bg_{asset.lower()}"
        return pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)

    okx_lim = RateLimiter(9.0)
    bg_lim = RateLimiter(16.0)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [
            ex.submit(dl_kc, "BTC"), ex.submit(dl_kc, "ETH"),
            ex.submit(dl_bs, "BTC"), ex.submit(dl_bs, "ETH"),
            ex.submit(dl_okx, "BTC", okx_lim), ex.submit(dl_okx, "ETH", okx_lim),
            ex.submit(dl_bg, "BTC", bg_lim), ex.submit(dl_bg, "ETH", bg_lim),
        ]
        cb_b = dl_cb("BTC")
        cb_e = dl_cb("ETH")
        dfs = [cb_b, cb_e] + [f.result() for f in futs]

    merged = pd.DataFrame(index=base_idx)
    for d in dfs:
        al = d.reindex(base_idx).ffill(limit=5)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)
    merged.to_parquet(OUT_DIR / "external_spot_1m.parquet", engine="pyarrow", compression="snappy")
    cov = {c: round(float(merged[c].notna().mean() * 100.0), 1) for c in merged.columns if c.endswith("_close")}
    print(f"  external_spot_1m.parquet: {merged.shape} in {time.time()-t0:.1f}s | cov={cov}", flush=True)


def build_v7_cross_venue(base_idx: pd.RangeIndex, start_sec: int, end_sec: int) -> None:
    print("[5/5] Downloading V7 Cross-Venue (Bybit + OKX Swap + CB USDT + Deribit DVOL)...", flush=True)
    t0 = time.time()
    sess = make_sess(24)

    def dl_byb():
        lim = RateLimiter(16.0)
        step = 1000 * 60
        chunks = [(s, min(s + step - 60, end_sec)) for s in range(start_sec, end_sec + 1, step)]
        specs = [
            ("byb_spot_btc",  "https://api.bybit.com/v5/market/kline?category=spot&symbol=BTCUSDT&interval=1", True),
            ("byb_spot_eth",  "https://api.bybit.com/v5/market/kline?category=spot&symbol=ETHUSDT&interval=1", True),
            ("byb_perp_btc",  "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1", True),
            ("byb_perp_eth",  "https://api.bybit.com/v5/market/kline?category=linear&symbol=ETHUSDT&interval=1", True),
            ("byb_prem_btc",  "https://api.bybit.com/v5/market/premium-index-price-kline?category=linear&symbol=BTCUSDT&interval=1", False),
            ("byb_prem_eth",  "https://api.bybit.com/v5/market/premium-index-price-kline?category=linear&symbol=ETHUSDT&interval=1", False),
        ]
        out = []
        for tag, burl, has_v in specs:
            rows = []
            for s, e in chunks:
                js = get_json_retry(sess, f"{burl}&start={s*1000}&end={e*1000}&limit=1000", lim)
                for x in (((js or {}).get("result") or {}).get("list") or []):
                    if has_v:
                        rows.append((int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])))
                    else:
                        rows.append((int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4])))
            cols = ["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close"] + ([f"{tag}_qv"] if has_v else [])
            out.append(pd.DataFrame(rows, columns=cols).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32))
        return out

    def dl_okx_swap():
        lim = RateLimiter(9.0)
        step = 300 * 60
        after_list = [min(s + step, end_sec + 60) * 1000 for s in range(start_sec, end_sec + 1, step)]
        out = []
        for asset in ("BTC", "ETH"):
            tag = f"okx_swap_{asset.lower()}"
            rows = []
            def f1(af):
                js = get_json_retry(sess, f"https://www.okx.com/api/v5/market/history-candles?instId={asset}-USDT-SWAP&bar=1m&after={af}&limit=300", lim)
                return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7])) for x in ((js or {}).get("data") or [])]
            with ThreadPoolExecutor(max_workers=6) as ex:
                for r in ex.map(f1, after_list):
                    rows.extend(r)
            out.append(pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32))
        return out

    def dl_cb_usdt():
        lim = RateLimiter(9.0)
        step = 300 * 60
        chunks = [(s, min(s + step - 60, end_sec)) for s in range(start_sec, end_sec + 1, step)]
        out = []
        for asset in ("BTC", "ETH"):
            tag = f"cb_usdt_{asset.lower()}"
            rows = []
            def f1(se):
                s, e = se
                s_iso = datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                e_iso = datetime.fromtimestamp(e, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                js = get_json_retry(sess, f"https://api.exchange.coinbase.com/products/{asset}-USDT/candles?granularity=60&start={s_iso}&end={e_iso}", lim)
                return [(int(x[0]) // 60, float(x[3]), float(x[2]), float(x[1]), float(x[4]), float(x[5]) * float(x[4])) for x in js] if isinstance(js, list) else []
            with ThreadPoolExecutor(max_workers=6) as ex:
                for r in ex.map(f1, chunks):
                    rows.extend(r)
            out.append(pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32))
        return out

    def dl_dvol():
        lim = RateLimiter(5.0)
        out = []
        for asset in ("BTC", "ETH"):
            tag = f"dvol_{asset.lower()}"
            rows = []
            cur_ms = (start_sec - 7200) * 1000
            end_ms = (end_sec + 3600) * 1000
            js = get_json_retry(sess, f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={asset}&start_timestamp={cur_ms}&end_timestamp={end_ms}&resolution=3600", lim)
            for x in (((js or {}).get("result") or {}).get("data") or []):
                comp_min = (int(x[0]) // 60000) + 59
                rows.append((comp_min, float(x[4]), float(x[2]) - float(x[3])))
            out.append(pd.DataFrame(rows, columns=["minute", f"{tag}_close", f"{tag}_hl"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32))
        return out

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_b = ex.submit(dl_byb)
        f_o = ex.submit(dl_okx_swap)
        f_c = ex.submit(dl_cb_usdt)
        f_d = ex.submit(dl_dvol)
        dfs = f_b.result() + f_o.result() + f_c.result() + f_d.result()

    grid = pd.DataFrame(index=base_idx)
    out = grid.join(dfs, how="left")
    dvol_cols = [c for c in out.columns if c.startswith("dvol_")]
    other_cols = [c for c in out.columns if c not in dvol_cols]
    out[dvol_cols] = out[dvol_cols].ffill(limit=180)
    out[other_cols] = out[other_cols].ffill(limit=5)
    out = out.astype(np.float32)
    out.to_parquet(OUT_DIR / "v7_cross_venue_1m.parquet", engine="pyarrow", compression="snappy")
    cov = {c: round(float(out[c].notna().mean() * 100.0), 1) for c in out.columns if c.endswith("_close")}
    print(f"  v7_cross_venue_1m.parquet: {out.shape} in {time.time()-t0:.1f}s | cov={cov}", flush=True)


def main():
    t_all = time.time()
    dates = date_list(START_DATE, END_DATE)
    print(f"=== Vault-2 Virgin Blind Downloader ({START_DATE} .. {END_DATE}, {len(dates)} days) ===", flush=True)
    base_idx, start_sec, end_sec = build_core_1m(dates)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(build_multipair, base_idx, dates),
            ex.submit(build_spot_1s_micro, base_idx, dates),
            ex.submit(build_external_spot, base_idx, start_sec, end_sec),
            ex.submit(build_v7_cross_venue, base_idx, start_sec, end_sec),
        ]
        for f in futs:
            f.result()
    print(f"=== VAULT-2 DOWNLOAD COMPLETE ({len(base_idx):,} min) in {time.time()-t_all:.1f}s [SEALED] ===", flush=True)


if __name__ == "__main__":
    main()
