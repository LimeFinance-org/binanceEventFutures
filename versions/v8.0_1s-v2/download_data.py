"""
High-speed multi-threaded Binance Vision historical downloader & 1-minute Parquet builder.

Downloads for BTCUSDT & ETHUSDT:
  1. indexPriceKlines (1m)   - exact Binance Event Contract settlement price
  2. futures klines (1m)     - OHLCV, trade count, taker buy base/quote volume (= exact 1m aggTrades)
  3. spot klines (1m)        - Binance Spot OHLCV, trade count, taker buy volume
  4. premiumIndexKlines (1m) - perpetual vs index price premium/basis
  5. markPriceKlines (1m)    - mark price 1m OHLC
  6. metrics (5m daily)      - OI, OI value, top-trader & global L/S ratios, taker L/S ratio
  7. bookDepth (daily)       - 12-level orderbook depth (+-0.2%, +-1%, +-2%, +-3%, +-4%, +-5%)

Timestamp alignment (ZERO LOOKAHEAD GUARANTEE):
  - All 1-minute kline rows are indexed by their open_time minute `m` (covering [m, m+1)).
  - At decision time `t` (start of minute `t`, entry price = index_open[t]),
    ONLY rows with index <= t - 1 are visible!
  - `metrics` row with `create_time = T` covers [T, T+5) and is finalized at `T + 5`
    (verified empirically: corr=0.999976 with [T, T+5) taker vol and MAD=$7.23 vs close[T+4]).
    We store `metrics` at index `T + 4` (the last minute of the completed 5m bucket, closing at T+5:00),
    so reading at `t - 1` strictly sees ONLY completed 5m buckets (create_time <= t - 5)!
  - `bookDepth` rows with timestamp in minute `m` (e.g. m:00:02, m:00:31) take the LAST snapshot
    strictly within minute `m` (<= m:59:59) and store it at index `m`, so reading at `t - 1`
    strictly precedes decision time `t:00:00`!
"""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    CACHE_DIR,
    DAILY_END,
    DAILY_START,
    DEC_DAILY_DATES,
    MONTHS_TO_DOWNLOAD,
    SYMBOLS,
    VISION_BASE,
)

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "count", "taker_buy_volume",
    "taker_buy_quote_volume", "ignore",
]


def make_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # Direct access to CloudFront / S3 (bypass broken local HTTPS proxy)
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = make_session()


def fetch_zip_bytes(url: str) -> bytes | None:
    try:
        r = SESSION.get(url, timeout=25)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content
    except Exception:
        return None


def parse_kline_zip(raw: bytes, keep_cols: list[str]) -> pd.DataFrame | None:
    if not raw:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            head = f.readline().decode("utf-8", errors="ignore")
            has_header = "open_time" in head.lower()
        with z.open(name) as f:
            if has_header:
                df = pd.read_csv(f, usecols=keep_cols)
            else:
                col_idx = [KLINE_COLS.index(c) for c in keep_cols]
                df = pd.read_csv(f, header=None, usecols=col_idx, names=keep_cols)
    ot = df["open_time"].astype(np.int64)
    # Normalize microseconds (Spot 2025+) -> milliseconds -> minute epoch
    ot = np.where(ot > 10**14, ot // 1000, ot)
    df["minute"] = (ot // 60000).astype(np.int64)
    df = df.drop(columns=["open_time"])
    for c in df.columns:
        if c != "minute":
            df[c] = df[c].astype(np.float32)
    return df


def download_kline_series(symbol: str, market: str, dtype: str, keep_cols: list[str], prefix: str) -> pd.DataFrame:
    urls = []
    if market == "spot":
        for m in MONTHS_TO_DOWNLOAD:
            urls.append(f"{VISION_BASE}/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{m}.zip")
        for d in DEC_DAILY_DATES:
            urls.append(f"{VISION_BASE}/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{d}.zip")
    else:
        for m in MONTHS_TO_DOWNLOAD:
            urls.append(f"{VISION_BASE}/data/futures/um/monthly/{dtype}/{symbol}/1m/{symbol}-1m-{m}.zip")
        for d in DEC_DAILY_DATES:
            urls.append(f"{VISION_BASE}/data/futures/um/daily/{dtype}/{symbol}/1m/{symbol}-1m-{d}.zip")

    frames = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_zip_bytes, u): u for u in urls}
        for fut in as_completed(futs):
            raw = fut.result()
            if raw:
                df = parse_kline_zip(raw, keep_cols)
                if df is not None and len(df) > 0:
                    frames.append(df)

    if not frames:
        raise RuntimeError(f"No data downloaded for {symbol} {market} {dtype}")
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["minute"]).sort_values("minute").set_index("minute")
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    return out


def date_range_strs(start_str: str, end_str: str) -> list[str]:
    d0 = date.fromisoformat(start_str)
    d1 = date.fromisoformat(end_str)
    res = []
    cur = d0
    while cur <= d1:
        res.append(cur.isoformat())
        cur += timedelta(days=1)
    return res


def download_metrics(symbol: str, dates: list[str]) -> pd.DataFrame:
    urls = [f"{VISION_BASE}/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip" for d in dates]

    def fetch_and_parse(url: str) -> pd.DataFrame | None:
        raw = fetch_zip_bytes(url)
        if not raw:
            return None
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        if len(df) == 0:
            return None
        ts_sec = pd.to_datetime(df["create_time"], utc=True).astype("datetime64[s, UTC]").astype(np.int64)
        # CRITICAL ANTI-LEAKAGE SHIFT:
        # create_time = T covers [T, T+5m) and finishes at T+5:00 (= end of minute T+4).
        # Storing at index T+4 ensures features at decision time t (reading t-1) ONLY see
        # completed 5m buckets where create_time <= t-5!
        df["minute"] = (ts_sec // 60) + 4
        cols = [
            "sum_open_interest",
            "sum_open_interest_value",
            "count_toptrader_long_short_ratio",
            "sum_toptrader_long_short_ratio",
            "count_long_short_ratio",
            "sum_taker_long_short_vol_ratio",
        ]
        out = df[["minute"] + cols].copy()
        for c in cols:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
        return out

    frames = []
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(fetch_and_parse, u) for u in urls]
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None:
                frames.append(df)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["minute"], keep="last").sort_values("minute").set_index("minute")
    out.columns = [
        "met_oi", "met_oi_val", "met_top_acct_ls", "met_top_pos_ls", "met_global_ls", "met_taker_ls"
    ]
    return out


def download_book_depth(symbol: str, dates: list[str]) -> pd.DataFrame:
    urls = [f"{VISION_BASE}/data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{d}.zip" for d in dates]
    pct_map = {
        -5.0: "bid50", -4.0: "bid40", -3.0: "bid30", -2.0: "bid20", -1.0: "bid10", -0.2: "bid02",
         0.2: "ask02",  1.0: "ask10",  2.0: "ask20",  3.0: "ask30",  4.0: "ask40",  5.0: "ask50",
    }

    def fetch_and_parse(url: str) -> pd.DataFrame | None:
        raw = fetch_zip_bytes(url)
        if not raw:
            return None
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]), usecols=["timestamp", "percentage", "notional"])
        if len(df) == 0:
            return None
        ts_sec = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[s, UTC]").astype(np.int64)
        df["minute"] = ts_sec // 60
        df["col"] = df["percentage"].round(1).map(pct_map)
        df = df.dropna(subset=["col"])
        # Keep the LAST snapshot inside each minute m (still strictly < (m+1):00:00)
        df = df.drop_duplicates(subset=["minute", "col"], keep="last")
        piv = df.pivot(index="minute", columns="col", values="notional")
        piv = piv.astype(np.float32)
        return piv

    frames = []
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(fetch_and_parse, u) for u in urls]
        for fut in as_completed(futs):
            df = fut.result()
            if df is not None:
                frames.append(df)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.columns = [f"dep_{c}" for c in out.columns]
    return out


def build_symbol_parquet(symbol: str, force: bool = False) -> Path:
    out_path = CACHE_DIR / f"{symbol}_1m.parquet"
    if out_path.exists() and not force:
        print(f"[{symbol}] Cached parquet exists: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path

    t0 = time.time()
    dates = date_range_strs(DAILY_START, DAILY_END)
    print(f"[{symbol}] Downloading 1m klines (index, futures, spot, premium, mark)...")
    df_idx = download_kline_series(symbol, "futures", "indexPriceKlines", ["open_time", "open", "high", "low", "close"], "idx")
    print(f"[{symbol}]   indexPriceKlines: {len(df_idx):,} rows ({time.time() - t0:.1f}s)")

    df_fut = download_kline_series(
        symbol, "futures", "klines",
        ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"],
        "fut",
    )
    print(f"[{symbol}]   futures klines  : {len(df_fut):,} rows ({time.time() - t0:.1f}s)")

    df_spot = download_kline_series(
        symbol, "spot", "klines",
        ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"],
        "spot",
    )
    print(f"[{symbol}]   spot klines     : {len(df_spot):,} rows ({time.time() - t0:.1f}s)")

    df_prem = download_kline_series(symbol, "futures", "premiumIndexKlines", ["open_time", "open", "high", "low", "close"], "prem")
    print(f"[{symbol}]   premiumIndex    : {len(df_prem):,} rows ({time.time() - t0:.1f}s)")

    df_mark = download_kline_series(symbol, "futures", "markPriceKlines", ["open_time", "close"], "mark")
    print(f"[{symbol}]   markPrice       : {len(df_mark):,} rows ({time.time() - t0:.1f}s)")

    print(f"[{symbol}] Downloading {len(dates)} days of 5m metrics...")
    df_met = download_metrics(symbol, dates)
    print(f"[{symbol}]   metrics         : {len(df_met):,} rows ({time.time() - t0:.1f}s)")

    print(f"[{symbol}] Downloading {len(dates)} days of 12-level bookDepth...")
    df_dep = download_book_depth(symbol, dates)
    print(f"[{symbol}]   bookDepth       : {len(df_dep):,} rows ({time.time() - t0:.1f}s)")

    # Build contiguous 1-minute grid aligned on indexPriceKlines
    m_min, m_max = int(df_idx.index.min()), int(df_idx.index.max())
    grid = pd.DataFrame(index=pd.RangeIndex(m_min, m_max + 1, name="minute"))
    df = grid.join([df_idx, df_fut, df_spot, df_prem, df_mark, df_met, df_dep], how="left")

    # Forward-fill strictly within causal tolerance limits (no backward fill!)
    met_cols = [c for c in df.columns if c.startswith("met_")]
    dep_cols = [c for c in df.columns if c.startswith("dep_")]
    df[met_cols] = df[met_cols].ffill(limit=15)
    df[dep_cols] = df[dep_cols].ffill(limit=3)

    # Save with timestamps
    df["timestamp_utc"] = pd.to_datetime(df.index.values * 60, unit="s", utc=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy")
    print(f"[{symbol}] Saved {len(df):,} rows x {df.shape[1]} cols -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    return out_path


def download_funding_rates(symbol: str, force: bool = False) -> Path:
    out_path = CACHE_DIR / f"{symbol}_funding.parquet"
    if out_path.exists() and not force:
        return out_path
    frames = []
    for m in MONTHS_TO_DOWNLOAD:
        raw = fetch_zip_bytes(f"{VISION_BASE}/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip")
        if raw:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                frames.append(pd.read_csv(z.open(z.namelist()[0])))
    if frames:
        df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["calc_time"]).sort_values("calc_time")
        df.to_parquet(out_path, engine="pyarrow", index=False)
        print(f"[{symbol}] Saved funding rates: {len(df):,} rows -> {out_path}")
    return out_path


def main():
    for sym in SYMBOLS:
        build_symbol_parquet(sym, force=False)
        download_funding_rates(sym, force=False)


if __name__ == "__main__":
    main()
