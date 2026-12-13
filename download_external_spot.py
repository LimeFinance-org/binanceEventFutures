"""
High-speed concurrent historical 1m candle downloader for Binance Index Price constituent spot exchanges:
  1. Coinbase  (BTC-USD, ETH-USD)     - 300 bars/req
  2. OKX       (BTC-USDT, ETH-USDT)   - 300 bars/req (rate-limited to ~9.5 req/s)
  3. KuCoin    (BTC-USDT, ETH-USDT)   - 1500 bars/req
  4. Bitstamp  (btcusd, ethusd)       - 1000 bars/req
  5. Bitget    (BTCUSDT, ETHUSDT)     - 200 bars/req (rate-limited to ~16 req/s)

Timestamp Verification (Empirically Verified):
  All 5 exchanges index 1m candles [m, m+1) by exact opening minute `m = ts_sec // 60`
  (corr(shift=0) = 0.983..0.997 with Binance spot_close, vs -0.07 at shift=+-1).
  At decision time `t:00:00.000`, feature builder MUST strictly read `<= t - 1` (`.shift(1)`).
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config import CACHE_DIR

PART_DIR = CACHE_DIR / "ext_parts"
PART_DIR.mkdir(parents=True, exist_ok=True)
OUT_PARQUET = CACHE_DIR / "external_spot_1m.parquet"

START_SEC = int(pd.Timestamp("2025-12-01 00:00:00", tz="UTC").timestamp())
END_SEC = int(pd.Timestamp("2026-12-08 23:59:00", tz="UTC").timestamp())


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


def make_sess(pool: int = 24) -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


def get_json_retry(sess: requests.Session, url: str, limiter: RateLimiter | None = None, tries: int = 6):
    for attempt in range(tries):
        if limiter is not None:
            limiter.acquire()
        try:
            r = sess.get(url, timeout=12)
            if r.status_code == 429:
                time.sleep(0.8 * (attempt + 1))
                continue
            if r.status_code >= 500:
                time.sleep(0.5 * (attempt + 1))
                continue
            js = r.json()
            # OKX / Bitget / KuCoin rate limit codes inside JSON
            if isinstance(js, dict):
                code = str(js.get("code", ""))
                if code in ("50011", "429", "429000", "40015"):
                    time.sleep(0.8 * (attempt + 1))
                    continue
            return js
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def download_kucoin(asset: str) -> pd.DataFrame:
    part = PART_DIR / f"kc_{asset}.parquet"
    if part.exists():
        print(f"[KuCoin {asset}] Loaded cached part.", flush=True)
        return pd.read_parquet(part)
    t0 = time.time()
    sym = f"{asset}-USDT"
    sess = make_sess(16)
    lim = RateLimiter(18.0)
    step = 1500 * 60
    chunks = [(s, min(s + step - 60, END_SEC)) for s in range(START_SEC, END_SEC + 1, step)]
    rows = []

    def fetch(se):
        s, e = se
        url = f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={sym}&startAt={s}&endAt={e + 60}"
        js = get_json_retry(sess, url, lim)
        if not js or not isinstance(js, dict) or not js.get("data"):
            return []
        # [time, open, close, high, low, volume, turnover]
        return [(int(x[0]) // 60, float(x[1]), float(x[3]), float(x[4]), float(x[2]), float(x[6])) for x in js["data"]]

    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(fetch, chunks):
            rows.extend(res)
    p = f"kc_{asset.lower()}"
    df = pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"])
    df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
    df.to_parquet(part)
    print(f"[KuCoin {asset}] Done: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def download_bitstamp(asset: str) -> pd.DataFrame:
    part = PART_DIR / f"bs_{asset}.parquet"
    if part.exists():
        print(f"[Bitstamp {asset}] Loaded cached part.", flush=True)
        return pd.read_parquet(part)
    t0 = time.time()
    pair = f"{asset.lower()}usd"
    sess = make_sess(16)
    lim = RateLimiter(15.0)
    step = 1000 * 60
    chunks = list(range(START_SEC, END_SEC + 1, step))
    rows = []

    def fetch(s):
        url = f"https://www.bitstamp.net/api/v2/ohlc/{pair}/?step=60&limit=1000&start={s}"
        js = get_json_retry(sess, url, lim)
        if not js or not isinstance(js, dict):
            return []
        ohlc = (js.get("data") or {}).get("ohlc") or []
        return [
            (int(x["timestamp"]) // 60, float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]), float(x["volume"]) * float(x["close"]))
            for x in ohlc
        ]

    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(fetch, chunks):
            rows.extend(res)
    p = f"bs_{asset.lower()}"
    df = pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"])
    df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
    df.to_parquet(part)
    print(f"[Bitstamp {asset}] Done: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def download_coinbase(asset: str) -> pd.DataFrame:
    part = PART_DIR / f"cb_{asset}.parquet"
    if part.exists():
        print(f"[Coinbase {asset}] Loaded cached part.", flush=True)
        return pd.read_parquet(part)
    t0 = time.time()
    prod = f"{asset}-USD"
    sess = make_sess(16)
    lim = RateLimiter(9.5)  # Coinbase public endpoint ~10 req/s total across BTC+ETH
    step = 300 * 60
    chunks = [(s, min(s + step - 60, END_SEC)) for s in range(START_SEC, END_SEC + 1, step)]
    rows = []

    def fetch(se):
        s, e = se
        s_iso = datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        e_iso = datetime.fromtimestamp(e, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        url = f"https://api.exchange.coinbase.com/products/{prod}/candles?granularity=60&start={s_iso}&end={e_iso}"
        js = get_json_retry(sess, url, lim)
        if not js or not isinstance(js, list):
            return []
        # [time, low, high, open, close, volume]
        return [(int(x[0]) // 60, float(x[3]), float(x[2]), float(x[1]), float(x[4]), float(x[5]) * float(x[4])) for x in js]

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch, c) for c in chunks]
        done_n = 0
        for f in as_completed(futs):
            rows.extend(f.result())
            done_n += 1
            if done_n % 600 == 0:
                print(f"  [Coinbase {asset}] {done_n}/{len(chunks)} chunks ({time.time()-t0:.0f}s)", flush=True)

    p = f"cb_{asset.lower()}"
    df = pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"])
    df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
    df.to_parquet(part)
    print(f"[Coinbase {asset}] Done: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def download_okx_both(limiter: RateLimiter) -> list[pd.DataFrame]:
    out = []
    sess = make_sess(16)
    for asset in ("BTC", "ETH"):
        part = PART_DIR / f"okx_{asset}.parquet"
        if part.exists():
            print(f"[OKX {asset}] Loaded cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        inst = f"{asset}-USDT"
        step = 300 * 60
        # OKX `after=T_ms` returns up to 300 bars strictly older than T_ms
        after_list = [min(s + step, END_SEC + 60) * 1000 for s in range(START_SEC, END_SEC + 1, step)]
        rows = []

        def fetch(af_ms):
            url = f"https://www.okx.com/api/v5/market/history-candles?instId={inst}&bar=1m&after={af_ms}&limit=300"
            js = get_json_retry(sess, url, limiter)
            if not js or not isinstance(js, dict) or not js.get("data"):
                return []
            # [ts_ms, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7])) for x in js["data"]]

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(fetch, a) for a in after_list]
            done_n = 0
            for f in as_completed(futs):
                rows.extend(f.result())
                done_n += 1
                if done_n % 600 == 0:
                    print(f"  [OKX {asset}] {done_n}/{len(after_list)} chunks ({time.time()-t0:.0f}s)", flush=True)

        p = f"okx_{asset.lower()}"
        df = pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[OKX {asset}] Done: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def download_bitget_both(limiter: RateLimiter) -> list[pd.DataFrame]:
    out = []
    sess = make_sess(16)
    for asset in ("BTC", "ETH"):
        part = PART_DIR / f"bg_{asset}.parquet"
        if part.exists():
            print(f"[Bitget {asset}] Loaded cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        sym = f"{asset}USDT"
        step = 200 * 60
        end_list = [min(s + step - 60, END_SEC) * 1000 for s in range(START_SEC, END_SEC + 1, step)]
        rows = []

        def fetch(et_ms):
            url = f"https://api.bitget.com/api/v2/spot/market/history-candles?symbol={sym}&granularity=1min&endTime={et_ms}&limit=200"
            js = get_json_retry(sess, url, limiter)
            if not js or not isinstance(js, dict) or not js.get("data"):
                return []
            # [ts_ms, open, high, low, close, baseVol, usdtVol, quoteVol]
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])) for x in js["data"]]

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(fetch, e) for e in end_list]
            done_n = 0
            for f in as_completed(futs):
                rows.extend(f.result())
                done_n += 1
                if done_n % 900 == 0:
                    print(f"  [Bitget {asset}] {done_n}/{len(end_list)} chunks ({time.time()-t0:.0f}s)", flush=True)

        p = f"bg_{asset.lower()}"
        df = pd.DataFrame(rows, columns=["minute", f"{p}_open", f"{p}_high", f"{p}_low", f"{p}_close", f"{p}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[Bitget {asset}] Done: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def main():
    t_all = time.time()
    df_ref = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["timestamp_utc"])
    base_idx = df_ref.index

    okx_lim = RateLimiter(9.2)     # OKX global IP limit: 20 req / 2s = 10 req/s
    bg_lim = RateLimiter(17.5)     # Bitget global IP limit: 20 req / 1s

    # Run all 5 independent exchange pipelines concurrently!
    with ThreadPoolExecutor(max_workers=6) as outer:
        f_kc_b = outer.submit(download_kucoin, "BTC")
        f_kc_e = outer.submit(download_kucoin, "ETH")
        f_bs_b = outer.submit(download_bitstamp, "BTC")
        f_bs_e = outer.submit(download_bitstamp, "ETH")
        f_okx = outer.submit(download_okx_both, okx_lim)
        f_bg = outer.submit(download_bitget_both, bg_lim)

        # Coinbase sequentially per symbol so shared IP stays <= 9.5 req/s
        df_cb_b = download_coinbase("BTC")
        df_cb_e = download_coinbase("ETH")

        dfs = [
            df_cb_b, df_cb_e,
            f_kc_b.result(), f_kc_e.result(),
            f_bs_b.result(), f_bs_e.result(),
            *f_okx.result(),
            *f_bg.result(),
        ]

    merged = pd.DataFrame(index=base_idx)
    for d in dfs:
        al = d.reindex(base_idx).ffill(limit=5)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)

    merged.to_parquet(OUT_PARQUET)
    mb = OUT_PARQUET.stat().st_size / 1e6
    print(f"\nALL 5 EXTERNAL EXCHANGES SAVED -> {OUT_PARQUET} | shape={merged.shape} ({mb:.1f} MB) in {time.time()-t_all:.1f}s", flush=True)
    for col in [c for c in merged.columns if c.endswith("_close")]:
        cov = merged[col].notna().mean() * 100.0
        print(f"  Coverage {col:16s}: {cov:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
