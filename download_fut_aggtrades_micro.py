"""
Numba + PyArrow Tick-Level Futures `aggTrades` Microstructure Extractor (`data.binance.vision`).

Streams `futures/um/{monthly,daily}/aggTrades/{BTCUSDT,ETHUSDT}` (2025-12-01 .. 2026-12-08)
and aggregates every millisecond tick strictly inside minute `m = transact_time_ms // 60000`
(`0 <= ms_in_min <= 59999`). When `features.py` applies `.shift(1)`, decision time `t:00:00.000`
sees ONLY ticks with `transact_time_ms < t * 60000` (100.000% zero lookahead!).

Extracted tick features per minute `m`:
  - `last_px`: exact millisecond last futures trade price before `(m+1):00:00.000`
  - `ret_last3s`, `ret_last5s`, `ret_last10s`, `ret_last15s`: sub-minute price velocity into `:00`
  - `flow_last3s`, `flow_last5s`, `flow_last15s`: sub-minute aggressive orderflow imbalance
  - `qv_last5s_share`: volume burstiness in final 5 seconds
  - `whale_flow` (>= $100k single aggTrade), `mid_flow` ($10k-$100k), `retail_flow` (< $1k)
  - `whale_qv_share`: institutional whale participation share
  - `max_sweep_logr`: log((max_buy_usd + 1000) / (max_sell_usd + 1000)) liquidation/sweep asymmetry
"""

import io
import gc
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import CACHE_DIR, DEC_DAILY_DATES, MONTHS_TO_DOWNLOAD, VISION_BASE

PART_AGG_DIR = CACHE_DIR / "fut_agg_parts"
PART_AGG_DIR.mkdir(parents=True, exist_ok=True)
OUT_AGG_PARQUET = CACHE_DIR / "fut_aggtrades_micro_1m.parquet"


@nb.njit(cache=True)
def aggregate_ticks_numba(
    ts_ms: np.ndarray,
    px: np.ndarray,
    qty: np.ndarray,
    is_bm: np.ndarray,
    min_start: int,
    n_min: int,
) -> np.ndarray:
    # Output columns (14):
    # 0: last_px, 1: px_45s, 2: px_50s, 3: px_55s, 4: px_57s
    # 5: qv_tot, 6: sg_last3s, 7: qv_last3s, 8: sg_last5s, 9: qv_last5s, 10: sg_last15s, 11: qv_last15s
    # 12: whale_sg, 13: whale_qv, 14: mid_sg, 15: mid_qv, 16: ret_sg, 17: ret_qv
    # 18: max_buy_usd, 19: max_sell_usd
    out = np.zeros((n_min, 20), dtype=np.float64)
    cur_px = px[0] if len(px) > 0 else 0.0

    for i in range(len(ts_ms)):
        t = ts_ms[i]
        m = int(t // 60000) - min_start
        if m < 0 or m >= n_min:
            continue
        ms = int(t % 60000)
        p = px[i]
        usd = p * qty[i]
        sg = -usd if is_bm[i] else usd

        out[m, 0] = p
        if ms < 45000:
            out[m, 1] = p
        if ms < 50000:
            out[m, 2] = p
        if ms < 55000:
            out[m, 3] = p
        if ms < 57000:
            out[m, 4] = p

        out[m, 5] += usd
        if ms >= 57000:
            out[m, 6] += sg
            out[m, 7] += usd
        if ms >= 55000:
            out[m, 8] += sg
            out[m, 9] += usd
        if ms >= 45000:
            out[m, 10] += sg
            out[m, 11] += usd

        if usd >= 100000.0:
            out[m, 12] += sg
            out[m, 13] += usd
        elif usd >= 10000.0:
            out[m, 14] += sg
            out[m, 15] += usd
        elif usd < 1000.0:
            out[m, 16] += sg
            out[m, 17] += usd

        if not is_bm[i]:
            if usd > out[m, 18]:
                out[m, 18] = usd
        else:
            if usd > out[m, 19]:
                out[m, 19] = usd

    # Causal forward-fill of milestone prices inside/across minutes
    for m in range(n_min):
        if out[m, 1] > 0.0:
            cur_px = out[m, 1]
        else:
            out[m, 1] = cur_px

        if out[m, 2] > 0.0:
            cur_px = out[m, 2]
        else:
            out[m, 2] = cur_px

        if out[m, 3] > 0.0:
            cur_px = out[m, 3]
        else:
            out[m, 3] = cur_px

        if out[m, 4] > 0.0:
            cur_px = out[m, 4]
        else:
            out[m, 4] = cur_px

        if out[m, 0] > 0.0:
            cur_px = out[m, 0]
        else:
            out[m, 0] = cur_px

    return out


def make_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    retry = Retry(total=4, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    s.mount("https://", ad)
    return s


SESSION = make_session()
EPS = 1e-12


def process_one_zip(sym: str, pref: str, tag: str, url: str) -> pd.DataFrame | None:
    part = PART_AGG_DIR / f"{sym}_{tag}.parquet"
    if part.exists():
        return pd.read_parquet(part)

    t0 = time.time()
    r = SESSION.get(url, timeout=180)
    if r.status_code != 200:
        print(f"  WARN {r.status_code} for {url}", flush=True)
        return None
    raw = r.content
    mb = len(raw) / 1e6

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        nm = z.namelist()[0]
        with z.open(nm) as f:
            first = f.readline().decode("utf-8", errors="ignore").lower()
            has_hdr = "price" in first or "transact" in first
        col_names = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
        ro = pv.ReadOptions(column_names=col_names, skip_rows=1 if has_hdr else 0, block_size=1 << 24)
        co = pv.ConvertOptions(
            include_columns=["price", "quantity", "transact_time", "is_buyer_maker"],
            column_types={
                "price": pa.float64(),
                "quantity": pa.float64(),
                "transact_time": pa.int64(),
                "is_buyer_maker": pa.bool_(),
            },
        )
        with z.open(nm) as f:
            tbl = pv.read_csv(f, read_options=ro, convert_options=co)

    del raw
    ts_ms = tbl["transact_time"].to_numpy()
    # Normalize microseconds if ever present
    if len(ts_ms) > 0 and ts_ms[0] > 10**14:
        ts_ms = ts_ms // 1000
    px = tbl["price"].to_numpy()
    qty = tbl["quantity"].to_numpy()
    is_bm = tbl["is_buyer_maker"].to_numpy()
    n_rows = len(ts_ms)
    del tbl

    # Ensure monotonic order for milestone tracking
    if n_rows > 1 and np.any(ts_ms[1:] < ts_ms[:-1]):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms, px, qty, is_bm = ts_ms[order], px[order], qty[order], is_bm[order]

    min_s = int(ts_ms.min() // 60000)
    min_e = int(ts_ms.max() // 60000)
    n_min = min_e - min_s + 1
    agg = aggregate_ticks_numba(ts_ms, px, qty, is_bm, min_s, n_min)
    del ts_ms, px, qty, is_bm
    gc.collect()

    minutes = np.arange(min_s, min_e + 1, dtype=np.int64)
    last_px = np.maximum(agg[:, 0], EPS)
    df = pd.DataFrame({
        "minute": minutes,
        f"{pref}_last_px": last_px.astype(np.float32),
        f"{pref}_ret3s": np.log(last_px / np.maximum(agg[:, 4], EPS)).astype(np.float32),
        f"{pref}_ret5s": np.log(last_px / np.maximum(agg[:, 3], EPS)).astype(np.float32),
        f"{pref}_ret10s": np.log(last_px / np.maximum(agg[:, 2], EPS)).astype(np.float32),
        f"{pref}_ret15s": np.log(last_px / np.maximum(agg[:, 1], EPS)).astype(np.float32),
        f"{pref}_flow3s": (agg[:, 6] / np.maximum(agg[:, 7], EPS)).astype(np.float32),
        f"{pref}_flow5s": (agg[:, 8] / np.maximum(agg[:, 9], EPS)).astype(np.float32),
        f"{pref}_flow15s": (agg[:, 10] / np.maximum(agg[:, 11], EPS)).astype(np.float32),
        f"{pref}_qv5s_share": (agg[:, 9] / np.maximum(agg[:, 5], EPS)).astype(np.float32),
        f"{pref}_whale_flow": (agg[:, 12] / np.maximum(agg[:, 13], EPS)).astype(np.float32),
        f"{pref}_whale_share": (agg[:, 13] / np.maximum(agg[:, 5], EPS)).astype(np.float32),
        f"{pref}_mid_flow": (agg[:, 14] / np.maximum(agg[:, 15], EPS)).astype(np.float32),
        f"{pref}_retail_flow": (agg[:, 16] / np.maximum(agg[:, 17], EPS)).astype(np.float32),
        f"{pref}_whale_vs_ret": ((agg[:, 12] / np.maximum(agg[:, 13], EPS)) - (agg[:, 16] / np.maximum(agg[:, 17], EPS))).astype(np.float32),
        f"{pref}_sweep_logr": np.log((agg[:, 18] + 1000.0) / (agg[:, 19] + 1000.0)).astype(np.float32),
    })
    df.to_parquet(part)
    print(f"  [{sym} {tag}] {n_rows:,} ticks ({mb:.0f}MB) -> {len(df):,} mins in {time.time()-t0:.1f}s", flush=True)
    return df


def download_symbol_agg(sym: str, pref: str) -> pd.DataFrame:
    jobs = [(m, f"{VISION_BASE}/data/futures/um/monthly/aggTrades/{sym}/{sym}-aggTrades-{m}.zip") for m in MONTHS_TO_DOWNLOAD]
    jobs += [(d, f"{VISION_BASE}/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{d}.zip") for d in DEC_DAILY_DATES]

    frames = []
    # max_workers=2 keeps peak RAM under ~2.2 GB while overlapping network download & PyArrow/Numba CPU!
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(process_one_zip, sym, pref, tag, url) for tag, url in jobs]
        for f in as_completed(futs):
            res = f.result()
            if res is not None and len(res) > 0:
                frames.append(res)

    out = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
    return out


def main():
    t_all = time.time()
    # Warm up Numba JIT compile on 2 dummy ticks
    _ = aggregate_ticks_numba(
        np.array([60000, 60500], dtype=np.int64),
        np.array([50000.0, 50001.0]),
        np.array([0.1, 0.2]),
        np.array([False, True]),
        1, 1,
    )
    print("Numba tick aggregator compiled OK.", flush=True)
    base_idx = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["timestamp_utc"]).index

    df_b = download_symbol_agg("BTCUSDT", "fa_btc")
    df_e = download_symbol_agg("ETHUSDT", "fa_eth")

    merged = pd.DataFrame(index=base_idx)
    for d in (df_b, df_e):
        al = d.reindex(base_idx)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)

    merged.to_parquet(OUT_AGG_PARQUET)
    mb = OUT_AGG_PARQUET.stat().st_size / 1e6
    print(f"\nSAVED FUTURES AGGTRADES MICROSTRUCTURE -> {OUT_AGG_PARQUET} | shape={merged.shape} ({mb:.1f} MB) in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
