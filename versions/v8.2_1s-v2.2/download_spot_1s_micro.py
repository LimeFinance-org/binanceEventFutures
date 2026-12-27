"""
Ultra-fast PyArrow + NumPy 1-Second Spot Microstructure Extractor (`data.binance.vision`).

Downloads 1-second spot klines (2025-12-01 .. 2026-12-08) for:
  - BTCUSDT, ETHUSDT (primary USDT spot)
  - BTCFDUSD, ETHFDUSD, FDUSDUSDT (zero-fee HFT market-maker spot & live FX rate!)

Every row indexed at minute `m` aggregates STRICTLY the 60 1-second bars `[m:00 .. m:59]`.
When `features.py` applies `.shift(1)`, decision time `t:00:00.000` sees `[t-1:00 .. t-1:59.999]`
with 100.000% zero lookahead!

Extracted 1-second features per pair (at minute `m`):
  - `c59`: exact close at `m:59.999` (0ms stale vs `t:00:00`!)
  - `vwap_last5s`, `vwap_last15s`: volume-weighted price in final 5s / 15s (falls back to c59 if 0 vol)
  - `ret_last3s`, `ret_last5s`, `ret_last10s`, `ret_last15s`, `ret_last30s`
  - `flow_last5s`, `flow_last15s`, `flow_first45s` (signed taker orderflow in USD)
  - `qv_last5s_share`, `cnt_last5s_share` (trade arrival burstiness right before `:00`)
  - `rv_1s`, `jump_ratio_1s`, `semivar_asym_1s` (60-point 1s realized vol, BNS jump ratio, Patton-Sheppard signed semivariance!)
"""

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import CACHE_DIR, DEC_DAILY_DATES, MONTHS_TO_DOWNLOAD, VISION_BASE

PART_1S_DIR = CACHE_DIR / "spot_1s_parts"
PART_1S_DIR.mkdir(parents=True, exist_ok=True)
OUT_1S_PARQUET = CACHE_DIR / "spot_1s_micro_1m.parquet"

PAIRS_FULL = [
    ("BTCUSDT", "s1_btc"),
    ("ETHUSDT", "s1_eth"),
    ("BTCFDUSD", "s1_btcfd"),
    ("ETHFDUSD", "s1_ethfd"),
]
PAIRS_FX = [
    ("FDUSDUSDT", "s1_fxfd"),
]

EPS = 1e-12


def make_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
    s.mount("https://", ad)
    return s


SESSION = make_session()


def parse_and_agg_1s_zip(raw: bytes, pref: str, fx_only: bool = False) -> pd.DataFrame | None:
    if not raw:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        nm = z.namelist()[0]
        with z.open(nm) as f:
            first = f.readline().decode("utf-8", errors="ignore")
            has_hdr = "open_time" in first.lower()
        col_names = ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11"]
        keep = ["f0", "f4"] if fx_only else ["f0", "f1", "f4", "f5", "f7", "f8", "f10"]
        ro = pv.ReadOptions(column_names=col_names, skip_rows=1 if has_hdr else 0)
        co = pv.ConvertOptions(include_columns=keep)
        with z.open(nm) as f:
            tbl = pv.read_csv(f, read_options=ro, convert_options=co)

    ot = tbl["f0"].to_numpy()
    # Normalize microseconds (16-digit) or milliseconds (13-digit) -> integer seconds
    sec = np.where(ot > 10**14, ot // 1_000_000, ot // 1_000).astype(np.int64)
    c = tbl["f4"].to_numpy().astype(np.float64)

    min_s = int((sec.min() // 60) * 60)
    max_s = int((sec.max() // 60) * 60 + 59)
    n_tot = max_s - min_s + 1
    n_min = n_tot // 60
    minutes = np.arange(min_s // 60, min_s // 60 + n_min, dtype=np.int64)

    idx = sec - min_s
    valid = (idx >= 0) & (idx < n_tot)
    idx = idx[valid]

    c_grid = np.full(n_tot, np.nan, dtype=np.float64)
    c_grid[idx] = c[valid]
    # Forward-fill any missing 1s tick strictly causally
    if np.isnan(c_grid).any():
        s_tmp = pd.Series(c_grid).ffill().bfill().values
        c_grid = s_tmp
    C = c_grid.reshape(n_min, 60)

    if fx_only:
        out = pd.DataFrame({
            "minute": minutes,
            f"{pref}_c59": C[:, 59].astype(np.float32),
            f"{pref}_ret5s": np.log(np.maximum(C[:, 59], EPS) / np.maximum(C[:, 54], EPS)).astype(np.float32),
        })
        return out

    o_arr = tbl["f1"].to_numpy().astype(np.float64)[valid]
    v_arr = tbl["f5"].to_numpy().astype(np.float64)[valid]
    qv_arr = tbl["f7"].to_numpy().astype(np.float64)[valid]
    cnt_arr = tbl["f8"].to_numpy().astype(np.float64)[valid]
    tbqv_arr = tbl["f10"].to_numpy().astype(np.float64)[valid]

    o_grid = c_grid.copy()
    o_grid[idx] = o_arr
    O = o_grid.reshape(n_min, 60)

    V = np.zeros(n_tot, dtype=np.float64); V[idx] = v_arr; V = V.reshape(n_min, 60)
    QV = np.zeros(n_tot, dtype=np.float64); QV[idx] = qv_arr; QV = QV.reshape(n_min, 60)
    CNT = np.zeros(n_tot, dtype=np.float64); CNT[idx] = cnt_arr; CNT = CNT.reshape(n_min, 60)
    TB = np.zeros(n_tot, dtype=np.float64); TB[idx] = tbqv_arr; TB = TB.reshape(n_min, 60)
    SG = 2.0 * TB - QV

    c59 = C[:, 59]
    v5 = V[:, 55:60].sum(axis=1)
    qv5 = QV[:, 55:60].sum(axis=1)
    vwap5 = np.where(v5 > EPS, qv5 / np.maximum(v5, EPS), c59)

    v15 = V[:, 45:60].sum(axis=1)
    qv15 = QV[:, 45:60].sum(axis=1)
    vwap15 = np.where(v15 > EPS, qv15 / np.maximum(v15, EPS), c59)

    # 1-second log returns inside the minute: r[:, 0] = log(C[:,0]/O[:,0]), r[:, k] = log(C[:,k]/C[:,k-1])
    R = np.empty((n_min, 60), dtype=np.float64)
    R[:, 0] = np.log(np.maximum(C[:, 0], EPS) / np.maximum(O[:, 0], EPS))
    R[:, 1:] = np.log(np.maximum(C[:, 1:], EPS) / np.maximum(C[:, :-1], EPS))

    rv2 = np.sum(R * R, axis=1)
    rv_1s = np.sqrt(np.maximum(rv2, 0.0))
    bv = (np.pi / 2.0) * (60.0 / 59.0) * np.sum(np.abs(R[:, 1:]) * np.abs(R[:, :-1]), axis=1)
    jump_ratio = np.clip((rv2 - bv) / np.maximum(rv2, EPS), 0.0, 1.0)

    rv_up = np.sum(np.where(R > 0.0, R * R, 0.0), axis=1)
    rv_dn = np.sum(np.where(R < 0.0, R * R, 0.0), axis=1)
    semivar_asym = (rv_up - rv_dn) / np.maximum(rv2, EPS)

    qv_tot = np.maximum(QV.sum(axis=1), EPS)
    cnt_tot = np.maximum(CNT.sum(axis=1), 1.0)

    out = pd.DataFrame({
        "minute": minutes,
        f"{pref}_c59": c59.astype(np.float32),
        f"{pref}_vwap5s": vwap5.astype(np.float32),
        f"{pref}_vwap15s": vwap15.astype(np.float32),
        f"{pref}_ret3s": np.log(np.maximum(c59, EPS) / np.maximum(C[:, 56], EPS)).astype(np.float32),
        f"{pref}_ret5s": np.log(np.maximum(c59, EPS) / np.maximum(C[:, 54], EPS)).astype(np.float32),
        f"{pref}_ret10s": np.log(np.maximum(c59, EPS) / np.maximum(C[:, 49], EPS)).astype(np.float32),
        f"{pref}_ret15s": np.log(np.maximum(c59, EPS) / np.maximum(C[:, 44], EPS)).astype(np.float32),
        f"{pref}_ret30s": np.log(np.maximum(c59, EPS) / np.maximum(C[:, 29], EPS)).astype(np.float32),
        f"{pref}_flow5s": (SG[:, 55:60].sum(axis=1) / np.maximum(qv5, EPS)).astype(np.float32),
        f"{pref}_flow15s": (SG[:, 45:60].sum(axis=1) / np.maximum(qv15, EPS)).astype(np.float32),
        f"{pref}_flow_first45s": (SG[:, :45].sum(axis=1) / np.maximum(QV[:, :45].sum(axis=1), EPS)).astype(np.float32),
        f"{pref}_qv5s_share": (qv5 / qv_tot).astype(np.float32),
        f"{pref}_cnt5s_share": (CNT[:, 55:60].sum(axis=1) / cnt_tot).astype(np.float32),
        f"{pref}_rv1s": rv_1s.astype(np.float32),
        f"{pref}_jump1s": jump_ratio.astype(np.float32),
        f"{pref}_semivar1s": semivar_asym.astype(np.float32),
    })
    return out


def download_one_pair(sym: str, pref: str, fx_only: bool = False) -> pd.DataFrame:
    part = PART_1S_DIR / f"{sym}_1s_micro.parquet"
    if part.exists():
        print(f"[Spot 1s {sym}] Loaded cached {part.name}", flush=True)
        return pd.read_parquet(part)

    t0 = time.time()
    urls = [f"{VISION_BASE}/data/spot/monthly/klines/{sym}/1s/{sym}-1s-{m}.zip" for m in MONTHS_TO_DOWNLOAD]
    urls += [f"{VISION_BASE}/data/spot/daily/klines/{sym}/1s/{sym}-1s-{d}.zip" for d in DEC_DAILY_DATES]

    def worker(u):
        try:
            r = SESSION.get(u, timeout=60)
            if r.status_code != 200:
                return None
            return parse_and_agg_1s_zip(r.content, pref, fx_only=fx_only)
        except Exception as e:
            print(f"  WARN {u}: {e}", flush=True)
            return None

    frames = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker, u) for u in urls]
        for f in as_completed(futs):
            df = f.result()
            if df is not None and len(df) > 0:
                frames.append(df)

    out = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
    out.to_parquet(part)
    print(f"[Spot 1s {sym}] Extracted {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    t_all = time.time()
    base_idx = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["timestamp_utc"]).index
    dfs = []
    for sym, pref in PAIRS_FULL:
        dfs.append(download_one_pair(sym, pref, fx_only=False))
    for sym, pref in PAIRS_FX:
        dfs.append(download_one_pair(sym, pref, fx_only=True))

    merged = pd.DataFrame(index=base_idx)
    for d in dfs:
        al = d.reindex(base_idx)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)

    merged.to_parquet(OUT_1S_PARQUET)
    mb = OUT_1S_PARQUET.stat().st_size / 1e6
    print(f"\nSAVED 1-SECOND SPOT MICROSTRUCTURE -> {OUT_1S_PARQUET} | shape={merged.shape} ({mb:.1f} MB) in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
