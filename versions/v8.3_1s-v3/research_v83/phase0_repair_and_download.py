"""
Phase 0: Local Cache Gap Repair + 2025-01..2025-11 Historical Download + Tier-1 Virgin Vault Seal.

Operations (strictly non-destructive to models/production; zero Tier-1 blind snooping):
  1. Repair local `data/cache/` gaps:
     - Backfill missing `2026-06-29` (`idx_*`, `prem_*`, `mark_close` in BTC/ETH 1m; `mk_btc_*`, `mk_eth_*` in multipair).
     - Merge `research_v82/vault2_data/*_funding.parquet` into `data/cache/*_funding.parquet` (closes Dec 1..8 funding gap).
     - Backfill missing Bybit chunks (`byb_spot_{btc,eth}`, `byb_perp_{btc,eth}`) in `data/cache/v7_cross_venue_1m.parquet`.
  2. Download `2025-01-01 .. 2025-11-30` (11 months = 334 days = 480,960 mins) into `research_v83/data_2025/`:
     - Resumable per-source/per-exchange parts under `research_v83/data_2025/parts/`.
     - Runs Binance Vision + 7 external exchange APIs concurrently with per-exchange rate limiters.
     - Excludes permanently falsified `cb_usdt_*` and `byb_prem_*` columns.
     - Runs lag-0 timestamp alignment audit STRICTLY on `2025-01 .. 2025-07` (`< 2025-08-01`).
  3. Write physical irreversible seal `research_v83/cache/vault_manifest_v83.json` locking Tier-1 Virgin Vault
     (`2025-08-01 00:00:00 UTC .. 2025-11-30 23:59:00 UTC`, 122 days) with SHA256 file hashes.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJ_DIR = Path(r"<repo-root>")
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from config import CACHE_DIR, SYMBOLS, VISION_BASE
from download_data import download_book_depth, download_metrics, parse_kline_zip
from download_spot_1s_micro import PAIRS_FULL, PAIRS_FX, parse_and_agg_1s_zip

V83_DIR = PROJ_DIR / "research_v83"
V83_CACHE = V83_DIR / "cache"
DATA_2025 = V83_DIR / "data_2025"
PARTS_2025 = DATA_2025 / "parts"
VAULT2_DIR = PROJ_DIR / "research_v82" / "vault2_data"
MANIFEST_V83 = V83_CACHE / "vault_manifest_v83.json"

for _d in (V83_CACHE, DATA_2025, PARTS_2025):
    _d.mkdir(parents=True, exist_ok=True)

MONTHS_2025 = [f"2025-{m:02d}" for m in range(1, 12)]
START_2025_DATE = "2025-01-01"
END_2025_DATE = "2025-11-30"
START_2025_SEC = int(pd.Timestamp("2025-01-01 00:00:00", tz="UTC").timestamp())
END_2025_SEC = int(pd.Timestamp("2025-11-30 23:59:00", tz="UTC").timestamp())
TIER1_START_UTC = "2025-08-01T00:00:00+00:00"
TIER1_END_UTC = "2025-11-30T23:59:00+00:00"


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / rps
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def acquire(self) -> None:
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
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    ad = HTTPAdapter(max_retries=retry, pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    return s


VISION_SESS = make_sess(32)


def fetch_zip(url: str, timeout: int = 45) -> bytes | None:
    try:
        r = VISION_SESS.get(url, timeout=timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content
    except Exception:
        return None


def get_json_retry(sess: requests.Session, url: str, lim: RateLimiter | None = None, tries: int = 8):
    for attempt in range(tries):
        if lim is not None:
            lim.acquire()
        try:
            r = sess.get(url, timeout=15)
            if r.status_code in (429, 418) or r.status_code >= 500:
                time.sleep(0.8 * (attempt + 1))
                continue
            js = r.json()
            if isinstance(js, dict):
                code = str(js.get("code", js.get("retCode", "")))
                if code in ("50011", "429", "10006", "429000", "40015"):
                    time.sleep(0.9 * (attempt + 1))
                    continue
            return js
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def date_list(d0: str, d1: str) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    out = []
    while a <= b:
        out.append(a.isoformat())
        a += timedelta(days=1)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# STEP 0A: REPAIR LOCAL `data/cache/` GAPS
# ============================================================================
def repair_local_cache() -> dict:
    print("=== [Phase 0A] Repairing Local data/cache/ Gaps ===", flush=True)
    report: dict = {}

    # 1. Repair 2026-06-29 in BTCUSDT_1m, ETHUSDT_1m, multipair_1m
    gap_day = "2026-06-29"
    for sym in SYMBOLS:
        p = CACHE_DIR / f"{sym}_1m.parquet"
        df = pd.read_parquet(p)
        na_before = int(df["idx_open"].isna().sum())
        if na_before > 0:
            for dtype, cols, pref in [
                ("indexPriceKlines", ["open_time", "open", "high", "low", "close"], "idx"),
                ("premiumIndexKlines", ["open_time", "open", "high", "low", "close"], "prem"),
                ("markPriceKlines", ["open_time", "close"], "mark"),
            ]:
                u = f"{VISION_BASE}/data/futures/um/daily/{dtype}/{sym}/1m/{sym}-1m-{gap_day}.zip"
                raw = fetch_zip(u)
                if not raw:
                    raise RuntimeError(f"Failed to fetch repair zip: {u}")
                d_fix = parse_kline_zip(raw, cols).drop_duplicates("minute").set_index("minute")
                d_fix.columns = [f"{pref}_{c}" for c in d_fix.columns]
                common = df.index.intersection(d_fix.index)
                for col in d_fix.columns:
                    if col in df.columns:
                        df.loc[common, col] = df.loc[common, col].fillna(d_fix.loc[common, col])
            na_after = int(df["idx_open"].isna().sum())
            df.to_parquet(p, engine="pyarrow", compression="snappy")
            print(f"  [Repair {sym}_1m] idx_open NaN: {na_before} -> {na_after}", flush=True)
            report[f"{sym}_1m_idx_na"] = {"before": na_before, "after": na_after}
        else:
            print(f"  [Repair {sym}_1m] Already clean (0 idx_open NaN).", flush=True)
            report[f"{sym}_1m_idx_na"] = {"before": 0, "after": 0}

    # Multipair mk_btc / mk_eth on 2026-06-29
    mp_path = CACHE_DIR / "multipair_1m.parquet"
    df_mp = pd.read_parquet(mp_path)
    mp_na_before = int(df_mp["mk_btc_open"].isna().sum() + df_mp["mk_eth_open"].isna().sum())
    if mp_na_before > 0:
        for sym, pref in [("BTCUSDT", "mk_btc"), ("ETHUSDT", "mk_eth")]:
            u = f"{VISION_BASE}/data/futures/um/daily/markPriceKlines/{sym}/1m/{sym}-1m-{gap_day}.zip"
            raw = fetch_zip(u)
            if raw:
                d_fix = parse_kline_zip(raw, ["open_time", "open", "high", "low"]).drop_duplicates("minute").set_index("minute")
                d_fix.columns = [f"{pref}_{c}" for c in d_fix.columns]
                common = df_mp.index.intersection(d_fix.index)
                for col in d_fix.columns:
                    if col in df_mp.columns:
                        df_mp.loc[common, col] = df_mp.loc[common, col].fillna(d_fix.loc[common, col])
        mp_na_after = int(df_mp["mk_btc_open"].isna().sum() + df_mp["mk_eth_open"].isna().sum())
        df_mp.to_parquet(mp_path, engine="pyarrow", compression="snappy")
        print(f"  [Repair multipair_1m] mk_*_open NaN: {mp_na_before} -> {mp_na_after}", flush=True)
        report["multipair_mk_na"] = {"before": mp_na_before, "after": mp_na_after}
    else:
        print("  [Repair multipair_1m] Already clean.", flush=True)
        report["multipair_mk_na"] = {"before": 0, "after": 0}

    # 2. Merge vault2 funding into data/cache/*_funding.parquet
    for sym in SYMBOLS:
        fp1 = CACHE_DIR / f"{sym}_funding.parquet"
        fp2 = VAULT2_DIR / f"{sym}_funding.parquet"
        f1 = pd.read_parquet(fp1)
        before_max = str(pd.to_datetime(f1["calc_time"].max(), unit="ms", utc=True))
        if fp2.exists():
            f2 = pd.read_parquet(fp2)
            # Align schema (keep cache columns)
            common_cols = [c for c in f1.columns if c in f2.columns]
            f_merged = pd.concat([f1, f2[common_cols]], ignore_index=True)
            f_merged = f_merged.drop_duplicates(subset=["calc_time"], keep="first").sort_values("calc_time").reset_index(drop=True)
            if "funding_interval_hours" in f_merged.columns:
                f_merged["funding_interval_hours"] = f_merged["funding_interval_hours"].fillna(8)
            f_merged.to_parquet(fp1, engine="pyarrow", index=False)
            after_max = str(pd.to_datetime(f_merged["calc_time"].max(), unit="ms", utc=True))
            print(f"  [Repair {sym}_funding] rows {len(f1)} -> {len(f_merged)} (max {before_max} -> {after_max})", flush=True)
            report[f"{sym}_funding"] = {"rows_before": len(f1), "rows_after": len(f_merged), "max_after": after_max}

    # 3. Repair Bybit NaN gaps in data/cache/v7_cross_venue_1m.parquet
    v7_path = CACHE_DIR / "v7_cross_venue_1m.parquet"
    df_v7 = pd.read_parquet(v7_path)
    byb_specs = [
        ("byb_spot_btc", "https://api.bybit.com/v5/market/kline?category=spot&symbol=BTCUSDT&interval=1"),
        ("byb_spot_eth", "https://api.bybit.com/v5/market/kline?category=spot&symbol=ETHUSDT&interval=1"),
        ("byb_perp_btc", "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1"),
        ("byb_perp_eth", "https://api.bybit.com/v5/market/kline?category=linear&symbol=ETHUSDT&interval=1"),
    ]
    sess = make_sess(12)
    lim = RateLimiter(14.0)
    changed_v7 = False
    for tag, base_url in byb_specs:
        ccol = f"{tag}_close"
        na_mins = df_v7.index[df_v7[ccol].isna()].to_numpy(dtype=np.int64)
        na_before = len(na_mins)
        if na_before == 0:
            report[f"v7_{tag}_na"] = {"before": 0, "after": 0}
            continue
        # Group into contiguous spans and fetch in 1000-min chunks
        breaks = np.where(np.diff(na_mins) > 10)[0]
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(na_mins) - 1]])
        rows = []
        for s_i, e_i in zip(starts, ends):
            m_s = int(na_mins[s_i]) - 2
            m_e = int(na_mins[e_i]) + 2
            cur = m_s
            while cur <= m_e:
                nxt = min(cur + 999, m_e)
                url = f"{base_url}&start={cur*60000}&end={nxt*60000}&limit=1000"
                js = get_json_retry(sess, url, lim)
                lst = ((js or {}).get("result") or {}).get("list") or []
                for x in lst:
                    rows.append((int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])))
                cur = nxt + 1
        if rows:
            df_fix = pd.DataFrame(
                rows,
                columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"],
            ).drop_duplicates("minute").set_index("minute").astype(np.float32)
            common = df_v7.index.intersection(df_fix.index)
            for col in df_fix.columns:
                if col in df_v7.columns:
                    df_v7.loc[common, col] = df_v7.loc[common, col].fillna(df_fix.loc[common, col])
            # Causal short ffill <= 5m for tiny exchange maintenance ticks
            for col in df_fix.columns:
                if col in df_v7.columns:
                    df_v7[col] = df_v7[col].ffill(limit=5)
            changed_v7 = True
        na_after = int(df_v7[ccol].isna().sum())
        print(f"  [Repair v7 {tag}] NaN: {na_before} -> {na_after}", flush=True)
        report[f"v7_{tag}_na"] = {"before": na_before, "after": na_after}

    if changed_v7:
        df_v7.to_parquet(v7_path, engine="pyarrow", compression="snappy")

    # Quick lag-0 alignment check on repaired v7
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["spot_close"])
    r_bin = np.log(df_b["spot_close"].astype(np.float64)).diff(1)
    for c in ("byb_spot_btc_close", "byb_perp_btc_close", "okx_swap_btc_close"):
        r_e = np.log(df_v7[c].reindex(df_b.index).astype(np.float64)).diff(1)
        c0 = float(r_e.corr(r_bin))
        cm1 = float(r_e.shift(-1).corr(r_bin))
        cp1 = float(r_e.shift(1).corr(r_bin))
        print(f"  [Repair Audit {c}] corr(-1)={cm1:+.4f} corr(0)={c0:+.4f} corr(+1)={cp1:+.4f}", flush=True)
        assert c0 > 0.95 and abs(cm1) < 0.10 and abs(cp1) < 0.10, f"Lag audit failed on {c}"

    return report


# ============================================================================
# STEP 0B: DOWNLOAD 2025-01-01 .. 2025-11-30 (CONCURRENT, RESUMABLE)
# ============================================================================
def dl_monthly_klines_2025(symbol: str, market: str, dtype: str, keep_cols: list[str], prefix: str) -> pd.DataFrame:
    if market == "spot":
        urls = [f"{VISION_BASE}/data/spot/monthly/klines/{symbol}/1m/{symbol}-1m-{m}.zip" for m in MONTHS_2025]
    else:
        urls = [f"{VISION_BASE}/data/futures/um/monthly/{dtype}/{symbol}/1m/{symbol}-1m-{m}.zip" for m in MONTHS_2025]
    frames = []
    with ThreadPoolExecutor(max_workers=11) as ex:
        for raw in ex.map(fetch_zip, urls):
            if raw:
                df = parse_kline_zip(raw, keep_cols)
                if df is not None and len(df) > 0:
                    frames.append(df)
    if not frames:
        raise RuntimeError(f"No 2025 klines downloaded for {symbol} {market} {dtype}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    return out


def build_2025_core() -> pd.RangeIndex:
    grid_path = PARTS_2025 / "base_grid_2025.json"
    dates = date_list(START_2025_DATE, END_2025_DATE)
    m_min_all, m_max_all = START_2025_SEC // 60, END_2025_SEC // 60
    base_idx = pd.RangeIndex(m_min_all, m_max_all + 1, name="minute")

    for sym in SYMBOLS:
        out_p = DATA_2025 / f"{sym}_1m.parquet"
        fund_p = DATA_2025 / f"{sym}_funding.parquet"
        if not out_p.exists():
            t0 = time.time()
            print(f"[2025 Core {sym}] Downloading klines + metrics + bookDepth...", flush=True)
            df_idx = dl_monthly_klines_2025(sym, "futures", "indexPriceKlines", ["open_time", "open", "high", "low", "close"], "idx")
            df_fut = dl_monthly_klines_2025(
                sym, "futures", "klines",
                ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"],
                "fut",
            )
            df_spot = dl_monthly_klines_2025(
                sym, "spot", "klines",
                ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"],
                "spot",
            )
            df_prem = dl_monthly_klines_2025(sym, "futures", "premiumIndexKlines", ["open_time", "open", "high", "low", "close"], "prem")
            df_mark = dl_monthly_klines_2025(sym, "futures", "markPriceKlines", ["open_time", "close"], "mark")
            df_met = download_metrics(sym, dates)
            df_dep = download_book_depth(sym, dates)

            grid = pd.DataFrame(index=base_idx)
            df = grid.join([df_idx, df_fut, df_spot, df_prem, df_mark, df_met, df_dep], how="left")
            met_cols = [c for c in df.columns if c.startswith("met_")]
            dep_cols = [c for c in df.columns if c.startswith("dep_")]
            df[met_cols] = df[met_cols].ffill(limit=15)
            df[dep_cols] = df[dep_cols].ffill(limit=3)
            df["timestamp_utc"] = pd.to_datetime(df.index.values * 60, unit="s", utc=True)
            df.to_parquet(out_p, engine="pyarrow", compression="snappy")
            print(f"[2025 Core {sym}] Saved {df.shape} (idx_na={int(df['idx_open'].isna().sum())}) in {time.time()-t0:.1f}s", flush=True)
        else:
            print(f"[2025 Core {sym}] Cached OK.", flush=True)

        if not fund_p.exists():
            frames = []
            for m in MONTHS_2025:
                raw = fetch_zip(f"{VISION_BASE}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
                if raw:
                    with zipfile.ZipFile(io.BytesIO(raw)) as z:
                        frames.append(pd.read_csv(z.open(z.namelist()[0])))
            df_f = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["calc_time"]).sort_values("calc_time")
            df_f.to_parquet(fund_p, engine="pyarrow", index=False)
            print(f"[2025 Funding {sym}] Saved {len(df_f)} rows.", flush=True)

    grid_path.write_text(json.dumps({"m_min": m_min_all, "m_max": m_max_all}), encoding="utf-8")
    return base_idx


def build_2025_multipair(base_idx: pd.RangeIndex) -> None:
    out_p = DATA_2025 / "multipair_1m.parquet"
    if out_p.exists():
        print("[2025 Multipair] Cached OK.", flush=True)
        return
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
        ("FDUSDUSDT",  "spot",    "klines",          ["open_time", "open", "close"],                                           "fx_fdusd"),
        ("USDCUSDT",   "spot",    "klines",          ["open_time", "open", "close"],                                           "fx_usdc"),
    ]
    frames = []
    for sym, mkt, dt, cols, pref in specs:
        df = dl_monthly_klines_2025(sym, mkt, dt, cols, pref)
        frames.append(df.reindex(base_idx))
    out = pd.concat(frames, axis=1).astype(np.float32)
    out.to_parquet(out_p, engine="pyarrow", compression="snappy")
    print(f"[2025 Multipair] Saved {out.shape} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def build_2025_spot_1s(base_idx: pd.RangeIndex) -> None:
    out_p = DATA_2025 / "spot_1s_micro_1m.parquet"
    if out_p.exists():
        print("[2025 Spot-1s] Cached OK.", flush=True)
        return
    t0 = time.time()
    dfs = []
    for sym, pref, fx_only in [(s, p, False) for s, p in PAIRS_FULL] + [(s, p, True) for s, p in PAIRS_FX]:
        part_p = PARTS_2025 / f"s1_{sym}.parquet"
        if part_p.exists():
            print(f"[2025 Spot-1s {sym}] Cached part.", flush=True)
            dfs.append(pd.read_parquet(part_p))
            continue
        ts0 = time.time()
        urls = [f"{VISION_BASE}/data/spot/monthly/klines/{sym}/1s/{sym}-1s-{m}.zip" for m in MONTHS_2025]

        def _work(u):
            raw = fetch_zip(u, timeout=120)
            if not raw:
                return None
            res = parse_and_agg_1s_zip(raw, pref, fx_only=fx_only)
            del raw
            return res

        frames = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            for d in ex.map(_work, urls):
                if d is not None and len(d) > 0:
                    frames.append(d)
        df_p = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")
        df_p.to_parquet(part_p)
        dfs.append(df_p)
        gc.collect()
        print(f"[2025 Spot-1s {sym}] Extracted {df_p.shape} in {time.time()-ts0:.1f}s", flush=True)

    merged = pd.DataFrame(index=base_idx)
    for d in dfs:
        al = d.reindex(base_idx)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)
    merged.to_parquet(out_p, engine="pyarrow", compression="snappy")
    print(f"[2025 Spot-1s] Saved {merged.shape} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def _dl_bybit_2025() -> list[pd.DataFrame]:
    sess = make_sess(20)
    lim = RateLimiter(16.0)
    step = 1000 * 60
    chunks = [(s, min(s + step - 60, END_2025_SEC)) for s in range(START_2025_SEC, END_2025_SEC + 1, step)]
    specs = [
        ("byb_spot_btc", "https://api.bybit.com/v5/market/kline?category=spot&symbol=BTCUSDT&interval=1"),
        ("byb_spot_eth", "https://api.bybit.com/v5/market/kline?category=spot&symbol=ETHUSDT&interval=1"),
        ("byb_perp_btc", "https://api.bybit.com/v5/market/kline?category=linear&symbol=BTCUSDT&interval=1"),
        ("byb_perp_eth", "https://api.bybit.com/v5/market/kline?category=linear&symbol=ETHUSDT&interval=1"),
    ]
    out = []
    for tag, base_url in specs:
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 Bybit {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []

        def fetch(se):
            s, e = se
            js = get_json_retry(sess, f"{base_url}&start={s*1000}&end={e*1000}&limit=1000", lim)
            lst = ((js or {}).get("result") or {}).get("list") or []
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])) for x in lst]

        with ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(fetch, chunks):
                rows.extend(res)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 Bybit {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def _dl_deribit_2025() -> list[pd.DataFrame]:
    sess = make_sess(8)
    lim = RateLimiter(5.0)
    out = []
    for asset in ("BTC", "ETH"):
        tag = f"dvol_{asset.lower()}"
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 Deribit {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []
        cur_ms = (START_2025_SEC - 7200) * 1000
        end_ms = (END_2025_SEC + 3600) * 1000
        step_ms = 800 * 3600 * 1000
        while cur_ms < end_ms:
            nxt_ms = min(cur_ms + step_ms, end_ms)
            url = f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={asset}&start_timestamp={cur_ms}&end_timestamp={nxt_ms}&resolution=3600"
            js = get_json_retry(sess, url, lim)
            for x in ((js or {}).get("result") or {}).get("data") or []:
                rows.append(((int(x[0]) // 60000) + 59, float(x[4]), float(x[2]) - float(x[3])))
            cur_ms = nxt_ms
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_close", f"{tag}_hl"]).drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 Deribit {tag}] {len(df):,} hourly rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def _dl_okx_all_2025() -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Download OKX Spot (ext) and OKX Swap (v7) sequentially under shared 9.2 rps limiter."""
    sess = make_sess(16)
    lim = RateLimiter(9.2)
    step = 300 * 60
    after_list = [min(s + step, END_2025_SEC + 60) * 1000 for s in range(START_2025_SEC, END_2025_SEC + 1, step)]
    spot_dfs, swap_dfs = [], []
    specs = [
        ("okx_btc", "BTC-USDT", spot_dfs),
        ("okx_eth", "ETH-USDT", spot_dfs),
        ("okx_swap_btc", "BTC-USDT-SWAP", swap_dfs),
        ("okx_swap_eth", "ETH-USDT-SWAP", swap_dfs),
    ]
    for tag, inst, bucket in specs:
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 OKX {tag}] Cached part.", flush=True)
            bucket.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []

        def fetch(af_ms):
            js = get_json_retry(sess, f"https://www.okx.com/api/v5/market/history-candles?instId={inst}&bar=1m&after={af_ms}&limit=300", lim)
            lst = (js or {}).get("data") or []
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7])) for x in lst]

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(fetch, a) for a in after_list]
            done = 0
            for f in as_completed(futs):
                rows.extend(f.result())
                done += 1
                if done % 600 == 0:
                    print(f"  [2025 OKX {tag}] {done}/{len(after_list)} ({time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 OKX {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        bucket.append(df)
    return spot_dfs, swap_dfs


def _dl_coinbase_usd_2025() -> list[pd.DataFrame]:
    sess = make_sess(16)
    lim = RateLimiter(9.2)
    step = 300 * 60
    chunks = [(s, min(s + step - 60, END_2025_SEC)) for s in range(START_2025_SEC, END_2025_SEC + 1, step)]
    out = []
    for asset in ("BTC", "ETH"):
        tag = f"cb_{asset.lower()}"
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 Coinbase {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        prod = f"{asset}-USD"
        rows = []

        def fetch(se):
            s, e = se
            s_iso = datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            e_iso = datetime.fromtimestamp(e, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            js = get_json_retry(sess, f"https://api.exchange.coinbase.com/products/{prod}/candles?granularity=60&start={s_iso}&end={e_iso}", lim)
            if not js or not isinstance(js, list):
                return []
            return [(int(x[0]) // 60, float(x[3]), float(x[2]), float(x[1]), float(x[4]), float(x[5]) * float(x[4])) for x in js]

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(fetch, c) for c in chunks]
            done = 0
            for f in as_completed(futs):
                rows.extend(f.result())
                done += 1
                if done % 600 == 0:
                    print(f"  [2025 Coinbase {tag}] {done}/{len(chunks)} ({time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 Coinbase {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def _dl_kucoin_2025() -> list[pd.DataFrame]:
    sess = make_sess(16)
    lim = RateLimiter(16.0)
    step = 1500 * 60
    chunks = [(s, min(s + step - 60, END_2025_SEC)) for s in range(START_2025_SEC, END_2025_SEC + 1, step)]
    out = []
    for asset in ("BTC", "ETH"):
        tag = f"kc_{asset.lower()}"
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 KuCoin {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []

        def fetch(se):
            s, e = se
            js = get_json_retry(sess, f"https://api.kucoin.com/api/v1/market/candles?type=1min&symbol={asset}-USDT&startAt={s}&endAt={e+60}", lim)
            if not js or not isinstance(js, dict) or not js.get("data"):
                return []
            return [(int(x[0]) // 60, float(x[1]), float(x[3]), float(x[4]), float(x[2]), float(x[6])) for x in js["data"]]

        with ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(fetch, chunks):
                rows.extend(res)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 KuCoin {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def _dl_bitstamp_2025() -> list[pd.DataFrame]:
    sess = make_sess(16)
    lim = RateLimiter(14.0)
    step = 1000 * 60
    chunks = list(range(START_2025_SEC, END_2025_SEC + 1, step))
    out = []
    for asset in ("BTC", "ETH"):
        tag = f"bs_{asset.lower()}"
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 Bitstamp {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []

        def fetch(s):
            js = get_json_retry(sess, f"https://www.bitstamp.net/api/v2/ohlc/{asset.lower()}usd/?step=60&limit=1000&start={s}", lim)
            ohlc = ((js or {}).get("data") or {}).get("ohlc") or []
            return [(int(x["timestamp"]) // 60, float(x["open"]), float(x["high"]), float(x["low"]), float(x["close"]), float(x["volume"]) * float(x["close"])) for x in ohlc]

        with ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(fetch, chunks):
                rows.extend(res)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 Bitstamp {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def _dl_bitget_2025() -> list[pd.DataFrame]:
    sess = make_sess(16)
    lim = RateLimiter(16.5)
    step = 200 * 60
    end_list = [min(s + step - 60, END_2025_SEC) * 1000 for s in range(START_2025_SEC, END_2025_SEC + 1, step)]
    out = []
    for asset in ("BTC", "ETH"):
        tag = f"bg_{asset.lower()}"
        part = PARTS_2025 / f"{tag}.parquet"
        if part.exists():
            print(f"[2025 Bitget {tag}] Cached part.", flush=True)
            out.append(pd.read_parquet(part))
            continue
        t0 = time.time()
        rows = []

        def fetch(et_ms):
            js = get_json_retry(sess, f"https://api.bitget.com/api/v2/spot/market/history-candles?symbol={asset}USDT&granularity=1min&endTime={et_ms}&limit=200", lim)
            lst = (js or {}).get("data") or []
            return [(int(x[0]) // 60000, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])) for x in lst]

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(fetch, e) for e in end_list]
            done = 0
            for f in as_completed(futs):
                rows.extend(f.result())
                done += 1
                if done % 900 == 0:
                    print(f"  [2025 Bitget {tag}] {done}/{len(end_list)} ({time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows, columns=["minute", f"{tag}_open", f"{tag}_high", f"{tag}_low", f"{tag}_close", f"{tag}_qv"])
        df = df.drop_duplicates("minute").sort_values("minute").set_index("minute").astype(np.float32)
        df.to_parquet(part)
        print(f"[2025 Bitget {tag}] {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
        out.append(df)
    return out


def build_2025_all() -> None:
    t_all = time.time()
    print("\n=== [Phase 0B] Downloading 2025-01-01 .. 2025-11-30 Dataset (Concurrent) ===", flush=True)
    m_min_all, m_max_all = START_2025_SEC // 60, END_2025_SEC // 60
    base_idx = pd.RangeIndex(m_min_all, m_max_all + 1, name="minute")

    # Launch ALL independent source pipelines concurrently!
    with ThreadPoolExecutor(max_workers=8) as ex:
        f_core = ex.submit(build_2025_core)
        f_mp = ex.submit(build_2025_multipair, base_idx)
        f_s1 = ex.submit(build_2025_spot_1s, base_idx)
        f_byb = ex.submit(_dl_bybit_2025)
        f_der = ex.submit(_dl_deribit_2025)
        f_okx = ex.submit(_dl_okx_all_2025)
        f_cb = ex.submit(_dl_coinbase_usd_2025)
        f_kc = ex.submit(_dl_kucoin_2025)
        f_bs = ex.submit(_dl_bitstamp_2025)
        f_bg = ex.submit(_dl_bitget_2025)

        f_core.result()
        f_mp.result()
        f_s1.result()
        byb_dfs = f_byb.result()
        der_dfs = f_der.result()
        okx_spot_dfs, okx_swap_dfs = f_okx.result()
        cb_dfs = f_cb.result()
        kc_dfs = f_kc.result()
        bs_dfs = f_bs.result()
        bg_dfs = f_bg.result()

    # Assemble external_spot_1m.parquet (matching 50-col schema)
    ext_out = DATA_2025 / "external_spot_1m.parquet"
    ext_df = pd.DataFrame(index=base_idx).join(cb_dfs + okx_spot_dfs + kc_dfs + bs_dfs + bg_dfs, how="left")
    ext_df = ext_df.ffill(limit=5).astype(np.float32)
    ext_df.to_parquet(ext_out, engine="pyarrow", compression="snappy")
    print(f"[2025 External] Saved {ext_df.shape} ({ext_out.stat().st_size/1e6:.1f} MB)", flush=True)

    # Assemble v7_cross_venue_1m.parquet (clean: dvol + byb_spot + byb_perp + okx_swap; NO cb_usdt/byb_prem)
    v7_out = DATA_2025 / "v7_cross_venue_1m.parquet"
    v7_df = pd.DataFrame(index=base_idx).join(der_dfs + byb_dfs + okx_swap_dfs, how="left")
    dvol_cols = [c for c in v7_df.columns if c.startswith("dvol_")]
    other_cols = [c for c in v7_df.columns if c not in dvol_cols]
    v7_df[dvol_cols] = v7_df[dvol_cols].ffill(limit=180)
    v7_df[other_cols] = v7_df[other_cols].ffill(limit=5)
    v7_df = v7_df.astype(np.float32)
    v7_df.to_parquet(v7_out, engine="pyarrow", compression="snappy")
    print(f"[2025 CrossVenue] Saved {v7_df.shape} ({v7_out.stat().st_size/1e6:.1f} MB)", flush=True)

    # Zero-Leakage Timestamp Lag-0 Audit STRICTLY on 2025-01 .. 2025-07 (ZERO Tier-1 vault snooping!)
    cut_m = int(pd.Timestamp(TIER1_START_UTC).timestamp() // 60)
    df_b = pd.read_parquet(DATA_2025 / "BTCUSDT_1m.parquet", columns=["spot_close"])
    pre_idx = df_b.index[df_b.index < cut_m]
    r_bin = np.log(df_b.loc[pre_idx, "spot_close"].astype(np.float64)).diff(1)
    print("\n=== [Phase 0B] 2025-01..2025-07 Lag-0 Audit (Tier-1 2025-08..11 UNTOUCHED) ===", flush=True)
    for name, src_df, col in [
        ("cb_btc", ext_df, "cb_btc_close"),
        ("okx_btc", ext_df, "okx_btc_close"),
        ("kc_btc", ext_df, "kc_btc_close"),
        ("bs_btc", ext_df, "bs_btc_close"),
        ("bg_btc", ext_df, "bg_btc_close"),
        ("byb_spot_btc", v7_df, "byb_spot_btc_close"),
        ("byb_perp_btc", v7_df, "byb_perp_btc_close"),
        ("okx_swap_btc", v7_df, "okx_swap_btc_close"),
    ]:
        r_e = np.log(src_df.loc[pre_idx, col].astype(np.float64)).diff(1)
        c0 = float(r_e.corr(r_bin))
        cm1 = float(r_e.shift(-1).corr(r_bin))
        cp1 = float(r_e.shift(1).corr(r_bin))
        cov = float(src_df[col].notna().mean() * 100.0)
        print(f"  {name:14s}: corr(-1)={cm1:+.4f} corr(0)={c0:+.4f} corr(+1)={cp1:+.4f} cov={cov:.2f}%", flush=True)
        c0_min = 0.90 if name.startswith("bs_") else 0.95
        assert c0 > c0_min and abs(cm1) < 0.12 and abs(cp1) < 0.12, f"2025 lag audit FAILED on {name}!"

    print(f"2025 dataset complete & verified in {time.time()-t_all:.1f}s!", flush=True)


# ============================================================================
# STEP 0C: SEAL TIER-1 VIRGIN VAULT MANIFEST
# ============================================================================
def seal_tier1_vault(repair_report: dict | None = None) -> dict:
    if MANIFEST_V83.exists():
        mf = json.loads(MANIFEST_V83.read_text(encoding="utf-8"))
        if mf.get("tier1_opened", False):
            print("[Seal] Manifest already exists and tier1_opened=True; preserving intact.", flush=True)
            return mf

    files = [
        "BTCUSDT_1m.parquet",
        "ETHUSDT_1m.parquet",
        "BTCUSDT_funding.parquet",
        "ETHUSDT_funding.parquet",
        "multipair_1m.parquet",
        "spot_1s_micro_1m.parquet",
        "external_spot_1m.parquet",
        "v7_cross_venue_1m.parquet",
    ]
    hashes = {}
    for fn in files:
        p = DATA_2025 / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing 2025 file for seal: {p}")
        hashes[fn] = {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)}

    manifest = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "tier1_virgin_start_utc": TIER1_START_UTC,
        "tier1_virgin_end_utc": TIER1_END_UTC,
        "tier1_train_start_utc": "2025-01-01T00:00:00+00:00",
        "tier1_days": 122,
        "tier1_opened": False,
        "tier1_opened_utc": None,
        "pretest_warm_start_utc": "2026-05-01T00:00:00+00:00",
        "pretest_eval_start_utc": "2026-06-15T00:00:00+00:00",
        "pretest_eval_end_utc": "2026-09-08T23:59:00+00:00",
        "frozen_q4_train_start_utc": "2026-01-01T00:00:00+00:00",
        "frozen_q4_train_end_utc": "2026-09-30T23:59:00+00:00",
        "frozen_q4_eval_start_utc": "2026-10-01T00:00:00+00:00",
        "frozen_q4_eval_end_utc": "2026-12-25T23:59:00+00:00",
        "data_2025_hashes": hashes,
        "cache_repair_report": repair_report or {},
    }
    MANIFEST_V83.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== [Phase 0C] SEALED TIER-1 VIRGIN VAULT -> {MANIFEST_V83} ===", flush=True)
    print(f"  Sealed Window : {TIER1_START_UTC} .. {TIER1_END_UTC} (122d, tier1_opened=False)", flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repair-only", action="store_true")
    ap.add_argument("--skip-repair", action="store_true")
    args = ap.parse_args()

    rep = {} if args.skip_repair else repair_local_cache()
    if args.repair_only:
        return
    build_2025_all()
    seal_tier1_vault(rep)


if __name__ == "__main__":
    main()
