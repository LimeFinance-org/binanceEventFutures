"""
24/7 Lightweight 1-Minute L2 12-Level Orderbook Depth + 5-Minute Binance Futures Metrics
+ Official 1m Index/Mark/Prem/Spot/Fut Snapshot Recorder for Test Server (<test-arena-host>).

Writes daily Snappy Parquet files to `<out_dir>/l2_metrics_YYYY-MM-DD.parquet` with strict
UTC minute-boundary timestamps (`ts_min`, `timestamp_utc`) and zero future leakage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

SYMBOLS = ("BTCUSDT", "ETHUSDT")
DEPTH_BANDS = (("02", 0.002), ("10", 0.010), ("20", 0.020), ("30", 0.030), ("40", 0.040), ("50", 0.050))
FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def compute_12_depth_levels(bids: list, asks: list) -> dict[str, float]:
    out: dict[str, float] = {}
    if not bids or not asks:
        return out
    try:
        bp = np.array([float(x[0]) for x in bids], dtype=np.float64)
        bq = np.array([float(x[1]) for x in bids], dtype=np.float64)
        ap = np.array([float(x[0]) for x in asks], dtype=np.float64)
        aq = np.array([float(x[1]) for x in asks], dtype=np.float64)
        if len(bp) == 0 or len(ap) == 0:
            return out
        mid = 0.5 * (bp[0] + ap[0])
        if mid <= 0:
            return out
        bn = bp * bq
        an = ap * aq
        out["mid"] = float(mid)
        out["spread_bps"] = float((ap[0] - bp[0]) / mid * 10000.0)
        for tag, pct in DEPTH_BANDS:
            out[f"dep_bid{tag}"] = float(bn[bp >= mid * (1.0 - pct)].sum())
            out[f"dep_ask{tag}"] = float(an[ap <= mid * (1.0 + pct)].sum())
    except Exception:
        pass
    return out


async def fetch_json(session: aiohttp.ClientSession, url: str, timeout_s: float = 6.0):
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            if r.status == 200:
                return await r.json()
    except Exception:
        pass
    return None


async def sample_symbol_minute(
    session: aiohttp.ClientSession,
    sym: str,
    last_metrics: dict[str, dict[str, float]],
    fetch_metrics: bool,
) -> dict[str, float]:
    a = "eth" if sym.startswith("ETH") else "btc"
    tasks = [
        fetch_json(session, f"{FAPI_REST}/fapi/v1/depth?symbol={sym}&limit=1000"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={sym}"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines?pair={sym}&interval=1m&limit=2"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/klines?symbol={sym}&interval=1m&limit=2"),
        fetch_json(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1m&limit=2"),
    ]
    if fetch_metrics:
        tasks.extend([
            fetch_json(session, f"{FAPI_REST}/fapi/v1/openInterest?symbol={sym}"),
            fetch_json(session, f"{FAPI_REST}/futures/data/topLongShortAccountRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/topLongShortPositionRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=1"),
        ])
    res = await asyncio.gather(*tasks, return_exceptions=True)

    row: dict[str, float] = {}
    depth_js = res[0] if isinstance(res[0], dict) else None
    if depth_js:
        d12 = compute_12_depth_levels(depth_js.get("bids") or [], depth_js.get("asks") or [])
        for k, v in d12.items():
            row[f"{a}_{k}"] = v

    prem_js = res[1] if isinstance(res[1], dict) else None
    if prem_js:
        row[f"{a}_live_idx"] = float(prem_js.get("indexPrice") or np.nan)
        row[f"{a}_live_mark"] = float(prem_js.get("markPrice") or np.nan)
        row[f"{a}_funding_rate"] = float(prem_js.get("lastFundingRate") or np.nan)

    idx_kl = res[2] if isinstance(res[2], list) and len(res[2]) >= 1 else None
    if idx_kl:
        k_prev = idx_kl[0]
        row[f"{a}_idx_prev_open"] = float(k_prev[1])
        row[f"{a}_idx_prev_high"] = float(k_prev[2])
        row[f"{a}_idx_prev_low"] = float(k_prev[3])
        row[f"{a}_idx_prev_close"] = float(k_prev[4])
        if len(idx_kl) >= 2:
            row[f"{a}_idx_cur_open"] = float(idx_kl[-1][1])

    fut_kl = res[3] if isinstance(res[3], list) and len(res[3]) >= 1 else None
    if fut_kl:
        k0 = fut_kl[0]
        row[f"{a}_fut_prev_close"] = float(k0[4])
        row[f"{a}_fut_prev_qv"] = float(k0[7])
        row[f"{a}_fut_prev_tbqv"] = float(k0[10])

    sp_kl = res[4] if isinstance(res[4], list) and len(res[4]) >= 1 else None
    if sp_kl:
        k0 = sp_kl[0]
        row[f"{a}_spot_prev_close"] = float(k0[4])
        row[f"{a}_spot_prev_qv"] = float(k0[7])
        row[f"{a}_spot_prev_tbqv"] = float(k0[10])

    if fetch_metrics and len(res) >= 10:
        m = last_metrics.setdefault(sym, {})
        oi_js = res[5] if isinstance(res[5], dict) else None
        if oi_js and "openInterest" in oi_js:
            m["met_oi"] = float(oi_js["openInterest"])
        for idx_r, key in ((6, "met_top_acct_ls"), (7, "met_top_pos_ls"), (8, "met_global_ls"), (9, "met_taker_ls")):
            lst = res[idx_r] if isinstance(res[idx_r], list) and len(res[idx_r]) > 0 else None
            if lst and isinstance(lst[0], dict):
                val = lst[0].get("longShortRatio") or lst[0].get("buySellRatio")
                if val is not None:
                    m[key] = float(val)

    for k, v in last_metrics.get(sym, {}).items():
        row[f"{a}_{k}"] = v
    return row


def flush_parquet(rows: list[dict], out_dir: Path) -> Path | None:
    if not rows:
        return None
    df_new = pd.DataFrame(rows)
    day_str = datetime.fromtimestamp(int(df_new["ts_min"].iloc[-1]) * 60, tz=timezone.utc).strftime("%Y-%m-%d")
    out_path = out_dir / f"l2_metrics_{day_str}.parquet"
    if out_path.exists():
        try:
            df_old = pd.read_parquet(out_path)
            df_all = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=["ts_min"], keep="last").sort_values("ts_min")
        except Exception:
            df_all = df_new
    else:
        df_all = df_new
    tmp = out_path.with_suffix(".parquet.tmp")
    df_all.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
    os.replace(tmp, out_path)
    return out_path


async def run_recorder(out_dir: Path, flush_every_min: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    last_metrics: dict[str, dict[str, float]] = {}
    buf: list[dict] = []
    last_min = -1
    print(f"=== 1m L2 12-Level Depth + 5m Metrics Recorder -> {out_dir} ===", flush=True)

    connector = aiohttp.TCPConnector(limit=32, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            while True:
                now = time.time()
                cur_min = int(now // 60)
                if cur_min > last_min and (now % 60.0) >= 0.4:
                    last_min = cur_min
                    fetch_met = (cur_min % 5 == 0) or (len(last_metrics) < 2)
                    r_btc, r_eth = await asyncio.gather(
                        sample_symbol_minute(session, "BTCUSDT", last_metrics, fetch_met),
                        sample_symbol_minute(session, "ETHUSDT", last_metrics, fetch_met),
                    )
                    rec: dict[str, float | int | str] = {
                        "ts_min": cur_min,
                        "ts_sec": int(time.time()),
                        "timestamp_utc": datetime.fromtimestamp(cur_min * 60, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    rec.update(r_btc)
                    rec.update(r_eth)
                    buf.append(rec)
                    if len(buf) >= flush_every_min:
                        p = flush_parquet(buf, out_dir)
                        buf.clear()
                        if p:
                            print(
                                f"[{utc_str(time.time())}] Flushed {p.name} ({p.stat().st_size/1024:.1f} KB) | "
                                f"BTC_idx={rec.get('btc_live_idx', 0):.2f} bid10={rec.get('btc_dep_bid10', 0)/1e6:.1f}M "
                                f"OI={rec.get('btc_met_oi', 0):.0f}",
                                flush=True,
                            )
                next_wake = (int(time.time() // 60) + 1) * 60 + 0.45
                await asyncio.sleep(max(0.1, min(5.0, next_wake - time.time())))
        finally:
            if buf:
                flush_parquet(buf, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--flush-min", type=int, default=5)
    args = parser.parse_args()
    try:
        asyncio.run(run_recorder(Path(args.out_dir), flush_every_min=args.flush_min))
    except KeyboardInterrupt:
        print("\nL2+Metrics recorder stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
