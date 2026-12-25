"""
24/7 Lightweight 1-Minute L2 12-Level Orderbook Depth + 5-Minute Binance Futures Metrics
+ Official 1m Index/Mark/Prem/Spot/Fut + COIN-M Term-Structure Basis + Binance Options IV Skew Recorder.

Writes daily Snappy Parquet files to `<out_dir>/l2_metrics_YYYY-MM-DD.parquet` with strict
UTC minute-boundary timestamps (`ts_min`, `timestamp_utc`) and zero future leakage.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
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
DAPI_REST = "https://dapi.binance.com"
EAPI_REST = "https://eapi.binance.com"
BYBIT_REST = "https://api.bybit.com"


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


def _parse_yymmdd_expiry_ts(code: str) -> float | None:
    """Parse Binance YYMMDD delivery/option date into 08:00 UTC epoch timestamp."""
    if not code or len(code) != 6 or not code.isdigit():
        return None
    try:
        yy = 2000 + int(code[0:2])
        mm = int(code[2:4])
        dd = int(code[4:6])
        return datetime(yy, mm, dd, 8, 0, 0, tzinfo=timezone.utc).timestamp()
    except Exception:
        return None


def compute_coinm_term_structure(dapi_rows: list[dict] | None, now_ts: float) -> dict[str, float]:
    """Extract BTCUSD/ETHUSD COIN-M perp premium, funding rate, and active Q1/Q2 delivery basis + annualized basis."""
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for k in (
            "cm_perp_prem", "cm_perp_fund",
            "cm_q1_basis", "cm_q1_ann_basis", "cm_q1_dte_d",
            "cm_q2_basis", "cm_q2_ann_basis", "cm_q2_dte_d",
        ):
            out[f"{a}_{k}"] = np.nan
    if not isinstance(dapi_rows, list):
        return out

    for pair, a in (("BTCUSD", "btc"), ("ETHUSD", "eth")):
        deliveries: list[tuple[float, float, float]] = []  # (exp_ts, mark, idx)
        for r in dapi_rows:
            if not isinstance(r, dict) or str(r.get("pair", "")).upper() != pair:
                continue
            sym = str(r.get("symbol", "")).upper()
            try:
                mk = float(r.get("markPrice") or 0.0)
                ix = float(r.get("indexPrice") or 0.0)
            except Exception:
                continue
            if mk <= 0.0 or ix <= 0.0:
                continue
            if sym == f"{pair}_PERP":
                out[f"{a}_cm_perp_prem"] = (mk / ix) - 1.0
                try:
                    out[f"{a}_cm_perp_fund"] = float(r.get("lastFundingRate"))
                except Exception:
                    pass
            elif "_" in sym:
                suf = sym.rsplit("_", 1)[-1]
                exp_ts = _parse_yymmdd_expiry_ts(suf)
                # Filter out already-settled or expiring-within-1h contracts
                if exp_ts is not None and (exp_ts - now_ts) > 3600.0:
                    deliveries.append((exp_ts, mk, ix))
        deliveries.sort(key=lambda t: t[0])
        for q_idx, q_tag in ((0, "q1"), (1, "q2")):
            if len(deliveries) > q_idx:
                exp_ts, mk, ix = deliveries[q_idx]
                dte_d = max(1.0 / 24.0, (exp_ts - now_ts) / 86400.0)
                basis = (mk / ix) - 1.0
                out[f"{a}_cm_{q_tag}_basis"] = basis
                out[f"{a}_cm_{q_tag}_ann_basis"] = basis * (365.0 / dte_d)
                out[f"{a}_cm_{q_tag}_dte_d"] = dte_d
    return out


def _interp_iv_at_delta(points: list[tuple[float, float]], target_delta: float, max_extrap: float = 0.12) -> float:
    """Linearly interpolate markIV at target_delta from (delta, markIV) points."""
    if not points:
        return np.nan
    pts = sorted(points, key=lambda x: x[0])
    # Exact or bracketed interpolation
    for i in range(len(pts) - 1):
        d0, iv0 = pts[i]
        d1, iv1 = pts[i + 1]
        if d0 <= target_delta <= d1:
            if abs(d1 - d0) < 1e-9:
                return 0.5 * (iv0 + iv1)
            w = (target_delta - d0) / (d1 - d0)
            return iv0 + w * (iv1 - iv0)
    # Fallback to nearest point if within tolerance
    best_d, best_iv = min(pts, key=lambda x: abs(x[0] - target_delta))
    return best_iv if abs(best_d - target_delta) <= max_extrap else np.nan


def compute_options_iv_surface(
    mark_rows: list[dict] | None,
    ticker_rows: list[dict] | None,
    now_ts: float,
) -> dict[str, float]:
    """
    Extract Binance Options IV surface metrics per asset (BTC/ETH):
      - opt1 (nearest expiry >= 4h) & opt2 (next expiry ~1-7d, >=24h preferred):
        * atm_iv, rr25_skew (= iv_c25 - iv_p25), bf10_tail (= 0.5*(iv_c10 + iv_p10) - atm_iv), tte_h
      - Put/Call volume ratio (pc_vol_ratio), Put/Call USDT turnover ratio (pc_amt_ratio), total USDT turnover
    """
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for slot in ("opt1", "opt2"):
            for k in ("tte_h", "atm_iv", "rr25_skew", "bf10_tail"):
                out[f"{a}_{slot}_{k}"] = np.nan
        out[f"{a}_opt_pc_vol_ratio"] = np.nan
        out[f"{a}_opt_pc_amt_ratio"] = np.nan
        out[f"{a}_opt_tot_amt"] = np.nan

    # 1. Parse mark IV & delta surface
    if isinstance(mark_rows, list):
        by_asset: dict[str, dict[str, dict[str, list[tuple[float, float]]]]] = {"btc": {}, "eth": {}}
        exp_ts_map: dict[str, float] = {}
        for r in mark_rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol", "")).upper()
            parts = sym.split("-")
            if len(parts) != 4:
                continue
            und, ymd, _, side = parts
            if und not in ("BTC", "ETH") or side not in ("C", "P"):
                continue
            a = und.lower()
            exp_ts = exp_ts_map.get(ymd)
            if exp_ts is None:
                exp_ts = _parse_yymmdd_expiry_ts(ymd)
                if exp_ts is None:
                    continue
                exp_ts_map[ymd] = exp_ts
            tte_h = (exp_ts - now_ts) / 3600.0
            if tte_h < 4.0:
                continue
            try:
                iv = float(r.get("markIV") or 0.0)
                delta = float(r.get("delta"))
            except Exception:
                continue
            if not (0.05 <= iv <= 5.0 and np.isfinite(delta)):
                continue
            bucket = by_asset[a].setdefault(ymd, {"C": [], "P": []})
            bucket[side].append((delta, iv))

        for a in ("btc", "eth"):
            exps = sorted(
                ((exp_ts_map[ymd] - now_ts) / 3600.0, ymd)
                for ymd, b in by_asset[a].items()
                if len(b["C"]) >= 3 and len(b["P"]) >= 3
            )
            if not exps:
                continue
            sel1 = exps[0]
            # Prefer 24h..168h (~1-7d) distinct expiry for opt2; fallback to next >=24h or exps[1]
            cands_1_7d = [e for e in exps if e[1] != sel1[1] and 24.0 <= e[0] <= 168.0]
            if cands_1_7d:
                sel2 = cands_1_7d[0]
            else:
                cands_gt24 = [e for e in exps if e[1] != sel1[1] and e[0] >= 24.0]
                sel2 = cands_gt24[0] if cands_gt24 else (exps[1] if len(exps) > 1 else None)

            for slot, sel in (("opt1", sel1), ("opt2", sel2)):
                if sel is None:
                    continue
                tte_h, ymd = sel
                calls = by_asset[a][ymd]["C"]
                puts = by_asset[a][ymd]["P"]
                iv_c50 = _interp_iv_at_delta(calls, 0.50)
                iv_p50 = _interp_iv_at_delta(puts, -0.50)
                if np.isfinite(iv_c50) and np.isfinite(iv_p50):
                    atm_iv = 0.5 * (iv_c50 + iv_p50)
                elif np.isfinite(iv_c50):
                    atm_iv = iv_c50
                else:
                    atm_iv = iv_p50
                iv_c25 = _interp_iv_at_delta(calls, 0.25)
                iv_p25 = _interp_iv_at_delta(puts, -0.25)
                iv_c10 = _interp_iv_at_delta(calls, 0.10)
                iv_p10 = _interp_iv_at_delta(puts, -0.10)
                out[f"{a}_{slot}_tte_h"] = float(tte_h)
                out[f"{a}_{slot}_atm_iv"] = float(atm_iv) if np.isfinite(atm_iv) else np.nan
                if np.isfinite(iv_c25) and np.isfinite(iv_p25):
                    out[f"{a}_{slot}_rr25_skew"] = float(iv_c25 - iv_p25)
                if np.isfinite(iv_c10) and np.isfinite(iv_p10) and np.isfinite(atm_iv):
                    out[f"{a}_{slot}_bf10_tail"] = float(0.5 * (iv_c10 + iv_p10) - atm_iv)

    # 2. Parse Put/Call 24h volume & USDT turnover ratios from eapi/v1/ticker
    if isinstance(ticker_rows, list):
        vol_acc = {"btc": [0.0, 0.0, 0.0, 0.0], "eth": [0.0, 0.0, 0.0, 0.0]}  # [c_vol, p_vol, c_amt, p_amt]
        for r in ticker_rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol", "")).upper()
            parts = sym.split("-")
            if len(parts) != 4:
                continue
            und, _, _, side = parts
            if und not in ("BTC", "ETH") or side not in ("C", "P"):
                continue
            a = und.lower()
            try:
                v = float(r.get("volume") or 0.0)
                amt = float(r.get("amount") or 0.0)
            except Exception:
                continue
            acc = vol_acc[a]
            if side == "C":
                acc[0] += max(0.0, v)
                acc[2] += max(0.0, amt)
            else:
                acc[1] += max(0.0, v)
                acc[3] += max(0.0, amt)
        for a in ("btc", "eth"):
            c_vol, p_vol, c_amt, p_amt = vol_acc[a]
            if c_vol > 0.0:
                out[f"{a}_opt_pc_vol_ratio"] = p_vol / c_vol
            if c_amt > 0.0:
                out[f"{a}_opt_pc_amt_ratio"] = p_amt / c_amt
            out[f"{a}_opt_tot_amt"] = c_amt + p_amt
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
        row[f"{a}_live_fund"] = float(prem_js.get("lastFundingRate") or np.nan)
        if np.isfinite(row[f"{a}_live_idx"]) and row[f"{a}_live_idx"] > 0 and np.isfinite(row[f"{a}_live_mark"]):
            row[f"{a}_live_prem"] = row[f"{a}_live_mark"] / row[f"{a}_live_idx"] - 1.0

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


def _parse_bybit_opt_expiry_ts(code: str) -> float | None:
    """Parse Bybit option expiry date like '26DEC26' or '5JAN27' into 08:00 UTC epoch timestamp."""
    if not code or len(code) < 6:
        return None
    try:
        dt = datetime.strptime(code.upper(), "%d%b%y").replace(hour=8, minute=0, second=0, tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def compute_bybit_options_iv_surface(
    btc_rows: list[dict] | None,
    eth_rows: list[dict] | None,
    now_ts: float,
) -> dict[str, float]:
    """
    Extract Bybit V5 Options IV surface per asset (BTC / ETH):
      - opt1 (nearest expiry >= 4h) & opt2 (next expiry ~1-7d, 24h..168h preferred):
        * {a}_byb_opt{1,2}_tte_h, _atm_iv, _rr25_skew (= iv_c25 - iv_p25), _bf10 (= 0.5*(iv_c10+iv_p10) - atm_iv)
      - Market-wide Put/Call open-interest ratio & 24h turnover ratio:
        * {a}_byb_opt_pc_oi_ratio, {a}_byb_opt_pc_turnover_ratio, {a}_byb_opt_tot_oi, {a}_byb_opt_tot_turnover
    """
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for slot in ("opt1", "opt2"):
            for k in ("tte_h", "atm_iv", "rr25_skew", "bf10"):
                out[f"{a}_byb_{slot}_{k}"] = np.nan
        out[f"{a}_byb_opt_pc_oi_ratio"] = np.nan
        out[f"{a}_byb_opt_pc_turnover_ratio"] = np.nan
        out[f"{a}_byb_opt_tot_oi"] = np.nan
        out[f"{a}_byb_opt_tot_turnover"] = np.nan

    for a, rows in (("btc", btc_rows), ("eth", eth_rows)):
        if not isinstance(rows, list):
            continue
        by_exp: dict[str, dict[str, list[tuple[float, float]]]] = {}
        exp_ts_map: dict[str, float] = {}
        c_oi = p_oi = c_turn = p_turn = 0.0
        for r in rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol", "")).upper()
            parts = sym.split("-")
            if len(parts) < 4:
                continue
            ymd, side = parts[1], parts[3]
            if side not in ("C", "P"):
                continue
            try:
                oi = max(0.0, float(r.get("openInterest") or 0.0))
                turn = max(0.0, float(r.get("turnover24h") or 0.0))
            except Exception:
                oi, turn = 0.0, 0.0
            if side == "C":
                c_oi += oi
                c_turn += turn
            else:
                p_oi += oi
                p_turn += turn

            exp_ts = exp_ts_map.get(ymd)
            if exp_ts is None:
                exp_ts = _parse_bybit_opt_expiry_ts(ymd)
                if exp_ts is None:
                    continue
                exp_ts_map[ymd] = exp_ts
            tte_h = (exp_ts - now_ts) / 3600.0
            if tte_h < 4.0:
                continue
            try:
                iv = float(r.get("markIv") or 0.0)
                delta = float(r.get("delta"))
            except Exception:
                continue
            if not (0.05 <= iv <= 5.0 and np.isfinite(delta)):
                continue
            by_exp.setdefault(ymd, {"C": [], "P": []})[side].append((delta, iv))

        if c_oi > 0.0:
            out[f"{a}_byb_opt_pc_oi_ratio"] = p_oi / c_oi
        if c_turn > 0.0:
            out[f"{a}_byb_opt_pc_turnover_ratio"] = p_turn / c_turn
        out[f"{a}_byb_opt_tot_oi"] = c_oi + p_oi
        out[f"{a}_byb_opt_tot_turnover"] = c_turn + p_turn

        exps = sorted(
            ((exp_ts_map[ymd] - now_ts) / 3600.0, ymd)
            for ymd, b in by_exp.items()
            if len(b["C"]) >= 3 and len(b["P"]) >= 3
        )
        if not exps:
            continue
        sel1 = exps[0]
        cands_1_7d = [e for e in exps if e[1] != sel1[1] and 24.0 <= e[0] <= 168.0]
        if cands_1_7d:
            sel2 = cands_1_7d[0]
        else:
            cands_gt24 = [e for e in exps if e[1] != sel1[1] and e[0] >= 24.0]
            sel2 = cands_gt24[0] if cands_gt24 else (exps[1] if len(exps) > 1 else None)

        for slot, sel in (("opt1", sel1), ("opt2", sel2)):
            if sel is None:
                continue
            tte_h, ymd = sel
            calls = by_exp[ymd]["C"]
            puts = by_exp[ymd]["P"]
            iv_c50 = _interp_iv_at_delta(calls, 0.50)
            iv_p50 = _interp_iv_at_delta(puts, -0.50)
            if np.isfinite(iv_c50) and np.isfinite(iv_p50):
                atm_iv = 0.5 * (iv_c50 + iv_p50)
            elif np.isfinite(iv_c50):
                atm_iv = iv_c50
            else:
                atm_iv = iv_p50
            iv_c25 = _interp_iv_at_delta(calls, 0.25)
            iv_p25 = _interp_iv_at_delta(puts, -0.25)
            iv_c10 = _interp_iv_at_delta(calls, 0.10)
            iv_p10 = _interp_iv_at_delta(puts, -0.10)
            out[f"{a}_byb_{slot}_tte_h"] = float(tte_h)
            out[f"{a}_byb_{slot}_atm_iv"] = float(atm_iv) if np.isfinite(atm_iv) else np.nan
            if np.isfinite(iv_c25) and np.isfinite(iv_p25):
                out[f"{a}_byb_{slot}_rr25_skew"] = float(iv_c25 - iv_p25)
            if np.isfinite(iv_c10) and np.isfinite(iv_p10) and np.isfinite(atm_iv):
                out[f"{a}_byb_{slot}_bf10"] = float(0.5 * (iv_c10 + iv_p10) - atm_iv)
    return out


async def sample_global_derivatives(session: aiohttp.ClientSession, now_ts: float) -> dict[str, float]:
    """Fetch COIN-M term-structure basis + Binance Options IV + Bybit V5 Options IV surface in parallel."""
    dapi_res, eapi_mark, eapi_ticker, byb_btc, byb_eth = await asyncio.gather(
        fetch_json(session, f"{DAPI_REST}/dapi/v1/premiumIndex", timeout_s=7.0),
        fetch_json(session, f"{EAPI_REST}/eapi/v1/mark", timeout_s=8.0),
        fetch_json(session, f"{EAPI_REST}/eapi/v1/ticker", timeout_s=8.0),
        fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=option&baseCoin=BTC", timeout_s=8.0),
        fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=option&baseCoin=ETH", timeout_s=8.0),
        return_exceptions=True,
    )
    out: dict[str, float] = {}
    out.update(compute_coinm_term_structure(dapi_res if isinstance(dapi_res, list) else None, now_ts))
    out.update(
        compute_options_iv_surface(
            eapi_mark if isinstance(eapi_mark, list) else None,
            eapi_ticker if isinstance(eapi_ticker, list) else None,
            now_ts,
        )
    )
    byb_btc_list = ((byb_btc.get("result") or {}).get("list")) if isinstance(byb_btc, dict) else None
    byb_eth_list = ((byb_eth.get("result") or {}).get("list")) if isinstance(byb_eth, dict) else None
    out.update(compute_bybit_options_iv_surface(byb_btc_list, byb_eth_list, now_ts))
    return out


def flush_parquet(rows: list[dict], out_dir: Path) -> Path | None:
    if not rows:
        return None
    df_new = pd.DataFrame(rows)
    df_new["_day"] = [
        datetime.fromtimestamp(int(tm) * 60, tz=timezone.utc).strftime("%Y-%m-%d")
        for tm in df_new["ts_min"].tolist()
    ]
    last_path: Path | None = None
    for day_str, grp in df_new.groupby("_day", sort=True):
        grp_clean = grp.drop(columns=["_day"]).reset_index(drop=True)
        out_path = out_dir / f"l2_metrics_{day_str}.parquet"
        if out_path.exists():
            try:
                df_old = pd.read_parquet(out_path)
                df_all = (
                    pd.concat([df_old, grp_clean], ignore_index=True, sort=False)
                    .drop_duplicates(subset=["ts_min"], keep="last")
                    .sort_values("ts_min")
                    .reset_index(drop=True)
                )
            except Exception as exc:
                rescue = out_dir / f"l2_metrics_{day_str}_rescue_{int(time.time())}.parquet"
                grp_clean.to_parquet(rescue, engine="pyarrow", compression="snappy", index=False)
                print(
                    f"[{utc_str(time.time())}] [WARN] Failed reading {out_path.name} ({exc}); "
                    f"preserved historical file and wrote batch to {rescue.name}",
                    flush=True,
                )
                last_path = rescue
                continue
        else:
            df_all = grp_clean.drop_duplicates(subset=["ts_min"], keep="last").sort_values("ts_min").reset_index(drop=True)
        tmp = out_path.with_suffix(".parquet.tmp")
        df_all.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
        os.replace(tmp, out_path)
        last_path = out_path
    return last_path


async def run_recorder(out_dir: Path, flush_every_min: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    last_metrics: dict[str, dict[str, float]] = {}
    buf: list[dict] = []
    last_min = -1
    did_first_flush = False
    stop_event = asyncio.Event()
    try:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_event.set)
    except (NotImplementedError, RuntimeError):
        pass

    print(f"=== 1m L2 12-Level + 5m Metrics + COIN-M Basis + Options IV Recorder -> {out_dir} ===", flush=True)

    connector = aiohttp.TCPConnector(limit=32, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            while not stop_event.is_set():
                now = time.time()
                cur_min = int(now // 60)
                if cur_min > last_min and (now % 60.0) >= 0.4:
                    last_min = cur_min
                    fetch_met = (cur_min % 5 == 0) or (len(last_metrics) < 2)
                    r_btc, r_eth, r_glob = await asyncio.gather(
                        sample_symbol_minute(session, "BTCUSDT", last_metrics, fetch_met),
                        sample_symbol_minute(session, "ETHUSDT", last_metrics, fetch_met),
                        sample_global_derivatives(session, now),
                    )
                    rec: dict[str, float | int | str] = {
                        "ts_min": cur_min,
                        "ts_sec": int(time.time()),
                        "timestamp_utc": datetime.fromtimestamp(cur_min * 60, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    rec.update(r_btc)
                    rec.update(r_eth)
                    rec.update(r_glob)
                    buf.append(rec)
                    if len(buf) >= flush_every_min or not did_first_flush:
                        p = flush_parquet(buf, out_dir)
                        buf.clear()
                        did_first_flush = True
                        if p:
                            print(
                                f"[{utc_str(time.time())}] Flushed {p.name} ({p.stat().st_size/1024:.1f} KB) | "
                                f"BTC_idx={rec.get('btc_live_idx', 0):.2f} bid10={rec.get('btc_dep_bid10', 0)/1e6:.1f}M "
                                f"cmQ1={rec.get('btc_cm_q1_ann_basis', np.nan)*100:+.2f}% "
                                f"IV1={rec.get('btc_opt1_atm_iv', np.nan)*100:.1f}% "
                                f"BybIV1={rec.get('btc_byb_opt1_atm_iv', np.nan)*100:.1f}% "
                                f"RR25={rec.get('btc_opt1_rr25_skew', np.nan)*100:+.2f}% "
                                f"BybRR25={rec.get('btc_byb_opt1_rr25_skew', np.nan)*100:+.2f}%",
                                flush=True,
                            )
                next_wake = (int(time.time() // 60) + 1) * 60 + 0.45
                sleep_s = max(0.1, min(5.0, next_wake - time.time()))
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
        finally:
            if buf:
                p = flush_parquet(buf, out_dir)
                if p:
                    print(f"[{utc_str(time.time())}] Final flush -> {p.name} ({p.stat().st_size/1024:.1f} KB)", flush=True)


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
