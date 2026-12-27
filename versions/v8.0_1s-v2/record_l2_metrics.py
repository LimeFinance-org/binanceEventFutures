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
BYB_EXTRA_NEAR_BANDS = (("005", 0.0005), ("010", 0.0010))
GATE_QUANTO_MULT = {"btc": 0.0001, "eth": 0.01}
FAPI_REST = "https://fapi.binance.com"
SPOT_REST = "https://api.binance.com"
DAPI_REST = "https://dapi.binance.com"
EAPI_REST = "https://eapi.binance.com"
BYBIT_REST = "https://api.bybit.com"
GATE_REST = "https://api.gateio.ws/api/v4"


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def compute_12_depth_levels(bids: list, asks: list, include_near: bool = False) -> dict[str, float]:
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
        b_span = max(0.0, (mid - float(bp[-1])) / mid * 10000.0)
        a_span = max(0.0, (float(ap[-1]) - mid) / mid * 10000.0)
        out["ob_span_bps"] = float(min(b_span, a_span))
        bands = (BYB_EXTRA_NEAR_BANDS + DEPTH_BANDS) if include_near else DEPTH_BANDS
        for tag, pct in bands:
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


def _extract_bybit_kline_pair(rows: list | None, cur_min: int) -> tuple[list | None, list | None]:
    """
    Bybit V5 klines are returned newest-first (`list[0]` = current candle, `list[1]` = previous completed candle).
    Match explicitly by UTC minute start_ms with safe chronological fallback so clock skew never mixes bars.
    Returns `(prev_completed_row, cur_open_row)`.
    """
    if not isinstance(rows, list) or not rows:
        return None, None
    parsed: list[tuple[int, list]] = []
    for r in rows:
        if isinstance(r, list) and len(r) >= 5:
            try:
                parsed.append((int(r[0]), r))
            except Exception:
                continue
    if not parsed:
        return None, None
    parsed.sort(key=lambda x: x[0])
    cur_ms = cur_min * 60000
    prev_ms = (cur_min - 1) * 60000
    by_ts = {ts: r for ts, r in parsed}
    k_prev = by_ts.get(prev_ms)
    k_cur = by_ts.get(cur_ms)
    if k_cur is None and parsed[-1][0] >= cur_ms - 60000:
        k_cur = parsed[-1][1]
    if k_prev is None:
        older = [r for ts, r in parsed if ts < (int(k_cur[0]) if k_cur is not None else cur_ms)]
        k_prev = older[-1] if older else (parsed[-2][1] if len(parsed) >= 2 else parsed[0][1])
    return k_prev, k_cur


def compute_bybit_delivery_basis(
    lin_rows: list[dict] | None,
    inv_rows: list[dict] | None,
    now_ts: float,
) -> dict[str, float]:
    """
    Extract Bybit BTC/ETH quarterly (Q1/Q2) delivery futures basis relative to Bybit official indexPrice:
      - Linear USDT delivery (`BTCUSDT-26MAR27`, `BTCUSDT-25JUN27`, ...): `{a}_byb_q{1,2}_{basis,ann_basis,dte_d}`
      - Inverse COIN-M delivery (`BTCUSDH27`, `BTCUSDM27`, ...): `{a}_byb_inv_q{1,2}_{basis,ann_basis,dte_d}`
    """
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for pfx in ("byb", "byb_inv"):
            for q in ("q1", "q2"):
                for k in ("basis", "ann_basis", "dte_d"):
                    out[f"{a}_{pfx}_{q}_{k}"] = np.nan

    q_months = ("MAR", "JUN", "SEP", "DEC")
    if isinstance(lin_rows, list):
        for coin, a in (("BTC", "btc"), ("ETH", "eth")):
            q_cands: list[tuple[float, float, float]] = []
            all_cands: list[tuple[float, float, float]] = []
            for r in lin_rows:
                if not isinstance(r, dict):
                    continue
                sym = str(r.get("symbol", "")).upper()
                if not (sym.startswith(f"{coin}USDT-") or sym.startswith(f"{coin}-")):
                    continue
                try:
                    deliv_ms = int(r.get("deliveryTime") or 0)
                    mk = float(r.get("markPrice") or 0.0)
                    ix = float(r.get("indexPrice") or 0.0)
                except Exception:
                    continue
                if deliv_ms <= 0 or mk <= 0.0 or ix <= 0.0:
                    continue
                exp_ts = deliv_ms / 1000.0
                if (exp_ts - now_ts) <= 3600.0:
                    continue
                item = (exp_ts, mk, ix)
                all_cands.append(item)
                if any(m in sym for m in q_months):
                    q_cands.append(item)
            chosen = sorted(q_cands, key=lambda t: t[0])
            if len(chosen) < 2:
                chosen = sorted(all_cands, key=lambda t: t[0])
            for q_idx, q_tag in ((0, "q1"), (1, "q2")):
                if len(chosen) > q_idx:
                    exp_ts, mk, ix = chosen[q_idx]
                    dte_d = max(1.0 / 24.0, (exp_ts - now_ts) / 86400.0)
                    basis = (mk / ix) - 1.0
                    out[f"{a}_byb_{q_tag}_basis"] = basis
                    out[f"{a}_byb_{q_tag}_ann_basis"] = basis * (365.0 / dte_d)
                    out[f"{a}_byb_{q_tag}_dte_d"] = dte_d

    if isinstance(inv_rows, list):
        for coin, a in (("BTCUSD", "btc"), ("ETHUSD", "eth")):
            inv_cands: list[tuple[float, float, float]] = []
            for r in inv_rows:
                if not isinstance(r, dict):
                    continue
                sym = str(r.get("symbol", "")).upper()
                if not sym.startswith(coin) or sym == coin:
                    continue
                try:
                    deliv_ms = int(r.get("deliveryTime") or 0)
                    mk = float(r.get("markPrice") or 0.0)
                    ix = float(r.get("indexPrice") or 0.0)
                except Exception:
                    continue
                if deliv_ms <= 0 or mk <= 0.0 or ix <= 0.0:
                    continue
                exp_ts = deliv_ms / 1000.0
                if (exp_ts - now_ts) <= 3600.0:
                    continue
                inv_cands.append((exp_ts, mk, ix))
            inv_cands.sort(key=lambda t: t[0])
            for q_idx, q_tag in ((0, "q1"), (1, "q2")):
                if len(inv_cands) > q_idx:
                    exp_ts, mk, ix = inv_cands[q_idx]
                    dte_d = max(1.0 / 24.0, (exp_ts - now_ts) / 86400.0)
                    basis = (mk / ix) - 1.0
                    out[f"{a}_byb_inv_{q_tag}_basis"] = basis
                    out[f"{a}_byb_inv_{q_tag}_ann_basis"] = basis * (365.0 / dte_d)
                    out[f"{a}_byb_inv_{q_tag}_dte_d"] = dte_d
    return out


def _extract_gate_kline_pair(rows: list | None, cur_min: int) -> tuple[dict | None, dict | None]:
    """Extract (prev_completed_bar, cur_open_bar) from Gate v4 futures/usdt/candlesticks dicts."""
    if not isinstance(rows, list) or not rows:
        return None, None
    parsed: list[tuple[int, dict]] = []
    for r in rows:
        if isinstance(r, dict) and "t" in r:
            try:
                parsed.append((int(r["t"]), r))
            except Exception:
                continue
    if not parsed:
        return None, None
    parsed.sort(key=lambda x: x[0])
    cur_s = cur_min * 60
    prev_s = (cur_min - 1) * 60
    by_ts = {ts: r for ts, r in parsed}
    k_prev = by_ts.get(prev_s)
    k_cur = by_ts.get(cur_s)
    if k_cur is None and parsed[-1][0] >= cur_s - 60:
        k_cur = parsed[-1][1]
    if k_prev is None:
        older = [r for ts, r in parsed if ts < (int(k_cur["t"]) if k_cur is not None else cur_s)]
        k_prev = older[-1] if older else (parsed[-2][1] if len(parsed) >= 2 else parsed[0][1])
    return k_prev, k_cur


def _compute_gate_depth(ob_js: dict | None, qty_mult: float = 1.0, is_futures: bool = False) -> dict[str, float]:
    """Compute depth bands from Gate Spot ([[p,q],...]) or Gate Futures ([{'p':..,'s':..},...]) REST orderbook."""
    if not isinstance(ob_js, dict):
        return {}
    raw_b = ob_js.get("bids") or []
    raw_a = ob_js.get("asks") or []
    if not raw_b or not raw_a:
        return {}
    if is_futures and isinstance(raw_b[0], dict):
        bids = [[x["p"], float(x["s"]) * qty_mult] for x in raw_b if "p" in x and "s" in x]
        asks = [[x["p"], float(x["s"]) * qty_mult] for x in raw_a if "p" in x and "s" in x]
    else:
        bids = [[x[0], float(x[1]) * qty_mult] for x in raw_b if len(x) >= 2]
        asks = [[x[0], float(x[1]) * qty_mult] for x in raw_a if len(x) >= 2]
    return compute_12_depth_levels(bids, asks, include_near=True)


def compute_gate_liq_1m(liq_rows: list | None, asset: str, cur_min: int) -> dict[str, float]:
    """Aggregate Gate Futures liquidations over the previous completed UTC minute [(cur_min-1)*60, cur_min*60)."""
    lo_s = (cur_min - 1) * 60
    hi_s = cur_min * 60
    sell_qv = buy_qv = 0.0
    cnt = 0.0
    mult = GATE_QUANTO_MULT[asset]
    if isinstance(liq_rows, list):
        for r in liq_rows:
            if not isinstance(r, dict):
                continue
            try:
                t_s = int(r.get("time") or 0)
                if not (lo_s <= t_s < hi_s):
                    continue
                px = float(r.get("fill_price") or r.get("order_price") or 0.0)
                sz = float(r.get("size") or 0.0)
            except Exception:
                continue
            if px <= 0.0 or sz == 0.0:
                continue
            notl = px * abs(sz) * mult
            # On Gate liq_orders: negative size = long position liquidated (sell order), positive = short liquidated (buy order)
            if sz < 0.0:
                sell_qv += notl
            else:
                buy_qv += notl
            cnt += 1.0
    return {
        f"{asset}_gate_liq_sell_qv1m": sell_qv,
        f"{asset}_gate_liq_buy_qv1m": buy_qv,
        f"{asset}_gate_liq_cnt1m": cnt,
    }


def _norm_exchange_key(name: str) -> str:
    n = str(name or "").strip().lower()
    mapping = {
        "binance": "bin",
        "bybit": "byb",
        "okex": "okx",
        "okx": "okx",
        "coinbase": "cb",
        "gateio": "gate",
        "gate": "gate",
        "kucoin": "kc",
        "bitget": "bg",
        "mexc": "mexc",
        "kraken": "krk",
        "bitstamp": "bstp",
        "crypto": "cdc",
        "bitfinex": "bfx",
    }
    return mapping.get(n, n[:6])


def compute_three_exchange_constituents(
    bin_btc: dict | None,
    bin_eth: dict | None,
    byb_btc: dict | None,
    byb_eth: dict | None,
    gate_btc: dict | None,
    gate_eth: dict | None,
) -> dict[str, float]:
    """
    Record live official index constituent weights & max cross-venue dispersion (bps) across Binance, Bybit, and Gate.
    Captures Bybit's hourly dynamic volume-based weights and any constituent exclusions (un-backfillable via REST!).
    """
    out: dict[str, float] = {}
    specs = (
        ("bin", ("bin", "okx", "cb", "gate", "kc", "mexc", "bg", "byb")),
        ("byb", ("bin", "byb", "gate", "okx", "cb", "krk", "kc", "bg")),
        ("gate", ("bin", "byb", "okx", "gate", "bg", "mexc")),
    )
    for a in ("btc", "eth"):
        for ex, ven_list in specs:
            for v in ven_list:
                out[f"{a}_{ex}_w_{v}"] = np.nan
            out[f"{a}_{ex}_const_spread_max_bp"] = np.nan

    def _fill(a: str, ex: str, items: list | None, px_key: str) -> None:
        if not isinstance(items, list) or not items:
            return
        prices: list[float] = []
        valid_any = False
        parsed_w: dict[str, float] = {}
        for it in items:
            if not isinstance(it, dict):
                continue
            vk = _norm_exchange_key(it.get("exchange", ""))
            try:
                w = float(it.get("weight") or 0.0)
                p = float(it.get(px_key) or it.get("price") or 0.0)
            except Exception:
                continue
            col = f"{a}_{ex}_w_{vk}"
            if col in out:
                parsed_w[col] = parsed_w.get(col, 0.0) + w
                valid_any = True
            if p > 0.0:
                prices.append(p)
        if valid_any:
            for ex_s, ven_list in specs:
                if ex_s == ex:
                    for v in ven_list:
                        out[f"{a}_{ex}_w_{v}"] = parsed_w.get(f"{a}_{ex}_w_{v}", 0.0)
                    break
            if len(prices) >= 2:
                med = float(np.median(prices))
                if med > 0.0:
                    out[f"{a}_{ex}_const_spread_max_bp"] = float((max(prices) - min(prices)) / med * 10000.0)

    for a, d in (("btc", bin_btc), ("eth", bin_eth)):
        if isinstance(d, dict):
            _fill(a, "bin", d.get("constituents"), "price")
    for a, d in (("btc", byb_btc), ("eth", byb_eth)):
        if isinstance(d, dict):
            _fill(a, "byb", (d.get("result") or {}).get("components"), "equivalentPrice")
    for a, d in (("btc", gate_btc), ("eth", gate_eth)):
        if isinstance(d, dict):
            _fill(a, "gate", d.get("constituents"), "price")
    return out


def compute_gate_delivery_basis(deliv_rows: list[dict] | None, now_ts: float) -> dict[str, float]:
    """Extract Gate USDT quarterly delivery futures basis relative to Gate official index_price."""
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for q in ("q1", "q2"):
            for k in ("basis", "ann_basis", "dte_d"):
                out[f"{a}_gate_{q}_{k}"] = np.nan
    if not isinstance(deliv_rows, list):
        return out
    q_months = ("03", "06", "09", "12")
    for pfx, a in (("BTC_USDT_", "btc"), ("ETH_USDT_", "eth")):
        q_cands: list[tuple[float, float, float]] = []
        all_cands: list[tuple[float, float, float]] = []
        for r in deliv_rows:
            if not isinstance(r, dict):
                continue
            c = str(r.get("contract", "")).upper()
            if not c.startswith(pfx):
                continue
            ymd = c[len(pfx):]
            if len(ymd) != 8 or not ymd.isdigit():
                continue
            try:
                exp_ts = datetime(int(ymd[0:4]), int(ymd[4:6]), int(ymd[6:8]), 8, 0, 0, tzinfo=timezone.utc).timestamp()
                mk = float(r.get("mark_price") or 0.0)
                ix = float(r.get("index_price") or 0.0)
            except Exception:
                continue
            if (exp_ts - now_ts) <= 3600.0 or mk <= 0.0 or ix <= 0.0:
                continue
            item = (exp_ts, mk, ix)
            all_cands.append(item)
            if ymd[4:6] in q_months:
                q_cands.append(item)
        chosen = sorted(q_cands, key=lambda t: t[0])
        if len(chosen) < 2:
            chosen = sorted(all_cands, key=lambda t: t[0])
        for q_idx, q_tag in ((0, "q1"), (1, "q2")):
            if len(chosen) > q_idx:
                exp_ts, mk, ix = chosen[q_idx]
                dte_d = max(1.0 / 24.0, (exp_ts - now_ts) / 86400.0)
                basis = (mk / ix) - 1.0
                out[f"{a}_gate_{q_tag}_basis"] = basis
                out[f"{a}_gate_{q_tag}_ann_basis"] = basis * (365.0 / dte_d)
                out[f"{a}_gate_{q_tag}_dte_d"] = dte_d
    return out


def compute_gate_options_iv_surface(
    btc_rows: list[dict] | None,
    eth_rows: list[dict] | None,
    now_ts: float,
) -> dict[str, float]:
    """Extract Gate.io Options IV surface (opt1 nearest >=4h, opt2 next 1-7d): atm_iv, rr25_skew, bf10."""
    out: dict[str, float] = {}
    for a in ("btc", "eth"):
        for slot in ("opt1", "opt2"):
            for k in ("tte_h", "atm_iv", "rr25_skew", "bf10"):
                out[f"{a}_gate_{slot}_{k}"] = np.nan
    for a, rows in (("btc", btc_rows), ("eth", eth_rows)):
        if not isinstance(rows, list):
            continue
        by_exp: dict[int, dict[str, list[tuple[float, float]]]] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            name = str(r.get("name", "")).upper()
            parts = name.split("-")
            if len(parts) < 4:
                continue
            side = parts[-1]
            if side not in ("C", "P"):
                continue
            try:
                exp_ts = int(r.get("expiration_time") or 0)
                iv = float(r.get("mark_iv") or 0.0)
                delta = float(r.get("delta"))
            except Exception:
                continue
            tte_h = (exp_ts - now_ts) / 3600.0
            if tte_h < 4.0 or not (0.05 <= iv <= 5.0 and np.isfinite(delta)):
                continue
            by_exp.setdefault(exp_ts, {"C": [], "P": []})[side].append((delta, iv))
        exps = sorted(
            ((exp_ts - now_ts) / 3600.0, exp_ts)
            for exp_ts, b in by_exp.items()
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
            tte_h, exp_ts = sel
            calls = by_exp[exp_ts]["C"]
            puts = by_exp[exp_ts]["P"]
            iv_c50 = _interp_iv_at_delta(calls, 0.50)
            iv_p50 = _interp_iv_at_delta(puts, -0.50)
            atm_iv = 0.5 * (iv_c50 + iv_p50) if (np.isfinite(iv_c50) and np.isfinite(iv_p50)) else (iv_c50 if np.isfinite(iv_c50) else iv_p50)
            iv_c25 = _interp_iv_at_delta(calls, 0.25)
            iv_p25 = _interp_iv_at_delta(puts, -0.25)
            iv_c10 = _interp_iv_at_delta(calls, 0.10)
            iv_p10 = _interp_iv_at_delta(puts, -0.10)
            out[f"{a}_gate_{slot}_tte_h"] = float(tte_h)
            out[f"{a}_gate_{slot}_atm_iv"] = float(atm_iv) if np.isfinite(atm_iv) else np.nan
            if np.isfinite(iv_c25) and np.isfinite(iv_p25):
                out[f"{a}_gate_{slot}_rr25_skew"] = float(iv_c25 - iv_p25)
            if np.isfinite(iv_c10) and np.isfinite(iv_p10) and np.isfinite(atm_iv):
                out[f"{a}_gate_{slot}_bf10"] = float(0.5 * (iv_c10 + iv_p10) - atm_iv)
    return out


async def sample_symbol_minute(
    session: aiohttp.ClientSession,
    sym: str,
    cur_min: int,
    last_metrics: dict[str, dict[str, float]],
    fetch_metrics: bool,
) -> dict[str, float]:
    a = "eth" if sym.startswith("ETH") else "btc"
    gate_sym = "ETH_USDT" if a == "eth" else "BTC_USDT"
    tasks = [
        fetch_json(session, f"{FAPI_REST}/fapi/v1/depth?symbol={sym}&limit=1000"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/premiumIndex?symbol={sym}"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/indexPriceKlines?pair={sym}&interval=1m&limit=2"),
        fetch_json(session, f"{FAPI_REST}/fapi/v1/klines?symbol={sym}&interval=1m&limit=2"),
        fetch_json(session, f"{SPOT_REST}/api/v3/klines?symbol={sym}&interval=1m&limit=2"),
        # Bybit V5 official 1m index/mark/linear klines (float64) + 500-level linear depth snapshot
        fetch_json(session, f"{BYBIT_REST}/v5/market/index-price-kline?category=linear&symbol={sym}&interval=1&limit=3"),
        fetch_json(session, f"{BYBIT_REST}/v5/market/mark-price-kline?category=linear&symbol={sym}&interval=1&limit=3"),
        fetch_json(session, f"{BYBIT_REST}/v5/market/kline?category=linear&symbol={sym}&interval=1&limit=3"),
        fetch_json(session, f"{BYBIT_REST}/v5/market/orderbook?category=linear&symbol={sym}&limit=500", timeout_s=7.0),
        # Gate.io V4 official 1m index/mark/linear klines (float64) + 300-level fut OB + 400-level spot OB + 1m liq orders
        fetch_json(session, f"{GATE_REST}/futures/usdt/candlesticks?contract=index_{gate_sym}&interval=1m&limit=3"),
        fetch_json(session, f"{GATE_REST}/futures/usdt/candlesticks?contract=mark_{gate_sym}&interval=1m&limit=3"),
        fetch_json(session, f"{GATE_REST}/futures/usdt/candlesticks?contract={gate_sym}&interval=1m&limit=3"),
        fetch_json(session, f"{GATE_REST}/futures/usdt/order_book?contract={gate_sym}&limit=300", timeout_s=7.0),
        fetch_json(session, f"{GATE_REST}/spot/order_book?currency_pair={gate_sym}&limit=400", timeout_s=7.0),
        fetch_json(session, f"{GATE_REST}/futures/usdt/liq_orders?contract={gate_sym}&limit=50"),
    ]
    if fetch_metrics:
        tasks.extend([
            fetch_json(session, f"{FAPI_REST}/fapi/v1/openInterest?symbol={sym}"),
            fetch_json(session, f"{FAPI_REST}/futures/data/topLongShortAccountRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/topLongShortPositionRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/globalLongShortAccountRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{FAPI_REST}/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=1"),
            fetch_json(session, f"{BYBIT_REST}/v5/market/account-ratio?category=linear&symbol={sym}&period=5min&limit=1"),
            fetch_json(session, f"{GATE_REST}/futures/usdt/contract_stats?contract={gate_sym}&interval=5m&limit=1"),
        ])
    res = await asyncio.gather(*tasks, return_exceptions=True)

    row: dict[str, float] = {}
    depth_js = res[0] if isinstance(res[0], dict) else None
    if depth_js:
        d12 = compute_12_depth_levels(depth_js.get("bids") or [], depth_js.get("asks") or [])
        for k, v in d12.items():
            if k != "ob_span_bps":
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

    # Bybit V5 1m official index/mark/linear klines (float64)
    byb_ix_js = res[5] if isinstance(res[5], dict) else None
    if byb_ix_js:
        kp, kc = _extract_bybit_kline_pair((byb_ix_js.get("result") or {}).get("list"), cur_min)
        if kp is not None:
            row[f"{a}_byb_idx_prev_open"] = float(kp[1])
            row[f"{a}_byb_idx_prev_high"] = float(kp[2])
            row[f"{a}_byb_idx_prev_low"] = float(kp[3])
            row[f"{a}_byb_idx_prev_close"] = float(kp[4])
        if kc is not None:
            row[f"{a}_byb_idx_cur_open"] = float(kc[1])

    byb_mk_js = res[6] if isinstance(res[6], dict) else None
    if byb_mk_js:
        kp, kc = _extract_bybit_kline_pair((byb_mk_js.get("result") or {}).get("list"), cur_min)
        if kp is not None:
            row[f"{a}_byb_mark_prev_open"] = float(kp[1])
            row[f"{a}_byb_mark_prev_high"] = float(kp[2])
            row[f"{a}_byb_mark_prev_low"] = float(kp[3])
            row[f"{a}_byb_mark_prev_close"] = float(kp[4])
        if kc is not None:
            row[f"{a}_byb_mark_cur_open"] = float(kc[1])

    byb_kl_js = res[7] if isinstance(res[7], dict) else None
    if byb_kl_js:
        kp, kc = _extract_bybit_kline_pair((byb_kl_js.get("result") or {}).get("list"), cur_min)
        if kp is not None:
            row[f"{a}_byb_fut_prev_open"] = float(kp[1])
            row[f"{a}_byb_fut_prev_high"] = float(kp[2])
            row[f"{a}_byb_fut_prev_low"] = float(kp[3])
            row[f"{a}_byb_fut_prev_close"] = float(kp[4])
            if len(kp) >= 7:
                row[f"{a}_byb_fut_prev_vol"] = float(kp[5])
                row[f"{a}_byb_fut_prev_qv"] = float(kp[6])
        if kc is not None:
            row[f"{a}_byb_fut_cur_open"] = float(kc[1])

    # Bybit V5 linear 500-level depth snapshot
    byb_ob_js = res[8] if isinstance(res[8], dict) else None
    if byb_ob_js:
        ob_res = byb_ob_js.get("result") or {}
        bd = compute_12_depth_levels(ob_res.get("b") or [], ob_res.get("a") or [], include_near=True)
        for k, v in bd.items():
            if k == "ob_span_bps":
                row[f"{a}_byb_ob500_span_bps"] = v
            elif k in ("mid", "spread_bps"):
                row[f"{a}_byb_dep_{k}"] = v
            else:
                row[f"{a}_byb_{k}"] = v

    # Gate.io V4 1m official index/mark/linear klines (float64)
    g_ix = res[9] if isinstance(res[9], list) else None
    if g_ix:
        kp, kc = _extract_gate_kline_pair(g_ix, cur_min)
        if kp is not None:
            row[f"{a}_gate_idx_prev_open"] = float(kp["o"])
            row[f"{a}_gate_idx_prev_high"] = float(kp["h"])
            row[f"{a}_gate_idx_prev_low"] = float(kp["l"])
            row[f"{a}_gate_idx_prev_close"] = float(kp["c"])
        if kc is not None:
            row[f"{a}_gate_idx_cur_open"] = float(kc["o"])

    g_mk = res[10] if isinstance(res[10], list) else None
    if g_mk:
        kp, kc = _extract_gate_kline_pair(g_mk, cur_min)
        if kp is not None:
            row[f"{a}_gate_mark_prev_open"] = float(kp["o"])
            row[f"{a}_gate_mark_prev_high"] = float(kp["h"])
            row[f"{a}_gate_mark_prev_low"] = float(kp["l"])
            row[f"{a}_gate_mark_prev_close"] = float(kp["c"])
        if kc is not None:
            row[f"{a}_gate_mark_cur_open"] = float(kc["o"])

    g_fl = res[11] if isinstance(res[11], list) else None
    if g_fl:
        kp, kc = _extract_gate_kline_pair(g_fl, cur_min)
        if kp is not None:
            row[f"{a}_gate_fut_prev_open"] = float(kp["o"])
            row[f"{a}_gate_fut_prev_high"] = float(kp["h"])
            row[f"{a}_gate_fut_prev_low"] = float(kp["l"])
            row[f"{a}_gate_fut_prev_close"] = float(kp["c"])
            if "sum" in kp and kp["sum"] not in (None, ""):
                row[f"{a}_gate_fut_prev_qv"] = float(kp["sum"])
        if kc is not None:
            row[f"{a}_gate_fut_cur_open"] = float(kc["o"])

    # Gate Futures 300-level & Spot 400-level far-end depth snapshots
    g_fob = _compute_gate_depth(res[12] if isinstance(res[12], dict) else None, qty_mult=GATE_QUANTO_MULT[a], is_futures=True)
    for k, v in g_fob.items():
        if k == "ob_span_bps":
            row[f"{a}_gate_fut_ob300_span_bps"] = v
        elif k in ("mid", "spread_bps"):
            row[f"{a}_gate_fut_dep_{k}"] = v
        else:
            row[f"{a}_gate_fut_{k}"] = v

    g_sob = _compute_gate_depth(res[13] if isinstance(res[13], dict) else None, qty_mult=1.0, is_futures=False)
    for k, v in g_sob.items():
        if k == "ob_span_bps":
            row[f"{a}_gate_spot_ob400_span_bps"] = v
        elif k in ("mid", "spread_bps"):
            row[f"{a}_gate_spot_dep_{k}"] = v
        else:
            row[f"{a}_gate_spot_{k}"] = v

    # Gate 1m completed-minute liquidation aggregation
    row.update(compute_gate_liq_1m(res[14] if isinstance(res[14], list) else None, a, cur_min))

    if fetch_metrics and len(res) >= 22:
        m = last_metrics.setdefault(sym, {})
        oi_js = res[15] if isinstance(res[15], dict) else None
        if oi_js and "openInterest" in oi_js:
            m["met_oi"] = float(oi_js["openInterest"])
        for idx_r, key in ((16, "met_top_acct_ls"), (17, "met_top_pos_ls"), (18, "met_global_ls"), (19, "met_taker_ls")):
            lst = res[idx_r] if isinstance(res[idx_r], list) and len(res[idx_r]) > 0 else None
            if lst and isinstance(lst[0], dict):
                val = lst[0].get("longShortRatio") or lst[0].get("buySellRatio")
                if val is not None:
                    m[key] = float(val)
        byb_ar_js = res[20] if isinstance(res[20], dict) else None
        if byb_ar_js:
            ar_lst = ((byb_ar_js.get("result") or {}).get("list")) or []
            if ar_lst and isinstance(ar_lst[0], dict):
                br = float(ar_lst[0].get("buyRatio") or np.nan)
                sr = float(ar_lst[0].get("sellRatio") or np.nan)
                if np.isfinite(br) and np.isfinite(sr):
                    m["byb_buy_ratio"] = br
                    m["byb_sell_ratio"] = sr
                    m["byb_acct_ls"] = (br / sr) if sr > 0.0 else np.nan
        gate_st = res[21] if isinstance(res[21], list) and len(res[21]) > 0 else None
        if gate_st and isinstance(gate_st[0], dict):
            g0 = gate_st[0]
            for src_k, dst_k in (
                ("lsr_account", "gate_lsr_acct"),
                ("lsr_taker", "gate_lsr_taker"),
                ("top_lsr_size", "gate_top_lsr_size"),
                ("open_interest", "gate_stats_oi"),
            ):
                if g0.get(src_k) not in (None, ""):
                    m[dst_k] = float(g0[src_k])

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


async def sample_global_derivatives(
    session: aiohttp.ClientSession,
    now_ts: float,
    last_global_5m: dict[str, float],
    fetch_5m: bool,
) -> dict[str, float]:
    """Fetch 1m COIN-M basis + Binance/Bybit/Gate Options IV + 5m Bybit/Gate delivery basis & 3-exchange constituent weights."""
    coros = [
        fetch_json(session, f"{DAPI_REST}/dapi/v1/premiumIndex", timeout_s=7.0),
        fetch_json(session, f"{EAPI_REST}/eapi/v1/mark", timeout_s=8.0),
        fetch_json(session, f"{EAPI_REST}/eapi/v1/ticker", timeout_s=8.0),
        fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=option&baseCoin=BTC", timeout_s=8.0),
        fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=option&baseCoin=ETH", timeout_s=8.0),
        fetch_json(session, f"{GATE_REST}/options/tickers?underlying=BTC_USDT", timeout_s=9.0),
        fetch_json(session, f"{GATE_REST}/options/tickers?underlying=ETH_USDT", timeout_s=9.0),
    ]
    if fetch_5m:
        coros.extend([
            fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=linear", timeout_s=8.0),
            fetch_json(session, f"{BYBIT_REST}/v5/market/tickers?category=inverse", timeout_s=8.0),
            fetch_json(session, f"{GATE_REST}/delivery/usdt/tickers", timeout_s=8.0),
            fetch_json(session, f"{FAPI_REST}/fapi/v1/constituents?symbol=BTCUSDT", timeout_s=7.0),
            fetch_json(session, f"{FAPI_REST}/fapi/v1/constituents?symbol=ETHUSDT", timeout_s=7.0),
            fetch_json(session, f"{BYBIT_REST}/v5/market/index-price-components?indexName=BTCUSDT", timeout_s=7.0),
            fetch_json(session, f"{BYBIT_REST}/v5/market/index-price-components?indexName=ETHUSDT", timeout_s=7.0),
            fetch_json(session, f"{GATE_REST}/futures/usdt/index_constituents/BTC_USDT", timeout_s=7.0),
            fetch_json(session, f"{GATE_REST}/futures/usdt/index_constituents/ETH_USDT", timeout_s=7.0),
        ])
    res = await asyncio.gather(*coros, return_exceptions=True)
    dapi_res, eapi_mark, eapi_ticker, byb_btc, byb_eth, gate_opt_btc, gate_opt_eth = res[:7]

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
    out.update(
        compute_gate_options_iv_surface(
            gate_opt_btc if isinstance(gate_opt_btc, list) else None,
            gate_opt_eth if isinstance(gate_opt_eth, list) else None,
            now_ts,
        )
    )

    if fetch_5m and len(res) >= 16:
        byb_lin_list = ((res[7].get("result") or {}).get("list")) if isinstance(res[7], dict) else None
        byb_inv_list = ((res[8].get("result") or {}).get("list")) if isinstance(res[8], dict) else None
        g5_new: dict[str, float] = {}
        g5_new.update(compute_bybit_delivery_basis(byb_lin_list, byb_inv_list, now_ts))
        g5_new.update(compute_gate_delivery_basis(res[9] if isinstance(res[9], list) else None, now_ts))
        g5_new.update(
            compute_three_exchange_constituents(
                res[10] if isinstance(res[10], dict) else None,
                res[11] if isinstance(res[11], dict) else None,
                res[12] if isinstance(res[12], dict) else None,
                res[13] if isinstance(res[13], dict) else None,
                res[14] if isinstance(res[14], dict) else None,
                res[15] if isinstance(res[15], dict) else None,
            )
        )
        for k, v in g5_new.items():
            if np.isfinite(v) or k not in last_global_5m:
                last_global_5m[k] = v
    out.update(last_global_5m)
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
    last_global_5m: dict[str, float] = {}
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

    print(f"=== 1m L2 12-Level + 5m Metrics + COIN-M Basis + Options IV + Bybit 1m/5m Recorder -> {out_dir} ===", flush=True)

    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            while not stop_event.is_set():
                now = time.time()
                cur_min = int(now // 60)
                if cur_min > last_min and (now % 60.0) >= 0.4:
                    last_min = cur_min
                    fetch_met = (cur_min % 5 == 0) or (len(last_metrics) < 2) or (not last_global_5m)
                    r_btc, r_eth, r_glob = await asyncio.gather(
                        sample_symbol_minute(session, "BTCUSDT", cur_min, last_metrics, fetch_met),
                        sample_symbol_minute(session, "ETHUSDT", cur_min, last_metrics, fetch_met),
                        sample_global_derivatives(session, now, last_global_5m, fetch_met),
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
                                f"Bin={rec.get('btc_live_idx', 0):.2f} Byb={rec.get('btc_byb_idx_cur_open', np.nan):.2f} "
                                f"Gate={rec.get('btc_gate_idx_cur_open', np.nan):.2f} "
                                f"BybW_gate={rec.get('btc_byb_w_gate', np.nan)*100:.1f}% "
                                f"IV1(B/By/G)={rec.get('btc_opt1_atm_iv', np.nan)*100:.1f}/"
                                f"{rec.get('btc_byb_opt1_atm_iv', np.nan)*100:.1f}/"
                                f"{rec.get('btc_gate_opt1_atm_iv', np.nan)*100:.1f}%",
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
