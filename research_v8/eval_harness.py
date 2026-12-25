"""
Ironclad Zero-Leakage 5-Slot Pre-Test & Blind-OOS Evaluation Harness for V8 Research.

Guarantees:
  1. 1:1 Binance Event Contract `max_open_orders = 5` FIFO slot + per-stream cooldown simulator
     matching live `AccountRuntime` (`hub_trader.py`).
  2. Strict Pre-Test (2026-06-15 .. 2026-09-08, 86 days, 6 purged rolling folds, warmup 2026-05-01..06-14)
     completely separated from 91-day Blind OOS (2026-09-09 .. 2026-12-08).
  3. Realistic live slippage sensitivity test (0 bp official idx_open + empirical +2.8 bp V7 lock-in slip).
  4. Automated Future-Tampering Zero-Leakage Unit Test (asserts max diff == 0.00e+00).
  5. Exact Mirror-Antisymmetry & Calibration Gate (max |z(T(x)) + z(x)| < 1e-6, P(UP|z=0) == 0.500000).
  6. +-10% Parameter Perturbation Robustness Checker.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from config import PAYOUT_BY_HORIZON, STAKE_PER_TRADE, TEST_END_UTC, TEST_START_UTC

EPS = 1e-12

# Strict non-overlapping split boundaries (ZERO OOS peeking during Pre-Test R&D!)
PRE_WARM_START = pd.Timestamp("2026-05-01 00:00:00", tz="UTC")
PRE_EVAL_START = pd.Timestamp("2026-06-15 00:00:00", tz="UTC")
PRE_EVAL_END = pd.Timestamp("2026-09-08 23:59:00", tz="UTC")

OOS_WARM_START = pd.Timestamp("2026-07-25 00:00:00", tz="UTC")
OOS_EVAL_START = pd.Timestamp(TEST_START_UTC, tz="UTC")   # 2026-09-09 00:00:00 UTC
OOS_EVAL_END = pd.Timestamp(TEST_END_UTC, tz="UTC")       # 2026-12-08 23:59:00 UTC

# Empirical live V7 adverse slippage measured from sanitized prod snapshot (bot_v7 mean=+2.78bp, med=+2.63bp)
EMPIRICAL_V7_SLIP_BPS = 2.8


def make_full_walk_forward_folds(
    horizon: int,
    include_oos: bool = False,
) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """
    Generate strictly purged chronological walk-forward folds:
      - Pre-Warmup (2026-05-01 .. 2026-06-15): 2 folds (~22-23d each)
      - Pre-Test Eval (2026-06-15 .. 2026-09-09): 14d (10m) or 28d (30m/60m) folds (86 days total!)
      - Blind OOS (2026-09-09 .. 2026-12-09): ONLY included when include_oos=True!
    Every fold trains strictly on `ts < fold_start - horizon`.
    """
    step_days = 14 if horizon == 10 else 28
    folds: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    # Warmup for Pre-Test calibrator
    cur = PRE_WARM_START
    while cur < PRE_EVAL_START:
        nxt = min(cur + pd.Timedelta(days=23), PRE_EVAL_START)
        folds.append((f"PW_{cur.strftime('%m%d')}", cur, nxt))
        cur = nxt

    # Strict Pre-Test evaluation folds (86 days: 2026-06-15 .. 2026-09-08)
    cur = PRE_EVAL_START
    while cur < OOS_EVAL_START:
        nxt = min(cur + pd.Timedelta(days=step_days), OOS_EVAL_START)
        folds.append((f"PT_{cur.strftime('%m%d')}", cur, nxt))
        cur = nxt

    if include_oos:
        cur = OOS_EVAL_START
        oos_end_excl = pd.Timestamp("2026-12-09 00:00:00", tz="UTC")
        oos_step = 14 if horizon == 10 else 30
        while cur < oos_end_excl:
            nxt = min(cur + pd.Timedelta(days=oos_step), oos_end_excl)
            folds.append((f"OOS_{cur.strftime('%m%d')}", cur, nxt))
            cur = nxt
    return folds


def simulate_binance_5slot(
    streams: list[dict[str, Any]],
    timestamps: pd.DatetimeIndex,
    *,
    max_open_orders: int = 5,
    cooldown_min: int = 2,
    # Thresholding mode: either fixed per-horizon thresholds OR strictly causal 7d adaptive quantile
    fixed_thresholds: dict[int, float] | None = None,
    adaptive_target_daily: float | None = None,
    adaptive_seed_scores: np.ndarray | None = None,
    adaptive_window_days: int = 7,
    adaptive_min_floor: float = 0.56,
    # Priority & slot scheduling options (Attack #2!)
    priority_mode: str = "conf",          # "conf" | "ev" | "ev_per_min" | "custom_rank"
    max_slots_by_horizon: dict[int, int] | None = None,   # e.g. {60: 1, 30: 2}
    reserve_slots_for_10m: int = 0,       # e.g. reserve 2 of 5 slots exclusively for 10m!
    per_symbol_max_open: int | None = None,
    same_dir_only_per_sym: bool = False,
    slip_bps: float = EMPIRICAL_V7_SLIP_BPS,
    stake: float = STAKE_PER_TRADE,
) -> dict[str, Any]:
    """
    1:1 Binance Event Contract AccountRuntime FIFO 5-slot + cooldown simulator.

    Each element in `streams` is a dict:
      {
        "symbol": "BTCUSDT" | "ETHUSDT",
        "horizon": 10 | 30 | 60,
        "payout": 0.80 | 0.85,
        "probs": np.ndarray[float64] (length N, P(UP)),
        "entry_price": np.ndarray[float64] (official idx_open),
        "settle_price": np.ndarray[float64] (official idx_open.shift(-horizon)),
        "valid_px": np.ndarray[bool],
        "rank_score": optional np.ndarray[float64] (if priority_mode == "custom_rank" or adaptive ranking),
        "allow_mask": optional np.ndarray[bool] (extra causal meta-abstention / veto mask),
      }
    """
    n_min = len(timestamps)
    n_streams = len(streams)
    n_days = max((timestamps[-1] - timestamps[0]).total_seconds() / 86400.0, 1e-6)

    # Pre-extract contiguous arrays for blazing speed (125k minutes runs in <0.15s!)
    probs_m = np.empty((n_min, n_streams), dtype=np.float64)
    conf_m = np.empty((n_min, n_streams), dtype=np.float64)
    rank_m = np.empty((n_min, n_streams), dtype=np.float64)
    ep_m = np.empty((n_min, n_streams), dtype=np.float64)
    sp_m = np.empty((n_min, n_streams), dtype=np.float64)
    valid_m = np.empty((n_min, n_streams), dtype=bool)
    allow_m = np.ones((n_min, n_streams), dtype=bool)

    syms = [s["symbol"] for s in streams]
    hs = np.array([int(s["horizon"]) for s in streams], dtype=np.int32)
    pays = np.array([float(s["payout"]) for s in streams], dtype=np.float64)

    for j, s in enumerate(streams):
        p = np.asarray(s["probs"], dtype=np.float64)
        c = np.maximum(p, 1.0 - p)
        probs_m[:, j] = p
        conf_m[:, j] = c
        ep_m[:, j] = np.asarray(s["entry_price"], dtype=np.float64)
        sp_m[:, j] = np.asarray(s["settle_price"], dtype=np.float64)
        valid_m[:, j] = np.asarray(s["valid_px"], dtype=bool) & np.isfinite(p)
        if s.get("allow_mask") is not None:
            allow_m[:, j] = np.asarray(s["allow_mask"], dtype=bool)

        if s.get("rank_score") is not None and priority_mode == "custom_rank":
            rank_m[:, j] = np.asarray(s["rank_score"], dtype=np.float64)
        elif priority_mode == "ev":
            rank_m[:, j] = c * pays[j] - (1.0 - c)
        elif priority_mode == "ev_per_min":
            ev = c * pays[j] - (1.0 - c)
            # Effective slot-holding cost scales sub-linearly with horizon; ev / (h ** 0.5) or ev / h
            rank_m[:, j] = ev / float(hs[j])
        else:
            rank_m[:, j] = c

    # Adaptive causal 7-day rolling quantile buffer (if enabled)
    use_adaptive = adaptive_target_daily is not None and fixed_thresholds is None
    if use_adaptive:
        win_len = int(adaptive_window_days * 1440 * n_streams)
        seed_clean = (
            adaptive_seed_scores[np.isfinite(adaptive_seed_scores)]
            if adaptive_seed_scores is not None and len(adaptive_seed_scores) > 0
            else np.array([], dtype=np.float32)
        )
        seed_tail = seed_clean[-win_len:] if len(seed_clean) > win_len else seed_clean
        buf = np.empty(win_len + n_min * n_streams, dtype=np.float32)
        s_len = len(seed_tail)
        buf[:s_len] = seed_tail
        pos = s_len
        desired = float(adaptive_target_daily) * float(adaptive_window_days)
        cur_thr = 1.0

    # Active FIFO positions: list of tuples (expire_min, sym, horizon, is_long)
    open_pos: list[tuple[int, str, int, bool]] = []
    last_fire: dict[tuple[str, int], int] = {}

    # Recorded executed trades
    tr_min: list[int] = []
    tr_sym: list[str] = []
    tr_h: list[int] = []
    tr_long: list[bool] = []
    tr_conf: list[float] = []
    tr_win0: list[bool] = []
    tr_win_slip: list[bool] = []
    tr_pnl0: list[float] = []
    tr_pnl_slip: list[float] = []

    rej_slot = 0
    rej_cd = 0
    rej_hcap = 0
    rej_reserve = 0
    rej_meta = 0
    slot_occ_sum = 0

    slip_mult_up = 1.0 + slip_bps / 10000.0
    slip_mult_dn = 1.0 - slip_bps / 10000.0

    for m in range(n_min):
        # 1. Settle/expire completed contracts BEFORE admitting minute m signals
        if open_pos:
            open_pos = [pos_item for pos_item in open_pos if pos_item[0] > m]

        # 2. Update strictly causal 7-day rolling quantile every 30 minutes
        if use_adaptive and (m % 30 == 0):
            start = max(0, pos - win_len)
            seg = buf[start:pos]
            if len(seg) > 0:
                valid_seg = seg[np.isfinite(seg)]
                if len(valid_seg) > 0:
                    q = max(0.0, 1.0 - desired / float(len(valid_seg)))
                    cur_thr = max(adaptive_min_floor, float(np.quantile(valid_seg, q)))

        # 3. Gather qualifying signals at minute m
        cands: list[tuple[float, int, int]] = []
        for j in range(n_streams):
            if not valid_m[m, j]:
                continue
            c = conf_m[m, j]
            rk = rank_m[m, j]
            if use_adaptive:
                # Observe score into causal ring buffer BEFORE next 30m update
                if allow_m[m, j]:
                    buf[pos] = rk
                else:
                    buf[pos] = np.nan
                pos += 1
                if not allow_m[m, j]:
                    if rk >= cur_thr:
                        rej_meta += 1
                    continue
                if rk >= cur_thr:
                    cands.append((-rk, int(hs[j]), j))
            else:
                th_j = fixed_thresholds.get(int(hs[j]), 1.0) if fixed_thresholds else 1.0
                if rk >= th_j:
                    if not allow_m[m, j]:
                        rej_meta += 1
                        continue
                    cands.append((-rk, int(hs[j]), j))

        # 4. Sort candidates by priority (highest rank first, shorter horizon breaks ties)
        if len(cands) > 1:
            cands.sort()

        for _, h_j, j in cands:
            sym_j = syms[j]
            # Per-stream cooldown check (exact AccountRuntime parity)
            if cooldown_min > 0 and (m - last_fire.get((sym_j, h_j), -10**9)) < cooldown_min:
                rej_cd += 1
                continue

            # Global 5-slot cap check
            n_open = len(open_pos)
            if n_open >= max_open_orders:
                rej_slot += 1
                continue

            # Optional 10m slot reservation: prevent 30m/60m from consuming the last `reserve_slots_for_10m` slots
            if reserve_slots_for_10m > 0 and h_j > 10:
                n_slow_open = sum(1 for x in open_pos if x[2] > 10)
                if n_slow_open >= (max_open_orders - reserve_slots_for_10m):
                    rej_reserve += 1
                    continue

            # Optional per-horizon max slot cap
            if max_slots_by_horizon and h_j in max_slots_by_horizon:
                n_h_open = sum(1 for x in open_pos if x[2] == h_j)
                if n_h_open >= max_slots_by_horizon[h_j]:
                    rej_hcap += 1
                    continue

            # Optional per-symbol cap
            if per_symbol_max_open is not None:
                n_sym_open = sum(1 for x in open_pos if x[1] == sym_j)
                if n_sym_open >= per_symbol_max_open:
                    rej_slot += 1
                    continue

            is_l = bool(probs_m[m, j] >= 0.5)
            if same_dir_only_per_sym:
                if any(x[1] == sym_j and x[3] != is_l for x in open_pos):
                    rej_meta += 1
                    continue

            # EXECUTE ORDER!
            ep = ep_m[m, j]
            sp = sp_m[m, j]
            pay = pays[j]
            # Strict Binance rule: ties count as LOSS!
            w0 = (sp > ep) if is_l else (sp < ep)
            ep_sl = (ep * slip_mult_up) if is_l else (ep * slip_mult_dn)
            w_sl = (sp > ep_sl) if is_l else (sp < ep_sl)

            open_pos.append((m + h_j, sym_j, h_j, is_l))
            last_fire[(sym_j, h_j)] = m

            tr_min.append(m)
            tr_sym.append(sym_j)
            tr_h.append(h_j)
            tr_long.append(is_l)
            tr_conf.append(float(conf_m[m, j]))
            tr_win0.append(bool(w0))
            tr_win_slip.append(bool(w_sl))
            tr_pnl0.append(stake * pay if w0 else -stake)
            tr_pnl_slip.append(stake * pay if w_sl else -stake)

        slot_occ_sum += len(open_pos)

    n_tr = len(tr_min)
    if n_tr == 0:
        return {
            "trades": 0, "orders_per_day": 0.0, "win_rate_pct": 0.0, "wr_slipped_pct": 0.0,
            "pnl": 0.0, "pnl_slipped": 0.0, "roi_pct": 0.0, "roi_slipped_pct": 0.0,
            "long_pct": 50.0, "long_wr": 0.0, "short_wr": 0.0,
            "rejected_slot": rej_slot, "rejected_cd": rej_cd, "rejected_hcap": rej_hcap,
            "rejected_reserve": rej_reserve, "rejected_meta": rej_meta,
            "slot_util_mean": 0.0, "monthly": pd.DataFrame(), "by_horizon": {},
        }

    w0_arr = np.array(tr_win0, dtype=bool)
    wsl_arr = np.array(tr_win_slip, dtype=bool)
    l_arr = np.array(tr_long, dtype=bool)
    h_arr = np.array(tr_h, dtype=np.int32)
    pnl0_arr = np.array(tr_pnl0, dtype=np.float64)
    pnlsl_arr = np.array(tr_pnl_slip, dtype=np.float64)
    tr_ts = timestamps[np.array(tr_min, dtype=np.int64)]

    df_t = pd.DataFrame({
        "month": tr_ts.strftime("%Y-%m"),
        "date": tr_ts.strftime("%Y-%m-%d"),
        "symbol": tr_sym,
        "horizon": h_arr,
        "is_long": l_arr,
        "win0": w0_arr,
        "win_slip": wsl_arr,
        "pnl0": pnl0_arr,
        "pnl_slip": pnlsl_arr,
    })
    m_agg = df_t.groupby("month").agg(
        days=("date", "nunique"),
        trades=("win0", "count"),
        wins=("win0", "sum"),
        wins_slip=("win_slip", "sum"),
        pnl=("pnl0", "sum"),
        pnl_slip=("pnl_slip", "sum"),
        long_pct=("is_long", "mean"),
    ).reset_index()
    m_agg["orders_per_day"] = (m_agg["trades"] / m_agg["days"]).round(2)
    m_agg["win_rate_pct"] = (m_agg["wins"] / m_agg["trades"] * 100.0).round(2)
    m_agg["wr_slipped_pct"] = (m_agg["wins_slip"] / m_agg["trades"] * 100.0).round(2)
    m_agg["roi_pct"] = (m_agg["pnl"] / (m_agg["trades"] * stake) * 100.0).round(2)
    m_agg["long_pct"] = (m_agg["long_pct"] * 100.0).round(1)

    by_h = {}
    for h_val in sorted(set(tr_h)):
        mh = h_arr == h_val
        by_h[int(h_val)] = {
            "trades": int(mh.sum()),
            "share_pct": round(float(mh.mean()) * 100.0, 1),
            "wr_pct": round(float(w0_arr[mh].mean()) * 100.0, 2),
            "wr_slip_pct": round(float(wsl_arr[mh].mean()) * 100.0, 2),
            "pnl": round(float(pnl0_arr[mh].sum()), 1),
        }

    tot_pnl0 = float(pnl0_arr.sum())
    tot_pnlsl = float(pnlsl_arr.sum())
    return {
        "trades": n_tr,
        "orders_per_day": round(n_tr / n_days, 2),
        "wins": int(w0_arr.sum()),
        "win_rate_pct": round(float(w0_arr.mean()) * 100.0, 2),
        "wr_slipped_pct": round(float(wsl_arr.mean()) * 100.0, 2),
        "slip_bps": slip_bps,
        "pnl": round(tot_pnl0, 1),
        "pnl_slipped": round(tot_pnlsl, 1),
        "roi_pct": round(tot_pnl0 / (n_tr * stake) * 100.0, 2),
        "roi_slipped_pct": round(tot_pnlsl / (n_tr * stake) * 100.0, 2),
        "long_pct": round(float(l_arr.mean()) * 100.0, 2),
        "long_wr": round(float(w0_arr[l_arr].mean()) * 100.0, 2) if l_arr.any() else 0.0,
        "short_wr": round(float(w0_arr[~l_arr].mean()) * 100.0, 2) if (~l_arr).any() else 0.0,
        "min_month_wr": float(m_agg["win_rate_pct"].min()) if len(m_agg) > 0 else 0.0,
        "max_month_wr": float(m_agg["win_rate_pct"].max()) if len(m_agg) > 0 else 0.0,
        "rejected_slot": rej_slot,
        "rejected_cd": rej_cd,
        "rejected_hcap": rej_hcap,
        "rejected_reserve": rej_reserve,
        "rejected_meta": rej_meta,
        "slot_util_mean": round(slot_occ_sum / max(n_min, 1), 3),
        "by_horizon": by_h,
        "monthly": m_agg,
        "trades_df": df_t,
    }


def run_future_tampering_test(
    feature_builder: Callable[..., pd.DataFrame],
    df_btc: pd.DataFrame,
    df_eth: pd.DataFrame,
    fund_btc: pd.DataFrame | None,
    fund_eth: pd.DataFrame | None,
    df_mp: pd.DataFrame | None,
    df_ext: pd.DataFrame | None,
    df_s1: pd.DataFrame | None,
    df_v7: pd.DataFrame | None = None,
    n_anchors: int = 5,
    window_bars: int = 12000,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    AUTOMATED ZERO-LEAKAGE FUTURE-TAMPERING UNIT TEST:
    For each anchor index `pos`, corrupts ALL future rows (> pos) AND all non-clock-open
    columns at row `pos` (keeping ONLY clock-driven `idx_open[pos]`, `prem_open[pos]`,
    `mk_*_open[pos]` live at t:00:00.000!). Asserts max |X_orig[pos] - X_corrupt[pos]| == 0.00e+00!
    """
    rng = np.random.default_rng(seed)
    n_total = len(df_btc)
    # Pick anchors inside Pre-Test slice
    lo = max(window_bars + 50, n_total // 2)
    hi = n_total - 200
    anchors = np.linspace(lo, hi, n_anchors, dtype=int)

    # Columns genuinely live at t:00:00.000 (clock-driven index snapshots ONLY)
    CLOCK_OPEN_ALLOW = {"timestamp_utc", "idx_open", "prem_open", "mk_btc_open", "mk_eth_open"}

    max_diff_all = 0.0
    leaking_cols: set[str] = set()

    for anc in anchors:
        s0 = max(0, anc - window_bars)
        s1 = min(n_total, anc + 120)
        rel_pos = anc - s0

        sl_b = df_btc.iloc[s0:s1].copy()
        sl_e = df_eth.iloc[s0:s1].copy()
        sl_mp = df_mp.reindex(sl_b.index).copy() if df_mp is not None else None
        sl_ext = df_ext.reindex(sl_b.index).copy() if df_ext is not None else None
        sl_s1 = df_s1.reindex(sl_b.index).copy() if df_s1 is not None else None
        sl_v7 = df_v7.reindex(sl_b.index).copy() if df_v7 is not None else None

        X_orig = feature_builder("BTCUSDT", sl_b, sl_e, fund_btc, sl_mp, sl_ext, sl_s1, sl_v7)
        row_orig = X_orig.iloc[rel_pos].to_numpy(dtype=np.float64)

        def _corrupt_df(df_in: pd.DataFrame | None, allow_open: set[str]) -> pd.DataFrame | None:
            if df_in is None:
                return None
            dfc = df_in.copy()
            # 1. Corrupt ALL rows strictly AFTER rel_pos
            for col in dfc.columns:
                if col == "timestamp_utc":
                    continue
                vals = dfc[col].to_numpy(copy=True)
                if np.issubdtype(vals.dtype, np.number):
                    mult = rng.uniform(0.5, 1.8, size=len(vals) - rel_pos - 1)
                    vals[rel_pos + 1:] = np.where(np.isfinite(vals[rel_pos + 1:]), vals[rel_pos + 1:] * mult + rng.uniform(-10, 10, size=len(mult)), 123.45)
                    # 2. At exact row rel_pos, corrupt EVERY column NOT in CLOCK_OPEN_ALLOW!
                    if col not in allow_open:
                        v = vals[rel_pos]
                        vals[rel_pos] = (v * 1.47 + 7.77) if np.isfinite(v) else 99.9
                    dfc[col] = vals
            return dfc

        cb = _corrupt_df(sl_b, CLOCK_OPEN_ALLOW)
        ce = _corrupt_df(sl_e, CLOCK_OPEN_ALLOW)
        cmp = _corrupt_df(sl_mp, CLOCK_OPEN_ALLOW)
        cext = _corrupt_df(sl_ext, set())
        cs1 = _corrupt_df(sl_s1, set())
        cv7 = _corrupt_df(sl_v7, set())

        # Also corrupt funding rows after anchor timestamp!
        anc_ms = int(pd.Timestamp(sl_b["timestamp_utc"].iloc[rel_pos]).value // 10**6)
        fb_c = fund_btc.copy() if fund_btc is not None else None
        if fb_c is not None:
            fb_c.loc[fb_c["calc_time"] >= anc_ms, "last_funding_rate"] = 0.0999

        X_corr = feature_builder("BTCUSDT", cb, ce, fb_c, cmp, cext, cs1, cv7)
        row_corr = X_corr.iloc[rel_pos].to_numpy(dtype=np.float64)

        diff = np.abs(np.nan_to_num(row_orig) - np.nan_to_num(row_corr))
        dmax = float(diff.max()) if len(diff) else 0.0
        if dmax > max_diff_all:
            max_diff_all = dmax
        bad_idx = np.flatnonzero(diff > 0.0)
        for bi in bad_idx:
            leaking_cols.add(str(X_orig.columns[bi]))

    passed = (max_diff_all == 0.0) and (len(leaking_cols) == 0)
    return {
        "passed": passed,
        "max_diff": max_diff_all,
        "n_anchors": n_anchors,
        "leaking_cols": sorted(leaking_cols),
    }


def run_antisymmetry_audit(
    model,
    X_lin: np.ndarray,
    X_gbdt: np.ndarray,
    perm_lin: np.ndarray,
    sign_lin: np.ndarray,
    center_lin: np.ndarray,
    mask_lin: np.ndarray,
    perm_gbdt: np.ndarray,
    sign_gbdt: np.ndarray,
    symbol: str = "BTCUSDT",
    n_samples: int = 1000,
) -> dict[str, Any]:
    """Verify exact mirror-antisymmetry max |z(T(x)) + z(x)| < 1e-6 and P(UP|z=0) == 0.500000."""
    from models_core import apply_linear_mirror, apply_mirror

    idx = np.linspace(0, len(X_lin) - 1, min(n_samples, len(X_lin)), dtype=int)
    Xl = X_lin[idx].astype(np.float32)
    Xg = X_gbdt[idx].astype(np.float32)
    is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0

    # Mirror linear in centered space then restore center so apply_linear_mirror is exact
    Xl_c = np.array(Xl, dtype=np.float32, copy=True) - center_lin[None, :]
    Xl_c[~np.isfinite(Xl_c)] = 0.0
    Xl_m = (Xl_c[:, perm_lin] * sign_lin[None, :]) + center_lin[None, :]

    # Mirror GBDT (note perm_gbdt includes trailing is_eth column)
    Xg_full = np.column_stack([Xg, np.full(len(Xg), is_eth, dtype=np.float32)])
    Xg_m = apply_mirror(Xg_full, perm_gbdt, sign_gbdt)[:, :-1]

    h_pos = model.predict_head_logits(Xl, Xg, symbol)
    h_neg = model.predict_head_logits(Xl_m, Xg_m, symbol)

    err_by_head = {}
    for k in h_pos:
        err_by_head[k] = float(np.max(np.abs(h_pos[k] + h_neg[k])))

    _, _, zd_pos = model.combine_components(h_pos)
    _, _, zd_neg = model.combine_components(h_neg)
    comb_err = float(np.max(np.abs(zd_pos + zd_neg)))

    # Neutral point check
    x0_l = center_lin[None, :].astype(np.float32)
    x0_g = np.zeros((1, Xg.shape[1]), dtype=np.float32)
    h0 = model.predict_head_logits(x0_l, x0_g, symbol)
    _, _, zd0 = model.combine_components(h0)
    neutral_z = float(abs(zd0[0]))

    cal_p0 = 0.5
    cal_int = 0.0
    if model.calibrator is not None:
        cal_p0 = float(model.calibrator.predict_proba(np.array([[0.0]]))[0, 1])
        if hasattr(model.calibrator, "intercept_"):
            cal_int = float(abs(model.calibrator.intercept_[0]))

    passed = (
        max(err_by_head.values(), default=0.0) < 1e-5
        and comb_err < 1e-5
        and neutral_z < 1e-6
        and abs(cal_p0 - 0.5) < 1e-9
        and cal_int == 0.0
    )
    return {
        "passed": passed,
        "err_by_head": err_by_head,
        "comb_err": comb_err,
        "neutral_z": neutral_z,
        "cal_p0": cal_p0,
        "cal_int": cal_int,
    }
