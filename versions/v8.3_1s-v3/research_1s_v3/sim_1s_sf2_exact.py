"""
Fast vectorized exact 1s Binance Event Contract `SF2` simulator (`research_1s_v3/sim_1s_sf2_exact.py`).

Yardsticks implemented simultaneously on EVERY trade:
  - PRIMARY  `SF2` : Prod-calibrated signed-`d01` lock-in price
      Let decision fire at `(T - 1).840s` (row index `ts_sec = T`), so server lock-in `open_ts = T`.
      `d01 = sgn * (M(T) - M(T - 1)) / M(T - 1) * 10000`
      If `d01 <= +0.5 bp`: `entry = 0.15 * M(T) + 0.85 * M(T + 1)`
      Else               : `entry = 0.90 * M(T) + 0.10 * M(T + 1)`
      Settle at `0.15 * M(T + H) + 0.85 * M(T + 1 + H)` (if `d01 <= +0.5`) else `0.90 * M(T + H) + 0.10 * M(T + 1 + H)`.
      (Exact same effective hold `H` seconds on both legs; note tie `settle == entry` is strictly LOSS!)
  - CO-REPORT `R50` : `0.50 * M(T) + 0.50 * M(T + 1)` -> `0.50 * M(T + H) + 0.50 * M(T + 1 + H)`
  - CO-REPORT `+2s` : `M(T + 1)` -> `M(T + 1 + H)`
  - CO-REPORT `+1s` : `M(T)` -> `M(T + H)` (diagnostic only, NEVER primary!)
  - Real slippage bps relative to decision index `M(T - 1)` (i.e., `sgn * (entry - M(T-1)) / M(T-1) * 10000`)

Enforces exact Binance live constraints:
  - `max_open_orders = 5` FIFO slot cap (strictly honoring `joint_v83_events` if provided)
  - `00/08/16 UTC` funding blackout (`-15s .. +55s`)
  - Sat 00:00 .. Mon 00:00 UTC weekend halt + Friday expiry cutoff (`optional` toggle for ALL-Dev vs Weekday)
  - `cross_engine_opp_mutex` (`min_rem_sec = 180` against opposite-direction open positions on same asset)
  - BTC/ETH pair dedup / priority options
  - `10m` 80% / `30m` 85% payout, `5.0 U` stake, tie strictly LOSS
  - Reports: `N`, `trades/day`, `L%`, `SF2 WR`, `R50 WR`, `+2s WR`, `+1s WR`, `EV/d`, `ROI%`,
    `slip_SF2_bp`, `N_eff` (non-overlapping episode count), Wilson 95% CI, clustered block-bootstrap 95% CI,
    and 8-block Purged CV (`>= 65m` embargo).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

PAYOUT_MAP = {10: 0.80, 30: 0.85, 60: 0.85}
BREAKEVEN_10M = 1.0 / 1.80 * 100.0  # 55.5556%
BREAKEVEN_30M = 1.0 / 1.85 * 100.0  # 54.0541%
STAKE_USD = 5.0


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / float(n)
    denom = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / denom
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (c - h) * 100.0), min(100.0, (c + h) * 100.0)


def compute_episode_neff(open_secs: np.ndarray, horizon_secs: np.ndarray, gap_sec: int = 0) -> int:
    """Count non-overlapping episode clusters (independent trades where start >= prev_end + gap_sec)."""
    if len(open_secs) == 0:
        return 0
    order = np.argsort(open_secs)
    n_eff = 0
    cur_end = -10**18
    for i in order:
        s = int(open_secs[i])
        e = s + int(horizon_secs[i]) + gap_sec
        if s >= cur_end:
            n_eff += 1
            cur_end = e
        elif e > cur_end:
            cur_end = e
    return n_eff


def cluster_bootstrap_ci(
    trade_secs: np.ndarray,
    wins: np.ndarray,
    block_sec: int = 3600,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Stationary/block bootstrap 95% CI on win rate (%) clustering trades into `block_sec` blocks."""
    n = len(wins)
    if n == 0:
        return 0.0, 0.0
    if n < 5:
        return wilson_ci(int(wins.sum()), n)
    b_ids = trade_secs // block_sec
    uniq_b, inv = np.unique(b_ids, return_inverse=True)
    nb = len(uniq_b)
    if nb <= 2:
        return wilson_ci(int(wins.sum()), n)
    b_w = np.bincount(inv, weights=wins.astype(np.float64), minlength=nb)
    b_c = np.bincount(inv, minlength=nb).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    sw = b_w[idx].sum(axis=1)
    sc = b_c[idx].sum(axis=1)
    rates = np.where(sc > 0, sw / np.maximum(sc, 1.0) * 100.0, np.nan)
    rates = rates[np.isfinite(rates)]
    if len(rates) == 0:
        return 0.0, 0.0
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def precompute_settlement_arrays(
    ts_sec: np.ndarray,
    mp_lookup: dict[str, dict[str, np.ndarray]],
    horizons: tuple[int, ...] = (10, 30),
) -> dict[str, dict[str, Any]]:
    """
    Precompute vectorized `M(T-1), M(T), M(T+1), M(T+H), M(T+1+H)` arrays aligned to row `ts_sec = T`
    so evaluating any signal mask takes < 50ms for 350,000 rows!
    Also computes Binance funding blackout & weekend halt masks!
    """
    n = len(ts_sec)
    # Decision happens at (T - 1).840s; server lock-in open_ts = T
    t_dec = ts_sec - 1
    dt = pd.to_datetime(t_dec, unit="s", utc=True)
    wd = dt.weekday.to_numpy(dtype=np.int32)
    hr = dt.hour.to_numpy(dtype=np.int32)
    mn = dt.minute.to_numpy(dtype=np.int32)
    sc = dt.second.to_numpy(dtype=np.int32)
    sec_of_8h = (hr % 8) * 3600 + mn * 60 + sc
    # Blackout: [-15s, +55s) around 00:00/08:00/16:00 UTC -> sec_of_8h >= 28785 or sec_of_8h < 55
    in_blackout = (sec_of_8h >= (8 * 3600 - 15)) | (sec_of_8h < 55)
    is_weekend = wd >= 5
    sec_of_day = hr * 3600 + mn * 60 + sc

    out: dict[str, dict[str, Any]] = {
        "_meta": {
            "ts_sec": ts_sec,
            "in_blackout": in_blackout,
            "is_weekend": is_weekend,
            "wd": wd,
            "sec_of_day": sec_of_day,
        }
    }
    from data_loader_1s_v3 import lookup_mark_array

    for a in ("btc", "eth"):
        m_m1 = lookup_mark_array(mp_lookup, a, ts_sec - 1)
        m_0 = lookup_mark_array(mp_lookup, a, ts_sec)
        m_p1 = lookup_mark_array(mp_lookup, a, ts_sec + 1)
        ad: dict[str, Any] = {
            "m_m1": m_m1,
            "m_0": m_0,
            "m_p1": m_p1,
            "d01_raw_bp": np.where(
                np.isfinite(m_m1) & (m_m1 > 0) & np.isfinite(m_0),
                (m_0 - m_m1) / np.maximum(m_m1, 1e-12) * 10000.0,
                np.nan,
            ),
            "h": {},
        }
        for h in horizons:
            hs = h * 60
            m_h0 = lookup_mark_array(mp_lookup, a, ts_sec + hs)
            m_h1 = lookup_mark_array(mp_lookup, a, ts_sec + 1 + hs)
            fri_cut = (wd == 4) & ((sec_of_day + hs + 2) > 86400)
            ok_px = (
                np.isfinite(m_m1) & np.isfinite(m_0) & np.isfinite(m_p1)
                & np.isfinite(m_h0) & np.isfinite(m_h1)
            )
            ad["h"][h] = {
                "m_h0": m_h0,
                "m_h1": m_h1,
                "ok_px": ok_px,
                "fri_cut": fri_cut,
            }
        out[a] = ad
    return out


def compute_trade_outcomes(
    settle_cache: dict[str, dict[str, Any]],
    asset: str,
    row_idx: np.ndarray,
    direction_sgn: np.ndarray,
    horizon_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute vectorized SF2, R50, +2s, +1s win flags (tie=LOSS) and SF2 slippage bps."""
    k = len(row_idx)
    w_sf2 = np.zeros(k, dtype=bool)
    w_r50 = np.zeros(k, dtype=bool)
    w_p2 = np.zeros(k, dtype=bool)
    w_p1 = np.zeros(k, dtype=bool)
    slip_sf2 = np.full(k, np.nan, dtype=np.float64)
    slip_r50 = np.full(k, np.nan, dtype=np.float64)
    slip_p2 = np.full(k, np.nan, dtype=np.float64)
    d01_sgn = np.full(k, np.nan, dtype=np.float64)
    ok = np.zeros(k, dtype=bool)

    ad = settle_cache[asset]
    m_m1 = ad["m_m1"][row_idx]
    m_0 = ad["m_0"][row_idx]
    m_p1 = ad["m_p1"][row_idx]
    d01 = direction_sgn * ad["d01_raw_bp"][row_idx]
    d01_sgn[:] = d01
    # Signed-d01 SF2 weight on M(open_ts): if d01 <= +0.5bp -> 0.15, else 0.90
    w0 = np.where(d01 <= 0.5, 0.15, 0.90)
    w1 = 1.0 - w0

    for h_val in np.unique(horizon_m):
        sel = horizon_m == h_val
        hd = ad["h"][int(h_val)]
        ri = row_idx[sel]
        ok_s = hd["ok_px"][ri]
        ok[sel] = ok_s
        m0_s = m_0[sel]
        mp1_s = m_p1[sel]
        mm1_s = m_m1[sel]
        mh0_s = hd["m_h0"][ri]
        mh1_s = hd["m_h1"][ri]
        w0_s = w0[sel]
        w1_s = w1[sel]
        sgn_s = direction_sgn[sel]

        e_sf2 = w0_s * m0_s + w1_s * mp1_s
        s_sf2 = w0_s * mh0_s + w1_s * mh1_s
        e_r50 = 0.5 * m0_s + 0.5 * mp1_s
        s_r50 = 0.5 * mh0_s + 0.5 * mh1_s

        # Tie (settle == entry) is strictly LOSS (`> 0.0`)
        w_sf2[sel] = ok_s & ((sgn_s * (s_sf2 - e_sf2)) > 0.0)
        w_r50[sel] = ok_s & ((sgn_s * (s_r50 - e_r50)) > 0.0)
        w_p2[sel] = ok_s & ((sgn_s * (mh1_s - mp1_s)) > 0.0)
        w_p1[sel] = ok_s & ((sgn_s * (mh0_s - m0_s)) > 0.0)
        inv = np.where(ok_s & (mm1_s > 0), 10000.0 / np.maximum(mm1_s, 1e-12), np.nan)
        slip_sf2[sel] = sgn_s * (e_sf2 - mm1_s) * inv
        slip_r50[sel] = sgn_s * (e_r50 - mm1_s) * inv
        slip_p2[sel] = sgn_s * (mp1_s - mm1_s) * inv

    return {
        "ok": ok,
        "w_sf2": w_sf2,
        "w_r50": w_r50,
        "w_p2": w_p2,
        "w_p1": w_p1,
        "slip_sf2": slip_sf2,
        "slip_r50": slip_r50,
        "slip_p2": slip_p2,
        "d01_sgn": d01_sgn,
    }


def simulate_1s_sf2(
    cand_row_idx: np.ndarray,
    cand_asset: np.ndarray,      # int8: 0=btc, 1=eth
    cand_dir: np.ndarray,        # int8: +1=LONG, -1=SHORT
    cand_horizon: np.ndarray,    # int16: 10 or 30
    cand_priority: np.ndarray,   # float64: higher placed first on same second
    settle_cache: dict[str, dict[str, Any]],
    *,
    eval_mask: np.ndarray | None = None,
    cooldown_sec: int = 120,
    max_open_orders: int = 5,
    enforce_blackout: bool = True,
    enforce_weekend_halt: bool = False,
    pair_dedup_sec: int = 0,         # if > 0: suppress opposite or second asset within pair_dedup_sec
    pair_same_dir_only: bool = False,# if True: block 2nd asset same-dir within pair_dedup_sec
    cross_engine_opp_mutex: bool = True,
    opp_mutex_min_rem_sec: int = 180,
    joint_v83_orders: list[dict[str, Any]] | None = None,
    v83_reserve_slots_for_1s: int = 1,
    v83_max_slots_30m: int = 1,
    stake: float = STAKE_USD,
    denom_hours: float | None = None,
    n_purged_blocks: int = 0,
    purge_gap_sec: int = 3900,
) -> dict[str, Any]:
    """
    Fast exact FIFO 5-slot simulator with optional joint Tokyo Prod V8.3 (10m+30m) contention!
    """
    meta = settle_cache["_meta"]
    ts_all = meta["ts_sec"]
    in_bo = meta["in_blackout"]
    is_wk = meta["is_weekend"]

    if len(cand_row_idx) == 0 and not joint_v83_orders:
        return _empty_metrics()

    # Pre-filter candidates
    if len(cand_row_idx) > 0:
        keep = np.ones(len(cand_row_idx), dtype=bool)
        if eval_mask is not None:
            keep &= eval_mask[cand_row_idx]
        if enforce_blackout:
            keep &= ~in_bo[cand_row_idx]
        if enforce_weekend_halt:
            keep &= ~is_wk[cand_row_idx]
            for h_val in (10, 30):
                hm = (cand_horizon == h_val)
                if hm.any():
                    for a_i, a_n in ((0, "btc"), (1, "eth")):
                        am = hm & (cand_asset == a_i)
                        if am.any():
                            keep[am] &= ~settle_cache[a_n]["h"][h_val]["fri_cut"][cand_row_idx[am]]
        # Filter valid settlement prices
        for a_i, a_n in ((0, "btc"), (1, "eth")):
            am = keep & (cand_asset == a_i)
            if am.any():
                for h_val in (10, 30):
                    hm = am & (cand_horizon == h_val)
                    if hm.any():
                        keep[hm] &= settle_cache[a_n]["h"][h_val]["ok_px"][cand_row_idx[hm]]

        cand_row_idx = cand_row_idx[keep]
        cand_asset = cand_asset[keep]
        cand_dir = cand_dir[keep]
        cand_horizon = cand_horizon[keep]
        cand_priority = cand_priority[keep]

    # Sort events chronologically by ts_sec ascending, priority descending
    ev_ts = ts_all[cand_row_idx] if len(cand_row_idx) > 0 else np.empty(0, dtype=np.int64)
    # Build unified event list only if joint_v83_orders is passed
    if joint_v83_orders:
        events: list[tuple[int, int, float, int, int, int, int]] = []
        # (open_ts, eng(0=1s,1=v83), -priority, row_idx, asset, dir, horizon_m)
        # Note: if both fire at same minute :00, v83 fires at :00.05 (after T-1.840s 1s sniper which is T.00)
        for i in range(len(cand_row_idx)):
            events.append((int(ev_ts[i]), 0, -float(cand_priority[i]), int(cand_row_idx[i]), int(cand_asset[i]), int(cand_dir[i]), int(cand_horizon[i])))
        for jo in joint_v83_orders:
            j_ts = int(jo["open_ts"])
            if eval_mask is not None:
                # skip outside eval window bounds
                j_pos = int(np.searchsorted(ts_all, j_ts))
                if j_pos >= len(ts_all) or ts_all[j_pos] != j_ts or not eval_mask[j_pos]:
                    continue
            events.append((j_ts, 1, -float(jo.get("conf", 0.6)), -1, int(jo["asset"]), int(jo["dir"]), int(jo["horizon_m"])))
        events.sort()
    else:
        order = np.lexsort((-cand_priority, ev_ts))
        cand_row_idx = cand_row_idx[order]
        cand_asset = cand_asset[order]
        cand_dir = cand_dir[order]
        cand_horizon = cand_horizon[order]
        ev_ts = ev_ts[order]
        events = None

    # Active open orders: list of (expire_ts, engine(0=1s,1=v83), asset, dir, horizon_m)
    open_orders: list[tuple[int, int, int, int, int]] = []
    last_fire_1s = [-10**18, -10**18]
    last_any_1s_ts = -10**18
    last_any_1s_dir = 0
    last_any_1s_asset = -1

    taken_ri: list[int] = []
    taken_a: list[int] = []
    taken_d: list[int] = []
    taken_h: list[int] = []
    taken_ts: list[int] = []
    v83_taken = 0
    v83_blocked_by_1s = 0
    s1_blocked_by_slot = 0
    s1_blocked_by_mutex = 0
    s1_blocked_by_pair = 0

    if events is None:
        for i in range(len(cand_row_idx)):
            t_s = int(ev_ts[i])
            a_i = int(cand_asset[i])
            d_i = int(cand_dir[i])
            h_i = int(cand_horizon[i])
            if (t_s - last_fire_1s[a_i]) < cooldown_sec:
                continue
            if pair_dedup_sec > 0 and (t_s - last_any_1s_ts) <= pair_dedup_sec and a_i != last_any_1s_asset:
                if (not pair_same_dir_only) or (d_i == last_any_1s_dir):
                    s1_blocked_by_pair += 1
                    continue
            if open_orders:
                open_orders = [o for o in open_orders if o[0] > t_s]
            if len(open_orders) >= max_open_orders:
                s1_blocked_by_slot += 1
                continue
            if cross_engine_opp_mutex:
                # Check opposite dir on same asset with remaining > opp_mutex_min_rem_sec
                if any(o[2] == a_i and o[3] != d_i and (o[0] - t_s) >= opp_mutex_min_rem_sec for o in open_orders):
                    s1_blocked_by_mutex += 1
                    continue
            open_orders.append((t_s + 1 + h_i * 60, 0, a_i, d_i, h_i))
            last_fire_1s[a_i] = t_s
            last_any_1s_ts = t_s
            last_any_1s_dir = d_i
            last_any_1s_asset = a_i
            taken_ri.append(int(cand_row_idx[i]))
            taken_a.append(a_i)
            taken_d.append(d_i)
            taken_h.append(h_i)
            taken_ts.append(t_s)
    else:
        for t_s, eng, _, r_i, a_i, d_i, h_i in events:
            if open_orders:
                open_orders = [o for o in open_orders if o[0] > t_s]
            if eng == 0:  # 1s
                if (t_s - last_fire_1s[a_i]) < cooldown_sec:
                    continue
                if pair_dedup_sec > 0 and (t_s - last_any_1s_ts) <= pair_dedup_sec and a_i != last_any_1s_asset:
                    if (not pair_same_dir_only) or (d_i == last_any_1s_dir):
                        s1_blocked_by_pair += 1
                        continue
                if len(open_orders) >= max_open_orders:
                    s1_blocked_by_slot += 1
                    continue
                if cross_engine_opp_mutex:
                    if any(o[2] == a_i and o[3] != d_i and (o[0] - t_s) >= opp_mutex_min_rem_sec for o in open_orders):
                        s1_blocked_by_mutex += 1
                        continue
                open_orders.append((t_s + 1 + h_i * 60, 0, a_i, d_i, h_i))
                last_fire_1s[a_i] = t_s
                last_any_1s_ts = t_s
                last_any_1s_dir = d_i
                last_any_1s_asset = a_i
                taken_ri.append(r_i)
                taken_a.append(a_i)
                taken_d.append(d_i)
                taken_h.append(h_i)
                taken_ts.append(t_s)
            else:  # V8.3
                open_v83 = sum(1 for o in open_orders if o[1] == 1)
                if len(open_orders) >= max_open_orders:
                    v83_blocked_by_1s += 1
                    continue
                if v83_reserve_slots_for_1s > 0 and open_v83 >= (max_open_orders - v83_reserve_slots_for_1s):
                    continue
                if h_i == 30 and v83_max_slots_30m > 0:
                    if sum(1 for o in open_orders if o[1] == 1 and o[4] == 30) >= v83_max_slots_30m:
                        continue
                if cross_engine_opp_mutex:
                    if any(o[1] == 0 and o[2] == a_i and o[3] != d_i and (o[0] - t_s) >= opp_mutex_min_rem_sec for o in open_orders):
                        v83_blocked_by_1s += 1
                        continue
                open_orders.append((t_s + h_i * 60, 1, a_i, d_i, h_i))
                v83_taken += 1

    n = len(taken_ri)
    if denom_hours is None:
        if eval_mask is not None:
            denom_hours = max(float(eval_mask.sum()) / 3600.0, 1e-6)
        else:
            denom_hours = max(float(len(ts_all)) / 3600.0, 1e-6)

    if n == 0:
        out = _empty_metrics()
        out["hours"] = float(denom_hours)
        out["v83_taken"] = v83_taken
        out["v83_blocked_by_1s"] = v83_blocked_by_1s
        return out

    ri_arr = np.asarray(taken_ri, dtype=np.int64)
    a_arr = np.asarray(taken_a, dtype=np.int8)
    d_arr = np.asarray(taken_d, dtype=np.int8)
    h_arr = np.asarray(taken_h, dtype=np.int16)
    t_arr = np.asarray(taken_ts, dtype=np.int64)

    w_sf2 = np.zeros(n, dtype=bool)
    w_r50 = np.zeros(n, dtype=bool)
    w_p2 = np.zeros(n, dtype=bool)
    w_p1 = np.zeros(n, dtype=bool)
    slip_sf2 = np.full(n, np.nan, dtype=np.float64)
    slip_r50 = np.full(n, np.nan, dtype=np.float64)
    slip_p2 = np.full(n, np.nan, dtype=np.float64)
    d01_sgn = np.full(n, np.nan, dtype=np.float64)

    for a_i, a_n in ((0, "btc"), (1, "eth")):
        sel = a_arr == a_i
        if sel.any():
            res = compute_trade_outcomes(settle_cache, a_n, ri_arr[sel], d_arr[sel], h_arr[sel])
            w_sf2[sel] = res["w_sf2"]
            w_r50[sel] = res["w_r50"]
            w_p2[sel] = res["w_p2"]
            w_p1[sel] = res["w_p1"]
            slip_sf2[sel] = res["slip_sf2"]
            slip_r50[sel] = res["slip_r50"]
            slip_p2[sel] = res["slip_p2"]
            d01_sgn[sel] = res["d01_sgn"]

    pays = np.where(h_arr == 30, 0.85, 0.80)
    pnl_sf2 = np.where(w_sf2, stake * pays, -stake)
    pnl_r50 = np.where(w_r50, stake * pays, -stake)
    pnl_p2 = np.where(w_p2, stake * pays, -stake)

    wins_sf2 = int(w_sf2.sum())
    wins_r50 = int(w_r50.sum())
    wins_p2 = int(w_p2.sum())
    wins_p1 = int(w_p1.sum())
    per_day = n / denom_hours * 24.0
    long_pct = float((d_arr > 0).sum()) / n * 100.0
    n_eff = compute_episode_neff(t_arr, h_arr.astype(np.int64) * 60)
    w_ci = wilson_ci(wins_sf2, n)
    b_ci = cluster_bootstrap_ci(t_arr, w_sf2, block_sec=3600, n_boot=1000, seed=42)

    out: dict[str, Any] = {
        "n": n,
        "hours": float(denom_hours),
        "per_day": float(per_day),
        "long_pct": float(long_pct),
        "n_btc": int((a_arr == 0).sum()),
        "n_eth": int((a_arr == 1).sum()),
        "n_10m": int((h_arr == 10).sum()),
        "n_30m": int((h_arr == 30).sum()),
        "n_eff": int(n_eff),
        "wins_sf2": wins_sf2,
        "wr_sf2": float(wins_sf2 / n * 100.0),
        "wr_r50": float(wins_r50 / n * 100.0),
        "wr_p2": float(wins_p2 / n * 100.0),
        "wr_p1": float(wins_p1 / n * 100.0),
        "roi_sf2": float(pnl_sf2.sum() / (n * stake) * 100.0),
        "roi_r50": float(pnl_r50.sum() / (n * stake) * 100.0),
        "roi_p2": float(pnl_p2.sum() / (n * stake) * 100.0),
        "ev_day_sf2": float(pnl_sf2.sum() / denom_hours * 24.0),
        "ev_day_r50": float(pnl_r50.sum() / denom_hours * 24.0),
        "slip_sf2_bp": float(np.nanmean(slip_sf2)),
        "slip_r50_bp": float(np.nanmean(slip_r50)),
        "slip_p2_bp": float(np.nanmean(slip_p2)),
        "d01_sgn_mean_bp": float(np.nanmean(d01_sgn)),
        "wilson_lo": w_ci[0],
        "wilson_hi": w_ci[1],
        "boot_lo": b_ci[0],
        "boot_hi": b_ci[1],
        "blocked_slot": s1_blocked_by_slot,
        "blocked_mutex": s1_blocked_by_mutex,
        "blocked_pair": s1_blocked_by_pair,
        "v83_taken": v83_taken,
        "v83_blocked_by_1s": v83_blocked_by_1s,
        "trades": {
            "ts_sec": t_arr,
            "row_idx": ri_arr,
            "asset": a_arr,
            "dir": d_arr,
            "horizon_m": h_arr,
            "w_sf2": w_sf2,
            "w_r50": w_r50,
            "w_p2": w_p2,
            "slip_sf2": slip_sf2,
        },
    }

    if n_purged_blocks > 0:
        if eval_mask is not None:
            valid_ts = ts_all[eval_mask]
        else:
            valid_ts = ts_all
        if len(valid_ts) > 0:
            # Equal-row chronological blocks (so each block has equal recorded duration!)
            edges = np.linspace(0, len(valid_ts), n_purged_blocks + 1, dtype=np.int64)
            blk_wrs = []
            blk_ns = []
            for b in range(n_purged_blocks):
                bs = int(valid_ts[edges[b]])
                be = int(valid_ts[min(edges[b + 1] - 1, len(valid_ts) - 1)])
                # Purge right side by purge_gap_sec so no trade in block b crosses into block b+1!
                bm = (t_arr >= bs) & (t_arr <= be)
                if b < n_purged_blocks - 1:
                    # Drop trades whose max horizon could cross `be + 1` -> wait, for CV scoring we evaluate
                    # non-overlapping windows: purge `purge_gap_sec` only at boundary? Wait: keeping bs..be-purge
                    # on interior means every block's outcome settles cleanly before next block starts!
                    bm = (t_arr >= bs) & (t_arr <= (be - min(purge_gap_sec, max(0, (be - bs) // 4))))
                bn = int(bm.sum())
                blk_ns.append(bn)
                blk_wrs.append(float(w_sf2[bm].mean() * 100.0) if bn > 0 else np.nan)
            out["blk_wrs"] = blk_wrs
            out["blk_ns"] = blk_ns
            out["blk_above_be"] = int(sum(1 for w in blk_wrs if np.isfinite(w) and w > BREAKEVEN_10M))
            out["blk_valid"] = int(sum(1 for w in blk_wrs if np.isfinite(w)))
    return out


def _empty_metrics() -> dict[str, Any]:
    return {
        "n": 0, "hours": 0.0, "per_day": 0.0, "long_pct": 50.0,
        "n_btc": 0, "n_eth": 0, "n_10m": 0, "n_30m": 0, "n_eff": 0,
        "wins_sf2": 0, "wr_sf2": 0.0, "wr_r50": 0.0, "wr_p2": 0.0, "wr_p1": 0.0,
        "roi_sf2": 0.0, "roi_r50": 0.0, "roi_p2": 0.0,
        "ev_day_sf2": 0.0, "ev_day_r50": 0.0,
        "slip_sf2_bp": 0.0, "slip_r50_bp": 0.0, "slip_p2_bp": 0.0, "d01_sgn_mean_bp": 0.0,
        "wilson_lo": 0.0, "wilson_hi": 0.0, "boot_lo": 0.0, "boot_hi": 0.0,
        "blocked_slot": 0, "blocked_mutex": 0, "blocked_pair": 0,
        "v83_taken": 0, "v83_blocked_by_1s": 0,
    }


def fmt_row(label: str, r: dict[str, Any]) -> str:
    blk_s = ""
    if "blk_above_be" in r:
        blk_s = f" blk={r['blk_above_be']}/{r['blk_valid']}"
    return (
        f"{label:38s} | n={r['n']:3d}({r['per_day']:4.1f}/d) ne={r['n_eff']:3d} L={r['long_pct']:4.1f}% | "
        f"SF2={r['wr_sf2']:5.2f}% R50={r['wr_r50']:5.2f}% +2s={r['wr_p2']:5.2f}% | "
        f"EV={r['ev_day_sf2']:+6.1f}U sl={r['slip_sf2_bp']:+4.1f}bp "
        f"CI=[{r['boot_lo']:4.1f},{r['boot_hi']:4.1f}]{blk_s}"
    )
