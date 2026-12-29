"""
Authoritative 1:1 Binance Event Contract Exact Joint 5-Slot Simulator for V8.3 R&D.

Enforces ALL real Binance live constraints identically across Pre-Test, Tier-1 Virgin Vault,
Frozen Q4 OOS, and Vault-1/Vault-2 non-regression checks:
  - Assets          : BTCUSDT, ETHUSDT (`10m` 80%, `30m` 85%, `60m` 85%, 5.0 U/trade)
  - Settlement      : Official Binance Index Price (`idx_open`), tie (`settle == entry`) strictly LOSS
  - Schedule Guards : Sat 00:00 .. Mon 00:00 UTC weekend halt + Friday expiry cutoff +
                      Daily 00:00 / 08:00 / 16:00 UTC funding blackout
  - Frozen Adapt    : Freezes `CausalAdaptiveThreshold.observe()` during weekend halt & funding blackout
                      (fixes the live weekend buffer-pollution bug!)
  - Live Observe    : `observe_vetoed=True` (matches live `hub_v7_engine.py` where shadow-vetoed
                      active-session confidences still feed the rolling threshold buffer)
  - Joint 5-Slot    : `open_v7 < (max_open - reserve_slots_for_1s)` (3 slots for 1m when resv=2) AND
                      `open_total < max_open` (5 total slots when joint 1s events are also present)
  - Cooldowns/Caps  : 2m per `(sym, h)`, 10m (600s) cross-horizon per `(sym, dir)`, `30m <= 1`
  - Slippage Stress : Simultaneous exact `0.0 bp`, `+1.0 bp`, `+2.8 bp` WR, ROI, EV/weekday
  - Statistical Rigor: 95% Wilson CIs, 8-block Purged CV (`>= 65m` embargo), paired block-bootstrap
                      & McNemar p-values, and per-horizon / per-symbol / per-month breakdowns.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

PAYOUT_MAP = {10: 0.80, 30: 0.85, 60: 0.85}
STAKE_USD = 5.0


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval in percentage [lo%, hi%]."""
    if n <= 0:
        return 0.0, 0.0
    p = wins / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def compute_schedule_masks(
    timestamps: pd.DatetimeIndex,
    horizons: list[int],
    *,
    weekend_halt: bool = True,
    funding_blackout: bool = True,
) -> tuple[np.ndarray, dict[int, np.ndarray], float]:
    """
    Compute exact Binance trading schedule masks for each minute in `timestamps`:
      - `session_open`: bool[N], True when NOT in weekend halt and NOT in 00/08/16 UTC blackout
      - `horizon_open[h]`: bool[N], `session_open` AND does not cross Friday->Saturday 00:00 UTC close
      - `n_weekdays`: exact active weekday count (`sum(weekday < 5) / 1440.0`)
    """
    ts = pd.DatetimeIndex(timestamps)
    wd = ts.weekday.to_numpy(dtype=np.int32)       # Mon=0 .. Fri=4, Sat=5, Sun=6
    hr = ts.hour.to_numpy(dtype=np.int32)
    mn = ts.minute.to_numpy(dtype=np.int32)
    min_of_day = hr * 60 + mn

    session_open = np.ones(len(ts), dtype=bool)
    if weekend_halt:
        session_open &= (wd < 5)
    if funding_blackout:
        # 1m engine fires at :00.05s, which sits inside 00/08/16 UTC [-15s, +55s) blackout
        is_fund_min = ((hr % 8) == 0) & (mn == 0)
        session_open &= ~is_fund_min

    horizon_open: dict[int, np.ndarray] = {}
    for h in set(int(x) for x in horizons):
        hm = session_open.copy()
        if weekend_halt:
            # Friday expiry cutoff: entry + h must be <= Sat 00:00 UTC (min_of_day + h <= 1440)
            fri_cut = (wd == 4) & ((min_of_day + h) > 1440)
            hm &= ~fri_cut
        horizon_open[h] = hm

    n_weekdays = max(float(np.sum(wd < 5)) / 1440.0, 1e-6)
    return session_open, horizon_open, n_weekdays


def simulate_binance_exact(
    streams: list[dict[str, Any]],
    timestamps: pd.DatetimeIndex,
    *,
    max_open_orders: int = 5,
    reserve_slots_for_1s: int = 2,
    cooldown_min: int = 2,
    cross_horizon_cd_min: int = 10,
    max_slots_by_horizon: dict[int, int] | None = None,
    adaptive_target_daily: float | dict[int, float] | None = 70.0,
    adaptive_seed_scores: np.ndarray | dict[int, np.ndarray] | None = None,
    adaptive_window_hours: int = 48,
    adaptive_min_floor: float | dict[int, float] = 0.585,
    fixed_thresholds: dict[int, float] | None = None,
    priority_mode: str = "conf",          # "conf" | "ev" | "custom_rank"
    freeze_adapt_when_closed: bool = True,
    observe_vetoed: bool = True,
    weekend_halt: bool = True,
    funding_blackout: bool = True,
    joint_1s_events: list[dict[str, Any]] | None = None,
    stake: float = STAKE_USD,
    record_trades: bool = True,
) -> dict[str, Any]:
    """
    Exact 1:1 Binance Event Contract joint 5-slot FIFO simulator with simultaneous 0/1.0/2.8bp audit.

    Supports both:
      - Shared adaptive threshold pool (`adaptive_target_daily` is float, V8.2 exact mode)
      - Per-horizon independent adaptive pools (`adaptive_target_daily` is dict `{10: td10, 30: td30}`)
    """
    ts = pd.DatetimeIndex(timestamps)
    n_min = len(ts)
    n_streams = len(streams)
    if n_min == 0 or n_streams == 0:
        return {"n": 0, "per_wkd": 0.0, "wr0": 0.0, "wr1": 0.0, "wr28": 0.0, "ev_wkd_1": 0.0, "trades": []}

    syms = [str(s["symbol"]) for s in streams]
    hs = np.array([int(s["horizon"]) for s in streams], dtype=np.int32)
    pays = np.array([float(s.get("payout", PAYOUT_MAP[int(s["horizon"])])) for s in streams], dtype=np.float64)

    session_open, horizon_open, n_weekdays = compute_schedule_masks(
        ts, hs.tolist(), weekend_halt=weekend_halt, funding_blackout=funding_blackout,
    )

    probs_m = np.empty((n_min, n_streams), dtype=np.float64)
    conf_m = np.empty((n_min, n_streams), dtype=np.float64)
    rank_m = np.empty((n_min, n_streams), dtype=np.float64)
    ep_m = np.empty((n_min, n_streams), dtype=np.float64)
    sp_m = np.empty((n_min, n_streams), dtype=np.float64)
    valid_m = np.empty((n_min, n_streams), dtype=bool)
    allow_m = np.ones((n_min, n_streams), dtype=bool)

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
        else:
            rank_m[:, j] = c

    # Adaptive buffer(s): either single shared pool or per-horizon pools
    use_adaptive = adaptive_target_daily is not None and fixed_thresholds is None
    per_h_adapt = use_adaptive and isinstance(adaptive_target_daily, dict)
    if use_adaptive:
        if per_h_adapt:
            pools: dict[int, dict[str, Any]] = {}
            for h_val in sorted(set(int(x) for x in hs)):
                n_st_h = int(np.sum(hs == h_val))
                wl = int(round((adaptive_window_hours / 24.0) * 1440 * n_st_h))
                sd_raw = adaptive_seed_scores.get(h_val) if isinstance(adaptive_seed_scores, dict) else None
                sd_c = sd_raw[np.isfinite(sd_raw)] if (sd_raw is not None and len(sd_raw) > 0) else np.array([], dtype=np.float32)
                sd_tail = sd_c[-wl:] if len(sd_c) > wl else sd_c
                buf = np.empty(wl + n_min * n_st_h, dtype=np.float32)
                buf[:len(sd_tail)] = sd_tail
                fl_h = float(adaptive_min_floor[h_val]) if isinstance(adaptive_min_floor, dict) else float(adaptive_min_floor)
                td_h = float(adaptive_target_daily[h_val])
                pools[h_val] = {
                    "buf": buf, "pos": len(sd_tail), "win_len": wl,
                    "desired": td_h * (adaptive_window_hours / 24.0),
                    "floor": fl_h, "thr": fl_h, "n_st": n_st_h,
                }
        else:
            wl = int(round((adaptive_window_hours / 24.0) * 1440 * n_streams))
            sd_raw = adaptive_seed_scores if isinstance(adaptive_seed_scores, np.ndarray) else None
            sd_c = sd_raw[np.isfinite(sd_raw)] if (sd_raw is not None and len(sd_raw) > 0) else np.array([], dtype=np.float32)
            sd_tail = sd_c[-wl:] if len(sd_c) > wl else sd_c
            buf = np.empty(wl + n_min * n_streams, dtype=np.float32)
            buf[:len(sd_tail)] = sd_tail
            fl_s = float(adaptive_min_floor) if not isinstance(adaptive_min_floor, dict) else min(adaptive_min_floor.values())
            shared_pool = {
                "buf": buf, "pos": len(sd_tail), "win_len": wl,
                "desired": float(adaptive_target_daily) * (adaptive_window_hours / 24.0),
                "floor": fl_s, "thr": fl_s,
            }

    # Optional joint 1s event schedule indexed by minute offset `m`
    s1_by_min: dict[int, list[dict[str, Any]]] = {}
    if joint_1s_events:
        t0_sec = int(ts[0].timestamp())
        for ev in joint_1s_events:
            m_ev = (int(ev["ts_sec"]) - t0_sec) // 60
            if 0 <= m_ev < n_min:
                s1_by_min.setdefault(m_ev, []).append(ev)

    max_v7_open = max(1, int(max_open_orders) - max(0, int(reserve_slots_for_1s)))
    h_caps = max_slots_by_horizon if max_slots_by_horizon is not None else {30: 1, 60: 1}

    # Active positions: (expire_min, engine, sym, h, is_long)
    open_pos: list[tuple[int, str, str, int, bool]] = []
    last_fire: dict[tuple[str, int], int] = {}
    last_fire_ad: dict[tuple[str, bool], int] = {}
    last_s1_fire: dict[str, int] = {}

    # Slippage multipliers (exact 0bp, +1.0bp, +2.0bp, +2.8bp)
    s1_up, s1_dn = 1.0 + 1.0 / 10000.0, 1.0 - 1.0 / 10000.0
    s20_up, s20_dn = 1.0 + 2.0 / 10000.0, 1.0 - 2.0 / 10000.0
    s28_up, s28_dn = 1.0 + 2.8 / 10000.0, 1.0 - 2.8 / 10000.0

    trades: list[dict[str, Any]] = []
    n_tr = 0
    w0_sum = w1_sum = w20_sum = w28_sum = long_sum = 0
    pnl0_sum = pnl1_sum = pnl20_sum = pnl28_sum = 0.0
    # Legacy 5-elem summary [n, w0, w1, w28, pnl1] kept 100% backward-compatible
    by_h: dict[int, list[float]] = {10: [0, 0, 0, 0, 0.0], 30: [0, 0, 0, 0, 0.0], 60: [0, 0, 0, 0, 0.0]}
    by_sym: dict[str, list[float]] = {"BTCUSDT": [0, 0, 0, 0, 0.0], "ETHUSDT": [0, 0, 0, 0, 0.0]}
    # Full granular accumulators [n, long, w0, w1, w20, w28, p0, p1, p20, p28]
    by_h_acc: dict[int, list[float]] = {10: [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0], 30: [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0], 60: [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0]}
    by_sym_acc: dict[str, list[float]] = {"BTCUSDT": [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0], "ETHUSDT": [0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0]}
    rej_v7_slot = rej_tot_slot = rej_hcap = rej_xhcd = rej_veto = 0

    for m in range(n_min):
        if open_pos:
            open_pos = [x for x in open_pos if x[0] > m]

        # Admit any joint 1s events inside minute m (strictly subject to active session & 5-slot cap!)
        if s1_by_min and m in s1_by_min and session_open[m]:
            for ev in s1_by_min[m]:
                a1 = str(ev["asset"])
                h1 = int(ev.get("horizon_m", 10))
                if not horizon_open.get(h1, session_open)[m]:
                    continue
                if (m - last_s1_fire.get(a1, -10**9)) < 2:
                    continue
                if len(open_pos) >= max_open_orders:
                    continue
                open_pos.append((m + h1, "1s", "ETHUSDT" if a1 == "eth" else "BTCUSDT", h1, ev["direction"] == "LONG"))
                last_s1_fire[a1] = m

        is_open_now = bool(session_open[m])

        # Update adaptive threshold every 30m (strictly causal)
        if use_adaptive and (m % 30 == 0):
            if per_h_adapt:
                for pl in pools.values():
                    st = max(0, pl["pos"] - pl["win_len"])
                    seg = pl["buf"][st:pl["pos"]]
                    vs = seg[np.isfinite(seg)]
                    if len(vs) > 0:
                        des = pl["desired"] * (len(vs) / float(pl["win_len"]))
                        q = max(0.0, min(0.9999, 1.0 - des / float(len(vs))))
                        pl["thr"] = max(pl["floor"], float(np.quantile(vs, q)))
            else:
                st = max(0, shared_pool["pos"] - shared_pool["win_len"])
                seg = shared_pool["buf"][st:shared_pool["pos"]]
                vs = seg[np.isfinite(seg)]
                if len(vs) > 0:
                    des = shared_pool["desired"] * (len(vs) / float(shared_pool["win_len"]))
                    q = max(0.0, min(0.9999, 1.0 - des / float(len(vs))))
                    shared_pool["thr"] = max(shared_pool["floor"], float(np.quantile(vs, q)))

        # Gather candidates & observe scores
        cands: list[tuple[float, int, int]] = []
        observe_now = is_open_now or (not freeze_adapt_when_closed)

        for j in range(n_streams):
            if not valid_m[m, j]:
                continue
            h_j = int(hs[j])
            rk = rank_m[m, j]
            ok_h = bool(horizon_open[h_j][m])

            if use_adaptive:
                pl = pools[h_j] if per_h_adapt else shared_pool
                thr_j = pl["thr"]
                if ok_h and rk >= thr_j:
                    if allow_m[m, j]:
                        cands.append((-rk, h_j, j))
                    else:
                        rej_veto += 1
                if observe_now:
                    val_obs = rk if (observe_vetoed or allow_m[m, j]) else np.nan
                    pl["buf"][pl["pos"]] = val_obs
                    pl["pos"] += 1
            else:
                thr_j = fixed_thresholds.get(h_j, 1.0)
                if ok_h and rk >= thr_j:
                    if allow_m[m, j]:
                        cands.append((-rk, h_j, j))
                    else:
                        rej_veto += 1

        if len(cands) > 1:
            cands.sort()

        for _, h_j, j in cands:
            sym_j = syms[j]
            is_l = bool(probs_m[m, j] >= 0.5)
            if (m - last_fire.get((sym_j, h_j), -10**9)) < cooldown_min:
                continue
            if cross_horizon_cd_min > 0 and (m - last_fire_ad.get((sym_j, is_l), -10**9)) < cross_horizon_cd_min:
                rej_xhcd += 1
                continue
            if len(open_pos) >= max_open_orders:
                rej_tot_slot += 1
                continue
            n_v7_open = sum(1 for x in open_pos if x[1] == "1m")
            if n_v7_open >= max_v7_open:
                rej_v7_slot += 1
                continue
            if h_j in h_caps:
                if sum(1 for x in open_pos if x[1] == "1m" and x[3] == h_j) >= h_caps[h_j]:
                    rej_hcap += 1
                    continue

            ep = ep_m[m, j]
            sp = sp_m[m, j]
            pay = pays[j]
            # Strict Binance rule: tie == LOSS
            w0 = int((sp > ep) if is_l else (sp < ep))
            ep1 = ep * s1_up if is_l else ep * s1_dn
            w1 = int((sp > ep1) if is_l else (sp < ep1))
            ep20 = ep * s20_up if is_l else ep * s20_dn
            w20 = int((sp > ep20) if is_l else (sp < ep20))
            ep28 = ep * s28_up if is_l else ep * s28_dn
            w28 = int((sp > ep28) if is_l else (sp < ep28))

            p0 = stake * pay if w0 else -stake
            p1 = stake * pay if w1 else -stake
            p20 = stake * pay if w20 else -stake
            p28 = stake * pay if w28 else -stake

            open_pos.append((m + h_j, "1m", sym_j, h_j, is_l))
            last_fire[(sym_j, h_j)] = m
            last_fire_ad[(sym_j, is_l)] = m
            n_tr += 1
            long_sum += int(is_l)
            w0_sum += w0
            w1_sum += w1
            w20_sum += w20
            w28_sum += w28
            pnl0_sum += p0
            pnl1_sum += p1
            pnl20_sum += p20
            pnl28_sum += p28

            bh = by_h[h_j]
            bh[0] += 1; bh[1] += w0; bh[2] += w1; bh[3] += w28; bh[4] += p1
            bs = by_sym[sym_j]
            bs[0] += 1; bs[1] += w0; bs[2] += w1; bs[3] += w28; bs[4] += p1

            for acc in (by_h_acc[h_j], by_sym_acc[sym_j]):
                acc[0] += 1; acc[1] += int(is_l); acc[2] += w0; acc[3] += w1; acc[4] += w20; acc[5] += w28
                acc[6] += p0; acc[7] += p1; acc[8] += p20; acc[9] += p28

            if record_trades:
                trades.append({
                    "m": m,
                    "ts": ts[m],
                    "symbol": sym_j,
                    "horizon": h_j,
                    "is_long": int(is_l),
                    "conf": float(conf_m[m, j]),
                    "prob_up": float(probs_m[m, j]),
                    "payout": float(pay),
                    "w0": w0, "w1": w1, "w20": w20, "w28": w28,
                    "p0": p0, "p1": p1, "p20": p20, "p28": p28,
                })

    def _pack_slice(acc: list[float]) -> dict[str, Any]:
        ns = int(acc[0])
        return {
            "n": ns,
            "per_wkd": ns / n_weekdays,
            "long_pct": (100.0 * acc[1] / ns) if ns else 50.0,
            "wr0": (100.0 * acc[2] / ns) if ns else 0.0,
            "wr1": (100.0 * acc[3] / ns) if ns else 0.0,
            "wr20": (100.0 * acc[4] / ns) if ns else 0.0,
            "wr28": (100.0 * acc[5] / ns) if ns else 0.0,
            "ci1": wilson_ci(int(acc[3]), ns),
            "ci20": wilson_ci(int(acc[4]), ns),
            "ci28": wilson_ci(int(acc[5]), ns),
            "roi0": (100.0 * acc[6] / (ns * stake)) if ns else 0.0,
            "roi1": (100.0 * acc[7] / (ns * stake)) if ns else 0.0,
            "roi20": (100.0 * acc[8] / (ns * stake)) if ns else 0.0,
            "roi28": (100.0 * acc[9] / (ns * stake)) if ns else 0.0,
            "ev_wkd_0": acc[6] / n_weekdays,
            "ev_wkd_1": acc[7] / n_weekdays,
            "ev_wkd_20": acc[8] / n_weekdays,
            "ev_wkd_28": acc[9] / n_weekdays,
        }

    ci0 = wilson_ci(w0_sum, n_tr)
    ci1 = wilson_ci(w1_sum, n_tr)
    ci20 = wilson_ci(w20_sum, n_tr)
    ci28 = wilson_ci(w28_sum, n_tr)
    return {
        "n": n_tr,
        "n_weekdays": n_weekdays,
        "per_wkd": n_tr / n_weekdays,
        "long_pct": (100.0 * long_sum / n_tr) if n_tr else 50.0,
        "wr0": (100.0 * w0_sum / n_tr) if n_tr else 0.0,
        "wr1": (100.0 * w1_sum / n_tr) if n_tr else 0.0,
        "wr20": (100.0 * w20_sum / n_tr) if n_tr else 0.0,
        "wr28": (100.0 * w28_sum / n_tr) if n_tr else 0.0,
        "ci0": ci0, "ci1": ci1, "ci20": ci20, "ci28": ci28,
        "pnl0": pnl0_sum, "pnl1": pnl1_sum, "pnl20": pnl20_sum, "pnl28": pnl28_sum,
        "roi0": (100.0 * pnl0_sum / (n_tr * stake)) if n_tr else 0.0,
        "roi1": (100.0 * pnl1_sum / (n_tr * stake)) if n_tr else 0.0,
        "roi20": (100.0 * pnl20_sum / (n_tr * stake)) if n_tr else 0.0,
        "roi28": (100.0 * pnl28_sum / (n_tr * stake)) if n_tr else 0.0,
        "ev_wkd_0": pnl0_sum / n_weekdays,
        "ev_wkd_1": pnl1_sum / n_weekdays,
        "ev_wkd_20": pnl20_sum / n_weekdays,
        "ev_wkd_28": pnl28_sum / n_weekdays,
        "by_h": by_h,
        "by_sym": by_sym,
        "by_h_detail": {h: _pack_slice(acc) for h, acc in by_h_acc.items()},
        "by_sym_detail": {s: _pack_slice(acc) for s, acc in by_sym_acc.items()},
        "rejects": {
            "v7_slot": rej_v7_slot, "tot_slot": rej_tot_slot,
            "hcap": rej_hcap, "xhcd": rej_xhcd, "veto": rej_veto,
        },
        "trades": trades,
    }


def eval_purged_8blocks_exact(
    streams: list[dict[str, Any]],
    timestamps: pd.DatetimeIndex,
    seed_scores: np.ndarray | dict[int, np.ndarray] | None,
    *,
    n_blocks: int = 8,
    purge_min: int = 65,
    **sim_kw,
) -> dict[str, Any]:
    """
    Run full exact simulation AND partition executed trades into `n_blocks` chronological blocks
    separated by `>= purge_min` (65m) embargo windows (dropping trades inside embargo seams!).
    """
    sim_kw = dict(sim_kw)
    sim_kw["record_trades"] = True
    res = simulate_binance_exact(streams, timestamps, adaptive_seed_scores=seed_scores, **sim_kw)
    n_min = len(timestamps)
    b_len = n_min // n_blocks
    blocks = []
    for k in range(n_blocks):
        s_m = k * b_len + (purge_min if k > 0 else 0)
        e_m = (k + 1) * b_len if k < n_blocks - 1 else n_min
        b_tr = [t for t in res["trades"] if s_m <= t["m"] < e_m]
        nb = len(b_tr)
        wd_b = max(float(np.sum(timestamps[s_m:e_m].weekday < 5)) / 1440.0, 1e-6)
        wr1_b = (100.0 * sum(t["w1"] for t in b_tr) / nb) if nb else 0.0
        wr20_b = (100.0 * sum(t.get("w20", 0) for t in b_tr) / nb) if nb else 0.0
        wr28_b = (100.0 * sum(t["w28"] for t in b_tr) / nb) if nb else 0.0
        ev1_b = sum(t["p1"] for t in b_tr) / wd_b
        ev20_b = sum(t.get("p20", 0.0) for t in b_tr) / wd_b
        ev28_b = sum(t["p28"] for t in b_tr) / wd_b
        blocks.append({"k": k, "n": nb, "per_wkd": nb / wd_b, "wr1": wr1_b, "wr20": wr20_b, "wr28": wr28_b, "ev_wkd_1": ev1_b, "ev_wkd_20": ev20_b, "ev_wkd_28": ev28_b})
    res["blocks"] = blocks
    return res


def compare_vs_base(cand: dict[str, Any], base: dict[str, Any], *, n_boot: int = 4000, seed: int = 42) -> dict[str, Any]:
    """
    Compute rigorous paired comparison between Candidate and Baseline:
      - 8-block win count (`wr1` and `ev_wkd_1`)
      - Paired day-block bootstrap p-value for delta WR (+1bp, +2.8bp) and delta EV/wkd (+1bp)
      - Paired McNemar exact/chi2 test on overlapping `(ts, symbol, horizon)` trades where directions differ
        or on common trade timestamps.
    """
    b_c = cand.get("blocks") or []
    b_b = base.get("blocks") or []
    blk_wr1_wins = sum(1 for x, y in zip(b_c, b_b) if x["wr1"] > y["wr1"])
    blk_wr20_wins = sum(1 for x, y in zip(b_c, b_b) if x.get("wr20", 0.0) > y.get("wr20", 0.0))
    blk_wr28_wins = sum(1 for x, y in zip(b_c, b_b) if x["wr28"] > y["wr28"])
    blk_ev1_wins = sum(1 for x, y in zip(b_c, b_b) if x["ev_wkd_1"] > y["ev_wkd_1"])

    # Daily block bootstrap (paired by calendar UTC date!)
    def _by_day(tr_list):
        d: dict[str, list[dict]] = {}
        for t in tr_list:
            k = t["ts"].strftime("%Y-%m-%d")
            d.setdefault(k, []).append(t)
        return d

    dc = _by_day(cand.get("trades") or [])
    db = _by_day(base.get("trades") or [])
    all_days = sorted(set(dc.keys()) | set(db.keys()))
    nd = len(all_days)
    if nd >= 4:
        c_n = np.array([len(dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_w1 = np.array([sum(t["w1"] for t in dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_w20 = np.array([sum(t.get("w20", t["w1"]) for t in dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_w28 = np.array([sum(t["w28"] for t in dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_p1 = np.array([sum(t["p1"] for t in dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_p20 = np.array([sum(t.get("p20", t["p1"]) for t in dc.get(d, [])) for d in all_days], dtype=np.float64)
        c_p28 = np.array([sum(t["p28"] for t in dc.get(d, [])) for d in all_days], dtype=np.float64)

        b_n = np.array([len(db.get(d, [])) for d in all_days], dtype=np.float64)
        b_w1 = np.array([sum(t["w1"] for t in db.get(d, [])) for d in all_days], dtype=np.float64)
        b_w20 = np.array([sum(t.get("w20", t["w1"]) for t in db.get(d, [])) for d in all_days], dtype=np.float64)
        b_w28 = np.array([sum(t["w28"] for t in db.get(d, [])) for d in all_days], dtype=np.float64)
        b_p1 = np.array([sum(t["p1"] for t in db.get(d, [])) for d in all_days], dtype=np.float64)
        b_p20 = np.array([sum(t.get("p20", t["p1"]) for t in db.get(d, [])) for d in all_days], dtype=np.float64)
        b_p28 = np.array([sum(t["p28"] for t in db.get(d, [])) for d in all_days], dtype=np.float64)

        rng = np.random.default_rng(seed)
        idx = rng.integers(0, nd, size=(n_boot, nd))
        dw1 = (c_w1[idx].sum(axis=1) / np.maximum(c_n[idx].sum(axis=1), 1.0)) - (b_w1[idx].sum(axis=1) / np.maximum(b_n[idx].sum(axis=1), 1.0))
        dw20 = (c_w20[idx].sum(axis=1) / np.maximum(c_n[idx].sum(axis=1), 1.0)) - (b_w20[idx].sum(axis=1) / np.maximum(b_n[idx].sum(axis=1), 1.0))
        dw28 = (c_w28[idx].sum(axis=1) / np.maximum(c_n[idx].sum(axis=1), 1.0)) - (b_w28[idx].sum(axis=1) / np.maximum(b_n[idx].sum(axis=1), 1.0))
        nw_den = max(float(cand.get("n_weekdays", nd)), 1.0)
        dp1 = (c_p1[idx].sum(axis=1) - b_p1[idx].sum(axis=1)) / nw_den
        dp20 = (c_p20[idx].sum(axis=1) - b_p20[idx].sum(axis=1)) / nw_den
        dp28 = (c_p28[idx].sum(axis=1) - b_p28[idx].sum(axis=1)) / nw_den
        p_wr1_one = float(np.mean(dw1 <= 0.0))
        p_wr20_one = float(np.mean(dw20 <= 0.0))
        p_wr28_one = float(np.mean(dw28 <= 0.0))
        p_ev1_one = float(np.mean(dp1 <= 0.0))
        p_ev20_one = float(np.mean(dp20 <= 0.0))
        p_ev28_one = float(np.mean(dp28 <= 0.0))
    else:
        p_wr1_one = p_wr20_one = p_wr28_one = p_ev1_one = p_ev20_one = p_ev28_one = 1.0

    # Paired McNemar on exact same-timestamp/symbol/horizon trades
    mc_c = {(t["m"], t["symbol"], t["horizon"]): t["w1"] for t in (cand.get("trades") or [])}
    mc_b = {(t["m"], t["symbol"], t["horizon"]): t["w1"] for t in (base.get("trades") or [])}
    common_keys = set(mc_c.keys()) & set(mc_b.keys())
    n10 = sum(1 for k in common_keys if mc_c[k] == 1 and mc_b[k] == 0)
    n01 = sum(1 for k in common_keys if mc_c[k] == 0 and mc_b[k] == 1)
    if (n10 + n01) > 0:
        from scipy.stats import binomtest
        p_mcnemar = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)
    else:
        p_mcnemar = 1.0

    return {
        "d_wr0": cand["wr0"] - base["wr0"],
        "d_wr1": cand["wr1"] - base["wr1"],
        "d_wr20": cand.get("wr20", 0.0) - base.get("wr20", 0.0),
        "d_wr28": cand["wr28"] - base["wr28"],
        "d_ev1": cand["ev_wkd_1"] - base["ev_wkd_1"],
        "d_ev20": cand.get("ev_wkd_20", 0.0) - base.get("ev_wkd_20", 0.0),
        "d_ev28": cand.get("ev_wkd_28", 0.0) - base.get("ev_wkd_28", 0.0),
        "d_per_wkd": cand["per_wkd"] - base["per_wkd"],
        "blk_wr1_wins": blk_wr1_wins,
        "blk_wr20_wins": blk_wr20_wins,
        "blk_wr28_wins": blk_wr28_wins,
        "blk_ev1_wins": blk_ev1_wins,
        "n_blocks": len(b_c),
        "p_boot_wr1_1s": p_wr1_one,
        "p_boot_wr20_1s": p_wr20_one,
        "p_boot_wr28_1s": p_wr28_one,
        "p_boot_ev1_1s": p_ev1_one,
        "p_boot_ev20_1s": p_ev20_one,
        "p_boot_ev28_1s": p_ev28_one,
        "mcnemar_common": len(common_keys),
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "p_mcnemar": p_mcnemar,
    }


def monthly_breakdown(res: dict[str, Any], timestamps: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Return exact month-by-month breakdown (YYYY-MM) for a completed simulation result."""
    ts = pd.DatetimeIndex(timestamps)
    months = sorted(ts.strftime("%Y-%m").unique().tolist())
    out = []
    for ym in months:
        m_mask = (ts.strftime("%Y-%m") == ym)
        wd_m = max(float(np.sum(ts[m_mask].weekday < 5)) / 1440.0, 1e-6)
        mtr = [t for t in res["trades"] if t["ts"].strftime("%Y-%m") == ym]
        nm = len(mtr)
        w0 = sum(t["w0"] for t in mtr)
        w1 = sum(t["w1"] for t in mtr)
        w20 = sum(t.get("w20", 0) for t in mtr)
        w28 = sum(t["w28"] for t in mtr)
        p1 = sum(t["p1"] for t in mtr)
        p20 = sum(t.get("p20", 0.0) for t in mtr)
        p28 = sum(t["p28"] for t in mtr)
        lp = (100.0 * sum(t["is_long"] for t in mtr) / nm) if nm else 50.0
        out.append({
            "month": ym,
            "n": nm,
            "n_weekdays": wd_m,
            "per_wkd": nm / wd_m,
            "long_pct": lp,
            "wr0": (100.0 * w0 / nm) if nm else 0.0,
            "wr1": (100.0 * w1 / nm) if nm else 0.0,
            "wr20": (100.0 * w20 / nm) if nm else 0.0,
            "wr28": (100.0 * w28 / nm) if nm else 0.0,
            "ci1": wilson_ci(w1, nm),
            "ci20": wilson_ci(w20, nm),
            "ci28": wilson_ci(w28, nm),
            "roi1": (100.0 * p1 / (nm * STAKE_USD)) if nm else 0.0,
            "roi20": (100.0 * p20 / (nm * STAKE_USD)) if nm else 0.0,
            "roi28": (100.0 * p28 / (nm * STAKE_USD)) if nm else 0.0,
            "ev_wkd_1": p1 / wd_m,
            "ev_wkd_20": p20 / wd_m,
            "ev_wkd_28": p28 / wd_m,
        })
    return out


def format_sim_line(tag: str, r: dict[str, Any], base: dict[str, Any] | None = None) -> str:
    b10 = r["by_h"][10]
    b30 = r["by_h"][30]
    wr10 = (100.0 * b10[2] / b10[0]) if b10[0] else 0.0
    wr30 = (100.0 * b30[2] / b30[0]) if b30[0] else 0.0
    bb = r["by_sym"]["BTCUSDT"]
    be = r["by_sym"]["ETHUSDT"]
    wrb = (100.0 * bb[2] / bb[0]) if bb[0] else 0.0
    wre = (100.0 * be[2] / be[0]) if be[0] else 0.0
    line = (
        f"  {tag:44s} | n={r['n']:4d} ({r['per_wkd']:4.1f}/wkd L{r['long_pct']:4.1f}%) | "
        f"0bp:{r['wr0']:5.2f}% +1bp:{r['wr1']:5.2f}% +2.8bp:{r['wr28']:5.2f}% | "
        f"ROI1:{r['roi1']:+5.2f}% EV1:{r['ev_wkd_1']:+6.1f}U/d | "
        f"10m:{int(b10[0])}({wr10:4.1f}%) 30m:{int(b30[0])}({wr30:4.1f}%) B:{wrb:4.1f}% E:{wre:4.1f}%"
    )
    if base is not None:
        cmp = compare_vs_base(r, base, n_boot=1000)
        line += (
            f" | d+1:{cmp['d_wr1']:+5.2f}% d+2.8:{cmp['d_wr28']:+5.2f}% "
            f"dEV:{cmp['d_ev1']:+5.1f} blk:{cmp['blk_wr1_wins']}/{cmp['n_blocks']}"
        )
    return line
