"""
1m V8.3 Rounds M14-M15 (STRICTLY PRE-TEST < 2026-09-09, 86 DAYS, 8 PURGED BLOCKS):
  1. Exact numeric quantile diagnostics of iv_rv, log_sig10, g7_disp, jump1s, s_shadow, xh_10/30, xasset
     inside V8.2 trades (so gates target true physical quantiles!).
  2. Round M14: Keep V8.2's winning epistemic+slip blend (alpha=0.50..0.65), add newly discovered
     high-spread strictly-EVEN factors (g7_disp, jump1s, iv_rv), cross-horizon 10m+30m agreement,
     cross-asset BTC+ETH agreement, and true iv_rv negative/low quantile gates!
  3. Round M15: Map TRUE 1m Maximum-WR Frontier (1/d .. 21/d) + Full 16-pt +-15% Perturbation Gate
     to honestly determine: (a) Can 1m V8.3 beat V8.2? (b) What is 1m's true Shannon WR ceiling?
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import PAYOUT_BY_HORIZON
from eval_harness import PRE_EVAL_END, PRE_EVAL_START
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams
from m1_v83_iterations import fit_v83_tail_specialist, make_streams_v83


def make_streams_v83_pro(
    ws: dict, fit_d: dict, *,
    alpha: float = 0.50,
    veto_lo: float = -0.15,
    veto_hi: float = 99.0,
    max_iv_rv: float = 99.0,
    min_log_sig10: float = -99.0,
    max_g7_disp: float = 99.0,
    max_jump1s: float = 99.0,
    min_xasset: float = -99.0,
    require_xh_agree: bool = False,    # Require 10m & 30m base z to agree in sign (strictly EVEN!)
    horizons=(10, 30),
):
    pt = fit_d["pt_mask"]
    streams, seeds = [], []
    for h in horizons:
        bh = fit_d["by_h"][h]
        oh = 30 if h == 10 else 10
        z_other_d = fit_d["by_h"][oh]["z_pt"]
        for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
            pw = (1.0 - alpha) * bh["pw_pe"][sk] + alpha * bh["pw_sl"][sk]
            zt = bh["z_pt"][sk]
            prob = np.where(zt > 0.0, pw, np.where(zt < 0.0, 1.0 - pw, 0.5))
            sd_pw = (1.0 - alpha) * bh["seed_pe"][sk] + alpha * bh["seed_sl"][sk]
            seeds.append(sd_pw)

            sgn = np.where(prob >= 0.5, 1.0, -1.0)
            s_sh = sgn * np.nan_to_num(ws["sh_full"][sk][pt], nan=0.0)
            allow = (s_sh >= veto_lo)
            if veto_hi < 50.0:
                allow &= (s_sh <= veto_hi)
            ex = ws["even_extra"][sk]
            if max_iv_rv < 50.0:
                allow &= (np.nan_to_num(ex["iv_rv"][pt], nan=0.0) <= max_iv_rv)
            if min_log_sig10 > -50.0:
                allow &= (np.nan_to_num(ex["log_sig10"][pt], nan=-7.0) >= min_log_sig10)
            if max_g7_disp < 50.0:
                allow &= (np.nan_to_num(ex["g7_disp"][pt], nan=0.0) <= max_g7_disp)
            if max_jump1s < 50.0:
                allow &= (np.nan_to_num(ex["jump1s"][pt], nan=0.0) <= max_jump1s)
            if min_xasset > -50.0:
                allow &= (np.nan_to_num(ws["m8"][h][sk][pt, 7], nan=0.0) >= min_xasset)
            if require_xh_agree:
                zo = z_other_d[sk]
                allow &= ((zt * zo) > 0.0)

            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": prob, "entry_price": bh["ep_pt"][sk], "settle_price": bh["sp_pt"][sk],
                "valid_px": bh["vp_pt"][sk], "allow_mask": allow,
            })
    return streams, np.concatenate(seeds)


def main():
    t0 = time.time()
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_v82 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_v82["ts_pt"]
    pt = f_v82["pt_mask"]

    sim_base = dict(adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    st_b, sd_b = make_streams(ws, f_v82, alpha=0.50, horizons=(10, 30), veto=-0.15)
    r_v82 = eval_purged_8blocks(st_b, ts_pt, sd_b, **sim_base)

    # 1. Exact numeric quantiles of V8.2 trade features!
    q_data = {k: [] for k in ("iv_rv", "log_sig10", "g7_disp", "jump1s", "s_shadow", "xasset")}
    for tr in r_v82["trades"]:
        m_i, _, sym, h, is_l, conf, w0, w1, pay = tr
        sk = "E" if sym.startswith("ETH") else "B"
        idx_full = np.flatnonzero(pt)[m_i]
        ex = ws["even_extra"][sk]
        q_data["iv_rv"].append(float(ex["iv_rv"][idx_full]))
        q_data["log_sig10"].append(float(ex["log_sig10"][idx_full]))
        q_data["g7_disp"].append(float(ex["g7_disp"][idx_full]))
        q_data["jump1s"].append(float(ex["jump1s"][idx_full]))
        q_data["s_shadow"].append((1.0 if is_l else -1.0) * float(ws["sh_full"][sk][idx_full]))
        q_data["xasset"].append(float(ws["m8"][h][sk][idx_full, 7]))
    print("================ EXACT V8.2 TRADE FEATURE QUANTILES (PRE-TEST 86d, n=1830) ================", flush=True)
    for k, arr in q_data.items():
        qs = np.nanpercentile(arr, [10, 25, 50, 75, 90])
        print(f"  {k:12s}: q10={qs[0]:+7.3f}  q25={qs[1]:+7.3f}  q50={qs[2]:+7.3f}  q75={qs[3]:+7.3f}  q90={qs[4]:+7.3f}", flush=True)

    # Fit extended slip head (KEEPING pw_pe for alpha=0.50..0.65 blending!)
    f_ext15 = fit_v83_tail_specialist(ws, slip_train_bp=1.5, tail_q=0.0, add_g7_jump=True, add_shadow_anti_frontrun=False)
    f_ext15_sh = fit_v83_tail_specialist(ws, slip_train_bp=1.5, tail_q=0.0, add_g7_jump=True, add_shadow_anti_frontrun=True)

    print("\n================ ROUND M14: V8.2 EPISTEMIC+SLIP BLEND UPGRADES (86d PRE-TEST) ================", flush=True)
    compare_line("BASE V8.2 (vol2 a=.50 td=70 fl=.585)", r_v82)

    tests = [
        ("M14a: ext(vol2+g7+jp) a=.50 td=70 fl=.585",  f_ext15,    0.50, dict(), 70, 0.585),
        ("M14b: ext(vol2+g7+jp) a=.65 td=70 fl=.580",  f_ext15,    0.65, dict(), 70, 0.580),
        ("M14c: ext(+sh) a=.50 td=70 fl=.585",         f_ext15_sh, 0.50, dict(), 70, 0.585),
        ("M14d: ext(+sh) a=.65 td=70 fl=.580",         f_ext15_sh, 0.65, dict(), 70, 0.580),
        ("M14e: V8.2 + xh_agree (10m&30m same sign)",  f_v82,      0.50, dict(require_xh_agree=True), 70, 0.585),
        ("M14f: V8.2 + iv_rv <= +0.20 (approx q50)",   f_v82,      0.50, dict(max_iv_rv=0.20), 70, 0.585),
        ("M14g: V8.2 + iv_rv <=  0.00 (vol ign!)",     f_v82,      0.50, dict(max_iv_rv=0.00), 70, 0.585),
        ("M14h: V8.2 + iv_rv <= -0.15 (approx q25!)",  f_v82,      0.50, dict(max_iv_rv=-0.15), 70, 0.585),
        ("M14i: V8.2 + iv_rv <= -0.30 (strong ign)",   f_v82,      0.50, dict(max_iv_rv=-0.30), 70, 0.585),
        ("M14j: V8.2 + g7_disp <= q50",                f_v82,      0.50, dict(max_g7_disp=float(np.nanpercentile(q_data["g7_disp"], 50))), 70, 0.585),
        ("M14k: V8.2 + log_sig10 >= q50",              f_v82,      0.50, dict(min_log_sig10=float(np.nanpercentile(q_data["log_sig10"], 50))), 70, 0.585),
        ("M14l: V8.2 + log_sig10 >= q75",              f_v82,      0.50, dict(min_log_sig10=float(np.nanpercentile(q_data["log_sig10"], 75))), 70, 0.585),
        ("M14m: V8.2 + iv_rv<=q50 + g7<=q50",          f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50)), max_g7_disp=float(np.nanpercentile(q_data["g7_disp"], 50))), 70, 0.585),
        ("M14n: V8.2 + iv_rv<=q25 + g7<=q50",          f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25)), max_g7_disp=float(np.nanpercentile(q_data["g7_disp"], 50))), 70, 0.585),
        ("M14o: V8.2 + iv_rv<=q25 + sig>=q50 + sh<=q75", f_v82,    0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25)), min_log_sig10=float(np.nanpercentile(q_data["log_sig10"], 50)), veto_hi=float(np.nanpercentile(q_data["s_shadow"], 75))), 70, 0.585),
        ("M14p: V8.2 + iv_rv<=q25 + fl=.610 (Sniper)", f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25))), 35, 0.610),
        ("M14q: V8.2 + iv_rv<=q25 + fl=.630 (Ultra)",  f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25))), 15, 0.630),
        ("M14r: V8.2 + iv<=q25+sig>=q50+g7<=q50 fl.61", f_v82,     0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25)), min_log_sig10=float(np.nanpercentile(q_data["log_sig10"], 50)), max_g7_disp=float(np.nanpercentile(q_data["g7_disp"], 50))), 35, 0.610),
        ("M14s: ext(+sh) a=.50 + iv<=q50 td=70 fl=.585", f_ext15_sh, 0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50))), 70, 0.585),
        ("M14t: ext(+sh) a=.50 + iv<=q25 td=40 fl=.60",  f_ext15_sh, 0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 25))), 40, 0.600),
    ]
    for tag, fd, a, mkw, td, fl in tests:
        st, sd = make_streams_v83_pro(ws, fd, alpha=a, **mkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_base, "adaptive_target_daily": td, "adaptive_min_floor": fl})
        compare_line(tag, r, r_v82)

    # Round M15: What about RE-BALANCING adaptive_target_daily HIGHER when filtering by iv_rv <= q50/q75 so daily EV stays >= V8.2?!
    print("\n================ ROUND M15: VOLUME-COMPENSATED REGIME FILTER (HIGHER WR + EQUAL/HIGHER EV?) ================", flush=True)
    for tag, fd, a, mkw, td, fl in [
        ("M15a: ext(vol2+g7+jp) a=.50 td=85 fl=.580",   f_ext15,    0.50, dict(), 85, 0.580),
        ("M15b: ext(+sh) a=.50 td=85 fl=.580",          f_ext15_sh, 0.50, dict(), 85, 0.580),
        ("M15c: V8.2 + iv<=q75 td=95 fl=.580",          f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 75))), 95, 0.580),
        ("M15d: V8.2 + iv<=q50 td=130 fl=.575",         f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50))), 130, 0.575),
        ("M15e: V8.2 + iv<=q50 td=130 fl=.580",         f_v82,      0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50))), 130, 0.580),
        ("M15f: V8.2 + iv<=q50 + sh<=q85 td=130 fl=.575", f_v82,    0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50)), veto_hi=float(np.nanpercentile(q_data["s_shadow"], 85))), 130, 0.575),
        ("M15g: ext(+sh) a=.50 + iv<=q75 td=95 fl=.580",  f_ext15_sh, 0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 75))), 95, 0.580),
        ("M15h: ext(+sh) a=.50 + iv<=q50 td=130 fl=.575", f_ext15_sh, 0.50, dict(max_iv_rv=float(np.nanpercentile(q_data["iv_rv"], 50))), 130, 0.575),
    ]:
        st, sd = make_streams_v83_pro(ws, fd, alpha=a, **mkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_base, "adaptive_target_daily": td, "adaptive_min_floor": fl})
        compare_line(tag, r, r_v82)

    print(f"\nCompleted M14-M15 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
