"""
1s V2.3 Rounds S21-S22 (STRICTLY SEALED DEV < 1798299812):
  - Round S21: Ablate V23-7 (`vol_exp^p + c_perp_ex + c_chase30`) & V23-14 (`+ c_d_perp1`),
               strictly enforcing <= 5 total structural params vs V2.1, checking ALL 3 sealed pools
               (ALL 111.9h 10 blk, RICH 40h 8 blk, 633-23.5h 6 blk) + FULL +-15% Perturbation Gate!
  - Round S22: Test extreme-panic `sig10` cap / `sig_fee` floor + exact `80%+` Sniper Frontier
               (both High-EV ~50/d core AND Pure 80%+ Sniper mode on ALL-111.9h & RICH-40h!).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from s1_v22_rounds_s10_s13 import build_extra633
from s1_v23_iterations import make_sigs_v23, precompute_v23_physics
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


def perturb_v23(name: str, eval_fn, kw: dict, cd: int, keys: list[str], base_wr: float, n_blk: int, base_blk_wru):
    r0 = eval_fn(kw, cd)
    w0 = float(r0["wru"])
    ev0 = float(r0["ev_day_u"])
    worst_drop = 0.0
    worst_tag = ""
    min_wr = w0
    for k in keys:
        if k == "cd":
            for mult in (0.85, 1.15):
                rk = eval_fn(kw, int(round(cd * mult)))
                wk = float(rk["wru"])
                dr = w0 - wk
                if dr > worst_drop:
                    worst_drop, worst_tag = dr, f"cd*{mult:.2f}"
                min_wr = min(min_wr, wk)
        else:
            v0 = kw.get(k, 0.0)
            if v0 == 0.0:
                continue
            for mult in (0.85, 1.15):
                kw2 = dict(kw)
                vn = round(v0 * mult, 4)
                kw2[k] = vn
                if k == "w_perp":
                    rem = 0.96 - vn
                    old_rem = kw.get("w_lead", 0.12) + kw.get("w_med", 0.20) + kw.get("w_prem", 0.14)
                    for q, dv in (("w_lead", 0.12), ("w_med", 0.20), ("w_prem", 0.14)):
                        kw2[q] = kw.get(q, dv) * rem / old_rem
                rk = eval_fn(kw2, cd)
                wk = float(rk["wru"])
                dr = w0 - wk
                if dr > worst_drop:
                    worst_drop, worst_tag = dr, f"{k}*{mult:.2f}"
                min_wr = min(min_wr, wk)
    bw = sum(1 for a, b in zip(r0["blk_wru"], base_blk_wru) if np.isfinite(a) and np.isfinite(b) and a >= b - 1e-9)
    print(f"  {name:44s} | n={r0['n']:3d} ({r0['per_day']:4.1f}/d L{r0['long_pct']:4.1f}%) "
          f"| +1s:{r0['wr1']:5.1f}% +2s:{r0['wr2']:5.1f}% | UNB:{w0:5.2f}% ({w0-base_wr:+5.2f}%) EV:{ev0:+6.1f} "
          f"| blk>={bw}/{n_blk} | +-15% drop={worst_drop:+5.2f}%({worst_tag:14s}) PASS={worst_drop<=0.80} >V22={min_wr>=base_wr}", flush=True)
    return r0, worst_drop


def main():
    t0 = time.time()
    core_cols = [
        "ts_sec", "btc_idx", "eth_idx", "btc_prem", "eth_prem",
        "btc_bin_mid", "btc_byb_mid", "btc_okx_mid", "btc_cb_mid", "btc_cb_usd_mid",
        "btc_gate_mid", "btc_kc_mid", "btc_bg_mid", "btc_mexc_mid", "btc_byb_perp_mid", "btc_okx_perp_mid",
        "eth_bin_mid", "eth_byb_mid", "eth_okx_mid", "eth_cb_mid", "eth_cb_usd_mid",
        "eth_gate_mid", "eth_kc_mid", "eth_bg_mid", "eth_mexc_mid", "eth_byb_perp_mid", "eth_okx_perp_mid",
    ]
    df_all, mf = load_1s_dev_dataset(mode="all", keep_cols=core_cols)
    df_rich, _ = load_1s_dev_dataset(mode="rich")
    df_633, _ = load_1s_dev_dataset(mode="633")

    pools = {}
    for name, df, nb, use_x6 in (("ALL-111.9h", df_all, 10, False), ("RICH-40h", df_rich, 8, True), ("633-23.5h", df_633, 8, True)):
        vec = compute_dynamic_v2_vectorized(df)
        ext = precompute_rich_1s_features(df, vec, None)
        v23 = precompute_v23_physics(df, vec, ext)
        x6 = build_extra633(df, vec) if use_x6 else None
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
        pools[name] = (df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb)

    def make_ev(pname):
        df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools[pname]
        def _fn(kw, cd=120):
            kw2 = dict(kw)
            if x6 is not None and "liq_veto_usd" not in kw2:
                kw2["liq_veto_usd"] = 50000.0
            return simulate_1s_5slot(make_sigs_v23(df, vec, ext, v23, x6, **kw2), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=cd, n_blocks=nb)
        return _fn, nb

    evA, nbA = make_ev("ALL-111.9h")
    evR, nbR = make_ev("RICH-40h")
    ev6, nb6 = make_ev("633-23.5h")

    v22_kw = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0)
    bA = evA(v22_kw, 120)
    bR = evR(v22_kw, 120)
    b6 = ev6(v22_kw, 120)

    # Low-DOF V2.3 candidates (note: replacing c_chase10 with c_chase30 keeps DOF <= 5 total!)
    cands = [
        ("A1: V23-7 (v^0.35 + pEx.20 + ch10.12+ch30.10 .85)", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0), 120),
        ("A2: V23-7b (v^0.35 + pEx.20 + ch30.15 only .85)",   dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.0,  c_chase30=0.15, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0), 120),
        ("A3: V23-7c (v^0.35 + pEx.20 + ch30.15 only .90)",   dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.0,  c_chase30=0.15, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("A4: V23-7d (v^0.35 + pEx.20 + ch10.12+ch30.10 .90)",dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("A5: V23-14 (v^0.35 + pEx.20 + dp1.10 .95)",         dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_perp_ex=0.20, c_d_perp1=0.10, vol_exp_pow=0.35, score_thr=0.95, min_lead_bps=8.0), 120),
        ("A6: V23-14b (v^0.35 + pEx.20 + dp1.10 .90)",        dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_perp_ex=0.20, c_d_perp1=0.10, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("A7: V23-mix (v^0.35+pEx.20+ch30.10+dp1.08 .92)",    dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, c_d_perp1=0.08, vol_exp_pow=0.35, score_thr=0.92, min_lead_bps=8.0), 120),
        ("A8: V23-Snip80 (v^0.35+pEx.20+ch30.10 1.25/8)",     dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.25, min_lead_bps=8.0), 120),
        ("A9: V23-Snip80b (v^0.35+pEx.20+ch30.10 1.40/8)",    dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.40, min_lead_bps=8.0), 120),
        ("A10:V23-Snip80c (v^0.35+pEx.20+ch30.10 1.55/8)",    dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.55, min_lead_bps=8.0), 120),
        ("A11:V23-Ign80 (vol_exp>=0.95+ch30.10 .85/8)",       dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, c_chase30=0.10, min_vol_exp=0.95, score_thr=0.85, min_lead_bps=8.0), 120),
    ]

    keys_all = ["w_perp", "c_chase10", "c_chase30", "c_perp_ex", "c_d_perp1", "vol_exp_pow", "min_vol_exp", "score_thr", "min_lead_bps", "cd"]

    print("================ ROUND S21A: FULL +-15% PERTURBATION AUDIT ON ALL-111.9h (10 PURGED BLOCKS) ================", flush=True)
    print(f"  BASE V2.2-C7: n={bA['n']} ({bA['per_day']:.1f}/d L{bA['long_pct']:.1f}%) UNB:{bA['wru']:.2f}% EV:{bA['ev_day_u']:+.1f}U/d")
    for name, kw, cd in cands:
        perturb_v23(name, evA, kw, cd, keys_all, bA["wru"], nbA, bA["blk_wru"])

    print("\n================ ROUND S21B: FULL +-15% PERTURBATION AUDIT ON RICH-40h (8 PURGED BLOCKS + LIQ50k) ================", flush=True)
    print(f"  BASE V2.2-C7: n={bR['n']} ({bR['per_day']:.1f}/d L{bR['long_pct']:.1f}%) UNB:{bR['wru']:.2f}% EV:{bR['ev_day_u']:+.1f}U/d")
    for name, kw, cd in cands:
        perturb_v23(name, evR, kw, cd, keys_all, bR["wru"], nbR, bR["blk_wru"])

    print("\n================ ROUND S21C: SAME CANDIDATES ON 633-23.5h (+LIQ50k) ================", flush=True)
    report_line("BASE V2.2-C7", b6)
    for name, kw, cd in cands:
        report_line(name, ev6(kw, cd), b6)

    # Round S22: Test extreme panic sig10 cap (`sig10_bp <= 18 / 22 / 28`) on top of A1/A4!
    print("\n================ ROUND S22: EXTREME PANIC VOL CAP (sig10_bp <= cap, STRICTLY EVEN!) ================", flush=True)
    for pname, ev_fn, nb_x, base_r in (("ALL-111.9h", evA, nbA, bA), ("RICH-40h", evR, nbR, bR)):
        df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools[pname]
        print(f"--- [{pname}] on A1 (V23-7) ---")
        a1_kw = cands[0][1]
        if x6 is not None:
            a1_kw = {**a1_kw, "liq_veto_usd": 50000.0}
        sigs_a1 = make_sigs_v23(df, vec, ext, v23, x6, **a1_kw)
        ts_to_i = {int(t): i for i, t in enumerate(df["ts_sec"].to_numpy(dtype=np.int64))}
        r_a1 = simulate_1s_5slot(sigs_a1, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=nb)
        report_line("A1 (no sig10 cap)", r_a1, base_r)
        for cap_bp in (15.0, 20.0, 25.0, 30.0):
            filt = [s for s in sigs_a1 if (vec[s["asset"]]["sig10"][ts_to_i[s["ts_sec"]]] * 10000.0) <= cap_bp]
            rc = simulate_1s_5slot(filt, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=nb)
            report_line(f"A1 + sig10_bp <= {cap_bp:.0f}bp", rc, r_a1)

    print(f"\nCompleted S21-S22 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
