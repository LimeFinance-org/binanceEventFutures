"""
1s V2.2 Round S13: Clean Low-DOF Perp-Led NetEdge + Liquidation Climax Veto Convergence & +-15% Gate.

Checks:
  1. Exact raw unit inspection of `spot_flow1s` / `fut_flow1s` (to verify if true spot flow adds alpha once properly scaled!).
  2. Clean 4-parameter `PerpNetEdge V2.2` formula across ALL 3 strictly sealed Dev pools:
     - Pool A: ALL DEV (111.9h, 10 purged blocks, 65m embargo)
     - Pool B: RICH 436/633 DEV (39.7h, 8 purged blocks, 65m embargo)
     - Pool C: 633-DEV (23.54h, 8 purged blocks, 65m embargo)
  3. Exact Pareto frontier from `~35/d` (>=75% sniper) up to `~90/d` (paired with V8.2 for >=100/d!).
  4. Strict +-15% All-Parameter Perturbation Gate (`max WR drop <= 0.80%`) + Block Consistency (`>= 80%`)!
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

from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from s1_v22_rounds_s10_s13 import build_extra633, make_sigs_v22_clean
from vault_seal import (
    build_exact_settlement_lookup,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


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

    # 1. Inspect raw units of spot_flow1s / fut_flow1s in 633-DEV!
    print("=== RAW FLOW UNIT CHECK (633-DEV) ===")
    for col in ("btc_fut_flow1s", "btc_fut_qv1s", "btc_spot_flow1s", "btc_spot_qv1s", "btc_usdc_flow1s", "btc_cb_usd_flow1s", "btc_byb_perp_flow1s"):
        s = df_633[col].dropna()
        print(f"  {col:22s}: p50={s.median():+10.2f} p95_abs={np.percentile(np.abs(s),95):10.2f} p99_abs={np.percentile(np.abs(s),99):10.2f}")

    vec_all = compute_dynamic_v2_vectorized(df_all)
    ext_all = precompute_rich_1s_features(df_all, vec_all, None)
    idx_all = build_exact_settlement_lookup(df_all)
    s_all, e_all = int(df_all["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    vec_r = compute_dynamic_v2_vectorized(df_rich)
    ext_r = precompute_rich_1s_features(df_rich, vec_r, None)
    x6_r = build_extra633(df_rich, vec_r)
    idx_r = build_exact_settlement_lookup(df_rich)
    s_r, e_r = int(df_rich["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    vec_6 = compute_dynamic_v2_vectorized(df_633)
    ext_6 = precompute_rich_1s_features(df_633, vec_6, None)
    x6_6 = build_extra633(df_633, vec_6)
    idx_6 = build_exact_settlement_lookup(df_633)
    s_6, e_6 = int(df_633["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    # Fix real spot flow normalization in x6_r & x6_6 (check actual scale!)
    for df_x, x6_d in ((df_rich, x6_r), (df_633, x6_6)):
        for a in ("btc", "eth"):
            def _rs(c, w):
                if c not in df_x.columns:
                    return np.zeros(len(df_x), dtype=np.float64)
                return pd.Series(np.nan_to_num(df_x[c].to_numpy(dtype=np.float64), nan=0.0)).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float64)
            # Notice: spot_flow1s is ALREADY in [-1, 1] or USD? Let's scale by its own rolling 300s MAD/std!
            sf5 = _rs(f"{a}_spot_flow1s", 5) + _rs(f"{a}_usdc_flow1s", 5) + _rs(f"{a}_cb_usd_flow1s", 5)
            sq5 = _rs(f"{a}_spot_qv1s", 5) + _rs(f"{a}_usdc_qv1s", 5) + _rs(f"{a}_cb_usd_qv1s", 5)
            x6_d[a]["spot_flow_tanh"] = np.where(sq5 > 5e3, np.clip(sf5 / np.maximum(sq5, 1.0), -1.0, 1.0), 0.0)

    def evA(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_all, vec_all, ext_all, None, **kw), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
    def evR(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_rich, vec_r, ext_r, x6_r, **kw), idx_r, eval_start_ts=s_r, eval_end_ts=e_r, cooldown_sec=cd, n_blocks=8)
    def ev6(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_633, vec_6, ext_6, x6_6, **kw), idx_6, eval_start_ts=s_6, eval_end_ts=e_6, cooldown_sec=cd, n_blocks=8)

    v21_kw = dict(w_lead=0.34, w_med=0.24, w_perp=0.24, w_prem=0.14, w_oth=0.04, c_chase10=0.0, score_thr=0.70, min_lead_bps=10.0)
    bA = evA(v21_kw, 180)
    bR = evR(v21_kw, 180)
    b6 = ev6(v21_kw, 180)

    print("\n================ ROUND S13A: PERP-LED NETEDGE PARETO ON ALL 111.9h (10 BLOCKS) ================", flush=True)
    report_line("ALL 111.9h BASE V2.1 (.34/.24/.24/.14 .70/10)", bA)
    # Clean, ultra-low-DOF Perp-Led NetEdge family:
    # Weights: w_perp=0.48, w_med=0.20, w_lead=0.14, w_prem=0.14, w_oth=0.04 (sum=1.00), c_chase10=0.12, c_bin_excess=0.12
    # Wait: let's also compare pure w_perp=0.50 WITHOUT separate bin_excess (even fewer DOF = 2 params!)
    for tag, kw, cd in [
        ("S13-1: Perp50(.12/.20/.50/.14) ch=.12 .70/8  c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.70, min_lead_bps=8.0), 180),
        ("S13-2: Perp50(.12/.20/.50/.14) ch=.12 .75/8  c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0), 180),
        ("S13-3: Perp50(.12/.20/.50/.14) ch=.12 .75/8  c120", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0), 120),
        ("S13-4: Perp50(.12/.20/.50/.14) ch=.12 .70/8  c90",  dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.70, min_lead_bps=8.0), 90),
        ("S13-5: Perp50(.12/.20/.50/.14) ch=.12 .65/7  c90",  dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.65, min_lead_bps=7.0), 90),
        ("S13-6: Perp50(.12/.20/.50/.14) ch=.12 .80/8  c120", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.80, min_lead_bps=8.0), 120),
        ("S13-7: Perp50(.12/.20/.50/.14) ch=.12 .90/8  c120", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.90, min_lead_bps=8.0), 120),
        ("S13-8: Perp50(.12/.20/.50/.14) ch=.12 1.00/8 c90",  dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=1.00, min_lead_bps=8.0), 90),
        ("S13-9: Perp44+binEx(.15) ch=.12 .75/8  c180",       dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0), 180),
        ("S13-10:Perp44+binEx(.15) ch=.12 .75/8  c120",       dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0), 120),
        ("S13-11:Perp44+binEx(.15) ch=.12 .75/8  c90",        dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0), 90),
        ("S13-12:Perp44+binEx(.15) ch=.12 .70/8  c90",        dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.70, min_lead_bps=8.0), 90),
        ("S13-13:Perp44+binEx(.15) ch=.12 .70/7  c60",        dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.70, min_lead_bps=7.0), 60),
        ("S13-14:Perp44+binEx(.15) ch=.12 .85/8  c120",       dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.85, min_lead_bps=8.0), 120),
        ("S13-15:Perp44+binEx(.15) ch=.12 .95/8  c90",        dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.95, min_lead_bps=8.0), 90),
        ("S13-16:Perp44+binEx(.15) ch=.12 1.05/8 c90",        dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=1.05, min_lead_bps=8.0), 90),
    ]:
        report_line(tag, evA(kw, cd=cd), bA)

    print("\n================ ROUND S13B: SAME WINNERS + LIQ VETO + REAL SPOT FLOW ON RICH (40h) & 633 (23.5h) ================", flush=True)
    win_kw = dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0)
    print("\n-- RICH 40h (8 blocks) --")
    report_line("RICH BASE V2.1 (0.70/10 c180)", bR)
    r_w0 = evR(win_kw, 120)
    report_line("S13B-R0: Perp44+binEx .75/8 c120", r_w0, bR)
    for tag, add in [
        ("S13B-R1: + LiqVeto(>50k 10s)",           dict(liq_veto_usd=50000.0)),
        ("S13B-R2: + LiqVeto(>75k 10s)",           dict(liq_veto_usd=75000.0)),
        ("S13B-R3: + SpotFlowImb(c=0.12)",         dict(c_spot_flow=0.12)),
        ("S13B-R4: + LiqVeto(50k) + SpotFlow(.12)",dict(liq_veto_usd=50000.0, c_spot_flow=0.12)),
        ("S13B-R5: + LiqVeto(50k) at .70/10 c180", dict(liq_veto_usd=50000.0, score_thr=0.70, min_lead_bps=10.0)),
    ]:
        cd_u = 180 if "c180" in tag else 120
        report_line(tag, evR({**win_kw, **add}, cd_u), bR)

    print("\n-- 633-DEV 23.5h (8 blocks) --")
    report_line("633 BASE V2.1 (0.70/10 c180)", b6)
    r_60 = ev6(win_kw, 120)
    report_line("S13B-60: Perp44+binEx .75/8 c120", r_60, b6)
    for tag, add in [
        ("S13B-61: + LiqVeto(>50k 10s)",           dict(liq_veto_usd=50000.0)),
        ("S13B-62: + SpotFlowImb(c=0.12)",         dict(c_spot_flow=0.12)),
        ("S13B-63: + LiqVeto(50k) + SpotFlow(.12)",dict(liq_veto_usd=50000.0, c_spot_flow=0.12)),
    ]:
        report_line(tag, ev6({**win_kw, **add}, 120), b6)

    print("\n================ ROUND S13C: +-15% PERTURBATION GATE ON S13-10 & S13-2 (ALL 111.9h!) ================", flush=True)
    for cname, kw, cd in [
        ("S13-10: Perp44+binEx(.15) ch=.12 .75/8 c120", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0), 120),
        ("S13-2:  Perp50(.12/.20/.50/.14) ch=.12 .75/8 c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0), 180),
        ("S13-15: Perp44+binEx(.15) ch=.12 .95/8 c90 (Sniper)", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.95, min_lead_bps=8.0), 90),
    ]:
        rb = evA(kw, cd)
        print(f"\n--- Perturbation on {cname} ---")
        report_line("BASE", rb, bA)
        pwrs = []
        plist = [k for k in ("score_thr", "min_lead_bps", "w_perp", "c_chase10", "c_bin_excess") if kw.get(k, 0.0) > 0]
        for p in plist + ["cd"]:
            for mult in (0.85, 1.15):
                kw2 = dict(kw)
                cd2 = cd
                if p == "cd": cd2 = int(round(cd * mult))
                elif p == "w_perp":
                    wp2 = kw["w_perp"] * mult
                    rem = 0.96 - wp2
                    old_rem = kw["w_lead"] + kw["w_med"] + kw["w_prem"]
                    kw2["w_perp"] = wp2
                    for q in ("w_lead", "w_med", "w_prem"):
                        kw2[q] = kw[q] * rem / old_rem
                else:
                    kw2[p] = round(kw[p] * mult, 4)
                rp = evA(kw2, cd2)
                pwrs.append(rp["wru"])
                report_line(f"  pert {p} x{mult:.2f}", rp, rb)
        md = rb["wru"] - min(pwrs)
        print(f"  => {cname} +-15% GATE: Base WRu={rb['wru']:.2f}% Range=[{min(pwrs):.2f}%, {max(pwrs):.2f}%] MaxDrop={md:+.2f}% PASS(<=0.80%)={md <= 0.80}", flush=True)

    print(f"\nCompleted Round S13 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
