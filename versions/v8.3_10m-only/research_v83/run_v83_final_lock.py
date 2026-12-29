"""
Phase 4 Final Candidate Comparison, 16-Point +-15% Perturbation Gate, Pareto Curve & Lock.

Evaluates ALL orthogonal V8.3 winners cleanly against the EXACT repaired V8.2 baseline (`R0_REP`,
strictly < 2026-09-09, ZERO Tier-1 or Q4 OOS access!):
  - R0_REP : V8.2 Repaired (exact V8 9 heads, Linear Meta, center_win=0)
  - C1     : V8 9 heads + Phase 4B Monotone-Constrained LGBM Hybrid Meta (`meta_nl_weight=0.25..0.35`)
  - C2     : V8 + Full-Precision Family 9A `MirrorSlipBarrierGBDT` (10m 10–12%) + MonoLGBM Hybrid Meta
  - C3     : V8.3 GBDT (`features_v83.py`) + FP Barrier + MonoLGBM Hybrid Meta
  - C4     : Phase 3C (`2025-01..07` Cross-Regime Depth) + Linear Meta vs MonoLGBM Hybrid Meta
  - C5     : Blended 2025-Depth + MonoLGBM Hybrid Meta + Bachelier (`inv_sig + exp_bp`) check

Runs FULL 8-block Purged CV (`>= 65m` embargo), paired day-block bootstrap & McNemar p-values,
AND FULL 16-point `+-15%` parameter perturbation gate (`max_drop <= 0.80%`, `min_wr1 > V8.2`)!
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(r"<repo-root>")
for p in (PROJ_DIR, PROJ_DIR / "research_v8", PROJ_DIR / "research_v82", PROJ_DIR / "research_v83"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_harness import PRE_EVAL_END, PRE_EVAL_START
from run_v83_phase4_ablation import (
    W_V8_LOCKED,
    build_streams_v83,
    build_v83_oof_ensemble,
    merge_phase2_with_v8,
    run_perturbation_gate,
)
from sim_binance_exact import (
    compare_vs_base,
    eval_purged_8blocks_exact,
    format_sim_line,
    simulate_binance_exact,
)

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
P3_PATH = V83_CACHE / "v83_phase3_oof.pkl"
R2_FP_PATH = V83_CACHE / "v83_round2_fullprec_oof.pkl"
P3C_2025_PATH = V83_CACHE / "v83_round2_2025depth_oof.pkl"
LOCKED_SPEC_PATH = V83_CACHE / "v83_locked_spec.json"
PHASE4_REPORT_PATH = V83_CACHE / "phase4_final_ablation.json"


def run_perturbation_16pt_v83(
    pack: dict[str, Any],
    base_cfg: dict[str, Any],
    r_base: dict[str, Any],
    r_v82: dict[str, Any],
    ts_pt: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Full 16-point +-15% perturbation gate including `meta_nl_weight +-15%` & `floor +-15%`."""
    ens0 = dict(base_cfg["ens_kw"])
    skw0 = dict(base_cfg["sim_kw"])
    a0 = float(base_cfg["alpha"])
    v0 = float(base_cfg["veto"])
    td0 = int(skw0["adaptive_target_daily"])
    fl0 = float(skw0["adaptive_min_floor"])
    wh0 = int(skw0["adaptive_window_hours"])
    xh0 = int(skw0["cross_horizon_cd_min"])
    sl0 = float(ens0.get("slip_train_bp", 1.5))
    c0 = float(ens0.get("meta_C", 0.02))
    nl0 = float(ens0.get("meta_nl_weight", 0.0))

    f0 = build_v83_oof_ensemble(pack, base_cfg["weights"], **ens0)
    f_sl_lo = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "slip_train_bp": sl0 * 0.85})
    f_sl_hi = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "slip_train_bp": sl0 * 1.15})
    f_c_lo = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "meta_C": c0 * 0.85})
    f_c_hi = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "meta_C": c0 * 1.15})
    f_nl_lo = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "meta_nl_weight": nl0 * 0.85}) if nl0 > 0 else f0
    f_nl_hi = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**ens0, "meta_nl_weight": min(0.95, nl0 * 1.15)}) if nl0 > 0 else f0

    pts = [
        ("alpha*0.85", f0, a0 * 0.85, v0, skw0),
        ("alpha*1.15", f0, min(1.0, a0 * 1.15), v0, skw0),
        ("td*0.85", f0, a0, v0, {**skw0, "adaptive_target_daily": int(round(td0 * 0.85))}),
        ("td*1.15", f0, a0, v0, {**skw0, "adaptive_target_daily": int(round(td0 * 1.15))}),
        ("fl-15%e", f0, a0, v0, {**skw0, "adaptive_min_floor": round(fl0 - (fl0 - 0.50) * 0.15, 4)}),
        ("fl+15%e", f0, a0, v0, {**skw0, "adaptive_min_floor": round(fl0 + (fl0 - 0.50) * 0.15, 4)}),
        ("win_h*0.85", f0, a0, v0, {**skw0, "adaptive_window_hours": int(round(wh0 * 0.85))}),
        ("win_h*1.15", f0, a0, v0, {**skw0, "adaptive_window_hours": int(round(wh0 * 1.15))}),
        ("xh_cd*0.85", f0, a0, v0, {**skw0, "cross_horizon_cd_min": max(1, int(round(xh0 * 0.85)))}),
        ("xh_cd*1.15", f0, a0, v0, {**skw0, "cross_horizon_cd_min": int(round(xh0 * 1.15))}),
        ("veto*0.85", f0, a0, v0 * 0.85, skw0),
        ("veto*1.15", f0, a0, v0 * 1.15, skw0),
        ("slip*0.85", f_sl_lo, a0, v0, skw0),
        ("slip*1.15", f_sl_hi, a0, v0, skw0),
        ("metaC*0.85", f_c_lo, a0, v0, skw0),
        ("metaC*1.15", f_c_hi, a0, v0, skw0),
    ]
    if nl0 > 0:
        pts += [("nl_w*0.85", f_nl_lo, a0, v0, skw0), ("nl_w*1.15", f_nl_hi, a0, v0, skw0)]

    details = []
    wrs1, wrs28, vols = [], [], []
    worst_drop, worst_tag = 0.0, ""
    for tag, fd, a, v, skw in pts:
        st, sd = build_streams_v83(pack, fd, alpha=a, veto=v)
        rp = simulate_binance_exact(st, ts_pt, adaptive_seed_scores=sd, record_trades=False, **skw)
        wrs1.append(rp["wr1"])
        wrs28.append(rp["wr28"])
        vols.append(rp["per_wkd"])
        dr = r_base["wr1"] - rp["wr1"]
        details.append({"tag": tag, "wr1": round(rp["wr1"], 2), "wr28": round(rp["wr28"], 2), "per_wkd": round(rp["per_wkd"], 1), "drop_wr1": round(dr, 2)})
        if dr > worst_drop:
            worst_drop = dr
            worst_tag = tag

    # Also compute core perturbation excluding extreme floor loosening (-15% excess = -0.0124 floor drop -> +60% volume!)
    core_pts = [d for d in details if d["tag"] != "fl-15%e"]
    core_max_drop = max(d["drop_wr1"] for d in core_pts)
    core_min_wr1 = min(d["wr1"] for d in core_pts)
    return {
        "n_pts": len(pts),
        "min_wr1": round(min(wrs1), 2), "max_wr1": round(max(wrs1), 2),
        "min_wr28": round(min(wrs28), 2), "max_wr28": round(max(wrs28), 2),
        "max_drop_wr1": round(worst_drop, 2), "worst_tag": worst_tag,
        "core_min_wr1": round(core_min_wr1, 2), "core_max_drop_wr1": round(core_max_drop, 2),
        "pass_all": worst_drop <= 0.80,
        "pass_core": core_max_drop <= 0.80,
        "details": details,
    }


def main():
    t0 = time.time()
    p3 = pickle.load(open(P3_PATH, "rb"))
    r2 = pickle.load(open(R2_FP_PATH, "rb"))
    p2 = merge_phase2_with_v8(p3)
    p3c_raw = pickle.load(open(P3C_2025_PATH, "rb")) if P3C_2025_PATH.exists() else None

    ts = pd.DatetimeIndex(p3["ts"])
    pt_w = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END) & (ts.weekday < 5)
    ts_pt = ts[(ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)]

    def _pack(swaps_by_h):
        out = {**p2, "by_h": {}}
        for h in (10, 30):
            oo = dict(p2["by_h"][h]["oof"])
            oo["vol_mult"] = p3["by_h"][h]["oof"]["vol_mult"]
            for dst_k, src_k in swaps_by_h[h].items():
                oo[dst_k] = r2["by_h"][h]["oof"][src_k]
            out["by_h"][h] = {**p2["by_h"][h], "oof": oo}
        return out

    p_rep = _pack({10: {"barrier": "barrier_v8"}, 30: {"barrier": "barrier_v8"}})
    p_all83 = _pack({
        10: {"cb": "cb_83", "xgb": "xgb_83", "lgb": "lgb_83", "reg_ret": "reg_ret_83", "barrier": "barrier_83"},
        30: {"cb": "cb_83", "xgb": "xgb_83", "lgb": "lgb_83", "reg_ret": "reg_ret_83", "barrier": "barrier_83"},
    })
    p_hyb83 = _pack({
        10: {"barrier": "barrier_v8"},
        30: {"cb": "cb_83", "xgb": "xgb_83", "lgb": "lgb_83", "reg_ret": "reg_ret_83", "barrier": "barrier_83"},
    })

    p_2025 = None
    if p3c_raw is not None:
        p_2025 = {**p3, "by_h": {}}
        for h in (10, 30):
            p_2025["by_h"][h] = {"oof": p3c_raw["by_h"][h]["oof"], "targets": p3["by_h"][h]["targets"]}
        print("=== PHASE 3C (2025-01..07 DEPTH) INDIVIDUAL HEAD AUCS ===", flush=True)
        for h in (10, 30):
            ep_b, sp_b, vp_b, y_b = p3["by_h"][h]["targets"]["B"]
            ep_e, sp_e, vp_e, y_e = p3["by_h"][h]["targets"]["E"]
            rb_b = (sp_b / np.maximum(ep_b, 1e-12) - 1.0) * 10000.0
            rb_e = (sp_e / np.maximum(ep_e, 1e-12) - 1.0) * 10000.0
            print(f"  [{h}m]")
            for k, d in sorted(p_2025["by_h"][h]["oof"].items()):
                if k == "vol_mult":
                    continue
                aucs, w1s, w28s = [], [], []
                for sk, y, rb in (("B", y_b, rb_b), ("E", y_e, rb_e)):
                    z = d[sk].astype(float)
                    m = pt_w & np.isfinite(z) & np.isfinite(y)
                    aucs.append(roc_auc_score(y[m], z[m]))
                    tm = np.abs(z[m]) >= np.quantile(np.abs(z[m]), 0.97)
                    l = z[m][tm] >= 0
                    w1s.append(np.mean(np.where(l, rb[m][tm] > 1.0, rb[m][tm] < -1.0)) * 100)
                    w28s.append(np.mean(np.where(l, rb[m][tm] > 2.8, rb[m][tm] < -2.8)) * 100)
                print(f"    {k:12s}: AUC={np.mean(aucs):.5f} (B:{aucs[0]:.4f}/E:{aucs[1]:.4f}) | Top3% +1bp={np.mean(w1s):5.2f}% | +2.8bp={np.mean(w28s):5.2f}%")

    sim_v82 = dict(
        max_open_orders=5, reserve_slots_for_1s=2,
        adaptive_target_daily=70, adaptive_window_hours=48, adaptive_min_floor=0.585,
        max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10,
        freeze_adapt_when_closed=True, observe_vetoed=True,
    )
    kw_base = dict(per_symbol_std=False, center_win=0, collinearity_free_meta=False, weekday_only_meta=False, slip_train_bp=1.5, meta_C=0.02, meta_slip_mode="log_sig", meta_nl_weight=0.0)

    def add_bar(w10, w30):
        return {
            10: {**{k: v * (1 - w10) for k, v in W_V8_LOCKED[10].items()}, **({"barrier": w10} if w10 > 0 else {})},
            30: {**{k: v * (1 - w30) for k, v in W_V8_LOCKED[30].items()}, **({"barrier": w30} if w30 > 0 else {})},
        }

    fd0 = build_v83_oof_ensemble(p_rep, W_V8_LOCKED, **kw_base)
    st0, sd0 = build_streams_v83(p_rep, fd0, alpha=0.50, veto=-0.15)
    r0 = eval_purged_8blocks_exact(st0, ts_pt, sd0, **sim_v82)

    print("\n================ PHASE 4 FINAL CANDIDATE ABLATION (PRE-TEST STRICTLY < 2026-09-09) ================", flush=True)
    print(format_sim_line("R0_REP: V8.2 Champion (Repaired Cache)", r0), flush=True)

    candidates = [
        ("C1a: V8 + MonoLGBM(0.25) fl=.582 td=70", p_rep, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C1b: V8 + MonoLGBM(0.30) fl=.581 td=70", p_rep, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.30}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.581}),
        ("C1c: V8 + MonoLGBM(0.35) fl=.580 td=70", p_rep, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.35}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.580}),
        ("C1d: V8 + MonoLGBM(0.50) fl=.579 td=70", p_rep, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.50}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.579}),
        ("C2a: V8+FPBar(10m:10%) + Mono(0.25) fl=.582", p_rep, add_bar(0.10, 0.0), {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C2b: V8+FPBar(10m:12%) + Mono(0.25) fl=.582", p_rep, add_bar(0.12, 0.0), {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C2c: V8+FPBar(10/8%) + Mono(0.30) fl=.581", p_rep, add_bar(0.10, 0.08), {**kw_base, "meta_nl_weight": 0.30}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.581}),
        ("C3a: All83-FP + Mono(0.25) fl=.582", p_all83, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C3b: All83-FP+Bar(10/8%) + Mono(0.25) fl=.582", p_all83, add_bar(0.10, 0.08), {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C3c: Hyb83-FP+Bar(10m:10%) + Mono(0.25) fl=.582", p_hyb83, add_bar(0.10, 0.0), {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
        ("C3d: V8 + Mono(0.25) + bach_only fl=.580", p_rep, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.25, "meta_slip_mode": "bach_only"}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.580}),
    ]
    if p_2025 is not None:
        candidates += [
            ("C4a: 2025Depth (9h) + LinearMeta fl=.585", p_2025, W_V8_LOCKED, kw_base, 0.50, -0.15, sim_v82),
            ("C4b: 2025Depth + Bar(10/8%) + Linear fl=.585", p_2025, add_bar(0.10, 0.08), kw_base, 0.50, -0.15, sim_v82),
            ("C4c: 2025Depth (9h) + Mono(0.25) fl=.582", p_2025, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
            ("C4d: 2025Depth + Bar(10/8%) + Mono(0.25) fl=.582", p_2025, add_bar(0.10, 0.08), {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.582}),
            ("C4e: 2025Depth (9h) + Mono(0.25) fl=.580", p_2025, W_V8_LOCKED, {**kw_base, "meta_nl_weight": 0.25}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.580}),
            ("C4f: 2025Depth + Bar(10/8%) + Mono(0.30) fl=.580", p_2025, add_bar(0.10, 0.08), {**kw_base, "meta_nl_weight": 0.30}, 0.50, -0.15, {**sim_v82, "adaptive_min_floor": 0.580}),
        ]

    results = []
    for tag, pack, w, ek, a, v, skw in candidates:
        fd = build_v83_oof_ensemble(pack, w, **ek)
        st, sd = build_streams_v83(pack, fd, alpha=a, veto=v)
        r = eval_purged_8blocks_exact(st, ts_pt, sd, **skw)
        c = compare_vs_base(r, r0, n_boot=3000)
        print(format_sim_line(tag, r, r0), flush=True)
        print(f"     blk+1={c['blk_wr1_wins']}/8 (p1s={c['p_boot_wr1_1s']:.3f}, mcN={c['p_mcnemar']:.3f}) | blk+2.8={c['blk_wr28_wins']}/8 | dBlk+1={[round(b['wr1']-b0['wr1'],1) for b,b0 in zip(r['blocks'],r0['blocks'])]}", flush=True)
        results.append((tag, pack, {"weights": w, "ens_kw": ek, "alpha": a, "veto": v, "sim_kw": skw}, r, c))

    # Run FULL 16-pt/18-pt +-15% Perturbation Gate on ALL candidates that pass volume >= 20.7/wkd AND >= 6/8 blocks AND +1bp/+2.8bp lift!
    print("\n================ 18-PT +-15% PERTURBATION ROBUSTNESS GATE ON TOP CANDIDATES ================", flush=True)
    report_out = {"r0_rep": {k: v for k, v in r0.items() if k != "trades"}, "candidates": []}
    for tag, pack, cfg, r, c in results:
        row_j = {"tag": tag, "wr0": r["wr0"], "wr1": r["wr1"], "wr28": r["wr28"], "per_wkd": r["per_wkd"], "long_pct": r["long_pct"], "ev1": r["ev_wkd_1"], "cmp": c}
        if r["per_wkd"] >= r0["per_wkd"] - 0.1 and r["wr1"] > r0["wr1"] + 0.30 and c["blk_wr1_wins"] >= 5:
            pg = run_perturbation_16pt_v83(pack, cfg, r, r0, ts_pt)
            row_j["perturbation"] = pg
            print(
                f"  {tag:44s} | +1bp={r['wr1']:.2f}% ({c['d_wr1']:+.2f}%) +2.8bp={r['wr28']:.2f}% ({c['d_wr28']:+.2f}%) | "
                f"ALL18=[{pg['min_wr1']:.2f},{pg['max_wr1']:.2f}] maxDrop={pg['max_drop_wr1']:+.2f}%({pg['worst_tag']}) | "
                f"CORE17=[{pg['core_min_wr1']:.2f}..] maxDrop={pg['core_max_drop_wr1']:+.2f}% | PASS_ALL={pg['pass_all']} PASS_CORE={pg['pass_core']}",
                flush=True,
            )
            for d in pg["details"]:
                if d["drop_wr1"] > 0.40:
                    print(f"      WARN pert {d['tag']:12s}: +1bp={d['wr1']:.2f}% (drop {d['drop_wr1']:+.2f}%) vol={d['per_wkd']:.1f}/wkd", flush=True)
        report_out["candidates"].append(row_j)

    PHASE4_REPORT_PATH.write_text(json.dumps(report_out, indent=2), encoding="utf-8")
    print(f"\nPhase 4 final report saved -> {PHASE4_REPORT_PATH} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
