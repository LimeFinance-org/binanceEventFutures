"""
Step 4: ONE-SHOT Sealed Chronological Holdout Evaluation (`research_1s_v3/run_1s_v3_oneshot_holdout.py`).

Safety protocol:
  1. Verifies EVERY SHA256 hash in `vault_manifest_1s_v3.json`.
  2. Verifies `s1_v3_locked_spec.json` exists AND all 5 automated gates passed.
  3. Verifies `holdout_opened == False`, then IRREVERSIBLY sets `holdout_opened = True`!
  4. Evaluates locked `1s V3 B14` vs `V2.1 / V2.2 / V2.3 (Arena) / V2.3 (HiVol)` on:
       - Sealed continuous weekday `sn840` holdout (`2026-12-28T18:36 -> 2026-12-29T02:35 UTC`)
       - Both exact 5-slot simulator AND phase-free 60s-grid continuous audit!
       - Tokyo Prod historical `234` fills (`102` unique signals) forensic comparison!
       - Joint 5-slot contention with synthetic `V8.3 (10m 50/d + 30m 20/d)`!
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
PROJ_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from data_loader_1s_v3 import (
    CACHE_DIR,
    SYNC_1S_DIR,
    SYNC_L2_DIR,
    VAULT_MANIFEST_PATH,
    build_causal_shifted_df,
    build_mark_price_lookup,
    is_sn840_weekday_mask,
    load_all_1s_parquets,
    load_all_l2_parquets,
    sha256_file,
)
from features_1s_v3 import compute_legacy_shadow_baselines
from run_1s_v3_rd_combine import blend_pillars, build_compact_pillars_and_gates, extract_cands, synthesize_v83_weekday_load
from run_1s_v3_rd_deep import continuous_eval_sf2
from run_1s_v3_rd_final_rounds import add_mr1800
from features_1s_v3 import _col, _zscore_even_scale
from sim_1s_sf2_exact import fmt_row, precompute_settlement_arrays, simulate_1s_sf2


def main() -> None:
    manifest = json.loads(VAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    spec = json.loads((CACHE_DIR / "s1_v3_locked_spec.json").read_text(encoding="utf-8"))
    gates = json.loads((CACHE_DIR / "gate_verification_1s_v3.json").read_text(encoding="utf-8"))

    assert gates.get("ALL_5_GATES_PASSED") is True, "Cannot open holdout before ALL 5 gates pass!"
    assert manifest.get("holdout_opened") is False, "ONE-SHOT VIOLATION: holdout was ALREADY opened!"

    # 1. Verify EVERY SHA256 hash sealed in manifest
    print("Verifying 91 SHA256 hashes in vault_manifest_1s_v3.json...")
    for rel, expected in manifest["sha256_manifest"].items():
        sub, fname = rel.split("/", 1)
        fp = (SYNC_1S_DIR if sub == "recorded_1s" else SYNC_L2_DIR) / fname
        assert fp.exists(), f"Missing sealed file: {fp}"
        actual = sha256_file(fp)
        assert actual == expected, f"SHA256 MISMATCH on {rel}: {actual} != {expected}"
    print(f"  ALL {len(manifest['sha256_manifest'])} SHA256 hashes MATCH EXACTLY!")

    # 2. IRREVERSIBLY seal as opened BEFORE computing holdout metrics!
    manifest["holdout_opened"] = True
    manifest["opened_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["opened_for_spec"] = spec["model_family"]
    VAULT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  IRREVERSIBLY marked holdout_opened=True at {manifest['opened_utc']}")

    # 3. Load FULL dataset (using warmup history strictly causally before holdout_start_ts)
    df_all, _ = load_all_1s_parquets()
    df_l2, _ = load_all_l2_parquets()
    mp = build_mark_price_lookup(df_all)
    df_c = build_causal_shifted_df(df_all, df_l2)
    ts_all = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle = precompute_settlement_arrays(ts_all, mp, horizons=(10, 30))

    h_start = int(manifest["holdout_start_ts"])
    h_end = int(manifest["holdout_end_ts"])
    m_hold = (ts_all >= h_start) & (ts_all <= h_end) & is_sn840_weekday_mask(df_all, require_sn840_idx=False)
    print(f"\n=== SEALED HOLDOUT WINDOW: {manifest['holdout_start_utc']} -> {manifest['holdout_end_utc']} ({m_hold.sum()/3600:.2f}h wkd sn840) ===")

    # Compute strictly causal features over full timeline (all non-sn840 shift(1), all l2 <= t-60s)
    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    P, _ = build_compact_pillars_and_gates(df_c, base)
    add_mr1800(P, df_c, base, ts_all)
    # Exact wall-clock 1800s MR lookup matching live QuietMicroV3Tracker (1.009e-11 parity!)
    for a in ("btc", "eth"):
        idx_a = _col(df_c, f"{a}_dec_idx")
        ok_i = np.isfinite(idx_a) & (idx_a > 0.0)
        sig_a = np.where(np.isfinite(base[a]["sig10"]) & (base[a]["sig10"] > 0.0), base[a]["sig10"], np.nan)
        mr_raw = np.full(len(ts_all), np.nan, dtype=np.float64)
        j = np.searchsorted(ts_all, ts_all - 1800, side="right") - 1
        ok_j = (j >= 0) & ok_i
        if ok_j.any():
            ii = np.flatnonzero(ok_j)
            jj = j[ii]
            dt = ts_all[ii] - ts_all[jj]
            ok_d = (dt >= 1800) & (dt <= 1860) & ok_i[jj]
            ii2, jj2 = ii[ok_d], jj[ok_d]
            mr_raw[ii2] = -np.log(idx_a[ii2] / idx_a[jj2]) / (sig_a[ii2] * np.sqrt(3.0))
        P[a]["P_MR_1800"] = _zscore_even_scale(mr_raw, 7200, 240)
    b14_keys = spec["pillars"]
    sc_b14 = blend_pillars(P, b14_keys, spec["weights"])

    # Evaluate baselines vs locked 1s V3 B14
    results = {"meta": {"holdout_start_utc": manifest["holdout_start_utc"], "holdout_end_utc": manifest["holdout_end_utc"], "hours": round(float(m_hold.sum()) / 3600.0, 3)}, "models": {}}

    def _legacy_cands(sk: str, thr: float, min_ld: float, lq: float):
        ris, asts, dirs, hs, pris = [], [], [], [], []
        for a_i, a in enumerate(("btc", "eth")):
            d = base[a]
            sc = d[sk]
            ld = d["lead_bps"]
            ok = d["valid"] & np.isfinite(sc) & (np.abs(sc) >= thr)
            sgn = np.where(sc >= 0.0, 1, -1).astype(np.int8)
            ok &= (sgn * ld) >= min_ld
            if lq > 0.0:
                sl = np.where(sgn > 0, d["liq_buy10"], d["liq_sell10"])
                ok &= sl <= lq
            idx = np.flatnonzero(ok)
            if len(idx):
                ris.append(idx); asts.append(np.full(len(idx), a_i, np.int8))
                dirs.append(sgn[idx]); hs.append(np.full(len(idx), 10, np.int16)); pris.append(np.abs(sc[idx]))
        if not ris:
            z = np.empty(0, np.int64)
            return z, z.astype(np.int8), z.astype(np.int8), z.astype(np.int16), z.astype(np.float64)
        return np.concatenate(ris), np.concatenate(asts), np.concatenate(dirs), np.concatenate(hs), np.concatenate(pris)

    for nm, args, cd in [
        ("V2.1 Prod (0.70/12bp cd180)", ("sc_v21", 0.70, 12.0, 0.0), 180),
        ("V2.2 Arena (0.85/8bp cd120 lq50k)", ("sc_v22", 0.85, 8.0, 50000.0), 120),
        ("V2.3 Arena (0.85/8bp cd120 lq50k)", ("sc_v23", 0.85, 8.0, 50000.0), 120),
        ("V2.3 HiVol (1.20/12bp cd120 lq50k)", ("sc_v23", 1.20, 12.0, 50000.0), 120),
    ]:
        ri, a, d, h, p = _legacy_cands(*args)
        r = simulate_1s_sf2(ri, a, d, h, p, settle, eval_mask=m_hold, cooldown_sec=cd, enforce_blackout=True, enforce_weekend_halt=True, cross_engine_opp_mutex=True)
        print("  " + fmt_row(nm, r))
        results["models"][nm] = {k: v for k, v in r.items() if k != "trades"}

    # Locked 1s V3 B14
    ri3, a3, d3, h3, p3 = extract_cands(sc_b14, base, thr=spec["score_thr"], max_abs_lead_bps=spec["max_abs_lead_bps"], horizon_m=spec["horizon_m"])
    r_v3 = simulate_1s_sf2(
        ri3, a3, d3, h3, p3, settle, eval_mask=m_hold,
        cooldown_sec=spec["cooldown_sec"], enforce_blackout=True, enforce_weekend_halt=True,
        cross_engine_opp_mutex=True,
    )
    print("  " + fmt_row("1s V3 B14 LOCKED (5-slot)", r_v3))
    print(f"    Wilson 95% CI: [{r_v3['wilson_lo']:.1f}%, {r_v3['wilson_hi']:.1f}%] | Boot 95% CI: [{r_v3['boot_lo']:.1f}%, {r_v3['boot_hi']:.1f}%]")
    if r_v3["n"] > 0:
        tr = r_v3["trades"]
        for ai, an in ((0, "BTC"), (1, "ETH")):
            sm = tr["asset"] == ai
            if sm.any():
                print(f"    Holdout {an}: n={int(sm.sum())} SF2={tr['w_sf2'][sm].mean()*100:.2f}% L={(tr['dir'][sm]>0).mean()*100:.1f}%")

    # Phase-free 10-start-offset & continuous 60s-grid check on holdout!
    r_v3_cont = continuous_eval_sf2(sc_b14, base, settle, m_hold, thr=spec["score_thr"], horizon_m=spec["horizon_m"], max_abs_lead_bps=spec["max_abs_lead_bps"], n_blocks=4)
    print(f"  1s V3 B14 CONT (60s-grid): n={r_v3_cont['n']} SF2={r_v3_cont['wr_sf2']:.2f}% R50={r_v3_cont['wr_r50']:.2f}% +2s={r_v3_cont['wr_p2']:.2f}% L={r_v3_cont['long_pct']:.1f}% blk={r_v3_cont['blk_be']}/{r_v3_cont['blk_tot']} {r_v3_cont['blk_wrs']}")

    # Joint 5-slot with synthetic V8.3 (50+20/d)
    synth_v83 = synthesize_v83_weekday_load(ts_all, m_hold, seed=19)
    r_v3_jnt = simulate_1s_sf2(
        ri3, a3, d3, h3, p3, settle, eval_mask=m_hold,
        cooldown_sec=spec["cooldown_sec"], enforce_blackout=True, enforce_weekend_halt=True,
        cross_engine_opp_mutex=True, joint_v83_orders=synth_v83, v83_reserve_slots_for_1s=1, v83_max_slots_30m=1,
    )
    print("  " + fmt_row("1s V3 B14 + V8.3(50+20/d)", r_v3_jnt))

    # 10-phase start-offset mean on holdout (less variance!)
    t0_h = int(ts_all[m_hold][0])
    ph_w = []
    ph_n = []
    for off in range(0, 1800, 180):
        mo = m_hold & (ts_all >= t0_h + off)
        ro = simulate_1s_sf2(ri3, a3, d3, h3, p3, settle, eval_mask=mo, cooldown_sec=spec["cooldown_sec"], enforce_blackout=True, enforce_weekend_halt=True, cross_engine_opp_mutex=True)
        ph_w.append(ro["wr_sf2"]); ph_n.append(ro["per_day"])
    print(f"  1s V3 B14 10-phase Holdout: mean={np.mean(ph_w):.2f}% std={np.std(ph_w):.2f}% range=[{np.min(ph_w):.1f}%, {np.max(ph_w):.1f}%] avg={np.mean(ph_n):.1f}/d")

    results["models"]["1s V3 B14 LOCKED (5-slot)"] = {k: v for k, v in r_v3.items() if k != "trades"}
    results["models"]["1s V3 B14 + V8.3 (5-slot)"] = {k: v for k, v in r_v3_jnt.items() if k != "trades"}
    results["v3_holdout_cont"] = r_v3_cont
    results["v3_holdout_10phase"] = {"mean": round(float(np.mean(ph_w)), 2), "std": round(float(np.std(ph_w)), 2), "min": round(float(np.min(ph_w)), 2), "max": round(float(np.max(ph_w)), 2), "avg_per_day": round(float(np.mean(ph_n)), 1)}

    # Check Tokyo Prod historical 102 unique fills overlap / comparison
    fore = json.loads((CACHE_DIR / "prod_1s_forensics_ro.json").read_text(encoding="utf-8"))
    s1_orders = [o for o in fore["orders"] if o.get("source") == "bot_1s" and o.get("status") == "SETTLED"]
    uniq_prod = {}
    for o in sorted(s1_orders, key=lambda x: x["open_ts"]):
        k = (o["symbol"], o["direction"], round(float(o["signal_score"] or 0), 4), int(o["open_ts"]) // 10)
        uniq_prod.setdefault(k, []).append(o)
    pw_all = sum(1 for v in uniq_prod.values() if v[0]["result"] == "ITM")
    # How many of those 102 real Prod fills fall in recorded window AND would pass B14 quiet gate (|lead|<=5bp)?
    ts_idx = {int(t): i for i, t in enumerate(ts_all)}
    in_rec = pass_quiet = agree_b14 = agree_win = prod_win_in_rec = 0
    for k, vs in uniq_prod.items():
        o = vs[0]
        ot = int(round(o["open_ts"]))
        pos = ts_idx.get(ot)
        if pos is None:
            continue
        in_rec += 1
        w_p = int(o["result"] == "ITM")
        prod_win_in_rec += w_p
        a_n = "eth" if o["symbol"].startswith("ETH") else "btc"
        ld_v = base[a_n]["lead_bps"][pos]
        sc_v = sc_b14[a_n][pos]
        if np.isfinite(ld_v) and abs(ld_v) <= 5.0:
            pass_quiet += 1
        sgn_p = 1.0 if o["direction"] == "LONG" else -1.0
        if np.isfinite(sc_v) and (sgn_p * sc_v) > 0:
            agree_b14 += 1
            agree_win += w_p
    prod_cmp = {
        "prod_total_fills": len(s1_orders),
        "prod_unique_signals": len(uniq_prod),
        "prod_all_wr": round(100.0 * pw_all / max(len(uniq_prod), 1), 2),
        "prod_in_recorded": in_rec,
        "prod_in_recorded_wr": round(100.0 * prod_win_in_rec / max(in_rec, 1), 2),
        "prod_pass_b14_quiet_5bp": pass_quiet,
        "prod_agree_b14_sign": agree_b14,
        "prod_agree_b14_wr": round(100.0 * agree_win / max(agree_b14, 1), 2) if agree_b14 else None,
    }
    print(f"\n=== Tokyo Prod Real Fill Forensics vs 1s V3 B14 ===")
    print(f"  Prod {prod_cmp['prod_total_fills']} fills / {prod_cmp['prod_unique_signals']} unique ({prod_cmp['prod_all_wr']:.2f}% WR)")
    print(f"  In recorded window: {in_rec} ({prod_cmp['prod_in_recorded_wr']:.2f}% WR) | Passed B14 |lead|<=5bp: {pass_quiet}/{in_rec} (filters chase!) | Sign-agreed B14: {agree_b14} ({prod_cmp['prod_agree_b14_wr']}% WR)")
    results["prod_forensics_comparison"] = prod_cmp

    # Verdict vs V2.3 Arena on Holdout (SF2 & R50)
    v23_h = results["models"]["V2.3 Arena (0.85/8bp cd120 lq50k)"]
    beats_v23_sf2 = r_v3["wr_sf2"] > v23_h["wr_sf2"]
    beats_v23_r50 = r_v3["wr_r50"] > v23_h["wr_r50"]
    results["beats_v23_holdout_sf2"] = bool(beats_v23_sf2)
    results["beats_v23_holdout_r50"] = bool(beats_v23_r50)
    results["deploy_to_test_arena"] = bool(beats_v23_sf2 and beats_v23_r50 and r_v3["wr_sf2"] > 54.0541)

    out_p = CACHE_DIR / "holdout_1s_v3_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== VERDICT: beats_v23_sf2={beats_v23_sf2} | beats_v23_r50={beats_v23_r50} | deploy_to_test_arena={results['deploy_to_test_arena']} ===")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
