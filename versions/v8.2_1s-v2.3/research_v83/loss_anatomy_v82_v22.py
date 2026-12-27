"""
V8.3 / 1s V2.3 Step 1: Deep Forensic Loss Anatomy on V8.2 (86d Pre-Test < 2026-09-09) &
1s V2.2-C7 (Sealed Dev < 1798299812: ALL 111.9h + RICH 40h + 633-DEV 23.5h).

Goal: Uncover EVERY remaining predictable failure mode AND map the exact extreme-tail WR curve
to test whether 80.0%+ real lock-in WR is physically achievable without leakage or overfitting!

STRICT ANTI-SNOOPING:
  - 1s: ONLY reads ts_sec < 1798299812 (sealed Dev)
  - 1m: ONLY reads ts < 2026-09-09 (Pre-Test workspace cache)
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
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from m1_pretest_anatomy import simulate_5slot_v82
from m1_v82_iterations import WS_CACHE, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams
from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features
from s1_v22_rounds_s10_s13 import build_extra633
from s1_v22_rounds_s17_s18 import make_sigs_v22_extended
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


def anatomy_1s_v22():
    print("====================================================================================")
    print("PART A: 1s V2.2-C7 DEEP FORENSIC LOSS ANATOMY (STRICTLY DEV < 1798299812)")
    print("====================================================================================", flush=True)
    core_cols = [
        "ts_sec", "btc_idx", "eth_idx", "btc_prem", "eth_prem",
        "btc_bin_mid", "btc_byb_mid", "btc_okx_mid", "btc_cb_mid", "btc_cb_usd_mid",
        "btc_gate_mid", "btc_kc_mid", "btc_bg_mid", "btc_mexc_mid", "btc_byb_perp_mid", "btc_okx_perp_mid",
        "eth_bin_mid", "eth_byb_mid", "eth_okx_mid", "eth_cb_mid", "eth_cb_usd_mid",
        "eth_gate_mid", "eth_kc_mid", "eth_bg_mid", "eth_mexc_mid", "eth_byb_perp_mid", "eth_okx_perp_mid",
    ]
    df_all, mf = load_1s_dev_dataset(mode="all", keep_cols=core_cols)
    df_rich, _ = load_1s_dev_dataset(mode="rich")

    for pname, df, use_liq in (("ALL-111.9h (no liq)", df_all, False), ("RICH-40h (+Liq50k)", df_rich, True)):
        vec = compute_dynamic_v2_vectorized(df)
        ext = precompute_rich_1s_features(df, vec, None)
        x6 = build_extra633(df, vec) if use_liq else None
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

        # Precompute NEW candidate physical diagnostics (100% causal <= t!)
        ts_arr = df["ts_sec"].to_numpy(dtype=np.int64)
        ts_to_i = {int(t): i for i, t in enumerate(ts_arr)}
        diag = {}
        for a, oa in (("btc", "eth"), ("eth", "btc")):
            d = vec[a]
            e = ext[a]
            sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], np.nan)
            idx_s = pd.Series(df[f"{a}_idx"].to_numpy(dtype=np.float64))
            # 1. Instantaneous 1s, 2s, 3s Binance Index catch-up jump (ODD!)
            r1 = np.log(idx_s / idx_s.shift(1)).fillna(0.0).to_numpy()
            r2 = np.log(idx_s / idx_s.shift(2)).fillna(0.0).to_numpy()
            r3 = np.log(idx_s / idx_s.shift(3)).fillna(0.0).to_numpy()
            r30 = np.log(idx_s / idx_s.shift(30)).fillna(0.0).to_numpy()
            r60 = np.log(idx_s / idx_s.shift(60)).fillna(0.0).to_numpy()

            # 2. Fresh Impulse Velocity vs Fading Basis: d_perp_3s, d_perp_5s, d_med_3s (ODD!)
            ep_s = pd.Series(np.nan_to_num(d["ext_perp"], nan=0.0))
            md_s = pd.Series(np.nan_to_num(d["shadow_med"], nan=0.0))
            d_perp_1s = ep_s.diff(1).fillna(0.0).to_numpy()
            d_perp_3s = ep_s.diff(3).fillna(0.0).to_numpy()
            d_perp_5s = ep_s.diff(5).fillna(0.0).to_numpy()
            d_med_3s  = md_s.diff(3).fillna(0.0).to_numpy()

            # 3. Dual-Perp Unanimity: individual byb_perp_gap vs okx_perp_gap (both debiased!)
            # Approx from raw log(px/idx) - rolling 600s ewm shift(1)
            def _gap(col):
                if col not in df.columns:
                    return np.full(len(df), np.nan)
                lr = np.log(df[col].to_numpy(dtype=np.float64) / np.maximum(df[f"{a}_idx"].to_numpy(dtype=np.float64), 1e-9))
                b = pd.Series(lr).ewm(span=600, min_periods=20).mean().shift(1).fillna(0.0).to_numpy()
                return lr - b
            g_bp = _gap(f"{a}_byb_perp_mid")
            g_op = _gap(f"{a}_okx_perp_mid")
            g_bin = _gap(f"{a}_bin_mid")
            g_byb = _gap(f"{a}_byb_mid")
            g_okx = _gap(f"{a}_okx_mid")
            g_cb  = _gap(f"{a}_cb_usd_mid")

            # 4. Short-vs-Long Volatility Expansion Ratio (rv30 / rv300, strictly EVEN!)
            r1_sq = pd.Series(r1 * r1)
            rv30 = np.sqrt(r1_sq.rolling(30, min_periods=10).mean().to_numpy() * 600.0)
            rv300 = np.sqrt(r1_sq.rolling(300, min_periods=30).mean().to_numpy() * 600.0)
            vol_exp = rv30 / np.maximum(rv300, 1e-5)

            # 5. Cross-asset simultaneous ext_perp (strictly causal <= t!)
            o_perp_snr = np.nan_to_num(vec[oa]["ext_perp"], nan=0.0) / np.maximum(np.nan_to_num(vec[oa]["sig10"], nan=1e-4), 1e-4)

            # 6. Venue count agreeing in sign & dispersion across 4 core venues
            diag[a] = {
                "sig10_bp": sig * 10000.0,
                "r1_bp": r1 * 10000.0, "r2_bp": r2 * 10000.0, "r3_bp": r3 * 10000.0,
                "r30_bp": r30 * 10000.0, "r60_bp": r60 * 10000.0,
                "r1_snr": r1 / np.maximum(sig, 1e-5), "r3_snr": r3 / np.maximum(sig, 1e-5),
                "d_perp_1s_bp": d_perp_1s * 10000.0, "d_perp_3s_bp": d_perp_3s * 10000.0,
                "d_perp_5s_bp": d_perp_5s * 10000.0, "d_med_3s_bp": d_med_3s * 10000.0,
                "perp_bp": np.nan_to_num(d["ext_perp"], nan=0.0) * 10000.0,
                "med_bp": np.nan_to_num(d["shadow_med"], nan=0.0) * 10000.0,
                "prem_bp": np.nan_to_num(d["prem_gap"], nan=0.0) * 10000.0,
                "g_bp_bp": np.nan_to_num(g_bp, nan=0.0) * 10000.0,
                "g_op_bp": np.nan_to_num(g_op, nan=0.0) * 10000.0,
                "g_bin_bp": np.nan_to_num(g_bin, nan=0.0) * 10000.0,
                "g_cb_bp": np.nan_to_num(g_cb, nan=0.0) * 10000.0,
                "perp_diff_bp": np.abs(np.nan_to_num(g_bp, nan=0.0) - np.nan_to_num(g_op, nan=0.0)) * 10000.0,
                "vol_exp": vol_exp,
                "o_perp_snr": o_perp_snr,
                "mom10_snr": e["mom10_snr"],
            }

        # Evaluate baseline V2.2-C7 (`score_thr=0.85, lead=8.0, cd=120`) AND slightly looser pool (`0.75/8`) for larger sample anatomy!
        kw = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12,
                  score_thr=0.75, min_lead_bps=8.0, liq_veto_usd=(50000.0 if use_liq else 0.0))
        sigs = make_sigs_v22_extended(df, vec, ext, x6, **kw)
        res = simulate_1s_5slot(sigs, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=0)
        trades = res["trades"]
        print(f"\n--- [{pname}] V2.2 Pool (.75/8 c120): n={res['n']} ({res['per_day']:.1f}/d) | +1s:{res['wr1']:.1f}% +2s:{res['wr2']:.1f}% | UNB:{res['wru']:.2f}% | slip1:{res['slip1_bp']:+.2f}bp ---", flush=True)

        # Build trade DataFrame with all signed-aligned & even diagnostics!
        rows_t = []
        for tr in trades:
            i = ts_to_i[tr["ts_sec"]]
            a = tr["asset"]
            sgn = 1.0 if tr["direction"] == "LONG" else -1.0
            dd = diag[a]
            min_2perp = min(sgn * dd["g_bp_bp"][i], sgn * dd["g_op_bp"][i])
            max_2perp = max(sgn * dd["g_bp_bp"][i], sgn * dd["g_op_bp"][i])
            rows_t.append({
                "ts": tr["ts_sec"], "asset": a, "abs_sc": abs(tr["score"]),
                "s_lead_bp": sgn * tr["lead_bps"],
                "s_perp_bp": sgn * dd["perp_bp"][i],
                "s_med_bp": sgn * dd["med_bp"][i],
                "s_prem_bp": sgn * dd["prem_bp"][i],
                "s_bin_bp": sgn * dd["g_bin_bp"][i],
                "s_cb_bp": sgn * dd["g_cb_bp"][i],
                "min_2perp_bp": min_2perp,
                "perp_disp_bp": dd["perp_diff_bp"][i],
                "perp_minus_bin_bp": sgn * (dd["perp_bp"][i] - dd["g_bin_bp"][i]),
                "s_r1_bp": sgn * dd["r1_bp"][i],
                "s_r3_bp": sgn * dd["r3_bp"][i],
                "s_r30_bp": sgn * dd["r30_bp"][i],
                "s_r60_bp": sgn * dd["r60_bp"][i],
                "s_d_perp_1s": sgn * dd["d_perp_1s_bp"][i],
                "s_d_perp_3s": sgn * dd["d_perp_3s_bp"][i],
                "s_d_perp_5s": sgn * dd["d_perp_5s_bp"][i],
                "s_d_med_3s": sgn * dd["d_med_3s_bp"][i],
                "sig10_bp": dd["sig10_bp"][i],
                "vol_exp": dd["vol_exp"][i],
                "s_o_perp_snr": sgn * dd["o_perp_snr"][i],
                "s_mom10_snr": sgn * dd["mom10_snr"][i],
                "w0": tr["w0"], "w1": tr["w1"], "w2": tr["w2"], "wu": tr["wu"],
                "slip1": tr["slip1_bp"], "slip2": tr["slip2_bp"],
                "hour": (tr["ts_sec"] // 3600) % 24,
            })
        tdf = pd.DataFrame(rows_t)

        # Print tertile / quantile WR_unb & slip1 breakdown for EVERY physical hypothesis!
        print(f"  {'Feature':20s} | {'Q1 (Low 33%)':26s} | {'Q2 (Mid 33%)':26s} | {'Q3 (High 33%)':26s} | Spread(Q3-Q1)")
        for col in (
            "abs_sc", "s_lead_bp", "s_perp_bp", "min_2perp_bp", "perp_disp_bp", "perp_minus_bin_bp",
            "s_prem_bp", "s_cb_bp", "s_r1_bp", "s_r3_bp", "s_r30_bp", "s_r60_bp",
            "s_d_perp_1s", "s_d_perp_3s", "s_d_perp_5s", "s_d_med_3s",
            "sig10_bp", "vol_exp", "s_o_perp_snr", "s_mom10_snr",
        ):
            v = tdf[col].to_numpy()
            if np.nanstd(v) < 1e-9:
                continue
            q33, q66 = np.nanpercentile(v, [33.3, 66.7])
            g1 = tdf[v <= q33]
            g2 = tdf[(v > q33) & (v <= q66)]
            g3 = tdf[v > q66]
            def _fmt(g):
                return f"{g['wu'].mean()*100:5.1f}% (n={len(g):3d} sl={g['slip1'].mean():+4.1f})" if len(g) else "-"
            sp = (g3["wu"].mean() - g1["wu"].mean()) * 100.0 if (len(g1) and len(g3)) else 0.0
            print(f"  {col:20s} | {_fmt(g1):26s} | {_fmt(g2):26s} | {_fmt(g3):26s} | {sp:+6.2f}%")

        # Also check Asset (BTC vs ETH) & Extreme Score Tail (abs_sc >= 0.85, 1.0, 1.2, 1.4, 1.6, 1.8)
        print("  --- Asset Split ---")
        for a in ("btc", "eth"):
            ga = tdf[tdf["asset"] == a]
            print(f"    {a.upper()}: n={len(ga):3d} | +1s:{ga['w1'].mean()*100:5.1f}% +2s:{ga['w2'].mean()*100:5.1f}% | UNB:{ga['wu'].mean()*100:5.2f}% | slip1:{ga['slip1'].mean():+4.2f}bp")
        print("  --- Extreme Score Tail ---")
        for thr in (0.75, 0.85, 0.95, 1.05, 1.20, 1.40, 1.60, 1.80):
            gt = tdf[tdf["abs_sc"] >= thr]
            if len(gt) >= 5:
                print(f"    |score|>={thr:4.2f}: n={len(gt):3d} ({len(gt)/((e_ts-s_ts)/86400):4.1f}/d) | +1s:{gt['w1'].mean()*100:5.1f}% +2s:{gt['w2'].mean()*100:5.1f}% | UNB:{gt['wu'].mean()*100:5.2f}% | slip1:{gt['slip1'].mean():+4.2f}bp")


def anatomy_1m_v82_tail():
    print("\n====================================================================================")
    print("PART B: 1m V8.2 EXTREME-TAIL & CONFLUENCE ANATOMY (86d PRE-TEST < 2026-09-09)")
    print("====================================================================================", flush=True)
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_vol2 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_vol2["ts_pt"]
    pt = f_vol2["pt_mask"]

    # Collect per-bar V8.2 probabilities + ALL strictly-EVEN epistemic/regime/confluence features on Pre-Test!
    st, sd = make_streams(ws, f_vol2, alpha=0.50, horizons=(10, 30), veto=-0.15)
    # 1. Extreme-tail confidence sweep (td & fixed floor from 0.585 up to 0.72!)
    print("--- 1m V8.2 Extreme-Tail Sniper Curve (5-slot FIFO, 10/30m, Pre-Test 86d) ---")
    print(f"  {'Floor / Mode':34s} | {'n':>4s} ({'/d':>5s} {'L%':>5s}) | {'0bp':>6s} | {'+1bp':>6s} ({'ROI':>7s}, {'EV/d':>7s}) | {'+2.8bp':>6s} | {'minBlk':>6s}")
    for tag, fl, td, veto in [
        ("V8.2 Base (td=70 fl=.585 v=-.15)",   0.585, 70,  -0.15),
        ("V8.2 High (td=40 fl=.595 v=-.15)",   0.595, 40,  -0.15),
        ("V8.2 Snip (td=25 fl=.610 v=-.15)",   0.610, 25,  -0.15),
        ("V8.2 Snip (td=15 fl=.625 v=-.15)",   0.625, 15,  -0.15),
        ("V8.2 Snip (td=10 fl=.640 v=-.15)",   0.640, 10,  -0.15),
        ("V8.2 Ultr (td=6  fl=.660 v=-.15)",   0.660, 6,   -0.15),
        ("V8.2 Ultr (td=3  fl=.680 v=-.15)",   0.680, 3,   -0.15),
        ("V8.2 +Pos1sConfl (v>=+0.20, .595)",  0.595, 70,  +0.20),
        ("V8.2 +Pos1sConfl (v>=+0.40, .595)",  0.595, 70,  +0.40),
        ("V8.2 +Pos1sConfl (v>=+0.60, .585)",  0.585, 70,  +0.60),
        ("V8.2 +Pos1sConfl (v>=+0.80, .585)",  0.585, 70,  +0.80),
        ("V8.2 +Pos1sConfl (v>=+1.00, .585)",  0.585, 70,  +1.00),
    ]:
        st_x, sd_x = make_streams(ws, f_vol2, alpha=0.50, horizons=(10, 30), veto=veto)
        r = eval_purged_8blocks(st_x, ts_pt, sd_x, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
        print(f"  {tag:34s} | {r['n']:4d} ({r['per_day']:4.1f}/d {r['long_pct']:4.1f}%) | {r['wr0']:5.2f}% | {r['wrs']:5.2f}% ({r['rois']:+6.2f}%, {r['ev_day_s']:+5.1f}U/d) | {r['wr_28bp']:5.2f}% | {r['min_blk_wr']:5.1f}%", flush=True)

    # 2. Dissect V8.2 Base trades by ALL strictly-EVEN epistemic, cross-horizon, cross-asset & confluence factors!
    r_base = eval_purged_8blocks(st, ts_pt, sd, adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    rows_m = []
    # Map m8 cols: 0:abs_zu, 1:sqrt, 2:fam_cv, 3:fam_agree, 4:lin_nl_gap, 5:xh_10, 6:xh_30, 7:xasset, 8:spoof
    for tr in r_base["trades"]:
        m_i, _, sym, h, is_l, conf, w0, w1, pay = tr
        sk = "E" if sym.startswith("ETH") else "B"
        sgn = 1.0 if is_l == 1 else -1.0
        idx_full = np.flatnonzero(pt)[m_i]
        m9 = ws["m8"][h][sk][idx_full]
        ex = ws["even_extra"][sk]
        sh = float(ws["sh_full"][sk][idx_full])
        rows_m.append({
            "h": h, "sym": sym, "conf": conf, "w0": w0, "w1": w1, "pay": pay,
            "fam_cv": float(m9[2]), "fam_agree": float(m9[3]), "lin_nl_gap": float(m9[4]),
            "xh_10": float(m9[5]), "xh_30": float(m9[6]), "xasset": float(m9[7]), "spoof": float(m9[8]),
            "iv_rv": float(ex["iv_rv"][idx_full]), "log_sig10": float(ex["log_sig10"][idx_full]),
            "g7_disp": float(ex["g7_disp"][idx_full]), "jump1s": float(ex["jump1s"][idx_full]),
            "s_shadow": sgn * sh,
        })
    mdf = pd.DataFrame(rows_m)
    print(f"\n--- 1m V8.2 Base Trade Anatomy (n={len(mdf)}, +1bp WR={mdf['w1'].mean()*100:.2f}%) ---")
    print(f"  {'Feature':16s} | {'Low 25%':22s} | {'Mid 50%':22s} | {'Top 25%':22s} | Spread(Q4-Q1)")
    for col in ("conf", "s_shadow", "fam_agree", "fam_cv", "lin_nl_gap", "xh_10", "xh_30", "xasset", "iv_rv", "log_sig10", "g7_disp", "jump1s", "spoof"):
        v = mdf[col].to_numpy()
        q25, q75 = np.nanpercentile(v, [25, 75])
        g1 = mdf[v <= q25]
        g2 = mdf[(v > q25) & (v <= q75)]
        g3 = mdf[v > q75]
        f = lambda g: f"{g['w1'].mean()*100:5.2f}% (n={len(g):4d})" if len(g) else "-"
        sp = (g3["w1"].mean() - g1["w1"].mean()) * 100.0 if (len(g1) and len(g3)) else 0.0
        print(f"  {col:16s} | {f(g1):22s} | {f(g2):22s} | {f(g3):22s} | {sp:+6.2f}%")


if __name__ == "__main__":
    t0 = time.time()
    anatomy_1s_v22()
    anatomy_1m_v82_tail()
    print(f"\nCompleted Step 1 Forensic Anatomy in {time.time()-t0:.1f}s")
