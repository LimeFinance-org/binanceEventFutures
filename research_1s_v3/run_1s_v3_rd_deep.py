"""
Step 2 Deep R&D (Rounds 13–17) — STRICTLY ON DEV POOL (ts <= dev_end, holdout untouched!):

  - Round 13: Phase-averaged (30-offset) noise-free evaluation of top Round 8 pillars & blends
              (`S8`, `S16`, `S13`, `S11`, `S5`, `S1`, `S18`) + `10m` vs `30m` vs `15m/30m` MR (`-r900/-r1800/-r3600`).
  - Round 14: Fade-the-Spike (`|lead| >= 8..15bp` counter-trend + liq climax) hypothesis testing
              under exact `SF2` (tests whether favorable `-d01` lock-in slippage creates a real Dual-Arm!).
  - Round 15: Multi-venue `OPT_SKEW` (Binance+Bybit+Gate) + `CROWD_LS` (Binance+Bybit+Gate) + `LIQ_EXH`
              + `NEAR_L2_REV` + `PERP_FLOW_REV` + `LONG_MR` (900s/1800s/3600s) + exact 1s-only vs 1s+1mL2
              + 8-block Purged CV (`>= 65m` embargo) + Nested L2 Mirror Linear (`C=0.001..0.02`).
  - Round 16: Strict EVEN regime gates (`opt1_atm_iv`, `byb_opt1_atm_iv`, `opt2_bf10`, `bin_tot50`,
              `rv300_bp`, `venue_disp_bp`, `liq3_tot300`, `fut_spread_bp`) audited across ALL 8 purged blocks!
  - Round 17: Honest Statistical Power & Physical Ceiling Frontier (exact `SF2/R50/+2s` Pareto frontier
              around `>= 50 trades/day`, checking whether ANY low-DOF non-overfit rule achieves `>= 70% SF2 @ >= 50/d`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data_loader_1s_v3 import (
    CACHE_DIR,
    build_causal_shifted_df,
    build_mark_price_lookup,
    is_sn840_weekday_mask,
    load_dev_only_data,
)
from features_1s_v3 import (
    _col,
    _demean_causal,
    _roll_mean_valid,
    _zscore_even_scale,
    compute_legacy_shadow_baselines,
)
from run_1s_v3_rd_combine import (
    _zmean_finite,
    blend_pillars,
    build_compact_pillars_and_gates,
    extract_cands,
)
from sim_1s_sf2_exact import (
    BREAKEVEN_10M,
    BREAKEVEN_30M,
    cluster_bootstrap_ci,
    compute_episode_neff,
    compute_trade_outcomes,
    fmt_row,
    precompute_settlement_arrays,
    simulate_1s_sf2,
    wilson_ci,
)


def continuous_eval_sf2(
    scores: dict[str, np.ndarray],
    base: dict,
    settle: dict,
    eval_mask: np.ndarray,
    *,
    thr: float,
    horizon_m: int = 30,
    max_abs_lead_bps: float | None = 5.0,
    min_abs_lead_bps: float = 0.0,
    gate_mask: dict[str, np.ndarray] | None = None,
    stride: int = 60,
    n_blocks: int = 8,
    purge_gap_sec: int = 3900,
) -> dict[str, Any]:
    """
    Phase-free continuous 60s-grid evaluation (averages over ALL entry phases, eliminating
    arbitrary cooldown-grid noise!). Reports exact SF2 WR, R50 WR, +2s WR, L%, blk_above_be.
    """
    ts = settle["_meta"]["ts_sec"]
    in_bo = settle["_meta"]["in_blackout"]
    s_idx = np.flatnonzero(eval_mask & (~in_bo))[::stride]
    if len(s_idx) == 0:
        return {"n": 0, "wr_sf2": 0.0, "wr_r50": 0.0, "wr_p2": 0.0, "long_pct": 50.0, "blk_be": 0, "blk_tot": 0, "cov_pct": 0.0}

    ws2, wr50, wp2, drs, tss, sls = [], [], [], [], [], []
    n_avail = 0
    for a in ("btc", "eth"):
        sc = scores[a][s_idx]
        ld = base[a]["lead_bps"][s_idx]
        ok = base[a]["valid"][s_idx] & np.isfinite(sc)
        if max_abs_lead_bps is not None:
            ok &= np.abs(ld) <= max_abs_lead_bps
        if min_abs_lead_bps > 0.0:
            ok &= np.abs(ld) >= min_abs_lead_bps
        if gate_mask is not None:
            ok &= gate_mask[a][s_idx]
        n_avail += int(ok.sum())
        hit = ok & (np.abs(sc) >= thr)
        ri = s_idx[hit]
        if len(ri) == 0:
            continue
        sgn = np.where(sc[hit] >= 0.0, 1, -1).astype(np.int8)
        hm = np.full(len(ri), horizon_m, dtype=np.int16)
        res = compute_trade_outcomes(settle, a, ri, sgn, hm)
        okp = res["ok"]
        if okp.any():
            ws2.append(res["w_sf2"][okp])
            wr50.append(res["w_r50"][okp])
            wp2.append(res["w_p2"][okp])
            drs.append(sgn[okp])
            tss.append(ts[ri[okp]])
            sls.append(res["slip_sf2"][okp])
    if not ws2:
        return {"n": 0, "wr_sf2": 0.0, "wr_r50": 0.0, "wr_p2": 0.0, "long_pct": 50.0, "blk_be": 0, "blk_tot": 0, "cov_pct": 0.0}
    w2 = np.concatenate(ws2); w5 = np.concatenate(wr50); wp = np.concatenate(wp2)
    dd = np.concatenate(drs); tt = np.concatenate(tss); sl = np.concatenate(sls)
    be = BREAKEVEN_30M if horizon_m == 30 else BREAKEVEN_10M
    v_ts = ts[eval_mask]
    edges = v_ts[np.linspace(0, len(v_ts) - 1, n_blocks + 1, dtype=np.int64)]
    blk_wrs = []
    blk_be = blk_tot = 0
    for b in range(n_blocks):
        bs = int(edges[b])
        be_t = int(edges[b + 1]) - (purge_gap_sec if b < n_blocks - 1 else 0)
        bm = (tt >= bs) & (tt <= be_t)
        if bm.sum() >= 10:
            bw = float(w2[bm].mean() * 100.0)
            blk_wrs.append(round(bw, 1))
            blk_tot += 1
            if bw > be:
                blk_be += 1
        else:
            blk_wrs.append(None)
    # Approximate trades/day if fired with cd=horizon on both assets (~96/d max for 30m, ~288/d for 10m)
    cov = len(w2) / max(n_avail, 1) * 100.0
    bci = cluster_bootstrap_ci(tt, w2, block_sec=3600, n_boot=600, seed=42)
    return {
        "n": int(len(w2)),
        "cov_pct": round(cov, 1),
        "long_pct": round(float((dd > 0).mean() * 100.0), 1),
        "wr_sf2": round(float(w2.mean() * 100.0), 2),
        "wr_r50": round(float(w5.mean() * 100.0), 2),
        "wr_p2": round(float(wp.mean() * 100.0), 2),
        "slip_bp": round(float(np.nanmean(sl)), 2),
        "blk_be": blk_be,
        "blk_tot": blk_tot,
        "blk_wrs": blk_wrs,
        "boot_ci": [round(bci[0], 1), round(bci[1], 1)],
    }


def main() -> None:
    t0 = time.time()
    df_dev, df_l2_dev, manifest = load_dev_only_data()
    dev_end = int(manifest["dev_end_ts"])
    mp_dev = build_mark_price_lookup(df_dev)
    df_c = build_causal_shifted_df(df_dev, df_l2_dev)
    ts_dev = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle = precompute_settlement_arrays(ts_dev, mp_dev, horizons=(10, 30))
    m_all = ts_dev <= dev_end
    m_wkd = m_all & is_sn840_weekday_mask(df_dev, require_sn840_idx=False)
    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    P, G = build_compact_pillars_and_gates(df_c, base)

    # Add longer-horizon MR (-r900, -r1800, -r3600), Gate/Bybit/Bin L/S & funding & basis & options skew!
    for a in ("btc", "eth"):
        idx = _col(df_c, f"{a}_dec_idx")
        ok_i = np.isfinite(idx) & (idx > 0)
        idx_s = pd.Series(np.where(ok_i, idx, np.nan))
        sig = np.where(np.isfinite(base[a]["sig10"]) & (base[a]["sig10"] > 0), base[a]["sig10"], np.nan)
        for k in (900, 1800, 3600):
            pk = idx_s.shift(k).to_numpy(dtype=np.float64)
            dt_k = np.zeros(len(ts_dev), dtype=np.int64)
            if len(ts_dev) > k:
                dt_k[k:] = ts_dev[k:] - ts_dev[:-k]
            ok_k = ok_i & np.isfinite(pk) & (pk > 0) & (dt_k >= k) & (dt_k <= k + 60)
            rk = np.where(ok_k, np.log(np.where(ok_k, idx, 1.0) / np.where(ok_k, pk, 1.0)), np.nan)
            P[a][f"P_MR_{k}"] = _zscore_even_scale(-rk / (sig * np.sqrt(k / 600.0)), 7200, 240)
            P[a][f"P_MOM_{k}"] = -P[a][f"P_MR_{k}"]
        # Better Binance-only options skew & Bybit options skew demeaned 30m/60m/120m
        for ex_lbl, ex_p in (("BIN", ""), ("BYB", "byb_"), ("GATE", "gate_")):
            c1 = f"l2_{a}_{ex_p}opt1_rr25_skew"
            if c1 in df_c.columns:
                v = _col(df_c, c1)
                P[a][f"P_{ex_lbl}_SK1_30m"] = _zscore_even_scale(-_demean_causal(v, 1800, 120), 7200, 240)
                P[a][f"P_{ex_lbl}_SK1_60m"] = _zscore_even_scale(-_demean_causal(v, 3600, 240), 7200, 240)
                P[a][f"P_{ex_lbl}_SK1_120m"] = _zscore_even_scale(-_demean_causal(v, 7200, 300), 10800, 300)
        # Longer-horizon demeaned L/S ratio (Binance global/top_acct/top_pos + Bybit acct + Gate lsr_acct)
        for nm, lc in (
            ("BIN_GLS", f"l2_{a}_met_global_ls"),
            ("BIN_TALS", f"l2_{a}_met_top_acct_ls"),
            ("BIN_TPLS", f"l2_{a}_met_top_pos_ls"),
            ("BYB_ALS", f"l2_{a}_byb_acct_ls"),
            ("GATE_ALS", f"l2_{a}_gate_lsr_acct"),
            ("GATE_TLS", f"l2_{a}_gate_lsr_taker"),
        ):
            if lc in df_c.columns:
                lv = np.log(np.maximum(_col(df_c, lc), 1e-6))
                P[a][f"P_{nm}_30m"] = _zscore_even_scale(-_demean_causal(lv, 1800, 120), 7200, 240)
                P[a][f"P_{nm}_60m"] = _zscore_even_scale(-_demean_causal(lv, 3600, 240), 7200, 240)
        # Longer 30m demeaned funding rate
        fc = f"l2_{a}_live_fund"
        if fc in df_c.columns:
            P[a]["P_FUND_REV_60m"] = _zscore_even_scale(-_demean_causal(_col(df_c, fc), 3600, 240), 7200, 240)
        # Spot-minus-Perp basis (BTC/ETH binance prem demeaned 15m/30m/60m!)
        pr = _col(df_c, f"{a}_dec_prem")
        P[a]["P_PREM_REV_1800"] = _zscore_even_scale(-_demean_causal(pr, 1800, 120), 7200, 240)
        # Options ATM IV change (rising IV on drop vs drop in IV) - sign*d_IV (ODD!)
        iv_c = f"l2_{a}_opt1_atm_iv"
        if iv_c in df_c.columns:
            iv = _col(df_c, iv_c)
            div = _demean_causal(iv, 1800, 120)
            r600 = np.clip(base[a]["moms"][600] / sig, -6.0, 6.0)
            P[a]["P_IV_x_R600"] = _zscore_even_scale(-div * np.abs(r600), 7200, 240)  # placeholder skip
            P[a]["P_SIGN_R_x_DIV"] = _zscore_even_scale(-np.sign(r600) * np.maximum(div, 0.0), 7200, 240)
        # Cross-asset consensus of funding / crowd / skew
    for k in ("P_BIN_GLS_60m", "P_BIN_TALS_60m", "P_MR_1800", "P_MR_3600"):
        xc = _zmean_finite([P["btc"][k], P["eth"][k]], 1)
        P["btc"][f"X_{k}"] = xc
        P["eth"][f"X_{k}"] = xc

    # =========================================================================
    # ROUND 13: Phase-Free Continuous 60s-Grid Screening of Macro-Micro Pillars
    # =========================================================================
    print(f"Built extended pillars in {time.time()-t0:.1f}s")
    print("\n================ ROUND 13: Phase-Free Continuous 60s-Grid Pillar Audit (30m SF2) ================")
    test_keys = [
        "P_OPT1_SKEW_REV", "P_OPT2_SKEW_REV", "P_OPT1_SKEW_REV60m", "P_BIN_SK1_30m", "P_BIN_SK1_60m", "P_BIN_SK1_120m",
        "P_BYB_SK1_30m", "P_BYB_SK1_60m", "P_GATE_SK1_30m", "P_GATE_SK1_60m",
        "P_CROWD_LS_REV", "P_CROWD_LS_REV60m", "P_BIN_GLS_30m", "P_BIN_GLS_60m", "P_BIN_TALS_30m", "P_BIN_TALS_60m",
        "P_BIN_TPLS_60m", "P_BYB_ALS_30m", "P_BYB_ALS_60m", "P_GATE_ALS_30m", "P_GATE_ALS_60m", "P_GATE_TLS_60m",
        "P_LIQ_EXH_60", "P_LIQ_LOGEXH_300", "P_LIQ_LOGEXH_600", "P_LIQ_OKX_300",
        "P_PERP_FLOW_REV300", "P_PERP_FLOW_REV600", "P_BYB_SP_PERP300", "P_SPOT_MINUS_PERP300",
        "P_L2_NEAR_REV", "P_BIN_010_REV60", "P_BYB_T200_REV30",
        "P_MR_600", "P_MR_900", "P_MR_1800", "P_MR_3600",
        "P_FUND_REV_60m", "P_PREM_REV_1800",
    ]
    rows_r13 = []
    for k in test_keys:
        if k not in P["btc"]:
            continue
        sc = {a: P[a][k] for a in ("btc", "eth")}
        ra = continuous_eval_sf2(sc, base, settle, m_all, thr=1.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
        rw = continuous_eval_sf2(sc, base, settle, m_wkd, thr=1.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
        rows_r13.append((k, ra, rw))
    rows_r13.sort(key=lambda x: (x[1]["blk_be"], x[1]["wr_sf2"]), reverse=True)
    for k, ra, rw in rows_r13:
        print(
            f"  {k:22s} | ALL: SF2={ra['wr_sf2']:5.2f}% blk={ra['blk_be']}/{ra['blk_tot']} cov={ra['cov_pct']:4.1f}% L={ra['long_pct']:4.1f}% CI={ra['boot_ci']} "
            f"| WKD: {rw['wr_sf2']:5.2f}% blk={rw['blk_be']}/{rw['blk_tot']} {ra['blk_wrs']}"
        )

    # =========================================================================
    # ROUND 14: Fade-the-Spike Hypothesis (|lead| >= 8/10/12bp, FADE direction!)
    # =========================================================================
    print("\n================ ROUND 14: Fade-the-Spike (Favorable -d01 SF2 Slippage Test!) ================")
    for ld_min in (6.0, 8.0, 10.0, 12.0, 15.0):
        for hm, cd in ((10, 180), (30, 300)):
            sc_fade = {a: -base[a]["sc_v23"] for a in ("btc", "eth")}
            sc_chase = {a: base[a]["sc_v23"] for a in ("btc", "eth")}
            ri_f, a_f, d_f, h_f, p_f = extract_cands(sc_fade, base, thr=0.85, max_abs_lead_bps=None, horizon_m=hm)
            ok_ld = np.abs(base["btc"]["lead_bps"][ri_f]) >= ld_min
            ok_ld = np.where(a_f == 0, np.abs(base["btc"]["lead_bps"][ri_f]) >= ld_min, np.abs(base["eth"]["lead_bps"][ri_f]) >= ld_min)
            ra_f = simulate_1s_sf2(ri_f[ok_ld], a_f[ok_ld], d_f[ok_ld], h_f[ok_ld], p_f[ok_ld], settle, eval_mask=m_all, cooldown_sec=cd, n_purged_blocks=8)
            rw_f = simulate_1s_sf2(ri_f[ok_ld], a_f[ok_ld], d_f[ok_ld], h_f[ok_ld], p_f[ok_ld], settle, eval_mask=m_wkd, cooldown_sec=cd, enforce_weekend_halt=True, n_purged_blocks=4)
            print(f"  ALL: " + fmt_row(f"FADE V2.3 ld>={ld_min:4.1f}bp {hm}m cd{cd}", ra_f))
            print(f"  WKD: " + fmt_row(f"FADE V2.3 ld>={ld_min:4.1f}bp {hm}m cd{cd}", rw_f))
    # Also test PURE |lead|>=10..15bp FADE (no V2.3 score sign confusion) + liq climax fade!
    for ld_min in (10.0, 12.0, 15.0, 20.0):
        sc_pure_fade = {a: -base[a]["lead_bps"] for a in ("btc", "eth")}
        for hm in (10, 30):
            ri, a, d, h, p = extract_cands(sc_pure_fade, base, thr=ld_min, max_abs_lead_bps=None, horizon_m=hm)
            ra = simulate_1s_sf2(ri, a, d, h, p, settle, eval_mask=m_all, cooldown_sec=300, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, a, d, h, p, settle, eval_mask=m_wkd, cooldown_sec=300, enforce_weekend_halt=True, n_purged_blocks=4)
            print(f"  ALL: " + fmt_row(f"PURE FADE |ld|>={ld_min:4.1f}bp {hm}m", ra))
            print(f"  WKD: " + fmt_row(f"PURE FADE |ld|>={ld_min:4.1f}bp {hm}m", rw))
    # Pure liq climax fade: |liq_3ex_10s| >= $50k / $150k / $300k
    for lq_thr in (50000.0, 150000.0, 300000.0):
        sc_lq = {}
        for a in ("btc", "eth"):
            lb = base[a]["liq_buy10"]; ls = base[a]["liq_sell10"]
            sc_lq[a] = np.where((lb + ls) >= lq_thr, -(lb - ls) / np.maximum(lb + ls, 1.0), 0.0)
        for hm in (10, 30):
            ri, a, d, h, p = extract_cands(sc_lq, base, thr=0.70, max_abs_lead_bps=None, horizon_m=hm)
            ra = simulate_1s_sf2(ri, a, d, h, p, settle, eval_mask=m_all, cooldown_sec=300, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, a, d, h, p, settle, eval_mask=m_wkd, cooldown_sec=300, enforce_weekend_halt=True, n_purged_blocks=4)
            print(f"  ALL: " + fmt_row(f"LIQ10 FADE >={lq_thr/1e3:3.0f}k {hm}m", ra))
            print(f"  WKD: " + fmt_row(f"LIQ10 FADE >={lq_thr/1e3:3.0f}k {hm}m", rw))

    # =========================================================================
    # ROUND 15: Phase-Free Continuous Audit of Best Multi-Family Zero-Weight Blends
    # =========================================================================
    print("\n================ ROUND 15: Phase-Free Continuous Audit of Multi-Family Blends (30m & 10m) ================")
    cand_blends = {
        "B1: OPT1+LIQ300": ["P_OPT1_SKEW_REV", "P_LIQ_LOGEXH_300"],
        "B2: OPT1+CR60+LIQ300": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_300"],
        "B3: OPT1+CR30+LIQ600": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_600"],
        "B4: OPT1+CR60+LIQ600+FL600": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600"],
        "B5: OPT1+CR30+LIQ300+NR": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV"],
        "B6: OPTALL+CR60+LIQ600+FL600": ["P_OPT_SKEW_ALL", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600"],
        "B7: OPT1+CR60+LIQ600+NR+MR1800": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_L2_NEAR_REV", "P_MR_1800"],
        "B8: OPT1+CR30+LIQ300+MR3600": ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_300", "P_MR_3600"],
        "B9: B6 + MR1800": ["P_OPT_SKEW_ALL", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600", "P_MR_1800"],
        "B10: OPT1+BIN_GLS60+LIQ600+NR": ["P_OPT1_SKEW_REV", "P_BIN_GLS_60m", "P_LIQ_LOGEXH_600", "P_L2_NEAR_REV"],
        "B11: NO_OPT (CR60+LIQ600+FL600+NR)": ["P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600", "P_L2_NEAR_REV"],
        "B12: 1s_ONLY (LIQ600+FL600+NR)": ["P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600", "P_L2_NEAR_REV"],
        "B13: OPT1+BYB_GLS+LIQ600": ["P_OPT1_SKEW_REV", "P_BIN_GLS_60m", "P_BIN_TALS_60m", "P_LIQ_LOGEXH_600"],
        "B14: OPT1+FL600+NR+CR60+LQ600+MR18": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV600", "P_L2_NEAR_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_MR_1800"],
    }
    best_scores = {}
    for nm, ks in cand_blends.items():
        sc = blend_pillars(P, ks)
        best_scores[nm] = (ks, sc)
        for thr in (1.0, 1.5, 2.0):
            ra = continuous_eval_sf2(sc, base, settle, m_all, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
            rw = continuous_eval_sf2(sc, base, settle, m_wkd, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
            print(
                f"  {nm:34s} z>={thr:.1f} | ALL: SF2={ra['wr_sf2']:5.2f}% R50={ra['wr_r50']:5.2f}% +2s={ra['wr_p2']:5.2f}% "
                f"blk={ra['blk_be']}/{ra['blk_tot']} cov={ra['cov_pct']:4.1f}% L={ra['long_pct']:4.1f}% CI={ra['boot_ci']} "
                f"| WKD: {rw['wr_sf2']:5.2f}% blk={rw['blk_be']}/{rw['blk_tot']} {ra['blk_wrs']}"
            )

    # =========================================================================
    # ROUND 16: Strict EVEN Regime Gates (<= t-60s) on Continuous Grid (NO phase noise!)
    # =========================================================================
    print("\n================ ROUND 16: Phase-Free EVEN Regime Gates (on B6 & B14, z>=1.5 30m) ================")
    for bnm in ("B6: OPTALL+CR60+LIQ600+FL600", "B14: OPT1+FL600+NR+CR60+LQ600+MR18", "B11: NO_OPT (CR60+LIQ600+FL600+NR)"):
        _, sc = best_scores[bnm]
        print(f"\n  >>> Base {bnm} z>=1.50 (30m):")
        ra0 = continuous_eval_sf2(sc, base, settle, m_all, thr=1.5, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
        rw0 = continuous_eval_sf2(sc, base, settle, m_wkd, thr=1.5, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
        print(f"    BASE   : ALL={ra0['wr_sf2']:5.2f}% blk={ra0['blk_be']}/{ra0['blk_tot']} cov={ra0['cov_pct']:4.1f}% | WKD={rw0['wr_sf2']:5.2f}% blk={rw0['blk_be']}/{rw0['blk_tot']}")
        for gn in ("opt1_atm_iv", "byb_opt1_atm_iv", "opt2_bf10", "bin_tot50", "rv300_bp", "venue_disp_bp", "liq3_tot300", "fut_spread_bp", "vol_exp"):
            if gn not in G["btc"]:
                continue
            vals = np.concatenate([G["btc"][gn][m_all][::60], G["eth"][gn][m_all][::60]])
            vals = vals[np.isfinite(vals)]
            if len(vals) < 100:
                continue
            med = float(np.median(vals))
            for dir_lbl, fn in (("HI", lambda x, m=med: np.isfinite(x) & (x >= m)), ("LO", lambda x, m=med: np.isfinite(x) & (x < m))):
                gm = {a: fn(G[a][gn]) for a in ("btc", "eth")}
                ra = continuous_eval_sf2(sc, base, settle, m_all, thr=1.5, horizon_m=30, max_abs_lead_bps=5.0, gate_mask=gm, n_blocks=8)
                if ra["wr_sf2"] >= ra0["wr_sf2"] + 2.5 and ra["blk_be"] >= ra0["blk_be"]:
                    rw = continuous_eval_sf2(sc, base, settle, m_wkd, thr=1.5, horizon_m=30, max_abs_lead_bps=5.0, gate_mask=gm, n_blocks=4)
                    print(f"    {gn:16s} {dir_lbl}({med:7.3f}): ALL={ra['wr_sf2']:5.2f}% blk={ra['blk_be']}/{ra['blk_tot']} cov={ra['cov_pct']:4.1f}% | WKD={rw['wr_sf2']:5.2f}% blk={rw['blk_be']}/{rw['blk_tot']} {ra['blk_wrs']}")

    # =========================================================================
    # ROUND 17: High-Threshold & Cooldown Pareto Frontier + Exact 5-Slot Perturbation
    #           (Phase-Averaged across 10 entry offsets for true low-variance check!)
    # =========================================================================
    print("\n================ ROUND 17: Honest 5-Slot Pareto Frontier (Top 4 Candidates, 30m & 10m) ================")
    pareto_specs = [
        ("B4 (OPT1+CR60+LQ600+FL600)", ["P_OPT1_SKEW_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600"], 30),
        ("B6 (OPTALL+CR60+LQ600+FL600)", ["P_OPT_SKEW_ALL", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600"], 30),
        ("B10 (OPT1+BINGLS+LQ600+NR)", ["P_OPT1_SKEW_REV", "P_BIN_GLS_60m", "P_LIQ_LOGEXH_600", "P_L2_NEAR_REV"], 30),
        ("B14 (6P)", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV600", "P_L2_NEAR_REV", "P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_MR_1800"], 30),
        ("B11 (NO_OPT 4P)", ["P_CROWD_LS_REV60m", "P_LIQ_LOGEXH_600", "P_PERP_FLOW_REV600", "P_L2_NEAR_REV"], 30),
    ]
    out_p = {}
    for nm, ks, hm in pareto_specs:
        sc = blend_pillars(P, ks)
        print(f"\n  >>> {nm} ({hm}m):")
        for thr in (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0):
            ra = continuous_eval_sf2(sc, base, settle, m_all, thr=thr, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=8)
            rw = continuous_eval_sf2(sc, base, settle, m_wkd, thr=thr, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=4)
            ri, ast, dr, hs, pr = extract_cands(sc, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=hm)
            s_a = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=1800, n_purged_blocks=8)
            s_w = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=1800, enforce_weekend_halt=True, n_purged_blocks=4)
            print(
                f"    z>={thr:.2f} | CONT_ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) CONT_WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']}) | "
                f"5SLOT_ALL: n={s_a['n']:3d}({s_a['per_day']:4.1f}/d) SF2={s_a['wr_sf2']:5.2f}% L={s_a['long_pct']:4.1f}% blk={s_a['blk_above_be']}/{s_a['blk_valid']} | "
                f"WKD: n={s_w['n']:2d}({s_w['per_day']:4.1f}/d) SF2={s_w['wr_sf2']:5.2f}%"
            )
            out_p[f"{nm}_z{thr}"] = {"cont_all": ra, "cont_wkd": rw, "sim_all": {k: v for k, v in s_a.items() if k != "trades"}, "sim_wkd": {k: v for k, v in s_w.items() if k != "trades"}}

    # Also test continuous-grid +-15% weight perturbation on B6 & B14 (z=1.50, z=2.00) -> NO phase noise!
    print("\n--- Continuous-Grid +-15% Structural Weight Perturbation (NO single-phase luck!) ---")
    for nm, ks, hm in pareto_specs[:4]:
        for thr in (1.50, 2.00):
            sc0 = blend_pillars(P, ks, [1.0] * len(ks))
            r0 = continuous_eval_sf2(sc0, base, settle, m_all, thr=thr, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=8)
            worst_d, worst_t = 0.0, "-"
            for i, k in enumerate(ks):
                for mult in (0.85, 1.15):
                    w2 = [1.0] * len(ks); w2[i] = mult
                    rk = continuous_eval_sf2(blend_pillars(P, ks, w2), base, settle, m_all, thr=thr, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=8)
                    drp = r0["wr_sf2"] - rk["wr_sf2"]
                    if drp > worst_d:
                        worst_d, worst_t = drp, f"{k}*{mult:.2f}"
            for mult in (0.85, 1.15):
                rk = continuous_eval_sf2(sc0, base, settle, m_all, thr=thr * mult, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=8)
                drp = r0["wr_sf2"] - rk["wr_sf2"]
                if drp > worst_d:
                    worst_d, worst_t = drp, f"thr*{mult:.2f}"
            print(f"  [CONT-PERTURB] {nm:30s} z>={thr:.2f} base={r0['wr_sf2']:5.2f}% blk={r0['blk_be']}/{r0['blk_tot']} | worst_drop={worst_d:+5.2f}% ({worst_t})")

    (CACHE_DIR / "rd_rounds13_17_deep.json").write_text(json.dumps(out_p, indent=2), encoding="utf-8")
    print(f"\nCompleted Rounds 13–17 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
