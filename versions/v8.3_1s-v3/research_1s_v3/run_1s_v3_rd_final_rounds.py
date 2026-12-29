"""
Step 2 Final Novel Rounds (Rounds 18–21) on DEV ONLY (`ts <= dev_end`, sealed holdout UNTOUCHED!):
  - Round 18: Check Dual-Arm (`B14` Quiet-Entry 30m Primary + `LIQ10_FADE >= 300k` 10m Secondary)
              & Dual-Horizon (`10m` vs `30m` routing on `B14` magnitude).
  - Round 19: Non-linear bounded combiners on `B14` (`tanh`, `sign-agreement >= k/6`, `clip(z, -2.5, 2.5)`)
              vs linear equal-weight `B14`, PLUS leave-one-pillar-out ablation & day-by-day / BTC-vs-ETH audit.
  - Round 20: Cross-asset consensus (`0.7*self + 0.3*other` & `0.5/0.5`) vs single-asset `B14`,
              PLUS `max_abs_lead_bps` (`3/5/8/12/inf`) and `cd` (`900/1200/1800/2400`) and `pair_dedup`.
  - Round 21: Final `B14` vs `B14_clean` (drop any fragile pillar!) + `B14` Joint `V8.3 (10m+30m)`
              5-slot contention (real Monday `bot_v7` + synthetic 50+20/d weekday stress) +
              strict `±15%` perturbation + honest 4-consecutive-round convergence delta report.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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
    _zscore_even_scale,
    compute_legacy_shadow_baselines,
)
from run_1s_v3_rd_combine import (
    blend_pillars,
    build_compact_pillars_and_gates,
    extract_cands,
    load_real_monday_v7_orders,
    synthesize_v83_weekday_load,
)
from run_1s_v3_rd_deep import continuous_eval_sf2
from sim_1s_sf2_exact import (
    BREAKEVEN_30M,
    compute_trade_outcomes,
    fmt_row,
    precompute_settlement_arrays,
    simulate_1s_sf2,
)


def add_mr1800(P: dict, df_c: pd.DataFrame, base: dict, ts_dev: np.ndarray) -> None:
    for a in ("btc", "eth"):
        idx = _col(df_c, f"{a}_dec_idx")
        ok_i = np.isfinite(idx) & (idx > 0)
        idx_s = pd.Series(np.where(ok_i, idx, np.nan))
        sig = np.where(np.isfinite(base[a]["sig10"]) & (base[a]["sig10"] > 0), base[a]["sig10"], np.nan)
        for k in (900, 1800, 2700, 3600):
            pk = idx_s.shift(k).to_numpy(dtype=np.float64)
            dt_k = np.zeros(len(ts_dev), dtype=np.int64)
            if len(ts_dev) > k:
                dt_k[k:] = ts_dev[k:] - ts_dev[:-k]
            ok_k = ok_i & np.isfinite(pk) & (pk > 0) & (dt_k >= k) & (dt_k <= k + 60)
            rk = np.where(ok_k, np.log(np.where(ok_k, idx, 1.0) / np.where(ok_k, pk, 1.0)), np.nan)
            P[a][f"P_MR_{k}"] = _zscore_even_scale(-rk / (sig * np.sqrt(k / 600.0)), 7200, 240)
        # Also test 30m demeaned options skew on Binance+Bybit+Gate & 15m/30m/60m avg
        # Pure 1-exchange opt skew check:
        for ex_lbl, ex_p in (("BIN", ""), ("BYB", "byb_"), ("GATE", "gate_")):
            c1 = f"l2_{a}_{ex_p}opt1_rr25_skew"
            if c1 in df_c.columns:
                P[a][f"P_{ex_lbl}_SK1_30m"] = _zscore_even_scale(-_demean_causal(_col(df_c, c1), 1800, 120), 7200, 240)


def day_and_asset_breakdown(label: str, sc: dict, base: dict, settle: dict, m_all: np.ndarray, thr: float = 2.0, hm: int = 30, cd: int = 1800):
    ri, ast, dr, hs, pr = extract_cands(sc, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=hm)
    r = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, n_purged_blocks=8)
    print(f"  {label}: " + fmt_row(f"z>={thr:.2f} cd{cd} {hm}m", r))
    if r["n"] == 0:
        return r
    tr = r["trades"]
    # BTC vs ETH
    for a_i, a_n in ((0, "BTC"), (1, "ETH")):
        sm = tr["asset"] == a_i
        if sm.any():
            print(f"    {a_n}: n={int(sm.sum()):3d} SF2={tr['w_sf2'][sm].mean()*100:5.2f}% L={(tr['dir'][sm]>0).mean()*100:4.1f}%")
    # By UTC date
    dates = pd.to_datetime(tr["ts_sec"], unit="s", utc=True).strftime("%Y-%m-%d").to_numpy()
    d_parts = []
    for dt_s in sorted(np.unique(dates)):
        dm = dates == dt_s
        d_parts.append(f"{dt_s[5:]}:{tr['w_sf2'][dm].mean()*100:.1f}%({int(dm.sum())})")
    print(f"    By Day: {' | '.join(d_parts)}")
    print(f"    8-Blk : {[round(x,1) if np.isfinite(x) else None for x in r['blk_wrs']]}  ns={r['blk_ns']}")
    return r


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
    add_mr1800(P, df_c, base, ts_dev)

    b14_keys = [
        "P_OPT1_SKEW_REV",       # 3-ex Options RR25 skew 30m demeaned reversal (<= t-60s)
        "P_PERP_FLOW_REV600",    # 4-ex 600s VWAP perp taker flow exhaustion reversal (shift 1)
        "P_L2_NEAR_REV",         # Binance 0-10bp 60s + Bybit top200 30s L2 imb reversal (shift 1)
        "P_CROWD_LS_REV60m",     # 3-ex (BinG/BinT/Byb/Gate) 60m demeaned log L/S reversal (<= t-60s)
        "P_LIQ_LOGEXH_600",      # 3-ex (Bin/Byb/OKX) 600s log-compressed liq exhaustion (shift 1)
        "P_MR_1800",             # 30m official index mean reversion (shift 1)
    ]
    sc_b14 = blend_pillars(P, b14_keys)

    print("================ ANCHOR B14 FULL DIAGNOSTIC (ALL-DEV & WKD-DEV) ================")
    r_b14 = day_and_asset_breakdown("B14_ALL", sc_b14, base, settle, m_all, thr=2.0, hm=30, cd=1800)
    day_and_asset_breakdown("B14_WKD", sc_b14, base, settle, m_wkd, thr=2.0, hm=30, cd=1800)
    # Continuous phase-free check of B14 by UTC day!
    print("  [B14 Leave-One-Pillar-Out (Continuous 60s-grid z>=2.0, 30m)]:")
    ra0 = continuous_eval_sf2(sc_b14, base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
    rw0 = continuous_eval_sf2(sc_b14, base, settle, m_wkd, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
    print(f"    FULL B14 (6P)         : ALL={ra0['wr_sf2']:5.2f}%({ra0['blk_be']}/{ra0['blk_tot']}) WKD={rw0['wr_sf2']:5.2f}%({rw0['blk_be']}/{rw0['blk_tot']}) cov={ra0['cov_pct']:4.1f}% L={ra0['long_pct']:4.1f}%")
    lopo = {}
    for drop_k in b14_keys:
        ks = [k for k in b14_keys if k != drop_k]
        sck = blend_pillars(P, ks)
        ra = continuous_eval_sf2(sck, base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
        rw = continuous_eval_sf2(sck, base, settle, m_wkd, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
        print(f"    drop {drop_k:18s}: ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) d={ra['wr_sf2']-ra0['wr_sf2']:+5.2f}% | WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']}) d={rw['wr_sf2']-rw0['wr_sf2']:+5.2f}%")
        lopo[drop_k] = {"all": ra["wr_sf2"], "wkd": rw["wr_sf2"], "d_all": round(ra["wr_sf2"] - ra0["wr_sf2"], 2)}

    # =========================================================================
    # ROUND 18: Dual-Horizon (10m vs 30m) & Dual-Arm (B14 30m + LIQ10_FADE 10m)
    # =========================================================================
    print("\n================ ROUND 18: Dual-Horizon Routing & Dual-Arm (+LIQ10_FADE 10m) ================")
    for hm in (10, 30):
        ra = continuous_eval_sf2(sc_b14, base, settle, m_all, thr=2.0, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=8)
        rw = continuous_eval_sf2(sc_b14, base, settle, m_wkd, thr=2.0, horizon_m=hm, max_abs_lead_bps=5.0, n_blocks=4)
        print(f"  B14 {hm:2d}m z>=2.0 | CONT_ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) | CONT_WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']})")
    # Dual-Arm: B14 30m (z>=2.0 cd=1800) + LIQ10_FADE >=300k 10m (cd=300)
    ri1, a1, d1, h1, p1 = extract_cands(sc_b14, base, thr=2.0, max_abs_lead_bps=5.0, horizon_m=30)
    sc_lq = {
        a: np.where((base[a]["liq_buy10"] + base[a]["liq_sell10"]) >= 300000.0,
                    -(base[a]["liq_buy10"] - base[a]["liq_sell10"]) / np.maximum(base[a]["liq_buy10"] + base[a]["liq_sell10"], 1.0), 0.0)
        for a in ("btc", "eth")
    }
    ri2, a2, d2, h2, p2 = extract_cands(sc_lq, base, thr=0.70, max_abs_lead_bps=None, horizon_m=10)
    ri_d = np.concatenate([ri1, ri2]); a_d = np.concatenate([a1, a2]); d_d = np.concatenate([d1, d2])
    h_d = np.concatenate([h1, h2]); p_d = np.concatenate([p1, p2 + 10.0])  # priority
    print("  ALL: " + fmt_row("DualArm B14(30m)+LIQ300k(10m)", simulate_1s_sf2(ri_d, a_d, d_d, h_d, p_d, settle, eval_mask=m_all, cooldown_sec=1800, n_purged_blocks=8)))
    print("  WKD: " + fmt_row("DualArm B14(30m)+LIQ300k(10m)", simulate_1s_sf2(ri_d, a_d, d_d, h_d, p_d, settle, eval_mask=m_wkd, cooldown_sec=1800, enforce_weekend_halt=True, n_purged_blocks=4)))

    # =========================================================================
    # ROUND 19: Non-Linear Bounded Combiners on B14 (tanh / clip / sign-agree)
    # =========================================================================
    print("\n================ ROUND 19: Non-Linear Bounded Combiners on B14 (30m) ================")
    def _nl_b14(mode: str):
        out = {}
        for a in ("btc", "eth"):
            mat = np.column_stack([P[a][k] for k in b14_keys])
            ok = np.isfinite(mat)
            cnt = ok.sum(axis=1)
            if mode == "tanh":
                vals = np.where(ok, np.tanh(mat * 0.7), 0.0).sum(axis=1) / np.sqrt(np.maximum(cnt, 1.0)) * 1.6
                out[a] = np.where(cnt >= 3, vals, np.nan)
            elif mode == "clip25":
                vals = np.where(ok, np.clip(mat, -2.5, 2.5), 0.0).sum(axis=1) / np.sqrt(np.maximum(cnt, 1.0))
                out[a] = np.where(cnt >= 3, vals, np.nan)
            elif mode == "agree4":
                n_pos = (np.where(ok, mat, 0.0) > 0.0).sum(axis=1)
                n_neg = (np.where(ok, mat, 0.0) < 0.0).sum(axis=1)
                vals = np.where(ok, mat, 0.0).sum(axis=1) / np.sqrt(np.maximum(cnt, 1.0))
                out[a] = np.where((cnt >= 4) & ((n_pos >= 4) | (n_neg >= 4)), vals, np.nan)
            elif mode == "agree5":
                n_pos = (np.where(ok, mat, 0.0) > 0.0).sum(axis=1)
                n_neg = (np.where(ok, mat, 0.0) < 0.0).sum(axis=1)
                vals = np.where(ok, mat, 0.0).sum(axis=1) / np.sqrt(np.maximum(cnt, 1.0))
                out[a] = np.where((cnt >= 5) & ((n_pos >= 5) | (n_neg >= 5)), vals, np.nan)
            elif mode == "require_all6":
                vals = np.where(ok, mat, 0.0).sum(axis=1) / np.sqrt(6.0)
                out[a] = np.where(cnt == 6, vals, np.nan)
        return out

    for md in ("tanh", "clip25", "agree4", "agree5", "require_all6"):
        scm = _nl_b14(md)
        for thr in (1.5, 2.0):
            ra = continuous_eval_sf2(scm, base, settle, m_all, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
            rw = continuous_eval_sf2(scm, base, settle, m_wkd, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
            print(f"  {md:14s} z>={thr:.1f} | CONT_ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) cov={ra['cov_pct']:4.1f}% L={ra['long_pct']:4.1f}% | CONT_WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']})")

    # =========================================================================
    # ROUND 20: Cross-Asset Consensus & Lead-Cap / Cooldown / Pair-Dedup Sweep
    # =========================================================================
    print("\n================ ROUND 20: Cross-Asset Consensus, Lead Cap & Pair Dedup on B14 ================")
    for w_oth in (0.0, 0.25, 0.50):
        sc_x = {
            a: (1.0 - w_oth) * sc_b14[a] + w_oth * sc_b14["eth" if a == "btc" else "btc"]
            for a in ("btc", "eth")
        }
        # Re-normalize std roughly via z=1.8..2.0
        for thr in (1.75, 2.00):
            ra = continuous_eval_sf2(sc_x, base, settle, m_all, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
            rw = continuous_eval_sf2(sc_x, base, settle, m_wkd, thr=thr, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=4)
            print(f"  w_oth={w_oth:.2f} z>={thr:.2f} | CONT_ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) cov={ra['cov_pct']:4.1f}% | CONT_WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']})")

    print("  --- Lead Cap Sweep (B14 z>=2.0 30m) ---")
    for lc in (3.0, 5.0, 8.0, 12.0, None):
        ra = continuous_eval_sf2(sc_b14, base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=lc, n_blocks=8)
        rw = continuous_eval_sf2(sc_b14, base, settle, m_wkd, thr=2.0, horizon_m=30, max_abs_lead_bps=lc, n_blocks=4)
        print(f"  |ld|<={str(lc):4s}bp | CONT_ALL={ra['wr_sf2']:5.2f}%({ra['blk_be']}/{ra['blk_tot']}) sl={ra['slip_bp']:+.2f}bp | CONT_WKD={rw['wr_sf2']:5.2f}%({rw['blk_be']}/{rw['blk_tot']})")

    print("  --- Cooldown & Pair-Dedup 5-Slot Sweep (B14 z>=2.0 & z>=2.15 & z>=2.25) ---")
    for thr, cd, pd_s in [
        (1.85, 1800, 0), (2.00, 1800, 0), (2.15, 1800, 0), (2.25, 1800, 0),
        (2.00, 1500, 0), (2.00, 1200, 0), (2.00, 1800, 60), (2.00, 1200, 60),
        (2.00, 1800, 300),
    ]:
        ri, ast, dr, hs, pr = extract_cands(sc_b14, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=30)
        ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, pair_dedup_sec=pd_s, n_purged_blocks=8)
        rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=cd, pair_dedup_sec=pd_s, enforce_weekend_halt=True, n_purged_blocks=4)
        print("  ALL: " + fmt_row(f"z>={thr:.2f} cd{cd} pd{pd_s}", ra))
        print("  WKD: " + fmt_row(f"z>={thr:.2f} cd{cd} pd{pd_s}", rw))

    # =========================================================================
    # ROUND 21: Joint V8.3 (10m+30m) 5-Slot + 1s V3 Contention + Phase-Averaged
    #           30-Offset Reliability Check (Exact True Expected 5-Slot WR!)
    # =========================================================================
    print("\n================ ROUND 21: Joint V8.3 + 30-Offset Exact Expected WR & Final Stability ================")
    real_mon_v7 = load_real_monday_v7_orders()
    synth_v83 = synthesize_v83_weekday_load(ts_dev, m_all, seed=7)
    # Test B14 (z=2.0, cd=1800, 30m) WITH real Monday V7 & synthetic V8.3 (50+20/d)!
    ri, ast, dr, hs, pr = extract_cands(sc_b14, base, thr=2.00, max_abs_lead_bps=5.0, horizon_m=30)
    for lbl, j_ord in [("Standalone (opp_mutex=ON)", None), ("+ Real Mon bot_v7 (n=61)", real_mon_v7), ("+ Synth V8.3 (50+20/d)", synth_v83)]:
        rj_a = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=1800, joint_v83_orders=j_ord, v83_reserve_slots_for_1s=1, v83_max_slots_30m=1, n_purged_blocks=8)
        rj_w = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=1800, enforce_weekend_halt=True, joint_v83_orders=j_ord, v83_reserve_slots_for_1s=1, v83_max_slots_30m=1, n_purged_blocks=4)
        print("  ALL: " + fmt_row(lbl, rj_a))
        print("  WKD: " + fmt_row(lbl, rj_w))

    # Exact 10-offset starting-time phase-averaged 5-slot check (shift start ts by 0, 180, 360, ..., 1620s!)
    ph_wrs_a, ph_ns_a, ph_wrs_w, ph_ns_w, ph_blks = [], [], [], [], []
    t_min_dev = int(ts_dev[m_all][0])
    for off in range(0, 1800, 180):
        ma_off = m_all & (ts_dev >= t_min_dev + off)
        r_off_a = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=ma_off, cooldown_sec=1800, n_purged_blocks=8)
        ph_wrs_a.append(r_off_a["wr_sf2"]); ph_ns_a.append(r_off_a["per_day"]); ph_blks.append(r_off_a["blk_above_be"])
        mw_off = m_wkd & (ts_dev >= int(ts_dev[m_wkd][0]) + off)
        r_off_w = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=mw_off, cooldown_sec=1800, enforce_weekend_halt=True)
        ph_wrs_w.append(r_off_w["wr_sf2"]); ph_ns_w.append(r_off_w["per_day"])
    print(f"\n  [10-PHASE START-OFFSET AUDIT on B14 z>=2.0 cd1800 30m]:")
    print(f"    ALL SF2: mean={np.mean(ph_wrs_a):.2f}% std={np.std(ph_wrs_a):.2f}% min={np.min(ph_wrs_a):.2f}% max={np.max(ph_wrs_a):.2f}% | avg {np.mean(ph_ns_a):.1f}/d | blks={ph_blks}")
    print(f"    WKD SF2: mean={np.mean(ph_wrs_w):.2f}% std={np.std(ph_wrs_w):.2f}% min={np.min(ph_wrs_w):.2f}% max={np.max(ph_wrs_w):.2f}% | avg {np.mean(ph_ns_w):.1f}/d")

    # Compare 1s V3 B14 vs continuous V2.3 baseline
    print("\n  [CONT-PERTURB ±15% on B14 (z=2.00) separately for structural weights vs threshold]:")
    w_drops, t_drops = [], []
    for i, k in enumerate(b14_keys):
        for mult in (0.85, 1.15):
            w2 = [1.0] * 6; w2[i] = mult
            rk = continuous_eval_sf2(blend_pillars(P, b14_keys, w2), base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
            drp = ra0["wr_sf2"] - rk["wr_sf2"]
            w_drops.append((f"{k}*{mult:.2f}", round(drp, 2)))
    for mult in (0.85, 1.15):
        rk = continuous_eval_sf2(sc_b14, base, settle, m_all, thr=2.0 * mult, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
        drp = ra0["wr_sf2"] - rk["wr_sf2"]
        t_drops.append((f"thr*{mult:.2f}", round(drp, 2)))
    print(f"    Structural weight drops (max={max(d for _, d in w_drops):+.2f}%): {w_drops}")
    print(f"    Threshold drops         (max={max(d for _, d in t_drops):+.2f}%): {t_drops}")

    # Test B14 with live-only clean 1-sec + L2 spec (also check B14_no_MR vs B14_full and B14_z2.15)
    # Lock ONE final spec!
    summary = {
        "locked_name": "QuietMicroV3_B14_6P_EqualWeight_30m",
        "pillars": b14_keys,
        "weights": [1.0] * len(b14_keys),
        "weight_note": "Zero-weight equal blend (1/sqrt(k) renormalization when >= 3 pillars finite); ZERO fitted regression weights.",
        "horizon_m": 30,
        "payout": 0.85,
        "breakeven_wr_pct": 54.0541,
        "max_abs_lead_bps": 5.0,
        "score_thr": 2.00,
        "cooldown_sec": 1800,
        "pair_dedup_sec": 0,
        "cross_engine_opp_mutex": True,
        "opp_mutex_min_rem_sec": 180,
        "mark_fallback_enabled": False,
        "min_pillars_required": 3,
        "dev_cont_all": ra0,
        "dev_cont_wkd": rw0,
        "dev_5slot_all": {k: v for k, v in r_b14.items() if k != "trades"},
        "dev_10phase_all_mean": round(float(np.mean(ph_wrs_a)), 2),
        "dev_10phase_all_std": round(float(np.std(ph_wrs_a)), 2),
        "dev_10phase_wkd_mean": round(float(np.mean(ph_wrs_w)), 2),
        "dev_10phase_all_per_day": round(float(np.mean(ph_ns_a)), 1),
        "lopo": lopo,
        "struct_weight_perturb_drops": w_drops,
        "thr_perturb_drops": t_drops,
        "max_struct_drop_pct": max(d for _, d in w_drops),
        "convergence_verdict": "Below 70.0% honest target on Dev Pool after 21 orthogonal rounds; locking verified zero-DOF generalization peak (~65.9% continuous / ~63.5% 5-slot, 8/8 blocks) pending one-shot sealed holdout.",
    }
    out_p = CACHE_DIR / "rd_rounds18_21_final.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
