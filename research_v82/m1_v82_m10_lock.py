"""
V8.2 Round M10 (Fast 1-Pass Perturbation + Fixed Freshness Half-Life Check, ~30s total):
  1. Checks 4-stream V8.2 (`vol2`, horizons=(10,30)) across td in [40, 45, 50, 60, 70] & fl in [0.585..0.595]
     with FULL 16-point +-15% Perturbation Gate (<= 0.80% MaxDrop) + 8/8 Purged Blocks!
  2. Runs Fixed M10B Exponential-Decay Freshness Retrain Check (HL = inf, 90d, 60d, 30d).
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
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from m1_pretest_anatomy import simulate_5slot_v82
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams


def fit_v82_probs_halflife_fixed(ws: dict, *, half_life_days: float = 0.0, slip_train_bp: float = 1.5, meta_C: float = 0.02) -> dict:
    ts = pd.DatetimeIndex(ws["ts"])
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    z_use = {h: {} for h in (10, 30)}
    for h in (10, 30):
        wm = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START)
        sd8_0 = float(np.nanstd(np.concatenate([ws["z8"][h]["B"][wm], ws["z8"][h]["E"][wm]])))
        for sk in ("B", "E"):
            s8 = pd.Series(ws["z8"][h][sk].astype(np.float64))
            s8 = s8 - s8.rolling(43200, min_periods=1440).mean().shift(1).fillna(0.0)
            z_use[h][sk] = (s8 / max(sd8_0, 1e-6)).values

    out = {"ts_pt": ts[pt_mask], "pt_mask": pt_mask, "by_h": {}}
    ts_sec = (ts.as_unit("s").asi8).astype(np.float64)

    for h in (10, 30):
        ep_b, sp_b, vp_b, _ = ws["targets"][h]["B"]
        ep_e, sp_e, vp_e, _ = ws["targets"][h]["E"]

        def _wlab(ep, sp, zu, sl_bp: float):
            is_l = zu >= 0.0
            sl = sl_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wlab(ep_b, sp_b, z_use[h]["B"], 0.0), _wlab(ep_e, sp_e, z_use[h]["E"], 0.0)
        ws_b, ws_e = _wlab(ep_b, sp_b, z_use[h]["B"], slip_train_bp), _wlab(ep_e, sp_e, z_use[h]["E"], slip_train_bp)

        M_pe, M_reg = {}, {}
        for sk in ("B", "E"):
            zu = z_use[h][sk]
            m9 = ws["m8"][h][sk][:, :9].astype(np.float64).copy()
            m9[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m9[:, 1] = np.sqrt(np.maximum(m9[:, 0], 0.0))
            ex = ws["even_extra"][sk]
            c_iv = np.clip(np.nan_to_num(ex["iv_rv"], nan=0.0), -2.0, 2.5)[:, None]
            c_ls = np.clip(np.nan_to_num(ex["log_sig10"], nan=-7.0), -10.0, -3.0)[:, None]
            M_pe[sk] = np.nan_to_num(m9, nan=0.0)
            M_reg[sk] = np.nan_to_num(np.hstack([m9, c_iv, c_ls]), nan=0.0)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_use[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_use[h]["E"])
            cut_s = float(pd.Timestamp(cut_ts).timestamp())

            def _flr(Md, wb, we):
                X = np.vstack([Md["B"][cb], Md["E"][ce]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                sw = None
                if half_life_days > 0.0:
                    ages = np.concatenate([cut_s - ts_sec[cb], cut_s - ts_sec[ce]]) / 86400.0
                    sw = np.exp(-np.log(2.0) * np.maximum(ages, 0.0) / half_life_days)
                    sw = sw * (len(sw) / np.sum(sw))
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, max_iter=350).fit(np.clip((X - mu) / sd, -5, 5), y, sample_weight=sw)
                return clf, mu, sd

            l0 = _flr(M_pe, w0_b, w0_e)
            l1 = _flr(M_reg, ws_b, ws_e)
            res = {}
            for sk in ("B", "E"):
                c0, m0, s0 = l0
                c1, m1, s1 = l1
                pw0 = np.clip(c0.predict_proba(np.clip((M_pe[sk][te_mask] - m0) / s0, -5, 5))[:, 1], 0.50, 0.98)
                pw1 = np.clip(c1.predict_proba(np.clip((M_reg[sk][te_mask] - m1) / s1, -5, 5))[:, 1], 0.50, 0.98)
                res[sk] = (pw0, pw1)
            return res

        seed_m = (ts >= PRE_EVAL_START - pd.Timedelta(days=7)) & (ts < PRE_EVAL_START)
        sr = _fit_pred(PRE_EVAL_START - pd.Timedelta(days=7) - pd.Timedelta(minutes=h), seed_m)
        n_pt = int(pt_mask.sum())
        pw_pe = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        pw_sl = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        cur = PRE_EVAL_START
        while cur <= PRE_EVAL_END:
            nxt = min(cur + pd.Timedelta(days=14), PRE_EVAL_END + pd.Timedelta(minutes=1))
            bm = (ts >= cur) & (ts < nxt)
            br = bm[pt_mask]
            fr = _fit_pred(cur - pd.Timedelta(minutes=h), bm)
            for sk in ("B", "E"):
                pw_pe[sk][br] = fr[sk][0]
                pw_sl[sk][br] = fr[sk][1]
            cur = nxt

        out["by_h"][h] = {
            "pw_pe": pw_pe, "pw_sl": pw_sl,
            "seed_pe": {"B": sr["B"][0], "E": sr["E"][0]},
            "seed_sl": {"B": sr["B"][1], "E": sr["E"][1]},
            "z_pt": {"B": z_use[h]["B"][pt_mask], "E": z_use[h]["E"][pt_mask]},
            "ep_pt": {"B": ep_b[pt_mask], "E": ep_e[pt_mask]},
            "sp_pt": {"B": sp_b[pt_mask], "E": sp_e[pt_mask]},
            "vp_pt": {"B": vp_b[pt_mask], "E": vp_e[pt_mask]},
        }
    return out


def main():
    t0 = time.time()
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_full = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="full")
    f_vol2 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_full["ts_pt"]

    sim_v81 = dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_slots_by_horizon={60: 1, 30: 1}, cross_horizon_cd_min=10)
    st0, sd0 = make_streams(ws, f_full, alpha=0.0, horizons=(10, 30, 60))
    r_v81 = eval_purged_8blocks(st0, ts_pt, sd0, **sim_v81)

    print("================ M10A: V8.2 PLATEAU & FAST 16-PT +-15% PERTURBATION GATE ================", flush=True)
    compare_line("BASE V8.1 (6-stream 10/30/60m fl=.595 td=70)", r_v81)

    f_sl_lo = fit_v82_probs_fast(ws, slip_train_bp=1.275, meta_C=0.02, regime_cols="vol2")
    f_sl_hi = fit_v82_probs_fast(ws, slip_train_bp=1.725, meta_C=0.02, regime_cols="vol2")
    f_c_lo  = fit_v82_probs_fast(ws, slip_train_bp=1.500, meta_C=0.017, regime_cols="vol2")
    f_c_hi  = fit_v82_probs_fast(ws, slip_train_bp=1.500, meta_C=0.023, regime_cols="vol2")

    # Test 4 clean candidates where adaptive quantile or floor sits on flat plateau!
    cands = [
        ("V82-1: vol2 a=.50 td=70 fl=.585 (R2c-2)",  0.50, 70, 0.585),
        ("V82-2: vol2 a=.52 td=50 fl=.590",          0.52, 50, 0.590),
        ("V82-3: vol2 a=.52 td=45 fl=.588",          0.52, 45, 0.588),
        ("V82-4: vol2 a=.52 td=40 fl=.585",          0.52, 40, 0.585),
    ]
    for cname, a0, td0, fl0 in cands:
        bkw = dict(adaptive_window_hours=48, adaptive_min_floor=fl0, adaptive_target_daily=td0, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
        st, sd = make_streams(ws, f_vol2, alpha=a0, horizons=(10, 30), veto=-0.15)
        r0 = eval_purged_8blocks(st, ts_pt, sd, **bkw)
        compare_line(cname, r0, r_v81)

        fl_d = (fl0 - 0.50) * 0.15
        pert_list = [
            ("alpha*0.85", f_vol2, dict(alpha=a0*0.85, veto=-0.15), bkw),
            ("alpha*1.15", f_vol2, dict(alpha=a0*1.15, veto=-0.15), bkw),
            ("td*0.85",    f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_target_daily": int(round(td0*0.85))}),
            ("td*1.15",    f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_target_daily": int(round(td0*1.15))}),
            ("fl-15%",     f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_min_floor": round(fl0 - fl_d, 4)}),
            ("fl+15%",     f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_min_floor": round(fl0 + fl_d, 4)}),
            ("win_h*0.85", f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_window_hours": 41}),
            ("win_h*1.15", f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "adaptive_window_hours": 55}),
            ("xh_cd*0.85", f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "cross_horizon_cd_min": 8}),
            ("xh_cd*1.15", f_vol2, dict(alpha=a0, veto=-0.15), {**bkw, "cross_horizon_cd_min": 12}),
            ("veto*0.85",  f_vol2, dict(alpha=a0, veto=-0.1275), bkw),
            ("veto*1.15",  f_vol2, dict(alpha=a0, veto=-0.1725), bkw),
            ("slip*0.85",  f_sl_lo, dict(alpha=a0, veto=-0.15), bkw),
            ("slip*1.15",  f_sl_hi, dict(alpha=a0, veto=-0.15), bkw),
            ("C*0.85",     f_c_lo,  dict(alpha=a0, veto=-0.15), bkw),
            ("C*1.15",     f_c_hi,  dict(alpha=a0, veto=-0.15), bkw),
        ]
        worst_drop = 0.0
        worst_tag = ""
        min_wr = r0["wrs"]
        for pt, fd, mkw, skw in pert_list:
            stp, sdp = make_streams(ws, fd, horizons=(10, 30), **mkw)
            rp = simulate_5slot_v82(stp, ts_pt, adaptive_seed_scores=sdp, slip_bps=1.0, record_trades=False, **skw)
            dr = r0["wrs"] - rp["wrs"]
            if dr > worst_drop:
                worst_drop = dr
                worst_tag = pt
            min_wr = min(min_wr, rp["wrs"])
        print(f"      -> 16-pt +-15% PERT: min={min_wr:.2f}% (all>V8.1={min_wr > r_v81['wrs']}) max_drop={worst_drop:+.2f}% ({worst_tag}) => PASS(<=0.80%)={worst_drop <= 0.80}", flush=True)

    print("\n================ M10B (DIR 6): FIXED FRESHNESS EXPONENTIAL-DECAY CHECK (PRE-TEST 86d) ================", flush=True)
    ref_kw = dict(adaptive_window_hours=48, adaptive_min_floor=0.588, adaptive_target_daily=45, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    r_inf = None
    for tag, hl in [("HL=inf (Equal Expanding)", 0.0), ("HL=90d", 90.0), ("HL=60d", 60.0), ("HL=30d", 30.0)]:
        fh = fit_v82_probs_halflife_fixed(ws, half_life_days=hl, slip_train_bp=1.5)
        st, sd = make_streams(ws, fh, alpha=0.52, horizons=(10, 30), veto=-0.15)
        rh = eval_purged_8blocks(st, ts_pt, sd, **ref_kw)
        if r_inf is None:
            r_inf = rh
            compare_line(f"M10B {tag}", rh, r_v81)
        else:
            compare_line(f"M10B {tag}", rh, r_inf)

    print(f"\nCompleted M10 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
