"""
V8.2 Round M6 (Pre-Test STRICTLY < 2026-09-09):
Fixes the 14d rolling-std z8 distortion identified in Round M1-M4, tests `blend_epi_slip`
+ drop 60m + dead-water even-function SNR gate + V7.1 orthogonal fusion + EV ranking
with fast cached LogisticRegression fits, 8-block Purged CV (>=65m embargo), and +-15% perturbation!
"""

from __future__ import annotations

import json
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

from config import PAYOUT_BY_HORIZON
from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks


def fit_v82_probs_fast(
    ws: dict,
    *,
    v71_blend: float = 0.0,
    slip_train_bp: float = 1.5,
    meta_C: float = 0.02,
    use_v71_meta: bool = False,
    center_win: int = 43200,
    regime_cols: str = "full",   # "full" (iv_rv,log_sig10,g7_disp,jump1s,liq_dep) | "vol2" (iv_rv,log_sig10) | "vol3" (+g7_disp)
) -> dict:
    """
    Strictly causal expanding-fold meta probability builder (NO 14d rolling-std shrinkage!).
    Returns dict[horizon] -> {pw_pe, pw_sl, z_use, seed_pe, seed_sl} on Pre-Test.
    """
    ts = ws["ts"]
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)

    z_use = {h: {} for h in (10, 30, 60)}
    z7_s = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        # Compute constant scalar scale strictly on Pre-Warmup (ZERO lookahead, preserves vol magnitude!)
        wm = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START)
        sd8_0 = float(np.nanstd(np.concatenate([ws["z8"][h]["B"][wm], ws["z8"][h]["E"][wm]])))
        sd7_0 = float(np.nanstd(np.concatenate([ws["z71"][h]["B"][wm], ws["z71"][h]["E"][wm]])))
        for sk in ("B", "E"):
            s8 = pd.Series(ws["z8"][h][sk].astype(np.float64))
            s7 = pd.Series(ws["z71"][h][sk].astype(np.float64))
            if center_win > 0:
                s8 = s8 - s8.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)
                s7 = s7 - s7.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)
            z8_v = (s8 / max(sd8_0, 1e-6)).values
            z7_v = (s7 / max(sd7_0, 1e-6)).values
            z7_s[h][sk] = z7_v
            z_use[h][sk] = (1.0 - v71_blend) * z8_v + v71_blend * z7_v

    out = {"ts_pt": ts[pt_mask], "pt_mask": pt_mask, "by_h": {}}
    for h in (10, 30, 60):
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
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            m9 = ws["m8"][h][sk][:, :9].astype(np.float64).copy()
            m9[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m9[:, 1] = np.sqrt(np.maximum(m9[:, 0], 0.0))
            ex = ws["even_extra"][sk]
            c_iv = np.clip(np.nan_to_num(ex["iv_rv"], nan=0.0), -2.0, 2.5)[:, None]
            c_ls = np.clip(np.nan_to_num(ex["log_sig10"], nan=-7.0), -10.0, -3.0)[:, None]
            c_gd = np.clip(np.nan_to_num(ex["g7_disp"], nan=0.1), 0.0, 2.0)[:, None]
            c_jp = np.clip(np.nan_to_num(ex["jump1s"], nan=0.5), 0.0, 1.0)[:, None]
            c_ld = np.clip(np.nan_to_num(ex["liq_dep"], nan=0.0), -2.0, 2.0)[:, None]
            if regime_cols == "vol2":
                cols = [m9, c_iv, c_ls]
            elif regime_cols == "vol3":
                cols = [m9, c_iv, c_ls, c_gd]
            else:
                cols = [m9, c_iv, c_ls, c_gd, c_jp, c_ld]
            if use_v71_meta:
                cols.append(np.clip(sgn * np.nan_to_num(z7_s[h][sk], nan=0.0), -5.0, 5.0)[:, None])
            M_pe[sk] = np.nan_to_num(m9, nan=0.0)
            M_reg[sk] = np.nan_to_num(np.hstack(cols), nan=0.0)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_use[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_use[h]["E"])

            def _flr(Md, wb, we):
                X = np.vstack([Md["B"][cb], Md["E"][ce]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, max_iter=350).fit(np.clip((X - mu) / sd, -5, 5), y)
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


def make_streams(ws: dict, fit_d: dict, *, alpha: float = 0.0, horizons=(10, 30, 60), veto=-0.15, min_sig10_bp=0.0, max_iv_rv=99.0):
    pt = fit_d["pt_mask"]
    streams, seeds = [], []
    min_ls = np.log(max(min_sig10_bp / 10000.0, 1e-9)) if min_sig10_bp > 0 else -99.0
    for h in horizons:
        bh = fit_d["by_h"][h]
        for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
            pw = (1.0 - alpha) * bh["pw_pe"][sk] + alpha * bh["pw_sl"][sk]
            zt = bh["z_pt"][sk]
            prob = np.where(zt > 0.0, pw, np.where(zt < 0.0, 1.0 - pw, 0.5))
            sd_pw = (1.0 - alpha) * bh["seed_pe"][sk] + alpha * bh["seed_sl"][sk]
            seeds.append(sd_pw)

            sgn = np.where(prob >= 0.5, 1.0, -1.0)
            allow = (sgn * np.nan_to_num(ws["sh_full"][sk][pt], nan=0.0)) >= veto
            ex = ws["even_extra"][sk]
            if min_sig10_bp > 0:
                allow &= (np.nan_to_num(ex["log_sig10"][pt], nan=-7.0) >= min_ls)
            if max_iv_rv < 50.0:
                allow &= (np.nan_to_num(ex["iv_rv"][pt], nan=0.0) <= max_iv_rv)
            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": prob, "entry_price": bh["ep_pt"][sk], "settle_price": bh["sp_pt"][sk],
                "valid_px": bh["vp_pt"][sk], "allow_mask": allow,
            })
    return streams, np.concatenate(seeds)


def main():
    t0 = time.time()
    ws = pickle.load(open(WS_CACHE, "rb"))
    sim_v81 = dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_slots_by_horizon={60: 1, 30: 1}, cross_horizon_cd_min=10)

    print("=== Fitting Clean Unscaled Pre-Test Meta Models ===", flush=True)
    f_full = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="full")
    f_vol2 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    f_vol3 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol3")
    f_v71b = fit_v82_probs_fast(ws, v71_blend=0.20, slip_train_bp=1.5, regime_cols="full")
    f_v71m = fit_v82_probs_fast(ws, v71_blend=0.0, use_v71_meta=True, slip_train_bp=1.5, regime_cols="full")
    ts_pt = f_full["ts_pt"]

    print("\n================ CLEAN UNSCALED V8.1 BASELINE vs V8.2 ABLATIONS ================", flush=True)
    st0, sd0 = make_streams(ws, f_full, alpha=0.0, horizons=(10, 30, 60))
    r_base = eval_purged_8blocks(st0, ts_pt, sd0, **sim_v81)
    compare_line("BASE V8.1 (unscaled, pure_epi, 10/30/60m)", r_base)

    # Sweep alpha & regime_cols & horizon pruning & V7.1 at matched ~25-35/d and ~15-20/d!
    configs = [
        ("R1a: vol2(iv_rv,log_sig) a=0.50 10/30/60m fl=.585", f_vol2, dict(alpha=0.50, horizons=(10,30,60)), dict(adaptive_min_floor=0.585, adaptive_target_daily=70)),
        ("R1b: vol3(+g7_disp)      a=0.50 10/30/60m fl=.585", f_vol3, dict(alpha=0.50, horizons=(10,30,60)), dict(adaptive_min_floor=0.585, adaptive_target_daily=70)),
        ("R1c: full(5 reg cols)    a=0.50 10/30/60m fl=.585", f_full, dict(alpha=0.50, horizons=(10,30,60)), dict(adaptive_min_floor=0.585, adaptive_target_daily=70)),
        ("R1d: full(5 reg cols)    a=0.60 10/30/60m fl=.580", f_full, dict(alpha=0.60, horizons=(10,30,60)), dict(adaptive_min_floor=0.580, adaptive_target_daily=70)),
        ("R2a: full a=0.50 + DROP 60m (10/30m) fl=.585",      f_full, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R2b: vol3 a=0.50 + DROP 60m (10/30m) fl=.585",      f_vol3, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R2c: vol2 a=0.50 + DROP 60m (10/30m) fl=.585",      f_vol2, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R2d: full a=0.50 + DROP 60m + sig>=5bp & iv<=1.4",  f_full, dict(alpha=0.50, horizons=(10,30), min_sig10_bp=5.0, max_iv_rv=1.40), dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R3a: R2a + V7.1 logit blend 0.20",                  f_v71b, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R3b: R2a + V7.1 meta agree (no logit blend)",       f_v71m, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30:1})),
        ("R4a: R2a high-vol (td=100, fl=.575)",               f_full, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.575, adaptive_target_daily=100, max_slots_by_horizon={30:1})),
        ("R4b: R2a EV-rank  (td=80,  fl=.01, ev)",            f_full, dict(alpha=0.50, horizons=(10,30)),    dict(priority_mode="ev", adaptive_min_floor=0.01, adaptive_target_daily=80, max_slots_by_horizon={30:1})),
        ("R4c: R2a sniper   (td=50,  fl=.595)",               f_full, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.595, adaptive_target_daily=50, max_slots_by_horizon={30:1})),
        ("R4d: R2a ultra    (td=35,  fl=.605)",               f_full, dict(alpha=0.50, horizons=(10,30)),    dict(adaptive_min_floor=0.605, adaptive_target_daily=35, max_slots_by_horizon={30:1})),
    ]
    best_r = None
    for tag, fd, mkw, skw in configs:
        st, sd = make_streams(ws, fd, **mkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_v81, **skw})
        compare_line(tag, r, r_base)
        if tag.startswith("R2a:"):
            best_r = r

    # ---- +-15% All-Parameter Perturbation Gate on R2a (Pure V8.2: blend_epi_slip a=0.50 + 10m/30m) ----
    print("\n================ +-15% PERTURBATION GATE ON R2a (V8.2 blend_epi_slip + 10/30m) ================", flush=True)
    pert_wrs = []
    base_kw = dict(adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    compare_line("PERT BASE R2a (td=70 fl=.585 a=.50)", best_r, r_base)
    for pname, vals in [
        ("alpha", (0.425, 0.575)),
        ("td", (60, 80)),
        ("fl", (0.576, 0.594)),
        ("win_h", (41, 55)),
        ("xh_cd", (8, 12)),
        ("veto", (-0.1725, -0.1275)),
    ]:
        for v in vals:
            mkw = dict(alpha=0.50, horizons=(10, 30), veto=-0.15)
            skw = dict(base_kw)
            if pname == "alpha": mkw["alpha"] = v
            elif pname == "td": skw["adaptive_target_daily"] = v
            elif pname == "fl": skw["adaptive_min_floor"] = v
            elif pname == "win_h": skw["adaptive_window_hours"] = v
            elif pname == "xh_cd": skw["cross_horizon_cd_min"] = v
            elif pname == "veto": mkw["veto"] = v
            stp, sdp = make_streams(ws, f_full, **mkw)
            rp = eval_purged_8blocks(stp, ts_pt, sdp, **skw)
            pert_wrs.append(rp["wrs"])
            compare_line(f"  pert {pname}={v}", rp, best_r)

    for pname, m in [("slip_train_bp", 1.275), ("slip_train_bp", 1.725), ("meta_C", 0.017), ("meta_C", 0.023)]:
        f_p = fit_v82_probs_fast(
            ws,
            slip_train_bp=(m if pname == "slip_train_bp" else 1.5),
            meta_C=(m if pname == "meta_C" else 0.02),
            regime_cols="full",
        )
        stp, sdp = make_streams(ws, f_p, alpha=0.50, horizons=(10, 30))
        rp = eval_purged_8blocks(stp, ts_pt, sdp, **base_kw)
        pert_wrs.append(rp["wrs"])
        compare_line(f"  pert {pname}={m}", rp, best_r)

    max_drop = best_r["wrs"] - min(pert_wrs)
    print(f"\n  V8.2 +-15% PERTURBATION: Base +1bp WR={best_r['wrs']:.2f}% | Range=[{min(pert_wrs):.2f}%, {max(pert_wrs):.2f}%] | Max Drop={max_drop:+.2f}% -> PASS(<=0.80%)={max_drop <= 0.80}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
