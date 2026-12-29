"""
Comprehensive Strictly-Causal Pre-Test Ablation Harness (Phases 2, 3, and 4).

STRICT ZERO-SNOOPING:
  - Evaluates EXCLUSIVELY on Pre-Test (`2026-06-15 .. 2026-09-08`, 62.0 active Binance weekdays)
    with Pre-Warmup (`2026-05-01 .. 2026-06-14`) for causal scale/weight/meta initialization.
  - Uses authoritative `sim_binance_exact.py` (`weekend_halt=True`, `funding_blackout=True`,
    `freeze_adapt_when_closed=True`, `observe_vetoed=True`, `reserve_slots_for_1s=2`,
    `max_slots_by_horizon={30:1}`, `cross_horizon_cd_min=10`, tie=LOSS).
  - Outputs complete Keep vs Falsify ablation table, Pareto WR-vs-Volume frontier,
    8-block Purged CV (`>= 65m` embargo), paired bootstrap/McNemar p-values, and
    16-point `+-15%` parameter perturbation gate!
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(r"<repo-root>")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import PAYOUT_BY_HORIZON
from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from m1_v82_iterations import WS_CACHE
from m1_v82_round2 import fit_v82_probs_fast, make_streams
from run_v8_pretest import V8_PRETEST_OOF
from sim_binance_exact import (
    compare_vs_base,
    compute_schedule_masks,
    eval_purged_8blocks_exact,
    format_sim_line,
    simulate_binance_exact,
)

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
PHASE2_OOF_PATH = V83_CACHE / "v83_phase2_oof.pkl"
PHASE3_OOF_PATH = V83_CACHE / "v83_phase3_oof.pkl"
PHASE3C_OOF_PATH = V83_CACHE / "v83_phase3c_2025depth_oof.pkl"

V8_BASE_HEADS = ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret")
ALL_V83_HEADS = (
    "bohn_full", "bohn_core", "bohn_pruned", "bohn_delay",
    "cb", "xgb", "lgb", "mlp", "film", "reg_ret",
    "barrier", "delay_gbdt", "margin_gbdt", "film_margin",
)

# Clean low-DOF structured weights (zero Pre-Test peeking!)
W_V8_LOCKED = {
    10: {"bohn_full": 0.1031, "bohn_core": 0.1143, "bohn_pruned": 0.1066, "cb": 0.0760, "xgb": 0.0730, "lgb": 0.0779, "mlp": 0.1314, "film": 0.1358, "reg_ret": 0.1819},
    30: {"bohn_full": 0.1038, "bohn_core": 0.1869, "bohn_pruned": 0.0870, "cb": 0.1645, "xgb": 0.0816, "lgb": 0.0517, "mlp": 0.1012, "film": 0.0502, "reg_ret": 0.1731},
}

# Balanced Anti-Slippage weights (equal-ish across 0bp + Barrier + Margin + Delayed-Drift, heavier Delayed-Drift on 30m!)
W_V83_BALANCED = {
    10: {
        "bohn_full": 0.07, "bohn_core": 0.08, "bohn_pruned": 0.07, "bohn_delay": 0.06,
        "cb": 0.05, "xgb": 0.05, "lgb": 0.05, "mlp": 0.08, "film": 0.07, "film_margin": 0.08,
        "reg_ret": 0.12, "barrier": 0.10, "margin_gbdt": 0.06, "delay_gbdt": 0.06,
    },
    30: {
        "bohn_full": 0.07, "bohn_core": 0.10, "bohn_pruned": 0.06, "bohn_delay": 0.09,
        "cb": 0.07, "xgb": 0.05, "lgb": 0.04, "mlp": 0.06, "film": 0.04, "film_margin": 0.06,
        "reg_ret": 0.11, "barrier": 0.09, "margin_gbdt": 0.06, "delay_gbdt": 0.10,
    },
}

W_V83_ANTISLIP_HEAVY = {
    10: {
        "bohn_full": 0.05, "bohn_core": 0.06, "bohn_pruned": 0.05, "bohn_delay": 0.08,
        "cb": 0.04, "xgb": 0.04, "lgb": 0.04, "mlp": 0.06, "film": 0.05, "film_margin": 0.10,
        "reg_ret": 0.12, "barrier": 0.14, "margin_gbdt": 0.09, "delay_gbdt": 0.08,
    },
    30: {
        "bohn_full": 0.05, "bohn_core": 0.07, "bohn_pruned": 0.04, "bohn_delay": 0.12,
        "cb": 0.05, "xgb": 0.04, "lgb": 0.03, "mlp": 0.05, "film": 0.03, "film_margin": 0.07,
        "reg_ret": 0.12, "barrier": 0.12, "margin_gbdt": 0.07, "delay_gbdt": 0.14,
    },
}


def build_v83_oof_ensemble(
    oof_pack: dict[str, Any],
    head_weights: dict[int, dict[str, float]],
    *,
    per_symbol_std: bool = True,
    center_win: int = 43200,
    collinearity_free_meta: bool = True,
    weekday_only_meta: bool = True,
    slip_train_bp: float = 1.5,
    meta_C: float = 0.02,
    meta_slip_mode: str = "log_sig",
    meta_nl_weight: float = 0.0,
    meta_logit_match: bool = True,
    extra_meta_cols: tuple[str, ...] = (),  # e.g. ("clv8_disp", "g7_disp")
    lin_nl_lam: float = 0.08,
    xh_weight_10: float = 0.14,
    xh_weight_30: float = 0.15,
    eval_start: pd.Timestamp = PRE_EVAL_START,
    eval_end: pd.Timestamp = PRE_EVAL_END,
    warm_start: pd.Timestamp = PRE_WARM_START,
) -> dict[str, Any]:
    """
    Strictly causal ensemble combination + expanding purged meta calibration.
    EVERY scalar std (`head_stds`, `z_lin_std`, `z_nl_std`, `z_dual_std`, `z_scale_std`) is fit
    STRICTLY on `[warm_start, eval_start)` (ZERO eval-period peeking!).
    """
    ts = pd.DatetimeIndex(oof_pack["ts"])
    wm = (ts >= warm_start) & (ts < eval_start)
    pt = (ts >= eval_start) & (ts <= eval_end)
    sess_open, _, _ = compute_schedule_masks(ts, [10, 30])

    # Step 1: Per-head causal standardization & linear/nonlinear combination
    z_lin = {10: {}, 30: {}}
    z_nl = {10: {}, 30: {}}
    z_dual = {10: {}, 30: {}}
    std_heads = {10: {}, 30: {}}

    for h in (10, 30):
        oo = oof_pack["by_h"][h]["oof"]
        hw = {k: v for k, v in head_weights[h].items() if k in oo and v > 0.0}
        lin_keys = [k for k in hw if k.startswith("bohn_")]
        nl_keys = [k for k in hw if not k.startswith("bohn_")]
        wl_sum = max(sum(hw[k] for k in lin_keys), 1e-9)
        wnl_sum = max(sum(hw[k] for k in nl_keys), 1e-9)
        w_tot = max(sum(hw.values()), 1e-9)
        lin_share = sum(hw[k] for k in lin_keys) / w_tot

        # Compute causal head_stds strictly on Pre-Warmup
        h_stds = {"B": {}, "E": {}}
        for k in hw:
            if per_symbol_std:
                for sk in ("B", "E"):
                    v = oo[k][sk][wm].astype(np.float64)
                    h_stds[sk][k] = max(float(np.nanstd(v)), 1e-6)
            else:
                vp = np.concatenate([oo[k]["B"][wm], oo[k]["E"][wm]]).astype(np.float64)
                sd = max(float(np.nanstd(vp)), 1e-6)
                h_stds["B"][k] = sd
                h_stds["E"][k] = sd

        for sk in ("B", "E"):
            sh = {k: oo[k][sk].astype(np.float64) / h_stds[sk][k] for k in hw}
            zl = sum((hw[k] / wl_sum) * sh[k] for k in lin_keys)
            zn = sum((hw[k] / wnl_sum) * sh[k] for k in nl_keys)
            zd = lin_share * zl + (1.0 - lin_share) * zn
            z_lin[h][sk] = zl
            z_nl[h][sk] = zn
            z_dual[h][sk] = zd
            std_heads[h][sk] = sh

    # Step 2: Cross-horizon fusion + epistemic gap + vol_mult + causal centering + scale normalization
    z_fin = {10: {}, 30: {}}
    z_dual_n = {10: {}, 30: {}}
    epi_gap = {10: {}, 30: {}}

    for h in (10, 30):
        oo = oof_pack["by_h"][h]["oof"]
        for sk in ("B", "E"):
            if per_symbol_std:
                sd_l = max(float(np.nanstd(z_lin[h][sk][wm])), 1e-6)
                sd_n = max(float(np.nanstd(z_nl[h][sk][wm])), 1e-6)
                sd_d = max(float(np.nanstd(z_dual[h][sk][wm])), 1e-6)
            else:
                sd_l = max(float(np.nanstd(np.concatenate([z_lin[h]["B"][wm], z_lin[h]["E"][wm]]))), 1e-6)
                sd_n = max(float(np.nanstd(np.concatenate([z_nl[h]["B"][wm], z_nl[h]["E"][wm]]))), 1e-6)
                sd_d = max(float(np.nanstd(np.concatenate([z_dual[h]["B"][wm], z_dual[h]["E"][wm]]))), 1e-6)

            gap = np.abs(z_lin[h][sk] / sd_l - z_nl[h][sk] / sd_n)
            mult = 1.0 / (1.0 + lin_nl_lam * np.nan_to_num(gap, nan=0.0))
            epi_gap[h][sk] = gap

            other_h = 30 if h == 10 else 10
            xw = xh_weight_10 if h == 10 else xh_weight_30
            zf_raw = z_dual[h][sk] + xw * np.nan_to_num(z_dual[other_h][sk], nan=0.0)
            vm = np.nan_to_num(oo["vol_mult"][sk].astype(np.float64), nan=1.0) if "vol_mult" in oo else 1.0
            zf = zf_raw * mult * vm

            # Strictly causal rolling mean centering (shift(1), zero lookahead)
            if center_win > 0:
                s_zf = pd.Series(zf)
                zf = (s_zf - s_zf.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)).values
                s_zd = pd.Series(z_dual[h][sk])
                zd_c = (s_zd - s_zd.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)).values
            else:
                zd_c = z_dual[h][sk]

            z_fin[h][sk] = zf
            z_dual_n[h][sk] = zd_c / sd_d

    # Normalize z_fin by causal Pre-Warmup std (per-symbol or pooled!)
    z_u = {10: {}, 30: {}}
    for h in (10, 30):
        if per_symbol_std:
            for sk in ("B", "E"):
                sd_z = max(float(np.nanstd(z_fin[h][sk][wm])), 1e-6)
                z_u[h][sk] = z_fin[h][sk] / sd_z
        else:
            sd_z = max(float(np.nanstd(np.concatenate([z_fin[h]["B"][wm], z_fin[h]["E"][wm]]))), 1e-6)
            for sk in ("B", "E"):
                z_u[h][sk] = z_fin[h][sk] / sd_z

    # Step 3: Strictly causal expanding-fold meta probability fitting
    out = {"ts_pt": ts[pt], "pt_mask": pt, "ts_all": ts, "z_u": z_u, "by_h": {}}
    ev_ctx = oof_pack["even_ctx"]

    for h in (10, 30):
        ep_b, sp_b, vp_b, _ = oof_pack["by_h"][h]["targets"]["B"]
        ep_e, sp_e, vp_e, _ = oof_pack["by_h"][h]["targets"]["E"]

        def _wlab(ep, sp, zu_arr, sl_bp: float):
            is_l = zu_arr >= 0.0
            sl = sl_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(
                np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu_arr),
                np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64),
                np.nan,
            )

        w0_b, w0_e = _wlab(ep_b, sp_b, z_u[h]["B"], 0.0), _wlab(ep_e, sp_e, z_u[h]["E"], 0.0)
        ws_b, ws_e = _wlab(ep_b, sp_b, z_u[h]["B"], slip_train_bp), _wlab(ep_e, sp_e, z_u[h]["E"], slip_train_bp)

        M_pe, M_sl = {}, {}
        other_h = 30 if h == 10 else 10
        for sk in ("B", "E"):
            osk = "E" if sk == "B" else "B"
            zu = np.nan_to_num(z_u[h][sk], nan=0.0)
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)

            # Family consensus computed consistently on current std_heads
            fmat = np.column_stack([np.nan_to_num(v, nan=0.0) for v in std_heads[h][sk].values()])
            fam_sd = np.std(fmat, axis=1)
            fam_ma = np.abs(np.mean(fmat, axis=1))
            fam_cv = np.clip(fam_sd / (fam_ma + 0.30), 0.0, 5.0)
            fam_agree = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
            egap = np.clip(np.nan_to_num(epi_gap[h][sk], nan=0.0), 0.0, 5.0)
            xh_10 = np.clip(sgn * np.nan_to_num(z_dual_n[10][sk], nan=0.0), -5.0, 5.0)
            xh_30 = np.clip(sgn * np.nan_to_num(z_dual_n[30][sk], nan=0.0), -5.0, 5.0)
            xh_oth = np.clip(sgn * np.nan_to_num(z_dual_n[other_h][sk], nan=0.0), -5.0, 5.0)
            xas = np.clip(sgn * np.nan_to_num(z_dual_n[h][osk], nan=0.0), -5.0, 5.0)
            sp_c = np.clip(np.nan_to_num(ev_ctx[sk]["spoof"].astype(np.float64), nan=0.0), 0.0, 4.0)
            is_eth_v = np.full(len(ts), 1.0 if sk == "E" else 0.0, dtype=np.float64)

            if collinearity_free_meta:
                pe_cols = [abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_agree, egap, xh_oth, xas, sp_c, is_eth_v]
            else:
                pe_cols = [abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_agree, egap, xh_10, xh_30, xas, sp_c]

            c_iv = np.clip(np.nan_to_num(ev_ctx[sk]["iv_rv"].astype(np.float64), nan=0.0), -2.0, 2.5)
            c_ls = np.clip(np.nan_to_num(ev_ctx[sk]["log_sig10"].astype(np.float64), nan=-7.0), -10.0, -3.0)
            sig_bp = np.clip(np.exp(c_ls) * 10000.0 * np.sqrt(h / 10.0), 2.0, 250.0)
            inv_sig = np.clip(10.0 / sig_bp, 0.0, 4.0)
            exp_bp = np.clip(abs_zu * sig_bp / 20.0, 0.0, 10.0)
            log_exp = np.log1p(np.maximum(abs_zu * sig_bp / 10.0, 0.0))
            if meta_slip_mode == "bach_only":
                sl_cols = list(pe_cols) + [c_iv, inv_sig, exp_bp]
            elif meta_slip_mode == "log_exp":
                sl_cols = list(pe_cols) + [c_iv, inv_sig, log_exp]
            else:
                sl_cols = list(pe_cols) + [c_iv, c_ls]
            for ec in extra_meta_cols:
                if ec in ev_ctx[sk]:
                    sl_cols.append(np.clip(np.nan_to_num(ev_ctx[sk][ec].astype(np.float64), nan=0.0), 0.0, 2.5))

            M_pe[sk] = np.column_stack(pe_cols)
            M_sl[sk] = np.column_stack(sl_cols)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= warm_start) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_u[h]["B"])
            ce = (ts >= warm_start) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_u[h]["E"])
            if weekday_only_meta:
                cb &= sess_open
                ce &= sess_open

            def _lgt(p):
                pc = np.clip(p, 1e-4, 1.0 - 1e-4)
                return np.log(pc / (1.0 - pc))

            def _sig(x):
                return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

            def _flr(Md, wb, we, is_slip: bool = False):
                X = np.vstack([Md["B"][cb], Md["E"][ce]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                Xs = np.clip((X - mu) / sd, -5.0, 5.0)
                clf = LogisticRegression(C=meta_C, max_iter=350).fit(Xs, y)
                gm_pack = None
                if meta_nl_weight > 0.0:
                    mono = [1, 1, -1, 1, -1] + [0] * (X.shape[1] - 5)
                    if is_slip and meta_slip_mode == "log_sig" and X.shape[1] >= 11:
                        mono[10] = 1
                    elif is_slip and meta_slip_mode in ("bach_only", "log_exp") and X.shape[1] >= 12:
                        mono[10] = -1
                        mono[11] = 1
                    gm = lgb.LGBMClassifier(
                        n_estimators=90, max_depth=2, num_leaves=4, learning_rate=0.04,
                        min_child_samples=1200, subsample=0.75, subsample_freq=1, colsample_bytree=0.80,
                        reg_lambda=80.0, reg_alpha=15.0, monotone_constraints=mono,
                        n_jobs=8, random_state=42 + h, verbose=-1,
                    ).fit(X[::2], y[::2])
                    if meta_logit_match:
                        ll = _lgt(clf.predict_proba(Xs[::2])[:, 1])
                        lg = _lgt(gm.booster_.predict(X[::2]))
                        gm_pack = (gm, float(lg.mean()), max(float(lg.std()), 1e-6), float(ll.mean()), max(float(ll.std()), 1e-6))
                    else:
                        gm_pack = gm
                return clf, mu, sd, gm_pack

            def _pred_meta(tup, Xte):
                clf, mu, sd, gm_pack = tup
                p_lr = clf.predict_proba(np.clip((Xte - mu) / sd, -5.0, 5.0))[:, 1]
                if gm_pack is None or meta_nl_weight <= 0.0:
                    return np.clip(p_lr, 0.50, 0.98)
                if isinstance(gm_pack, tuple):
                    gm, g_mu, g_sd, l_mu, l_sd = gm_pack
                    ll = _lgt(p_lr)
                    lg_m = ((_lgt(gm.booster_.predict(Xte)) - g_mu) / g_sd) * l_sd + l_mu
                    return np.clip(_sig((1.0 - meta_nl_weight) * ll + meta_nl_weight * lg_m), 0.50, 0.98)
                return np.clip((1.0 - meta_nl_weight) * p_lr + meta_nl_weight * gm_pack.booster_.predict(Xte), 0.50, 0.98)

            l0 = _flr(M_pe, w0_b, w0_e, is_slip=False)
            l1 = _flr(M_sl, ws_b, ws_e, is_slip=True)
            res = {}
            for sk in ("B", "E"):
                res[sk] = (_pred_meta(l0, M_pe[sk][te_mask]), _pred_meta(l1, M_sl[sk][te_mask]))
            return res

        seed_m = (ts >= eval_start - pd.Timedelta(days=7)) & (ts < eval_start) & sess_open
        sr = _fit_pred(eval_start - pd.Timedelta(days=7) - pd.Timedelta(minutes=h), seed_m)

        n_pt = int(pt.sum())
        pw_pe = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        pw_sl = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        cur = eval_start
        while cur <= eval_end:
            nxt = min(cur + pd.Timedelta(days=14), eval_end + pd.Timedelta(minutes=1))
            bm = (ts >= cur) & (ts < nxt)
            br = bm[pt]
            fr = _fit_pred(cur - pd.Timedelta(minutes=h), bm)
            for sk in ("B", "E"):
                pw_pe[sk][br] = fr[sk][0]
                pw_sl[sk][br] = fr[sk][1]
            cur = nxt

        out["by_h"][h] = {
            "pw_pe": pw_pe, "pw_sl": pw_sl,
            "seed_pe": {"B": sr["B"][0], "E": sr["E"][0]},
            "seed_sl": {"B": sr["B"][1], "E": sr["E"][1]},
            "z_pt": {"B": z_u[h]["B"][pt], "E": z_u[h]["E"][pt]},
            "ep_pt": {"B": ep_b[pt], "E": ep_e[pt]},
            "sp_pt": {"B": sp_b[pt], "E": sp_e[pt]},
            "vp_pt": {"B": vp_b[pt], "E": vp_e[pt]},
        }
    return out


def build_streams_v83(
    oof_pack: dict[str, Any],
    fit_d: dict[str, Any],
    *,
    alpha: float = 0.50,
    veto: float = -0.15,
    per_h_seed: bool = False,
) -> tuple[list[dict[str, Any]], np.ndarray | dict[int, np.ndarray]]:
    pt = fit_d["pt_mask"]
    streams = []
    seeds_all = []
    seeds_by_h: dict[int, list[np.ndarray]] = {10: [], 30: []}
    for h in (10, 30):
        bh = fit_d["by_h"][h]
        for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
            pw = (1.0 - alpha) * bh["pw_pe"][sk] + alpha * bh["pw_sl"][sk]
            zt = bh["z_pt"][sk]
            prob = np.where(zt > 0.0, pw, np.where(zt < 0.0, 1.0 - pw, 0.5))
            sd_pw = (1.0 - alpha) * bh["seed_pe"][sk] + alpha * bh["seed_sl"][sk]
            seeds_all.append(sd_pw)
            seeds_by_h[h].append(sd_pw)
            sgn = np.where(prob >= 0.5, 1.0, -1.0)
            sh_v = np.nan_to_num(oof_pack["even_ctx"][sk]["shadow"][pt], nan=0.0)
            allow = (sgn * sh_v) >= veto
            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": prob, "entry_price": bh["ep_pt"][sk], "settle_price": bh["sp_pt"][sk],
                "valid_px": bh["vp_pt"][sk], "allow_mask": allow,
            })
    if per_h_seed:
        return streams, {h: np.concatenate(v) for h, v in seeds_by_h.items()}
    return streams, np.concatenate(seeds_all)


def merge_phase2_with_v8(p3_ref: dict[str, Any]) -> dict[str, Any]:
    """Combine original V8 Pre-Test OOF (9 heads) + Phase 2 new heads (5 heads on V8 features) cleanly."""
    v8_raw = pickle.load(open(V8_PRETEST_OOF, "rb"))
    p2_raw = pickle.load(open(PHASE2_OOF_PATH, "rb"))
    ts_full = pd.DatetimeIndex(p2_raw["ts"])
    save_m = ts_full >= PRE_WARM_START
    merged = {
        "ts": p3_ref["ts"],
        "even_ctx": p3_ref["even_ctx"],
        "by_h": {},
    }
    for h in (10, 30):
        oo = {}
        for k in V8_BASE_HEADS + ("vol_mult",):
            oo[k] = {
                "B": v8_raw[h]["oof"][k]["B"][save_m].astype(np.float32),
                "E": v8_raw[h]["oof"][k]["E"][save_m].astype(np.float32),
            }
        for k, d in p2_raw["by_h"][h]["oof"].items():
            oo[k] = {"B": d["B"][save_m].astype(np.float32), "E": d["E"][save_m].astype(np.float32)}
        merged["by_h"][h] = {"oof": oo, "targets": p3_ref["by_h"][h]["targets"]}
    return merged


def print_head_auc_diagnostics(tag: str, pack: dict[str, Any]) -> None:
    ts = pd.DatetimeIndex(pack["ts"])
    pt = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END) & (ts.weekday < 5)
    print(f"\n--- Individual Head Pre-Test Weekday AUC & Top-3% +1bp WR ({tag}) ---", flush=True)
    for h in (10, 30):
        oo = pack["by_h"][h]["oof"]
        ep_b, sp_b, vp_b, y_b = pack["by_h"][h]["targets"]["B"]
        ep_e, sp_e, vp_e, y_e = pack["by_h"][h]["targets"]["E"]
        rb_b = (sp_b / np.maximum(ep_b, 1e-12) - 1.0) * 10000.0
        rb_e = (sp_e / np.maximum(ep_e, 1e-12) - 1.0) * 10000.0
        print(f"  [{h}m]")
        for k in sorted(oo.keys()):
            if k == "vol_mult":
                continue
            aucs, w1s, w28s = [], [], []
            for sk, y, rb in (("B", y_b, rb_b), ("E", y_e, rb_e)):
                z = oo[k][sk].astype(np.float64)
                m = pt & np.isfinite(z) & np.isfinite(y)
                aucs.append(float(roc_auc_score(y[m], z[m])))
                q = float(np.quantile(np.abs(z[m]), 0.97))
                tm = np.abs(z[m]) >= q
                l = z[m][tm] >= 0
                w1s.append(float(np.mean(np.where(l, rb[m][tm] > 1.0, rb[m][tm] < -1.0)) * 100.0))
                w28s.append(float(np.mean(np.where(l, rb[m][tm] > 2.8, rb[m][tm] < -2.8)) * 100.0))
            print(f"    {k:14s}: AUC={np.mean(aucs):.5f} (B:{aucs[0]:.4f}/E:{aucs[1]:.4f}) | Top3% +1bp={np.mean(w1s):5.2f}% (B:{w1s[0]:4.1f}/E:{w1s[1]:4.1f}) | +2.8bp={np.mean(w28s):5.2f}%")


def run_perturbation_gate(pack: dict[str, Any], base_cfg: dict[str, Any], r_base: dict[str, Any], r_v82: dict[str, Any]) -> dict[str, Any]:
    """Full 16-point +-15% parameter perturbation robustness gate (assert max drop <= 0.80%)."""
    f0 = build_v83_oof_ensemble(pack, base_cfg["weights"], **base_cfg["ens_kw"])
    ts_pt = f0["ts_pt"]
    a0 = base_cfg["alpha"]
    veto0 = base_cfg["veto"]
    skw0 = dict(base_cfg["sim_kw"])
    td0 = skw0["adaptive_target_daily"]
    fl0 = skw0["adaptive_min_floor"]
    wh0 = skw0["adaptive_window_hours"]
    xh0 = skw0["cross_horizon_cd_min"]
    sl0 = base_cfg["ens_kw"].get("slip_train_bp", 1.5)
    c0 = base_cfg["ens_kw"].get("meta_C", 0.02)

    f_sl_lo = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**base_cfg["ens_kw"], "slip_train_bp": sl0 * 0.85})
    f_sl_hi = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**base_cfg["ens_kw"], "slip_train_bp": sl0 * 1.15})
    f_c_lo = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**base_cfg["ens_kw"], "meta_C": c0 * 0.85})
    f_c_hi = build_v83_oof_ensemble(pack, base_cfg["weights"], **{**base_cfg["ens_kw"], "meta_C": c0 * 1.15})

    def _scale_fl(fl, sign):
        if isinstance(fl, dict):
            return {k: round(v + sign * (v - 0.50) * 0.15, 4) for k, v in fl.items()}
        return round(fl + sign * (fl - 0.50) * 0.15, 4)

    def _scale_td(td, mult):
        if isinstance(td, dict):
            return {k: int(round(v * mult)) for k, v in td.items()}
        return int(round(td * mult))

    per_h_seed = isinstance(td0, dict)
    pts = [
        ("alpha*0.85", f0, min(1.0, a0 * 0.85), veto0, skw0),
        ("alpha*1.15", f0, min(1.0, a0 * 1.15), veto0, skw0),
        ("td*0.85", f0, a0, veto0, {**skw0, "adaptive_target_daily": _scale_td(td0, 0.85)}),
        ("td*1.15", f0, a0, veto0, {**skw0, "adaptive_target_daily": _scale_td(td0, 1.15)}),
        ("fl-15%", f0, a0, veto0, {**skw0, "adaptive_min_floor": _scale_fl(fl0, -1)}),
        ("fl+15%", f0, a0, veto0, {**skw0, "adaptive_min_floor": _scale_fl(fl0, +1)}),
        ("win_h*0.85", f0, a0, veto0, {**skw0, "adaptive_window_hours": int(round(wh0 * 0.85))}),
        ("win_h*1.15", f0, a0, veto0, {**skw0, "adaptive_window_hours": int(round(wh0 * 1.15))}),
        ("xh_cd*0.85", f0, a0, veto0, {**skw0, "cross_horizon_cd_min": max(1, int(round(xh0 * 0.85)))}),
        ("xh_cd*1.15", f0, a0, veto0, {**skw0, "cross_horizon_cd_min": int(round(xh0 * 1.15))}),
        ("veto*0.85", f0, a0, veto0 * 0.85, skw0),
        ("veto*1.15", f0, a0, veto0 * 1.15, skw0),
        ("slip*0.85", f_sl_lo, a0, veto0, skw0),
        ("slip*1.15", f_sl_hi, a0, veto0, skw0),
        ("metaC*0.85", f_c_lo, a0, veto0, skw0),
        ("metaC*1.15", f_c_hi, a0, veto0, skw0),
    ]
    wrs1, wrs28 = [], []
    worst_drop, worst_tag = 0.0, ""
    for tag, fd, a, v, skw in pts:
        st, sd = build_streams_v83(pack, fd, alpha=a, veto=v, per_h_seed=per_h_seed)
        rp = simulate_binance_exact(st, ts_pt, adaptive_seed_scores=sd, record_trades=False, **skw)
        wrs1.append(rp["wr1"])
        wrs28.append(rp["wr28"])
        dr = r_base["wr1"] - rp["wr1"]
        if dr > worst_drop:
            worst_drop = dr
            worst_tag = tag
    return {
        "min_wr1": min(wrs1), "max_wr1": max(wrs1),
        "min_wr28": min(wrs28), "max_wr28": max(wrs28),
        "max_drop_wr1": worst_drop, "worst_tag": worst_tag,
        "all_beat_v82": min(wrs1) > r_v82["wr1"],
        "pass_gate": worst_drop <= 0.80,
    }


def main():
    t0 = time.time()
    p3 = pickle.load(open(PHASE3_OOF_PATH, "rb"))
    p2_merged = merge_phase2_with_v8(p3)
    p3c = pickle.load(open(PHASE3C_OOF_PATH, "rb")) if PHASE3C_OOF_PATH.exists() else None
    ts_pt = pd.DatetimeIndex(p3["ts"])
    ts_pt = ts_pt[(ts_pt >= PRE_EVAL_START) & (ts_pt <= PRE_EVAL_END)]

    sim_v82 = dict(
        max_open_orders=5, reserve_slots_for_1s=2,
        adaptive_target_daily=70, adaptive_window_hours=48, adaptive_min_floor=0.585,
        max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10,
        freeze_adapt_when_closed=True, observe_vetoed=True,
    )

    print("================================================================================")
    print("  V8.3 PRE-TEST SYSTEMATIC ABLATION (PHASES 2, 3, 4 | STRICTLY < 2026-09-09)")
    print("================================================================================", flush=True)

    # Diagnostics: Individual head AUC & Top-3% +1bp/+2.8bp WR
    print_head_auc_diagnostics("Phase 2 (V8 feats + New Heads)", p2_merged)
    print_head_auc_diagnostics("Phase 3 (V8.3 feats + All 14 Heads)", p3)
    if p3c is not None:
        print_head_auc_diagnostics("Phase 3C (2025-01..07 Depth + V8.3 feats)", p3c)

    # R0: Exact V8.2 Baseline (repaired cache targets, exact V8 heads + old pooled stds + old collinear meta)
    f_r0 = build_v83_oof_ensemble(
        p2_merged, W_V8_LOCKED,
        per_symbol_std=False, center_win=43200, collinearity_free_meta=False, weekday_only_meta=False,
        slip_train_bp=1.5, meta_C=0.02,
    )
    st_r0, sd_r0 = build_streams_v83(p2_merged, f_r0, alpha=0.50, veto=-0.15)
    r0 = eval_purged_8blocks_exact(st_r0, ts_pt, sd_r0, **sim_v82)

    print("\n================ PHASE 2 -> PHASE 3 -> PHASE 4 ABLATION TABLE ================", flush=True)
    print(format_sim_line("R0: V8.2 BASE (Repaired Cache, Exact Sim)", r0), flush=True)

    ablation_rows = []
    def _run_row(tag, pack, weights, ens_kw, alpha=0.50, veto=-0.15, sim_kw_ov=None):
        skw = {**sim_v82, **(sim_kw_ov or {})}
        per_h = isinstance(skw.get("adaptive_target_daily"), dict)
        fd = build_v83_oof_ensemble(pack, weights, **ens_kw)
        st, sd = build_streams_v83(pack, fd, alpha=alpha, veto=veto, per_h_seed=per_h)
        r = eval_purged_8blocks_exact(st, ts_pt, sd, **skw)
        print(format_sim_line(tag, r, r0), flush=True)
        ablation_rows.append((tag, r, compare_vs_base(r, r0, n_boot=1000)))
        return r

    # --- Phase 2: Pure Anti-Slippage Base Heads (on V8 features!) ---
    old_meta = dict(per_symbol_std=False, center_win=43200, collinearity_free_meta=False, weekday_only_meta=False, slip_train_bp=1.5, meta_C=0.02)
    w_p2a = {
        10: {**{k: v * 0.70 for k, v in W_V8_LOCKED[10].items()}, "barrier": 0.12, "margin_gbdt": 0.09, "film_margin": 0.09},
        30: {**{k: v * 0.70 for k, v in W_V8_LOCKED[30].items()}, "barrier": 0.12, "margin_gbdt": 0.09, "film_margin": 0.09},
    }
    w_p2b = {
        10: {**{k: v * 0.76 for k, v in W_V8_LOCKED[10].items()}, "bohn_delay": 0.10, "delay_gbdt": 0.14},
        30: {**{k: v * 0.72 for k, v in W_V8_LOCKED[30].items()}, "bohn_delay": 0.12, "delay_gbdt": 0.16},
    }
    _run_row("P2A: +Barrier+Margin+FilmMrg (V8 feats)", p2_merged, w_p2a, old_meta)
    _run_row("P2B: +DelayedDrift[1m->h] (V8 feats)",    p2_merged, w_p2b, old_meta)
    _run_row("P2C: Combined 14-Head Bal (V8 feats)",     p2_merged, W_V83_BALANCED, old_meta)
    _run_row("P2D: Combined 14-Head HeavyAS (V8 feats)", p2_merged, W_V83_ANTISLIP_HEAVY, old_meta)

    # --- Phase 3: V8.3 Orthogonal Features (Multipair Flows + 8-Venue CLV + Demeaned PMK) ---
    _run_row("P3A: V8.3 Feats + V8-9Heads only",         p3, W_V8_LOCKED, old_meta)
    _run_row("P3B: V8.3 Feats + 14-Head Balanced",       p3, W_V83_BALANCED, old_meta)
    _run_row("P3C: V8.3 Feats + 14-Head HeavyAS",        p3, W_V83_ANTISLIP_HEAVY, old_meta)
    if p3c is not None:
        _run_row("P3D: +2025-01..07 Depth (Bal 14-Head)", p3c, W_V83_BALANCED, old_meta)
        _run_row("P3E: +2025-01..07 Depth (HeavyAS)",     p3c, W_V83_ANTISLIP_HEAVY, old_meta)

    # Pick strongest base OOF pack between p3 and p3c for Phase 4 sweeps (always also check p3!)
    best_pack = p3
    best_w = W_V83_BALANCED
    if p3c is not None:
        r_p3b = [x[1] for x in ablation_rows if x[0].startswith("P3B:")][0]
        r_p3d = [x[1] for x in ablation_rows if x[0].startswith("P3D:")][0]
        if r_p3d["wr1"] > r_p3b["wr1"] and r_p3d["wr28"] > r_p3b["wr28"]:
            best_pack = p3c
            print("  >>> Selecting 2025-Depth pack (P3D) for Phase 4!", flush=True)

    # --- Phase 4: Per-Symbol Scaling, Collinearity-Free Weekday Meta, Causal Bias & Volume ---
    print("\n================ PHASE 4: CALIBRATION, META, CAUSAL BIAS & VOLUME ================", flush=True)
    _run_row("P4A: +Per-Symbol head_stds & z_scale",     best_pack, best_w, {**old_meta, "per_symbol_std": True})
    _run_row("P4B: +Collin-Free Meta + is_eth",          best_pack, best_w, {**old_meta, "per_symbol_std": True, "collinearity_free_meta": True})
    _run_row("P4C: +Weekday-Only Meta Fit",              best_pack, best_w, {**old_meta, "per_symbol_std": True, "collinearity_free_meta": True, "weekday_only_meta": True})
    _run_row("P4D: Causal Bias (center_win=0, feat-only)", best_pack, best_w, {**old_meta, "per_symbol_std": True, "collinearity_free_meta": True, "weekday_only_meta": True, "center_win": 0})
    _run_row("P4E: +clv8_disp + g7_disp in Meta",        best_pack, best_w, {**old_meta, "per_symbol_std": True, "collinearity_free_meta": True, "weekday_only_meta": True, "extra_meta_cols": ("clv8_disp", "g7_disp")})

    # Slippage meta targets & alpha blends
    clean_meta = dict(per_symbol_std=True, center_win=43200, collinearity_free_meta=True, weekday_only_meta=True, slip_train_bp=1.5, meta_C=0.02)
    for sl_bp, al, fl in [(1.5, 0.70, 0.580), (2.0, 0.50, 0.580), (2.0, 0.70, 0.575), (2.5, 0.60, 0.575)]:
        _run_row(f"P4F: slip={sl_bp}bp a={al:.2f} fl={fl:.3f}", best_pack, best_w, {**clean_meta, "slip_train_bp": sl_bp}, alpha=al, sim_kw_ov={"adaptive_min_floor": fl})

    # Pareto WR vs Daily Volume Frontier & Conditional 30m Expansion
    print("\n================ PARETO FRONTIER (WR vs DAILY VOLUME & CONDITIONAL 30m) ================", flush=True)
    for tag, skw_ov, al in [
        ("PAR-1: Shared td=60 fl=.588",  dict(adaptive_target_daily=60, adaptive_min_floor=0.588), 0.50),
        ("PAR-2: Shared td=70 fl=.585",  dict(adaptive_target_daily=70, adaptive_min_floor=0.585), 0.50),
        ("PAR-3: Shared td=80 fl=.582",  dict(adaptive_target_daily=80, adaptive_min_floor=0.582), 0.50),
        ("PAR-4: Shared td=90 fl=.580",  dict(adaptive_target_daily=90, adaptive_min_floor=0.580), 0.50),
        ("PAR-5: Shared td=100 fl=.578", dict(adaptive_target_daily=100, adaptive_min_floor=0.578), 0.50),
        ("PAR-6: EV-prio td=80 fl=.12",  dict(priority_mode="ev", adaptive_target_daily=80, adaptive_min_floor=0.06), 0.50),
        ("PAR-7: Indep 10m=55 30m=25",   dict(adaptive_target_daily={10: 55, 30: 25}, adaptive_min_floor={10: 0.585, 30: 0.582}), 0.50),
        ("PAR-8: Indep 10m=60 30m=30",   dict(adaptive_target_daily={10: 60, 30: 30}, adaptive_min_floor={10: 0.583, 30: 0.580}), 0.50),
    ]:
        _run_row(tag, best_pack, best_w, clean_meta, alpha=al, sim_kw_ov=skw_ov)

    # Also test HeavyAS weights with clean Phase 4 meta!
    print("\n================ HEAVY-AS + CLEAN PHASE 4 META CHECK ================", flush=True)
    for tag, skw_ov, al in [
        ("HAS-1: HeavyAS clean td=70 fl=.585", dict(adaptive_target_daily=70, adaptive_min_floor=0.585), 0.50),
        ("HAS-2: HeavyAS clean td=80 fl=.582", dict(adaptive_target_daily=80, adaptive_min_floor=0.582), 0.50),
        ("HAS-3: HeavyAS slip2 a=.60 td=80",   dict(adaptive_target_daily=80, adaptive_min_floor=0.575), 0.60),
    ]:
        ek = {**clean_meta, "slip_train_bp": 2.0 if "slip2" in tag else 1.5}
        _run_row(tag, best_pack, W_V83_ANTISLIP_HEAVY, ek, alpha=al, sim_kw_ov=skw_ov)

    # Run 16-pt +-15% Perturbation Gate on top clean candidates (>= 21.2/wkd!)
    print("\n================ 16-PT +-15% PERTURBATION ROBUSTNESS GATE ================", flush=True)
    for cname, w_use, ek_use, a_use, skw_ov in [
        ("CAND-A (Bal P4C td=70 fl=.585)", best_w, clean_meta, 0.50, dict(adaptive_target_daily=70, adaptive_min_floor=0.585)),
        ("CAND-B (Bal P4C td=80 fl=.582)", best_w, clean_meta, 0.50, dict(adaptive_target_daily=80, adaptive_min_floor=0.582)),
        ("CAND-C (HeavyAS P4C td=70 fl=.585)", W_V83_ANTISLIP_HEAVY, clean_meta, 0.50, dict(adaptive_target_daily=70, adaptive_min_floor=0.585)),
    ]:
        cfg = {"weights": w_use, "ens_kw": ek_use, "alpha": a_use, "veto": -0.15, "sim_kw": {**sim_v82, **skw_ov}}
        fd = build_v83_oof_ensemble(best_pack, w_use, **ek_use)
        st, sd = build_streams_v83(best_pack, fd, alpha=a_use, veto=-0.15)
        rb = eval_purged_8blocks_exact(st, ts_pt, sd, **cfg["sim_kw"])
        pg = run_perturbation_gate(best_pack, cfg, rb, r0)
        cmp = compare_vs_base(rb, r0, n_boot=2000)
        print(
            f"  {cname:36s} | +1bp={rb['wr1']:.2f}% ({cmp['d_wr1']:+.2f}%, blk={cmp['blk_wr1_wins']}/8, p={cmp['p_boot_wr1_1s']:.3f}) | "
            f"+2.8bp={rb['wr28']:.2f}% ({cmp['d_wr28']:+.2f}%) | {rb['per_wkd']:.1f}/wkd | "
            f"16pt-PERT=[{pg['min_wr1']:.2f}%,{pg['max_wr1']:.2f}%] maxDrop={pg['max_drop_wr1']:+.2f}% ({pg['worst_tag']}) PASS={pg['pass_gate']}",
            flush=True,
        )

    print(f"\nPhase 4 ablation completed in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
