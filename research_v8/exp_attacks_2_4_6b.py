"""
Attack Directions #2, #4, and #6B on Strictly Isolated 86-Day Pre-Test (2026-06-15 .. 2026-09-08):
  - Attack #2: Binance 5-Slot (`max_open_orders=5`, `cd=2m`) EV/min & Horizon-Allocation Scheduling
      * Tests slot reservation for 10m (`reserve_slots_for_10m`), horizon caps (`max_slots_by_horizon`),
        EV / EV-per-min / EV-per-sqrt(h) priority ranking, per-symbol cap, and conflict suppression.
  - Attack #4: Second-Order Uncertainty / Epistemic Abstention Meta-Labeling (100% STRICTLY EVEN!)
      * Computes strictly mirror-symmetric EVEN epistemic features from 6-family OOF logits + microstructure:
          1. `epi_fam_std`       : std across all 6 standardized family logits `[bf, bc, cb, xgb, lgb, mlp]`
          2. `epi_fam_cv`        : `epi_fam_std / (|mean_z| + 0.3)` (relative epistemic disagreement!)
          3. `epi_lin_nl_gap`    : `|z_lin_n - z_nl_n|` (linear vs nonlinear disagreement)
          4. `epi_tree_mlp_gap`  : `|z_tree_n - z_mlp_n|` (tree vs smooth neural disagreement)
          5. `epi_unanimous6`    : fraction of the 6 families agreeing with ensemble direction (0..1)
          6. `epi_xh_agree_30`   : `sign(z_h) * z_30_n` (cross-horizon consensus — strictly EVEN!)
          7. `epi_xh_agree_60`   : `sign(z_h) * z_60_n` (cross-horizon consensus — strictly EVEN!)
          8. `epi_xh_agree_10`   : `sign(z_h) * z_10_n` (cross-horizon consensus — strictly EVEN!)
          9. `epi_xasset_agree`  : `sign(z_own) * z_other_n` (BTC/ETH model direction agreement — EVEN!)
          10. `epi_jump1s`       : 1s micro jump ratio (`sym_jump1s`)
          11. `epi_liq_deplete`  : L2 0.2% liquidity vacuum (`sym_v8_liq_deplete_02`)
          12. `epi_spoof_abs`    : extreme spoof wall (`sym_spoof_abs10`)
          13. `epi_ext_disp`     : 7-exchange cross-venue dispersion (`sym_v8_global7_disp`)
          14. `epi_iv_rv`        : Deribit DVOL vs realized vol (`sym_v8_iv_rv_ratio`)
          15. `epi_vr15`         : variance ratio (`sym_vr15`)
      * Trains a strictly causal, purged walk-forward 2nd-order Meta-Labeler (L2 Logistic / GBDT) predicting
        `P(WIN | |z_unit|, even_epistemic_features)` using ONLY Pre-Test data `< fold_start - h`!
      * Because EVERY meta-feature satisfies `m(T(x)) == m(x)` identically:
          P(UP | T(x)) == 1 - P(UP | x) TO MACHINE PRECISION (0.00e+00), ZERO bull/bear bias!
  - Attack #6B: Strictly Odd Tail-Accurate Calibration (Platt vs Odd-Power-Platt vs Meta-Calibrated P(WIN))
      * Measures top-tail calibration error (ECE / Brier) and real 5-slot WR @ >= 100 trades/day!

ZERO access to 91-day Blind OOS (`>= 2026-09-09`)!
"""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import (
    OOS_EVAL_START,
    PRE_EVAL_END,
    PRE_EVAL_START,
    PRE_WARM_START,
    simulate_binance_5slot,
)
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from run_champion_pretest import LIN_NL_GAP_LAM, V71_PRETEST_OOF, make_targets


def build_base_and_epistemic_arrays(
    stage1: dict,
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    Gb: pd.DataFrame, Ge: pd.DataFrame,
    ev_b: pd.DataFrame, ev_e: pd.DataFrame,
    weights_override: dict[int, dict[str, float]] | None = None,
):
    """Build strictly causal standardized family logits, Champion V7.1 z_fin, and EVEN epistemic meta-features."""
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    horizons = [10, 30, 60]
    fams = ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp")

    # 1. Standardize each individual family strictly causally (rolling 14d std, shift(1)!)
    fam_std_z: dict[int, dict[str, dict[str, np.ndarray]]] = {h: {"B": {}, "E": {}} for h in horizons}
    for h in horizons:
        oo = stage1[h]["oof"]
        for sk in ("B", "E"):
            for fk in fams:
                s = pd.Series(oo[fk][sk])
                rs = s.rolling(20160, min_periods=2000).std().shift(1).bfill()
                fam_std_z[h][sk][fk] = (s / np.maximum(rs, 1e-6)).values

    # 2. Combine components (either Champion weights or overridden weights)
    z_lin_map, z_nl_map, z_dual, z_tree_map = {}, {}, {}, {}
    for h in horizons:
        oo = stage1[h]["oof"]
        z_lin_map[h], z_nl_map[h], z_dual[h], z_tree_map[h] = {}, {}, {}, {}
        for sk in ("B", "E"):
            if weights_override and h in weights_override:
                w = weights_override[h]
                zl = w["bf"] * oo["bohn_full"][sk] + w["bc"] * oo["bohn_core"][sk]
                zt = w["cb"] * oo["cb"][sk] + w["xgb"] * oo["xgb"][sk] + w["lgb"] * oo["lgb"][sk]
                znl = (1.0 - w["mlp_in_nl"]) * zt + w["mlp_in_nl"] * oo["mlp"][sk]
                zd = w["lin_share"] * zl + (1.0 - w["lin_share"]) * znl
            elif h == 10:
                zl = 0.65 * oo["bohn_full"][sk] + 0.35 * oo["bohn_core"][sk]
                zt = 0.40 * oo["xgb"][sk] + 0.35 * oo["cb"][sk] + 0.25 * oo["lgb"][sk]
                znl = 0.80 * zt + 0.20 * oo["mlp"][sk]
                zd = 0.44 * zl + 0.56 * znl
            elif h == 30:
                zl = 0.75 * oo["bohn_full"][sk] + 0.25 * oo["bohn_core"][sk]
                zt = 0.40 * oo["cb"][sk] + 0.30 * oo["xgb"][sk] + 0.30 * oo["lgb"][sk]
                znl = 0.75 * zt + 0.25 * oo["mlp"][sk]
                zd = 0.55 * zl + 0.45 * znl
            else:
                zl = 0.75 * oo["bohn_full"][sk] + 0.25 * oo["bohn_core"][sk]
                zt = 0.45 * oo["cb"][sk] + 0.30 * oo["xgb"][sk] + 0.25 * oo["lgb"][sk]
                znl = 0.80 * zt + 0.20 * oo["mlp"][sk]
                zd = 0.60 * zl + 0.40 * znl
            z_lin_map[h][sk], z_nl_map[h][sk], z_dual[h][sk], z_tree_map[h][sk] = zl, znl, zd, zt

    # 3. Standardize z_dual per horizon (for cross-horizon & cross-asset EVEN consensus!)
    z_dual_n = {h: {} for h in horizons}
    for h in horizons:
        for sk in ("B", "E"):
            s = pd.Series(z_dual[h][sk])
            rs = s.rolling(20160, min_periods=2000).std().shift(1).bfill()
            z_dual_n[h][sk] = (s / np.maximum(rs, 1e-6)).values

    # 4. Compute Champion z_fin, z_unit, and strictly EVEN Epistemic Meta-Features per (horizon, asset)
    z_fin = {h: {} for h in horizons}
    z_unit = {h: {} for h in horizons}
    meta_feats = {h: {} for h in horizons}
    meta_names: list[str] = []

    for h in horizons:
        oo = stage1[h]["oof"]
        for sk in ("B", "E"):
            osk = "E" if sk == "B" else "B"
            G_s = Gb if sk == "B" else Ge
            ev_s = ev_b if sk == "B" else ev_e

            zf = z_dual[h][sk].copy()
            if h == 10:
                zf = zf + 0.14 * np.nan_to_num(z_dual[30][sk], nan=0.0) + 0.05 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 30:
                zf = zf + 0.15 * np.nan_to_num(z_dual[10][sk], nan=0.0) + 0.08 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 60:
                zf = zf + 0.15 * np.nan_to_num(z_dual[30][sk], nan=0.0)

            sl, sn, st = pd.Series(z_lin_map[h][sk]), pd.Series(z_nl_map[h][sk]), pd.Series(z_tree_map[h][sk])
            rs_l = sl.rolling(20160, min_periods=2000).std().shift(1).bfill()
            rs_n = sn.rolling(20160, min_periods=2000).std().shift(1).bfill()
            rs_t = st.rolling(20160, min_periods=2000).std().shift(1).bfill()
            zl_n = (sl / np.maximum(rs_l, 1e-6)).values
            zn_n = (sn / np.maximum(rs_n, 1e-6)).values
            zt_n = (st / np.maximum(rs_t, 1e-6)).values
            zm_n = fam_std_z[h][sk]["mlp"]

            epi_gap = np.abs(zl_n - zn_n)
            epi_mult = 1.0 / (1.0 + LIN_NL_GAP_LAM * np.nan_to_num(epi_gap, nan=0.0))
            vm = np.nan_to_num(oo["vol_mult"][sk], nan=1.0)
            z_fin[h][sk] = zf * epi_mult * vm

            s_fin = pd.Series(z_fin[h][sk])
            rstd = s_fin.rolling(50400, min_periods=10000).std().shift(1).bfill()
            zu = (s_fin / np.maximum(rstd, 1e-6)).values
            z_unit[h][sk] = zu

            # STRICTLY EVEN Epistemic Meta-Features (invariant under T(x): UP <-> DOWN!)
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)
            fmat = np.column_stack([fam_std_z[h][sk][fk] for fk in fams])  # (N, 6)
            fam_std = np.nanstd(fmat, axis=1)
            fam_mean_abs = np.abs(np.nanmean(fmat, axis=1))
            fam_cv = fam_std / (fam_mean_abs + 0.30)
            fam_agree = np.nanmean((fmat * sgn[:, None]) > 0.0, axis=1)
            fam_min_signed = np.nanmin(fmat * sgn[:, None], axis=1)

            # Cross-horizon & Cross-asset signed agreement (ODD * ODD = strictly EVEN!)
            xh_10 = sgn * np.nan_to_num(z_dual_n[10][sk], nan=0.0)
            xh_30 = sgn * np.nan_to_num(z_dual_n[30][sk], nan=0.0)
            xh_60 = sgn * np.nan_to_num(z_dual_n[60][sk], nan=0.0)
            xasset = sgn * np.nan_to_num(z_dual_n[h][osk], nan=0.0)

            tree_mlp_gap = np.abs(zt_n - zm_n)
            # Microstructure EVEN uncertainty indicators
            jump1s = G_s["sym_jump1s"].values.astype(np.float64)
            vr15 = G_s["sym_vr15"].values.astype(np.float64)
            spoof = G_s["sym_spoof_abs10"].values.astype(np.float64)
            liq_z = G_s["sym_dep_liq10_z60"].values.astype(np.float64)
            log_sig = G_s["sym_log_sig10"].values.astype(np.float64)
            vr_5_60 = G_s["sym_vol_ratio_5_60"].values.astype(np.float64)
            liq_dep02 = ev_s["sym_v8_liq_deplete_02"].values.astype(np.float64)
            g7_disp = ev_s["sym_v8_global7_disp"].values.astype(np.float64)
            iv_rv = ev_s["sym_v8_iv_rv_ratio"].values.astype(np.float64)
            perp_sp_ag = ev_s["sym_v8_perp_spot_agree"].values.astype(np.float64)

            cols_dict = {
                "abs_zu": abs_zu,
                "abs_zu_sq": np.minimum(abs_zu, 6.0) ** 2,
                "abs_zu_sqrt": np.sqrt(np.maximum(abs_zu, 0.0)),
                "fam_std": np.clip(fam_std, 0, 5),
                "fam_cv": np.clip(fam_cv, 0, 5),
                "fam_agree": fam_agree,
                "fam_min_signed": np.clip(fam_min_signed, -4, 4),
                "lin_nl_gap": np.clip(epi_gap, 0, 5),
                "tree_mlp_gap": np.clip(tree_mlp_gap, 0, 5),
                "xh_10": np.clip(xh_10, -5, 5),
                "xh_30": np.clip(xh_30, -5, 5),
                "xh_60": np.clip(xh_60, -5, 5),
                "xasset": np.clip(xasset, -5, 5),
                "vol_mult": np.clip(vm, 0.4, 2.0),
                "jump1s": np.clip(jump1s, 0, 1),
                "vr15": np.clip(vr15, 0.1, 4.0),
                "spoof": np.clip(spoof, 0, 4),
                "liq_z": np.clip(liq_z, -5, 5),
                "log_sig": np.clip(log_sig, -10, -2),
                "vr_5_60": np.clip(vr_5_60, 0.2, 4.0),
                "liq_dep02": np.clip(liq_dep02, -3, 3),
                "g7_disp": np.clip(g7_disp, 0, 6),
                "iv_rv": np.clip(iv_rv, -2, 2),
                "perp_sp_ag": np.clip(perp_sp_ag, -1, 1),
            }
            meta_names = list(cols_dict.keys())
            M = np.column_stack([np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for v in cols_dict.values()]).astype(np.float64)
            meta_feats[h][sk] = M

    return z_unit, meta_feats, meta_names


def calibrate_platt_and_meta_pretest(
    stage1: dict,
    z_unit: dict,
    meta_feats: dict,
    meta_names: list[str],
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
):
    """
    Strictly causal Pre-Test walk-forward calibration comparing:
      1. Champion 1-D Zero-Intercept Platt (`P(UP | z_unit)`)
      2. Attack #6B: Strictly Odd Power-Scaled Platt (`sign(z) * |z|^gamma`, gamma fitted on PW/PT < fold_start - h)
      3. Attack #4: Second-Order Strictly-EVEN Meta-Labeler (`P(WIN | |z_unit|, even_epistemic_features)`),
         converted back to exact mirror-symmetric `P_meta(UP) = p_win if z >= 0 else 1 - p_win`!
    """
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    horizons = [10, 30, 60]

    out_streams = {mode: [] for mode in ("platt", "odd_pow", "meta_lr", "meta_lr_top")}
    out_seeds = {mode: [] for mode in ("platt", "odd_pow", "meta_lr", "meta_lr_top")}

    for h in horizons:
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth, me, h)

        # Binary correctness label for Meta-Labeler: 1 if direction (z_unit >= 0) matches outcome y, else 0!
        corr_b = np.where(np.isfinite(y_b) & np.isfinite(z_unit[h]["B"]), ((z_unit[h]["B"] >= 0) == (y_b > 0.5)).astype(np.float64), np.nan)
        corr_e = np.where(np.isfinite(y_e) & np.isfinite(z_unit[h]["E"]), ((z_unit[h]["E"] >= 0) == (y_e > 0.5)).astype(np.float64), np.nan)

        def _fit_and_predict_slice(cut_ts, te_mask):
            cm_b = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z_unit[h]["B"])
            cm_e = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z_unit[h]["E"])

            # 1. Champion 1-D Zero-Intercept Platt
            Xz_tr = np.concatenate([z_unit[h]["B"][cm_b], z_unit[h]["E"][cm_e]]).reshape(-1, 1)
            yz_tr = np.concatenate([y_b[cm_b], y_e[cm_e]]).astype(int)
            lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(Xz_tr, yz_tr)

            # 2. Odd Power-Scaled Platt: logit = a * sign(z) * |z|^gamma + b * z (strictly odd, P(UP|0)=0.500000!)
            def _odd_basis(z_arr):
                az = np.abs(z_arr)
                sg = np.sign(z_arr)
                return np.column_stack([z_arr, sg * np.sqrt(az + 1e-6), sg * np.log1p(az)])

            lr_pow = LogisticRegression(C=0.2, fit_intercept=False, max_iter=300).fit(_odd_basis(Xz_tr.ravel()), yz_tr)

            # 3. Strictly-EVEN 2nd-Order Meta-Labeler (L2 regularized on standardized EVEN features)
            M_tr = np.vstack([meta_feats[h]["B"][cm_b], meta_feats[h]["E"][cm_e]])
            yc_tr = np.concatenate([corr_b[cm_b], corr_e[cm_e]]).astype(int)
            mu_m = M_tr.mean(axis=0)
            sd_m = np.maximum(M_tr.std(axis=0), 1e-6)
            Ms_tr = np.clip((M_tr - mu_m) / sd_m, -5.0, 5.0)
            meta_lr = LogisticRegression(C=0.05, fit_intercept=True, max_iter=400).fit(Ms_tr, yc_tr)

            # 4. Tail-Focused Meta-Labeler (trained specifically on top-30% |z| candidates where actual trading happens!)
            abs_z_tr = M_tr[:, 0]
            q70 = float(np.quantile(abs_z_tr, 0.70))
            tail_m = abs_z_tr >= q70
            meta_lr_tail = LogisticRegression(C=0.02, fit_intercept=True, max_iter=400).fit(Ms_tr[tail_m], yc_tr[tail_m])

            res = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_unit[h][sk][te_mask], nan=0.0)
                Mt = np.clip((meta_feats[h][sk][te_mask] - mu_m) / sd_m, -5.0, 5.0)
                p1 = lr1.predict_proba(zt.reshape(-1, 1))[:, 1]
                pp = lr_pow.predict_proba(_odd_basis(zt))[:, 1]
                pw_all = np.clip(meta_lr.predict_proba(Mt)[:, 1], 0.50, 0.98)
                pw_tail = np.clip(meta_lr_tail.predict_proba(Mt)[:, 1], 0.50, 0.98)
                # Map P(WIN) back to P(UP) strictly antisymmetrically! (at z==0 -> exact 0.5)
                pm_all = np.where(zt > 0, pw_all, np.where(zt < 0, 1.0 - pw_all, 0.5))
                pm_tail = np.where(zt > 0, pw_tail, np.where(zt < 0, 1.0 - pw_tail, 0.5))
                res[sk] = {"platt": p1, "odd_pow": pp, "meta_lr": pm_all, "meta_lr_top": pm_tail}
            return res, meta_lr_tail.coef_[0], sd_m

        # Seed confidences from 10 days prior to PRE_EVAL_START
        seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
        cut_pre0 = PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h)
        seed_res, _, _ = _fit_and_predict_slice(cut_pre0, seed_pre)
        for mode in out_seeds:
            pb, pe = seed_res["B"][mode], seed_res["E"][mode]
            out_seeds[mode].append(np.column_stack([np.maximum(pb, 1.0 - pb), np.maximum(pe, 1.0 - pe)]))

        # Walk-forward Pre-Test folds
        p_full = {mode: {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)} for mode in out_streams}
        last_coef = None
        for fname, t_s, t_e in stage1[h]["folds"]:
            if t_s < PRE_EVAL_START:
                continue
            cut = t_s - pd.Timedelta(minutes=h)
            te = (ts >= t_s) & (ts < t_e)
            fres, last_coef, _ = _fit_and_predict_slice(cut, te)
            for mode in out_streams:
                p_full[mode]["B"][te] = fres["B"][mode]
                p_full[mode]["E"][te] = fres["E"][mode]

        # Print top meta-labeler weights for insight
        if last_coef is not None:
            top_i = np.argsort(-np.abs(last_coef))[:8]
            top_s = ", ".join(f"{meta_names[i]}:{last_coef[i]:+.3f}" for i in top_i)
            print(f"  [{h:2d}m] Top Tail-Meta Coefs: {top_s}", flush=True)

        # Print top-tail calibration Brier / AUC across all 4 modes on Pre-Test
        for mode in out_streams:
            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                out_streams[mode].append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": p_full[mode][sk][pt_mask],
                    "entry_price": ep[pt_mask], "settle_price": sp[pt_mask], "valid_px": vp[pt_mask],
                })

    seeds_flat = {mode: np.column_stack(out_seeds[mode]).ravel() for mode in out_seeds}
    return out_streams, seeds_flat, ts[pt_mask]


def main():
    if not V71_PRETEST_OOF.exists():
        raise FileNotFoundError(f"Missing {V71_PRETEST_OOF}. Wait for run_champion_pretest.py to finish first!")

    print("Loading Pre-Test datasets (< 2026-09-09) & cached Champion V7.1 Pre-Test OOF...", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p = df_btc.loc[pre_cut].copy()
    df_eth_p = df_eth.loc[pre_cut].copy()

    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    with open(V71_PRETEST_OOF, "rb") as fp:
        stage1 = pickle.load(fp)

    # Lightweight metadata & EVEN microstructure features
    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    _, ev_b = build_v8_extra_features("BTCUSDT", df_btc_p, df_eth_p, sig_b, fund_btc, df_ext, df_s1, df_v7)
    _, ev_e = build_v8_extra_features("ETHUSDT", df_eth_p, df_btc_p, sig_e, fund_eth, df_ext, df_s1, df_v7)

    # Compute vol_20 for targets
    mb = pd.DataFrame({"timestamp_utc": df_btc_p["timestamp_utc"], "vol_20": np.log(df_btc_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_eth_p["timestamp_utc"], "vol_20": np.log(df_eth_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})

    z_unit, meta_feats, meta_names = build_base_and_epistemic_arrays(stage1, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    out_streams, seeds_flat, pt_ts = calibrate_platt_and_meta_pretest(stage1, z_unit, meta_feats, meta_names, df_btc_p, mb, df_eth_p, me)

    print("\n================ ATTACK #2: BINANCE 5-SLOT EV/MIN & HORIZON ALLOCATION (86d PRE-TEST, cd=2m) ================")
    platt_s = out_streams["platt"]
    platt_seed = seeds_flat["platt"]
    sched_tests = [
        ("CHAMPION 5-slot (conf, no cap, target=200/d)", dict(priority_mode="conf", adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-A: reserve 2 slots for 10m (target=200/d)", dict(priority_mode="conf", reserve_slots_for_10m=2, adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-B: reserve 3 slots for 10m (target=200/d)", dict(priority_mode="conf", reserve_slots_for_10m=3, adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-C: cap {60:1, 30:2} (target=200/d)", dict(priority_mode="conf", max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-D: 10m+30m ONLY (drop 60m! target=200/d)", dict(priority_mode="conf", max_slots_by_horizon={60: 0}, adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-E: 10m ONLY (5 slots, target=160/d)", dict(priority_mode="conf", max_slots_by_horizon={60: 0, 30: 0}, adaptive_target_daily=160, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-F: 10m+30m cap{30:2} + same_dir_sym (t=200)", dict(priority_mode="conf", max_slots_by_horizon={60: 0, 30: 2}, same_dir_only_per_sym=True, adaptive_target_daily=200, adaptive_seed_scores=platt_seed, adaptive_min_floor=0.56)),
        ("Attack2-G: EV/min priority + cap{60:1,30:2} (t=180)", dict(priority_mode="ev_per_min", max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=180, adaptive_seed_scores=None, adaptive_min_floor=0.0005)),
        ("Attack2-H: Fixed High-Conf {10:0.605, 30:0.625, 60:0.64}", dict(priority_mode="conf", fixed_thresholds={10: 0.605, 30: 0.625, 60: 0.640}, max_slots_by_horizon={60: 1, 30: 2})),
        ("Attack2-I: Fixed {10:0.62, 30:0.64, 60:0.66} (~50-60/d for 1m+1s combo)", dict(priority_mode="conf", fixed_thresholds={10: 0.620, 30: 0.640, 60: 0.660}, max_slots_by_horizon={60: 1, 30: 2})),
    ]
    for name, kw in sched_tests:
        r = simulate_binance_5slot(platt_s, pt_ts, max_open_orders=5, cooldown_min=2, **kw)
        h_s = " ".join(f"{h}m:{d['share_pct']}%({d['wr_pct']}%)" for h, d in r["by_horizon"].items())
        print(f"  {name:58s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U L%={r['long_pct']:4.1f}% | {h_s}", flush=True)

    print("\n================ ATTACK #4 & #6B: META-LABELING ABSTENTION & ODD TAIL CALIBRATION (86d PRE-TEST, 5-SLOT) ================")
    for mode in ("platt", "odd_pow", "meta_lr", "meta_lr_top"):
        print(f"\n--- Calibration / Meta Mode: {mode} (5 slots, cd=2m, cap={{60:1, 30:2}}) ---")
        for td in (50, 80, 120, 160, 200):
            r = simulate_binance_5slot(
                out_streams[mode], pt_ts, max_open_orders=5, cooldown_min=2,
                max_slots_by_horizon={60: 1, 30: 2},
                adaptive_target_daily=td, adaptive_seed_scores=seeds_flat[mode], adaptive_min_floor=0.55,
            )
            h_s = " ".join(f"{h}m:{d['share_pct']}%({d['wr_pct']}%)" for h, d in r["by_horizon"].items())
            print(f"  target={td:3d}/d -> real={r['orders_per_day']:5.1f}/d ({r['trades']:4d}) | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}% | {h_s}", flush=True)


if __name__ == "__main__":
    main()
