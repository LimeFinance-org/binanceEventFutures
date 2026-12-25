"""
Attack Directions #5 & #6A: V8 Full 8-Family Mirror-Antisymmetric System + Permutation Feature Denoising
on Strictly Isolated 86-Day Pre-Test (2026-06-15 .. 2026-09-08, ZERO Blind OOS access!).

Trains & caches OOF logits across all 3 horizons (10m / 30m / 60m) for ALL 8 orthogonal antisymmetric families:
  1. `bohn_full`   : 4-Head Exact Mirror-Antisymmetric L2 Bohning on full V8 linear features (~478 cols)
  2. `bohn_core`   : 4-Head Exact Mirror-Antisymmetric L2 Bohning on high-SNR V8 core features
  3. `bohn_pruned` : Permutation/t-stat denoised linear specialist (screened strictly on < 2026-06-15!)
  4. `cb`          : Mirror-Symmetric CatBoost Oblivious SymmetricTree on V8 Spoof-Free + denoised GBDT features
  5. `xgb`         : Mirror-Symmetric XGBoost Hist Depthwise on V8 GBDT features
  6. `lgb`         : Mirror-Symmetric LightGBM Hist Leafwise on V8 GBDT features
  7. `mlp`         : BaggedAntiSymMLP (Pure-NumPy Exact Antisymmetric SiLU Neural Net)
  8. `film`        : BaggedAntiSymFiLMNet (Family 7: Algebraically Exact Regime-Gated Bilinear FiLM Neural Net)
  9. `reg_ret`     : MirrorContinuousReturnGBDT (Family 8: Paired-Mirror Continuous Vol-Normalized Return
                     LightGBM-Huber + CatBoost-RMSE Regressors targeting top-decile magnitude moves!)
  + `vol_mult`     : DVOL-Enhanced ForwardMagnitudeModel (HAR-RV + Diurnal + Options Implied Vol)

Output Cache: `research_v8/cache/v8_pretest_oof.pkl` + `research_v8/cache/v8_feature_selection.json`
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR
from eval_harness import (
    OOS_EVAL_START,
    PRE_EVAL_START,
    PRE_WARM_START,
    make_full_walk_forward_folds,
    run_future_tampering_test,
)
from features_v8 import (
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from models_core import (
    BaggedAntiSymMLP,
    FourHeadBohningEnsemble,
    ForwardMagnitudeModel,
    _logit_clip,
    apply_mirror,
    build_gbdt_symmetry_spec,
    build_linear_symmetry_spec,
    compute_time_decay_weights,
)
from models_v8 import BaggedAntiSymFiLMNet, MirrorContinuousReturnGBDT
from run_champion_pretest import VOL_MOD_ALPHA, make_targets

RES_CACHE = Path(__file__).resolve().parent / "cache"
RES_CACHE.mkdir(parents=True, exist_ok=True)
V8_PRETEST_OOF = RES_CACHE / "v8_pretest_oof.pkl"
V8_FEAT_SEL_JSON = RES_CACHE / "v8_feature_selection.json"


def select_denoised_features_strict_prewarmup(
    horizon: int,
    Xb_lin_df: pd.DataFrame, Xe_lin_df: pd.DataFrame,
    Xb_gbdt_df: pd.DataFrame, Xe_gbdt_df: pd.DataFrame,
    y_b: np.ndarray, z_b: np.ndarray,
    y_e: np.ndarray, z_e: np.ndarray,
    ts: pd.DatetimeIndex,
) -> tuple[list[int], list[str]]:
    """
    Attack #5: Strictly causal Permutation-Importance & Weight-SNR Feature Denoising!
    Fit strictly on data BEFORE `2026-05-01 - horizon` (train) and evaluate permutation drop strictly on
    Pre-Warmup `2026-05-01 .. 2026-06-14` (val) — ZERO lookahead into 86-day Pre-Test (`>= 2026-06-15`)
    and ZERO lookahead into 91-day Blind OOS (`>= 2026-09-09`)!
    """
    lin_names = list(Xb_lin_df.columns)
    gbdt_names = list(Xb_gbdt_df.columns)
    val_s = PRE_WARM_START
    val_e = PRE_EVAL_START
    cut = val_s - pd.Timedelta(minutes=horizon)

    tr = ts < cut
    va = (ts >= val_s) & (ts < val_e)

    # 1. Linear denoising: fit mirror-antisymmetric Bohning on tr, score each feature's standardized weight magnitude
    #    & marginal univariate alignment on Pre-Warmup val!
    bf = FourHeadBohningEnsemble(lin_names, horizon=horizon, half_life=55.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
    bf.fit(Xb_lin_df.values[tr], y_b[tr], z_b[tr], ts[tr], Xe_lin_df.values[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=val_s)
    w_mag = np.abs(bf.params["w_pool_c6"][:-1])[:-1]  # exclude is_eth & intercept
    perm_l, sign_l, _, mask_l = build_linear_symmetry_spec(lin_names, drop_raw_carry=True)
    # Keep top 65% of active non-zero odd/swap features (keeping swap pairs intact!)
    active = np.flatnonzero(mask_l > 0.5)
    # Symmetrize importance across swap pairs so pairs are never split
    w_sym = 0.5 * (w_mag + w_mag[perm_l])
    thr_l = float(np.quantile(w_sym[active], 0.35))
    pruned_lin_idx = sorted(int(i) for i in active if w_sym[i] >= thr_l)

    # 2. GBDT permutation-importance denoising on Pre-Warmup val (`2026-05-01 .. 2026-06-14`):
    #    Drop features with ZERO split gain AND negative/zero permutation AUC contribution!
    gbdt_cols_full = gbdt_names + ["is_eth"]
    perm_g, sign_g = build_gbdt_symmetry_spec(gbdt_cols_full)
    tr_gb = tr & np.isfinite(y_b)
    tr_ge = tr & np.isfinite(y_e)
    va_gb = va & np.isfinite(y_b)
    va_ge = va & np.isfinite(y_e)

    Xtr = np.vstack([
        np.column_stack([Xb_gbdt_df.values[tr_gb][::3], np.zeros(tr_gb.sum(), dtype=np.float32)[::3]]),
        np.column_stack([Xe_gbdt_df.values[tr_ge][::3], np.ones(tr_ge.sum(), dtype=np.float32)[::3]]),
    ])
    ytr = np.concatenate([y_b[tr_gb][::3], y_e[tr_ge][::3]]).astype(np.int32)
    Xtr2 = np.vstack([Xtr, apply_mirror(Xtr, perm_g, sign_g)])
    ytr2 = np.concatenate([ytr, 1 - ytr])

    Xva = np.vstack([
        np.column_stack([Xb_gbdt_df.values[va_gb][::2], np.zeros(va_gb.sum(), dtype=np.float32)[::2]]),
        np.column_stack([Xe_gbdt_df.values[va_ge][::2], np.ones(va_ge.sum(), dtype=np.float32)[::2]]),
    ])
    yva = np.concatenate([y_b[va_gb][::2], y_e[va_ge][::2]]).astype(np.int32)

    probe = lgb.LGBMClassifier(
        n_estimators=260, max_depth=5, num_leaves=23, learning_rate=0.04,
        min_child_samples=2500, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=25.0, reg_lambda=100.0, n_jobs=8, random_state=42 + horizon, verbose=-1,
    ).fit(Xtr2, ytr2)
    gains = probe.booster_.feature_importance(importance_type="gain")[:-1]  # exclude is_eth

    # Fast exact permutation AUC check on the bottom-40% gain features (plus all V8 new features!)
    base_pred = probe.booster_.predict(Xva)
    base_auc = roc_auc_score(yva, base_pred)
    rng = np.random.default_rng(42 + horizon)

    # Symmetrize gain across swap pairs
    perm_no_eth = perm_g[:-1]
    gains_sym = 0.5 * (gains + gains[perm_no_eth])
    drop_set: set[int] = set()
    # Check bottom 35% gain columns via permutation drop on Pre-Warmup validation!
    cand_drop = np.argsort(gains_sym)[: int(len(gbdt_names) * 0.35)]
    for j in cand_drop:
        if gains_sym[j] <= 0.0:
            drop_set.add(int(j))
            drop_set.add(int(perm_no_eth[j]))
            continue
        Xtmp = Xva.copy()
        Xtmp[:, j] = rng.permutation(Xtmp[:, j])
        p_j = int(perm_no_eth[j])
        if p_j != j:
            Xtmp[:, p_j] = rng.permutation(Xtmp[:, p_j])
        auc_j = roc_auc_score(yva, probe.booster_.predict(Xtmp))
        # If permuting the feature DOES NOT hurt (or actually improves!) validation AUC, drop it as noise!
        if (base_auc - auc_j) <= 0.0:
            drop_set.add(int(j))
            drop_set.add(p_j)

    kept_gbdt_cols = [gbdt_names[i] for i in range(len(gbdt_names)) if i not in drop_set]
    print(
        f"  [{horizon:2d}m Denoise] Pre-Warmup base_auc={base_auc:.5f} | Linear: {len(lin_names)}->{len(pruned_lin_idx)} "
        f"| GBDT: {len(gbdt_names)}->{len(kept_gbdt_cols)} (dropped {len(drop_set)} zero/neg-perm noise cols)",
        flush=True,
    )
    return pruned_lin_idx, kept_gbdt_cols


def run_v8_stage1_pretest_for_horizon(
    horizon: int,
    Xb_lin_df: pd.DataFrame, Xe_lin_df: pd.DataFrame,
    Xb_gbdt_df: pd.DataFrame, Xe_gbdt_df: pd.DataFrame,
    Mb_mag: np.ndarray, Me_mag: np.ndarray,
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    core_idx: list[int],
    pruned_lin_idx: list[int],
    kept_gbdt_cols: list[str],
) -> dict:
    t0 = time.time()
    lin_names = list(Xb_lin_df.columns)
    core_names = [lin_names[i] for i in core_idx]
    pruned_names = [lin_names[i] for i in pruned_lin_idx]

    Xb_g_df = Xb_gbdt_df[kept_gbdt_cols]
    Xe_g_df = Xe_gbdt_df[kept_gbdt_cols]
    gbdt_cols_full = kept_gbdt_cols + ["is_eth"]
    perm, sign = build_gbdt_symmetry_spec(gbdt_cols_full)

    Xb_l, Xe_l = Xb_lin_df.values, Xe_lin_df.values
    Xb_g, Xe_g = Xb_g_df.values, Xe_g_df.values
    sig_b = mb["sig10"].values.astype(np.float64)
    sig_e = me["sig10"].values.astype(np.float64)
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    n = len(Xb_l)

    ep_b, sp_b, vp_b, y_b, z_b, lm_b = make_targets(df_btc, mb, horizon)
    ep_e, sp_e, vp_e, y_e, z_e, lm_e = make_targets(df_eth, me, horizon)

    folds = make_full_walk_forward_folds(horizon, include_oos=False)
    fam_keys = ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret", "vol_mult")
    oof = {k: {"B": np.full(n, np.nan), "E": np.full(n, np.nan)} for k in fam_keys}

    last_gm = None
    cb_m = xgb_m = lgb_m = mlp_m = film_m = reg_m = None
    h_mult = max(1, horizon // 10)
    t_depth = 5 if horizon == 10 else 4
    v_alpha = VOL_MOD_ALPHA.get(horizon, 0.0)
    stride = 2 if horizon == 10 else (3 if horizon == 30 else 4)
    eff_scale = 2.0 / float(stride)
    nn_stride = max(stride, 3)
    nn_seeds = (42 + horizon, 137 + horizon) if horizon <= 30 else (42 + horizon,)

    print(f"\n=== V8 8-FAMILY PRE-TEST STAGE-1 ({horizon}m, GBDT={len(kept_gbdt_cols)} cols, Lin={len(lin_names)}/{len(pruned_lin_idx)}) ===", flush=True)
    for fname, t_s, t_e in folds:
        tf = time.time()
        cut = t_s - pd.Timedelta(minutes=horizon)
        tr = ts < cut
        te = (ts >= t_s) & (ts < t_e)

        # Linear Heads: Full, Core, and Denoised Pruned
        bf = FourHeadBohningEnsemble(lin_names, horizon=horizon, half_life=55.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
        bf.fit(Xb_l[tr], y_b[tr], z_b[tr], ts[tr], Xe_l[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
        oof["bohn_full"]["B"][te] = bf.predict_logits(Xb_l[te], "BTCUSDT")
        oof["bohn_full"]["E"][te] = bf.predict_logits(Xe_l[te], "ETHUSDT")

        bc = FourHeadBohningEnsemble(core_names, horizon=horizon, half_life=52.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
        bc.fit(Xb_l[tr][:, core_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, core_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
        oof["bohn_core"]["B"][te] = bc.predict_logits(Xb_l[te][:, core_idx], "BTCUSDT")
        oof["bohn_core"]["E"][te] = bc.predict_logits(Xe_l[te][:, core_idx], "ETHUSDT")

        bp = FourHeadBohningEnsemble(pruned_names, horizon=horizon, half_life=55.0, l2_main=30000.0, mirror_antisym=True, drop_raw_carry=True)
        bp.fit(Xb_l[tr][:, pruned_lin_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, pruned_lin_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
        oof["bohn_pruned"]["B"][te] = bp.predict_logits(Xb_l[te][:, pruned_lin_idx], "BTCUSDT")
        oof["bohn_pruned"]["E"][te] = bp.predict_logits(Xe_l[te][:, pruned_lin_idx], "ETHUSDT")

        mag_m = ForwardMagnitudeModel(horizon=horizon, l2=2000.0, half_life=90.0)
        mag_m.fit(Mb_mag[tr], lm_b[tr], sig_b[tr], ts[tr], Me_mag[tr], lm_e[tr], sig_e[tr], ts[tr], ref_ts=t_s)
        oof["vol_mult"]["B"][te] = mag_m.vol_multiplier(Mb_mag[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
        oof["vol_mult"]["E"][te] = mag_m.vol_multiplier(Me_mag[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

        # Monthly tree/neural refit (skip tiny 2-day tail PT_0907 refit, reusing Aug model)
        mk = (t_s.year, t_s.month)
        is_tiny_tail = (t_e - t_s).total_seconds() < 5 * 86400
        refit_g = (cb_m is None) or (mk != last_gm and not is_tiny_tail)
        if refit_g:
            min_tr = t_s - pd.Timedelta(days=195)
            tr_gb = (ts >= min_tr) & (ts < cut) & np.isfinite(y_b) & np.isfinite(z_b)
            tr_ge = (ts >= min_tr) & (ts < cut) & np.isfinite(y_e) & np.isfinite(z_e)
            wb = compute_time_decay_weights(ts[tr_gb], t_s, 52.0)
            we = compute_time_decay_weights(ts[tr_ge], t_s, 52.0)
            Xtr_g = np.vstack([
                np.column_stack([Xb_g[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                np.column_stack([Xe_g[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
            ])
            yp = np.concatenate([y_b[tr_gb], y_e[tr_ge]]).astype(np.int32)
            zp = np.concatenate([z_b[tr_gb], z_e[tr_ge]]).astype(np.float32)
            wp = np.concatenate([wb, we])

            # Family 6: AntiSymMLP
            mlp_m = BaggedAntiSymMLP(
                perm, sign, seeds=nn_seeds,
                h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192,
            ).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])

            # Family 7: Algebraically Exact Regime-Gated AntiSymFiLMNet
            film_m = BaggedAntiSymFiLMNet(
                perm, sign, seeds=nn_seeds,
                h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.0e-2, epochs=9, batch_size=8192,
            ).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])

            Xtr_s = Xtr_g[::stride]
            yp_s = yp[::stride]
            zp_s = zp[::stride]
            wp_s = wp[::stride]
            Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
            yp_2 = np.concatenate([yp_s, 1 - yp_s])
            zp_2 = np.concatenate([zp_s, -zp_s])
            wp_2 = np.concatenate([wp_s, wp_s])
            del Xtr_g, Xtr_s

            # Families 3, 4, 5: Paired-Mirror GBDT Classifiers
            cb_m = CatBoostClassifier(
                iterations=380, depth=t_depth, learning_rate=0.038, l2_leaf_reg=70.0 * h_mult * eff_scale,
                border_count=254, subsample=0.75, random_seed=42 + horizon, thread_count=8, verbose=0,
            ).fit(Xtr_2, yp_2, sample_weight=wp_2)

            xgb_m = xgb.XGBClassifier(
                n_estimators=360, max_depth=t_depth, learning_rate=0.03,
                min_child_weight=int(2500 * h_mult * eff_scale),
                subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale,
                max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + horizon, eval_metric="logloss",
            ).fit(Xtr_2, yp_2, sample_weight=wp_2)

            lgb_m = lgb.LGBMClassifier(
                n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03,
                min_child_samples=int(3500 * h_mult * eff_scale), subsample=0.75, subsample_freq=1, colsample_bytree=0.50,
                reg_alpha=30.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + horizon, verbose=-1,
            ).fit(Xtr_2, yp_2, sample_weight=wp_2)

            # Family 8: Paired-Mirror Continuous Vol-Normalized Return GBDT Regressors!
            reg_m = MirrorContinuousReturnGBDT(perm, sign, horizon=horizon, eff_scale=eff_scale, seed=42).fit(Xtr_2, zp_2, wp_2)

            del Xtr_2
            last_gm = mk

        Xte_b = np.column_stack([Xb_g[te], np.zeros(te.sum(), dtype=np.float32)])
        Xte_e = np.column_stack([Xe_g[te], np.ones(te.sum(), dtype=np.float32)])
        Xte_bm = apply_mirror(Xte_b, perm, sign)
        Xte_em = apply_mirror(Xte_e, perm, sign)

        oof["cb"]["B"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_bm)[:, 1]))
        oof["cb"]["E"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_em)[:, 1]))
        oof["xgb"]["B"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_bm)[:, 1]))
        oof["xgb"]["E"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_em)[:, 1]))
        oof["lgb"]["B"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_b)) - _logit_clip(lgb_m.booster_.predict(Xte_bm)))
        oof["lgb"]["E"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_e)) - _logit_clip(lgb_m.booster_.predict(Xte_em)))
        oof["mlp"]["B"][te] = mlp_m.predict_logits(Xte_b)
        oof["mlp"]["E"][te] = mlp_m.predict_logits(Xte_e)
        oof["film"]["B"][te] = film_m.predict_logits(Xte_b)
        oof["film"]["E"][te] = film_m.predict_logits(Xte_e)
        oof["reg_ret"]["B"][te] = reg_m.predict_logits(Xte_b)
        oof["reg_ret"]["E"][te] = reg_m.predict_logits(Xte_e)
        print(f"  [{horizon:2d}m] Fold {fname:8s} ({'+8FAM' if refit_g else 'pred '}) in {time.time()-tf:5.1f}s", flush=True)

    print(f"  [{horizon:2d}m] V8 Stage-1 Done in {time.time()-t0:.1f}s", flush=True)
    return {
        "horizon": horizon,
        "folds": folds,
        "oof": oof,
        "pruned_lin_idx": pruned_lin_idx,
        "kept_gbdt_cols": kept_gbdt_cols,
    }


def main():
    t0 = time.time()
    print("=== V8 8-FAMILY + DENOISED MICROSTRUCTURE PRE-TEST PIPELINE (< 2026-09-09 ONLY!) ===", flush=True)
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

    Xb_lin, mb, _, core_idx = build_v8_linear_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_lin, me, _, _ = build_v8_linear_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1, df_v7)
    Xb_gbdt = build_v8_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_gbdt = build_v8_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1, df_v7)
    Mb_mag = build_v8_forward_magnitude_features("BTCUSDT", df_btc_p, mb["sig10"], df_v7)
    Me_mag = build_v8_forward_magnitude_features("ETHUSDT", df_eth_p, me["sig10"], df_v7)
    print(f"V8 Features built in {time.time()-t0:.1f}s: Lin={Xb_lin.shape} (Core={len(core_idx)}) | GBDT={Xb_gbdt.shape} | Mag={Mb_mag.shape}", flush=True)

    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    stage1 = {}
    feat_sel_meta = {}
    if V8_PRETEST_OOF.exists():
        with open(V8_PRETEST_OOF, "rb") as fp:
            stage1 = pickle.load(fp)
    for h in (10, 30, 60):
        if h in stage1:
            print(f"Loaded cached V8 Pre-Test horizon {h}m", flush=True)
            continue
        _, _, _, y_b, z_b, _ = make_targets(df_btc_p, mb, h)
        _, _, _, y_e, z_e, _ = make_targets(df_eth_p, me, h)
        pruned_lin_idx, kept_gbdt_cols = select_denoised_features_strict_prewarmup(
            h, Xb_lin, Xe_lin, Xb_gbdt, Xe_gbdt, y_b, z_b, y_e, z_e, ts
        )
        feat_sel_meta[str(h)] = {
            "pruned_lin_idx": pruned_lin_idx,
            "pruned_lin_cols": [Xb_lin.columns[i] for i in pruned_lin_idx],
            "kept_gbdt_cols": kept_gbdt_cols,
        }
        stage1[h] = run_v8_stage1_pretest_for_horizon(
            h, Xb_lin, Xe_lin, Xb_gbdt, Xe_gbdt, Mb_mag, Me_mag,
            df_btc_p, mb, df_eth_p, me, core_idx, pruned_lin_idx, kept_gbdt_cols,
        )
        with open(V8_PRETEST_OOF, "wb") as fp:
            pickle.dump(stage1, fp)
        V8_FEAT_SEL_JSON.write_text(json.dumps(feat_sel_meta, indent=2), encoding="utf-8")

    # Print per-family AUC on 86-day Pre-Test (2026-06-15 .. 2026-09-08)
    pt = (ts >= PRE_EVAL_START) & (ts < OOS_EVAL_START)
    print("\n=== V8 PER-FAMILY 86-DAY PRE-TEST AUC COMPARISON ===")
    for h in (10, 30, 60):
        _, _, _, y_b, _, _ = make_targets(df_btc_p, mb, h)
        _, _, _, y_e, _, _ = make_targets(df_eth_p, me, h)
        oo = stage1[h]["oof"]
        print(f"  [{h:2d}m]:")
        for fk in ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret"):
            ob = pt & np.isfinite(y_b) & np.isfinite(oo[fk]["B"])
            oe = pt & np.isfinite(y_e) & np.isfinite(oo[fk]["E"])
            ab = roc_auc_score(y_b[ob], oo[fk]["B"][ob])
            ae = roc_auc_score(y_e[oe], oo[fk]["E"][oe])
            print(f"    {fk:12s}: BTC={ab:.5f} | ETH={ae:.5f} | Avg={(ab+ae)/2:.5f}")
    print(f"\nV8 Pre-Test pipeline finished in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
