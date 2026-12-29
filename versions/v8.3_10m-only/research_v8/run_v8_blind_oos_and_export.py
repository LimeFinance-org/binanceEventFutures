"""
ONE-SHOT FINAL 91-DAY BLIND OOS VERIFICATION (`2026-09-09 .. 2026-12-08`) & V8 PRODUCTION EXPORT!

STRICT ANTI-SNOOPING PROTOCOL:
  - This script is executed ONCE ONLY after ALL Pre-Test (`< 2026-09-09`) ablations, ±10% Parameter
    Perturbation Robustness Test, Future-Tampering Unit Test (`0.00e+00`), and Exact Antisymmetry
    gates are 100% locked in `research_v8/cache/v8_pretest_winner.json` & `v8_feature_selection.json`!
  - Runs BOTH Champion V7.1 (6-fam, Platt, 5-slot no-cap) AND Finalized Challenger V8 (8-fam,
    denoised features, 5-slot horizon cap, Strictly-EVEN Epistemic Meta-Labeler, Shadow Conflict Veto)
    strictly purged walk-forward (`train_ts < fold_start - horizon`) across the 91-day Blind OOS!
  - Exports finalized live V8 production bundles to `research_v8/models_v8_challenger/live_v8_{10,30,60}m.pkl`
    + warm adaptive threshold seed (`chall_adapt.npy`) for Test Arena deployment, and runs
    exact exported-bundle Antisymmetry (`<1e-6`), `P(UP|0)==0.500000`, and Attack #1 `<0.2s` latency audits!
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import (
    OOS_EVAL_END,
    OOS_EVAL_START,
    PRE_WARM_START,
    make_full_walk_forward_folds,
    simulate_binance_5slot,
)
from features import (
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
)
from features_v8 import (
    build_v8_extra_features,
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from fast_eval_engine import (
    extract_phase_a_context,
    fast_predict_head_logits_pair,
    patch_phase_b_exact,
)
from models_core import (
    BaggedAntiSymMLP,
    FourHeadBohningEnsemble,
    ForwardMagnitudeModel,
    _logit_clip,
    apply_mirror,
    build_gbdt_symmetry_spec,
    compute_time_decay_weights,
)
from models_v8 import BaggedAntiSymFiLMNet, MirrorContinuousReturnGBDT
from run_champion_pretest import LIN_NL_GAP_LAM, VOL_MOD_ALPHA, V71_PRETEST_OOF, make_targets
from run_v8_pretest import V8_FEAT_SEL_JSON, V8_PRETEST_OOF
from v8_model_bundle import V8SuperEnsemble

RES_CACHE = Path(__file__).resolve().parent / "cache"
LOCKED_CFG_JSON = RES_CACHE / "v8_locked_challenger.json"
BLIND_OOS_CACHE = RES_CACHE / "v8_blind_oos_oof.pkl"
EXPORT_DIR = Path(__file__).resolve().parent / "models_v8_challenger"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def causal_std(arr: np.ndarray, win: int = 20160, min_p: int = 2000) -> np.ndarray:
    s = pd.Series(arr)
    rs = s.rolling(win, min_periods=min_p).std().shift(1).bfill()
    return (s / np.maximum(rs, 1e-6)).values


def fit_v8_fold_models(
    horizon: int,
    Xb_l: np.ndarray, Xe_l: np.ndarray,
    Xb_g: np.ndarray, Xe_g: np.ndarray,
    Mb_mag: np.ndarray, Me_mag: np.ndarray,
    sig_b: np.ndarray, sig_e: np.ndarray,
    y_b: np.ndarray, z_b: np.ndarray, lm_b: np.ndarray,
    y_e: np.ndarray, z_e: np.ndarray, lm_e: np.ndarray,
    ts: pd.DatetimeIndex,
    t_s: pd.Timestamp,
    lin_names: list[str], core_idx: list[int], pruned_lin_idx: list[int],
    perm: np.ndarray, sign: np.ndarray,
    refit_nonlinear: bool,
    prev_nl: dict | None = None,
) -> dict:
    cut = t_s - pd.Timedelta(minutes=horizon)
    tr = ts < cut
    core_names = [lin_names[i] for i in core_idx]
    pruned_names = [lin_names[i] for i in pruned_lin_idx]

    bf = FourHeadBohningEnsemble(lin_names, horizon=horizon, half_life=55.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
    bf.fit(Xb_l[tr], y_b[tr], z_b[tr], ts[tr], Xe_l[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)

    bc = FourHeadBohningEnsemble(core_names, horizon=horizon, half_life=52.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
    bc.fit(Xb_l[tr][:, core_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, core_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)

    bp = FourHeadBohningEnsemble(pruned_names, horizon=horizon, half_life=55.0, l2_main=30000.0, mirror_antisym=True, drop_raw_carry=True)
    bp.fit(Xb_l[tr][:, pruned_lin_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, pruned_lin_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)

    mag_m = ForwardMagnitudeModel(horizon=horizon, l2=2000.0, half_life=90.0)
    mag_m.fit(Mb_mag[tr], lm_b[tr], sig_b[tr], ts[tr], Me_mag[tr], lm_e[tr], sig_e[tr], ts[tr], ref_ts=t_s)

    if refit_nonlinear or prev_nl is None:
        h_mult = max(1, horizon // 10)
        t_depth = 5 if horizon == 10 else 4
        stride = 2 if horizon == 10 else (3 if horizon == 30 else 4)
        eff_scale = 2.0 / float(stride)
        nn_stride = max(stride, 3)
        nn_seeds = (42 + horizon, 137 + horizon) if horizon <= 30 else (42 + horizon,)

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

        mlp_m = BaggedAntiSymMLP(perm, sign, seeds=nn_seeds, h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])
        film_m = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.0e-2, epochs=9, batch_size=8192).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])

        Xtr_s, yp_s, zp_s, wp_s = Xtr_g[::stride], yp[::stride], zp[::stride], wp[::stride]
        Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
        yp_2 = np.concatenate([yp_s, 1 - yp_s])
        zp_2 = np.concatenate([zp_s, -zp_s])
        wp_2 = np.concatenate([wp_s, wp_s])
        del Xtr_g, Xtr_s

        cb_m = CatBoostClassifier(iterations=380, depth=t_depth, learning_rate=0.038, l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=254, subsample=0.75, random_seed=42 + horizon, thread_count=8, verbose=0).fit(Xtr_2, yp_2, sample_weight=wp_2)
        xgb_m = xgb.XGBClassifier(n_estimators=360, max_depth=t_depth, learning_rate=0.03, min_child_weight=int(2500 * h_mult * eff_scale), subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + horizon, eval_metric="logloss").fit(Xtr_2, yp_2, sample_weight=wp_2)
        lgb_m = lgb.LGBMClassifier(n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03, min_child_samples=int(3500 * h_mult * eff_scale), subsample=0.75, subsample_freq=1, colsample_bytree=0.50, reg_alpha=30.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + horizon, verbose=-1).fit(Xtr_2, yp_2, sample_weight=wp_2)
        reg_m = MirrorContinuousReturnGBDT(perm, sign, horizon=horizon, eff_scale=eff_scale, seed=42).fit(Xtr_2, zp_2, wp_2)
        del Xtr_2
        nl = {"cb": cb_m, "xgb": xgb_m, "lgb": lgb_m, "mlp": mlp_m, "film": film_m, "reg_ret": reg_m}
    else:
        nl = prev_nl

    return {"bohn_full": bf, "bohn_core": bc, "bohn_pruned": bp, "mag": mag_m, **nl}


def main():
    if not LOCKED_CFG_JSON.exists():
        raise FileNotFoundError(
            f"SAFETY LOCK: {LOCKED_CFG_JSON} does not exist! "
            "You MUST complete Pre-Test ablations + ±10% perturbation + lock Challenger before unlocking Blind OOS!"
        )

    locked = json.loads(LOCKED_CFG_JSON.read_text(encoding="utf-8"))
    feat_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    print("=== ONE-SHOT 91-DAY BLIND OOS VERIFICATION (`2026-09-09 .. 2026-12-08`) & V8 EXPORT ===", flush=True)
    print(f"Locked Challenger Spec: {json.dumps(locked, indent=2)}", flush=True)

    t0 = time.time()
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")
    ts = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    n_all = len(df_btc)

    # Build full-length V6 (Champion) & V8 (Challenger) feature matrices
    Xb_l6, mb6, _, core6 = build_v6_linear_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1)
    Xe_l6, me6, _, _ = build_v6_linear_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1)
    Xb_g6 = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1)
    Xe_g6 = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1)
    Mb_m6 = build_forward_magnitude_features(df_btc, mb6["sig10"])
    Me_m6 = build_forward_magnitude_features(df_eth, me6["sig10"])

    Xb_l8, mb8, _, core8 = build_v8_linear_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_l8, me8, _, _ = build_v8_linear_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1, df_v7)
    Xb_g8 = build_v8_gbdt_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_g8 = build_v8_gbdt_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1, df_v7)
    Mb_m8 = build_v8_forward_magnitude_features("BTCUSDT", df_btc, mb8["sig10"], df_v7)
    Me_m8 = build_v8_forward_magnitude_features("ETHUSDT", df_eth, me8["sig10"], df_v7)
    sig_b = mb8["sig10"].values.astype(np.float64)
    sig_e = me8["sig10"].values.astype(np.float64)
    ov_b, ev_b = build_v8_extra_features("BTCUSDT", df_btc, df_eth, pd.Series(sig_b, index=df_btc.index), fund_btc, df_ext, df_s1, df_v7)
    ov_e, ev_e = build_v8_extra_features("ETHUSDT", df_eth, df_btc, pd.Series(sig_e, index=df_eth.index), fund_eth, df_ext, df_s1, df_v7)
    print(f"All V6 & V8 features built in {time.time()-t0:.1f}s ({n_all:,} rows)", flush=True)

    # Load Pre-Test cached OOFs so we don't recompute < 2026-09-09!
    with open(V71_PRETEST_OOF, "rb") as fp:
        pre_v71 = pickle.load(fp)
    with open(V8_PRETEST_OOF, "rb") as fp:
        pre_v8 = pickle.load(fp)

    oos_cache = {"v71": {}, "v8": {}}
    if BLIND_OOS_CACHE.exists():
        with open(BLIND_OOS_CACHE, "rb") as fp:
            oos_cache = pickle.load(fp)

    n_pre = int((ts < OOS_EVAL_START).sum())

    # Step 1: Run ONLY the Blind OOS folds (`>= 2026-09-09`) for BOTH Champion V7.1 & Challenger V8!
    for h in (10, 30, 60):
        folds_all = make_full_walk_forward_folds(h, include_oos=True)
        oos_folds = [f for f in folds_all if f[1] >= OOS_EVAL_START]
        ep_b, sp_b, vp_b, y_b, z_b, lm_b = make_targets(df_btc, mb8, h)
        ep_e, sp_e, vp_e, y_e, z_e, lm_e = make_targets(df_eth, me8, h)
        v_alpha = VOL_MOD_ALPHA.get(h, 0.0)

        # 1A. Champion V7.1 OOS folds
        if h not in oos_cache["v71"]:
            fams7 = ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp", "vol_mult")
            oo7 = {k: {"B": np.full(n_all, np.nan), "E": np.full(n_all, np.nan)} for k in fams7}
            for k in fams7:
                oo7[k]["B"][:n_pre] = pre_v71[h]["oof"][k]["B"]
                oo7[k]["E"][:n_pre] = pre_v71[h]["oof"][k]["E"]

            lin6_names = list(Xb_l6.columns)
            core6_names = [lin6_names[i] for i in core6]
            perm6, sign6 = build_gbdt_symmetry_spec(list(Xb_g6.columns) + ["is_eth"])
            h_mult = max(1, h // 10)
            t_depth = 5 if h == 10 else 4
            stride = 2 if h == 10 else (3 if h == 30 else 4)
            eff_scale = 2.0 / float(stride)
            nn_stride = max(stride, 3)
            nn_seeds = (42 + h, 137 + h) if h <= 30 else (42 + h,)
            last_mk = None
            cb_m = xgb_m = lgb_m = mlp_m = None

            print(f"\n[Blind OOS] Running Champion V7.1 ({h}m) across {len(oos_folds)} OOS folds...", flush=True)
            for fname, t_s, t_e in oos_folds:
                tf = time.time()
                cut = t_s - pd.Timedelta(minutes=h)
                tr = ts < cut
                te = (ts >= t_s) & (ts < t_e)
                bf = FourHeadBohningEnsemble(lin6_names, horizon=h, half_life=55.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
                bf.fit(Xb_l6.values[tr], y_b[tr], z_b[tr], ts[tr], Xe_l6.values[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
                oo7["bohn_full"]["B"][te] = bf.predict_logits(Xb_l6.values[te], "BTCUSDT")
                oo7["bohn_full"]["E"][te] = bf.predict_logits(Xe_l6.values[te], "ETHUSDT")
                bc = FourHeadBohningEnsemble(core6_names, horizon=h, half_life=52.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
                bc.fit(Xb_l6.values[tr][:, core6], y_b[tr], z_b[tr], ts[tr], Xe_l6.values[tr][:, core6], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
                oo7["bohn_core"]["B"][te] = bc.predict_logits(Xb_l6.values[te][:, core6], "BTCUSDT")
                oo7["bohn_core"]["E"][te] = bc.predict_logits(Xe_l6.values[te][:, core6], "ETHUSDT")
                mag = ForwardMagnitudeModel(horizon=h, l2=2000.0, half_life=90.0)
                mag.fit(Mb_m6[tr], lm_b[tr], sig_b[tr], ts[tr], Me_m6[tr], lm_e[tr], sig_e[tr], ts[tr], ref_ts=t_s)
                oo7["vol_mult"]["B"][te] = mag.vol_multiplier(Mb_m6[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
                oo7["vol_mult"]["E"][te] = mag.vol_multiplier(Me_m6[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

                mk = (t_s.year, t_s.month)
                refit_g = (cb_m is None) or (mk != last_mk)
                if refit_g:
                    min_tr = t_s - pd.Timedelta(days=195)
                    tr_gb = (ts >= min_tr) & (ts < cut) & np.isfinite(y_b)
                    tr_ge = (ts >= min_tr) & (ts < cut) & np.isfinite(y_e)
                    Xtr_g = np.vstack([
                        np.column_stack([Xb_g6.values[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                        np.column_stack([Xe_g6.values[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
                    ])
                    yp = np.concatenate([y_b[tr_gb], y_e[tr_ge]]).astype(np.int32)
                    wp = np.concatenate([compute_time_decay_weights(ts[tr_gb], t_s, 52.0), compute_time_decay_weights(ts[tr_ge], t_s, 52.0)])
                    mlp_m = BaggedAntiSymMLP(perm6, sign6, seeds=nn_seeds, h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])
                    Xtr_s, yp_s, wp_s = Xtr_g[::stride], yp[::stride], wp[::stride]
                    Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm6, sign6)])
                    yp_2, wp_2 = np.concatenate([yp_s, 1 - yp_s]), np.concatenate([wp_s, wp_s])
                    cb_m = CatBoostClassifier(iterations=360, depth=t_depth, learning_rate=0.04, l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=254, subsample=0.75, random_seed=42 + h, thread_count=8, verbose=0).fit(Xtr_2, yp_2, sample_weight=wp_2)
                    xgb_m = xgb.XGBClassifier(n_estimators=340, max_depth=t_depth, learning_rate=0.03, min_child_weight=int(2500 * h_mult * eff_scale), subsample=0.75, colsample_bytree=0.55, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + h, eval_metric="logloss").fit(Xtr_2, yp_2, sample_weight=wp_2)
                    lgb_m = lgb.LGBMClassifier(n_estimators=340, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03, min_child_samples=int(3500 * h_mult * eff_scale), subsample=0.75, subsample_freq=1, colsample_bytree=0.55, reg_alpha=30.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + h, verbose=-1).fit(Xtr_2, yp_2, sample_weight=wp_2)
                    last_mk = mk

                Xte_b = np.column_stack([Xb_g6.values[te], np.zeros(te.sum(), dtype=np.float32)])
                Xte_e = np.column_stack([Xe_g6.values[te], np.ones(te.sum(), dtype=np.float32)])
                Xte_bm, Xte_em = apply_mirror(Xte_b, perm6, sign6), apply_mirror(Xte_e, perm6, sign6)
                oo7["cb"]["B"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_bm)[:, 1]))
                oo7["cb"]["E"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_em)[:, 1]))
                oo7["xgb"]["B"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_bm)[:, 1]))
                oo7["xgb"]["E"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_em)[:, 1]))
                oo7["lgb"]["B"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_b)) - _logit_clip(lgb_m.booster_.predict(Xte_bm)))
                oo7["lgb"]["E"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_e)) - _logit_clip(lgb_m.booster_.predict(Xte_em)))
                oo7["mlp"]["B"][te] = mlp_m.predict_logits(Xte_b)
                oo7["mlp"]["E"][te] = mlp_m.predict_logits(Xte_e)
                print(f"  [V7.1 {h:2d}m] {fname:8s} ({'+NL' if refit_g else 'pred'}) {time.time()-tf:4.1f}s", flush=True)
            oos_cache["v71"][h] = {"folds": folds_all, "oof": oo7}
            with open(BLIND_OOS_CACHE, "wb") as fp:
                pickle.dump(oos_cache, fp)

        # 1B. Challenger V8 OOS folds
        if h not in oos_cache["v8"]:
            fams8 = ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret", "vol_mult")
            oo8 = {k: {"B": np.full(n_all, np.nan), "E": np.full(n_all, np.nan)} for k in fams8}
            for k in fams8:
                oo8[k]["B"][:n_pre] = pre_v8[h]["oof"][k]["B"]
                oo8[k]["E"][:n_pre] = pre_v8[h]["oof"][k]["E"]

            pruned_lin_idx = feat_sel[str(h)]["pruned_lin_idx"]
            kept_gbdt_cols = feat_sel[str(h)]["kept_gbdt_cols"]
            Xb_gk = Xb_g8[kept_gbdt_cols].values
            Xe_gk = Xe_g8[kept_gbdt_cols].values
            perm8, sign8 = build_gbdt_symmetry_spec(kept_gbdt_cols + ["is_eth"])
            last_mk = None
            prev_nl = None

            print(f"\n[Blind OOS] Running Challenger V8 ({h}m) across {len(oos_folds)} OOS folds...", flush=True)
            for fname, t_s, t_e in oos_folds:
                tf = time.time()
                te = (ts >= t_s) & (ts < t_e)
                mk = (t_s.year, t_s.month)
                refit_g = (prev_nl is None) or (mk != last_mk)
                ms = fit_v8_fold_models(
                    h, Xb_l8.values, Xe_l8.values, Xb_gk, Xe_gk, Mb_m8, Me_m8,
                    sig_b, sig_e, y_b, z_b, lm_b, y_e, z_e, lm_e,
                    ts, t_s, list(Xb_l8.columns), core8, pruned_lin_idx, perm8, sign8,
                    refit_nonlinear=refit_g, prev_nl=prev_nl,
                )
                prev_nl = {k: ms[k] for k in ("cb", "xgb", "lgb", "mlp", "film", "reg_ret")}
                if refit_g:
                    last_mk = mk

                oo8["bohn_full"]["B"][te] = ms["bohn_full"].predict_logits(Xb_l8.values[te], "BTCUSDT")
                oo8["bohn_full"]["E"][te] = ms["bohn_full"].predict_logits(Xe_l8.values[te], "ETHUSDT")
                oo8["bohn_core"]["B"][te] = ms["bohn_core"].predict_logits(Xb_l8.values[te][:, core8], "BTCUSDT")
                oo8["bohn_core"]["E"][te] = ms["bohn_core"].predict_logits(Xe_l8.values[te][:, core8], "ETHUSDT")
                oo8["bohn_pruned"]["B"][te] = ms["bohn_pruned"].predict_logits(Xb_l8.values[te][:, pruned_lin_idx], "BTCUSDT")
                oo8["bohn_pruned"]["E"][te] = ms["bohn_pruned"].predict_logits(Xe_l8.values[te][:, pruned_lin_idx], "ETHUSDT")
                oo8["vol_mult"]["B"][te] = ms["mag"].vol_multiplier(Mb_m8[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
                oo8["vol_mult"]["E"][te] = ms["mag"].vol_multiplier(Me_m8[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

                Xte_b = np.column_stack([Xb_gk[te], np.zeros(te.sum(), dtype=np.float32)])
                Xte_e = np.column_stack([Xe_gk[te], np.ones(te.sum(), dtype=np.float32)])
                Xte_bm, Xte_em = apply_mirror(Xte_b, perm8, sign8), apply_mirror(Xte_e, perm8, sign8)
                oo8["cb"]["B"][te] = 0.5 * (_logit_clip(ms["cb"].predict_proba(Xte_b)[:, 1]) - _logit_clip(ms["cb"].predict_proba(Xte_bm)[:, 1]))
                oo8["cb"]["E"][te] = 0.5 * (_logit_clip(ms["cb"].predict_proba(Xte_e)[:, 1]) - _logit_clip(ms["cb"].predict_proba(Xte_em)[:, 1]))
                oo8["xgb"]["B"][te] = 0.5 * (_logit_clip(ms["xgb"].predict_proba(Xte_b)[:, 1]) - _logit_clip(ms["xgb"].predict_proba(Xte_bm)[:, 1]))
                oo8["xgb"]["E"][te] = 0.5 * (_logit_clip(ms["xgb"].predict_proba(Xte_e)[:, 1]) - _logit_clip(ms["xgb"].predict_proba(Xte_em)[:, 1]))
                oo8["lgb"]["B"][te] = 0.5 * (_logit_clip(ms["lgb"].booster_.predict(Xte_b)) - _logit_clip(ms["lgb"].booster_.predict(Xte_bm)))
                oo8["lgb"]["E"][te] = 0.5 * (_logit_clip(ms["lgb"].booster_.predict(Xte_e)) - _logit_clip(ms["lgb"].booster_.predict(Xte_em)))
                oo8["mlp"]["B"][te] = ms["mlp"].predict_logits(Xte_b)
                oo8["mlp"]["E"][te] = ms["mlp"].predict_logits(Xte_e)
                oo8["film"]["B"][te] = ms["film"].predict_logits(Xte_b)
                oo8["film"]["E"][te] = ms["film"].predict_logits(Xte_e)
                oo8["reg_ret"]["B"][te] = ms["reg_ret"].predict_logits(Xte_b)
                oo8["reg_ret"]["E"][te] = ms["reg_ret"].predict_logits(Xte_e)
                print(f"  [V8   {h:2d}m] {fname:8s} ({'+8FAM' if refit_g else 'pred '}) {time.time()-tf:4.1f}s", flush=True)
            oos_cache["v8"][h] = {"folds": folds_all, "oof": oo8}
            with open(BLIND_OOS_CACHE, "wb") as fp:
                pickle.dump(oos_cache, fp)

    # Step 2: Evaluate ONE-SHOT 91-Day Blind OOS (`2026-09-09 .. 2026-12-08`) side-by-side!
    from exp_v8_ablation_and_gates import ALL_V8_HEADS, V71_HEADS, build_ensemble_and_meta

    oos_mask = (ts >= OOS_EVAL_START) & (ts <= OOS_EVAL_END)
    oos_ts = ts[oos_mask]
    w_v71 = {
        10: {"bohn_full": 0.286, "bohn_core": 0.154, "cb": 0.1568, "xgb": 0.1792, "lgb": 0.112, "mlp": 0.112},
        30: {"bohn_full": 0.4125, "bohn_core": 0.1375, "cb": 0.135, "xgb": 0.10125, "lgb": 0.10125, "mlp": 0.1125},
        60: {"bohn_full": 0.45, "bohn_core": 0.15, "cb": 0.144, "xgb": 0.096, "lgb": 0.08, "mlp": 0.08},
    }
    w_v8 = {int(k): v for k, v in locked["head_weights"].items()}
    heads_v8 = tuple(locked.get("heads_used", list(ALL_V8_HEADS)))
    meta_mode = str(locked.get("meta_mode", "meta_pure_epi"))
    meta_C = float(locked.get("meta_C", 0.02))
    blend_alpha = float(locked.get("blend_alpha", 0.45))
    veto_thr = locked.get("veto_sh_thr", -0.10)
    hcap_v8 = {int(k): int(v) for k, v in (locked.get("max_slots_by_horizon") or {"60": 1, "30": 2}).items()}
    res10_v8 = int(locked.get("reserve_slots_for_10m", 0))

    z7, m7, mn = build_ensemble_and_meta(oos_cache["v71"], V71_HEADS, w_v71, df_btc, mb8, df_eth, me8, Xb_g6, Xe_g6, ev_b, ev_e)
    z8_raw, m8, _ = build_ensemble_and_meta(oos_cache["v8"], heads_v8, w_v8, df_btc, mb8, df_eth, me8, Xb_g6, Xe_g6, ev_b, ev_e)

    # Apply locked strictly causal rolling mean-centering (`shift(1)`, 30d = 43200m) for balanced LONG/SHORT symmetry!
    c_win = int(locked.get("causal_center_win", 0))
    z8 = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s = pd.Series(z8_raw[h][sk])
            if c_win > 0:
                zc = (s - s.rolling(c_win, min_periods=1440).mean().shift(1).fillna(0.0)).values
            else:
                zc = s.values
            z8[h][sk] = zc
            m8[h][sk] = m8[h][sk].copy()
            m8[h][sk][:, 0] = np.abs(np.nan_to_num(zc, nan=0.0))
            m8[h][sk][:, 1] = np.sqrt(np.maximum(m8[h][sk][:, 0], 0.0))

    sh_oos = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Xb_g6["prem_gap15_snr"].values)[oos_mask],
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Xe_g6["prem_gap15_snr"].values)[oos_mask],
    }

    print("\n================ FINAL 91-DAY BLIND OOS (`2026-09-09 .. 2026-12-08`) ENSEMBLE AUC ================")
    for label, zu in (("Champion V7.1 (6-fam)", z7), ("Challenger V8 (8-fam)", z8)):
        parts, vals = [], []
        for h in (10, 30, 60):
            _, _, _, y_b, _, _ = make_targets(df_btc, mb8, h)
            _, _, _, y_e, _, _ = make_targets(df_eth, me8, h)
            ob = oos_mask & np.isfinite(y_b) & np.isfinite(zu[h]["B"])
            oe = oos_mask & np.isfinite(y_e) & np.isfinite(zu[h]["E"])
            ab, ae = roc_auc_score(y_b[ob], zu[h]["B"][ob]), roc_auc_score(y_e[oe], zu[h]["E"][oe])
            vals.append(0.5 * (ab + ae))
            parts.append(f"{h}m={0.5*(ab+ae):.5f} (B:{ab:.5f}/E:{ae:.5f})")
        print(f"  {label:24s} | {' | '.join(parts)} | Mean={np.mean(vals):.5f}")

    # Calibrate strictly causally across Blind OOS folds (`>= 2026-09-09`, trained strictly `< fold_start - h`)
    idx_m = {k: i for i, k in enumerate(mn)}
    pe_idx = [idx_m[k] for k in ("abs_zu", "abs_zu_sqrt", "fam_cv", "fam_agree", "lin_nl_gap", "xh_10", "xh_30", "xasset", "spoof")]
    c_idx = pe_idx + [idx_m["iv_rv"], idx_m["log_sig"]]

    def _build_oos_streams(s1_map, zu, mf, mode_name: str, use_veto: bool):
        streams, seeds = [], []
        for h in (10, 30, 60):
            ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc, mb8, h)
            ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth, me8, h)

            def _wlab(ep, sp, z_arr, slip_bp: float):
                is_l = z_arr >= 0.0
                sl = slip_bp / 10000.0
                ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
                return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(z_arr), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

            w0_b, w0_e = _wlab(ep_b, sp_b, zu[h]["B"], 0.0), _wlab(ep_e, sp_e, zu[h]["E"], 0.0)
            w15_b, w15_e = _wlab(ep_b, sp_b, zu[h]["B"], 1.5), _wlab(ep_e, sp_e, zu[h]["E"], 1.5)

            def _fp(cut_ts, te_mask):
                cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(zu[h]["B"])
                ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(zu[h]["E"])
                Xz = np.concatenate([zu[h]["B"][cb], zu[h]["E"][ce]]).reshape(-1, 1)
                yz = np.concatenate([y_b[cb], y_e[ce]]).astype(int)
                lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(Xz, yz)
                if mode_name == "platt":
                    return {sk: lr1.predict_proba(np.nan_to_num(zu[h][sk][te_mask], nan=0.0).reshape(-1, 1))[:, 1] for sk in ("B", "E")}

                def _fm(cidx, wb, we):
                    M = np.vstack([mf[h]["B"][cb][:, cidx], mf[h]["E"][ce][:, cidx]])
                    y = np.concatenate([wb[cb], we[ce]]).astype(int)
                    mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
                    clf = LogisticRegression(C=meta_C, fit_intercept=True, max_iter=400).fit(np.clip((M - mu) / sd, -5, 5), y)
                    return clf, mu, sd

                mpe = _fm(pe_idx, w0_b, w0_e)
                ms15 = _fm(c_idx, w15_b, w15_e) if mode_name == "meta_blend_epi_s15" else None
                res = {}
                for sk in ("B", "E"):
                    zt = np.nan_to_num(zu[h][sk][te_mask], nan=0.0)
                    clf, mu, sd = mpe
                    pw = np.clip(clf.predict_proba(np.clip((mf[h][sk][te_mask][:, pe_idx] - mu) / sd, -5, 5))[:, 1], 0.50, 0.98)
                    if ms15 is not None:
                        c2, m2, s2 = ms15
                        pw2 = np.clip(c2.predict_proba(np.clip((mf[h][sk][te_mask][:, c_idx] - m2) / s2, -5, 5))[:, 1], 0.50, 0.98)
                        pw = (1.0 - blend_alpha) * pw + blend_alpha * pw2
                    res[sk] = np.where(zt > 0, pw, np.where(zt < 0, 1.0 - pw, 0.5))
                return res

            seed_m = (ts >= OOS_EVAL_START - pd.Timedelta(days=10)) & (ts < OOS_EVAL_START)
            sr = _fp(OOS_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h), seed_m)
            seeds.append(np.column_stack([np.maximum(sr["B"], 1.0 - sr["B"]), np.maximum(sr["E"], 1.0 - sr["E"])]))

            pf = {"B": np.full(n_all, np.nan), "E": np.full(n_all, np.nan)}
            for _, t_s, t_e in s1_map[h]["folds"]:
                if t_s < OOS_EVAL_START:
                    continue
                te = (ts >= t_s) & (ts < t_e)
                fr = _fp(t_s - pd.Timedelta(minutes=h), te)
                pf["B"][te], pf["E"][te] = fr["B"], fr["E"]

            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                p_arr = pf[sk][oos_mask]
                ent = {"symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h], "probs": p_arr, "entry_price": ep[oos_mask], "settle_price": sp[oos_mask], "valid_px": vp[oos_mask]}
                if use_veto and veto_thr is not None:
                    sgn = np.where(p_arr >= 0.5, 1.0, -1.0)
                    ent["allow_mask"] = (sgn * sh_oos[sk]) >= float(veto_thr)
                streams.append(ent)
        return streams, np.column_stack(seeds).ravel()

    st7, sd7 = _build_oos_streams(oos_cache["v71"], z7, m7, "platt", False)
    st8_p, sd8_p = _build_oos_streams(oos_cache["v8"], z8, m8, "platt", False)
    st8_f, sd8_f = _build_oos_streams(oos_cache["v8"], z8, m8, meta_mode, veto_thr is not None)

    print("\n================ FINAL ONE-SHOT 91-DAY BLIND OOS RESULTS (2026-09-09 .. 2026-12-08) ================")
    oos_report = {}

    def _rep(tag: str, st, sd, td: int, *, slots=5, cd=2, cap=None, res10=0, fl=0.55):
        r = simulate_binance_5slot(st, oos_ts, max_open_orders=slots, cooldown_min=cd, max_slots_by_horizon=cap, reserve_slots_for_10m=res10, adaptive_target_daily=td, adaptive_seed_scores=sd, adaptive_min_floor=fl)
        mdf = r["monthly"]
        ms = " ".join(f"{row['month'][-2:]}:{row['win_rate_pct']:.1f}%" for _, row in mdf.iterrows()) if len(mdf) else ""
        hs = " ".join(f"{k}m:{v['share_pct']}%({v['wr_pct']}%)" for k, v in r["by_horizon"].items())
        print(f"  {tag:48s} | {r['orders_per_day']:5.1f}/d ({r['trades']:4d}) | WR={r['win_rate_pct']:5.2f}% (sl2.8:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}% | {ms} | {hs}", flush=True)
        r_ser = {k: v for k, v in r.items() if not isinstance(v, pd.DataFrame)}
        r_ser["monthly"] = mdf.to_dict(orient="records") if len(mdf) else []
        oos_report[tag] = r_ser

    _rep("Unconstrained Champion V7.1 (999-slot, td=100)", st7, sd7, 100, slots=999, cd=0, fl=0.55)
    _rep("Unconstrained Challenger V8 (999-slot, td=100)", st8_f, sd8_f, 100, slots=999, cd=0, fl=0.55)
    _rep("5-Slot Champion V7.1 LIVE (td=100, fl=0.59)", st7, sd7, 100, fl=0.59)
    _rep("5-Slot Challenger V8 Platt (td=100, fl=0.58)", st8_p, sd8_p, 100, cap=hcap_v8, res10=res10_v8, fl=0.58)
    _rep("5-Slot Challenger V8 FULL (td=100, fl=0.58)", st8_f, sd8_f, 100, cap=hcap_v8, res10=res10_v8, fl=0.58)
    _rep("5-Slot Champion V7.1 >=100/d (td=250)", st7, sd7, 250, fl=0.55)
    _rep("5-Slot Challenger V8 Platt >=100/d (td=250)", st8_p, sd8_p, 250, cap=hcap_v8, res10=res10_v8, fl=0.55)
    _rep("5-Slot Challenger V8 FULL >=100/d (td=250)", st8_f, sd8_f, 250, cap=hcap_v8, res10=res10_v8, fl=0.55)
    _rep("5-Slot Challenger V8 Precision (td=70, 1m+1s)", st8_f, sd8_f, 70, cap=hcap_v8, res10=res10_v8, fl=0.58)

    (RES_CACHE / "v8_blind_oos_report.json").write_text(json.dumps(oos_report, indent=2, default=str), encoding="utf-8")

    # Step 3: Export Final Production V8 Bundles trained up to `2026-12-08` + Warm Seed + Exact Bundle Audits!
    print("\n================ EXPORTING FINAL V8 CHALLENGER PRODUCTION BUNDLES ================", flush=True)
    end_ts = ts[-1] + pd.Timedelta(minutes=1)
    bundles = {}
    adapt_seed_cols = []
    seed_win = (ts >= ts[-1] - pd.Timedelta(days=10))

    for h in (10, 30, 60):
        tf = time.time()
        pruned_lin_idx = feat_sel[str(h)]["pruned_lin_idx"]
        kept_gbdt_cols = feat_sel[str(h)]["kept_gbdt_cols"]
        Xb_gk = Xb_g8[kept_gbdt_cols].values
        Xe_gk = Xe_g8[kept_gbdt_cols].values
        perm8, sign8 = build_gbdt_symmetry_spec(kept_gbdt_cols + ["is_eth"])
        ep_b, sp_b, vp_b, y_b, z_b, lm_b = make_targets(df_btc, mb8, h)
        ep_e, sp_e, vp_e, y_e, z_e, lm_e = make_targets(df_eth, me8, h)

        ms = fit_v8_fold_models(
            h, Xb_l8.values, Xe_l8.values, Xb_gk, Xe_gk, Mb_m8, Me_m8,
            sig_b, sig_e, y_b, z_b, lm_b, y_e, z_e, lm_e,
            ts, end_ts, list(Xb_l8.columns), core8, pruned_lin_idx, perm8, sign8,
            refit_nonlinear=True, prev_nl=None,
        )

        # Compute recent 30-day OOF head scales & fit final Zero-Intercept Platt + Strictly-EVEN Meta-Labeler!
        oo8 = oos_cache["v8"][h]["oof"]
        rec30 = ts >= (ts[-1] - pd.Timedelta(days=30))
        head_stds = {}
        for k in heads_v8:
            vals = np.concatenate([oo8[k]["B"][rec30], oo8[k]["E"][rec30]])
            vals = vals[np.isfinite(vals)]
            head_stds[k] = float(max(np.std(vals), 1e-6))

        mdl = V8SuperEnsemble(
            horizon=h,
            lin_feature_names=list(Xb_l8.columns),
            core_col_indices=core8,
            pruned_col_indices=pruned_lin_idx,
            gbdt_feature_names=kept_gbdt_cols,
            gbdt_perm=perm8,
            gbdt_sign=sign8,
            head_weights=w_v8[h],
            head_stds=head_stds,
            lin_nl_lam=LIN_NL_GAP_LAM,
            vol_mod_alpha=VOL_MOD_ALPHA.get(h, 0.0),
        )
        mdl.bohn_full, mdl.bohn_core, mdl.bohn_pruned = ms["bohn_full"], ms["bohn_core"], ms["bohn_pruned"]
        mdl.cb_cls, mdl.xgb_cls, mdl.lgb_cls = ms["cb"], ms["xgb"], ms["lgb"]
        mdl.mlp_cls, mdl.film_cls, mdl.reg_ret, mdl.mag_model = ms["mlp"], ms["film"], ms["reg_ret"], ms["mag"]

        # Fit final calibrator + Meta-Labeler on full Pre-Warm + Pre-Test + OOS OOF (`ts >= PRE_WARM_START`)
        cb = (ts >= PRE_WARM_START) & np.isfinite(y_b) & np.isfinite(z8[h]["B"])
        ce = (ts >= PRE_WARM_START) & np.isfinite(y_e) & np.isfinite(z8[h]["E"])
        Xz = np.concatenate([z8[h]["B"][cb], z8[h]["E"][ce]]).reshape(-1, 1)
        yz = np.concatenate([y_b[cb], y_e[ce]]).astype(int)
        mdl.calibrator = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(Xz, yz)
        assert float(mdl.calibrator.predict_proba([[0.0]])[0, 1]) == 0.5, "Platt calibrator P(UP|0) != 0.5!"

        # Compute z_lin/z_nl/z_dual/z_fin live scales over last 35 days
        z_l_rec, z_n_rec, z_d_rec = [], [], []
        for sk in ("B", "E"):
            hs_rec = {k: oo8[k][sk][rec30] for k in heads_v8}
            zl_r, zn_r, zd_r, _ = mdl.combine_components(hs_rec)
            z_l_rec.append(zl_r); z_n_rec.append(zn_r); z_d_rec.append(zd_r)
        mdl.z_lin_std = float(max(np.nanstd(np.concatenate(z_l_rec)), 1e-6))
        mdl.z_nl_std = float(max(np.nanstd(np.concatenate(z_n_rec)), 1e-6))
        mdl.z_dual_std = float(max(np.nanstd(np.concatenate(z_d_rec)), 1e-6))
        # Exact z_fin std over last 35 days (matching live zf_mod = (z_dual + xh) * epi_m * vm!)
        zf_rec_parts = []
        for sk in ("B", "E"):
            hs_r = {k: oo8[k][sk][rec30] for k in heads_v8}
            zl_r, zn_r, zd_r, _ = mdl.combine_components(hs_r)
            zf_r = zd_r.copy()
            if h == 10:
                zd30 = sum((w_v8[30].get(k, 0.0)) * (oos_cache["v8"][30]["oof"][k][sk][rec30] / max(float(np.nanstd(oos_cache["v8"][30]["oof"][k][sk][rec30])), 1e-6)) for k in heads_v8)
                zd60 = sum((w_v8[60].get(k, 0.0)) * (oos_cache["v8"][60]["oof"][k][sk][rec30] / max(float(np.nanstd(oos_cache["v8"][60]["oof"][k][sk][rec30])), 1e-6)) for k in heads_v8)
                zf_r = zf_r + 0.14 * np.nan_to_num(zd30, nan=0.0) + 0.05 * np.nan_to_num(zd60, nan=0.0)
            elif h == 30:
                zd10 = sum((w_v8[10].get(k, 0.0)) * (oos_cache["v8"][10]["oof"][k][sk][rec30] / max(float(np.nanstd(oos_cache["v8"][10]["oof"][k][sk][rec30])), 1e-6)) for k in heads_v8)
                zd60 = sum((w_v8[60].get(k, 0.0)) * (oos_cache["v8"][60]["oof"][k][sk][rec30] / max(float(np.nanstd(oos_cache["v8"][60]["oof"][k][sk][rec30])), 1e-6)) for k in heads_v8)
                zf_r = zf_r + 0.15 * np.nan_to_num(zd10, nan=0.0) + 0.08 * np.nan_to_num(zd60, nan=0.0)
            elif h == 60:
                zd30 = sum((w_v8[30].get(k, 0.0)) * (oos_cache["v8"][30]["oof"][k][sk][rec30] / max(float(np.nanstd(oos_cache["v8"][30]["oof"][k][sk][rec30])), 1e-6)) for k in heads_v8)
                zf_r = zf_r + 0.15 * np.nan_to_num(zd30, nan=0.0)
            em_r, _ = mdl.epistemic_multiplier(zl_r, zn_r)
            vm_r = np.nan_to_num(oo8["vol_mult"][sk][rec30], nan=1.0)
            zf_rec_parts.append(zf_r * em_r * vm_r)
        mdl.z_scale_std = float(max(np.nanstd(np.concatenate(zf_rec_parts)), 1e-6))

        # Fit final Strictly-EVEN Meta-Labeler
        def _wlab_f(ep, sp, z_arr, slip_bp: float):
            is_l = z_arr >= 0.0
            sl = slip_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(z_arr), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wlab_f(ep_b, sp_b, z8[h]["B"], 0.0), _wlab_f(ep_e, sp_e, z8[h]["E"], 0.0)
        w15_b, w15_e = _wlab_f(ep_b, sp_b, z8[h]["B"], 1.5), _wlab_f(ep_e, sp_e, z8[h]["E"], 1.5)
        M_pe = np.vstack([m8[h]["B"][cb][:, pe_idx], m8[h]["E"][ce][:, pe_idx]])
        mu_pe, sd_pe = M_pe.mean(axis=0), np.maximum(M_pe.std(axis=0), 1e-6)
        clf_pe = LogisticRegression(C=meta_C, fit_intercept=True, max_iter=400).fit(np.clip((M_pe - mu_pe) / sd_pe, -5, 5), np.concatenate([w0_b[cb], w0_e[ce]]).astype(int))
        M_s = np.vstack([m8[h]["B"][cb][:, c_idx], m8[h]["E"][ce][:, c_idx]])
        mu_s, sd_s = M_s.mean(axis=0), np.maximum(M_s.std(axis=0), 1e-6)
        clf_s = LogisticRegression(C=meta_C, fit_intercept=True, max_iter=400).fit(np.clip((M_s - mu_s) / sd_s, -5, 5), np.concatenate([w15_b[cb], w15_e[ce]]).astype(int))

        mdl.meta_mode = meta_mode
        mdl.meta_pure_epi = (clf_pe, mu_pe, sd_pe)
        mdl.meta_slip15 = (clf_s, mu_s, sd_s)
        mdl.meta_blend_alpha = blend_alpha if meta_mode == "meta_blend_epi_s15" else 0.0

        mdl.save(EXPORT_DIR / f"live_v8_{h}m")
        bundles[h] = mdl
        print(f"  Exported live_v8_{h}m.pkl in {time.time()-tf:.1f}s (meta={meta_mode})", flush=True)

        # Save warm adaptive confidences from last 10 days of OOS
        for s_item in st8_f:
            if s_item["horizon"] == h:
                p_tail = s_item["probs"][-14400:]
                adapt_seed_cols.append(np.maximum(p_tail, 1.0 - p_tail))

    np.save(EXPORT_DIR / "chall_adapt.npy", np.column_stack(adapt_seed_cols).ravel().astype(np.float32))

    # Step 4: FINAL EXPORTED-BUNDLE EXACT MIRROR-ANTISYMMETRY & <0.2s SPEED AUDIT!
    print("\n================ EXPORTED V8 BUNDLE ANTISYMMETRY & <0.2s SPEED AUDIT ================", flush=True)
    from models_core import apply_linear_mirror, build_linear_symmetry_spec
    perm_l, sign_l, center_l, mask_l = build_linear_symmetry_spec(list(Xb_l8.columns), drop_raw_carry=True)
    idx_sample = np.arange(n_all - 500, n_all)
    for h, mdl in bundles.items():
        Xl = Xb_l8.values[idx_sample]
        Xg = Xb_g8[mdl.gbdt_feature_names].values[idx_sample]
        Xl_m = center_l[None, :] + apply_linear_mirror(Xl, perm_l, sign_l, center_l, mask_l)
        Xg_m = apply_mirror(np.column_stack([Xg, np.zeros(len(Xg), dtype=np.float32)]), mdl.gbdt_perm, mdl.gbdt_sign)[:, :-1]
        hp = mdl.predict_head_logits(Xl, Xg, "BTCUSDT")
        hm = mdl.predict_head_logits(Xl_m, Xg_m, "BTCUSDT")
        _, _, zdp, _ = mdl.combine_components(hp)
        _, _, zdm, _ = mdl.combine_components(hm)
        max_err = float(np.max(np.abs(zdp + zdm)))
        p0 = mdl.predict_calibrated_prob(0.0, 0.0, {k: np.array([0.0]) for k in mdl.head_weights})
        print(f"  [live_v8_{h:2d}m.pkl] max|z(x)+z(T(x))| = {max_err:.2e} (<1e-6 PASS={max_err<1e-6}) | P(UP|z=0) = {p0:.6f} (PASS={abs(p0-0.5)<1e-9})")
        assert max_err < 1e-6 and abs(p0 - 0.5) < 1e-9

    # Benchmark Attack #1 batched Phase-B inference on the exported V8 8-family bundles!
    t_b = time.perf_counter()
    for h, mdl in bundles.items():
        xl_b = Xb_l8.values[-1:]
        xl_e = Xe_l8.values[-1:]
        xg_b = Xb_g8[mdl.gbdt_feature_names].values[-1:]
        xg_e = Xe_g8[mdl.gbdt_feature_names].values[-1:]
        fast_predict_head_logits_pair(mdl, xl_b, xl_e, xg_b, xg_e)
    inf_ms = (time.perf_counter() - t_b) * 1000.0
    print(f"  [Attack #1 V8 8-Family Batched 3-Horizon Inference]: {inf_ms:.2f} ms (Target < 200 ms -> PASS={inf_ms<200.0})")


if __name__ == "__main__":
    main()
