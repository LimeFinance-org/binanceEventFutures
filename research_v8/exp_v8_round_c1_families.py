"""
Round C1 (STRICTLY 86-Day Pre-Test `< 2026-09-09`, ZERO Blind OOS access!):
Tests 3 brand-new genuinely orthogonal mirror-antisymmetric families on `10m` (75-85% of all 5-slot trades!):
  1. `mag_wt_cls` : Magnitude-Weighted Mirror-Antisymmetric LGB+CB Classifier (`w_i * (0.30 + min(|z_ret|, 2.0))`,
                    strictly EVEN weight since |-z|==|+z|, focuses splits on decisive moves vs 1bp noise!)
  2. `mh_reg`     : Multi-Horizon Smoothed Return Regressor (`0.70 * z_ret_10m + 0.30 * z_ret_30m`, lower target variance!)
  3. `et_lgb`     : Mirror-Antisymmetric Randomized-Split Extra-Trees LightGBM (`extra_trees=True`, deeper diverse splits!)

Evaluates whether ANY of these 3 new families adds real Pre-Test AUC & 5-slot WR gain over V8 8-Family (`10m AUC = 0.55603`).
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
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR
from eval_harness import OOS_EVAL_START, PRE_EVAL_END, PRE_EVAL_START, make_full_walk_forward_folds
from features_v8 import build_v8_gbdt_features
from models_core import _logit_clip, apply_mirror, build_gbdt_symmetry_spec, compute_time_decay_weights
from run_champion_pretest import make_targets
from run_v8_pretest import V8_FEAT_SEL_JSON, V8_PRETEST_OOF

RES_CACHE = Path(__file__).resolve().parent / "cache"
C1_OOF_PKL = RES_CACHE / "v8_round_c1_10m_oof.pkl"


def main():
    t0 = time.time()
    print("=== ROUND C1: 3 NEW ORTHOGONAL 10m FAMILIES ON 86d PRE-TEST (< 2026-09-09 ONLY!) ===", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p, df_eth_p = df_btc.loc[pre_cut].copy(), df_eth.loc[pre_cut].copy()
    ts = pd.DatetimeIndex(pd.to_datetime(df_btc_p["timestamp_utc"], utc=True))
    pt = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)

    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    feat_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    kept_cols = feat_sel["10"]["kept_gbdt_cols"]
    Xb_g = build_v8_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1, df_v7)[kept_cols].values
    Xe_g = build_v8_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1, df_v7)[kept_cols].values
    perm, sign = build_gbdt_symmetry_spec(kept_cols + ["is_eth"])

    mb = pd.DataFrame({"timestamp_utc": df_btc_p["timestamp_utc"], "vol_20": np.log(df_btc_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_eth_p["timestamp_utc"], "vol_20": np.log(df_eth_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})

    _, _, _, y10_b, z10_b, _ = make_targets(df_btc_p, mb, 10)
    _, _, _, y10_e, z10_e, _ = make_targets(df_eth_p, me, 10)
    _, _, _, _, z30_b, _ = make_targets(df_btc_p, mb, 30)
    _, _, _, _, z30_e, _ = make_targets(df_eth_p, me, 30)

    # Multi-horizon smoothed target (0.70 * z10 + 0.30 * z30, strictly purged by 30m!)
    zmh_b = np.clip(0.70 * np.nan_to_num(z10_b, nan=0.0) + 0.30 * np.nan_to_num(z30_b, nan=0.0), -2.5, 2.5)
    zmh_e = np.clip(0.70 * np.nan_to_num(z10_e, nan=0.0) + 0.30 * np.nan_to_num(z30_e, nan=0.0), -2.5, 2.5)
    zmh_b = np.where(np.isfinite(z10_b) & np.isfinite(z30_b), zmh_b, np.nan)
    zmh_e = np.where(np.isfinite(z10_e) & np.isfinite(z30_e), zmh_e, np.nan)

    n = len(ts)
    oof = {k: {"B": np.full(n, np.nan), "E": np.full(n, np.nan)} for k in ("mag_wt_cls", "mh_reg", "et_lgb")}
    folds = make_full_walk_forward_folds(10, include_oos=False)
    last_mk = None
    mw_lgb = mw_cb = mh_lgb = mh_cb = et_m = None

    for fname, t_s, t_e in folds:
        tf = time.time()
        # Strict 30m purge since mh_reg uses z30 target!
        cut = t_s - pd.Timedelta(minutes=30)
        te = (ts >= t_s) & (ts < t_e)
        mk = (t_s.year, t_s.month)
        is_tiny = (t_e - t_s).total_seconds() < 5 * 86400
        refit = (mw_lgb is None) or (mk != last_mk and not is_tiny)
        if refit:
            min_tr = t_s - pd.Timedelta(days=195)
            tr_b = (ts >= min_tr) & (ts < cut) & np.isfinite(y10_b) & np.isfinite(zmh_b)
            tr_e = (ts >= min_tr) & (ts < cut) & np.isfinite(y10_e) & np.isfinite(zmh_e)
            wb = compute_time_decay_weights(ts[tr_b], t_s, 52.0)
            we = compute_time_decay_weights(ts[tr_e], t_s, 52.0)

            Xtr = np.vstack([
                np.column_stack([Xb_g[tr_b][::2], np.zeros(tr_b.sum(), dtype=np.float32)[::2]]),
                np.column_stack([Xe_g[tr_e][::2], np.ones(tr_e.sum(), dtype=np.float32)[::2]]),
            ])
            yp = np.concatenate([y10_b[tr_b][::2], y10_e[tr_e][::2]]).astype(np.int32)
            zp = np.concatenate([z10_b[tr_b][::2], z10_e[tr_e][::2]]).astype(np.float32)
            zmhp = np.concatenate([zmh_b[tr_b][::2], zmh_e[tr_e][::2]]).astype(np.float32)
            wp = np.concatenate([wb[::2], we[::2]])
            # Strictly EVEN magnitude sample weight (|-z| == |+z|!)
            w_mag = wp * (0.30 + np.minimum(np.abs(zp), 2.0))

            Xtr_2 = np.vstack([Xtr, apply_mirror(Xtr, perm, sign)])
            yp_2 = np.concatenate([yp, 1 - yp])
            zmhp_2 = np.concatenate([zmhp, -zmhp])
            wp_2 = np.concatenate([wp, wp])
            w_mag_2 = np.concatenate([w_mag, w_mag])
            del Xtr

            # 1. Magnitude-Weighted Mirror-Antisymmetric Classifiers
            mw_lgb = lgb.LGBMClassifier(
                n_estimators=360, max_depth=5, num_leaves=23, learning_rate=0.03,
                min_child_samples=3500, subsample=0.75, subsample_freq=1, colsample_bytree=0.50,
                reg_alpha=30.0, reg_lambda=130.0, max_bin=255, n_jobs=8, random_state=301, verbose=-1,
            ).fit(Xtr_2, yp_2, sample_weight=w_mag_2)
            mw_cb = CatBoostClassifier(
                iterations=380, depth=5, learning_rate=0.038, l2_leaf_reg=80.0,
                border_count=254, subsample=0.75, random_seed=302, thread_count=8, verbose=0,
            ).fit(Xtr_2, yp_2, sample_weight=w_mag_2)

            # 2. Multi-Horizon Continuous Return Regressors (0.70*z10 + 0.30*z30)
            mh_lgb = lgb.LGBMRegressor(
                objective="huber", alpha=1.25, n_estimators=340, max_depth=5, num_leaves=21, learning_rate=0.03,
                min_child_samples=3500, subsample=0.75, subsample_freq=1, colsample_bytree=0.50,
                reg_alpha=30.0, reg_lambda=140.0, max_bin=255, n_jobs=8, random_state=303, verbose=-1,
            ).fit(Xtr_2, zmhp_2, sample_weight=wp_2)
            mh_cb = CatBoostRegressor(
                loss_function="RMSE", iterations=340, depth=5, learning_rate=0.035, l2_leaf_reg=80.0,
                border_count=254, subsample=0.75, random_seed=304, thread_count=8, verbose=0,
            ).fit(Xtr_2, zmhp_2, sample_weight=wp_2)

            # 3. Randomized-Split ExtraTrees LightGBM (orthogonal randomized split thresholds!)
            et_m = lgb.LGBMClassifier(
                extra_trees=True, n_estimators=550, max_depth=6, num_leaves=31, learning_rate=0.025,
                min_child_samples=3000, subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
                reg_alpha=30.0, reg_lambda=150.0, max_bin=255, n_jobs=8, random_state=305, verbose=-1,
            ).fit(Xtr_2, yp_2, sample_weight=wp_2)
            del Xtr_2
            last_mk = mk

        Xte_b = np.column_stack([Xb_g[te], np.zeros(te.sum(), dtype=np.float32)])
        Xte_e = np.column_stack([Xe_g[te], np.ones(te.sum(), dtype=np.float32)])
        Xte_bm, Xte_em = apply_mirror(Xte_b, perm, sign), apply_mirror(Xte_e, perm, sign)

        oof["mag_wt_cls"]["B"][te] = 0.25 * (_logit_clip(mw_lgb.booster_.predict(Xte_b)) - _logit_clip(mw_lgb.booster_.predict(Xte_bm))) + 0.25 * (_logit_clip(mw_cb.predict_proba(Xte_b)[:, 1]) - _logit_clip(mw_cb.predict_proba(Xte_bm)[:, 1]))
        oof["mag_wt_cls"]["E"][te] = 0.25 * (_logit_clip(mw_lgb.booster_.predict(Xte_e)) - _logit_clip(mw_lgb.booster_.predict(Xte_em))) + 0.25 * (_logit_clip(mw_cb.predict_proba(Xte_e)[:, 1]) - _logit_clip(mw_cb.predict_proba(Xte_em)[:, 1]))
        oof["mh_reg"]["B"][te] = 0.25 * (mh_lgb.booster_.predict(Xte_b) - mh_lgb.booster_.predict(Xte_bm)) + 0.25 * (mh_cb.predict(Xte_b) - mh_cb.predict(Xte_bm))
        oof["mh_reg"]["E"][te] = 0.25 * (mh_lgb.booster_.predict(Xte_e) - mh_lgb.booster_.predict(Xte_em)) + 0.25 * (mh_cb.predict(Xte_e) - mh_cb.predict(Xte_em))
        oof["et_lgb"]["B"][te] = 0.5 * (_logit_clip(et_m.booster_.predict(Xte_b)) - _logit_clip(et_m.booster_.predict(Xte_bm)))
        oof["et_lgb"]["E"][te] = 0.5 * (_logit_clip(et_m.booster_.predict(Xte_e)) - _logit_clip(et_m.booster_.predict(Xte_em)))
        print(f"  [C1 10m] {fname:8s} ({'+3FAM' if refit else 'pred '}) {time.time()-tf:5.1f}s", flush=True)

    with open(C1_OOF_PKL, "wb") as fp:
        pickle.dump(oof, fp)

    # Evaluate individual AUC + incremental blend AUC vs V8 8-Family (`0.55603`)!
    with open(V8_PRETEST_OOF, "rb") as fp:
        s1_v8 = pickle.load(fp)

    def _cstd(a):
        s = pd.Series(a)
        return (s / np.maximum(s.rolling(20160, min_periods=2000).std().shift(1).bfill(), 1e-6)).values

    print("\n=== ROUND C1 10m 86-DAY PRE-TEST AUC COMPARISON ===")
    ob = pt & np.isfinite(y10_b)
    oe = pt & np.isfinite(y10_e)
    for k in ("mag_wt_cls", "mh_reg", "et_lgb"):
        ab = roc_auc_score(y10_b[ob], oof[k]["B"][ob])
        ae = roc_auc_score(y10_e[oe], oof[k]["E"][oe])
        print(f"  NEW {k:12s} | BTC={ab:.5f} ETH={ae:.5f} Avg={0.5*(ab+ae):.5f}")

    # Compare adding each new head at 15% weight to V8 8-Family PreWarmOptWt!
    w10 = {'bohn_full': 0.1031, 'bohn_core': 0.1143, 'bohn_pruned': 0.1066, 'cb': 0.076, 'xgb': 0.073, 'lgb': 0.0779, 'mlp': 0.1314, 'film': 0.1358, 'reg_ret': 0.1819}
    zb_base = sum(w * _cstd(s1_v8[10]["oof"][k]["B"]) for k, w in w10.items())
    ze_base = sum(w * _cstd(s1_v8[10]["oof"][k]["E"]) for k, w in w10.items())
    a_base = 0.5 * (roc_auc_score(y10_b[ob], zb_base[ob]) + roc_auc_score(y10_e[oe], ze_base[oe]))
    print(f"  BASE V8 8-Fam (10m) : Avg AUC = {a_base:.5f}")
    for k in ("mag_wt_cls", "mh_reg", "et_lgb"):
        zb = 0.85 * zb_base + 0.15 * _cstd(oof[k]["B"])
        ze = 0.85 * ze_base + 0.15 * _cstd(oof[k]["E"])
        ak = 0.5 * (roc_auc_score(y10_b[ob], zb[ob]) + roc_auc_score(y10_e[oe], ze[oe]))
        print(f"  BASE + 15% {k:10s}: Avg AUC = {ak:.5f} (diff={ak-a_base:+.5f})")
    zb_all = 0.70 * zb_base + 0.10 * _cstd(oof["mag_wt_cls"]["B"]) + 0.10 * _cstd(oof["mh_reg"]["B"]) + 0.10 * _cstd(oof["et_lgb"]["B"])
    ze_all = 0.70 * ze_base + 0.10 * _cstd(oof["mag_wt_cls"]["E"]) + 0.10 * _cstd(oof["mh_reg"]["E"]) + 0.10 * _cstd(oof["et_lgb"]["E"])
    a_all = 0.5 * (roc_auc_score(y10_b[ob], zb_all[ob]) + roc_auc_score(y10_e[oe], ze_all[oe]))
    print(f"  BASE + ALL 3 NEW    : Avg AUC = {a_all:.5f} (diff={a_all-a_base:+.5f}) | Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
