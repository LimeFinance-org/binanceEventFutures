"""
Step 1 & 2: Automated Zero-Leakage Future-Tampering Unit Test on V7.1 Features +
Champion V7.1 Strict 86-Day Pre-Test (2026-06-15 .. 2026-09-08) Baseline under Exact Binance 5-Slot Cap!

Strictly ZERO access to the 91-day Blind OOS (2026-09-09 .. 2026-12-08)!
Saves Pre-Test Stage-1 OOF cache -> `research_v8/cache/v71_pretest_oof.pkl` so every subsequent
V8 ablation (slot scheduling, meta-abstention, feature selection, new heads, calibration) is compared
100% apples-to-apples against Champion V7.1 on the exact same 86-day Pre-Test window!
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
from features import (
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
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
from eval_harness import (
    EMPIRICAL_V7_SLIP_BPS,
    OOS_EVAL_START,
    PRE_EVAL_END,
    PRE_EVAL_START,
    PRE_WARM_START,
    make_full_walk_forward_folds,
    run_future_tampering_test,
    simulate_binance_5slot,
)

RES_CACHE = Path(__file__).resolve().parent / "cache"
RES_CACHE.mkdir(parents=True, exist_ok=True)
V71_PRETEST_OOF = RES_CACHE / "v71_pretest_oof.pkl"
EPS = 1e-12
VOL_MOD_ALPHA = {10: 0.35, 30: 0.20, 60: 0.0}
LIN_NL_GAP_LAM = 0.20


def make_targets(df_raw: pd.DataFrame, meta: pd.DataFrame, horizon: int):
    ep = df_raw["idx_open"].astype(np.float64).values
    sp = df_raw["idx_open"].shift(-horizon).astype(np.float64).values
    vp = np.isfinite(ep) & np.isfinite(sp) & (ep > 0) & (sp > 0)
    ret = np.where(vp, np.log(np.maximum(sp, EPS) / np.maximum(ep, EPS)), np.nan)
    y = np.where(vp & (sp > ep), 1.0, np.where(vp & (sp < ep), 0.0, np.nan)).astype(np.float32)
    z = np.where(
        vp,
        np.clip(ret / (meta["vol_20"].values * np.sqrt(float(horizon))), -4.0, 4.0),
        np.nan,
    ).astype(np.float32)
    y_lmag = np.where(vp, np.log(np.abs(ret) + 1e-6), np.nan).astype(np.float32)
    return ep, sp, vp, y, z, y_lmag


def run_stage1_pretest_for_horizon(
    horizon: int,
    Xb_lin_df: pd.DataFrame, Xe_lin_df: pd.DataFrame,
    Xb_gbdt_df: pd.DataFrame, Xe_gbdt_df: pd.DataFrame,
    Mb_mag: np.ndarray, Me_mag: np.ndarray,
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    core_idx: list[int],
) -> dict:
    t0 = time.time()
    lin_names = list(Xb_lin_df.columns)
    core_names = [lin_names[i] for i in core_idx]
    gbdt_cols = list(Xb_gbdt_df.columns) + ["is_eth"]
    perm, sign = build_gbdt_symmetry_spec(gbdt_cols)

    Xb_l, Xe_l = Xb_lin_df.values, Xe_lin_df.values
    Xb_g, Xe_g = Xb_gbdt_df.values, Xe_gbdt_df.values
    sig_b = mb["sig10"].values.astype(np.float64)
    sig_e = me["sig10"].values.astype(np.float64)
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    n = len(Xb_l)

    ep_b, sp_b, vp_b, y_b, z_b, lm_b = make_targets(df_btc, mb, horizon)
    ep_e, sp_e, vp_e, y_e, z_e, lm_e = make_targets(df_eth, me, horizon)

    # STRICTLY PRE-TEST FOLDS ONLY (include_oos=False)!
    folds = make_full_walk_forward_folds(horizon, include_oos=False)
    oof = {k: {"B": np.full(n, np.nan), "E": np.full(n, np.nan)} for k in ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp", "vol_mult")}

    last_gm = None
    cb_m = xgb_m = lgb_m = mlp_m = None
    h_mult = max(1, horizon // 10)
    t_depth = 5 if horizon == 10 else 4
    v_alpha = VOL_MOD_ALPHA.get(horizon, 0.0)
    stride = 2 if horizon == 10 else (3 if horizon == 30 else 4)
    eff_scale = 2.0 / float(stride)
    mlp_stride = max(stride, 3)
    mlp_seeds = (42 + horizon, 137 + horizon) if horizon <= 30 else (42 + horizon,)

    print(f"\n=== CHAMPION V7.1 PRE-TEST STAGE-1 ({horizon}m, {len(folds)} purged folds < 2026-09-09) ===", flush=True)
    for fname, t_s, t_e in folds:
        tf = time.time()
        cut = t_s - pd.Timedelta(minutes=horizon)
        tr = ts < cut
        te = (ts >= t_s) & (ts < t_e)

        bf = FourHeadBohningEnsemble(lin_names, horizon=horizon, half_life=55.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
        bf.fit(Xb_l[tr], y_b[tr], z_b[tr], ts[tr], Xe_l[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
        oof["bohn_full"]["B"][te] = bf.predict_logits(Xb_l[te], "BTCUSDT")
        oof["bohn_full"]["E"][te] = bf.predict_logits(Xe_l[te], "ETHUSDT")

        bc = FourHeadBohningEnsemble(core_names, horizon=horizon, half_life=52.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
        bc.fit(Xb_l[tr][:, core_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, core_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
        oof["bohn_core"]["B"][te] = bc.predict_logits(Xb_l[te][:, core_idx], "BTCUSDT")
        oof["bohn_core"]["E"][te] = bc.predict_logits(Xe_l[te][:, core_idx], "ETHUSDT")

        mag_m = ForwardMagnitudeModel(horizon=horizon, l2=2000.0, half_life=90.0)
        mag_m.fit(Mb_mag[tr], lm_b[tr], sig_b[tr], ts[tr], Me_mag[tr], lm_e[tr], sig_e[tr], ts[tr], ref_ts=t_s)
        oof["vol_mult"]["B"][te] = mag_m.vol_multiplier(Mb_mag[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
        oof["vol_mult"]["E"][te] = mag_m.vol_multiplier(Me_mag[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

        mk = (t_s.year, t_s.month)
        refit_g = (cb_m is None) or (mk != last_gm)
        if refit_g:
            min_tr = t_s - pd.Timedelta(days=195)
            tr_gb = (ts >= min_tr) & (ts < cut) & np.isfinite(y_b)
            tr_ge = (ts >= min_tr) & (ts < cut) & np.isfinite(y_e)
            wb = compute_time_decay_weights(ts[tr_gb], t_s, 52.0)
            we = compute_time_decay_weights(ts[tr_ge], t_s, 52.0)
            Xtr_g = np.vstack([
                np.column_stack([Xb_g[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                np.column_stack([Xe_g[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
            ])
            yp = np.concatenate([y_b[tr_gb], y_e[tr_ge]]).astype(np.int32)
            wp = np.concatenate([wb, we])

            mlp_m = BaggedAntiSymMLP(
                perm, sign, seeds=mlp_seeds,
                h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192,
            ).fit(Xtr_g[::mlp_stride], yp[::mlp_stride].astype(np.float32), wp[::mlp_stride])

            Xtr_s = Xtr_g[::stride]
            yp_s = yp[::stride]
            wp_s = wp[::stride]
            Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
            yp_2 = np.concatenate([yp_s, 1 - yp_s])
            wp_2 = np.concatenate([wp_s, wp_s])
            del Xtr_g, Xtr_s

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
        print(f"  [{horizon:2d}m] Fold {fname:8s} ({'+FIT' if refit_g else 'pred'}) in {time.time()-tf:5.1f}s", flush=True)

    print(f"  [{horizon:2d}m] Done in {time.time()-t0:.1f}s", flush=True)
    return {"horizon": horizon, "folds": folds, "oof": oof}


def evaluate_champion_pretest(stage1: dict, df_btc: pd.DataFrame, mb: pd.DataFrame, df_eth: pd.DataFrame, me: pd.DataFrame):
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    horizons = [10, 30, 60]

    # Combine 6 families exactly as V7.1
    z_lin_map, z_nl_map, z_dual = {}, {}, {}
    for h in horizons:
        oo = stage1[h]["oof"]
        z_lin_map[h], z_nl_map[h], z_dual[h] = {}, {}, {}
        for sk in ("B", "E"):
            if h == 10:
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
            z_lin_map[h][sk], z_nl_map[h][sk], z_dual[h][sk] = zl, znl, zd

    z_fin = {}
    for h in horizons:
        oo = stage1[h]["oof"]
        z_fin[h] = {}
        for sk in ("B", "E"):
            zf = z_dual[h][sk].copy()
            if h == 10:
                zf = zf + 0.14 * np.nan_to_num(z_dual[30][sk], nan=0.0) + 0.05 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 30:
                zf = zf + 0.15 * np.nan_to_num(z_dual[10][sk], nan=0.0) + 0.08 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 60:
                zf = zf + 0.15 * np.nan_to_num(z_dual[30][sk], nan=0.0)
            sl, sn = pd.Series(z_lin_map[h][sk]), pd.Series(z_nl_map[h][sk])
            rs_l = sl.rolling(20160, min_periods=2000).std().shift(1).bfill()
            rs_n = sn.rolling(20160, min_periods=2000).std().shift(1).bfill()
            epi_gap = np.abs((sl / np.maximum(rs_l, 1e-6)).values - (sn / np.maximum(rs_n, 1e-6)).values)
            epi_mult = 1.0 / (1.0 + LIN_NL_GAP_LAM * np.nan_to_num(epi_gap, nan=0.0))
            vm = np.nan_to_num(oo["vol_mult"][sk], nan=1.0)
            z_fin[h][sk] = zf * epi_mult * vm

    # Causal Pre-Test calibration on 2026-06-15 .. 2026-09-08 using ONLY PW/PT data < fold_start - h
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    streams = []
    seed_confs_list = []

    print("\n=== CHAMPION V7.1 STRICT 86-DAY PRE-TEST (2026-06-15 .. 2026-09-08) PER-HORIZON AUC ===")
    for h in horizons:
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth, me, h)
        z_unit = {}
        for sk in ("B", "E"):
            s = pd.Series(z_fin[h][sk])
            rstd = s.rolling(50400, min_periods=10000).std().shift(1).bfill()
            z_unit[sk] = (s / np.maximum(rstd, 1e-6)).values

        # Seed confidences for 7d adaptive threshold from 10 days before PRE_EVAL_START
        seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
        cut_pre0 = PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h)
        cm_b0 = (ts >= PRE_WARM_START) & (ts < cut_pre0) & np.isfinite(y_b) & np.isfinite(z_unit["B"])
        cm_e0 = (ts >= PRE_WARM_START) & (ts < cut_pre0) & np.isfinite(y_e) & np.isfinite(z_unit["E"])
        lr0 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
            np.concatenate([z_unit["B"][cm_b0], z_unit["E"][cm_e0]]).reshape(-1, 1),
            np.concatenate([y_b[cm_b0], y_e[cm_e0]]).astype(int),
        )
        p_pre_b = lr0.predict_proba(np.nan_to_num(z_unit["B"][seed_pre]).reshape(-1, 1))[:, 1]
        p_pre_e = lr0.predict_proba(np.nan_to_num(z_unit["E"][seed_pre]).reshape(-1, 1))[:, 1]
        seed_confs_list.append(np.column_stack([np.maximum(p_pre_b, 1.0 - p_pre_b), np.maximum(p_pre_e, 1.0 - p_pre_e)]))

        p_cal = {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)}
        for fname, t_s, t_e in stage1[h]["folds"]:
            if t_s < PRE_EVAL_START:
                continue
            cut = t_s - pd.Timedelta(minutes=h)
            te = (ts >= t_s) & (ts < t_e)
            cm_b = (ts >= PRE_WARM_START) & (ts < cut) & np.isfinite(y_b) & np.isfinite(z_unit["B"])
            cm_e = (ts >= PRE_WARM_START) & (ts < cut) & np.isfinite(y_e) & np.isfinite(z_unit["E"])
            lr = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
                np.concatenate([z_unit["B"][cm_b], z_unit["E"][cm_e]]).reshape(-1, 1),
                np.concatenate([y_b[cm_b], y_e[cm_e]]).astype(int),
            )
            for sk in ("B", "E"):
                p_cal[sk][te] = lr.predict_proba(np.nan_to_num(z_unit[sk][te]).reshape(-1, 1))[:, 1]

        ok_b = pt_mask & np.isfinite(y_b) & np.isfinite(p_cal["B"])
        ok_e = pt_mask & np.isfinite(y_e) & np.isfinite(p_cal["E"])
        print(f"  [{h:2d}m] BTC AUC={roc_auc_score(y_b[ok_b], p_cal['B'][ok_b]):.5f} | ETH AUC={roc_auc_score(y_e[ok_e], p_cal['E'][ok_e]):.5f}")

        for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": p_cal[sk][pt_mask],
                "entry_price": ep[pt_mask], "settle_price": sp[pt_mask], "valid_px": vp[pt_mask],
            })

    seed_all = np.column_stack(seed_confs_list).ravel()
    pt_ts = ts[pt_mask]

    print("\n=== CHAMPION V7.1 PRE-TEST: UNCONSTRAINED vs EXACT BINANCE 5-SLOT (cd=2m) ===")
    for label, kw in [
        ("Unconstrained (999 slots, cd=0m, target=100/d)", dict(max_open_orders=999, cooldown_min=0, adaptive_target_daily=100, adaptive_seed_scores=seed_all, adaptive_min_floor=0.590)),
        ("LIVE V7.1 EXACT (5 slots, cd=2m, target=100/d, floor=0.59)", dict(max_open_orders=5, cooldown_min=2, adaptive_target_daily=100, adaptive_seed_scores=seed_all, adaptive_min_floor=0.590)),
        ("LIVE V7.1 (5 slots, cd=2m, target=150/d -> ~100 real/d)", dict(max_open_orders=5, cooldown_min=2, adaptive_target_daily=150, adaptive_seed_scores=seed_all, adaptive_min_floor=0.560)),
        ("LIVE V7.1 (5 slots, cd=2m, target=200/d -> >=100 real/d)", dict(max_open_orders=5, cooldown_min=2, adaptive_target_daily=200, adaptive_seed_scores=seed_all, adaptive_min_floor=0.560)),
        ("LIVE V7.1 (5 slots, cd=2m, target=250/d)", dict(max_open_orders=5, cooldown_min=2, adaptive_target_daily=250, adaptive_seed_scores=seed_all, adaptive_min_floor=0.550)),
    ]:
        r = simulate_binance_5slot(streams, pt_ts, **kw)
        h_str = " ".join(f"{h}m:{d['share_pct']}%({d['wr_pct']}%)" for h, d in r["by_horizon"].items())
        print(
            f"  {label}\n"
            f"    -> real={r['orders_per_day']:6.2f}/d ({r['trades']:5d}) | WR={r['win_rate_pct']:5.2f}% (slip+2.8bp:{r['wr_slipped_pct']:5.2f}%) "
            f"| ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+8.1f}U | L%={r['long_pct']:4.1f}% (L:{r['long_wr']:.1f}% S:{r['short_wr']:.1f}%) "
            f"| rej_slot={r['rejected_slot']} rej_cd={r['rejected_cd']} occ={r['slot_util_mean']:.2f}/5 | {h_str}",
            flush=True,
        )
        if "LIVE V7.1 EXACT" in label or "target=200/d" in label:
            print("    Monthly:\n" + r["monthly"].to_string(index=False))


def main():
    t0 = time.time()
    print("Loading cached Parquet datasets (ONLY training/evaluating on Pre-Test < 2026-09-09)...", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")

    # 1. Run Automated Future-Tampering Zero-Leakage Unit Test on existing V7.1 features FIRST!
    print("\n=== GATE 3: AUTOMATED FUTURE-TAMPERING ZERO-LEAKAGE UNIT TEST (V7.1 LINEAR & GBDT) ===", flush=True)
    res_lin = run_future_tampering_test(
        lambda sym, b, e, fb, mp, ex, s1, v7: build_v6_linear_features(sym, b, e, fb, mp, ex, s1)[0],
        df_btc, df_eth, fund_btc, fund_eth, df_mp, df_ext, df_s1, n_anchors=4,
    )
    res_gbdt = run_future_tampering_test(
        lambda sym, b, e, fb, mp, ex, s1, v7: build_v6_spoof_free_gbdt_features(sym, b, e, fb, mp, ex, s1),
        df_btc, df_eth, fund_btc, fund_eth, df_mp, df_ext, df_s1, n_anchors=4,
    )
    print(f"  V7.1 Linear tampering test : passed={res_lin['passed']} max_diff={res_lin['max_diff']:.2e} leaking={res_lin['leaking_cols'][:10]}", flush=True)
    print(f"  V7.1 GBDT tampering test   : passed={res_gbdt['passed']} max_diff={res_gbdt['max_diff']:.2e} leaking={res_gbdt['leaking_cols'][:10]}", flush=True)
    assert res_lin["passed"] and res_gbdt["passed"], "FATAL: V7.1 Feature Leakage Detected!"

    # 2. Build features ONLY up to OOS_EVAL_START (physically truncate OOS blind test rows so zero peeking is possible!)
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p = df_btc.loc[pre_cut].copy()
    df_eth_p = df_eth.loc[pre_cut].copy()
    print(f"\nPhysically isolated Pre-Test slice: {len(df_btc_p):,} rows ({df_btc_p['timestamp_utc'].iloc[0]} -> {df_btc_p['timestamp_utc'].iloc[-1]})", flush=True)

    Xb_lin, mb, _, core_idx = build_v6_linear_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Xe_lin, me, _, _ = build_v6_linear_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    Xb_gbdt = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Xe_gbdt = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    Mb_mag = build_forward_magnitude_features(df_btc_p, mb["sig10"])
    Me_mag = build_forward_magnitude_features(df_eth_p, me["sig10"])
    print(f"Features built in {time.time()-t0:.1f}s: Lin={Xb_lin.shape}, GBDT={Xb_gbdt.shape}", flush=True)

    if V71_PRETEST_OOF.exists():
        with open(V71_PRETEST_OOF, "rb") as fp:
            stage1 = pickle.load(fp)
        print(f"Loaded cached Champion V7.1 Pre-Test OOF -> {V71_PRETEST_OOF}", flush=True)
    else:
        stage1 = {}
        for h in (10, 30, 60):
            stage1[h] = run_stage1_pretest_for_horizon(
                h, Xb_lin, Xe_lin, Xb_gbdt, Xe_gbdt, Mb_mag, Me_mag,
                df_btc_p, mb, df_eth_p, me, core_idx,
            )
        with open(V71_PRETEST_OOF, "wb") as fp:
            pickle.dump(stage1, fp)
        print(f"Saved Champion V7.1 Pre-Test OOF -> {V71_PRETEST_OOF}", flush=True)

    evaluate_champion_pretest(stage1, df_btc_p, mb, df_eth_p, me)
    print(f"\nTotal Champion Pre-Test run time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
