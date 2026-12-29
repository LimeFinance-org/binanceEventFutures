"""
Unified, Memory-Safe, Strictly-Purged Trainer & Exporter for V8.2 (Champion) & V8.3 (Challenger).

Supports:
  1. Walk-forward OOF generation for both V8.2 and V8.3 on any contiguous timeline (e.g., Tier-1 2025)
  2. Strictly frozen train->OOS bundle fitting (`2026-01..09 -> frozen 2026-10..12` &
     `2025-01..2026-09 -> frozen 2026-10..12`, zero rolling retrain during OOS!)
  3. Production `V83SuperEnsemble` bundle export (`live_v83_{10,30}m.pkl` + warm weekday `chall_adapt_v83.npy`)
     with 100% exact mirror-antisymmetry (`max |z(x)+z(T(x))| < 1e-8`, `P(UP|z=0) == 0.500000`).
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"<repo-root>")
for p in (PROJ_DIR, PROJ_DIR / "research_v8", PROJ_DIR / "research_v82", PROJ_DIR / "research_v83"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import PAYOUT_BY_HORIZON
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
from models_v83 import (
    MirrorDeadZoneExcessGBDT,
    MirrorDelayedDriftGBDT,
    MirrorMarginWeightedGBDT,
    MirrorSlipBarrierGBDT,
    compute_even_margin_weights,
)
from run_champion_pretest import VOL_MOD_ALPHA
from run_v83_pretest_oof import make_targets_v83
from sim_binance_exact import compute_schedule_masks
from v83_model_bundle import V83SuperEnsemble
from v8_model_bundle import V8SuperEnsemble

V8_HEAD_WEIGHTS = {
    10: {"bohn_full": 0.1031, "bohn_core": 0.1143, "bohn_pruned": 0.1066, "cb": 0.0760, "xgb": 0.0730, "lgb": 0.0779, "mlp": 0.1314, "film": 0.1358, "reg_ret": 0.1819},
    30: {"bohn_full": 0.1038, "bohn_core": 0.1869, "bohn_pruned": 0.0870, "cb": 0.1645, "xgb": 0.0816, "lgb": 0.0517, "mlp": 0.1012, "film": 0.0502, "reg_ret": 0.1731},
}


def fit_base_heads_on_window(
    *,
    is_v83: bool,
    horizon: int,
    head_keys: list[str],
    ts: pd.DatetimeIndex,
    train_start: pd.Timestamp,
    train_cut: pd.Timestamp,
    ref_ts: pd.Timestamp,
    Xb_l: np.ndarray, Xe_l: np.ndarray,
    lin_names: list[str], core_idx: list[int], pruned_idx: list[int],
    Xb_gk: np.ndarray, Xe_gk: np.ndarray,
    perm: np.ndarray, sign: np.ndarray,
    Mb_m: np.ndarray, Me_m: np.ndarray,
    sig_b: np.ndarray, sig_e: np.ndarray,
    tb: dict[str, np.ndarray], te_t: dict[str, np.ndarray],
    hl_lin: float = 55.0,
    hl_nl: float = 52.0,
    max_days_nl: int = 195,
    stride: int | None = None,
    n_trees: int = 400,
    border_count: int = 254,
    n_nn_seeds: int = 4,
    seed: int = 42,
    fit_nl: bool = True,
    prev_nl: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit requested base linear + nonlinear heads strictly on `[train_start, train_cut)`."""
    h = int(horizon)
    tr = (ts >= train_start) & (ts < train_cut)
    core_names = [lin_names[i] for i in core_idx]
    pruned_names = [lin_names[i] for i in pruned_idx]
    models: dict[str, Any] = {}

    if "bohn_full" in head_keys:
        bf = FourHeadBohningEnsemble(lin_names, horizon=h, half_life=hl_lin, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
        bf.fit(Xb_l[tr], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=ref_ts)
        models["bohn_full"] = bf
    if "bohn_core" in head_keys:
        bc = FourHeadBohningEnsemble(core_names, horizon=h, half_life=max(hl_lin - 3.0, 20.0), l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
        bc.fit(Xb_l[tr][:, core_idx], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr][:, core_idx], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=ref_ts)
        models["bohn_core"] = bc
    if "bohn_pruned" in head_keys and pruned_idx:
        bp = FourHeadBohningEnsemble(pruned_names, horizon=h, half_life=hl_lin, l2_main=30000.0, mirror_antisym=True, drop_raw_carry=True)
        bp.fit(Xb_l[tr][:, pruned_idx], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr][:, pruned_idx], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=ref_ts)
        models["bohn_pruned"] = bp
    if "bohn_delay" in head_keys:
        bd = FourHeadBohningEnsemble(core_names, horizon=h, half_life=hl_lin, l2_main=22000.0, mirror_antisym=True, drop_raw_carry=True)
        bd.fit(Xb_l[tr][:, core_idx], tb["y_del"][tr], tb["z_del"][tr], ts[tr], Xe_l[tr][:, core_idx], te_t["y_del"][tr], te_t["z_del"][tr], ts[tr], ref_ts=ref_ts)
        models["bohn_delay"] = bd

    mag = ForwardMagnitudeModel(horizon=h, l2=2000.0, half_life=90.0)
    mag.fit(Mb_m[tr], tb["lm"][tr], sig_b[tr], ts[tr], Me_m[tr], te_t["lm"][tr], sig_e[tr], ts[tr], ref_ts=ref_ts)
    models["mag_model"] = mag

    nl_req = [k for k in head_keys if not k.startswith("bohn_")]
    if not fit_nl and prev_nl is not None:
        for k in nl_req:
            if k in prev_nl:
                models[k] = prev_nl[k]
        return models

    min_tr = max(train_start, ref_ts - pd.Timedelta(days=max_days_nl))
    tr_gb = (ts >= min_tr) & (ts < train_cut) & np.isfinite(tb["y"])
    tr_ge = (ts >= min_tr) & (ts < train_cut) & np.isfinite(te_t["y"])
    if is_v83 and ("delay_gbdt" in nl_req):
        tr_gb &= np.isfinite(tb["y_del"])
        tr_ge &= np.isfinite(te_t["y_del"])

    wb = compute_time_decay_weights(ts[tr_gb], ref_ts, hl_nl)
    we = compute_time_decay_weights(ts[tr_ge], ref_ts, hl_nl)

    Xtr_g = np.vstack([
        np.column_stack([Xb_gk[tr_gb], np.zeros(int(tr_gb.sum()), dtype=np.float32)]),
        np.column_stack([Xe_gk[tr_ge], np.ones(int(tr_ge.sum()), dtype=np.float32)]),
    ])
    yp = np.concatenate([tb["y"][tr_gb], te_t["y"][tr_ge]]).astype(np.int32)
    zp = np.concatenate([tb["z"][tr_gb], te_t["z"][tr_ge]]).astype(np.float32)
    rb = np.concatenate([tb["ret_bps"][tr_gb], te_t["ret_bps"][tr_ge]]).astype(np.float32)
    yd = np.concatenate([tb["y_del"][tr_gb], te_t["y_del"][tr_ge]]).astype(np.int32) if "y_del" in tb else yp
    zd = np.concatenate([tb["z_del"][tr_gb], te_t["z_del"][tr_ge]]).astype(np.float32) if "z_del" in tb else zp
    wp = np.concatenate([wb, we]).astype(np.float32)

    if stride is None:
        n_rows = len(Xtr_g)
        stride = 2 if (h == 10 and n_rows < 550_000) else (3 if n_rows < 650_000 else (4 if n_rows < 950_000 else 6))
    eff_scale = 2.0 / float(stride)
    nn_stride = 2 if len(Xtr_g) < 550_000 else 4
    seed_pool = (seed + h, seed + 95 + h, seed + 229 + h, seed + 467 + h, seed + 733 + h)
    nn_seeds = seed_pool[:max(2, min(int(n_nn_seeds), len(seed_pool)))]
    h_mult = max(1, h // 10)
    t_depth = 5 if h == 10 else 4
    barrier_bp = 2.0 if h == 10 else 3.0
    dz_bp = 1.8 if h == 10 else 2.5
    s_cut = 2.0 if h == 10 else 3.0
    vb_all = np.concatenate([
        (sig_b[tr_gb] * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32),
        (sig_e[tr_ge] * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32),
    ])

    if "mlp" in nl_req:
        models["mlp"] = BaggedAntiSymMLP(perm, sign, seeds=nn_seeds, h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192).fit(
            Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride]
        )
    if "film" in nl_req:
        models["film"] = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.0e-2, epochs=9, batch_size=8192).fit(
            Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride]
        )
    if "film_margin" in nl_req:
        mw_nn = compute_even_margin_weights(rb[::nn_stride], s_cut=s_cut, s_width=1.5, floor=0.20)
        models["film_margin"] = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.5e-2, epochs=9, batch_size=8192).fit(
            Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride] * mw_nn
        )

    Xtr_s = Xtr_g[::stride]
    Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
    yp_s, zp_s, rb_s, yd_s, zd_s, wp_s = yp[::stride], zp[::stride], rb[::stride], yd[::stride], zd[::stride], wp[::stride]
    vb_s = vb_all[::stride]
    yp_2 = np.concatenate([yp_s, 1 - yp_s])
    zp_2 = np.concatenate([zp_s, -zp_s])
    wp_2 = np.concatenate([wp_s, wp_s])
    del Xtr_g, Xtr_s
    gc.collect()

    if "cb" in nl_req:
        models["cb"] = CatBoostClassifier(
            iterations=n_trees, depth=t_depth, learning_rate=0.035,
            l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=border_count, subsample=0.75,
            random_seed=seed + h, thread_count=8, verbose=0,
        ).fit(Xtr_2, yp_2, sample_weight=wp_2)
    if "xgb" in nl_req:
        models["xgb"] = xgb.XGBClassifier(
            n_estimators=n_trees, max_depth=t_depth, learning_rate=0.032,
            min_child_weight=max(300, int(2500 * h_mult * eff_scale)),
            subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0,
            reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist",
            n_jobs=8, random_state=seed + h, eval_metric="logloss",
        ).fit(Xtr_2, yp_2, sample_weight=wp_2)
    if "lgb" in nl_req:
        models["lgb"] = lgb.LGBMClassifier(
            n_estimators=n_trees, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15),
            learning_rate=0.032, min_child_samples=max(400, int(3500 * h_mult * eff_scale)),
            subsample=0.75, subsample_freq=1, colsample_bytree=0.50, reg_alpha=25.0,
            reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8,
            random_state=seed + h, verbose=-1,
        ).fit(Xtr_2, yp_2, sample_weight=wp_2)
    if "reg_ret" in nl_req:
        models["reg_ret"] = MirrorContinuousReturnGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=seed).fit(Xtr_2, zp_2, wp_2)
    if "barrier" in nl_req:
        models["barrier"] = MirrorSlipBarrierGBDT(perm, sign, horizon=h, barrier_bps=barrier_bp, eff_scale=eff_scale, n_trees=n_trees, border_count=border_count, seed=seed).fit(Xtr_2, rb_s, wp_s)
    if "deadzone_reg" in nl_req:
        models["deadzone_reg"] = MirrorDeadZoneExcessGBDT(perm, sign, horizon=h, deadzone_bps=dz_bp, eff_scale=eff_scale, n_trees=n_trees, border_count=border_count, seed=seed).fit(Xtr_2, rb_s, vb_s, wp_s)
    if "delay_gbdt" in nl_req:
        models["delay_gbdt"] = MirrorDelayedDriftGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=seed).fit(Xtr_2, yd_s, zd_s, wp_s)
    if "margin_gbdt" in nl_req:
        models["margin_gbdt"] = MirrorMarginWeightedGBDT(perm, sign, horizon=h, s_cut=s_cut, s_width=1.5, w_floor=0.20, eff_scale=eff_scale, seed=seed).fit(Xtr_2, yp_s, rb_s, wp_s)

    del Xtr_2
    gc.collect()
    return models


def predict_base_heads(
    models: dict[str, Any],
    head_keys: list[str],
    Xb_l: np.ndarray, Xe_l: np.ndarray,
    core_idx: list[int], pruned_idx: list[int],
    Xb_gk: np.ndarray, Xe_gk: np.ndarray,
    perm: np.ndarray, sign: np.ndarray,
    Mb_m: np.ndarray, Me_m: np.ndarray,
    sig_b: np.ndarray, sig_e: np.ndarray,
    horizon: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Predict all requested heads + vol_mult on a batch slice."""
    out: dict[str, dict[str, np.ndarray]] = {}
    if "bohn_full" in head_keys:
        out["bohn_full"] = {"B": models["bohn_full"].predict_logits(Xb_l, "BTCUSDT"), "E": models["bohn_full"].predict_logits(Xe_l, "ETHUSDT")}
    if "bohn_core" in head_keys:
        out["bohn_core"] = {"B": models["bohn_core"].predict_logits(Xb_l[:, core_idx], "BTCUSDT"), "E": models["bohn_core"].predict_logits(Xe_l[:, core_idx], "ETHUSDT")}
    if "bohn_pruned" in head_keys and pruned_idx:
        out["bohn_pruned"] = {"B": models["bohn_pruned"].predict_logits(Xb_l[:, pruned_idx], "BTCUSDT"), "E": models["bohn_pruned"].predict_logits(Xe_l[:, pruned_idx], "ETHUSDT")}
    if "bohn_delay" in head_keys:
        out["bohn_delay"] = {"B": models["bohn_delay"].predict_logits(Xb_l[:, core_idx], "BTCUSDT"), "E": models["bohn_delay"].predict_logits(Xe_l[:, core_idx], "ETHUSDT")}

    v_alpha = VOL_MOD_ALPHA.get(horizon, 0.0)
    out["vol_mult"] = {
        "B": models["mag_model"].vol_multiplier(Mb_m, sig_b, "BTCUSDT", alpha=v_alpha),
        "E": models["mag_model"].vol_multiplier(Me_m, sig_e, "ETHUSDT", alpha=v_alpha),
    }

    Xte_b = np.column_stack([Xb_gk, np.zeros(len(Xb_gk), dtype=np.float32)])
    Xte_e = np.column_stack([Xe_gk, np.ones(len(Xe_gk), dtype=np.float32)])
    Xte_bm, Xte_em = apply_mirror(Xte_b, perm, sign), apply_mirror(Xte_e, perm, sign)

    if "cb" in head_keys:
        out["cb"] = {
            "B": 0.5 * (_logit_clip(models["cb"].predict_proba(Xte_b)[:, 1]) - _logit_clip(models["cb"].predict_proba(Xte_bm)[:, 1])),
            "E": 0.5 * (_logit_clip(models["cb"].predict_proba(Xte_e)[:, 1]) - _logit_clip(models["cb"].predict_proba(Xte_em)[:, 1])),
        }
    if "xgb" in head_keys:
        out["xgb"] = {
            "B": 0.5 * (_logit_clip(models["xgb"].get_booster().inplace_predict(Xte_b)) - _logit_clip(models["xgb"].get_booster().inplace_predict(Xte_bm))),
            "E": 0.5 * (_logit_clip(models["xgb"].get_booster().inplace_predict(Xte_e)) - _logit_clip(models["xgb"].get_booster().inplace_predict(Xte_em))),
        }
    if "lgb" in head_keys:
        out["lgb"] = {
            "B": 0.5 * (_logit_clip(models["lgb"].booster_.predict(Xte_b)) - _logit_clip(models["lgb"].booster_.predict(Xte_bm))),
            "E": 0.5 * (_logit_clip(models["lgb"].booster_.predict(Xte_e)) - _logit_clip(models["lgb"].booster_.predict(Xte_em))),
        }
    for k in ("mlp", "film", "film_margin", "reg_ret", "barrier", "deadzone_reg", "delay_gbdt", "margin_gbdt"):
        if k in head_keys:
            out[k] = {"B": models[k].predict_logits(Xte_b), "E": models[k].predict_logits(Xte_e)}
    return out


def fit_frozen_calibrated_ensemble(
    *,
    is_v83: bool,
    spec: dict[str, Any],
    ts: pd.DatetimeIndex,
    train_start: pd.Timestamp,
    cal_oof_start: pd.Timestamp,
    train_end_excl: pd.Timestamp,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    Xb_l: np.ndarray, Xe_l: np.ndarray,
    lin_names: list[str], core_idx: list[int], pruned_idx_by_h: dict[int, list[int]],
    Xb_g_df: pd.DataFrame, Xe_g_df: pd.DataFrame,
    kept_g_by_h: dict[int, list[str]],
    Mb_m: np.ndarray, Me_m: np.ndarray,
    sig_b: np.ndarray, sig_e: np.ndarray,
    targets_by_h: dict[int, dict[str, dict[str, np.ndarray]]],
    even_ctx: dict[str, dict[str, np.ndarray]],
    purge_min: int = 65,
    export_bundles: bool = False,
    precomputed_base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Strictly FROZEN train -> OOS pipeline (`[train_start, train_end_excl - purge_min]` -> `[eval_start, eval_end]`):
      1. Builds strictly out-of-fold calibration predictions on `[cal_oof_start, train_end_excl)`
         using 2 causal time splits (`train < split_start - purge_min`) so `head_stds`, `z_scale_std`,
         and meta-labeler weights are NEVER overfitted in-sample!
      2. Fits final FROZEN base heads ONCE on `[train_start, train_end_excl - purge_min]`.
      3. Evaluates forward on `[eval_start - 7d (seed), eval_end]` with 100% FROZEN weights, scalers,
         and meta-labeler (zero retraining or lookahead during OOS!).
    """
    t0 = time.time()
    head_weights = {int(k): v for k, v in spec["head_weights"].items()}
    ens_kw = spec["ens_kw"]
    per_sym = bool(ens_kw.get("per_symbol_std", is_v83))
    center_win = int(ens_kw.get("center_win", 43200))
    collin_free = bool(ens_kw.get("collinearity_free_meta", is_v83))
    wkd_only = bool(ens_kw.get("weekday_only_meta", is_v83))
    slip_bp = float(ens_kw.get("slip_train_bp", 1.5))
    meta_C = float(ens_kw.get("meta_C", 0.02))
    lin_nl_lam = float(ens_kw.get("lin_nl_lam", 0.08))
    xh_w = {10: float(ens_kw.get("xh_weight_10", 0.14)), 30: float(ens_kw.get("xh_weight_30", 0.15))}
    extra_meta = tuple(ens_kw.get("extra_meta_cols", ()))
    slip_mode = str(ens_kw.get("meta_slip_mode", "log_sig"))
    meta_nl_w = float(ens_kw.get("meta_nl_weight", 0.0))
    meta_logit_match = bool(ens_kw.get("meta_logit_match", True))
    alpha = float(spec["alpha"])
    veto = float(spec["veto"])
    hl_lin = float(spec.get("hl_lin", 55.0))
    hl_nl = float(spec.get("hl_nl", 52.0))
    max_days_nl = int(spec.get("max_days_nl", 195))

    # Build 2 calibration OOF splits inside [cal_oof_start, train_end_excl)
    mid_cal = cal_oof_start + (train_end_excl - cal_oof_start) / 2
    cal_splits = [(cal_oof_start, mid_cal), (mid_cal, train_end_excl)]
    cal_mask = (ts >= cal_oof_start) & (ts < train_end_excl)
    cal_idx = np.flatnonzero(cal_mask)
    ts_cal = ts[cal_mask]

    seed_start = eval_start - pd.Timedelta(days=10)
    pred_mask = (ts >= seed_start) & (ts <= eval_end)
    pred_idx = np.flatnonzero(pred_mask)
    ts_pred = ts[pred_mask]
    eval_sub = (ts_pred >= eval_start) & (ts_pred <= eval_end)
    seed_sub = (ts_pred >= eval_start - pd.Timedelta(days=7)) & (ts_pred < eval_start)

    sess_cal, _, _ = compute_schedule_masks(ts_cal, [10, 30])
    sess_pred, _, _ = compute_schedule_masks(ts_pred, [10, 30])

    cal_oof = {10: {}, 30: {}}
    pred_raw = {10: {}, 30: {}}
    final_models = {}
    perms_by_h, signs_by_h = {}, {}

    if precomputed_base is not None:
        cal_oof = precomputed_base["cal_oof"]
        pred_raw = precomputed_base["pred_raw"]
        final_models = precomputed_base["final_models"]
        perms_by_h = precomputed_base["perms_by_h"]
        signs_by_h = precomputed_base["signs_by_h"]
    else:
        for h in (10, 30):
            h_keys = [k for k, v in head_weights[h].items() if v > 0.0]
            kept_g = kept_g_by_h[h]
            Xb_gk = Xb_g_df[kept_g].values.astype(np.float32, copy=False)
            Xe_gk = Xe_g_df[kept_g].values.astype(np.float32, copy=False)
            perm, sign = build_gbdt_symmetry_spec(kept_g + ["is_eth"])
            perms_by_h[h], signs_by_h[h] = perm, sign
            tb, te_t = targets_by_h[h]["B"], targets_by_h[h]["E"]

            oo_c = {k: {"B": np.full(len(cal_idx), np.nan, dtype=np.float32), "E": np.full(len(cal_idx), np.nan, dtype=np.float32)} for k in h_keys + ["vol_mult"]}
            for sp_s, sp_e in cal_splits:
                m_sp = (ts >= sp_s) & (ts < sp_e)
                sub_in_cal = (ts_cal >= sp_s) & (ts_cal < sp_e)
                cut = sp_s - pd.Timedelta(minutes=max(h, purge_min))
                mdls_sp = fit_base_heads_on_window(
                    is_v83=is_v83, horizon=h, head_keys=h_keys,
                    ts=ts, train_start=train_start, train_cut=cut, ref_ts=sp_s,
                    Xb_l=Xb_l, Xe_l=Xe_l, lin_names=lin_names, core_idx=core_idx, pruned_idx=pruned_idx_by_h[h],
                    Xb_gk=Xb_gk, Xe_gk=Xe_gk, perm=perm, sign=sign,
                    Mb_m=Mb_m, Me_m=Me_m, sig_b=sig_b, sig_e=sig_e, tb=tb, te_t=te_t,
                    hl_lin=hl_lin, hl_nl=hl_nl, max_days_nl=max_days_nl,
                )
                pr_sp = predict_base_heads(
                    mdls_sp, h_keys, Xb_l[m_sp], Xe_l[m_sp], core_idx, pruned_idx_by_h[h],
                    Xb_gk[m_sp], Xe_gk[m_sp], perm, sign, Mb_m[m_sp], Me_m[m_sp], sig_b[m_sp], sig_e[m_sp], h,
                )
                for k in oo_c:
                    oo_c[k]["B"][sub_in_cal] = pr_sp[k]["B"]
                    oo_c[k]["E"][sub_in_cal] = pr_sp[k]["E"]
                del mdls_sp
                gc.collect()
            cal_oof[h] = oo_c

            # Final FROZEN base models trained strictly on `[train_start, train_end_excl - purge_min)`!
            cut_fin = train_end_excl - pd.Timedelta(minutes=max(h, purge_min))
            mdls_fin = fit_base_heads_on_window(
                is_v83=is_v83, horizon=h, head_keys=h_keys,
                ts=ts, train_start=train_start, train_cut=cut_fin, ref_ts=train_end_excl,
                Xb_l=Xb_l, Xe_l=Xe_l, lin_names=lin_names, core_idx=core_idx, pruned_idx=pruned_idx_by_h[h],
                Xb_gk=Xb_gk, Xe_gk=Xe_gk, perm=perm, sign=sign,
                Mb_m=Mb_m, Me_m=Me_m, sig_b=sig_b, sig_e=sig_e, tb=tb, te_t=te_t,
                hl_lin=hl_lin, hl_nl=hl_nl, max_days_nl=max_days_nl,
            )
            final_models[h] = mdls_fin
            if len(pred_idx) > 0:
                pred_raw[h] = predict_base_heads(
                    mdls_fin, h_keys, Xb_l[pred_mask], Xe_l[pred_mask], core_idx, pruned_idx_by_h[h],
                    Xb_gk[pred_mask], Xe_gk[pred_mask], perm, sign, Mb_m[pred_mask], Me_m[pred_mask], sig_b[pred_mask], sig_e[pred_mask], h,
                )
            print(f"  [Frozen {'V8.3' if is_v83 else 'V8.2'} {h}m] cal+final fit done ({time.time()-t0:.1f}s)", flush=True)

    # Compute strictly frozen causal scales from `cal_oof` ONLY!
    head_stds = {10: {"B": {}, "E": {}}, 30: {"B": {}, "E": {}}}
    z_lin_cal, z_nl_cal, z_dual_cal, sh_cal = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
    z_lin_pr, z_nl_pr, z_dual_pr, sh_pr = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}

    for h in (10, 30):
        hw = {k: v for k, v in head_weights[h].items() if v > 0.0}
        lin_k = [k for k in hw if k.startswith("bohn_")]
        nl_k = [k for k in hw if not k.startswith("bohn_")]
        wl_s = max(sum(hw[k] for k in lin_k), 1e-9)
        wn_s = max(sum(hw[k] for k in nl_k), 1e-9)
        lin_sh = sum(hw[k] for k in lin_k) / max(sum(hw.values()), 1e-9)

        for k in hw:
            if per_sym:
                for sk in ("B", "E"):
                    head_stds[h][sk][k] = max(float(np.nanstd(cal_oof[h][k][sk].astype(np.float64))), 1e-6)
            else:
                sd = max(float(np.nanstd(np.concatenate([cal_oof[h][k]["B"], cal_oof[h][k]["E"]]).astype(np.float64))), 1e-6)
                head_stds[h]["B"][k] = sd
                head_stds[h]["E"][k] = sd

        for sk in ("B", "E"):
            sh_c = {k: cal_oof[h][k][sk].astype(np.float64) / head_stds[h][sk][k] for k in hw}
            zl_c = sum((hw[k] / wl_s) * sh_c[k] for k in lin_k)
            zn_c = sum((hw[k] / wn_s) * sh_c[k] for k in nl_k)
            z_lin_cal[h][sk], z_nl_cal[h][sk], z_dual_cal[h][sk], sh_cal[h][sk] = zl_c, zn_c, lin_sh * zl_c + (1.0 - lin_sh) * zn_c, sh_c

            if len(pred_idx) > 0:
                sh_p = {k: pred_raw[h][k][sk].astype(np.float64) / head_stds[h][sk][k] for k in hw}
                zl_p = sum((hw[k] / wl_s) * sh_p[k] for k in lin_k)
                zn_p = sum((hw[k] / wn_s) * sh_p[k] for k in nl_k)
                z_lin_pr[h][sk], z_nl_pr[h][sk], z_dual_pr[h][sk], sh_pr[h][sk] = zl_p, zn_p, lin_sh * zl_p + (1.0 - lin_sh) * zn_p, sh_p

    # Epistemic gap, xh fusion, causal centering, z_scale_std
    sd_l_map, sd_n_map, sd_d_map, sd_z_map = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
    z_u_cal, z_dn_cal, gap_cal = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
    z_u_pr, z_dn_pr, gap_pr = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
    z_center_init = {10: {}, 30: {}}

    for h in (10, 30):
        other_h = 30 if h == 10 else 10
        for sk in ("B", "E"):
            if per_sym:
                sd_l = max(float(np.nanstd(z_lin_cal[h][sk])), 1e-6)
                sd_n = max(float(np.nanstd(z_nl_cal[h][sk])), 1e-6)
                sd_d = max(float(np.nanstd(z_dual_cal[h][sk])), 1e-6)
            else:
                sd_l = max(float(np.nanstd(np.concatenate([z_lin_cal[h]["B"], z_lin_cal[h]["E"]]))), 1e-6)
                sd_n = max(float(np.nanstd(np.concatenate([z_nl_cal[h]["B"], z_nl_cal[h]["E"]]))), 1e-6)
                sd_d = max(float(np.nanstd(np.concatenate([z_dual_cal[h]["B"], z_dual_cal[h]["E"]]))), 1e-6)
            sd_l_map[h][sk], sd_n_map[h][sk], sd_d_map[h][sk] = sd_l, sd_n, sd_d

            gp_c = np.abs(z_lin_cal[h][sk] / sd_l - z_nl_cal[h][sk] / sd_n)
            vm_c = np.nan_to_num(cal_oof[h]["vol_mult"][sk].astype(np.float64), nan=1.0)
            zf_c = (z_dual_cal[h][sk] + xh_w[h] * np.nan_to_num(z_dual_cal[other_h][sk], nan=0.0)) * (1.0 / (1.0 + lin_nl_lam * np.nan_to_num(gp_c, nan=0.0))) * vm_c
            if center_win > 0:
                s_c = pd.Series(zf_c)
                mu_c = s_c.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0).values
                zf_c_ctr = zf_c - mu_c
                z_center_init[h][sk] = float(np.nanmean(zf_c[-min(len(zf_c), center_win):]))
            else:
                zf_c_ctr = zf_c
                z_center_init[h][sk] = 0.0
            gap_cal[h][sk] = gp_c
            z_u_cal[h][sk] = zf_c_ctr
            z_dn_cal[h][sk] = z_dual_cal[h][sk] / sd_d

            if len(pred_idx) > 0:
                gp_p = np.abs(z_lin_pr[h][sk] / sd_l - z_nl_pr[h][sk] / sd_n)
                vm_p = np.nan_to_num(pred_raw[h]["vol_mult"][sk].astype(np.float64), nan=1.0)
                zf_p = (z_dual_pr[h][sk] + xh_w[h] * np.nan_to_num(z_dual_pr[other_h][sk], nan=0.0)) * (1.0 / (1.0 + lin_nl_lam * np.nan_to_num(gp_p, nan=0.0))) * vm_p
                if center_win > 0:
                    # Causal bridge from end of cal_oof -> pred!
                    tail_cal = zf_c[-min(len(zf_c), center_win):]
                    comb = pd.Series(np.concatenate([tail_cal, zf_p]))
                    mu_p = comb.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0).values[len(tail_cal):]
                    zf_p_ctr = zf_p - mu_p
                else:
                    zf_p_ctr = zf_p
                gap_pr[h][sk] = gp_p
                z_u_pr[h][sk] = zf_p_ctr
                z_dn_pr[h][sk] = z_dual_pr[h][sk] / sd_d

        if per_sym:
            for sk in ("B", "E"):
                sd_z = max(float(np.nanstd(z_u_cal[h][sk])), 1e-6)
                sd_z_map[h][sk] = sd_z
                z_u_cal[h][sk] = z_u_cal[h][sk] / sd_z
                if len(pred_idx) > 0:
                    z_u_pr[h][sk] = z_u_pr[h][sk] / sd_z
        else:
            sd_z = max(float(np.nanstd(np.concatenate([z_u_cal[h]["B"], z_u_cal[h]["E"]]))), 1e-6)
            for sk in ("B", "E"):
                sd_z_map[h][sk] = sd_z
                z_u_cal[h][sk] = z_u_cal[h][sk] / sd_z
                if len(pred_idx) > 0:
                    z_u_pr[h][sk] = z_u_pr[h][sk] / sd_z

    # Fit FROZEN meta-labelers & Platt calibrators strictly on `cal_oof`!
    meta_pe_fit, meta_sl_fit, platt_fit = {}, {}, {}
    meta_pe_nl_fit, meta_sl_nl_fit = {}, {}
    streams = []
    seeds_all = []
    seeds_by_h: dict[int, list[np.ndarray]] = {10: [], 30: []}

    for h in (10, 30):
        other_h = 30 if h == 10 else 10

        def _build_meta_mats(zu_d, sh_d, gp_d, zdn_d, row_mask):
            m_pe, m_sl = {}, {}
            for sk in ("B", "E"):
                osk = "E" if sk == "B" else "B"
                zu = np.nan_to_num(zu_d[h][sk], nan=0.0)
                sgn = np.where(zu >= 0.0, 1.0, -1.0)
                abs_zu = np.abs(zu)
                fmat = np.column_stack([np.nan_to_num(v, nan=0.0) for v in sh_d[h][sk].values()])
                fam_cv = np.clip(np.std(fmat, axis=1) / (np.abs(np.mean(fmat, axis=1)) + 0.30), 0.0, 5.0)
                fam_ag = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
                eg = np.clip(np.nan_to_num(gp_d[h][sk], nan=0.0), 0.0, 5.0)
                xh10 = np.clip(sgn * np.nan_to_num(zdn_d[10][sk], nan=0.0), -5.0, 5.0)
                xh30 = np.clip(sgn * np.nan_to_num(zdn_d[30][sk], nan=0.0), -5.0, 5.0)
                xh_o = np.clip(sgn * np.nan_to_num(zdn_d[other_h][sk], nan=0.0), -5.0, 5.0)
                xas = np.clip(sgn * np.nan_to_num(zdn_d[h][osk], nan=0.0), -5.0, 5.0)
                sp_c = np.clip(np.nan_to_num(even_ctx[sk]["spoof"][row_mask].astype(np.float64), nan=0.0), 0.0, 4.0)
                is_eth_v = np.full(len(zu), 1.0 if sk == "E" else 0.0, dtype=np.float64)

                if collin_free:
                    pe_c = [abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag, eg, xh_o, xas, sp_c, is_eth_v]
                else:
                    pe_c = [abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag, eg, xh10, xh30, xas, sp_c]
                c_iv = np.clip(np.nan_to_num(even_ctx[sk]["iv_rv"][row_mask].astype(np.float64), nan=0.0), -2.0, 2.5)
                c_ls = np.clip(np.nan_to_num(even_ctx[sk]["log_sig10"][row_mask].astype(np.float64), nan=-7.0), -10.0, -3.0)
                sig_bp = np.clip(np.exp(c_ls) * 10000.0 * np.sqrt(h / 10.0), 2.0, 250.0)
                inv_sig = np.clip(10.0 / sig_bp, 0.0, 4.0)
                exp_bp = np.clip(abs_zu * sig_bp / 20.0, 0.0, 10.0)
                log_exp = np.log1p(np.maximum(abs_zu * sig_bp / 10.0, 0.0))
                if slip_mode == "bach_only":
                    sl_c = list(pe_c) + [c_iv, inv_sig, exp_bp]
                elif slip_mode == "log_exp":
                    sl_c = list(pe_c) + [c_iv, inv_sig, log_exp]
                else:
                    sl_c = list(pe_c) + [c_iv, c_ls]
                for ec in extra_meta:
                    if ec in even_ctx[sk]:
                        sl_c.append(np.clip(np.nan_to_num(even_ctx[sk][ec][row_mask].astype(np.float64), nan=0.0), 0.0, 2.5))
                m_pe[sk] = np.column_stack(pe_c)
                m_sl[sk] = np.column_stack(sl_c)
            return m_pe, m_sl

        Mpe_c, Msl_c = _build_meta_mats(z_u_cal, sh_cal, gap_cal, z_dn_cal, cal_mask)

        def _wlab(ep, sp, zu_arr, sl):
            is_l = zu_arr >= 0.0
            ep_s = np.where(is_l, ep * (1.0 + sl / 10000.0), ep * (1.0 - sl / 10000.0))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu_arr), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        ep_bc, sp_bc = targets_by_h[h]["B"]["ep"][cal_mask], targets_by_h[h]["B"]["sp"][cal_mask]
        ep_ec, sp_ec = targets_by_h[h]["E"]["ep"][cal_mask], targets_by_h[h]["E"]["sp"][cal_mask]
        w0_b, w0_e = _wlab(ep_bc, sp_bc, z_u_cal[h]["B"], 0.0), _wlab(ep_ec, sp_ec, z_u_cal[h]["E"], 0.0)
        ws_b, ws_e = _wlab(ep_bc, sp_bc, z_u_cal[h]["B"], slip_bp), _wlab(ep_ec, sp_ec, z_u_cal[h]["E"], slip_bp)

        # Strictly purge last `purge_min` minutes of calibration window so targets never cross `train_end_excl`!
        cal_cut = train_end_excl - pd.Timedelta(minutes=max(h, purge_min))
        cb = (ts_cal < cal_cut) & np.isfinite(w0_b) & np.isfinite(z_u_cal[h]["B"])
        ce = (ts_cal < cal_cut) & np.isfinite(w0_e) & np.isfinite(z_u_cal[h]["E"])
        if wkd_only:
            cb &= sess_cal
            ce &= sess_cal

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
            if meta_nl_w > 0.0:
                mono = [1, 1, -1, 1, -1] + [0] * (X.shape[1] - 5)
                if is_slip and slip_mode == "log_sig" and X.shape[1] >= 11:
                    mono[10] = 1
                elif is_slip and slip_mode in ("bach_only", "log_exp") and X.shape[1] >= 12:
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

        def _pred_m(clf, mu, sd, gm_pack, Xte):
            p_lr = clf.predict_proba(np.clip((Xte - mu) / sd, -5.0, 5.0))[:, 1]
            if gm_pack is None or meta_nl_w <= 0.0:
                return np.clip(p_lr, 0.50, 0.98)
            if isinstance(gm_pack, tuple):
                gm, g_mu, g_sd, l_mu, l_sd = gm_pack
                ll = _lgt(p_lr)
                lg_m = ((_lgt(gm.booster_.predict(Xte)) - g_mu) / g_sd) * l_sd + l_mu
                return np.clip(_sig((1.0 - meta_nl_w) * ll + meta_nl_w * lg_m), 0.50, 0.98)
            return np.clip((1.0 - meta_nl_w) * p_lr + meta_nl_w * gm_pack.booster_.predict(Xte), 0.50, 0.98)

        c0, m0, s0, g0 = _flr(Mpe_c, w0_b, w0_e, is_slip=False)
        c1, m1, s1, g1 = _flr(Msl_c, ws_b, ws_e, is_slip=True)
        meta_pe_fit[h] = (c0, m0, s0)
        meta_sl_fit[h] = (c1, m1, s1)
        meta_pe_nl_fit[h] = g0
        meta_sl_nl_fit[h] = g1
        z_pl = np.concatenate([z_u_cal[h]["B"][cb], z_u_cal[h]["E"][ce]])
        y_pl = np.concatenate([targets_by_h[h]["B"]["y"][cal_mask][cb], targets_by_h[h]["E"]["y"][cal_mask][ce]]).astype(int)
        platt_fit[h] = LogisticRegression(C=1.0, fit_intercept=False).fit(z_pl[:, None], y_pl)

        if len(pred_idx) > 0:
            Mpe_p, Msl_p = _build_meta_mats(z_u_pr, sh_pr, gap_pr, z_dn_pr, pred_mask)
            for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
                pw0 = _pred_m(c0, m0, s0, g0, Mpe_p[sk])
                pw1 = _pred_m(c1, m1, s1, g1, Msl_p[sk])
                pw = (1.0 - alpha) * pw0 + alpha * pw1
                zu_p = z_u_pr[h][sk]
                prob = np.where(zu_p > 0.0, pw, np.where(zu_p < 0.0, 1.0 - pw, 0.5))

                sd_pw = pw[seed_sub & sess_pred][-2880:]
                seeds_all.append(sd_pw)
                seeds_by_h[h].append(sd_pw)

                prob_e = prob[eval_sub]
                sgn_e = np.where(prob_e >= 0.5, 1.0, -1.0)
                sh_e = np.nan_to_num(even_ctx[sk]["shadow"][pred_mask][eval_sub], nan=0.0)
                streams.append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": prob_e,
                    "entry_price": targets_by_h[h][sk]["ep"][pred_mask][eval_sub],
                    "settle_price": targets_by_h[h][sk]["sp"][pred_mask][eval_sub],
                    "valid_px": targets_by_h[h][sk]["vp"][pred_mask][eval_sub],
                    "allow_mask": (sgn_e * sh_e) >= veto,
                })

    bundles = {}
    if export_bundles and is_v83:
        for h in (10, 30):
            hw = {k: float(v) for k, v in head_weights[h].items() if v > 0.0}
            h_stds_sym = {
                "BTCUSDT": dict(head_stds[h]["B"]),
                "ETHUSDT": dict(head_stds[h]["E"]),
            }
            b = V83SuperEnsemble(
                horizon=h,
                lin_feature_names=lin_names,
                core_col_indices=list(core_idx),
                pruned_col_indices=list(pruned_idx_by_h[h]),
                gbdt_feature_names=list(kept_g_by_h[h]),
                gbdt_perm=perms_by_h[h],
                gbdt_sign=signs_by_h[h],
                head_weights=hw,
                head_stds_by_sym=h_stds_sym,
                lin_nl_lam=lin_nl_lam,
                vol_mod_alpha=VOL_MOD_ALPHA.get(h, 0.0),
                xh_cross_weight=xh_w[h],
            )
            fm = final_models[h]
            b.bohn_full = fm.get("bohn_full")
            b.bohn_core = fm.get("bohn_core")
            b.bohn_pruned = fm.get("bohn_pruned")
            b.bohn_delay = fm.get("bohn_delay")
            b.cb_cls = fm.get("cb")
            b.xgb_cls = fm.get("xgb")
            b.lgb_cls = fm.get("lgb")
            b.mlp_cls = fm.get("mlp")
            b.film_cls = fm.get("film")
            b.film_margin = fm.get("film_margin")
            b.reg_ret = fm.get("reg_ret")
            b.barrier_gbdt = fm.get("barrier")
            b.deadzone_reg = fm.get("deadzone_reg")
            b.delay_gbdt = fm.get("delay_gbdt")
            b.margin_gbdt = fm.get("margin_gbdt")
            b.mag_model = fm.get("mag_model")
            b.z_lin_std_by_sym = {"BTCUSDT": sd_l_map[h]["B"], "ETHUSDT": sd_l_map[h]["E"]}
            b.z_nl_std_by_sym = {"BTCUSDT": sd_n_map[h]["B"], "ETHUSDT": sd_n_map[h]["E"]}
            b.z_dual_std_by_sym = {"BTCUSDT": sd_d_map[h]["B"], "ETHUSDT": sd_d_map[h]["E"]}
            b.z_scale_std_by_sym = {"BTCUSDT": sd_z_map[h]["B"], "ETHUSDT": sd_z_map[h]["E"]}
            b.z_dual_std = 0.5 * (sd_d_map[h]["B"] + sd_d_map[h]["E"])
            b.z_scale_std = 0.5 * (sd_z_map[h]["B"] + sd_z_map[h]["E"])
            b.calibrator = platt_fit[h]
            b.meta_mode = "meta_v83_blend"
            b.collinearity_free_meta = collin_free
            b.meta_slip_mode = slip_mode
            b.meta_pure_epi = meta_pe_fit[h]
            b.meta_slip = meta_sl_fit[h]
            b.meta_pure_epi_nl = meta_pe_nl_fit[h]
            b.meta_slip_nl = meta_sl_nl_fit[h]
            b.meta_nl_weight = meta_nl_w
            b.meta_logit_match = meta_logit_match
            b.meta_blend_alpha = alpha
            b.use_causal_z_center = center_win > 0
            b.z_center_win = center_win
            b.z_center_init_by_sym = {"BTCUSDT": z_center_init[h]["B"], "ETHUSDT": z_center_init[h]["E"]}
            bundles[h] = b

    per_h_seed = isinstance(spec["sim_kw"].get("adaptive_target_daily"), dict)
    seeds_out = {h: np.concatenate(v) for h, v in seeds_by_h.items()} if (per_h_seed and len(pred_idx) > 0) else (np.concatenate(seeds_all) if seeds_all else np.array([]))
    return {
        "ts_eval": ts_pred[eval_sub] if len(pred_idx) > 0 else pd.DatetimeIndex([]),
        "streams": streams,
        "seeds": seeds_out,
        "bundles": bundles,
        "base_cache": {
            "cal_oof": cal_oof,
            "pred_raw": pred_raw,
            "final_models": final_models,
            "perms_by_h": perms_by_h,
            "signs_by_h": signs_by_h,
        },
    }
