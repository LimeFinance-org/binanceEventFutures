"""
V8.3 Round 2 — Full-Precision Anti-Slippage Families (9A-Full + 9C DeadZone) & Phase 3C (2025-01..07 Depth).

Builds on Round 1's strict Pre-Test ablations:
  - Keeps Bohning Linear clean on V8 features (Round 1 B2 falsified adding 14 noisy cols to Linear: -1.03%).
  - Drops falsified heads (`bohn_delay`, `delay_gbdt` on 10m, `margin_gbdt`, `film_margin`).
  - Upgrades winning `MirrorSlipBarrierGBDT` (9A) & adds orthogonal `MirrorDeadZoneExcessGBDT` (9C)
    at FULL precision (`stride=2/3`, `450 trees`, `border_count=254`, matching V8's training fidelity!).
  - Upgrades `features_v83.py` GBDT heads (`cb`, `xgb`, `lgb`, `reg_ret`, `barrier`, `deadzone`)
    to FULL precision (`stride=2/3`, `450 trees`, `border_count=254`).
  - With `--with-2025-pre`, tests Phase 3C (`2025-01-01 .. 2025-07-31` strictly < Tier-1 2025-08-01)
    using disjoint contiguous block extraction (ZERO cross-gap rolling or `shift(-h)` bleed!).
"""

from __future__ import annotations

import argparse
import gc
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

PROJ_DIR = Path(r"<repo-root>")
for p in (PROJ_DIR, PROJ_DIR / "research_v8", PROJ_DIR / "research_v83"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_harness import (
    PRE_WARM_START,
    make_full_walk_forward_folds,
)
from features_v8 import (
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from features_v83 import build_v83_gbdt_features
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
from models_v83 import MirrorDeadZoneExcessGBDT, MirrorSlipBarrierGBDT
from run_champion_pretest import VOL_MOD_ALPHA
from run_v83_pretest_oof import (
    V83_FEAT_SEL_PATH,
    load_strict_2025_pre_block,
    load_strict_2026_pretest_block,
    make_targets_v83,
)
from run_v8_pretest import V8_FEAT_SEL_JSON

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
OUT_FULLPREC = V83_CACHE / "v83_round2_fullprec_oof.pkl"
OUT_2025DEPTH = V83_CACHE / "v83_round2_2025depth_oof.pkl"


def run_fullprec_2026():
    """Full-precision (stride=2/3, 450 trees, border_count=254) Barrier + DeadZone + V8.3 GBDTs on Pre-Test."""
    if OUT_FULLPREC.exists():
        print(f"[R2-FullPrec] Cached: {OUT_FULLPREC}", flush=True)
        return
    t0 = time.time()
    print("=== [Round 2A] Full-Precision (stride=2/3, 450 trees) Barrier + DeadZone + V8.3 GBDTs ===", flush=True)
    df_b, df_e, fb, fe, mp, ext, s1, v7 = load_strict_2026_pretest_block()
    ts = pd.DatetimeIndex(df_b["timestamp_utc"])
    save_m = ts >= PRE_WARM_START
    ts_save = ts[save_m]
    n_save = int(save_m.sum())

    # Need meta['sig10'] for targets & vol_bps
    _, mb, _, _ = build_v8_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    _, me, _, _ = build_v8_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xb_g8 = build_v8_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_g8 = build_v8_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xb_g83 = build_v83_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_g83 = build_v83_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)

    v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    v83_sel = json.loads(V83_FEAT_SEL_PATH.read_text(encoding="utf-8"))
    sig10_b = mb["sig10"].values.astype(np.float64)
    sig10_e = me["sig10"].values.astype(np.float64)
    print(f"  Built V8 & V8.3 GBDT matrices in {time.time()-t0:.1f}s", flush=True)

    out = {"ts": ts_save, "by_h": {}}
    for h in (10, 30):
        folds = make_full_walk_forward_folds(h, include_oos=False)
        tb = make_targets_v83(df_b, mb, h)
        te_t = make_targets_v83(df_e, me, h)
        vb_bps = (sig10_b * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32)
        ve_bps = (sig10_e * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32)

        kept_8 = v8_sel[str(h)]["kept_gbdt_cols"]
        kept_83 = v83_sel[str(h)]["kept_gbdt_cols"]
        Xb8, Xe8 = Xb_g8[kept_8].values.astype(np.float32), Xe_g8[kept_8].values.astype(np.float32)
        Xb83, Xe83 = Xb_g83[kept_83].values.astype(np.float32), Xe_g83[kept_83].values.astype(np.float32)
        p8, s8 = build_gbdt_symmetry_spec(kept_8 + ["is_eth"])
        p83, s83 = build_gbdt_symmetry_spec(kept_83 + ["is_eth"])

        heads = ("barrier_v8", "deadzone_v8", "cb_83", "xgb_83", "lgb_83", "reg_ret_83", "barrier_83", "deadzone_83")
        oo = {k: {"B": np.full(n_save, np.nan, dtype=np.float32), "E": np.full(n_save, np.nan, dtype=np.float32)} for k in heads}

        h_mult = max(1, h // 10)
        t_depth = 5 if h == 10 else 4
        stride = 2 if h == 10 else 3
        eff_scale = 2.0 / float(stride)
        bar_bp = 2.0 if h == 10 else 3.0
        dz_bp = 1.8 if h == 10 else 2.5

        last_mk = None
        nl = None
        for fname, t_s, t_e in folds:
            tf = time.time()
            cut = t_s - pd.Timedelta(minutes=h)
            te_all = (ts >= t_s) & (ts < t_e)
            te_sub = (ts_save >= t_s) & (ts_save < t_e)
            mk = (t_s.year, t_s.month)
            refit = (nl is None) or (mk != last_mk)
            if refit:
                min_tr = t_s - pd.Timedelta(days=195)
                tr_b = (ts >= min_tr) & (ts < cut) & np.isfinite(tb["y"])
                tr_e = (ts >= min_tr) & (ts < cut) & np.isfinite(te_t["y"])
                wb = compute_time_decay_weights(ts[tr_b], t_s, 52.0)
                we = compute_time_decay_weights(ts[tr_e], t_s, 52.0)
                yp = np.concatenate([tb["y"][tr_b], te_t["y"][tr_e]]).astype(np.int32)[::stride]
                zp = np.concatenate([tb["z"][tr_b], te_t["z"][tr_e]]).astype(np.float32)[::stride]
                rb = np.concatenate([tb["ret_bps"][tr_b], te_t["ret_bps"][tr_e]]).astype(np.float32)[::stride]
                vb = np.concatenate([vb_bps[tr_b], ve_bps[tr_e]]).astype(np.float32)[::stride]
                wp = np.concatenate([wb, we]).astype(np.float32)[::stride]
                yp_2 = np.concatenate([yp, 1 - yp])
                zp_2 = np.concatenate([zp, -zp])
                wp_2 = np.concatenate([wp, wp])

                # 1. Full-precision V8-feature Barrier (9A) & DeadZone (9C)
                X8_s = np.vstack([
                    np.column_stack([Xb8[tr_b], np.zeros(int(tr_b.sum()), dtype=np.float32)]),
                    np.column_stack([Xe8[tr_e], np.ones(int(tr_e.sum()), dtype=np.float32)]),
                ])[::stride]
                X8_2 = np.vstack([X8_s, apply_mirror(X8_s, p8, s8)])
                del X8_s
                gc.collect()
                bar8 = MirrorSlipBarrierGBDT(p8, s8, horizon=h, barrier_bps=bar_bp, eff_scale=eff_scale, n_trees=450, border_count=254, seed=42).fit(X8_2, rb, wp)
                dz8 = MirrorDeadZoneExcessGBDT(p8, s8, horizon=h, deadzone_bps=dz_bp, eff_scale=eff_scale, n_trees=450, border_count=254, seed=42).fit(X8_2, rb, vb, wp)
                del X8_2
                gc.collect()

                # 2. Full-precision V8.3-feature GBDTs + Barrier + DeadZone
                X83_s = np.vstack([
                    np.column_stack([Xb83[tr_b], np.zeros(int(tr_b.sum()), dtype=np.float32)]),
                    np.column_stack([Xe83[tr_e], np.ones(int(tr_e.sum()), dtype=np.float32)]),
                ])[::stride]
                X83_2 = np.vstack([X83_s, apply_mirror(X83_s, p83, s83)])
                del X83_s
                gc.collect()
                cb83 = CatBoostClassifier(iterations=450, depth=t_depth, learning_rate=0.035, l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=254, subsample=0.75, random_seed=42 + h, thread_count=8, verbose=0).fit(X83_2, yp_2, sample_weight=wp_2)
                xg83 = xgb.XGBClassifier(n_estimators=450, max_depth=t_depth, learning_rate=0.030, min_child_weight=max(300, int(2500 * h_mult * eff_scale)), subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + h, eval_metric="logloss").fit(X83_2, yp_2, sample_weight=wp_2)
                lg83 = lgb.LGBMClassifier(n_estimators=450, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.030, min_child_samples=max(400, int(3500 * h_mult * eff_scale)), subsample=0.75, subsample_freq=1, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + h, verbose=-1).fit(X83_2, yp_2, sample_weight=wp_2)
                rr83 = MirrorContinuousReturnGBDT(p83, s83, horizon=h, eff_scale=eff_scale, seed=42).fit(X83_2, zp_2, wp_2)
                bar83 = MirrorSlipBarrierGBDT(p83, s83, horizon=h, barrier_bps=bar_bp, eff_scale=eff_scale, n_trees=450, border_count=254, seed=42).fit(X83_2, rb, wp)
                dz83 = MirrorDeadZoneExcessGBDT(p83, s83, horizon=h, deadzone_bps=dz_bp, eff_scale=eff_scale, n_trees=450, border_count=254, seed=42).fit(X83_2, rb, vb, wp)
                del X83_2
                gc.collect()

                nl = {"barrier_v8": bar8, "deadzone_v8": dz8, "cb_83": cb83, "xgb_83": xg83, "lgb_83": lg83, "reg_ret_83": rr83, "barrier_83": bar83, "deadzone_83": dz83}
                last_mk = mk

            # Predict
            Xte8_b = np.column_stack([Xb8[te_all], np.zeros(int(te_all.sum()), dtype=np.float32)])
            Xte8_e = np.column_stack([Xe8[te_all], np.ones(int(te_all.sum()), dtype=np.float32)])
            for k in ("barrier_v8", "deadzone_v8"):
                oo[k]["B"][te_sub] = nl[k].predict_logits(Xte8_b)
                oo[k]["E"][te_sub] = nl[k].predict_logits(Xte8_e)

            Xte83_b = np.column_stack([Xb83[te_all], np.zeros(int(te_all.sum()), dtype=np.float32)])
            Xte83_e = np.column_stack([Xe83[te_all], np.ones(int(te_all.sum()), dtype=np.float32)])
            Xte83_bm, Xte83_em = apply_mirror(Xte83_b, p83, s83), apply_mirror(Xte83_e, p83, s83)
            oo["cb_83"]["B"][te_sub] = 0.5 * (_logit_clip(nl["cb_83"].predict_proba(Xte83_b)[:, 1]) - _logit_clip(nl["cb_83"].predict_proba(Xte83_bm)[:, 1]))
            oo["cb_83"]["E"][te_sub] = 0.5 * (_logit_clip(nl["cb_83"].predict_proba(Xte83_e)[:, 1]) - _logit_clip(nl["cb_83"].predict_proba(Xte83_em)[:, 1]))
            oo["xgb_83"]["B"][te_sub] = 0.5 * (_logit_clip(nl["xgb_83"].get_booster().inplace_predict(Xte83_b)) - _logit_clip(nl["xgb_83"].get_booster().inplace_predict(Xte83_bm)))
            oo["xgb_83"]["E"][te_sub] = 0.5 * (_logit_clip(nl["xgb_83"].get_booster().inplace_predict(Xte83_e)) - _logit_clip(nl["xgb_83"].get_booster().inplace_predict(Xte83_em)))
            oo["lgb_83"]["B"][te_sub] = 0.5 * (_logit_clip(nl["lgb_83"].booster_.predict(Xte83_b)) - _logit_clip(nl["lgb_83"].booster_.predict(Xte83_bm)))
            oo["lgb_83"]["E"][te_sub] = 0.5 * (_logit_clip(nl["lgb_83"].booster_.predict(Xte83_e)) - _logit_clip(nl["lgb_83"].booster_.predict(Xte83_em)))
            for k in ("reg_ret_83", "barrier_83", "deadzone_83"):
                oo[k]["B"][te_sub] = nl[k].predict_logits(Xte83_b)
                oo[k]["E"][te_sub] = nl[k].predict_logits(Xte83_e)

            print(f"  [R2-FP {h:2d}m] {fname:8s} ({'+8GBDT' if refit else 'pred  '}) {time.time()-tf:5.1f}s", flush=True)

        out["by_h"][h] = {"oof": oo}

    with open(OUT_FULLPREC, "wb") as fp:
        pickle.dump(out, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[R2-FullPrec] Saved {OUT_FULLPREC} ({OUT_FULLPREC.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def run_phase3c_2025_depth():
    """
    Phase 3C: Test adding strictly non-vault 2025-01-01..2025-07-31 (< Tier-1 2025-08-01!)
    using DISJOINT contiguous feature+target extraction before array concatenation!
    Trains clean V8 linear + full V8.3 GBDT + Barrier + DeadZone + 4-seed MLP/FiLM!
    """
    if OUT_2025DEPTH.exists():
        print(f"[Phase 3C] Cached: {OUT_2025DEPTH}", flush=True)
        return
    t0 = time.time()
    print("\n=== [Phase 3C] Cross-Regime 2025-01..07 Depth (ZERO Tier-1 Touch, Disjoint Contiguous Blocks!) ===", flush=True)

    df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26 = load_strict_2026_pretest_block()
    Xb_l26, mb26, _, core8 = build_v8_linear_features("BTCUSDT", df_b26, df_e26, fb26, mp26, ext26, s1_26, v7_26)
    Xe_l26, me26, _, _ = build_v8_linear_features("ETHUSDT", df_e26, df_b26, fe26, mp26, ext26, s1_26, v7_26)
    Xb_g26 = build_v83_gbdt_features("BTCUSDT", df_b26, df_e26, fb26, mp26, ext26, s1_26, v7_26)
    Xe_g26 = build_v83_gbdt_features("ETHUSDT", df_e26, df_b26, fe26, mp26, ext26, s1_26, v7_26)
    Mb_26 = build_v8_forward_magnitude_features("BTCUSDT", df_b26, mb26["sig10"], v7_26)
    Me_26 = build_v8_forward_magnitude_features("ETHUSDT", df_e26, me26["sig10"], v7_26)
    ts_26 = pd.DatetimeIndex(df_b26["timestamp_utc"])
    lin_names = list(Xb_l26.columns)
    gbdt_cols = list(Xb_g26.columns)

    t_by_h = {h: {"B": make_targets_v83(df_b26, mb26, h), "E": make_targets_v83(df_e26, me26, h)} for h in (10, 30)}
    cols_b, cols_e, cols_v7 = list(df_b26.columns), list(df_e26.columns), list(v7_26.columns)
    del df_b26, df_e26, mp26, ext26, s1_26, v7_26
    gc.collect()

    b25, e25, fb25, fe25, mp25, ext25, s1_25, v7_25 = load_strict_2025_pre_block(cols_b, cols_e, cols_v7)
    Xb_l25, mb25, _, _ = build_v8_linear_features("BTCUSDT", b25, e25, fb25, mp25, ext25, s1_25, v7_25)
    Xe_l25, me25, _, _ = build_v8_linear_features("ETHUSDT", e25, b25, fe25, mp25, ext25, s1_25, v7_25)
    Xb_g25 = build_v83_gbdt_features("BTCUSDT", b25, e25, fb25, mp25, ext25, s1_25, v7_25)
    Xe_g25 = build_v83_gbdt_features("ETHUSDT", e25, b25, fe25, mp25, ext25, s1_25, v7_25)
    Mb_25 = build_v8_forward_magnitude_features("BTCUSDT", b25, mb25["sig10"], v7_25)
    Me_25 = build_v8_forward_magnitude_features("ETHUSDT", e25, me25["sig10"], v7_25)
    ts_25 = pd.DatetimeIndex(b25["timestamp_utc"])

    for h in (10, 30):
        tb25 = make_targets_v83(b25, mb25, h)
        te25 = make_targets_v83(e25, me25, h)
        for sk, t25 in (("B", tb25), ("E", te25)):
            t_by_h[h][sk] = {k: np.concatenate([t25[k], t_by_h[h][sk][k]]) for k in t25}

    del b25, e25, fb25, fe25, mp25, ext25, s1_25, v7_25
    gc.collect()

    ts = ts_25.append(ts_26)
    save_m = ts >= PRE_WARM_START
    ts_save = ts[save_m]
    n_save = int(save_m.sum())

    Xb_l = np.vstack([Xb_l25[lin_names].values.astype(np.float32), Xb_l26[lin_names].values.astype(np.float32)])
    Xe_l = np.vstack([Xe_l25[lin_names].values.astype(np.float32), Xe_l26[lin_names].values.astype(np.float32)])
    del Xb_l25, Xb_l26, Xe_l25, Xe_l26
    gc.collect()

    Mb_m = np.vstack([Mb_25, Mb_26])
    Me_m = np.vstack([Me_25, Me_26])
    sig_b = np.concatenate([mb25["sig10"].values.astype(np.float64), mb26["sig10"].values.astype(np.float64)])
    sig_e = np.concatenate([me25["sig10"].values.astype(np.float64), me26["sig10"].values.astype(np.float64)])
    del Mb_25, Mb_26, Me_25, Me_26
    gc.collect()

    v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    v83_sel = json.loads(V83_FEAT_SEL_PATH.read_text(encoding="utf-8"))
    core_names = [lin_names[i] for i in core8]
    print(f"  Built disjoint 2025-01..07 + 2025-12..2026-09 blocks ({len(ts):,} rows) in {time.time()-t0:.1f}s", flush=True)

    out = {"ts": ts_save, "by_h": {}}
    for h in (10, 30):
        folds = make_full_walk_forward_folds(h, include_oos=False)
        tb, te_t = t_by_h[h]["B"], t_by_h[h]["E"]
        vb_bps = (sig_b * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32)
        ve_bps = (sig_e * 10000.0 * np.sqrt(h / 10.0)).astype(np.float32)
        v_alpha = VOL_MOD_ALPHA.get(h, 0.0)

        pruned_idx = [int(i) for i in v8_sel[str(h)]["pruned_lin_idx"] if int(i) < len(lin_names)]
        pruned_names = [lin_names[i] for i in pruned_idx]
        kept_g = v83_sel[str(h)]["kept_gbdt_cols"]
        Xb_gk = np.vstack([Xb_g25[kept_g].values.astype(np.float32), Xb_g26[kept_g].values.astype(np.float32)])
        Xe_gk = np.vstack([Xe_g25[kept_g].values.astype(np.float32), Xe_g26[kept_g].values.astype(np.float32)])
        perm, sign = build_gbdt_symmetry_spec(kept_g + ["is_eth"])

        heads = ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret", "barrier", "vol_mult")
        oo = {k: {"B": np.full(n_save, np.nan, dtype=np.float32), "E": np.full(n_save, np.nan, dtype=np.float32)} for k in heads}

        h_mult = max(1, h // 10)
        t_depth = 5 if h == 10 else 4
        stride = 4 if h == 10 else 6
        eff_scale = 2.0 / float(stride)
        nn_stride = 4
        nn_seeds = (42 + h, 137 + h, 271 + h, 509 + h)
        bar_bp = 2.0 if h == 10 else 3.0

        last_mk = None
        nl = None
        for fname, t_s, t_e in folds:
            tf = time.time()
            cut = t_s - pd.Timedelta(minutes=h)
            tr = ts < cut
            te_all = (ts >= t_s) & (ts < t_e)
            te_sub = (ts_save >= t_s) & (ts_save < t_e)

            bf = FourHeadBohningEnsemble(lin_names, horizon=h, half_life=80.0, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
            bf.fit(Xb_l[tr], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo["bohn_full"]["B"][te_sub] = bf.predict_logits(Xb_l[te_all], "BTCUSDT")
            oo["bohn_full"]["E"][te_sub] = bf.predict_logits(Xe_l[te_all], "ETHUSDT")

            bc = FourHeadBohningEnsemble(core_names, horizon=h, half_life=75.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
            bc.fit(Xb_l[tr][:, core8], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr][:, core8], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo["bohn_core"]["B"][te_sub] = bc.predict_logits(Xb_l[te_all][:, core8], "BTCUSDT")
            oo["bohn_core"]["E"][te_sub] = bc.predict_logits(Xe_l[te_all][:, core8], "ETHUSDT")

            bp = FourHeadBohningEnsemble(pruned_names, horizon=h, half_life=80.0, l2_main=30000.0, mirror_antisym=True, drop_raw_carry=True)
            bp.fit(Xb_l[tr][:, pruned_idx], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l[tr][:, pruned_idx], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo["bohn_pruned"]["B"][te_sub] = bp.predict_logits(Xb_l[te_all][:, pruned_idx], "BTCUSDT")
            oo["bohn_pruned"]["E"][te_sub] = bp.predict_logits(Xe_l[te_all][:, pruned_idx], "ETHUSDT")

            mag = ForwardMagnitudeModel(horizon=h, l2=2000.0, half_life=110.0)
            mag.fit(Mb_m[tr], tb["lm"][tr], sig_b[tr], ts[tr], Me_m[tr], te_t["lm"][tr], sig_e[tr], ts[tr], ref_ts=t_s)
            oo["vol_mult"]["B"][te_sub] = mag.vol_multiplier(Mb_m[te_all], sig_b[te_all], "BTCUSDT", alpha=v_alpha)
            oo["vol_mult"]["E"][te_sub] = mag.vol_multiplier(Me_m[te_all], sig_e[te_all], "ETHUSDT", alpha=v_alpha)

            mk = (t_s.year, t_s.month)
            refit = (nl is None) or (mk != last_mk)
            if refit:
                tr_b = tr & np.isfinite(tb["y"])
                tr_e = tr & np.isfinite(te_t["y"])
                wb = compute_time_decay_weights(ts[tr_b], t_s, 110.0)
                we = compute_time_decay_weights(ts[tr_e], t_s, 110.0)
                Xtr_g = np.vstack([
                    np.column_stack([Xb_gk[tr_b], np.zeros(int(tr_b.sum()), dtype=np.float32)]),
                    np.column_stack([Xe_gk[tr_e], np.ones(int(tr_e.sum()), dtype=np.float32)]),
                ])
                yp = np.concatenate([tb["y"][tr_b], te_t["y"][tr_e]]).astype(np.int32)
                zp = np.concatenate([tb["z"][tr_b], te_t["z"][tr_e]]).astype(np.float32)
                rb = np.concatenate([tb["ret_bps"][tr_b], te_t["ret_bps"][tr_e]]).astype(np.float32)
                vb = np.concatenate([vb_bps[tr_b], ve_bps[tr_e]]).astype(np.float32)
                wp = np.concatenate([wb, we]).astype(np.float32)

                mlp_m = BaggedAntiSymMLP(perm, sign, seeds=nn_seeds, h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])
                film_m = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.0e-2, epochs=9, batch_size=8192).fit(Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride])

                X_s = Xtr_g[::stride]
                X_2 = np.vstack([X_s, apply_mirror(X_s, perm, sign)])
                yp_s, zp_s, rb_s, vb_s, wp_s = yp[::stride], zp[::stride], rb[::stride], vb[::stride], wp[::stride]
                yp_2, zp_2, wp_2 = np.concatenate([yp_s, 1 - yp_s]), np.concatenate([zp_s, -zp_s]), np.concatenate([wp_s, wp_s])
                del Xtr_g, X_s
                gc.collect()

                cb_m = CatBoostClassifier(iterations=360, depth=t_depth, learning_rate=0.038, l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=128, subsample=0.75, random_seed=42 + h, thread_count=8, verbose=0).fit(X_2, yp_2, sample_weight=wp_2)
                xg_m = xgb.XGBClassifier(n_estimators=360, max_depth=t_depth, learning_rate=0.032, min_child_weight=max(300, int(2500 * h_mult * eff_scale)), subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + h, eval_metric="logloss").fit(X_2, yp_2, sample_weight=wp_2)
                lg_m = lgb.LGBMClassifier(n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.032, min_child_samples=max(400, int(3500 * h_mult * eff_scale)), subsample=0.75, subsample_freq=1, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + h, verbose=-1).fit(X_2, yp_2, sample_weight=wp_2)
                rr_m = MirrorContinuousReturnGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=42).fit(X_2, zp_2, wp_2)
                bar_m = MirrorSlipBarrierGBDT(perm, sign, horizon=h, barrier_bps=bar_bp, eff_scale=eff_scale, n_trees=360, border_count=128, seed=42).fit(X_2, rb_s, wp_s)
                del X_2
                gc.collect()

                nl = {"cb": cb_m, "xgb": xg_m, "lgb": lg_m, "mlp": mlp_m, "film": film_m, "reg_ret": rr_m, "barrier": bar_m}
                last_mk = mk

            Xte_b = np.column_stack([Xb_gk[te_all], np.zeros(int(te_all.sum()), dtype=np.float32)])
            Xte_e = np.column_stack([Xe_gk[te_all], np.ones(int(te_all.sum()), dtype=np.float32)])
            Xte_bm, Xte_em = apply_mirror(Xte_b, perm, sign), apply_mirror(Xte_e, perm, sign)
            oo["cb"]["B"][te_sub] = 0.5 * (_logit_clip(nl["cb"].predict_proba(Xte_b)[:, 1]) - _logit_clip(nl["cb"].predict_proba(Xte_bm)[:, 1]))
            oo["cb"]["E"][te_sub] = 0.5 * (_logit_clip(nl["cb"].predict_proba(Xte_e)[:, 1]) - _logit_clip(nl["cb"].predict_proba(Xte_em)[:, 1]))
            oo["xgb"]["B"][te_sub] = 0.5 * (_logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_b)) - _logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_bm)))
            oo["xgb"]["E"][te_sub] = 0.5 * (_logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_e)) - _logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_em)))
            oo["lgb"]["B"][te_sub] = 0.5 * (_logit_clip(nl["lgb"].booster_.predict(Xte_b)) - _logit_clip(nl["lgb"].booster_.predict(Xte_bm)))
            oo["lgb"]["E"][te_sub] = 0.5 * (_logit_clip(nl["lgb"].booster_.predict(Xte_e)) - _logit_clip(nl["lgb"].booster_.predict(Xte_em)))
            for k in ("mlp", "film", "reg_ret", "barrier"):
                oo[k]["B"][te_sub] = nl[k].predict_logits(Xte_b)
                oo[k]["E"][te_sub] = nl[k].predict_logits(Xte_e)
            print(f"  [P3C {h:2d}m] {fname:8s} ({'+7NL' if refit else 'pred'}) {time.time()-tf:5.1f}s", flush=True)

        del Xb_gk, Xe_gk
        gc.collect()
        out["by_h"][h] = {"oof": oo}

    with open(OUT_2025DEPTH, "wb") as fp:
        pickle.dump(out, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Phase 3C] Saved {OUT_2025DEPTH} ({OUT_2025DEPTH.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullprec-only", action="store_true")
    ap.add_argument("--depth2025-only", action="store_true")
    args = ap.parse_args()
    if not args.depth2025_only:
        run_fullprec_2026()
    if not args.fullprec_only:
        run_phase3c_2025_depth()


if __name__ == "__main__":
    main()
