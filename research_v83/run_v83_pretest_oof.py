"""
Phase 2 & Phase 3A/3B-1 Pre-Test Walk-Forward OOF Builder (`< 2026-09-09` STRICTLY SEALED!).

Generates & caches strictly purged (`train_ts < fold_start - horizon`) Pre-Test OOF predictions for:
  1. `v83_phase2_oof.pkl` — Pure Phase 2 Modeling Breakthrough on V8 features (isolates modeling gain!):
       - `bohn_delay`   : Delayed-entry `[t+1m -> t+h]` exact mirror Bohning linear head
       - `barrier_2bp`  : Family 9A `MirrorSlipBarrierGBDT` (barrier = 2.0bp for 10m, 3.0bp for 30m)
       - `margin_gbdt`  : Family 9A-W `MirrorMarginWeightedGBDT` (even margin weighting)
       - `delay_gbdt`   : Family 9B `MirrorDelayedDriftGBDT` (`[t+1m -> t+h]` classifier + Huber reg)
       - `film_margin`  : Margin-weighted `BaggedAntiSymFiLMNet`
  2. `v83_phase3_oof.pkl` — Full V8.3 Feature Engine (`features_v83.py`: V8 + V83-A multipair flows +
     V83-B 8-venue CLV + V83-C causal 7D-demeaned `prem_vs_mark`) across ALL 13 orthogonal heads:
       `bohn_full`, `bohn_core`, `bohn_pruned`, `bohn_delay`, `cb`, `xgb`, `lgb`, `mlp`, `film`,
       `reg_ret`, `barrier`, `delay_gbdt`, `margin_gbdt`, `film_margin`, `vol_mult`!
  3. (Optional `--with-2025-pre`) `v83_phase3c_2025depth_oof.pkl` — Extends training history with
     non-vault `2025-01-01 .. 2025-07-31` (STRICTLY excluding Tier-1 sealed `2025-08-01..2025-11-30`!)
     to isolate Phase 3C cross-regime training depth lift on Pre-Test!

ANTI-SNOOPING GUARANTEE:
  - Asserts `max(ts) < 2026-09-09` for all 2026 rows.
  - When `--with-2025-pre` is enabled, asserts `max(ts_2025) < 2025-08-01` (ZERO Tier-1 access!).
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
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import CACHE_DIR
from eval_harness import (
    OOS_EVAL_START,
    PRE_EVAL_END,
    PRE_EVAL_START,
    PRE_WARM_START,
    make_full_walk_forward_folds,
)
from features_v8 import (
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from features_v83 import (
    build_v83_forward_magnitude_features,
    build_v83_gbdt_features,
    build_v83_linear_features,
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
from models_v83 import (
    MirrorDelayedDriftGBDT,
    MirrorMarginWeightedGBDT,
    MirrorSlipBarrierGBDT,
    compute_even_margin_weights,
)
from run_champion_pretest import VOL_MOD_ALPHA, make_targets
from run_v8_pretest import V8_FEAT_SEL_JSON

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
V83_CACHE.mkdir(parents=True, exist_ok=True)
DATA_2025 = PROJ_DIR / "research_v83" / "data_2025"

PHASE2_OOF_PATH = V83_CACHE / "v83_phase2_oof.pkl"
PHASE3_OOF_PATH = V83_CACHE / "v83_phase3_oof.pkl"
PHASE3C_OOF_PATH = V83_CACHE / "v83_phase3c_2025depth_oof.pkl"
V83_FEAT_SEL_PATH = V83_CACHE / "v83_feature_selection.json"


def make_targets_v83(df: pd.DataFrame, meta: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
    """Compute exact 0bp, slippage-margin (ret_bps), and delayed-entry `[t+1m -> t+h]` targets."""
    ep, sp, vp, y, z, lm = make_targets(df, meta, h)
    io = df["idx_open"].astype(np.float64).values
    n = len(io)
    io_p1 = np.full(n, np.nan, dtype=np.float64)
    io_p1[:-1] = io[1:]
    valid_del = vp & np.isfinite(io_p1) & (io_p1 > 0.0)

    ret_bps = np.where(vp, (sp / np.maximum(ep, 1e-12) - 1.0) * 10000.0, np.nan)
    y_del = np.where(valid_del, (sp > io_p1).astype(np.float64), np.nan)
    vol20 = np.maximum(np.nan_to_num(meta["vol_20"].values.astype(np.float64), nan=1e-3), 1e-5)
    z_del = np.where(
        valid_del,
        np.clip(np.log(np.maximum(sp, 1e-12) / np.maximum(io_p1, 1e-12)) / (vol20 * np.sqrt(max(h - 1, 1))), -2.5, 2.5),
        np.nan,
    )
    ret_del_bps = np.where(valid_del, (sp / np.maximum(io_p1, 1e-12) - 1.0) * 10000.0, np.nan)
    return {
        "ep": ep, "sp": sp, "vp": vp, "y": y, "z": z, "lm": lm,
        "ret_bps": ret_bps, "y_del": y_del, "z_del": z_del, "ret_del_bps": ret_del_bps,
    }


def load_strict_2026_pretest_block():
    """Load strictly contiguous < 2026-09-09 clean 2025-12..2026-09-08 dataframes."""
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    pre = pd.DatetimeIndex(df_b["timestamp_utc"]) < OOS_EVAL_START
    assert pd.DatetimeIndex(df_b.loc[pre, "timestamp_utc"]).max() < OOS_EVAL_START
    df_b = df_b.loc[pre]
    df_e = df_e.loc[pre]
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet").reindex(df_b.index)
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet").reindex(df_b.index)
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet").reindex(df_b.index)
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").reindex(df_b.index)
    return df_b, df_e, fb, fe, mp, ext, s1, v7


def load_strict_2025_pre_block(ref_cols_b: list[str], ref_cols_e: list[str], ref_cols_v7: list[str]):
    """
    Load strictly contiguous 2025-01-01 .. 2025-07-31 (< Tier-1 Virgin Vault 2025-08-01!).
    Features & targets MUST be computed on this contiguous block BEFORE concatenating
    with 2025-12..2026-09 so rolling windows and shift(-h) never bridge the 4-month Tier-1 gap!
    """
    tier1_cut = pd.Timestamp("2025-08-01 00:00:00", tz="UTC")
    b25 = pd.read_parquet(DATA_2025 / "BTCUSDT_1m.parquet")
    e25 = pd.read_parquet(DATA_2025 / "ETHUSDT_1m.parquet")
    m25 = pd.DatetimeIndex(b25["timestamp_utc"]) < tier1_cut
    assert pd.DatetimeIndex(b25.loc[m25, "timestamp_utc"]).max() < tier1_cut, "TIER-1 VAULT BREACH!"
    b25, e25 = b25.loc[m25].copy(), e25.loc[m25].copy()
    for col in ref_cols_b:
        if col not in b25.columns:
            b25[col] = np.float32(np.nan)
    for col in ref_cols_e:
        if col not in e25.columns:
            e25[col] = np.float32(np.nan)
    b25, e25 = b25[ref_cols_b], e25[ref_cols_e]
    fb25 = pd.read_parquet(DATA_2025 / "BTCUSDT_funding.parquet")
    fe25 = pd.read_parquet(DATA_2025 / "ETHUSDT_funding.parquet")
    mp25 = pd.read_parquet(DATA_2025 / "multipair_1m.parquet").reindex(b25.index)
    ext25 = pd.read_parquet(DATA_2025 / "external_spot_1m.parquet").reindex(b25.index)
    s1_25 = pd.read_parquet(DATA_2025 / "spot_1s_micro_1m.parquet").reindex(b25.index)
    v7_25 = pd.read_parquet(DATA_2025 / "v7_cross_venue_1m.parquet").reindex(b25.index).copy()
    for c in ref_cols_v7:
        if c not in v7_25.columns:
            v7_25[c] = np.float32(np.nan)
    v7_25 = v7_25[ref_cols_v7]
    return b25, e25, fb25, fe25, mp25, ext25, s1_25, v7_25


def load_strict_pretest_data(include_2025_pre: bool = False):
    """Backward-compatible helper for strictly contiguous 2025-12..2026-09-08 block."""
    if include_2025_pre:
        raise RuntimeError("Use separate contiguous block feature extraction for include_2025_pre to avoid cross-gap rolling bleed!")
    return load_strict_2026_pretest_block()


def run_phase2_new_heads_on_v8_features():
    """Isolate pure Phase 2 modeling gain on the exact V8 feature set (repaired cache)."""
    if PHASE2_OOF_PATH.exists():
        print(f"[Phase 2] Cached OOF exists: {PHASE2_OOF_PATH}", flush=True)
        return
    t0 = time.time()
    print("=== [Phase 2] Training Anti-Slippage Base Heads on Repaired V8 Features (Pre-Test < 2026-09-09) ===", flush=True)
    df_b, df_e, fb, fe, mp, ext, s1, v7 = load_strict_pretest_data(include_2025_pre=False)
    ts = pd.DatetimeIndex(df_b["timestamp_utc"])
    n_all = len(df_b)

    Xb_l, mb, _, core8 = build_v8_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_l, me, _, _ = build_v8_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xb_g = build_v8_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_g = build_v8_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    feat_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    lin_names = list(Xb_l.columns)
    core_names = [lin_names[i] for i in core8]

    out = {"ts": ts, "by_h": {}}
    for h in (10, 30):
        folds = make_full_walk_forward_folds(h, include_oos=False)
        tb = make_targets_v83(df_b, mb, h)
        te_t = make_targets_v83(df_e, me, h)

        kept_g = feat_sel[str(h)]["kept_gbdt_cols"]
        Xb_gk, Xe_gk = Xb_g[kept_g].values, Xe_g[kept_g].values
        perm, sign = build_gbdt_symmetry_spec(kept_g + ["is_eth"])

        heads = ("bohn_delay", "barrier", "margin_gbdt", "delay_gbdt", "film_margin")
        oo = {k: {"B": np.full(n_all, np.nan, dtype=np.float32), "E": np.full(n_all, np.nan, dtype=np.float32)} for k in heads}

        stride = 4 if h == 10 else 6
        eff_scale = 2.0 / float(stride)
        nn_stride = max(stride, 4)
        nn_seeds = (42 + h, 137 + h)
        barrier_bp = 2.0 if h == 10 else 3.0
        s_cut = 2.0 if h == 10 else 3.0

        last_mk = None
        nl = None
        for fname, t_s, t_e in folds:
            tf = time.time()
            cut = t_s - pd.Timedelta(minutes=h)
            tr = ts < cut
            te = (ts >= t_s) & (ts < t_e)

            # Delayed-entry Bohning linear head ([1m -> h], strictly mirror-antisymmetric!)
            bd = FourHeadBohningEnsemble(core_names, horizon=h, half_life=55.0, l2_main=22000.0, mirror_antisym=True, drop_raw_carry=True)
            bd.fit(Xb_l.values[tr][:, core8], tb["y_del"][tr], tb["z_del"][tr], ts[tr], Xe_l.values[tr][:, core8], te_t["y_del"][tr], te_t["z_del"][tr], ts[tr], ref_ts=t_s)
            oo["bohn_delay"]["B"][te] = bd.predict_logits(Xb_l.values[te][:, core8], "BTCUSDT")
            oo["bohn_delay"]["E"][te] = bd.predict_logits(Xe_l.values[te][:, core8], "ETHUSDT")

            mk = (t_s.year, t_s.month)
            refit = (nl is None) or (mk != last_mk)
            if refit:
                min_tr = t_s - pd.Timedelta(days=195)
                tr_gb = (ts >= min_tr) & (ts < cut) & np.isfinite(tb["y"]) & np.isfinite(tb["y_del"])
                tr_ge = (ts >= min_tr) & (ts < cut) & np.isfinite(te_t["y"]) & np.isfinite(te_t["y_del"])
                wb = compute_time_decay_weights(ts[tr_gb], t_s, 52.0)
                we = compute_time_decay_weights(ts[tr_ge], t_s, 52.0)

                Xtr_g = np.vstack([
                    np.column_stack([Xb_gk[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                    np.column_stack([Xe_gk[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
                ])
                yp = np.concatenate([tb["y"][tr_gb], te_t["y"][tr_ge]]).astype(np.int32)
                rb = np.concatenate([tb["ret_bps"][tr_gb], te_t["ret_bps"][tr_ge]]).astype(np.float32)
                yd = np.concatenate([tb["y_del"][tr_gb], te_t["y_del"][tr_ge]]).astype(np.int32)
                zd = np.concatenate([tb["z_del"][tr_gb], te_t["z_del"][tr_ge]]).astype(np.float32)
                wp = np.concatenate([wb, we]).astype(np.float32)

                # Margin-weighted FiLMNet (strictly EVEN margin weights!)
                mw_nn = compute_even_margin_weights(rb[::nn_stride], s_cut=s_cut, s_width=1.5, floor=0.20)
                film_m = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.5e-2, epochs=9, batch_size=8192).fit(
                    Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride] * mw_nn
                )

                Xtr_s = Xtr_g[::stride]
                Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
                del Xtr_g, Xtr_s
                gc.collect()

                bar_m = MirrorSlipBarrierGBDT(perm, sign, horizon=h, barrier_bps=barrier_bp, eff_scale=eff_scale, seed=42).fit(Xtr_2, rb[::stride], wp[::stride])
                mrg_m = MirrorMarginWeightedGBDT(perm, sign, horizon=h, s_cut=s_cut, s_width=1.5, w_floor=0.20, eff_scale=eff_scale, seed=42).fit(Xtr_2, yp[::stride], rb[::stride], wp[::stride])
                del_m = MirrorDelayedDriftGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=42).fit(Xtr_2, yd[::stride], zd[::stride], wp[::stride])
                del Xtr_2
                gc.collect()

                nl = {"barrier": bar_m, "margin_gbdt": mrg_m, "delay_gbdt": del_m, "film_margin": film_m}
                last_mk = mk

            Xte_b = np.column_stack([Xb_gk[te], np.zeros(te.sum(), dtype=np.float32)])
            Xte_e = np.column_stack([Xe_gk[te], np.ones(te.sum(), dtype=np.float32)])
            for k in ("barrier", "margin_gbdt", "delay_gbdt", "film_margin"):
                oo[k]["B"][te] = nl[k].predict_logits(Xte_b)
                oo[k]["E"][te] = nl[k].predict_logits(Xte_e)
            print(f"  [P2 {h:2d}m] {fname:8s} ({'+NL' if refit else 'pred'}) {time.time()-tf:4.1f}s", flush=True)

        out["by_h"][h] = {"folds": folds, "oof": oo}

    with open(PHASE2_OOF_PATH, "wb") as fp:
        pickle.dump(out, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Phase 2] Saved {PHASE2_OOF_PATH} in {time.time()-t0:.1f}s!", flush=True)


def build_v83_feature_lists(Xb_l: pd.DataFrame, Xb_g: pd.DataFrame) -> dict:
    """
    Build clean V8.3 pruned feature sets (strictly zero Pre-Test peeking!):
      - Starts from V8's locked Pre-Warmup feature selection (`v8_feature_selection.json`).
      - Drops falsified `dep_30/40` columns.
      - Adds ALL cross-regime sign-stable V8.3 orthogonal features (`v83_*`, `sym_v83_*`).
    """
    v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    lin_cols = list(Xb_l.columns)
    gbdt_cols = list(Xb_g.columns)
    lin_idx_map = {c: i for i, c in enumerate(lin_cols)}
    v83_lin_new = [c for c in lin_cols if c.startswith("v83_")]
    v83_gbdt_new = [c for c in gbdt_cols if c.startswith("v83_") or c.startswith("sym_v83_")]

    def _is_banned(c: str) -> bool:
        return any(tok in c for tok in ("dep_logr_30", "dep_logr_40", "dep_bell_30", "dep_bell_40", "cb_usdt", "byb_prem"))

    sel_out = {}
    for h_str in ("10", "30"):
        v8_lin_names_h = v8_sel[h_str].get("pruned_lin_cols")
        if v8_lin_names_h:
            base_pruned = [c for c in v8_lin_names_h if c in lin_idx_map and not _is_banned(c)]
        else:
            # Map from V8 indices (prefix of Xb_l)
            base_pruned = [lin_cols[i] for i in v8_sel[h_str]["pruned_lin_idx"] if i < len(lin_cols) and not _is_banned(lin_cols[i])]
        pruned_lin_cols = list(dict.fromkeys(base_pruned + v83_lin_new))
        pruned_lin_idx = [lin_idx_map[c] for c in pruned_lin_cols]

        kept_g_base = [c for c in v8_sel[h_str]["kept_gbdt_cols"] if c in gbdt_cols and not _is_banned(c)]
        kept_gbdt_cols = list(dict.fromkeys(kept_g_base + v83_gbdt_new))

        sel_out[h_str] = {
            "pruned_lin_cols": pruned_lin_cols,
            "pruned_lin_idx": pruned_lin_idx,
            "kept_gbdt_cols": kept_gbdt_cols,
            "n_lin_total": len(lin_cols),
            "n_lin_pruned": len(pruned_lin_idx),
            "n_gbdt_kept": len(kept_gbdt_cols),
        }
    V83_FEAT_SEL_PATH.write_text(json.dumps(sel_out, indent=2), encoding="utf-8")
    return sel_out


def run_phase3_full_v83_oof(include_2025_pre: bool = False):
    """Train ALL 14 orthogonal heads on V8.3 features (`features_v83.py`) across Pre-Test folds."""
    out_path = PHASE3C_OOF_PATH if include_2025_pre else PHASE3_OOF_PATH
    if out_path.exists():
        print(f"[Phase 3{'C' if include_2025_pre else ''}] Cached OOF exists: {out_path}", flush=True)
        return
    t0 = time.time()
    tag = "Phase 3C (2025-01..07 + 2025-12..PreTest)" if include_2025_pre else "Phase 3A/3B-1 (V8.3 Features)"
    print(f"\n=== [{tag}] Full 14-Head Pre-Test Walk-Forward OOF ===", flush=True)

    df_b, df_e, fb, fe, mp, ext, s1, v7 = load_strict_2026_pretest_block()
    Xb_l_26, mb_26, _, core83 = build_v83_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_l_26, me_26, _, _ = build_v83_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xb_g_26 = build_v83_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xe_g_26 = build_v83_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Mb_m_26 = build_v83_forward_magnitude_features("BTCUSDT", df_b, mb_26["sig10"], v7)
    Me_m_26 = build_v83_forward_magnitude_features("ETHUSDT", df_e, me_26["sig10"], v7)
    sig_b_26 = mb_26["sig10"].values.astype(np.float64)
    sig_e_26 = me_26["sig10"].values.astype(np.float64)
    ts_26 = pd.DatetimeIndex(df_b["timestamp_utc"])

    feat_sel = build_v83_feature_lists(Xb_l_26, Xb_g_26)
    lin_names = list(Xb_l_26.columns)
    gbdt_cols = list(Xb_g_26.columns)
    core_names = [lin_names[i] for i in core83]

    # Pre-compute targets strictly per contiguous block (ZERO cross-gap shift(-h) jump!)
    targets_by_h = {
        h: {"B": make_targets_v83(df_b, mb_26, h), "E": make_targets_v83(df_e, me_26, h)}
        for h in (10, 30)
    }

    if include_2025_pre:
        b25, e25, fb25, fe25, mp25, ext25, s1_25, v7_25 = load_strict_2025_pre_block(
            list(df_b.columns), list(df_e.columns), list(v7.columns)
        )
        Xb_l_25, mb_25, _, _ = build_v83_linear_features("BTCUSDT", b25, e25, fb25, mp25, ext25, s1_25, v7_25)
        Xe_l_25, me_25, _, _ = build_v83_linear_features("ETHUSDT", e25, b25, fe25, mp25, ext25, s1_25, v7_25)
        Xb_g_25 = build_v83_gbdt_features("BTCUSDT", b25, e25, fb25, mp25, ext25, s1_25, v7_25)
        Xe_g_25 = build_v83_gbdt_features("ETHUSDT", e25, b25, fe25, mp25, ext25, s1_25, v7_25)
        Mb_m_25 = build_v83_forward_magnitude_features("BTCUSDT", b25, mb_25["sig10"], v7_25)
        Me_m_25 = build_v83_forward_magnitude_features("ETHUSDT", e25, me_25["sig10"], v7_25)
        ts_25 = pd.DatetimeIndex(b25["timestamp_utc"])

        for h in (10, 30):
            tb25 = make_targets_v83(b25, mb_25, h)
            te25 = make_targets_v83(e25, me_25, h)
            for sk, t25 in (("B", tb25), ("E", te25)):
                targets_by_h[h][sk] = {
                    k: np.concatenate([t25[k], targets_by_h[h][sk][k]])
                    for k in t25
                }

        ts = ts_25.append(ts_26)
        Xb_l_arr = np.vstack([Xb_l_25[lin_names].values.astype(np.float32), Xb_l_26[lin_names].values.astype(np.float32)])
        Xe_l_arr = np.vstack([Xe_l_25[lin_names].values.astype(np.float32), Xe_l_26[lin_names].values.astype(np.float32)])
        Xb_g_df = pd.concat([Xb_g_25[gbdt_cols], Xb_g_26[gbdt_cols]], ignore_index=True)
        Xe_g_df = pd.concat([Xe_g_25[gbdt_cols], Xe_g_26[gbdt_cols]], ignore_index=True)
        Mb_m = np.vstack([Mb_m_25, Mb_m_26])
        Me_m = np.vstack([Me_m_25, Me_m_26])
        sig_b = np.concatenate([mb_25["sig10"].values.astype(np.float64), sig_b_26])
        sig_e = np.concatenate([me_25["sig10"].values.astype(np.float64), sig_e_26])
        del b25, e25, fb25, fe25, mp25, ext25, s1_25, v7_25, Xb_l_25, Xe_l_25, Xb_g_25, Xe_g_25, Mb_m_25, Me_m_25
        gc.collect()
    else:
        ts = ts_26
        Xb_l_arr = Xb_l_26.values.astype(np.float32)
        Xe_l_arr = Xe_l_26.values.astype(np.float32)
        Xb_g_df = Xb_g_26
        Xe_g_df = Xe_g_26
        Mb_m = Mb_m_26
        Me_m = Me_m_26
        sig_b = sig_b_26
        sig_e = sig_e_26

    del Xb_l_26, Xe_l_26, df_b, df_e, mp, ext, s1, v7
    gc.collect()
    n_all = len(ts)
    print(f"  Built V8.3 features ({n_all:,} rows, lin={len(lin_names)}, gbdt={len(gbdt_cols)}) in {time.time()-t0:.1f}s", flush=True)

    # Keep only rows >= PRE_WARM_START in saved OOF to keep cache compact (~60 MB)
    save_mask = ts >= PRE_WARM_START
    ts_save = ts[save_mask]

    # Save exact targets & even context for Phase 4 fast sweeps
    out = {
        "ts": ts_save,
        "include_2025_pre": include_2025_pre,
        "even_ctx": {
            "B": {
                "spoof": Xb_g_df["sym_spoof_abs10"].values[save_mask].astype(np.float32),
                "iv_rv": Xb_g_df["sym_v8_iv_rv_ratio"].values[save_mask].astype(np.float32),
                "log_sig10": Xb_g_df["sym_log_sig10"].values[save_mask].astype(np.float32),
                "g7_disp": Xb_g_df["sym_v8_global7_disp"].values[save_mask].astype(np.float32),
                "clv8_disp": Xb_g_df["sym_v83_clv8_disp"].values[save_mask].astype(np.float32),
                "shadow": (
                    0.35 * Xb_g_df["v8_global4_lead_snr"].values
                    + 0.25 * Xb_g_df["v8_global7_med_snr"].values
                    + 0.25 * Xb_g_df["v8_ext_perp_mean_snr"].values
                    + 0.15 * Xb_g_df["prem_gap15_snr"].values
                )[save_mask].astype(np.float32),
            },
            "E": {
                "spoof": Xe_g_df["sym_spoof_abs10"].values[save_mask].astype(np.float32),
                "iv_rv": Xe_g_df["sym_v8_iv_rv_ratio"].values[save_mask].astype(np.float32),
                "log_sig10": Xe_g_df["sym_log_sig10"].values[save_mask].astype(np.float32),
                "g7_disp": Xe_g_df["sym_v8_global7_disp"].values[save_mask].astype(np.float32),
                "clv8_disp": Xe_g_df["sym_v83_clv8_disp"].values[save_mask].astype(np.float32),
                "shadow": (
                    0.35 * Xe_g_df["v8_global4_lead_snr"].values
                    + 0.25 * Xe_g_df["v8_global7_med_snr"].values
                    + 0.25 * Xe_g_df["v8_ext_perp_mean_snr"].values
                    + 0.15 * Xe_g_df["prem_gap15_snr"].values
                )[save_mask].astype(np.float32),
            },
        },
        "by_h": {},
    }

    for h in (10, 30):
        folds = make_full_walk_forward_folds(h, include_oos=False)
        tb = targets_by_h[h]["B"]
        te_t = targets_by_h[h]["E"]
        v_alpha = VOL_MOD_ALPHA.get(h, 0.0)

        pruned_idx = feat_sel[str(h)]["pruned_lin_idx"]
        pruned_names = [lin_names[i] for i in pruned_idx]
        kept_g = feat_sel[str(h)]["kept_gbdt_cols"]
        Xb_gk, Xe_gk = Xb_g_df[kept_g].values, Xe_g_df[kept_g].values
        perm, sign = build_gbdt_symmetry_spec(kept_g + ["is_eth"])

        heads = (
            "bohn_full", "bohn_core", "bohn_pruned", "bohn_delay",
            "cb", "xgb", "lgb", "mlp", "film", "reg_ret",
            "barrier", "delay_gbdt", "margin_gbdt", "film_margin", "vol_mult",
        )
        oo_full = {k: {"B": np.full(n_all, np.nan, dtype=np.float32), "E": np.full(n_all, np.nan, dtype=np.float32)} for k in heads}

        h_mult = max(1, h // 10)
        t_depth = 5 if h == 10 else 4
        stride = (6 if include_2025_pre else 4) if h == 10 else (8 if include_2025_pre else 6)
        eff_scale = 2.0 / float(stride)
        nn_stride = max(stride, 4)
        nn_seeds = (42 + h, 137 + h)
        barrier_bp = 2.0 if h == 10 else 3.0
        s_cut = 2.0 if h == 10 else 3.0
        max_days_nl = 620 if include_2025_pre else 195
        hl_nl = 90.0 if include_2025_pre else 52.0
        hl_lin = 75.0 if include_2025_pre else 55.0

        last_mk = None
        nl = None
        for fname, t_s, t_e in folds:
            tf = time.time()
            cut = t_s - pd.Timedelta(minutes=h)
            tr = ts < cut
            te = (ts >= t_s) & (ts < t_e)

            bf = FourHeadBohningEnsemble(lin_names, horizon=h, half_life=hl_lin, l2_main=45000.0, mirror_antisym=True, drop_raw_carry=True)
            bf.fit(Xb_l_arr[tr], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l_arr[tr], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo_full["bohn_full"]["B"][te] = bf.predict_logits(Xb_l_arr[te], "BTCUSDT")
            oo_full["bohn_full"]["E"][te] = bf.predict_logits(Xe_l_arr[te], "ETHUSDT")

            bc = FourHeadBohningEnsemble(core_names, horizon=h, half_life=hl_lin - 3.0, l2_main=16000.0, mirror_antisym=True, drop_raw_carry=True)
            bc.fit(Xb_l_arr[tr][:, core83], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l_arr[tr][:, core83], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo_full["bohn_core"]["B"][te] = bc.predict_logits(Xb_l_arr[te][:, core83], "BTCUSDT")
            oo_full["bohn_core"]["E"][te] = bc.predict_logits(Xe_l_arr[te][:, core83], "ETHUSDT")

            bp = FourHeadBohningEnsemble(pruned_names, horizon=h, half_life=hl_lin, l2_main=30000.0, mirror_antisym=True, drop_raw_carry=True)
            bp.fit(Xb_l_arr[tr][:, pruned_idx], tb["y"][tr], tb["z"][tr], ts[tr], Xe_l_arr[tr][:, pruned_idx], te_t["y"][tr], te_t["z"][tr], ts[tr], ref_ts=t_s)
            oo_full["bohn_pruned"]["B"][te] = bp.predict_logits(Xb_l_arr[te][:, pruned_idx], "BTCUSDT")
            oo_full["bohn_pruned"]["E"][te] = bp.predict_logits(Xe_l_arr[te][:, pruned_idx], "ETHUSDT")

            bd = FourHeadBohningEnsemble(core_names, horizon=h, half_life=hl_lin, l2_main=22000.0, mirror_antisym=True, drop_raw_carry=True)
            bd.fit(Xb_l_arr[tr][:, core83], tb["y_del"][tr], tb["z_del"][tr], ts[tr], Xe_l_arr[tr][:, core83], te_t["y_del"][tr], te_t["z_del"][tr], ts[tr], ref_ts=t_s)
            oo_full["bohn_delay"]["B"][te] = bd.predict_logits(Xb_l_arr[te][:, core83], "BTCUSDT")
            oo_full["bohn_delay"]["E"][te] = bd.predict_logits(Xe_l_arr[te][:, core83], "ETHUSDT")

            mag = ForwardMagnitudeModel(horizon=h, l2=2000.0, half_life=90.0)
            mag.fit(Mb_m[tr], tb["lm"][tr], sig_b[tr], ts[tr], Me_m[tr], te_t["lm"][tr], sig_e[tr], ts[tr], ref_ts=t_s)
            oo_full["vol_mult"]["B"][te] = mag.vol_multiplier(Mb_m[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
            oo_full["vol_mult"]["E"][te] = mag.vol_multiplier(Me_m[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

            mk = (t_s.year, t_s.month)
            refit = (nl is None) or (mk != last_mk)
            if refit:
                min_tr = t_s - pd.Timedelta(days=max_days_nl)
                tr_gb = (ts >= min_tr) & (ts < cut) & np.isfinite(tb["y"]) & np.isfinite(tb["y_del"])
                tr_ge = (ts >= min_tr) & (ts < cut) & np.isfinite(te_t["y"]) & np.isfinite(te_t["y_del"])
                wb = compute_time_decay_weights(ts[tr_gb], t_s, hl_nl)
                we = compute_time_decay_weights(ts[tr_ge], t_s, hl_nl)

                Xtr_g = np.vstack([
                    np.column_stack([Xb_gk[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                    np.column_stack([Xe_gk[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
                ])
                yp = np.concatenate([tb["y"][tr_gb], te_t["y"][tr_ge]]).astype(np.int32)
                zp = np.concatenate([tb["z"][tr_gb], te_t["z"][tr_ge]]).astype(np.float32)
                rb = np.concatenate([tb["ret_bps"][tr_gb], te_t["ret_bps"][tr_ge]]).astype(np.float32)
                yd = np.concatenate([tb["y_del"][tr_gb], te_t["y_del"][tr_ge]]).astype(np.int32)
                zd = np.concatenate([tb["z_del"][tr_gb], te_t["z_del"][tr_ge]]).astype(np.float32)
                wp = np.concatenate([wb, we]).astype(np.float32)

                mlp_m = BaggedAntiSymMLP(perm, sign, seeds=nn_seeds, h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192).fit(
                    Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride]
                )
                film_m = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.0e-2, epochs=9, batch_size=8192).fit(
                    Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride]
                )
                mw_nn = compute_even_margin_weights(rb[::nn_stride], s_cut=s_cut, s_width=1.5, floor=0.20)
                film_mrg = BaggedAntiSymFiLMNet(perm, sign, seeds=nn_seeds, h1=56, h2=24, g_dim=16, lr=2.5e-3, wd=4.5e-2, epochs=9, batch_size=8192).fit(
                    Xtr_g[::nn_stride], yp[::nn_stride].astype(np.float32), wp[::nn_stride] * mw_nn
                )

                Xtr_s = Xtr_g[::stride]
                Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, perm, sign)])
                yp_s, zp_s, rb_s, yd_s, zd_s, wp_s = yp[::stride], zp[::stride], rb[::stride], yd[::stride], zd[::stride], wp[::stride]
                yp_2 = np.concatenate([yp_s, 1 - yp_s])
                zp_2 = np.concatenate([zp_s, -zp_s])
                wp_2 = np.concatenate([wp_s, wp_s])
                del Xtr_g, Xtr_s
                gc.collect()

                cb_m = CatBoostClassifier(iterations=300, depth=t_depth, learning_rate=0.04, l2_leaf_reg=70.0 * h_mult * eff_scale, border_count=128, subsample=0.75, random_seed=42 + h, thread_count=8, verbose=0).fit(Xtr_2, yp_2, sample_weight=wp_2)
                xgb_m = xgb.XGBClassifier(n_estimators=300, max_depth=t_depth, learning_rate=0.035, min_child_weight=max(300, int(2500 * h_mult * eff_scale)), subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + h, eval_metric="logloss").fit(Xtr_2, yp_2, sample_weight=wp_2)
                lgb_m = lgb.LGBMClassifier(n_estimators=300, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.035, min_child_samples=max(400, int(3500 * h_mult * eff_scale)), subsample=0.75, subsample_freq=1, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + h, verbose=-1).fit(Xtr_2, yp_2, sample_weight=wp_2)
                reg_m = MirrorContinuousReturnGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=42).fit(Xtr_2, zp_2, wp_2)
                bar_m = MirrorSlipBarrierGBDT(perm, sign, horizon=h, barrier_bps=barrier_bp, eff_scale=eff_scale, seed=42).fit(Xtr_2, rb_s, wp_s)
                del_m = MirrorDelayedDriftGBDT(perm, sign, horizon=h, eff_scale=eff_scale, seed=42).fit(Xtr_2, yd_s, zd_s, wp_s)
                mrg_m = MirrorMarginWeightedGBDT(perm, sign, horizon=h, s_cut=s_cut, s_width=1.5, w_floor=0.20, eff_scale=eff_scale, seed=42).fit(Xtr_2, yp_s, rb_s, wp_s)
                del Xtr_2
                gc.collect()

                nl = {
                    "cb": cb_m, "xgb": xgb_m, "lgb": lgb_m, "mlp": mlp_m, "film": film_m,
                    "reg_ret": reg_m, "barrier": bar_m, "delay_gbdt": del_m, "margin_gbdt": mrg_m,
                    "film_margin": film_mrg,
                }
                last_mk = mk

            Xte_b = np.column_stack([Xb_gk[te], np.zeros(te.sum(), dtype=np.float32)])
            Xte_e = np.column_stack([Xe_gk[te], np.ones(te.sum(), dtype=np.float32)])
            Xte_bm, Xte_em = apply_mirror(Xte_b, perm, sign), apply_mirror(Xte_e, perm, sign)
            oo_full["cb"]["B"][te] = 0.5 * (_logit_clip(nl["cb"].predict_proba(Xte_b)[:, 1]) - _logit_clip(nl["cb"].predict_proba(Xte_bm)[:, 1]))
            oo_full["cb"]["E"][te] = 0.5 * (_logit_clip(nl["cb"].predict_proba(Xte_e)[:, 1]) - _logit_clip(nl["cb"].predict_proba(Xte_em)[:, 1]))
            oo_full["xgb"]["B"][te] = 0.5 * (_logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_b)) - _logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_bm)))
            oo_full["xgb"]["E"][te] = 0.5 * (_logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_e)) - _logit_clip(nl["xgb"].get_booster().inplace_predict(Xte_em)))
            oo_full["lgb"]["B"][te] = 0.5 * (_logit_clip(nl["lgb"].booster_.predict(Xte_b)) - _logit_clip(nl["lgb"].booster_.predict(Xte_bm)))
            oo_full["lgb"]["E"][te] = 0.5 * (_logit_clip(nl["lgb"].booster_.predict(Xte_e)) - _logit_clip(nl["lgb"].booster_.predict(Xte_em)))
            for k in ("mlp", "film", "reg_ret", "barrier", "delay_gbdt", "margin_gbdt", "film_margin"):
                oo_full[k]["B"][te] = nl[k].predict_logits(Xte_b)
                oo_full[k]["E"][te] = nl[k].predict_logits(Xte_e)

            print(f"  [P3{'C' if include_2025_pre else ''} {h:2d}m] {fname:8s} ({'+10NL' if refit else 'pred '}) {time.time()-tf:4.1f}s", flush=True)

        # Save sliced >= PRE_WARM_START OOF + exact targets
        oo_save = {k: {"B": oo_full[k]["B"][save_mask], "E": oo_full[k]["E"][save_mask]} for k in heads}
        out["by_h"][h] = {
            "folds": folds,
            "oof": oo_save,
            "targets": {
                "B": (tb["ep"][save_mask], tb["sp"][save_mask], tb["vp"][save_mask], tb["y"][save_mask]),
                "E": (te_t["ep"][save_mask], te_t["sp"][save_mask], te_t["vp"][save_mask], te_t["y"][save_mask]),
            },
        }

    with open(out_path, "wb") as fp:
        pickle.dump(out, fp, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[{tag}] Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase2-only", action="store_true")
    ap.add_argument("--phase3-only", action="store_true")
    ap.add_argument("--with-2025-pre", action="store_true")
    args = ap.parse_args()

    if args.with_2025_pre:
        run_phase3_full_v83_oof(include_2025_pre=True)
        return
    if not args.phase3_only:
        run_phase2_new_heads_on_v8_features()
    if not args.phase2_only:
        run_phase3_full_v83_oof(include_2025_pre=False)


if __name__ == "__main__":
    main()
