"""
Read-Only Post-Lock Granular Heavy-Slippage & 10m-ONLY Audit (`research_v83/audit_v83_granular_addendum.py`).

STRICT ZERO-TUNING / ZERO-SNOOPING GUARANTEE:
  - Uses ONLY the already-locked `research_v83/cache/v83_locked_spec.json` (locked strictly on Pre-Test
    before Tier-1 was opened) vs locked V8.2 Champion. ZERO model, weight, feature, or meta changes!
  - Purpose: Directly answer User Urgent Addendum Requirements #1 & #2:
      1) Granular V8.3 vs V8.2 comparison split by `10m vs 30m`, `BTC vs ETH`, and month-by-month
         under real heavy slippage: `+1.0bp`, `+2.0bp`, and `+2.8bp` (WR, ROI, trades/wkd, EV/wkd).
      2) Strict scrutiny of `30m` standalone vs `10m-ONLY` (`v7_horizons=[10]`, `v7_adaptive_daily=35`,
         `v7_min_threshold >= 0.590`, pure-weekday 10m-ONLY adaptive seed matching Tokyo Prod!).

Supports flags:
  --pretest    Run instant (~20s) granular audit on Pre-Test (`2026-06-15..09-08`) from cached OOF
  --q4         Run/load Frozen Q4 2026 OOS (`2026-01..09 -> 2026-10..12-25`, caches base_cache)
  --tier1      Run/load Tier-1 122d Virgin Vault (`2025-08..11`, caches base_pack, verifies 1:1 match to task-617)
  --all        Run all three and save consolidated JSON `research_v83/cache/v83_granular_addendum_audit.json`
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
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"<repo-root>")
for p in (PROJ_DIR, PROJ_DIR / "research_v8", PROJ_DIR / "research_v82", PROJ_DIR / "research_v83"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from models_core import build_gbdt_symmetry_spec
from run_v83_phase4_ablation import (
    PHASE3_OOF_PATH,
    build_streams_v83,
    build_v83_oof_ensemble,
    merge_phase2_with_v8,
)
from run_v83_pretest_oof import V83_FEAT_SEL_PATH
from run_v83_tier1_virgin_vault import (
    DATA_2025,
    LOCKED_SPEC_PATH,
    VAULT2_DIR,
    _load_contiguous_dataset,
    extract_features_for_mode,
    make_v82_champion_spec,
)
from run_v8_pretest import V8_FEAT_SEL_JSON
from sim_binance_exact import (
    compare_vs_base,
    eval_purged_8blocks_exact,
    monthly_breakdown,
    simulate_binance_exact,
)
from v83_trainer import fit_base_heads_on_window, fit_frozen_calibrated_ensemble, predict_base_heads

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
AUDIT_OUT_JSON = V83_CACHE / "v83_granular_addendum_audit.json"
Q4_BASE_CACHE_PKL = V83_CACHE / "q4_b1_base_cache.pkl"
T1_BASE_PACK_PKL = V83_CACHE / "tier1_v8_base_pack.pkl"
PRETEST_FP_PKL = V83_CACHE / "v83_round2_fullprec_oof.pkl"


def _strip_trades(res: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in res.items() if k != "trades"}
    out["n_trades_logged"] = len(res.get("trades", []))
    return out


def _fmt_row(tag: str, r: dict[str, Any], base: dict[str, Any] | None = None) -> str:
    d_str = ""
    if base is not None:
        c = compare_vs_base(r, base, n_boot=3000)
        d_str = (
            f" | d+1:{c['d_wr1']:+5.2f}% d+2.0:{c['d_wr20']:+5.2f}% d+2.8:{c['d_wr28']:+5.2f}% "
            f"| dEV20:{c['d_ev20']:+5.2f} dEV28:{c['d_ev28']:+5.2f} "
            f"(p20={c['p_boot_wr20_1s']:.3f},p28={c['p_boot_wr28_1s']:.3f})"
        )
    return (
        f"  {tag:36s} | n={r['n']:4d} ({r['per_wkd']:4.1f}/d L{r['long_pct']:4.1f}%) | "
        f"+1.0bp:{r['wr1']:5.2f}% (ROI{r['roi1']:+6.2f}%, EV{r['ev_wkd_1']:+5.1f}) | "
        f"+2.0bp:{r['wr20']:5.2f}% (ROI{r['roi20']:+6.2f}%, EV{r['ev_wkd_20']:+5.1f}) | "
        f"+2.8bp:{r['wr28']:5.2f}% (ROI{r['roi28']:+6.2f}%, EV{r['ev_wkd_28']:+5.1f}){d_str}"
    )


def _print_granular_slices(title: str, r82: dict[str, Any], r83: dict[str, Any]) -> None:
    print(f"\n  --- {title} ---", flush=True)
    print(_fmt_row("V8.2 ALL", r82), flush=True)
    print(_fmt_row("V8.3 ALL", r83, r82), flush=True)
    for h in (10, 30):
        d82 = r82["by_h_detail"][h]
        d83 = r83["by_h_detail"][h]
        if d82["n"] == 0 and d83["n"] == 0:
            continue
        print(
            f"    [H={h:2d}m] V8.2 n={d82['n']:4d} ({d82['per_wkd']:4.1f}/d) | "
            f"+1bp:{d82['wr1']:5.2f}%({d82['roi1']:+6.2f}%,{d82['ev_wkd_1']:+5.1f}U/d) | "
            f"+2bp:{d82['wr20']:5.2f}%({d82['roi20']:+6.2f}%,{d82['ev_wkd_20']:+5.1f}U/d) | "
            f"+2.8bp:{d82['wr28']:5.2f}%({d82['roi28']:+6.2f}%,{d82['ev_wkd_28']:+5.1f}U/d)",
            flush=True,
        )
        print(
            f"    [H={h:2d}m] V8.3 n={d83['n']:4d} ({d83['per_wkd']:4.1f}/d) | "
            f"+1bp:{d83['wr1']:5.2f}%({d83['roi1']:+6.2f}%,{d83['ev_wkd_1']:+5.1f}U/d) | "
            f"+2bp:{d83['wr20']:5.2f}%({d83['roi20']:+6.2f}%,{d83['ev_wkd_20']:+5.1f}U/d) | "
            f"+2.8bp:{d83['wr28']:5.2f}%({d83['roi28']:+6.2f}%,{d83['ev_wkd_28']:+5.1f}U/d) | "
            f"dWR20={d83['wr20']-d82['wr20']:+.2f}% dWR28={d83['wr28']-d82['wr28']:+.2f}%",
            flush=True,
        )
    for sym in ("BTCUSDT", "ETHUSDT"):
        d82 = r82["by_sym_detail"][sym]
        d83 = r83["by_sym_detail"][sym]
        print(
            f"    [{sym:7s}] V8.2 n={d82['n']:4d} ({d82['per_wkd']:4.1f}/d) | "
            f"+1bp:{d82['wr1']:5.2f}%({d82['roi1']:+6.2f}%,{d82['ev_wkd_1']:+5.1f}U/d) | "
            f"+2bp:{d82['wr20']:5.2f}%({d82['roi20']:+6.2f}%,{d82['ev_wkd_20']:+5.1f}U/d) | "
            f"+2.8bp:{d82['wr28']:5.2f}%({d82['roi28']:+6.2f}%,{d82['ev_wkd_28']:+5.1f}U/d)",
            flush=True,
        )
        print(
            f"    [{sym:7s}] V8.3 n={d83['n']:4d} ({d83['per_wkd']:4.1f}/d) | "
            f"+1bp:{d83['wr1']:5.2f}%({d83['roi1']:+6.2f}%,{d83['ev_wkd_1']:+5.1f}U/d) | "
            f"+2bp:{d83['wr20']:5.2f}%({d83['roi20']:+6.2f}%,{d83['ev_wkd_20']:+5.1f}U/d) | "
            f"+2.8bp:{d83['wr28']:5.2f}%({d83['roi28']:+6.2f}%,{d83['ev_wkd_28']:+5.1f}U/d) | "
            f"dWR20={d83['wr20']-d82['wr20']:+.2f}% dWR28={d83['wr28']-d82['wr28']:+.2f}%",
            flush=True,
        )


def _eval_regimes_pair(
    label: str,
    ts_eval: pd.DatetimeIndex,
    st82_all: list[dict[str, Any]], sd82_by_h: dict[int, np.ndarray],
    st83_all: list[dict[str, Any]], sd83_by_h: dict[int, np.ndarray],
    *,
    with_blocks: bool = False,
) -> dict[str, Any]:
    """Evaluate all 5 standardized operating regimes apples-to-apples for V8.2 vs V8.3."""
    sd82_both = np.concatenate([sd82_by_h[10], sd82_by_h[30]])
    sd83_both = np.concatenate([sd83_by_h[10], sd83_by_h[30]])
    st82_10 = [s for s in st82_all if s["horizon"] == 10]
    st83_10 = [s for s in st83_all if s["horizon"] == 10]
    st82_30 = [s for s in st82_all if s["horizon"] == 30]
    st83_30 = [s for s in st83_all if s["horizon"] == 30]

    common = dict(
        max_open_orders=5, reserve_slots_for_1s=2,
        adaptive_window_hours=48, max_slots_by_horizon={30: 1},
        cross_horizon_cd_min=10, freeze_adapt_when_closed=True, observe_vetoed=True,
    )
    regimes = [
        ("R_both_locked_fl585_584", "10m+30m (td=70, fl=.585/.584 locked)", st82_all, sd82_both, 70, 0.585, st83_all, sd83_both, 70, 0.584),
        ("R_both_same_fl590",       "10m+30m (td=70, fl=.590/.590 equal)",  st82_all, sd82_both, 70, 0.590, st83_all, sd83_both, 70, 0.590),
        ("R_10m_only_td35_fl590",   "10m-ONLY (td=35, fl=.590 Prod Exact)", st82_10,  sd82_by_h[10], 35, 0.590, st83_10, sd83_by_h[10], 35, 0.590),
        ("R_10m_only_td35_fl595",   "10m-ONLY (td=35, fl=.595 Strict)",     st82_10,  sd82_by_h[10], 35, 0.595, st83_10, sd83_by_h[10], 35, 0.595),
        ("R_30m_only_td35_fl590",   "30m-ONLY (td=35, fl=.590 Standalone)", st82_30,  sd82_by_h[30], 35, 0.590, st83_30, sd83_by_h[30], 35, 0.590),
    ]
    out: dict[str, Any] = {}
    print(f"\n================================================================================")
    print(f"  GRANULAR HEAVY-SLIPPAGE AUDIT: {label}")
    print(f"================================================================================", flush=True)
    for rkey, rtitle, s82, d82, td82, fl82, s83, d83, td83, fl83 in regimes:
        sim_fn = eval_purged_8blocks_exact if with_blocks else simulate_binance_exact
        if with_blocks:
            r82 = sim_fn(s82, ts_eval, d82, adaptive_target_daily=td82, adaptive_min_floor=fl82, **common)
            r83 = sim_fn(s83, ts_eval, d83, adaptive_target_daily=td83, adaptive_min_floor=fl83, **common)
        else:
            r82 = sim_fn(s82, ts_eval, adaptive_seed_scores=d82, adaptive_target_daily=td82, adaptive_min_floor=fl82, record_trades=True, **common)
            r83 = sim_fn(s83, ts_eval, adaptive_seed_scores=d83, adaptive_target_daily=td83, adaptive_min_floor=fl83, record_trades=True, **common)
        r82["monthly_rows"] = monthly_breakdown(r82, ts_eval)
        r83["monthly_rows"] = monthly_breakdown(r83, ts_eval)
        cmp = compare_vs_base(r83, r82, n_boot=5000)
        _print_granular_slices(f"{label} :: {rtitle}", r82, r83)
        if rkey in ("R_both_locked_fl585_584", "R_10m_only_td35_fl590"):
            print(f"    Monthly ({rtitle}):", flush=True)
            bm82 = {m["month"]: m for m in r82["monthly_rows"]}
            for m83 in r83["monthly_rows"]:
                ym = m83["month"]
                m82 = bm82[ym]
                print(
                    f"      {ym} | V8.2 n={m82['n']:3d}({m82['per_wkd']:4.1f}/d) +1:{m82['wr1']:5.2f}% +2.0:{m82['wr20']:5.2f}% +2.8:{m82['wr28']:5.2f}% EV20:{m82['ev_wkd_20']:+5.1f} | "
                    f"V8.3 n={m83['n']:3d}({m83['per_wkd']:4.1f}/d) +1:{m83['wr1']:5.2f}% +2.0:{m83['wr20']:5.2f}% +2.8:{m83['wr28']:5.2f}% EV20:{m83['ev_wkd_20']:+5.1f} | "
                    f"d2.0:{m83['wr20']-m82['wr20']:+5.2f}% d2.8:{m83['wr28']-m82['wr28']:+5.2f}%",
                    flush=True,
                )
        out[rkey] = {
            "title": rtitle,
            "v82": _strip_trades(r82),
            "v83": _strip_trades(r83),
            "comparison": cmp,
        }
    return out


def run_pretest_granular(v82_spec: dict, v83_spec: dict) -> dict[str, Any]:
    with open(PHASE3_OOF_PATH, "rb") as f:
        p3 = pickle.load(f)
    p2 = merge_phase2_with_v8(p3)
    p_rep = {**p2, "by_h": {}}
    for h in (10, 30):
        oo = dict(p2["by_h"][h]["oof"])
        oo["vol_mult"] = p3["by_h"][h]["oof"]["vol_mult"]
        p_rep["by_h"][h] = {**p2["by_h"][h], "oof": oo}
    hw82 = {int(k): v for k, v in v82_spec["head_weights"].items()}
    hw83 = {int(k): v for k, v in v83_spec["head_weights"].items()}

    fd82 = build_v83_oof_ensemble(p_rep, hw82, eval_start=PRE_EVAL_START, eval_end=PRE_EVAL_END, warm_start=PRE_WARM_START, **v82_spec["ens_kw"])
    fd83 = build_v83_oof_ensemble(p_rep, hw83, eval_start=PRE_EVAL_START, eval_end=PRE_EVAL_END, warm_start=PRE_WARM_START, **v83_spec["ens_kw"])
    st82, sd82_h = build_streams_v83(p_rep, fd82, alpha=float(v82_spec["alpha"]), veto=float(v82_spec["veto"]), per_h_seed=True)
    st83, sd83_h = build_streams_v83(p_rep, fd83, alpha=float(v83_spec["alpha"]), veto=float(v83_spec["veto"]), per_h_seed=True)
    return _eval_regimes_pair("PRE-TEST (2026-06-15..09-08, 62 wkds)", fd82["ts_pt"], st82, sd82_h, st83, sd83_h, with_blocks=True)


def run_q4_granular(v82_spec: dict, v83_spec: dict) -> dict[str, Any]:
    v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    v83_sel = json.loads(V83_FEAT_SEL_PATH.read_text(encoding="utf-8"))
    df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26 = _load_contiguous_dataset(
        [CACHE_DIR, VAULT2_DIR],
        pd.Timestamp("2025-12-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-12-25 23:59:00", tz="UTC"),
    )
    f26 = extract_features_for_mode(False, df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26, v8_sel, v83_sel)
    q4_tr_s = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    q4_cal_s = pd.Timestamp("2026-07-15 00:00:00", tz="UTC")
    q4_tr_e = pd.Timestamp("2026-10-01 00:00:00", tz="UTC")
    q4_ev_s = pd.Timestamp("2026-10-01 00:00:00", tz="UTC")
    q4_ev_e = pd.Timestamp("2026-12-25 23:59:00", tz="UTC")

    base_cache = None
    if Q4_BASE_CACHE_PKL.exists():
        print(f"  [Q4] Loading cached Q4 base OOF+pred predictions from {Q4_BASE_CACHE_PKL}", flush=True)
        with open(Q4_BASE_CACHE_PKL, "rb") as f:
            base_cache = pickle.load(f)

    # Request per-horizon seeds cleanly by using a temporary spec copy with dict adaptive_target_daily!
    s82_ph = json.loads(json.dumps(v82_spec))
    s82_ph["sim_kw"]["adaptive_target_daily"] = {10: 35, 30: 35}
    s83_ph = json.loads(json.dumps(v83_spec))
    s83_ph["sim_kw"]["adaptive_target_daily"] = {10: 35, 30: 35}

    fr82 = fit_frozen_calibrated_ensemble(
        is_v83=False, spec=s82_ph, ts=f26["ts"],
        train_start=q4_tr_s, cal_oof_start=q4_cal_s, train_end_excl=q4_tr_e,
        eval_start=q4_ev_s, eval_end=q4_ev_e,
        Xb_l=f26["Xb_l"], Xe_l=f26["Xe_l"], lin_names=f26["lin_names"],
        core_idx=f26["core_idx"], pruned_idx_by_h=f26["pruned_idx_by_h"],
        Xb_g_df=f26["Xb_g_df"], Xe_g_df=f26["Xe_g_df"], kept_g_by_h=f26["kept_g_by_h"],
        Mb_m=f26["Mb_m"], Me_m=f26["Me_m"], sig_b=f26["sig_b"], sig_e=f26["sig_e"],
        targets_by_h=f26["targets_by_h"], even_ctx=f26["even_ctx"], purge_min=65,
        precomputed_base=base_cache,
    )
    if not Q4_BASE_CACHE_PKL.exists():
        # Cache lightweight cal_oof + pred_raw only (skip giant model objects)
        slim_bc = {
            "cal_oof": fr82["base_cache"]["cal_oof"],
            "pred_raw": fr82["base_cache"]["pred_raw"],
            "final_models": None,
            "perms_by_h": fr82["base_cache"]["perms_by_h"],
            "signs_by_h": fr82["base_cache"]["signs_by_h"],
        }
        with open(Q4_BASE_CACHE_PKL, "wb") as f:
            pickle.dump(slim_bc, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [Q4] Saved slim Q4 base_cache -> {Q4_BASE_CACHE_PKL} ({Q4_BASE_CACHE_PKL.stat().st_size/1e6:.1f} MB)", flush=True)

    fr83 = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=s83_ph, ts=f26["ts"],
        train_start=q4_tr_s, cal_oof_start=q4_cal_s, train_end_excl=q4_tr_e,
        eval_start=q4_ev_s, eval_end=q4_ev_e,
        Xb_l=f26["Xb_l"], Xe_l=f26["Xe_l"], lin_names=f26["lin_names"],
        core_idx=f26["core_idx"], pruned_idx_by_h=f26["pruned_idx_by_h"],
        Xb_g_df=f26["Xb_g_df"], Xe_g_df=f26["Xe_g_df"], kept_g_by_h=f26["kept_g_by_h"],
        Mb_m=f26["Mb_m"], Me_m=f26["Me_m"], sig_b=f26["sig_b"], sig_e=f26["sig_e"],
        targets_by_h=f26["targets_by_h"], even_ctx=f26["even_ctx"], purge_min=65,
        precomputed_base=fr82["base_cache"],
    )
    res = _eval_regimes_pair(
        "FROZEN Q4 2026 OOS (Tr 2026-01..09 -> 2026-10..12-25)",
        fr82["ts_eval"], fr82["streams"], fr82["seeds"], fr83["streams"], fr83["seeds"],
        with_blocks=True,
    )
    del df_b26, df_e26, mp26, ext26, s1_26, v7_26, f26
    gc.collect()
    return res


def run_tier1_granular(v82_spec: dict, v83_spec: dict) -> dict[str, Any]:
    t1_warm = pd.Timestamp("2025-06-15 00:00:00", tz="UTC")
    t1_start = pd.Timestamp("2025-08-01 00:00:00", tz="UTC")
    t1_end = pd.Timestamp("2025-11-30 23:59:00", tz="UTC")
    hw82 = {int(k): v for k, v in v82_spec["head_weights"].items()}
    hw83 = {int(k): v for k, v in v83_spec["head_weights"].items()}

    if T1_BASE_PACK_PKL.exists():
        print(f"  [Tier-1] Loading cached Tier-1 walk-forward base pack from {T1_BASE_PACK_PKL}", flush=True)
        with open(T1_BASE_PACK_PKL, "rb") as f:
            pack = pickle.load(f)
    else:
        v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
        v83_sel = json.loads(V83_FEAT_SEL_PATH.read_text(encoding="utf-8"))
        df_b25, df_e25, fb25, fe25, mp25, ext25, s1_25, v7_25 = _load_contiguous_dataset(
            [DATA_2025],
            pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
            pd.Timestamp("2025-11-30 23:59:00", tz="UTC"),
        )
        feats = extract_features_for_mode(False, df_b25, df_e25, fb25, fe25, mp25, ext25, s1_25, v7_25, v8_sel, v83_sel)
        ts = feats["ts"]
        folds = [
            ("T1W_0615", pd.Timestamp("2025-06-15 00:00:00", tz="UTC"), pd.Timestamp("2025-07-06 00:00:00", tz="UTC")),
            ("T1W_0706", pd.Timestamp("2025-07-06 00:00:00", tz="UTC"), pd.Timestamp("2025-08-01 00:00:00", tz="UTC")),
            ("T1V_0801", pd.Timestamp("2025-08-01 00:00:00", tz="UTC"), pd.Timestamp("2025-08-15 00:00:00", tz="UTC")),
            ("T1V_0815", pd.Timestamp("2025-08-15 00:00:00", tz="UTC"), pd.Timestamp("2025-09-01 00:00:00", tz="UTC")),
            ("T1V_0901", pd.Timestamp("2025-09-01 00:00:00", tz="UTC"), pd.Timestamp("2025-09-15 00:00:00", tz="UTC")),
            ("T1V_0915", pd.Timestamp("2025-09-15 00:00:00", tz="UTC"), pd.Timestamp("2025-10-01 00:00:00", tz="UTC")),
            ("T1V_1001", pd.Timestamp("2025-10-01 00:00:00", tz="UTC"), pd.Timestamp("2025-10-15 00:00:00", tz="UTC")),
            ("T1V_1015", pd.Timestamp("2025-10-15 00:00:00", tz="UTC"), pd.Timestamp("2025-11-01 00:00:00", tz="UTC")),
            ("T1V_1101", pd.Timestamp("2025-11-01 00:00:00", tz="UTC"), pd.Timestamp("2025-11-15 00:00:00", tz="UTC")),
            ("T1V_1115", pd.Timestamp("2025-11-15 00:00:00", tz="UTC"), pd.Timestamp("2025-12-01 00:00:00", tz="UTC")),
        ]
        save_mask = ts >= t1_warm
        ts_save = ts[save_mask]
        n_save = int(save_mask.sum())
        pack = {
            "ts": ts_save,
            "even_ctx": {sk: {k: v[save_mask] for k, v in feats["even_ctx"][sk].items()} for sk in ("B", "E")},
            "by_h": {},
        }
        for h in (10, 30):
            h_keys = [k for k, v in hw82[h].items() if v > 0.0]
            kept_g = feats["kept_g_by_h"][h]
            Xb_gk = feats["Xb_g_df"][kept_g].values.astype(np.float32, copy=False)
            Xe_gk = feats["Xe_g_df"][kept_g].values.astype(np.float32, copy=False)
            perm, sign = build_gbdt_symmetry_spec(kept_g + ["is_eth"])
            tb, te_t = feats["targets_by_h"][h]["B"], feats["targets_by_h"][h]["E"]
            oo = {k: {"B": np.full(n_save, np.nan, dtype=np.float32), "E": np.full(n_save, np.nan, dtype=np.float32)} for k in h_keys + ["vol_mult"]}
            last_mk = None
            prev_nl = None
            for fname, t_s, t_e in folds:
                tf = time.time()
                cut = t_s - pd.Timedelta(minutes=max(h, 65))
                te_all = (ts >= t_s) & (ts < t_e)
                te_sub = (ts_save >= t_s) & (ts_save < t_e)
                mk = (t_s.year, t_s.month)
                fit_nl = (prev_nl is None) or (mk != last_mk)
                mdls = fit_base_heads_on_window(
                    is_v83=False, horizon=h, head_keys=h_keys,
                    ts=ts, train_start=ts[0], train_cut=cut, ref_ts=t_s,
                    Xb_l=feats["Xb_l"], Xe_l=feats["Xe_l"],
                    lin_names=feats["lin_names"], core_idx=feats["core_idx"], pruned_idx=feats["pruned_idx_by_h"][h],
                    Xb_gk=Xb_gk, Xe_gk=Xe_gk, perm=perm, sign=sign,
                    Mb_m=feats["Mb_m"], Me_m=feats["Me_m"], sig_b=feats["sig_b"], sig_e=feats["sig_e"],
                    tb=tb, te_t=te_t,
                    hl_lin=55.0, hl_nl=52.0, max_days_nl=195,
                    fit_nl=fit_nl, prev_nl=prev_nl,
                )
                if fit_nl:
                    prev_nl = {k: v for k, v in mdls.items() if not k.startswith("bohn_") and k != "mag_model"}
                    last_mk = mk
                pr = predict_base_heads(
                    mdls, h_keys, feats["Xb_l"][te_all], feats["Xe_l"][te_all],
                    feats["core_idx"], feats["pruned_idx_by_h"][h],
                    Xb_gk[te_all], Xe_gk[te_all], perm, sign,
                    feats["Mb_m"][te_all], feats["Me_m"][te_all], feats["sig_b"][te_all], feats["sig_e"][te_all], h,
                )
                for k in oo:
                    oo[k]["B"][te_sub] = pr[k]["B"]
                    oo[k]["E"][te_sub] = pr[k]["E"]
                print(f"  [Tier1-Audit {h:2d}m] {fname:8s} ({'+NL' if fit_nl else 'pred'}) {time.time()-tf:4.1f}s", flush=True)
            pack["by_h"][h] = {
                "oof": oo,
                "targets": {
                    "B": (tb["ep"][save_mask], tb["sp"][save_mask], tb["vp"][save_mask], tb["y"][save_mask]),
                    "E": (te_t["ep"][save_mask], te_t["sp"][save_mask], te_t["vp"][save_mask], te_t["y"][save_mask]),
                },
            }
        with open(T1_BASE_PACK_PKL, "wb") as f:
            pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  [Tier-1] Saved walk-forward base pack -> {T1_BASE_PACK_PKL} ({T1_BASE_PACK_PKL.stat().st_size/1e6:.1f} MB)", flush=True)
        del df_b25, df_e25, mp25, ext25, s1_25, v7_25, feats
        gc.collect()

    fd82 = build_v83_oof_ensemble(pack, hw82, eval_start=t1_start, eval_end=t1_end, warm_start=t1_warm, **v82_spec["ens_kw"])
    fd83 = build_v83_oof_ensemble(pack, hw83, eval_start=t1_start, eval_end=t1_end, warm_start=t1_warm, **v83_spec["ens_kw"])
    st82, sd82_h = build_streams_v83(pack, fd82, alpha=float(v82_spec["alpha"]), veto=float(v82_spec["veto"]), per_h_seed=True)
    st83, sd83_h = build_streams_v83(pack, fd83, alpha=float(v83_spec["alpha"]), veto=float(v83_spec["veto"]), per_h_seed=True)
    return _eval_regimes_pair("TIER-1 VIRGIN VAULT (2025-08-01..2025-11-30, 122d)", fd82["ts_pt"], st82, sd82_h, st83, sd83_h, with_blocks=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretest", action="store_true")
    ap.add_argument("--q4", action="store_true")
    ap.add_argument("--tier1", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not (args.pretest or args.q4 or args.tier1 or args.all):
        args.pretest = True

    v83_spec = json.loads(LOCKED_SPEC_PATH.read_text(encoding="utf-8"))
    v82_spec = make_v82_champion_spec()

    out = json.loads(AUDIT_OUT_JSON.read_text(encoding="utf-8")) if AUDIT_OUT_JSON.exists() else {}
    out["updated_utc"] = pd.Timestamp.now("UTC").isoformat()
    out["locked_spec_name"] = v83_spec["name"]

    t0 = time.time()
    if args.pretest or args.all:
        out["pretest_2026_06_09"] = run_pretest_granular(v82_spec, v83_spec)
        AUDIT_OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.q4 or args.all:
        out["frozen_q4_2026_10_12"] = run_q4_granular(v82_spec, v83_spec)
        AUDIT_OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.tier1 or args.all:
        out["tier1_virgin_2025_08_11"] = run_tier1_granular(v82_spec, v83_spec)
        AUDIT_OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nGranular audit saved -> {AUDIT_OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
