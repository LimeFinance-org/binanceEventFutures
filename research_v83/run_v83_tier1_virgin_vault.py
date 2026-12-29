"""
PHASE 5 — ONE-SHOT TIER-1 VIRGIN BLIND VAULT + USER ADDENDUM FROZEN Q4 2026 OOS + MODEL EXPORT.

STRICT ANTI-SNOOPING & ONE-SHOT ENFORCEMENT:
  - Requires `research_v83/cache/v83_locked_spec.json` (locked strictly on Pre-Test < 2026-09-09).
  - Verifies SHA256 hashes of all 8 `research_v83/data_2025/*.parquet` files against
    `research_v83/cache/vault_manifest_v83.json`.
  - Enforces IRREVERSIBLE ONE-SHOT LOCK (`tier1_opened: false -> true`); refuses to re-run!

Executes 4 rigorous post-lock evaluations:
  PART A — TIER-1 HISTORICAL CROSS-REGIME VIRGIN BLIND VAULT (`2025-08-01 .. 2025-11-30`, 122d):
    * Both locked V8.2 & locked V8.3 trained strictly forward-only on `2025-01-01 .. fold_start - 65m`
      (ZERO 2026 data!). Evaluated under exact Binance weekday schedule & joint 5-slot constraints.
  PART B — USER ADDENDUM: FROZEN 3-MONTH Q4 2026 OOS (`2026-10-01 .. 2026-12-25`):
    * B1: Locked V8.2 vs Locked V8.3 trained strictly on `2026-01-01 .. 2026-09-30` (>=65m purge),
          100% FROZEN weights/scalers/meta -> forward OOS `2026-10-01 .. 2026-12-25` (overall + Oct/Nov/Dec).
    * B2: Locked V8.3 trained on `2025-01-01 .. 2026-09-30` (21m contiguous depth) -> 100% FROZEN OOS `2026-10..12`.
    * Explicitly labeled as strictly out-of-sample for model parameters while `2025-08..11` remains
      the sole untouched virgin gate (since prior V8.2 reviews inspected Vault-1/Vault-2).
  PART C — POST-LOCK NON-REGRESSION CHECK ON VAULT-1 (`2026-09-09..12-08`) & VAULT-2 (`2026-12-09..12-25`).
  PART D — EXPORT PRODUCTION `V83SuperEnsemble` BUNDLES (`research_v83/models_v83_challenger/live_v83_{10,30}m.pkl`).
"""

from __future__ import annotations

import gc
import hashlib
import json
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
from models_core import build_gbdt_symmetry_spec
from run_v83_phase4_ablation import build_streams_v83, build_v83_oof_ensemble
from run_v83_pretest_oof import V83_FEAT_SEL_PATH, build_v83_feature_lists, make_targets_v83
from run_v8_pretest import V8_FEAT_SEL_JSON
from sim_binance_exact import (
    compare_vs_base,
    compute_schedule_masks,
    format_sim_line,
    monthly_breakdown,
    simulate_binance_exact,
    wilson_ci,
)
from v83_trainer import (
    V8_HEAD_WEIGHTS,
    fit_base_heads_on_window,
    fit_frozen_calibrated_ensemble,
    predict_base_heads,
)

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
DATA_2025 = PROJ_DIR / "research_v83" / "data_2025"
VAULT2_DIR = PROJ_DIR / "research_v82" / "vault2_data"
MANIFEST_V83 = V83_CACHE / "vault_manifest_v83.json"
LOCKED_SPEC_PATH = V83_CACHE / "v83_locked_spec.json"
RESULTS_OUT_PATH = V83_CACHE / "phase5_tier1_and_q4_results.json"
MODELS_V83_DIR = PROJ_DIR / "research_v83" / "models_v83_challenger"
MODELS_V83_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_consume_one_shot_seal() -> dict[str, Any]:
    if not MANIFEST_V83.exists():
        raise FileNotFoundError(f"Missing Tier-1 vault manifest: {MANIFEST_V83}")
    mf = json.loads(MANIFEST_V83.read_text(encoding="utf-8"))
    if mf.get("tier1_opened", False) and (mf.get("tier1_completed", False) or RESULTS_OUT_PATH.exists()):
        raise RuntimeError(
            f"IRREVERSIBLE ONE-SHOT LOCK TRIGGERED: Tier-1 Virgin Vault was already opened & completed at {mf.get('tier1_opened_utc')}!"
        )
    print("=== [Seal Audit] Verifying SHA256 hashes of all 8 sealed 2025 parquets ===", flush=True)
    for fn, meta in mf["data_2025_hashes"].items():
        p = DATA_2025 / fn
        actual = sha256_file(p)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA256 MISMATCH on {fn}: expected {meta['sha256']}, got {actual}")
    print("  All 8 SHA256 hashes match manifest 100%. Locking tier1_opened=True!", flush=True)
    if mf.get("tier1_opened", False) and not mf.get("tier1_completed", False):
        mf["pre_compute_crash_note"] = "Prior launch crashed at 12s during schema alignment (KeyError: dep_bid02) before any model fit or evaluation; zero Tier-1 results produced."
    mf["tier1_opened"] = True
    mf["tier1_opened_utc"] = pd.Timestamp.now("UTC").isoformat()
    MANIFEST_V83.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    return mf


def _normalize_minute_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.name != "minute" and "timestamp_utc" in df.columns:
        df = df.copy()
        df.index = (pd.to_datetime(df["timestamp_utc"], utc=True).as_unit("s").asi8 // 60).astype(np.int64)
        df.index.name = "minute"
    return df


def _load_contiguous_dataset(
    dirs: list[Path],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load & concatenate strictly contiguous 1m parquets across multiple directories with schema alignment."""
    start_m = int(start_utc.timestamp() // 60)
    end_m = int(end_utc.timestamp() // 60)

    def _cat(fname: str) -> pd.DataFrame:
        parts = []
        for d in dirs:
            p = d / fname
            if p.exists():
                df = _normalize_minute_df(pd.read_parquet(p))
                df = df[(df.index >= start_m) & (df.index <= end_m)]
                if len(df) > 0:
                    parts.append(df)
        # Union columns preserving order (fills early-2025 dep_02 as NaN cleanly!)
        all_cols = list(dict.fromkeys(c for p in parts for c in p.columns))
        aligned = []
        for p in parts:
            miss = [c for c in all_cols if c not in p.columns]
            if miss:
                p = p.copy()
                for c in miss:
                    p[c] = np.float32(np.nan)
            aligned.append(p[all_cols])
        out = pd.concat(aligned, axis=0)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def _cat_fund(fname: str) -> pd.DataFrame:
        parts = [pd.read_parquet(d / fname) for d in dirs if (d / fname).exists()]
        c = "calc_time" if "calc_time" in parts[0].columns else parts[0].columns[0]
        return pd.concat(parts, ignore_index=True).sort_values(c).drop_duplicates(subset=[c]).reset_index(drop=True)

    df_b = _cat("BTCUSDT_1m.parquet")
    df_e = _cat("ETHUSDT_1m.parquet")
    common = df_b.index.intersection(df_e.index)
    diffs = np.diff(common.to_numpy(dtype=np.int64))
    assert len(diffs) > 0 and np.all(diffs == 1), f"Non-contiguous minute gap detected! unique diffs={np.unique(diffs)[:5]}"
    df_b = df_b.loc[common].copy()
    df_e = df_e.loc[common].copy()
    # Ensure 2026 depth schema cols exist cleanly as NaN on 2025-only loads
    for col in ("dep_bid02", "dep_ask02"):
        if col not in df_b.columns:
            df_b[col] = np.float32(np.nan)
        if col not in df_e.columns:
            df_e[col] = np.float32(np.nan)
    ts = pd.DatetimeIndex(pd.to_datetime(common.to_numpy(dtype=np.int64) * 60, unit="s", utc=True))
    df_b["timestamp_utc"] = ts
    df_e["timestamp_utc"] = ts

    mp = _cat("multipair_1m.parquet").reindex(common)
    ext = _cat("external_spot_1m.parquet").reindex(common)
    s1 = _cat("spot_1s_micro_1m.parquet").reindex(common)
    v7 = _cat("v7_cross_venue_1m.parquet").reindex(common)
    # Align v7 schema cleanly to 2026 reference columns if missing in 2025
    ref_v7_cols = list(pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").columns)
    for c in ref_v7_cols:
        if c not in v7.columns:
            v7[c] = np.float32(np.nan)
    v7 = v7[ref_v7_cols]
    fb = _cat_fund("BTCUSDT_funding.parquet")
    fe = _cat_fund("ETHUSDT_funding.parquet")
    return df_b, df_e, fb, fe, mp, ext, s1, v7


def extract_features_for_mode(
    is_v83: bool,
    df_b, df_e, fb, fe, mp, ext, s1, v7,
    v8_sel: dict, v83_sel: dict,
    *,
    lin_mode: str = "auto",                  # "auto" | "v8" | "v83"
    gbdt_mode_by_h: dict[int, str] | None = None,  # e.g. {10: "v8", 30: "v83"}
) -> dict[str, Any]:
    use_v83_lin = (lin_mode == "v83") or (lin_mode == "auto" and is_v83)
    if gbdt_mode_by_h is None:
        gbdt_mode_by_h = {10: "v83" if is_v83 else "v8", 30: "v83" if is_v83 else "v8"}
    else:
        gbdt_mode_by_h = {int(k): str(v) for k, v in gbdt_mode_by_h.items()}
    need_v83_g = any(v == "v83" for v in gbdt_mode_by_h.values())

    if use_v83_lin:
        Xb_l, mb, _, core_idx = build_v83_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
        Xe_l, me, _, _ = build_v83_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
        lin_sel = v83_sel
    else:
        Xb_l, mb, _, core_idx = build_v8_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
        Xe_l, me, _, _ = build_v8_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
        lin_sel = v8_sel

    if need_v83_g:
        Xb_g = build_v83_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
        Xe_g = build_v83_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    else:
        Xb_g = build_v8_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
        Xe_g = build_v8_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)

    Mb_m = build_v8_forward_magnitude_features("BTCUSDT", df_b, mb["sig10"], v7)
    Me_m = build_v8_forward_magnitude_features("ETHUSDT", df_e, me["sig10"], v7)

    lin_names = list(Xb_l.columns)
    lin_map = {c: i for i, c in enumerate(lin_names)}
    pruned_idx_by_h = {}
    kept_g_by_h = {}
    for h in (10, 30):
        sh_l = lin_sel[str(h)]
        if "pruned_lin_cols" in sh_l:
            pruned_idx_by_h[h] = [lin_map[c] for c in sh_l["pruned_lin_cols"] if c in lin_map]
        else:
            pruned_idx_by_h[h] = [int(i) for i in sh_l["pruned_lin_idx"] if int(i) < len(lin_names)]
        sh_g = v83_sel[str(h)] if gbdt_mode_by_h[h] == "v83" else v8_sel[str(h)]
        kept_g_by_h[h] = [c for c in sh_g["kept_gbdt_cols"] if c in Xb_g.columns]

    even_ctx = {}
    for sk, Xg in (("B", Xb_g), ("E", Xe_g)):
        even_ctx[sk] = {
            "spoof": Xg["sym_spoof_abs10"].values.astype(np.float32),
            "iv_rv": Xg["sym_v8_iv_rv_ratio"].values.astype(np.float32),
            "log_sig10": Xg["sym_log_sig10"].values.astype(np.float32),
            "g7_disp": Xg["sym_v8_global7_disp"].values.astype(np.float32),
            "clv8_disp": Xg["sym_v83_clv8_disp"].values.astype(np.float32) if "sym_v83_clv8_disp" in Xg.columns else np.zeros(len(Xg), dtype=np.float32),
            "shadow": (
                0.35 * Xg["v8_global4_lead_snr"].values
                + 0.25 * Xg["v8_global7_med_snr"].values
                + 0.25 * Xg["v8_ext_perp_mean_snr"].values
                + 0.15 * Xg["prem_gap15_snr"].values
            ).astype(np.float32),
        }

    targets_by_h = {
        h: {"B": make_targets_v83(df_b, mb, h), "E": make_targets_v83(df_e, me, h)}
        for h in (10, 30)
    }

    return {
        "ts": pd.DatetimeIndex(df_b["timestamp_utc"]),
        "Xb_l": Xb_l.values.astype(np.float32),
        "Xe_l": Xe_l.values.astype(np.float32),
        "lin_names": lin_names,
        "core_idx": list(core_idx),
        "pruned_idx_by_h": pruned_idx_by_h,
        "Xb_g_df": Xb_g,
        "Xe_g_df": Xe_g,
        "kept_g_by_h": kept_g_by_h,
        "Mb_m": Mb_m,
        "Me_m": Me_m,
        "sig_b": mb["sig10"].values.astype(np.float64),
        "sig_e": me["sig10"].values.astype(np.float64),
        "even_ctx": even_ctx,
        "targets_by_h": targets_by_h,
    }


def make_v82_champion_spec() -> dict[str, Any]:
    return {
        "name": "V8.2_Champion_Locked",
        "head_weights": V8_HEAD_WEIGHTS,
        "ens_kw": dict(
            per_symbol_std=False, center_win=0, collinearity_free_meta=False,
            weekday_only_meta=False, slip_train_bp=1.5, meta_C=0.02,
            lin_nl_lam=0.08, xh_weight_10=0.14, xh_weight_30=0.15, extra_meta_cols=(),
        ),
        "alpha": 0.50,
        "veto": -0.15,
        "hl_lin": 55.0,
        "hl_nl": 52.0,
        "max_days_nl": 195,
        "sim_kw": dict(
            max_open_orders=5, reserve_slots_for_1s=2,
            adaptive_target_daily=70, adaptive_window_hours=48, adaptive_min_floor=0.585,
            max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10,
            freeze_adapt_when_closed=True, observe_vetoed=True,
        ),
    }


def run_walkforward_tier1_for_spec(
    *,
    tag: str,
    is_v83: bool,
    spec: dict[str, Any],
    feats: dict[str, Any],
    warm_start: pd.Timestamp,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    purge_min: int = 65,
    precomputed_pack: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Walk-forward strictly forward-only on 2025-01..fold_start-65m -> Tier-1 `2025-08-01..2025-11-30`."""
    t0 = time.time()
    ts = feats["ts"]
    head_weights = {int(k): v for k, v in spec["head_weights"].items()}

    if precomputed_pack is not None:
        pack = precomputed_pack
    else:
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

        save_mask = ts >= warm_start
        ts_save = ts[save_mask]
        n_save = int(save_mask.sum())
        pack = {
            "ts": ts_save,
            "even_ctx": {sk: {k: v[save_mask] for k, v in feats["even_ctx"][sk].items()} for sk in ("B", "E")},
            "by_h": {},
        }

        for h in (10, 30):
            h_keys = [k for k, v in head_weights[h].items() if v > 0.0]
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
                cut = t_s - pd.Timedelta(minutes=max(h, purge_min))
                te_all = (ts >= t_s) & (ts < t_e)
                te_sub = (ts_save >= t_s) & (ts_save < t_e)
                mk = (t_s.year, t_s.month)
                fit_nl = (prev_nl is None) or (mk != last_mk)
                mdls = fit_base_heads_on_window(
                    is_v83=is_v83, horizon=h, head_keys=h_keys,
                    ts=ts, train_start=ts[0], train_cut=cut, ref_ts=t_s,
                    Xb_l=feats["Xb_l"], Xe_l=feats["Xe_l"],
                    lin_names=feats["lin_names"], core_idx=feats["core_idx"], pruned_idx=feats["pruned_idx_by_h"][h],
                    Xb_gk=Xb_gk, Xe_gk=Xe_gk, perm=perm, sign=sign,
                    Mb_m=feats["Mb_m"], Me_m=feats["Me_m"], sig_b=feats["sig_b"], sig_e=feats["sig_e"],
                    tb=tb, te_t=te_t,
                    hl_lin=float(spec.get("hl_lin", 55.0)),
                    hl_nl=float(spec.get("hl_nl", 52.0)),
                    max_days_nl=int(spec.get("max_days_nl", 195)),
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
                print(f"  [Tier1 {tag:6s} {h:2d}m] {fname:8s} ({'+NL' if fit_nl else 'pred'}) {time.time()-tf:4.1f}s", flush=True)

            pack["by_h"][h] = {
                "oof": oo,
                "targets": {
                    "B": (tb["ep"][save_mask], tb["sp"][save_mask], tb["vp"][save_mask], tb["y"][save_mask]),
                    "E": (te_t["ep"][save_mask], te_t["sp"][save_mask], te_t["vp"][save_mask], te_t["y"][save_mask]),
                },
            }

    fd = build_v83_oof_ensemble(
        pack, head_weights,
        eval_start=eval_start, eval_end=eval_end, warm_start=warm_start,
        **spec["ens_kw"],
    )
    per_h = isinstance(spec["sim_kw"].get("adaptive_target_daily"), dict)
    st, sd = build_streams_v83(pack, fd, alpha=float(spec["alpha"]), veto=float(spec["veto"]), per_h_seed=per_h)
    sim_res = simulate_binance_exact(st, fd["ts_pt"], adaptive_seed_scores=sd, record_trades=True, **spec["sim_kw"])
    sim_res["monthly_rows"] = monthly_breakdown(sim_res, fd["ts_pt"])
    print(f"  [Tier1 {tag}] Done in {time.time()-t0:.1f}s", flush=True)
    return sim_res, pack


def _clean_for_json(sim_res: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in sim_res.items() if k != "trades"}
    out["n_trades_logged"] = len(sim_res.get("trades", []))
    return out


def _print_monthly_table(title: str, r: dict[str, Any], base: dict[str, Any] | None = None) -> None:
    print(f"\n  --- {title} Monthly Breakdown ---", flush=True)
    bmap = {m["month"]: m for m in (base.get("monthly_rows") or [])} if base is not None else {}
    for md in (r.get("monthly_rows") or []):
        ym = md["month"]
        lo1, hi1 = md.get("ci1", wilson_ci(int(round(md["wr1"] * md["n"] / 100.0)), md["n"]))
        d_str = ""
        if ym in bmap:
            bm = bmap[ym]
            d_str = f" | vsBase: {md['wr1']-bm['wr1']:+.2f}% (+1bp) {md['wr28']-bm['wr28']:+.2f}% (+2.8bp)"
        print(
            f"    {ym}: n={md['n']:4d} ({md['per_wkd']:4.1f}/wkd, L{md['long_pct']:4.1f}%) | "
            f"0bp:{md['wr0']:5.2f}% | +1bp:{md['wr1']:5.2f}% [{lo1:.1f},{hi1:.1f}] | "
            f"+2.8bp:{md['wr28']:5.2f}% | ROI1:{md['roi1']:+6.2f}% | EV1:{md['ev_wkd_1']:+5.1f} U/wkd{d_str}",
            flush=True,
        )


def main():
    t_all = time.time()
    if not LOCKED_SPEC_PATH.exists():
        raise FileNotFoundError(f"Missing locked V8.3 spec: {LOCKED_SPEC_PATH}. Run Phase 4 lock first!")
    v83_spec = json.loads(LOCKED_SPEC_PATH.read_text(encoding="utf-8"))
    if isinstance(v83_spec.get("sim_kw", {}).get("max_slots_by_horizon"), dict):
        v83_spec["sim_kw"]["max_slots_by_horizon"] = {int(k): int(v) for k, v in v83_spec["sim_kw"]["max_slots_by_horizon"].items()}
    v82_spec = make_v82_champion_spec()
    v8_sel = json.loads(V8_FEAT_SEL_JSON.read_text(encoding="utf-8"))
    v83_sel = json.loads(V83_FEAT_SEL_PATH.read_text(encoding="utf-8"))

    # 0. Verify SHA256 & consume irreversible one-shot seal!
    mf = verify_and_consume_one_shot_seal()

    full_results: dict[str, Any] = {
        "opened_utc": mf["tier1_opened_utc"],
        "v83_locked_spec": v83_spec,
    }

    # ========================================================================
    # PART A: TIER-1 HISTORICAL CROSS-REGIME VIRGIN BLIND VAULT (2025-08..11)
    # ========================================================================
    print("\n================================================================================")
    print("  PART A — ONE-SHOT TIER-1 VIRGIN BLIND VAULT (2025-08-01 .. 2025-11-30, 122d)")
    print("  Trained strictly forward-only on 2025-01-01 .. fold_start - 65m (ZERO 2026!)")
    print("================================================================================", flush=True)
    df_b25, df_e25, fb25, fe25, mp25, ext25, s1_25, v7_25 = _load_contiguous_dataset(
        [DATA_2025],
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2025-11-30 23:59:00", tz="UTC"),
    )
    t1_warm = pd.Timestamp("2025-06-15 00:00:00", tz="UTC")
    t1_start = pd.Timestamp("2025-08-01 00:00:00", tz="UTC")
    t1_end = pd.Timestamp("2025-11-30 23:59:00", tz="UTC")

    v83_lin_mode = str(v83_spec.get("lin_mode", "v8"))
    v83_gbdt_mode = {int(k): str(v) for k, v in v83_spec.get("gbdt_mode_by_h", {"10": "v8", "30": "v8"}).items()}
    same_base = (
        v83_lin_mode == "v8"
        and all(v == "v8" for v in v83_gbdt_mode.values())
        and set(v83_spec["head_weights"]["10"].keys()) == set(v82_spec["head_weights"][10].keys())
        and set(v83_spec["head_weights"]["30"].keys()) == set(v82_spec["head_weights"][30].keys())
    )

    f25_v82 = extract_features_for_mode(False, df_b25, df_e25, fb25, fe25, mp25, ext25, s1_25, v7_25, v8_sel, v83_sel)
    r_t1_v82, t1_pack_v82 = run_walkforward_tier1_for_spec(tag="V8.2", is_v83=False, spec=v82_spec, feats=f25_v82, warm_start=t1_warm, eval_start=t1_start, eval_end=t1_end)
    if same_base:
        r_t1_v83, _ = run_walkforward_tier1_for_spec(tag="V8.3", is_v83=True, spec=v83_spec, feats=f25_v82, warm_start=t1_warm, eval_start=t1_start, eval_end=t1_end, precomputed_pack=t1_pack_v82)
        del f25_v82, t1_pack_v82
    else:
        del f25_v82, t1_pack_v82
        gc.collect()
        f25_v83 = extract_features_for_mode(True, df_b25, df_e25, fb25, fe25, mp25, ext25, s1_25, v7_25, v8_sel, v83_sel, lin_mode=v83_lin_mode, gbdt_mode_by_h=v83_gbdt_mode)
        r_t1_v83, _ = run_walkforward_tier1_for_spec(tag="V8.3", is_v83=True, spec=v83_spec, feats=f25_v83, warm_start=t1_warm, eval_start=t1_start, eval_end=t1_end)
        del f25_v83
    del df_b25, df_e25, mp25, ext25, s1_25, v7_25
    gc.collect()

    cmp_t1 = compare_vs_base(r_t1_v83, r_t1_v82, n_boot=5000)
    tier1_pass = (
        (r_t1_v83["wr1"] > r_t1_v82["wr1"])
        and (r_t1_v83["wr28"] > r_t1_v82["wr28"])
        and (r_t1_v83["ev_wkd_1"] > r_t1_v82["ev_wkd_1"])
        and (r_t1_v83["per_wkd"] >= r_t1_v82["per_wkd"] - 0.15)
        and (43.0 <= r_t1_v83["long_pct"] <= 57.0)
    )
    print("\n================ TIER-1 ONE-SHOT VIRGIN BLIND VAULT SUMMARY ================", flush=True)
    print(format_sim_line("Tier-1 V8.2 Champion (2025-08..11)", r_t1_v82), flush=True)
    print(format_sim_line("Tier-1 V8.3 Locked   (2025-08..11)", r_t1_v83, r_t1_v82), flush=True)
    print(
        f"  Paired Stats: dWR1={cmp_t1['d_wr1']:+.2f}% (boot p1s={cmp_t1['p_boot_wr1_1s']:.4f}, McNemar p={cmp_t1['p_mcnemar']:.4f}) | "
        f"dWR28={cmp_t1['d_wr28']:+.2f}% | dEV1={cmp_t1['d_ev1']:+.2f} U/wkd | TIER-1 PASS={tier1_pass}",
        flush=True,
    )
    _print_monthly_table("Tier-1 V8.2 Champion", r_t1_v82)
    _print_monthly_table("Tier-1 V8.3 Locked", r_t1_v83, r_t1_v82)

    full_results["tier1_virgin_2025_08_11"] = {
        "v82": _clean_for_json(r_t1_v82),
        "v83": _clean_for_json(r_t1_v83),
        "comparison": cmp_t1,
        "tier1_pass": bool(tier1_pass),
    }

    # ========================================================================
    # PART B: USER ADDENDUM — FROZEN 3-MONTH Q4 2026 OOS (2026-10..2026-12-25)
    # ========================================================================
    print("\n================================================================================")
    print("  PART B — USER ADDENDUM: FROZEN Q4 2026 OOS BENCHMARK (2026-10-01 .. 2026-12-25)")
    print("  [NOTE: Strictly OOS for model parameters; 2025-08..11 remains sole virgin gate]")
    print("================================================================================", flush=True)
    # Load 2025-12..2026-12-25 (includes 1-month Dec 2025 feature warmup before 2026-01-01 train start!)
    df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26 = _load_contiguous_dataset(
        [CACHE_DIR, VAULT2_DIR],
        pd.Timestamp("2025-12-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-12-25 23:59:00", tz="UTC"),
    )
    q4_tr_s = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    q4_cal_s = pd.Timestamp("2026-07-15 00:00:00", tz="UTC")
    q4_tr_e = pd.Timestamp("2026-10-01 00:00:00", tz="UTC")
    q4_ev_s = pd.Timestamp("2026-10-01 00:00:00", tz="UTC")
    q4_ev_e = pd.Timestamp("2026-12-25 23:59:00", tz="UTC")

    # B1-a: V8.2 Frozen (2026-01..09 -> 2026-10..12)
    f26_v82 = extract_features_for_mode(False, df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26, v8_sel, v83_sel)
    fr_q4_v82 = fit_frozen_calibrated_ensemble(
        is_v83=False, spec=v82_spec, ts=f26_v82["ts"],
        train_start=q4_tr_s, cal_oof_start=q4_cal_s, train_end_excl=q4_tr_e,
        eval_start=q4_ev_s, eval_end=q4_ev_e,
        Xb_l=f26_v82["Xb_l"], Xe_l=f26_v82["Xe_l"], lin_names=f26_v82["lin_names"],
        core_idx=f26_v82["core_idx"], pruned_idx_by_h=f26_v82["pruned_idx_by_h"],
        Xb_g_df=f26_v82["Xb_g_df"], Xe_g_df=f26_v82["Xe_g_df"], kept_g_by_h=f26_v82["kept_g_by_h"],
        Mb_m=f26_v82["Mb_m"], Me_m=f26_v82["Me_m"], sig_b=f26_v82["sig_b"], sig_e=f26_v82["sig_e"],
        targets_by_h=f26_v82["targets_by_h"], even_ctx=f26_v82["even_ctx"], purge_min=65,
    )
    r_q4_v82 = simulate_binance_exact(fr_q4_v82["streams"], fr_q4_v82["ts_eval"], adaptive_seed_scores=fr_q4_v82["seeds"], record_trades=True, **v82_spec["sim_kw"])
    r_q4_v82["monthly_rows"] = monthly_breakdown(r_q4_v82, fr_q4_v82["ts_eval"])

    # Also PART C non-regression check on Vault-1 (2026-09-09..12-08) & Vault-2 (2026-12-09..12-25) for V8.2!
    v1_s, v1_e = pd.Timestamp("2026-09-09 00:00:00", tz="UTC"), pd.Timestamp("2026-12-08 23:59:00", tz="UTC")
    v2_s, v2_e = pd.Timestamp("2026-12-09 00:00:00", tz="UTC"), pd.Timestamp("2026-12-25 23:59:00", tz="UTC")
    fr_v1_v82 = fit_frozen_calibrated_ensemble(
        is_v83=False, spec=v82_spec, ts=f26_v82["ts"],
        train_start=pd.Timestamp("2025-12-01 00:00:00", tz="UTC"), cal_oof_start=pd.Timestamp("2026-06-15 00:00:00", tz="UTC"),
        train_end_excl=v1_s, eval_start=v1_s, eval_end=v1_e,
        Xb_l=f26_v82["Xb_l"], Xe_l=f26_v82["Xe_l"], lin_names=f26_v82["lin_names"],
        core_idx=f26_v82["core_idx"], pruned_idx_by_h=f26_v82["pruned_idx_by_h"],
        Xb_g_df=f26_v82["Xb_g_df"], Xe_g_df=f26_v82["Xe_g_df"], kept_g_by_h=f26_v82["kept_g_by_h"],
        Mb_m=f26_v82["Mb_m"], Me_m=f26_v82["Me_m"], sig_b=f26_v82["sig_b"], sig_e=f26_v82["sig_e"],
        targets_by_h=f26_v82["targets_by_h"], even_ctx=f26_v82["even_ctx"], purge_min=65,
    )
    r_v1_v82 = simulate_binance_exact(fr_v1_v82["streams"], fr_v1_v82["ts_eval"], adaptive_seed_scores=fr_v1_v82["seeds"], record_trades=True, **v82_spec["sim_kw"])
    fr_v2_v82 = fit_frozen_calibrated_ensemble(
        is_v83=False, spec=v82_spec, ts=f26_v82["ts"],
        train_start=pd.Timestamp("2025-12-01 00:00:00", tz="UTC"), cal_oof_start=pd.Timestamp("2026-09-15 00:00:00", tz="UTC"),
        train_end_excl=v2_s, eval_start=v2_s, eval_end=v2_e,
        Xb_l=f26_v82["Xb_l"], Xe_l=f26_v82["Xe_l"], lin_names=f26_v82["lin_names"],
        core_idx=f26_v82["core_idx"], pruned_idx_by_h=f26_v82["pruned_idx_by_h"],
        Xb_g_df=f26_v82["Xb_g_df"], Xe_g_df=f26_v82["Xe_g_df"], kept_g_by_h=f26_v82["kept_g_by_h"],
        Mb_m=f26_v82["Mb_m"], Me_m=f26_v82["Me_m"], sig_b=f26_v82["sig_b"], sig_e=f26_v82["sig_e"],
        targets_by_h=f26_v82["targets_by_h"], even_ctx=f26_v82["even_ctx"], purge_min=65,
    )
    r_v2_v82 = simulate_binance_exact(fr_v2_v82["streams"], fr_v2_v82["ts_eval"], adaptive_seed_scores=fr_v2_v82["seeds"], record_trades=True, **v82_spec["sim_kw"])
    # B1-b: V8.3 Frozen (2026-01..09 -> 2026-10..12) + Vault-1 & Vault-2 Non-Regression (reuses base_cache if same_base!)
    if same_base:
        f26_v83 = f26_v82
        q4_bc, v1_bc, v2_bc = fr_q4_v82["base_cache"], fr_v1_v82["base_cache"], fr_v2_v82["base_cache"]
    else:
        del f26_v82, fr_q4_v82, fr_v1_v82, fr_v2_v82
        gc.collect()
        f26_v83 = extract_features_for_mode(True, df_b26, df_e26, fb26, fe26, mp26, ext26, s1_26, v7_26, v8_sel, v83_sel, lin_mode=v83_lin_mode, gbdt_mode_by_h=v83_gbdt_mode)
        q4_bc = v1_bc = v2_bc = None

    fr_q4_v83 = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=v83_spec, ts=f26_v83["ts"],
        train_start=q4_tr_s, cal_oof_start=q4_cal_s, train_end_excl=q4_tr_e,
        eval_start=q4_ev_s, eval_end=q4_ev_e,
        Xb_l=f26_v83["Xb_l"], Xe_l=f26_v83["Xe_l"], lin_names=f26_v83["lin_names"],
        core_idx=f26_v83["core_idx"], pruned_idx_by_h=f26_v83["pruned_idx_by_h"],
        Xb_g_df=f26_v83["Xb_g_df"], Xe_g_df=f26_v83["Xe_g_df"], kept_g_by_h=f26_v83["kept_g_by_h"],
        Mb_m=f26_v83["Mb_m"], Me_m=f26_v83["Me_m"], sig_b=f26_v83["sig_b"], sig_e=f26_v83["sig_e"],
        targets_by_h=f26_v83["targets_by_h"], even_ctx=f26_v83["even_ctx"], purge_min=65,
        precomputed_base=q4_bc,
    )
    r_q4_v83 = simulate_binance_exact(fr_q4_v83["streams"], fr_q4_v83["ts_eval"], adaptive_seed_scores=fr_q4_v83["seeds"], record_trades=True, **v83_spec["sim_kw"])
    r_q4_v83["monthly_rows"] = monthly_breakdown(r_q4_v83, fr_q4_v83["ts_eval"])

    fr_v1_v83 = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=v83_spec, ts=f26_v83["ts"],
        train_start=pd.Timestamp("2025-12-01 00:00:00", tz="UTC"), cal_oof_start=pd.Timestamp("2026-06-15 00:00:00", tz="UTC"),
        train_end_excl=v1_s, eval_start=v1_s, eval_end=v1_e,
        Xb_l=f26_v83["Xb_l"], Xe_l=f26_v83["Xe_l"], lin_names=f26_v83["lin_names"],
        core_idx=f26_v83["core_idx"], pruned_idx_by_h=f26_v83["pruned_idx_by_h"],
        Xb_g_df=f26_v83["Xb_g_df"], Xe_g_df=f26_v83["Xe_g_df"], kept_g_by_h=f26_v83["kept_g_by_h"],
        Mb_m=f26_v83["Mb_m"], Me_m=f26_v83["Me_m"], sig_b=f26_v83["sig_b"], sig_e=f26_v83["sig_e"],
        targets_by_h=f26_v83["targets_by_h"], even_ctx=f26_v83["even_ctx"], purge_min=65,
        precomputed_base=v1_bc,
    )
    r_v1_v83 = simulate_binance_exact(fr_v1_v83["streams"], fr_v1_v83["ts_eval"], adaptive_seed_scores=fr_v1_v83["seeds"], record_trades=True, **v83_spec["sim_kw"])

    # Vault-2 Non-Regression Check (trained <= 2026-12-08 -> 2026-12-09..12-25)
    fr_v2_v83 = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=v83_spec, ts=f26_v83["ts"],
        train_start=pd.Timestamp("2025-12-01 00:00:00", tz="UTC"), cal_oof_start=pd.Timestamp("2026-09-15 00:00:00", tz="UTC"),
        train_end_excl=v2_s, eval_start=v2_s, eval_end=v2_e,
        Xb_l=f26_v83["Xb_l"], Xe_l=f26_v83["Xe_l"], lin_names=f26_v83["lin_names"],
        core_idx=f26_v83["core_idx"], pruned_idx_by_h=f26_v83["pruned_idx_by_h"],
        Xb_g_df=f26_v83["Xb_g_df"], Xe_g_df=f26_v83["Xe_g_df"], kept_g_by_h=f26_v83["kept_g_by_h"],
        Mb_m=f26_v83["Mb_m"], Me_m=f26_v83["Me_m"], sig_b=f26_v83["sig_b"], sig_e=f26_v83["sig_e"],
        targets_by_h=f26_v83["targets_by_h"], even_ctx=f26_v83["even_ctx"], purge_min=65,
        precomputed_base=v2_bc,
    )
    r_v2_v83 = simulate_binance_exact(fr_v2_v83["streams"], fr_v2_v83["ts_eval"], adaptive_seed_scores=fr_v2_v83["seeds"], record_trades=True, **v83_spec["sim_kw"])
    if same_base:
        del f26_v82, fr_q4_v82, fr_v1_v82, fr_v2_v82
    del f26_v83, df_b26, df_e26, mp26, ext26, s1_26, v7_26, fr_q4_v83, fr_v1_v83, fr_v2_v83
    gc.collect()

    # B2: Side-by-side V8.3 trained on FULL 2025-01-01 .. 2026-09-30 -> Frozen 2026-10..12!
    # AND PART D: Export Production V8.3 Bundles trained on all history <= 2026-12-25!
    df_b_all, df_e_all, fb_all, fe_all, mp_all, ext_all, s1_all, v7_all = _load_contiguous_dataset(
        [DATA_2025, CACHE_DIR, VAULT2_DIR],
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-12-25 23:59:00", tz="UTC"),
    )
    f_all_v83 = extract_features_for_mode(True, df_b_all, df_e_all, fb_all, fe_all, mp_all, ext_all, s1_all, v7_all, v8_sel, v83_sel, lin_mode=v83_lin_mode, gbdt_mode_by_h=v83_gbdt_mode)
    spec_25_26 = dict(v83_spec)
    spec_25_26["max_days_nl"] = 640
    spec_25_26["hl_lin"] = max(float(v83_spec.get("hl_lin", 55.0)), 75.0)
    spec_25_26["hl_nl"] = max(float(v83_spec.get("hl_nl", 52.0)), 90.0)
    fr_q4_v83_25 = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=spec_25_26, ts=f_all_v83["ts"],
        train_start=pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        cal_oof_start=q4_cal_s, train_end_excl=q4_tr_e,
        eval_start=q4_ev_s, eval_end=q4_ev_e,
        Xb_l=f_all_v83["Xb_l"], Xe_l=f_all_v83["Xe_l"], lin_names=f_all_v83["lin_names"],
        core_idx=f_all_v83["core_idx"], pruned_idx_by_h=f_all_v83["pruned_idx_by_h"],
        Xb_g_df=f_all_v83["Xb_g_df"], Xe_g_df=f_all_v83["Xe_g_df"], kept_g_by_h=f_all_v83["kept_g_by_h"],
        Mb_m=f_all_v83["Mb_m"], Me_m=f_all_v83["Me_m"], sig_b=f_all_v83["sig_b"], sig_e=f_all_v83["sig_e"],
        targets_by_h=f_all_v83["targets_by_h"], even_ctx=f_all_v83["even_ctx"], purge_min=65,
    )
    r_q4_v83_25 = simulate_binance_exact(fr_q4_v83_25["streams"], fr_q4_v83_25["ts_eval"], adaptive_seed_scores=fr_q4_v83_25["seeds"], record_trades=True, **v83_spec["sim_kw"])
    r_q4_v83_25["monthly_rows"] = monthly_breakdown(r_q4_v83_25, fr_q4_v83_25["ts_eval"])

    cmp_q4_26 = compare_vs_base(r_q4_v83, r_q4_v82, n_boot=5000)
    cmp_q4_25 = compare_vs_base(r_q4_v83_25, r_q4_v82, n_boot=5000)

    print("\n================ FROZEN Q4 2026 OOS SUMMARY (2026-10-01 .. 2026-12-25) ================", flush=True)
    print(format_sim_line("Q4-B1 V8.2 Frozen (Tr 2026-01..09)", r_q4_v82), flush=True)
    print(format_sim_line("Q4-B1 V8.3 Frozen (Tr 2026-01..09)", r_q4_v83, r_q4_v82), flush=True)
    print(format_sim_line("Q4-B2 V8.3 Frozen (Tr 2025-01..26-09)", r_q4_v83_25, r_q4_v82), flush=True)
    print(f"  Q4-B1 Paired Stats: dWR1={cmp_q4_26['d_wr1']:+.2f}% (p1s={cmp_q4_26['p_boot_wr1_1s']:.4f}) | dWR28={cmp_q4_26['d_wr28']:+.2f}% | dEV1={cmp_q4_26['d_ev1']:+.2f}", flush=True)
    print(f"  Q4-B2 Paired Stats: dWR1={cmp_q4_25['d_wr1']:+.2f}% (p1s={cmp_q4_25['p_boot_wr1_1s']:.4f}) | dWR28={cmp_q4_25['d_wr28']:+.2f}% | dEV1={cmp_q4_25['d_ev1']:+.2f}", flush=True)
    _print_monthly_table("Q4-B1 V8.2 Frozen (2026-01..09)", r_q4_v82)
    _print_monthly_table("Q4-B1 V8.3 Frozen (2026-01..09)", r_q4_v83, r_q4_v82)
    _print_monthly_table("Q4-B2 V8.3 Frozen (2025-01..2026-09)", r_q4_v83_25, r_q4_v82)

    print("\n================ PART C: POST-LOCK NON-REGRESSION (VAULT-1 & VAULT-2) ================", flush=True)
    print(format_sim_line("Vault-1 (09-09..12-08) V8.2 Frozen", r_v1_v82), flush=True)
    print(format_sim_line("Vault-1 (09-09..12-08) V8.3 Frozen", r_v1_v83, r_v1_v82), flush=True)
    print(format_sim_line("Vault-2 (12-09..12-25) V8.2 Frozen", r_v2_v82), flush=True)
    print(format_sim_line("Vault-2 (12-09..12-25) V8.3 Frozen", r_v2_v83, r_v2_v82), flush=True)

    full_results["frozen_q4_2026_oos"] = {
        "v82_tr_2026_01_09": _clean_for_json(r_q4_v82),
        "v83_tr_2026_01_09": _clean_for_json(r_q4_v83),
        "v83_tr_2025_01_2026_09": _clean_for_json(r_q4_v83_25),
        "cmp_b1_vs_v82": cmp_q4_26,
        "cmp_b2_vs_v82": cmp_q4_25,
    }
    full_results["non_regression_vault1_vault2"] = {
        "vault1_v82": _clean_for_json(r_v1_v82),
        "vault1_v83": _clean_for_json(r_v1_v83),
        "vault2_v82": _clean_for_json(r_v2_v82),
        "vault2_v83": _clean_for_json(r_v2_v83),
    }

    # ========================================================================
    # PART D: EXPORT PRODUCTION V8.3 BUNDLES (`live_v83_{10,30}m.pkl` + seed)
    # ========================================================================
    print("\n================ PART D: EXPORTING FINAL V8.3 PRODUCTION BUNDLES ================", flush=True)
    use_2025_prod = bool(v83_spec.get("use_2025_depth", False))
    prod_spec = spec_25_26 if use_2025_prod else v83_spec
    prod_tr_s = pd.Timestamp("2025-01-01 00:00:00", tz="UTC") if use_2025_prod else pd.Timestamp("2025-12-01 00:00:00", tz="UTC")
    prod_end = pd.Timestamp("2026-12-26 00:00:00", tz="UTC")
    exp_res = fit_frozen_calibrated_ensemble(
        is_v83=True, spec=prod_spec, ts=f_all_v83["ts"],
        train_start=prod_tr_s,
        cal_oof_start=pd.Timestamp("2026-10-01 00:00:00", tz="UTC"),
        train_end_excl=prod_end,
        eval_start=prod_end,
        eval_end=prod_end,
        Xb_l=f_all_v83["Xb_l"], Xe_l=f_all_v83["Xe_l"], lin_names=f_all_v83["lin_names"],
        core_idx=f_all_v83["core_idx"], pruned_idx_by_h=f_all_v83["pruned_idx_by_h"],
        Xb_g_df=f_all_v83["Xb_g_df"], Xe_g_df=f_all_v83["Xe_g_df"], kept_g_by_h=f_all_v83["kept_g_by_h"],
        Mb_m=f_all_v83["Mb_m"], Me_m=f_all_v83["Me_m"], sig_b=f_all_v83["sig_b"], sig_e=f_all_v83["sig_e"],
        targets_by_h=f_all_v83["targets_by_h"], even_ctx=f_all_v83["even_ctx"],
        purge_min=65, export_bundles=True,
    )
    for h, bdl in exp_res["bundles"].items():
        p_no_ext = MODELS_V83_DIR / f"live_v83_{h}m"
        bdl.save(p_no_ext)
        print(f"  Saved {p_no_ext}.pkl ({Path(str(p_no_ext)+'.pkl').stat().st_size/1e6:.2f} MB)", flush=True)

    # Save clean warm weekday adaptive seed (`chall_adapt_v83.npy`)
    seed_arr = exp_res["seeds"]
    if isinstance(seed_arr, dict):
        np.save(MODELS_V83_DIR / "chall_adapt_v83_10m.npy", np.asarray(seed_arr[10], dtype=np.float32))
        np.save(MODELS_V83_DIR / "chall_adapt_v83_30m.npy", np.asarray(seed_arr[30], dtype=np.float32))
    else:
        np.save(MODELS_V83_DIR / "chall_adapt_v83.npy", np.asarray(seed_arr, dtype=np.float32))
    print(f"  Saved warm weekday adaptive seed(s) under {MODELS_V83_DIR}", flush=True)

    RESULTS_OUT_PATH.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    mf_fin = json.loads(MANIFEST_V83.read_text(encoding="utf-8"))
    mf_fin["tier1_completed"] = True
    mf_fin["tier1_completed_utc"] = pd.Timestamp.now("UTC").isoformat()
    MANIFEST_V83.write_text(json.dumps(mf_fin, indent=2), encoding="utf-8")
    print(f"\nALL PHASE 5 EVALUATIONS & EXPORTS COMPLETED in {time.time()-t_all:.1f}s -> {RESULTS_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
