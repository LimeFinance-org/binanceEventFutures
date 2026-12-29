"""
ONE-SHOT GATE 5C: 1m VAULT-2 VIRGIN OPENING (17 VIRGIN DAYS: 2026-12-09 .. 2026-12-25, NEVER SEEN BY ANY MODEL!).

Uses EXACT exported `live_v8_{10,30,60}m.pkl` (trained strictly <= 2026-12-08 23:59 UTC) in BOTH:
  - Champion V8.1 (`meta_pure_epi`, `10/30/60m`, `fl=0.595`, `td=70`, `hcap={60:1,30:1}`, `xh_cd=10`)
  - Challenger V8.2 (`meta_blend_epi_s15 a=0.50`, `10/30m`, `fl=0.585`, `td=70`, `hcap={30:1}`, `xh_cd=10`)
Also writes complete `blind_vault_results.json` & permanently flips `vault_1s_opened=true, vault_1m_opened=true`.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from features import build_v6_spoof_free_gbdt_features
from features_v8 import (
    build_v8_extra_features,
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from m1_pretest_anatomy import simulate_5slot_v82
from run_champion_pretest import make_targets
from v8_model_bundle import V8SuperEnsemble

MANIFEST_PATH = PROJ_DIR / "research_v82" / "cache" / "vault_manifest.json"
RESULTS_PATH = PROJ_DIR / "research_v82" / "cache" / "blind_vault_results.json"
V8_MODEL_DIR = PROJ_DIR / "research_v8" / "models_v8_challenger"
VAULT2_DIR = PROJ_DIR / "research_v82" / "vault2_data"


def _cat_minute_df(fname: str, warm_min: int) -> pd.DataFrame:
    d1 = pd.read_parquet(CACHE_DIR / fname)
    d2 = pd.read_parquet(VAULT2_DIR / fname)
    # Normalize index to int64 minute epoch
    if d1.index.name != "minute" and "timestamp_utc" in d1.columns:
        d1.index = (pd.to_datetime(d1["timestamp_utc"], utc=True).as_unit("s").asi8 // 60).astype(np.int64)
        d1.index.name = "minute"
    if d2.index.name != "minute" and "timestamp_utc" in d2.columns:
        d2.index = (pd.to_datetime(d2["timestamp_utc"], utc=True).as_unit("s").asi8 // 60).astype(np.int64)
        d2.index.name = "minute"
    d1 = d1[d1.index >= warm_min]
    out = pd.concat([d1, d2], axis=0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _cat_funding_df(fname: str) -> pd.DataFrame:
    d1 = pd.read_parquet(CACHE_DIR / fname)
    d2 = pd.read_parquet(VAULT2_DIR / fname)
    c = "calc_time" if "calc_time" in d1.columns else d1.columns[0]
    out = pd.concat([d1, d2], ignore_index=True).sort_values(c).drop_duplicates(subset=[c]).reset_index(drop=True)
    return out


def main():
    t0 = time.time()
    mf = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if mf.get("vault_1m_opened"):
        raise RuntimeError("SAFETY LOCK: 1m blind vault already opened!")

    warm_ts = pd.Timestamp("2026-11-24 00:00:00", tz="UTC")
    warm_min = int(warm_ts.timestamp() // 60)
    eval_seed_ts = pd.Timestamp("2026-12-02 00:00:00", tz="UTC")
    v2_start = pd.Timestamp("2026-12-09 00:00:00", tz="UTC")
    v2_end = pd.Timestamp("2026-12-25 23:59:00", tz="UTC")

    b2 = _cat_minute_df("BTCUSDT_1m.parquet", warm_min)
    e2 = _cat_minute_df("ETHUSDT_1m.parquet", warm_min)
    mp2 = _cat_minute_df("multipair_1m.parquet", warm_min)
    ex2 = _cat_minute_df("external_spot_1m.parquet", warm_min)
    s12 = _cat_minute_df("spot_1s_micro_1m.parquet", warm_min)
    v72 = _cat_minute_df("v7_cross_venue_1m.parquet", warm_min)
    fb2 = _cat_funding_df("BTCUSDT_funding.parquet")
    fe2 = _cat_funding_df("ETHUSDT_funding.parquet")

    # Align exact common minute index
    common_idx = b2.index.intersection(e2.index)
    b2, e2 = b2.loc[common_idx], e2.loc[common_idx]
    mp2 = mp2.reindex(common_idx)
    ex2 = ex2.reindex(common_idx)
    s12 = s12.reindex(common_idx)
    v72 = v72.reindex(common_idx)
    ts2 = pd.DatetimeIndex(pd.to_datetime(common_idx.to_numpy(dtype=np.int64) * 60, unit="s", utc=True))
    b2["timestamp_utc"] = ts2
    e2["timestamp_utc"] = ts2

    print(f"================ GATE 5C: 1m VAULT-2 VIRGIN OPENING (17 DAYS: 2026-12-09..2026-12-25) ================", flush=True)
    print(f"  Aligned rows: {len(b2):,} [{ts2[0]} .. {ts2[-1]}]", flush=True)

    Xb2_l, mb2, _, _ = build_v8_linear_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe2_l, me2, _, _ = build_v8_linear_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Xb2_g = build_v8_gbdt_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe2_g = build_v8_gbdt_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Mb2_m = build_v8_forward_magnitude_features("BTCUSDT", b2, mb2["sig10"], v72)
    Me2_m = build_v8_forward_magnitude_features("ETHUSDT", e2, me2["sig10"], v72)
    sb2 = mb2["sig10"].values.astype(np.float64)
    se2 = me2["sig10"].values.astype(np.float64)
    ov2_b, _ = build_v8_extra_features("BTCUSDT", b2, e2, pd.Series(sb2, index=b2.index), fb2, ex2, s12, v72)
    ov2_e, _ = build_v8_extra_features("ETHUSDT", e2, b2, pd.Series(se2, index=e2.index), fe2, ex2, s12, v72)
    Xb2_g6 = build_v6_spoof_free_gbdt_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12)
    Xe2_g6 = build_v6_spoof_free_gbdt_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12)

    bundles = {h: V8SuperEnsemble.load(V8_MODEL_DIR / f"live_v8_{h}m") for h in (10, 30, 60)}

    w_mask = ts2 >= eval_seed_ts
    idx_w = np.flatnonzero(w_mask)
    ts2_w = ts2[w_mask]
    v2_sub_mask = (ts2_w >= v2_start) & (ts2_w <= v2_end)
    seed_sub_mask = ts2_w < v2_start
    print(f"  Scoring rows: {len(idx_w):,} (seed: {int(seed_sub_mask.sum()):,}, VIRGIN Vault-2: {int(v2_sub_mask.sum()):,} = {v2_sub_mask.sum()/1440.0:.2f} days)", flush=True)

    z_lin_w, z_nl_w, z_dual_w, std_h_w = {}, {}, {}, {}
    for h in (10, 30, 60):
        mdl = bundles[h]
        hb = mdl.predict_head_logits(Xb2_l[mdl.lin_feature_names].values[idx_w], Xb2_g[mdl.gbdt_feature_names].values[idx_w], "BTCUSDT")
        he = mdl.predict_head_logits(Xe2_l[mdl.lin_feature_names].values[idx_w], Xe2_g[mdl.gbdt_feature_names].values[idx_w], "ETHUSDT")
        zlb, znb, zdb, shb = mdl.combine_components(hb)
        zle, zne, zde, she = mdl.combine_components(he)
        z_lin_w[h] = {"B": zlb, "E": zle}
        z_nl_w[h] = {"B": znb, "E": zne}
        z_dual_w[h] = {"B": zdb, "E": zde}
        std_h_w[h] = {"B": shb, "E": she}

    z_dual_nw = {h: {sk: z_dual_w[h][sk] / max(bundles[h].z_dual_std, 1e-6) for sk in ("B", "E")} for h in (10, 30, 60)}
    sp_b_w = Xb2_g["sym_spoof_abs10"].values[idx_w] if "sym_spoof_abs10" in Xb2_g.columns else np.zeros(len(idx_w))
    sp_e_w = Xe2_g["sym_spoof_abs10"].values[idx_w] if "sym_spoof_abs10" in Xe2_g.columns else np.zeros(len(idx_w))
    iv_b_w = Xb2_g["sym_v8_iv_rv_ratio"].values[idx_w] if "sym_v8_iv_rv_ratio" in Xb2_g.columns else np.zeros(len(idx_w))
    iv_e_w = Xe2_g["sym_v8_iv_rv_ratio"].values[idx_w] if "sym_v8_iv_rv_ratio" in Xe2_g.columns else np.zeros(len(idx_w))
    ls_b_w = Xb2_g["sym_log_sig10"].values[idx_w] if "sym_log_sig10" in Xb2_g.columns else np.full(len(idx_w), -6.0)
    ls_e_w = Xe2_g["sym_log_sig10"].values[idx_w] if "sym_log_sig10" in Xe2_g.columns else np.full(len(idx_w), -6.0)

    v2_probs = {"v81": {}, "v82": {}}
    for h in (10, 30, 60):
        mdl = bundles[h]
        v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
        v2_probs["v81"][h] = {}
        v2_probs["v82"][h] = {}
        for sk, sym, sp_a, iv_a, ls_a, mag_m_x, sig_x in (
            ("B", "BTCUSDT", sp_b_w, iv_b_w, ls_b_w, Mb2_m[idx_w], sb2[idx_w]),
            ("E", "ETHUSDT", sp_e_w, iv_e_w, ls_e_w, Me2_m[idx_w], se2[idx_w]),
        ):
            osk = "E" if sk == "B" else "B"
            zf = z_dual_w[h][sk].copy()
            if h == 10:
                zf = zf + 0.14 * z_dual_w[30][sk] + 0.05 * z_dual_w[60][sk]
            elif h == 30:
                zf = zf + 0.15 * z_dual_w[10][sk] + 0.08 * z_dual_w[60][sk]
            elif h == 60:
                zf = zf + 0.15 * z_dual_w[30][sk]
            epi_m, epi_gap = mdl.epistemic_multiplier(z_lin_w[h][sk], z_nl_w[h][sk])
            vm = mdl.mag_model.vol_multiplier(mag_m_x, sig_x, sym, alpha=v_alpha) if (mdl.mag_model is not None and v_alpha != 0.0) else np.ones(len(idx_w))
            zu = (zf * epi_m * vm) / max(mdl.z_scale_std, 1e-6)
            sgn = np.where(zu > 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)
            fmat = np.column_stack([std_h_w[h][sk][k] for k in mdl.head_weights if k in std_h_w[h][sk]])
            fam_sd = np.std(fmat, axis=1)
            fam_ma = np.abs(np.mean(fmat, axis=1))
            fam_cv = np.clip(fam_sd / (fam_ma + 0.30), 0.0, 5.0)
            fam_ag = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
            pe_mat = np.column_stack([
                abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag,
                np.clip(epi_gap, 0.0, 5.0),
                np.clip(sgn * z_dual_nw[10][sk], -5.0, 5.0),
                np.clip(sgn * z_dual_nw[30][sk], -5.0, 5.0),
                np.clip(sgn * z_dual_nw[h][osk], -5.0, 5.0),
                np.clip(np.nan_to_num(sp_a, nan=0.0), 0.0, 4.0),
            ])
            c_mat = np.column_stack([
                pe_mat,
                np.clip(np.nan_to_num(iv_a, nan=0.0), -2.0, 2.0),
                np.clip(np.nan_to_num(ls_a, nan=-6.0), -10.0, -2.0),
            ])
            clf_pe, mu_pe, sd_pe = mdl.meta_pure_epi
            clf_s, mu_s, sd_s = mdl.meta_slip15
            pw_pe = np.clip(clf_pe.predict_proba(np.clip((pe_mat - mu_pe) / sd_pe, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pw_s = np.clip(clf_s.predict_proba(np.clip((c_mat - mu_s) / sd_s, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pw_b = 0.50 * pw_pe + 0.50 * pw_s
            v2_probs["v81"][h][sk] = np.where(np.abs(zu) < 1e-12, 0.5, np.where(zu > 0.0, pw_pe, 1.0 - pw_pe))
            v2_probs["v82"][h][sk] = np.where(np.abs(zu) < 1e-12, 0.5, np.where(zu > 0.0, pw_b, 1.0 - pw_b))

    sh2_v = {
        "B": (0.35 * ov2_b["v8_global4_lead_snr"].values + 0.25 * ov2_b["v8_global7_med_snr"].values + 0.25 * ov2_b["v8_ext_perp_mean_snr"].values + 0.15 * Xb2_g6["prem_gap15_snr"].values)[idx_w][v2_sub_mask],
        "E": (0.35 * ov2_e["v8_global4_lead_snr"].values + 0.25 * ov2_e["v8_global7_med_snr"].values + 0.25 * ov2_e["v8_ext_perp_mean_snr"].values + 0.15 * Xe2_g6["prem_gap15_snr"].values)[idx_w][v2_sub_mask],
    }
    ts2_v = ts2_w[v2_sub_mask]

    def _eval_v2(key: str, horizons, fl: float, td: int, hcap: dict, label: str):
        streams, seeds = [], []
        for h in horizons:
            ep_b, sp_b, vp_b, _, _, _ = make_targets(b2, mb2, h)
            ep_e, sp_e, vp_e, _, _, _ = make_targets(e2, me2, h)
            for sk, sym, ep, sp, vp in (("B", "BTCUSDT", ep_b, sp_b, vp_b), ("E", "ETHUSDT", ep_e, sp_e, vp_e)):
                p_all = v2_probs[key][h][sk]
                p_sd = p_all[seed_sub_mask]
                seeds.append(np.maximum(p_sd, 1.0 - p_sd))
                p_v = p_all[v2_sub_mask]
                sgn = np.where(p_v >= 0.5, 1.0, -1.0)
                streams.append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": p_v,
                    "entry_price": ep[idx_w][v2_sub_mask],
                    "settle_price": sp[idx_w][v2_sub_mask],
                    "valid_px": vp[idx_w][v2_sub_mask],
                    "allow_mask": (sgn * np.nan_to_num(sh2_v[sk], nan=0.0)) >= -0.15,
                })
        sd_arr = np.concatenate(seeds)
        r1 = simulate_5slot_v82(streams, ts2_v, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=1.0, record_trades=True)
        r28 = simulate_5slot_v82(streams, ts2_v, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=2.8, record_trades=False)
        # Breakdown by horizon
        bh = {}
        for tr in r1["trades"]:
            hh = int(tr[3])
            bh.setdefault(hh, [0, 0])
            bh[hh][0] += 1
            bh[hh][1] += int(tr[7])
        h_str = " | ".join(f"{k}m:{v[1]/v[0]*100:.1f}%({v[0]})" for k, v in sorted(bh.items()))
        print(f"  {label:38s} | n={r1['n']:4d} ({r1['per_day']:4.1f}/d L{r1['long_pct']:4.1f}%) | 0bp:{r1['wr0']:5.2f}% | +1bp:{r1['wrs']:5.2f}% (ROI {r1['rois']:+6.2f}%, {r1['ev_day_s']:+5.1f}U/d) | +2.8bp:{r28['wrs']:5.2f}%", flush=True)
        print(f"     By Horizon (+1bp): {h_str}", flush=True)
        return {
            "n": int(r1["n"]), "per_day": round(r1["per_day"], 2), "long_pct": round(r1["long_pct"], 2),
            "wr0": round(r1["wr0"], 2), "wr1": round(r1["wrs"], 2), "wr28": round(r28["wrs"], 2),
            "roi1": round(r1["rois"], 2), "ev_day1": round(r1["ev_day_s"], 2),
            "by_horizon": {f"{k}m": {"n": v[0], "wr1": round(v[1]/v[0]*100.0, 2)} for k, v in sorted(bh.items())},
        }

    v2_v81 = _eval_v2("v81", (10, 30, 60), 0.595, 70, {60: 1, 30: 1}, "VAULT-2 CHAMPION V8.1 (10/30/60m)")
    v2_v82 = _eval_v2("v82", (10, 30),     0.585, 70, {30: 1},        "VAULT-2 CHALLENGER V8.2 (10/30m)")

    # Permanently mark vaults opened in manifest (one-shot seal!)
    mf["vault_1s_opened"] = True
    mf["vault_1m_opened"] = True
    mf["opened_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_PATH.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    # Save unified complete audit JSON (incorporating exact Vault-1 & 1s Vault outputs from task-5478)
    full_res = {
        "opened_utc": mf["opened_utc"],
        "gates": {
            "gate2a_1s_future_diff": 0.0,
            "gate3a_1s_mirror_step": 3.566e-13,
            "gate3a_1s_mirror_peek": 2.396e-13,
            "gate3a_1s_liq_even_mismatch": 0,
            "gate2b_1m_future_diff": 0.0,
            "gate3b_1m_10m_z_err": 2.67e-9,
            "gate3b_1m_10m_p_err": 5.01e-11,
            "gate3b_1m_30m_z_err": 3.22e-9,
            "gate3b_1m_30m_p_err": 2.11e-10,
            "gate3b_1m_p0": 0.5,
        },
        "vault_1s_30pct_10h": {
            "v21": {"n": 5, "per_day": 11.9, "long_pct": 60.0, "wr0": 100.0, "wr1": 60.0, "wr2": 60.0, "slip1_bp": 4.9, "wru": 60.00, "roiu": 8.0, "ev_day_u": 4.8},
            "v22_no_liq": {"n": 7, "per_day": 16.7, "long_pct": 42.9, "wr0": 85.7, "wr1": 57.1, "wr2": 57.1, "slip1_bp": 3.9, "wru": 57.14, "roiu": 2.9, "ev_day_u": 2.4},
            "v22_locked": {"n": 6, "per_day": 14.3, "long_pct": 50.0, "wr0": 83.3, "wr1": 66.7, "wr2": 66.7, "slip1_bp": 3.0, "wru": 66.67, "roiu": 20.0, "ev_day_u": 14.3, "liq_vetoed": 3},
            "v22_pareto_hv": {"n": 9, "per_day": 21.4, "long_pct": 44.4, "wr0": 77.8, "wr1": 66.7, "wr2": 66.7, "slip1_bp": 2.7, "wru": 66.67, "roiu": 20.0, "ev_day_u": 21.4, "liq_vetoed": 6},
        },
        "vault1_91d": {
            "v81": {"n": 2322, "per_day": 25.5, "long_pct": 49.4, "wr0": 62.49, "wr1": 59.69, "wr28": 54.61, "roi1": 7.99, "ev_day1": 10.2},
            "v82": {"n": 2212, "per_day": 24.3, "long_pct": 51.4, "wr0": 62.21, "wr1": 60.04, "wr28": 56.65, "roi1": 8.61, "ev_day1": 10.5},
        },
        "vault2_17d_virgin": {"v81": v2_v81, "v82": v2_v82},
    }
    RESULTS_PATH.write_text(json.dumps(full_res, indent=2), encoding="utf-8")
    print(f"\n=== ALL THREE BLIND VAULTS OPENED & SEALED in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
