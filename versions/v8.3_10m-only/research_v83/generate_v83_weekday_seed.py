"""
Generate Pure-Weekday Horizon-Matched V8.3 Adaptive Threshold Seed (`python_v83_adaptive_confs_1m.npy`).

Strictly obeys User Requirement #5 AND guarantees exact calibration parity with the exported
`live_v83_{10,30}m.pkl` bundles:
  1. Uses strictly OUT-OF-SAMPLE base-head predictions (`q4_b1_base_cache.pkl`, base heads trained
     strictly `<= 2026-09-30`, ZERO in-sample base-head confidence inflation!).
  2. Scores those OOS base logits through the **ACTUAL EXPORTED `live_v83_{10,30}m.pkl`** scalers
     and Q4-calibrated meta-labelers (fixing the `+0.91%` threshold mismatch caused by scoring with
     a stale Sep-30 summer-calibrated meta-labeler, which would otherwise starve live trades by ~48%
     during the first 24–48h!).
  3. Strictly filters to pure active Binance weekdays (`Mon..Fri`, excluding Sat/Sun weekend halt,
     daily `00/08/16 UTC` funding blackout, and Friday expiry cutoff via `compute_schedule_masks`).
  4. Matches exact deployment horizon (`10m-ONLY` by default: 2 interleaved streams `[BTC 10m, ETH 10m]`
     over the last 48 active weekday hours = `2880 * 2 = 5760` float32 scores).
  5. Saves to `research_v83/models_v83_challenger/python_v83_adaptive_confs_1m.npy` and audits every
     invariant (`0` weekend/blackout/Fri-cutoff/NaN rows, bit-exact parity vs `predict_calibrated_prob`,
     and startup threshold alignment against full-Q4 OOS reference).
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"<repo-root>")
for p in (PROJ_DIR, PROJ_DIR / "research_v8", PROJ_DIR / "research_v82", PROJ_DIR / "research_v83"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import CACHE_DIR
from features_v8 import build_v8_gbdt_features
from run_v83_tier1_virgin_vault import MODELS_V83_DIR, VAULT2_DIR, _load_contiguous_dataset
from sim_binance_exact import compute_schedule_masks
from v83_model_bundle import V83SuperEnsemble

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
Q4_BASE_CACHE_PKL = V83_CACHE / "q4_b1_base_cache.pkl"


def _score_bundle_vectorized(
    mdl: V83SuperEnsemble,
    other_mdl: V83SuperEnsemble,
    pr: dict,
    ev_ctx: dict[str, dict[str, np.ndarray]],
    idx_in_pred: np.ndarray,
    idx_in_ctx: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vectorized exact mirror-antisymmetric confidence scoring using exported `V83SuperEnsemble`."""
    h = int(mdl.horizon)
    other_h = 30 if h == 10 else 10
    z_l, z_n, z_d, sh_d = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
    for hh, mm in ((h, mdl), (other_h, other_mdl)):
        for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
            heads = {k: pr[hh][k][sk][idx_in_pred] for k in mm.head_weights if mm.head_weights[k] > 0.0}
            zl, zn, zd, sh = mm.combine_components(heads, symbol=sym)
            z_l[hh][sk], z_n[hh][sk], z_d[hh][sk], sh_d[hh][sk] = zl, zn, zd, sh

    def _lgt(p):
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(pc / (1.0 - pc))

    def _sig(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def _blend_nl_vec(p_lr, nl_obj, X_mat, nl_w):
        if nl_obj is None or nl_w <= 0.0:
            return np.clip(p_lr, 0.50, 0.98)
        if isinstance(nl_obj, tuple) and len(nl_obj) == 5:
            gm, g_mu, g_sd, l_mu, l_sd = nl_obj
            p_nl = gm.booster_.predict(X_mat)
            ll = _lgt(p_lr)
            lg = _lgt(p_nl)
            lg_m = ((lg - float(g_mu)) / max(float(g_sd), 1e-6)) * float(l_sd) + float(l_mu)
            return np.clip(_sig((1.0 - nl_w) * ll + nl_w * lg_m), 0.50, 0.98)
        return np.clip((1.0 - nl_w) * p_lr + nl_w * nl_obj.booster_.predict(X_mat), 0.50, 0.98)

    confs_by_sym: dict[str, np.ndarray] = {}
    nl_w = float(getattr(mdl, "meta_nl_weight", 0.0))
    alpha = float(getattr(mdl, "meta_blend_alpha", 0.50))
    clf_pe, mu_pe, sd_pe = mdl.meta_pure_epi
    clf_s, mu_s, sd_s = mdl.meta_slip
    sd_d_10 = {sk: float(mdl.z_dual_std_by_sym[sym] if h == 10 else other_mdl.z_dual_std_by_sym[sym]) for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT"))}
    sd_d_30 = {sk: float(mdl.z_dual_std_by_sym[sym] if h == 30 else other_mdl.z_dual_std_by_sym[sym]) for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT"))}

    for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
        osk = "E" if sk == "B" else "B"
        osym = "ETHUSDT" if sym == "BTCUSDT" else "BTCUSDT"
        em, eg = mdl.epistemic_multiplier(z_l[h][sk], z_n[h][sk], symbol=sym)
        vm = np.nan_to_num(pr[h]["vol_mult"][sk][idx_in_pred].astype(np.float64), nan=1.0)
        zf = (z_d[h][sk] + float(mdl.xh_cross_weight) * np.nan_to_num(z_d[other_h][sk], nan=0.0)) * em * vm
        z_sd = float(mdl.z_scale_std_by_sym.get(sym, mdl.z_scale_std))
        zu = zf / max(z_sd, 1e-6)
        abs_zu = np.abs(zu)
        sgn = np.where(zu > 0.0, 1.0, -1.0)

        fmat = np.column_stack([np.nan_to_num(v, nan=0.0) for v in sh_d[h][sk].values()])
        fam_cv = np.clip(np.std(fmat, axis=1) / (np.abs(np.mean(fmat, axis=1)) + 0.30), 0.0, 5.0)
        fam_ag = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
        eg_c = np.clip(np.nan_to_num(eg, nan=0.0), 0.0, 5.0)
        xh10 = np.clip(sgn * np.nan_to_num(z_d[10][sk] / max(sd_d_10[sk], 1e-6), nan=0.0), -5.0, 5.0)
        xh30 = np.clip(sgn * np.nan_to_num(z_d[30][sk] / max(sd_d_30[sk], 1e-6), nan=0.0), -5.0, 5.0)
        xh_o = xh30 if h == 10 else xh10
        xas = np.clip(sgn * np.nan_to_num(z_d[h][osk] / max(float(mdl.z_dual_std_by_sym[osym]), 1e-6), nan=0.0), -5.0, 5.0)
        sp_c = np.clip(np.nan_to_num(ev_ctx[sk]["spoof"][idx_in_ctx].astype(np.float64), nan=0.0), 0.0, 4.0)
        is_eth_v = np.full(len(zu), 1.0 if sk == "E" else 0.0, dtype=np.float64)

        if getattr(mdl, "collinearity_free_meta", False):
            pe_mat = np.column_stack([abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag, eg_c, xh_o, xas, sp_c, is_eth_v])
        else:
            pe_mat = np.column_stack([abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag, eg_c, xh10, xh30, xas, sp_c])

        c_iv = np.clip(np.nan_to_num(ev_ctx[sk]["iv_rv"][idx_in_ctx].astype(np.float64), nan=0.0), -2.0, 2.5)
        c_ls = np.clip(np.nan_to_num(ev_ctx[sk]["log_sig10"][idx_in_ctx].astype(np.float64), nan=-7.0), -10.0, -3.0)
        sl_mat = np.column_stack([pe_mat, c_iv, c_ls])

        p_pe_lr = clf_pe.predict_proba(np.clip((pe_mat - mu_pe) / sd_pe, -5.0, 5.0))[:, 1]
        pw_pe = _blend_nl_vec(p_pe_lr, getattr(mdl, "meta_pure_epi_nl", None), pe_mat, nl_w)
        p_s_lr = clf_s.predict_proba(np.clip((sl_mat - mu_s) / sd_s, -5.0, 5.0))[:, 1]
        pw_s = _blend_nl_vec(p_s_lr, getattr(mdl, "meta_slip_nl", None), sl_mat, nl_w)
        pw = np.where(abs_zu < 1e-12, 0.5, (1.0 - alpha) * pw_pe + alpha * pw_s)
        confs_by_sym[sym] = pw.astype(np.float64)

    return confs_by_sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="10", help="Comma-separated deployment horizons, e.g. '10' or '10,30'")
    ap.add_argument("--window-hours", type=int, default=48)
    ap.add_argument("--target-daily", type=int, default=35)
    ap.add_argument("--min-threshold", type=float, default=0.590)
    ap.add_argument("--out", default=str(MODELS_V83_DIR / "python_v83_adaptive_confs_1m.npy"))
    args = ap.parse_args()

    horizons = sorted({int(x.strip()) for x in args.horizons.split(",") if x.strip()})
    if not Q4_BASE_CACHE_PKL.exists():
        raise FileNotFoundError(f"Missing {Q4_BASE_CACHE_PKL}. Run audit_v83_granular_addendum.py --q4 first!")

    m10 = V83SuperEnsemble.load(MODELS_V83_DIR / "live_v83_10m")
    m30 = V83SuperEnsemble.load(MODELS_V83_DIR / "live_v83_30m")
    models = {10: m10, 30: m30}

    with open(Q4_BASE_CACHE_PKL, "rb") as f:
        base_cache = pickle.load(f)
    pr = base_cache["pred_raw"]

    # Load 2026-09-10..2026-12-25 (10d warmup before 2026-09-21 pred_mask start)
    df_b, df_e, fb, fe, mp, ext, s1, v7 = _load_contiguous_dataset(
        [CACHE_DIR, VAULT2_DIR],
        pd.Timestamp("2026-09-10 00:00:00", tz="UTC"),
        pd.Timestamp("2026-12-25 23:59:00", tz="UTC"),
    )
    ts_all = pd.DatetimeIndex(df_b["timestamp_utc"])
    pred_mask = (ts_all >= pd.Timestamp("2026-09-21 00:00:00", tz="UTC")) & (ts_all <= pd.Timestamp("2026-12-25 23:59:00", tz="UTC"))
    ts_pred = ts_all[pred_mask]
    assert len(ts_pred) == len(pr[10]["bohn_full"]["B"]), f"Timestamp alignment mismatch: {len(ts_pred)} vs {len(pr[10]['bohn_full']['B'])}"

    Xbg = build_v8_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xeg = build_v8_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    ev_ctx = {
        "B": {
            "spoof": Xbg["sym_spoof_abs10"].values.astype(np.float32),
            "iv_rv": Xbg["sym_v8_iv_rv_ratio"].values.astype(np.float32),
            "log_sig10": Xbg["sym_log_sig10"].values.astype(np.float32),
        },
        "E": {
            "spoof": Xeg["sym_spoof_abs10"].values.astype(np.float32),
            "iv_rv": Xeg["sym_v8_iv_rv_ratio"].values.astype(np.float32),
            "log_sig10": Xeg["sym_log_sig10"].values.astype(np.float32),
        },
    }

    q4_mask_all = (ts_all >= pd.Timestamp("2026-10-01 00:00:00", tz="UTC")) & (ts_all <= pd.Timestamp("2026-12-25 23:59:00", tz="UTC"))
    ts_q4 = ts_all[q4_mask_all]
    sess_open, h_open, _ = compute_schedule_masks(ts_q4, horizons, weekend_halt=True, funding_blackout=True)

    active_mask = sess_open.copy()
    for h in horizons:
        active_mask &= h_open[h]
    active_ts = ts_q4[active_mask]
    assert not (active_ts.weekday >= 5).any(), "Weekend timestamp leaked into adaptive seed!"
    assert not (((active_ts.hour % 8) == 0) & (active_ts.minute == 0)).any(), "8h funding blackout leaked into adaptive seed!"
    for h in horizons:
        fri_cut = (active_ts.weekday == 4) & ((active_ts.hour * 60 + active_ts.minute + h) > 1440)
        assert not fri_cut.any(), f"Friday expiry cutoff leaked for {h}m!"

    idx_in_pred = ts_pred.get_indexer(active_ts)
    idx_in_ctx = ts_all.get_indexer(active_ts)
    assert np.all(idx_in_pred >= 0) and np.all(idx_in_ctx >= 0)

    cols_list = []
    for h in horizons:
        other_h = 30 if h == 10 else 10
        sc_map = _score_bundle_vectorized(models[h], models[other_h], pr, ev_ctx, idx_in_pred, idx_in_ctx)
        cols_list.append(sc_map["BTCUSDT"])
        cols_list.append(sc_map["ETHUSDT"])

    n_streams = len(cols_list)
    assert n_streams == 2 * len(horizons), f"Unexpected stream count: {n_streams}"
    confs_mat = np.column_stack(cols_list)
    finite_rows = np.all(np.isfinite(confs_mat), axis=1)
    confs_mat = confs_mat[finite_rows]
    active_ts = active_ts[finite_rows]
    idx_in_pred = idx_in_pred[finite_rows]
    idx_in_ctx = idx_in_ctx[finite_rows]

    # Spot-check vectorized scoring bit-exact vs scalar `mdl.predict_calibrated_prob` on 20 tail rows!
    max_scalar_diff = 0.0
    for r_i in range(len(confs_mat) - 20, len(confs_mat)):
        p_pr = int(idx_in_pred[r_i])
        p_cx = int(idx_in_ctx[r_i])
        z_l_s, z_n_s, z_d_s, sh_s = {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}, {10: {}, 30: {}}
        for hh in (10, 30):
            mm = models[hh]
            for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
                hd = {k: np.array([pr[hh][k][sk][p_pr]]) for k in mm.head_weights if mm.head_weights[k] > 0.0}
                zl, zn, zd, sh = mm.combine_components(hd, symbol=sym)
                z_l_s[hh][sk], z_n_s[hh][sk], z_d_s[hh][sk], sh_s[hh][sk] = float(zl[0]), float(zn[0]), float(zd[0]), sh
        col_i = 0
        for h in horizons:
            mm = models[h]
            other_h = 30 if h == 10 else 10
            for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
                osk = "E" if sk == "B" else "B"
                osym = "ETHUSDT" if sym == "BTCUSDT" else "BTCUSDT"
                em, eg = mm.epistemic_multiplier(np.array([z_l_s[h][sk]]), np.array([z_n_s[h][sk]]), symbol=sym)
                vm = float(np.nan_to_num(pr[h]["vol_mult"][sk][p_pr], nan=1.0))
                zf = (z_d_s[h][sk] + float(mm.xh_cross_weight) * z_d_s[other_h][sk]) * float(em[0]) * vm
                p_sc = mm.predict_calibrated_prob(
                    zf, float(eg[0]), sh_s[h][sk], symbol=sym,
                    xh_10_n=z_d_s[10][sk] / float(m10.z_dual_std_by_sym[sym]),
                    xh_30_n=z_d_s[30][sk] / float(m30.z_dual_std_by_sym[sym]),
                    xasset_n=z_d_s[h][osk] / float(mm.z_dual_std_by_sym[osym]),
                    spoof=float(ev_ctx[sk]["spoof"][p_cx]),
                    iv_rv=float(ev_ctx[sk]["iv_rv"][p_cx]),
                    log_sig=float(ev_ctx[sk]["log_sig10"][p_cx]),
                )
                max_scalar_diff = max(max_scalar_diff, abs(max(p_sc, 1.0 - p_sc) - float(confs_mat[r_i, col_i])))
                col_i += 1
    assert max_scalar_diff < 1e-10, f"Scalar vs vectorized mismatch: {max_scalar_diff}"

    n_min_need = int(round((args.window_hours / 24.0) * 1440))
    tail_mat = confs_mat[-n_min_need:]
    tail_ts = active_ts[-n_min_need:]
    seed_arr = tail_mat.reshape(-1).astype(np.float32)  # exact minute-interleaved [BTC, ETH] order!

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, seed_arr)

    desired = args.target_daily * (len(seed_arr) / float(1440 * n_streams))
    q = max(0.0, min(0.9999, 1.0 - desired / float(len(seed_arr))))
    raw_thr = float(np.quantile(seed_arr, q))
    eff_thr = max(float(args.min_threshold), raw_thr)

    all_oos = confs_mat.reshape(-1)
    q_all = float(np.quantile(all_oos, q))

    print("=== Pure-Weekday Horizon-Matched V8.3 Adaptive Seed Generated (Exported live_v83 Meta Calibrated) ===", flush=True)
    print(f"  Output Path   : {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    print(f"  Horizons      : {horizons} ({n_streams} streams, window={args.window_hours}h -> {len(seed_arr)} scores)", flush=True)
    print(f"  UTC Span      : {tail_ts[0].isoformat()} .. {tail_ts[-1].isoformat()} ({len(tail_ts)} active mins)", flush=True)
    print(f"  Guards Audit  : weekend_rows=0, blackout_rows=0, fri_cutoff_rows=0, nan_rows={int(np.isnan(seed_arr).sum())}, scalar_parity={max_scalar_diff:.2e}", flush=True)
    print(
        f"  Seed Quantiles: mean={seed_arr.mean():.4f} p50={np.quantile(seed_arr,0.50):.4f} "
        f"p90={np.quantile(seed_arr,0.90):.4f} p95={np.quantile(seed_arr,0.95):.4f} "
        f"p98={np.quantile(seed_arr,0.98):.4f} p99={np.quantile(seed_arr,0.99):.4f} max={seed_arr.max():.4f}",
        flush=True,
    )
    print(
        f"  Startup Thr   : target={args.target_daily}/d (q={q:.5f}) -> raw_seed_thr={raw_thr*100:.2f}% "
        f"| floor={args.min_threshold*100:.2f}% -> eff_thr={eff_thr*100:.2f}% (full-Q4 OOS ref raw_thr={q_all*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
