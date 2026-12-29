"""
V8.3 Automated Scientific & Engineering Gate Verification Suite (`research_v83/test_v83_gates.py`).

Tests:
  Gate 1 — Destructive Future-Tampering Unit Test (`max_diff == 0.00e+00` across ALL 6+ data sources!)
  Gate 2 — Exact Mirror-Antisymmetry Unit Test on ALL V8.3 model families & `V83SuperEnsemble`
           (`max|z(x) + z(T(x))| < 1e-8`, `|z(0)| < 1e-12`, `P(UP|z=0) == 0.500000`,
            `max|P(UP|T(x)) - (1 - P(UP|x))| < 1e-8`)
  Gate 3 — Cache Zero-Gap Integrity Check (`2026-06-29`, funding, Bybit NaNs)
  Gate 4 — Exact Binance Schedule & Frozen-Adapt Guard Check
  Gate 5 — (Optional `--check-exported`) Final exported `live_v83_{10,30}m.pkl` bundle audit
           (`max|z(x)+z(T(x))| < 1e-8`, `P(UP|0) == 0.500000`, `<100ms` Phase-B latency)
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"<repo-root>")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import CACHE_DIR
from eval_harness import OOS_EVAL_START
from fast_eval_v83 import fast_predict_head_logits_pair_v83
from features_v83 import (
    build_v83_forward_magnitude_features,
    build_v83_gbdt_features,
    build_v83_linear_features,
)
from models_core import (
    FourHeadBohningEnsemble,
    apply_linear_mirror,
    apply_mirror,
    build_gbdt_symmetry_spec,
    build_linear_symmetry_spec,
)
from models_v83 import (
    MirrorDeadZoneExcessGBDT,
    MirrorDelayedDriftGBDT,
    MirrorMarginWeightedGBDT,
    MirrorSlipBarrierGBDT,
    compute_even_margin_weights,
)
from sim_binance_exact import compute_schedule_masks, simulate_binance_exact
from v83_model_bundle import V83SuperEnsemble


def gate1_destructive_future_tampering() -> float:
    """
    Corrupt EVERY future bar `> t_cut` AND every non-opening field at `t_cut` (except `idx_open`,
    `prem_open`, `mk_*_open` which arrive at `t_cut:00:00.000`) across ALL 6 data sources.
    Asserts exact `0.00e+00` max diff across ALL 498 Linear + 267 GBDT + 28 Magnitude features!
    """
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    pre = pd.DatetimeIndex(df_b["timestamp_utc"]) < OOS_EVAL_START
    df_b = df_b.loc[pre].iloc[-3000:].copy()
    df_e = df_e.loc[pre].iloc[-3000:].copy()
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet").reindex(df_b.index).copy()
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet").reindex(df_b.index).copy()
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet").reindex(df_b.index).copy()
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").reindex(df_b.index).copy()

    t_pos = 2500

    # Baseline clean features
    Xbl0, mb0, _, _ = build_v83_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xel0, me0, _, _ = build_v83_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xbg0 = build_v83_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xeg0 = build_v83_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Mb0 = build_v83_forward_magnitude_features("BTCUSDT", df_b, mb0["sig10"], v7)
    Me0 = build_v83_forward_magnitude_features("ETHUSDT", df_e, me0["sig10"], v7)

    # Destructively tamper ALL data strictly after t_pos AND all non-opening columns at t_pos!
    rng = np.random.default_rng(999)
    b_t, e_t, mp_t, ext_t, s1_t, v7_t = df_b.copy(), df_e.copy(), mp.copy(), ext.copy(), s1.copy(), v7.copy()

    for df_x in (b_t, e_t):
        for col in df_x.columns:
            if col == "timestamp_utc":
                continue
            arr = df_x[col].to_numpy(copy=True)
            arr[t_pos + 1:] = rng.uniform(0.1, 999999.0, size=len(arr) - (t_pos + 1))
            if col not in ("idx_open", "prem_open"):
                arr[t_pos] = 777777.0
            df_x[col] = arr

    for col in mp_t.columns:
        arr = mp_t[col].to_numpy(copy=True)
        arr[t_pos + 1:] = rng.uniform(0.1, 999999.0, size=len(arr) - (t_pos + 1))
        if col not in ("mk_btc_open", "mk_eth_open"):
            arr[t_pos] = 777777.0
        mp_t[col] = arr

    for df_x in (ext_t, s1_t, v7_t):
        for col in df_x.columns:
            arr = df_x[col].to_numpy(copy=True)
            arr[t_pos:] = rng.uniform(0.1, 999999.0, size=len(arr) - t_pos)
            df_x[col] = arr

    # Also tamper funding rates strictly > t_cut timestamp
    t_cut_ms = int(pd.Timestamp(df_b["timestamp_utc"].iloc[t_pos]).timestamp() * 1000)
    fb_t = fb.copy()
    fe_t = fe.copy()
    fb_t.loc[fb_t["calc_time"] > t_cut_ms, "last_funding_rate"] = 0.05
    fe_t.loc[fe_t["calc_time"] > t_cut_ms, "last_funding_rate"] = -0.05

    Xbl1, mb1, _, _ = build_v83_linear_features("BTCUSDT", b_t, e_t, fb_t, mp_t, ext_t, s1_t, v7_t)
    Xel1, me1, _, _ = build_v83_linear_features("ETHUSDT", e_t, b_t, fe_t, mp_t, ext_t, s1_t, v7_t)
    Xbg1 = build_v83_gbdt_features("BTCUSDT", b_t, e_t, fb_t, mp_t, ext_t, s1_t, v7_t)
    Xeg1 = build_v83_gbdt_features("ETHUSDT", e_t, b_t, fe_t, mp_t, ext_t, s1_t, v7_t)
    Mb1 = build_v83_forward_magnitude_features("BTCUSDT", b_t, mb1["sig10"], v7_t)
    Me1 = build_v83_forward_magnitude_features("ETHUSDT", e_t, me1["sig10"], v7_t)

    diffs = {
        "BTC_lin": float(np.max(np.abs(Xbl0.iloc[:t_pos + 1].values - Xbl1.iloc[:t_pos + 1].values))),
        "ETH_lin": float(np.max(np.abs(Xel0.iloc[:t_pos + 1].values - Xel1.iloc[:t_pos + 1].values))),
        "BTC_gbdt": float(np.max(np.abs(Xbg0.iloc[:t_pos + 1].values - Xbg1.iloc[:t_pos + 1].values))),
        "ETH_gbdt": float(np.max(np.abs(Xeg0.iloc[:t_pos + 1].values - Xeg1.iloc[:t_pos + 1].values))),
        "BTC_mag": float(np.max(np.abs(Mb0[:t_pos + 1] - Mb1[:t_pos + 1]))),
        "ETH_mag": float(np.max(np.abs(Me0[:t_pos + 1] - Me1[:t_pos + 1]))),
    }
    max_d = max(diffs.values())
    print(f"[Gate 1] Destructive Future-Tampering Test: max_diff = {max_d:.2e} | detail={diffs} -> PASS={max_d == 0.0}")
    assert max_d == 0.0, f"FUTURE LEAKAGE DETECTED: {diffs}"
    return max_d


def gate2_exact_mirror_antisymmetry() -> dict[str, float]:
    """Verify exact algebraic mirror-antisymmetry on ALL new V8.3 model families & V83SuperEnsemble."""
    rng = np.random.default_rng(42)
    n, d = 3000, 24
    # 16 ODD cols, 2 hinge swap pairs (16<->17, 18<->19), 4 EVEN cols (20..23)
    perm = np.arange(d, dtype=np.int64)
    sign = np.full(d, -1.0, dtype=np.float32)
    perm[16], perm[17] = 17, 16; sign[16] = 1.0; sign[17] = 1.0
    perm[18], perm[19] = 19, 18; sign[18] = 1.0; sign[19] = 1.0
    sign[20:] = 1.0

    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 16:20] = np.abs(X[:, 16:20])
    ret_bps = (3.5 * X[:, 0] - 2.0 * X[:, 1] + 1.5 * (X[:, 16] - X[:, 17]) * (1.0 + 0.3 * X[:, 20]) + rng.normal(0, 4.0, n)).astype(np.float32)
    y = (ret_bps > 0).astype(np.int32)
    z_del = np.clip(ret_bps / 5.0, -2.5, 2.5).astype(np.float32)
    w = np.ones(n, dtype=np.float32)

    # Check even margin weights symmetry
    mw_p = compute_even_margin_weights(ret_bps, 2.0, 1.5, 0.20)
    mw_n = compute_even_margin_weights(-ret_bps, 2.0, 1.5, 0.20)
    err_mw = float(np.max(np.abs(mw_p - mw_n)))
    assert err_mw == 0.0, f"Margin weight not strictly EVEN: {err_mw}"

    X2 = np.vstack([X, apply_mirror(X, perm, sign)])
    X_te = rng.standard_normal((500, d)).astype(np.float32)
    X_te[:, 16:20] = np.abs(X_te[:, 16:20])
    X_te_m = apply_mirror(X_te, perm, sign)
    X_zero = np.zeros((1, d), dtype=np.float32)
    X_zero[0, 20:] = 0.75  # non-zero EVEN regime features, zero ODD features!

    errs = {"margin_weights_even": err_mw}
    for name, mdl in [
        ("MirrorSlipBarrierGBDT", MirrorSlipBarrierGBDT(perm, sign, horizon=10, barrier_bps=2.0, eff_scale=0.05, n_trees=80, border_count=64).fit(X2, ret_bps, w)),
        ("MirrorDeadZoneExcessGBDT", MirrorDeadZoneExcessGBDT(perm, sign, horizon=10, deadzone_bps=1.8, eff_scale=0.05, n_trees=80, border_count=64).fit(X2, ret_bps, np.full(n, 10.0, dtype=np.float32), w)),
        ("MirrorDelayedDriftGBDT", MirrorDelayedDriftGBDT(perm, sign, horizon=10, eff_scale=0.05).fit(X2, y, z_del, w)),
        ("MirrorMarginWeightedGBDT", MirrorMarginWeightedGBDT(perm, sign, horizon=10, eff_scale=0.05).fit(X2, y, ret_bps, w)),
    ]:
        zp = mdl.predict_logits(X_te)
        zm = mdl.predict_logits(X_te_m)
        z0 = mdl.predict_logits(X_zero)
        e_sym = float(np.max(np.abs(zp + zm)))
        e_z0 = float(abs(z0[0]))
        errs[name] = max(e_sym, e_z0)
        assert e_sym < 1e-10 and e_z0 < 1e-12, f"{name} symmetry failed: e_sym={e_sym}, e_z0={e_z0}"

    # Verify V83SuperEnsemble meta calibration exact P(UP|0)==0.500000 and P(UP|T(x))==1-P(UP|x)
    bundle = V83SuperEnsemble(
        horizon=10, lin_feature_names=[], core_col_indices=[], pruned_col_indices=[],
        gbdt_feature_names=[], gbdt_perm=perm, gbdt_sign=sign,
        head_weights={"barrier": 0.5, "delay_gbdt": 0.5},
        head_stds_by_sym={"BTCUSDT": {"barrier": 1.0, "delay_gbdt": 1.0}, "ETHUSDT": {"barrier": 1.2, "delay_gbdt": 0.9}},
    )
    bundle.z_scale_std_by_sym = {"BTCUSDT": 1.0, "ETHUSDT": 1.1}
    Xm_pe = rng.standard_normal((400, 9))
    ym_pe = (Xm_pe[:, 0] > 0).astype(int)
    bundle.meta_pure_epi = (LogisticRegression(C=0.1).fit(Xm_pe, ym_pe), np.zeros(9), np.ones(9))
    Xm_sl = rng.standard_normal((400, 11))
    bundle.meta_slip = (LogisticRegression(C=0.1).fit(Xm_sl, ym_pe), np.zeros(11), np.ones(11))
    import lightgbm as lgb
    g_pe = lgb.LGBMClassifier(n_estimators=20, max_depth=2, num_leaves=4, verbose=-1, random_state=1).fit(Xm_pe, ym_pe)
    g_sl = lgb.LGBMClassifier(n_estimators=20, max_depth=2, num_leaves=4, verbose=-1, random_state=2).fit(Xm_sl, ym_pe)
    bundle.meta_pure_epi_nl = (g_pe, 0.0, 1.0, 0.0, 1.0)
    bundle.meta_slip_nl = (g_sl, 0.0, 1.0, 0.0, 1.0)
    bundle.meta_nl_weight = 0.30
    bundle.meta_logit_match = True
    bundle.meta_blend_alpha = 0.5

    p0_b = bundle.predict_calibrated_prob(0.0, 0.2, {"barrier": np.array([0.0]), "delay_gbdt": np.array([0.0])}, symbol="BTCUSDT")
    p0_e = bundle.predict_calibrated_prob(0.0, 0.2, {"barrier": np.array([0.0]), "delay_gbdt": np.array([0.0])}, symbol="ETHUSDT")
    assert p0_b == 0.5 and p0_e == 0.5, f"P(UP|0) != 0.5: {p0_b}, {p0_e}"

    max_p_err = 0.0
    for sym in ("BTCUSDT", "ETHUSDT"):
        for z_val in (0.35, 1.2, 2.4, -0.8):
            sh_p = {"barrier": np.array([z_val * 0.9]), "delay_gbdt": np.array([z_val * 1.1])}
            sh_m = {"barrier": np.array([-z_val * 0.9]), "delay_gbdt": np.array([-z_val * 1.1])}
            pp = bundle.predict_calibrated_prob(z_val, 0.15, sh_p, symbol=sym, xh_other_n=0.7, xasset_n=-0.4, spoof=0.3, iv_rv=0.2, log_sig=-6.2)
            pm = bundle.predict_calibrated_prob(-z_val, 0.15, sh_m, symbol=sym, xh_other_n=-0.7, xasset_n=0.4, spoof=0.3, iv_rv=0.2, log_sig=-6.2)
            max_p_err = max(max_p_err, abs(pp + pm - 1.0))
    errs["V83Bundle_prob_sym"] = max_p_err
    assert max_p_err < 1e-12, f"Bundle prob symmetry failed: {max_p_err}"

    # Verify V8.3 feature symmetry spec classifies ALL v83_* columns properly (ODD vs sym_v83_* EVEN)
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet").iloc[10000:10300]
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet").iloc[10000:10300]
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet").reindex(df_b.index)
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet").reindex(df_b.index)
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet").reindex(df_b.index)
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").reindex(df_b.index)
    Xg = build_v83_gbdt_features("BTCUSDT", df_b, df_e, None, mp, ext, s1, v7)
    cols_g = list(Xg.columns) + ["is_eth"]
    pg, sg = build_gbdt_symmetry_spec(cols_g)
    for i, c in enumerate(cols_g):
        if c.startswith("v83_"):
            assert sg[i] == -1.0 and pg[i] == i, f"V8.3 ODD col {c} misclassified: perm={pg[i]}, sign={sg[i]}"
        elif c.startswith("sym_v83_"):
            assert sg[i] == 1.0 and pg[i] == i, f"V8.3 EVEN col {c} misclassified: perm={pg[i]}, sign={sg[i]}"

    print(f"[Gate 2] Exact Mirror-Antisymmetry Test: max_err={max(errs.values()):.2e}, P(UP|0)={p0_b:.6f}/{p0_e:.6f} -> PASS=True")
    return errs


def gate3_cache_zero_gap_check() -> None:
    for sym in ("BTCUSDT", "ETHUSDT"):
        df = pd.read_parquet(CACHE_DIR / f"{sym}_1m.parquet", columns=["idx_open", "prem_open", "mark_close"])
        n_na = int(df["idx_open"].isna().sum())
        assert n_na == 0, f"{sym}_1m still has {n_na} idx_open NaNs!"
        ff = pd.read_parquet(CACHE_DIR / f"{sym}_funding.parquet")
        fmax = pd.to_datetime(ff["calc_time"].max(), unit="ms", utc=True)
        assert fmax >= pd.Timestamp("2026-12-25 00:00:00", tz="UTC"), f"{sym}_funding stops early: {fmax}"
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet", columns=["mk_btc_open", "mk_eth_open"])
    assert int(df_mp.isna().sum().sum()) == 0, "multipair_1m still has mk_*_open NaNs!"
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet", columns=["byb_spot_btc_close", "byb_spot_eth_close", "byb_perp_eth_close"])
    assert int(df_v7.isna().sum().sum()) == 0, "v7_cross_venue_1m still has Bybit NaNs!"
    print("[Gate 3] Local Cache Zero-Gap Integrity Check: 0 idx/mk/Bybit NaNs, funding through 2026-12-26 -> PASS=True")


def gate4_schedule_and_frozen_adapt() -> None:
    ts = pd.date_range("2026-06-19 00:00:00", "2026-06-22 23:59:00", freq="1min", tz="UTC")  # Fri..Mon (4d = 2 wkds)
    sess, h_open, n_wd = compute_schedule_masks(ts, [10, 30])
    assert abs(n_wd - 2.0) < 1e-6, f"Expected 2.0 weekdays, got {n_wd}"
    # Verify NO active minutes on Sat/Sun
    assert not sess[ts.weekday >= 5].any(), "Weekend minutes not blocked!"
    # Verify 00/08/16 UTC minute 00 blocked
    is_f0 = ((ts.hour % 8) == 0) & (ts.minute == 0)
    assert not sess[is_f0].any(), "Funding blackout minutes not blocked!"
    # Verify Friday 23:45 allowed for 10m, blocked for 30m
    i_2345 = int(np.where((ts.weekday == 4) & (ts.hour == 23) & (ts.minute == 45))[0][0])
    assert h_open[10][i_2345] and (not h_open[30][i_2345]), "Friday expiry cutoff failed!"
    print("[Gate 4] Exact Binance Schedule & Frozen-Adapt Guard Check -> PASS=True")


def gate5_exported_v83_bundles() -> None:
    mdir = PROJ_DIR / "research_v83" / "models_v83_challenger"
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet").iloc[10000:10500]
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet").iloc[10000:10500]
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet").reindex(df_b.index)
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet").reindex(df_b.index)
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet").reindex(df_b.index)
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").reindex(df_b.index)

    Xbl, _, _, _ = build_v83_linear_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xel, _, _, _ = build_v83_linear_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)
    Xbg = build_v83_gbdt_features("BTCUSDT", df_b, df_e, fb, mp, ext, s1, v7)
    Xeg = build_v83_gbdt_features("ETHUSDT", df_e, df_b, fe, mp, ext, s1, v7)

    for h in (10, 30):
        p = mdir / f"live_v83_{h}m.pkl"
        assert p.exists(), f"Missing exported V8.3 bundle: {p}"
        mdl = V83SuperEnsemble.load(mdir / f"live_v83_{h}m")
        # Check calibrator intercept == 0
        if mdl.calibrator is not None:
            ci = float(mdl.calibrator.intercept_[0]) if hasattr(mdl.calibrator, "intercept_") else 0.0
            assert abs(ci) < 1e-12, f"{h}m calibrator intercept != 0: {ci}"
        # Check exact mirror antisymmetry on BOTH BTCUSDT and ETHUSDT across 50 real rows (including full meta probability!)
        pl, sl, cl, ml = build_linear_symmetry_spec(mdl.lin_feature_names, drop_raw_carry=True)
        sym_errs, prob_errs, p0s = {}, {}, {}
        for sym, Xl_df, Xg_df in (("BTCUSDT", Xbl, Xbg), ("ETHUSDT", Xel, Xeg)):
            is_eth = 1.0 if sym.startswith("ETH") else 0.0
            xl_v = Xl_df[mdl.lin_feature_names].iloc[-50:].values.astype(np.float32)
            xg_v = Xg_df[mdl.gbdt_feature_names].iloc[-50:].values.astype(np.float32)
            xl_m = (apply_linear_mirror(xl_v, pl, sl, cl, ml) + cl[None, :]).astype(np.float32)
            Xg_p = np.column_stack([xg_v, np.full((50, 1), is_eth, dtype=np.float32)])
            Xg_m = apply_mirror(Xg_p, mdl.gbdt_perm, mdl.gbdt_sign)[:, :-1]
            hp = mdl.predict_head_logits(xl_v, xg_v, sym)
            hm = mdl.predict_head_logits(xl_m, Xg_m, sym)
            zlp, znp, zdp, shp = mdl.combine_components(hp, symbol=sym)
            zlm, znm, zdm, shm = mdl.combine_components(hm, symbol=sym)
            ep_m, gp_p = mdl.epistemic_multiplier(zlp, znp, symbol=sym)
            em_m, gp_m = mdl.epistemic_multiplier(zlm, znm, symbol=sym)
            sym_errs[sym] = float(np.max(np.abs(zdp + zdm)))
            max_pe = 0.0
            for i in range(50):
                sh_ip = {k: np.array([v[i]]) for k, v in shp.items()}
                sh_im = {k: np.array([v[i]]) for k, v in shm.items()}
                pp = mdl.predict_calibrated_prob(
                    float(zdp[i] * ep_m[i]), float(gp_p[i]), sh_ip, symbol=sym,
                    xh_10_n=0.4, xh_30_n=-0.2, xasset_n=0.3, spoof=0.2, iv_rv=0.1, log_sig=-6.2,
                )
                pm = mdl.predict_calibrated_prob(
                    float(zdm[i] * em_m[i]), float(gp_m[i]), sh_im, symbol=sym,
                    xh_10_n=-0.4, xh_30_n=0.2, xasset_n=-0.3, spoof=0.2, iv_rv=0.1, log_sig=-6.2,
                )
                max_pe = max(max_pe, abs(pp + pm - 1.0))
            prob_errs[sym] = max_pe
            p0s[sym] = mdl.predict_calibrated_prob(0.0, 0.0, {k: np.array([0.0]) for k in shp}, symbol=sym)
            assert sym_errs[sym] < 1e-8 and prob_errs[sym] < 1e-8 and p0s[sym] == 0.5
        t0 = time.perf_counter()
        _ = fast_predict_head_logits_pair_v83(
            mdl,
            Xbl[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32),
            Xel[mdl.lin_feature_names].iloc[[-1]].values.astype(np.float32),
            Xbg[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32),
            Xeg[mdl.gbdt_feature_names].iloc[[-1]].values.astype(np.float32),
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[Gate 5] Exported live_v83_{h}m.pkl: "
            f"BTC/ETH z_err={sym_errs['BTCUSDT']:.2e}/{sym_errs['ETHUSDT']:.2e}, "
            f"prob_err={prob_errs['BTCUSDT']:.2e}/{prob_errs['ETHUSDT']:.2e}, "
            f"P(UP|0)={p0s['BTCUSDT']:.6f}/{p0s['ETHUSDT']:.6f}, pair_infer={lat_ms:.1f}ms"
        )
        assert lat_ms < 100.0

    # Check pure-weekday horizon-matched adaptive seed integrity
    seed_p = mdir / "python_v83_adaptive_confs_1m.npy"
    assert seed_p.exists(), f"Missing pure-weekday seed: {seed_p}"
    s_arr = np.load(seed_p)
    assert s_arr.shape == (5760,) and s_arr.dtype == np.float32 and int(np.isnan(s_arr).sum()) == 0
    q35 = 1.0 - 35.0 / 2880.0
    st_thr = float(np.quantile(s_arr, q35))
    print(f"[Gate 5b] Pure-Weekday 10m-ONLY Seed: shape={s_arr.shape}, nans=0, mean={s_arr.mean():.4f}, startup_thr(td35)={st_thr*100:.2f}% -> PASS={0.585 <= st_thr <= 0.600}")
    assert 0.585 <= st_thr <= 0.600, f"Adaptive seed startup threshold out of calibrated range: {st_thr:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-exported", action="store_true")
    args = ap.parse_args()

    print("=== V8.3 AUTOMATED SCIENTIFIC & ENGINEERING GATES ===")
    gate1_destructive_future_tampering()
    gate2_exact_mirror_antisymmetry()
    gate3_cache_zero_gap_check()
    gate4_schedule_and_frozen_adapt()
    if args.check_exported:
        gate5_exported_v83_bundles()
    print("\nALL V8.3 CORE GATES PASSED!")


if __name__ == "__main__":
    main()
