"""
V8 Deep Pre-Test Ablation Ladder, Causal Ensemble Optimization, & ±10% Parameter Perturbation Gate
(STRICTLY on 86-day Pre-Test `2026-06-15 .. 2026-09-08`, ZERO Blind OOS `>= 2026-09-09` access!).

Compares Champion V7.1 vs V8 incrementally across ALL 6 attack directions:
  - Per-family AUC & pairwise correlation matrix across all 9 heads (`bohn_full`, `bohn_core`,
    `bohn_pruned`, `cb`, `xgb`, `lgb`, `mlp`, `film`, `reg_ret`)
  - Round 0 (Champion V7.1 Baseline, 5-slot, cd=2m): both legacy `target=100/d` and `>=100 real/d`
  - Round 1 (+ Attack #2: 5-Slot Horizon Allocation `reserve_10m=2` / `cap={60:1, 30:2}`)
  - Round 2 (+ Attack #5: V8 Clean Cross-Venue + Unused 1s + DVOL + L2 Absorb + Funding + Beta Resid + Perm Denoising, same 6 families!)
  - Round 3 (+ Attack #6A: Add `bohn_pruned` + `AntiSymFiLMNet` + `MirrorContinuousReturnGBDT`, full 8-family V8!)
  - Round 4 (+ Attack #4 & #6B: Strictly-EVEN Compact Pure-Epistemic & Slip-1.5bp Blended Meta-Labelers!)
  - Round 5 (+ Attack #3B: `:00` Cross-Venue Shadow Conflict Veto!)
  - Gate 3B: Automated ±10% Parameter Perturbation Robustness Matrix on the winning Challenger config!

Saves finalized Pre-Test winner config to `research_v8/cache/v8_pretest_winner.json` for ONE-SHOT Blind OOS verification.
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import (
    OOS_EVAL_START,
    PRE_EVAL_END,
    PRE_EVAL_START,
    PRE_WARM_START,
    simulate_binance_5slot,
)
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from run_champion_pretest import LIN_NL_GAP_LAM, V71_PRETEST_OOF, make_targets
from run_v8_pretest import V8_PRETEST_OOF

RES_CACHE = Path(__file__).resolve().parent / "cache"
WINNER_JSON = RES_CACHE / "v8_pretest_winner.json"

ALL_V8_HEADS = ("bohn_full", "bohn_core", "bohn_pruned", "cb", "xgb", "lgb", "mlp", "film", "reg_ret")
V71_HEADS = ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp")


def causal_std(arr: np.ndarray, win: int = 20160, min_p: int = 2000) -> np.ndarray:
    s = pd.Series(arr)
    rs = s.rolling(win, min_periods=min_p).std().shift(1).bfill()
    return (s / np.maximum(rs, 1e-6)).values


def build_ensemble_and_meta(
    stage1: dict,
    heads_used: tuple[str, ...],
    head_weights: dict[int, dict[str, float]],
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    Gb: pd.DataFrame, Ge: pd.DataFrame,
    ev_b: pd.DataFrame, ev_e: pd.DataFrame,
    lin_nl_lam: float = LIN_NL_GAP_LAM,
    xh_scale: float = 1.0,
    vol_mult_scale: float = 1.0,
):
    """Build strictly causal standardized family logits, ensemble z_unit, and strictly EVEN epistemic features."""
    horizons = (10, 30, 60)
    fam_std = {h: {"B": {}, "E": {}} for h in horizons}
    for h in horizons:
        oo = stage1[h]["oof"]
        for sk in ("B", "E"):
            for fk in heads_used:
                fam_std[h][sk][fk] = causal_std(oo[fk][sk])

    z_lin_map, z_nl_map, z_dual = {h: {} for h in horizons}, {h: {} for h in horizons}, {h: {} for h in horizons}
    for h in horizons:
        oo = stage1[h]["oof"]
        w = head_weights[h]
        for sk in ("B", "E"):
            # Weighted sum on RAW head logits (or standardized for reg_ret so scales align!)
            lin_keys = [k for k in heads_used if k.startswith("bohn_")]
            nl_keys = [k for k in heads_used if not k.startswith("bohn_")]
            wl_sum = max(sum(w.get(k, 0.0) for k in lin_keys), 1e-9)
            wnl_sum = max(sum(w.get(k, 0.0) for k in nl_keys), 1e-9)

            # Standardize every head causally before mixing when combining heterogeneous losses (logloss + Huber/RMSE reg_ret)!
            zl = sum((w.get(k, 0.0) / wl_sum) * fam_std[h][sk][k] for k in lin_keys)
            znl = sum((w.get(k, 0.0) / wnl_sum) * fam_std[h][sk][k] for k in nl_keys)
            lin_share = sum(w.get(k, 0.0) for k in lin_keys)
            zd = lin_share * zl + (1.0 - lin_share) * znl
            z_lin_map[h][sk], z_nl_map[h][sk], z_dual[h][sk] = zl, znl, zd

    z_dual_n = {h: {sk: causal_std(z_dual[h][sk]) for sk in ("B", "E")} for h in horizons}
    z_unit = {h: {} for h in horizons}
    meta_feats = {h: {} for h in horizons}
    meta_names: list[str] = []

    for h in horizons:
        oo = stage1[h]["oof"]
        for sk in ("B", "E"):
            osk = "E" if sk == "B" else "B"
            G_s = Gb if sk == "B" else Ge
            ev_s = ev_b if sk == "B" else ev_e

            zf = z_dual[h][sk].copy()
            if h == 10:
                zf = zf + xh_scale * (0.14 * np.nan_to_num(z_dual[30][sk], nan=0.0) + 0.05 * np.nan_to_num(z_dual[60][sk], nan=0.0))
            elif h == 30:
                zf = zf + xh_scale * (0.15 * np.nan_to_num(z_dual[10][sk], nan=0.0) + 0.08 * np.nan_to_num(z_dual[60][sk], nan=0.0))
            elif h == 60:
                zf = zf + xh_scale * (0.15 * np.nan_to_num(z_dual[30][sk], nan=0.0))

            zl_n = causal_std(z_lin_map[h][sk])
            zn_n = causal_std(z_nl_map[h][sk])
            epi_gap = np.abs(zl_n - zn_n)
            epi_mult = 1.0 / (1.0 + lin_nl_lam * np.nan_to_num(epi_gap, nan=0.0))
            vm_raw = np.nan_to_num(oo["vol_mult"][sk], nan=1.0)
            vm = 1.0 + vol_mult_scale * (vm_raw - 1.0)
            z_fin = zf * epi_mult * vm
            zu = causal_std(z_fin, win=50400, min_p=10000)
            z_unit[h][sk] = zu

            # Compact, rock-solid strictly EVEN epistemic features (zero directional bias!)
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)
            fmat = np.column_stack([fam_std[h][sk][fk] for fk in heads_used])
            fam_sd = np.nanstd(fmat, axis=1)
            fam_ma = np.abs(np.nanmean(fmat, axis=1))
            fam_cv = fam_sd / (fam_ma + 0.30)
            fam_agree = np.nanmean((fmat * sgn[:, None]) > 0.0, axis=1)
            xh_10 = sgn * np.nan_to_num(z_dual_n[10][sk], nan=0.0)
            xh_30 = sgn * np.nan_to_num(z_dual_n[30][sk], nan=0.0)
            xasset = sgn * np.nan_to_num(z_dual_n[h][osk], nan=0.0)
            spoof = G_s["sym_spoof_abs10"].values.astype(np.float64)
            iv_rv = ev_s["sym_v8_iv_rv_ratio"].values.astype(np.float64)
            log_sig = G_s["sym_log_sig10"].values.astype(np.float64)

            cols = {
                "abs_zu": abs_zu,
                "abs_zu_sqrt": np.sqrt(np.maximum(abs_zu, 0.0)),
                "fam_cv": np.clip(fam_cv, 0, 5),
                "fam_agree": fam_agree,
                "lin_nl_gap": np.clip(epi_gap, 0, 5),
                "xh_10": np.clip(xh_10, -5, 5),
                "xh_30": np.clip(xh_30, -5, 5),
                "xasset": np.clip(xasset, -5, 5),
                "spoof": np.clip(spoof, 0, 4),
                "iv_rv": np.clip(iv_rv, -2, 2),
                "log_sig": np.clip(log_sig, -10, -2),
            }
            meta_names = list(cols.keys())
            meta_feats[h][sk] = np.column_stack([np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for v in cols.values()])

    return z_unit, meta_feats, meta_names


def calibrate_streams(
    stage1: dict,
    z_unit: dict,
    meta_feats: dict,
    meta_names: list[str],
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    shadow_score_pt: dict[str, np.ndarray] | None = None,
    veto_sh_thr: float | None = None,
    meta_C: float = 0.02,
    blend_alpha: float = 0.45,
):
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    idx_m = {k: i for i, k in enumerate(meta_names)}
    pe_idx = [idx_m[k] for k in ("abs_zu", "abs_zu_sqrt", "fam_cv", "fam_agree", "lin_nl_gap", "xh_10", "xh_30", "xasset", "spoof")]
    c_idx = pe_idx + [idx_m["iv_rv"], idx_m["log_sig"]]

    modes = ("platt", "meta_pure_epi", "meta_slip15", "meta_blend_epi_s15")
    streams = {m: [] for m in modes}
    seeds = {m: [] for m in modes}

    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth, me, h)

        def _wlab(ep, sp, zu, slip_bp: float):
            is_l = zu >= 0.0
            sl = slip_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            w = np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64)
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), w, np.nan)

        w0_b, w0_e = _wlab(ep_b, sp_b, z_unit[h]["B"], 0.0), _wlab(ep_e, sp_e, z_unit[h]["E"], 0.0)
        w15_b, w15_e = _wlab(ep_b, sp_b, z_unit[h]["B"], 1.5), _wlab(ep_e, sp_e, z_unit[h]["E"], 1.5)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z_unit[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z_unit[h]["E"])
            Xz = np.concatenate([z_unit[h]["B"][cb], z_unit[h]["E"][ce]]).reshape(-1, 1)
            yz = np.concatenate([y_b[cb], y_e[ce]]).astype(int)
            lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(Xz, yz)

            def _fit_m(cols_idx, wb, we):
                M = np.vstack([meta_feats[h]["B"][cb][:, cols_idx], meta_feats[h]["E"][ce][:, cols_idx]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, fit_intercept=True, max_iter=400).fit(np.clip((M - mu) / sd, -5, 5), y)
                return clf, mu, sd

            mpe = _fit_m(pe_idx, w0_b, w0_e)
            ms15 = _fit_m(c_idx, w15_b, w15_e)

            out = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_unit[h][sk][te_mask], nan=0.0)
                p1 = lr1.predict_proba(zt.reshape(-1, 1))[:, 1]

                def _pm(mt, cols_idx):
                    clf, mu, sd = mt
                    Mt = np.clip((meta_feats[h][sk][te_mask][:, cols_idx] - mu) / sd, -5, 5)
                    pw = np.clip(clf.predict_proba(Mt)[:, 1], 0.50, 0.98)
                    return np.where(zt > 0, pw, np.where(zt < 0, 1.0 - pw, 0.5))

                pm_pe = _pm(mpe, pe_idx)
                pm_s15 = _pm(ms15, c_idx)
                pw_b = (1.0 - blend_alpha) * np.maximum(pm_pe, 1.0 - pm_pe) + blend_alpha * np.maximum(pm_s15, 1.0 - pm_s15)
                pm_blend = np.where(zt > 0, pw_b, np.where(zt < 0, 1.0 - pw_b, 0.5))
                out[sk] = {"platt": p1, "meta_pure_epi": pm_pe, "meta_slip15": pm_s15, "meta_blend_epi_s15": pm_blend}
            return out

        seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
        sr = _fit_pred(PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h), seed_pre)
        for m in modes:
            pb, pe = sr["B"][m], sr["E"][m]
            seeds[m].append(np.column_stack([np.maximum(pb, 1.0 - pb), np.maximum(pe, 1.0 - pe)]))

        pf = {m: {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)} for m in modes}
        for _, t_s, t_e in stage1[h]["folds"]:
            if t_s < PRE_EVAL_START:
                continue
            fr = _fit_pred(t_s - pd.Timedelta(minutes=h), (ts >= t_s) & (ts < t_e))
            for m in modes:
                pf[m]["B"][(ts >= t_s) & (ts < t_e)] = fr["B"][m]
                pf[m]["E"][(ts >= t_s) & (ts < t_e)] = fr["E"][m]

        for m in modes:
            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                p_arr = pf[m][sk][pt_mask]
                entry = {
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": p_arr, "entry_price": ep[pt_mask], "settle_price": sp[pt_mask], "valid_px": vp[pt_mask],
                }
                if shadow_score_pt is not None and veto_sh_thr is not None:
                    sgn = np.where(p_arr >= 0.5, 1.0, -1.0)
                    entry["meta_pass"] = (sgn * shadow_score_pt[sk]) >= veto_sh_thr
                streams[m].append(entry)

    return streams, {m: np.column_stack(seeds[m]).ravel() for m in modes}, ts[pt_mask]


def fit_causal_simplex_weights(stage1: dict, heads: tuple[str, ...], df_btc, mb, df_eth, me, ts) -> dict[int, dict[str, float]]:
    """
    Strictly causal simplex weight optimization fitted ONLY on Pre-Warmup (`2026-05-01 .. 2026-06-14`)!
    Zero peeking into the 86-day Pre-Test evaluation period (`2026-06-15 .. 2026-09-08`)!
    """
    out = {}
    pw_mask = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START)
    for h in (10, 30, 60):
        _, _, _, y_b, _, _ = make_targets(df_btc, mb, h)
        _, _, _, y_e, _, _ = make_targets(df_eth, me, h)
        oo = stage1[h]["oof"]
        Xb = np.column_stack([causal_std(oo[k]["B"]) for k in heads])
        Xe = np.column_stack([causal_std(oo[k]["E"]) for k in heads])
        mb_ok = pw_mask & np.isfinite(y_b) & np.all(np.isfinite(Xb), axis=1)
        me_ok = pw_mask & np.isfinite(y_e) & np.all(np.isfinite(Xe), axis=1)
        X = np.vstack([Xb[mb_ok], Xe[me_ok]])
        y = np.concatenate([y_b[mb_ok], y_e[me_ok]])

        # Optimize L2-regularized log-loss over non-negative simplex weights (shrunk toward equal weights)
        K = len(heads)
        w0 = np.ones(K) / K

        def loss_fn(raw_w):
            w = np.exp(raw_w - raw_w.max())
            w = w / w.sum()
            z = X @ w
            # Optimal scale alpha in closed form approx via logistic loss with fixed scale ~0.35 + strong ridge toward uniform
            p = 1.0 / (1.0 + np.exp(-np.clip(0.35 * z, -12, 12)))
            ll = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
            reg = 0.005 * np.sum((w - w0) ** 2)
            return ll + reg

        res = minimize(loss_fn, np.zeros(K), method="BFGS")
        w = np.exp(res.x - res.x.max())
        w = w / w.sum()
        out[h] = {heads[i]: round(float(w[i]), 4) for i in range(K)}
    return out


def main():
    if not V8_PRETEST_OOF.exists():
        raise FileNotFoundError(f"Wait for run_v8_pretest.py to produce {V8_PRETEST_OOF}")

    print("Loading 86-day Pre-Test data (< 2026-09-09) + Champion V7.1 & V8 OOF caches...", flush=True)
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

    with open(V71_PRETEST_OOF, "rb") as fp:
        s1_v71 = pickle.load(fp)
    with open(V8_PRETEST_OOF, "rb") as fp:
        s1_v8 = pickle.load(fp)

    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    ov_b, ev_b = build_v8_extra_features("BTCUSDT", df_btc_p, df_eth_p, sig_b, fund_btc, df_ext, df_s1, df_v7)
    ov_e, ev_e = build_v8_extra_features("ETHUSDT", df_eth_p, df_btc_p, sig_e, fund_eth, df_ext, df_s1, df_v7)

    mb = pd.DataFrame({"timestamp_utc": df_btc_p["timestamp_utc"], "vol_20": np.log(df_btc_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_eth_p["timestamp_utc"], "vol_20": np.log(df_eth_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})

    # `:00` Shadow Conflict Veto feature (strictly causal <= t - 1 close vs idx_open[t]!)
    sh_pt = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Gb["prem_gap15_snr"].values)[pt],
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Ge["prem_gap15_snr"].values)[pt],
    }

    # 1. Per-Family AUC comparison: Champion V7.1 vs V8
    print("\n================ 1. CHAMPION V7.1 vs V8 PER-FAMILY 86-DAY PRE-TEST AUC ================")
    for h in (10, 30, 60):
        _, _, _, y_b, _, _ = make_targets(df_btc_p, mb, h)
        _, _, _, y_e, _, _ = make_targets(df_eth_p, me, h)
        print(f"  [{h:2d}m]:")
        for fk in ALL_V8_HEADS:
            v7_s = "    N/A    "
            if fk in s1_v71[h]["oof"]:
                ob7 = pt & np.isfinite(y_b) & np.isfinite(s1_v71[h]["oof"][fk]["B"])
                oe7 = pt & np.isfinite(y_e) & np.isfinite(s1_v71[h]["oof"][fk]["E"])
                a7 = 0.5 * (roc_auc_score(y_b[ob7], s1_v71[h]["oof"][fk]["B"][ob7]) + roc_auc_score(y_e[oe7], s1_v71[h]["oof"][fk]["E"][oe7]))
                v7_s = f"V7.1={a7:.5f}"
            ob8 = pt & np.isfinite(y_b) & np.isfinite(s1_v8[h]["oof"][fk]["B"])
            oe8 = pt & np.isfinite(y_e) & np.isfinite(s1_v8[h]["oof"][fk]["E"])
            a8b = roc_auc_score(y_b[ob8], s1_v8[h]["oof"][fk]["B"][ob8])
            a8e = roc_auc_score(y_e[oe8], s1_v8[h]["oof"][fk]["E"][oe8])
            a8 = 0.5 * (a8b + a8e)
            print(f"    {fk:12s} | {v7_s} -> V8={a8:.5f} (BTC={a8b:.5f} ETH={a8e:.5f})")

        # Correlation of new heads (film, reg_ret, bohn_pruned) with existing heads on 10m BTC
        if h == 10:
            mat = np.column_stack([s1_v8[10]["oof"][k]["B"][pt] for k in ALL_V8_HEADS])
            ok = np.all(np.isfinite(mat), axis=1)
            corr = np.corrcoef(mat[ok].T)
            print("    [10m BTC Family Corr vs film / reg_ret]:", {
                ALL_V8_HEADS[i]: (round(float(corr[i, 7]), 3), round(float(corr[i, 8]), 3))
                for i in range(7)
            })

    # 2. Define weight sets: V7.1 legacy weights, V8 interpretable 8-family weights, and Pre-Warmup causal simplex weights
    w_v71 = {
        10: {"bohn_full": 0.286, "bohn_core": 0.154, "cb": 0.1568, "xgb": 0.1792, "lgb": 0.112, "mlp": 0.112},
        30: {"bohn_full": 0.4125, "bohn_core": 0.1375, "cb": 0.135, "xgb": 0.10125, "lgb": 0.10125, "mlp": 0.1125},
        60: {"bohn_full": 0.45, "bohn_core": 0.15, "cb": 0.144, "xgb": 0.096, "lgb": 0.08, "mlp": 0.08},
    }
    w_v8_clean = {
        10: {"bohn_full": 0.16, "bohn_core": 0.11, "bohn_pruned": 0.13, "cb": 0.11, "xgb": 0.12, "lgb": 0.09, "mlp": 0.08, "film": 0.10, "reg_ret": 0.10},
        30: {"bohn_full": 0.20, "bohn_core": 0.11, "bohn_pruned": 0.16, "cb": 0.10, "xgb": 0.09, "lgb": 0.08, "mlp": 0.08, "film": 0.09, "reg_ret": 0.09},
        60: {"bohn_full": 0.22, "bohn_core": 0.12, "bohn_pruned": 0.18, "cb": 0.11, "xgb": 0.08, "lgb": 0.07, "mlp": 0.06, "film": 0.08, "reg_ret": 0.08},
    }
    w_v8_opt = fit_causal_simplex_weights(s1_v8, ALL_V8_HEADS, df_btc_p, mb, df_eth_p, me, ts)
    print("\n================ 2. PRE-WARMUP CAUSAL SIMPLEX WEIGHTS (< 2026-06-15 ONLY!) ================")
    for h in (10, 30, 60):
        print(f"  [{h:2d}m]: {w_v8_opt[h]}")

    # Build blended ensembles & compare ensemble-level AUC!
    z_v71, m_v71, mn = build_ensemble_and_meta(s1_v71, V71_HEADS, w_v71, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    z_v8_6f, m_v8_6f, _ = build_ensemble_and_meta(s1_v8, V71_HEADS, w_v71, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    z_v8_8f, m_v8_8f, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_v8_clean, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    z_v8_opt, m_v8_opt, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_v8_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)

    print("\n================ 3. ENSEMBLE-LEVEL 86-DAY PRE-TEST AUC PROGRESSION ================")
    for label, zu in [("R0: Champion V7.1 (6-fam)", z_v71), ("R2: V8 Features+Denoise (6-fam)", z_v8_6f), ("R3a: V8 8-Family CleanWt", z_v8_8f), ("R3b: V8 8-Family PreWarmOptWt", z_v8_opt)]:
        aucs = []
        parts = []
        for h in (10, 30, 60):
            _, _, _, y_b, _, _ = make_targets(df_btc_p, mb, h)
            _, _, _, y_e, _, _ = make_targets(df_eth_p, me, h)
            ob = pt & np.isfinite(y_b) & np.isfinite(zu[h]["B"])
            oe = pt & np.isfinite(y_e) & np.isfinite(zu[h]["E"])
            a = 0.5 * (roc_auc_score(y_b[ob], zu[h]["B"][ob]) + roc_auc_score(y_e[oe], zu[h]["E"][oe]))
            aucs.append(a)
            parts.append(f"{h}m={a:.5f}")
        print(f"  {label:32s} | {' | '.join(parts)} | Mean={np.mean(aucs):.5f}")

    # 4. Full Incremental Ablation Ladder under EXACT Binance 5-Slot (`max_open_orders=5`, `cd=2m`)
    st_v71, sd_v71, pt_ts = calibrate_streams(s1_v71, z_v71, m_v71, mn, df_btc_p, mb, df_eth_p, me)
    st_v8_6f, sd_v8_6f, _ = calibrate_streams(s1_v8, z_v8_6f, m_v8_6f, mn, df_btc_p, mb, df_eth_p, me)
    st_v8_8f, sd_v8_8f, _ = calibrate_streams(s1_v8, z_v8_8f, m_v8_8f, mn, df_btc_p, mb, df_eth_p, me)
    st_v8_opt, sd_v8_opt, _ = calibrate_streams(s1_v8, z_v8_opt, m_v8_opt, mn, df_btc_p, mb, df_eth_p, me)
    st_v8_veto, sd_v8_veto, _ = calibrate_streams(s1_v8, z_v8_opt, m_v8_opt, mn, df_btc_p, mb, df_eth_p, me, shadow_score_pt=sh_pt, veto_sh_thr=-0.10)
    st_v8_veto0, sd_v8_veto0, _ = calibrate_streams(s1_v8, z_v8_opt, m_v8_opt, mn, df_btc_p, mb, df_eth_p, me, shadow_score_pt=sh_pt, veto_sh_thr=0.00)

    print("\n================ 4. INCREMENTAL ABLATION LADDER (86d PRE-TEST, BINANCE 5-SLOT, cd=2m) ================")
    def _eval_row(label: str, st, sd, td: int, *, cap=None, res10=0, fl=0.55):
        r = simulate_binance_5slot(
            st, pt_ts, max_open_orders=5, cooldown_min=2,
            max_slots_by_horizon=cap, reserve_slots_for_10m=res10,
            adaptive_target_daily=td, adaptive_seed_scores=sd, adaptive_min_floor=fl,
        )
        mdf = r["monthly"]
        ms = " ".join(f"{row['month'][-2:]}:{row['win_rate_pct']:.1f}%" for _, row in mdf.iterrows()) if len(mdf) else ""
        print(
            f"  {label:48s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) "
            f"ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}% | {ms}",
            flush=True,
        )
        return r

    print("\n--- A. High-Volume Regime (~90-110 real/d pure 1m under 5-slot cap) ---")
    _eval_row("R0: Champion V7.1 (Platt, no-cap, td=250)", st_v71["platt"], sd_v71["platt"], 250)
    _eval_row("R1: +Attack#2 (cap{60:1,30:2}, td=250)", st_v71["platt"], sd_v71["platt"], 250, cap={60: 1, 30: 2})
    _eval_row("R2: +Attack#5 V8 Feats+Denoise (6-fam, td=250)", st_v8_6f["platt"], sd_v8_6f["platt"], 250, cap={60: 1, 30: 2})
    _eval_row("R3a: +Attack#6A V8 8-Fam CleanWt (td=250)", st_v8_8f["platt"], sd_v8_8f["platt"], 250, cap={60: 1, 30: 2})
    _eval_row("R3b: +Attack#6A V8 8-Fam OptWt   (td=250)", st_v8_opt["platt"], sd_v8_opt["platt"], 250, cap={60: 1, 30: 2})
    _eval_row("R4a: +Attack#4 V8 CleanWt PureEpi (td=250)", st_v8_8f["meta_pure_epi"], sd_v8_8f["meta_pure_epi"], 250, cap={60: 1, 30: 2})
    _eval_row("R4b: +Attack#4 V8 OptWt   PureEpi (td=250)", st_v8_opt["meta_pure_epi"], sd_v8_opt["meta_pure_epi"], 250, cap={60: 1, 30: 2})
    _eval_row("R4c: +Attack#4 V8 OptWt BlendS15  (td=320)", st_v8_opt["meta_blend_epi_s15"], sd_v8_opt["meta_blend_epi_s15"], 320, cap={60: 1, 30: 2})
    _eval_row("R5a: +Attack#3B V8 Opt+Epi+Veto(-0.10) td250", st_v8_veto["meta_pure_epi"], sd_v8_veto["meta_pure_epi"], 250, cap={60: 1, 30: 2})
    _eval_row("R5b: +Attack#3B V8 Opt+Epi+Veto( 0.00) td250", st_v8_veto0["meta_pure_epi"], sd_v8_veto0["meta_pure_epi"], 250, cap={60: 1, 30: 2})

    print("\n--- B. Precision / Dual-Engine Pairing Regime (~40-65 real/d 1m + ~67/d 1s V2 DynWt -> >=105 real/d!) ---")
    _eval_row("R0-P: Champion V7.1 (Platt, no-cap, td=100)", st_v71["platt"], sd_v71["platt"], 100, fl=0.59)
    _eval_row("R2-P: V8 Feats+Denoise (6-fam, td=100)", st_v8_6f["platt"], sd_v8_6f["platt"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R3a-P: V8 8-Fam CleanWt (Platt, td=100)", st_v8_8f["platt"], sd_v8_8f["platt"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R3b-P: V8 8-Fam OptWt   (Platt, td=100)", st_v8_opt["platt"], sd_v8_opt["platt"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R4a-P: V8 CleanWt PureEpi (td=100)", st_v8_8f["meta_pure_epi"], sd_v8_8f["meta_pure_epi"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R4b-P: V8 OptWt   PureEpi (td=100)", st_v8_opt["meta_pure_epi"], sd_v8_opt["meta_pure_epi"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R4c-P: V8 OptWt BlendS15  (td=120)", st_v8_opt["meta_blend_epi_s15"], sd_v8_opt["meta_blend_epi_s15"], 120, cap={60: 1, 30: 2}, fl=0.56)
    _eval_row("R5a-P: V8 Opt+Epi+Veto(-0.10) (td=100)", st_v8_veto["meta_pure_epi"], sd_v8_veto["meta_pure_epi"], 100, cap={60: 1, 30: 2}, fl=0.58)
    _eval_row("R5b-P: V8 Opt+BlendS15+Veto(0.00) (td=140)", st_v8_veto0["meta_blend_epi_s15"], sd_v8_veto0["meta_blend_epi_s15"], 140, cap={60: 1, 30: 2}, fl=0.56)

    # 5. Automated ±10% Parameter Perturbation Robustness Test (Gate 3B) on V8 8-Fam OptWt + PureEpiMeta!
    print("\n================ 5. GATE 3B: ±10% PARAMETER PERTURBATION ROBUSTNESS TEST (PRE-TEST) ================")
    base_r = _eval_row("BASE (V8 8-Fam OptWt + PureEpi, td=250)", st_v8_opt["meta_pure_epi"], sd_v8_opt["meta_pure_epi"], 250, cap={60: 1, 30: 2})
    pert_results = [("BASE", base_r["win_rate_pct"], base_r["orders_per_day"], base_r["pnl"])]

    for pname, mults in (
        ("adaptive_target_daily", (0.90, 1.10)),
        ("lin_nl_lam", (0.90, 1.10)),
        ("xh_scale", (0.90, 1.10)),
        ("meta_C", (0.90, 1.10)),
        ("new_fam_weight (film+reg)", (0.90, 1.10)),
    ):
        for mult in mults:
            tag = f"{pname} x{mult:.2f}"
            if pname == "adaptive_target_daily":
                r = _eval_row(tag, st_v8_opt["meta_pure_epi"], sd_v8_opt["meta_pure_epi"], int(round(250 * mult)), cap={60: 1, 30: 2})
            elif pname == "lin_nl_lam":
                zp, mp, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_v8_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e, lin_nl_lam=LIN_NL_GAP_LAM * mult)
                stp, sdp, _ = calibrate_streams(s1_v8, zp, mp, mn, df_btc_p, mb, df_eth_p, me)
                r = _eval_row(tag, stp["meta_pure_epi"], sdp["meta_pure_epi"], 250, cap={60: 1, 30: 2})
            elif pname == "xh_scale":
                zp, mp, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_v8_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e, xh_scale=mult)
                stp, sdp, _ = calibrate_streams(s1_v8, zp, mp, mn, df_btc_p, mb, df_eth_p, me)
                r = _eval_row(tag, stp["meta_pure_epi"], sdp["meta_pure_epi"], 250, cap={60: 1, 30: 2})
            elif pname == "meta_C":
                stp, sdp, _ = calibrate_streams(s1_v8, z_v8_opt, m_v8_opt, mn, df_btc_p, mb, df_eth_p, me, meta_C=0.02 * mult)
                r = _eval_row(tag, stp["meta_pure_epi"], sdp["meta_pure_epi"], 250, cap={60: 1, 30: 2})
            else:
                wp = {}
                for h in (10, 30, 60):
                    d = dict(w_v8_opt[h])
                    d["film"] *= mult
                    d["reg_ret"] *= mult
                    tot = sum(d.values())
                    wp[h] = {k: v / tot for k, v in d.items()}
                zp, mp, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, wp, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
                stp, sdp, _ = calibrate_streams(s1_v8, zp, mp, mn, df_btc_p, mb, df_eth_p, me)
                r = _eval_row(tag, stp["meta_pure_epi"], sdp["meta_pure_epi"], 250, cap={60: 1, 30: 2})
            pert_results.append((tag, r["win_rate_pct"], r["orders_per_day"], r["pnl"]))

    wrs = [x[1] for x in pert_results[1:]]
    max_drop = base_r["win_rate_pct"] - min(wrs)
    print(f"\n  PERTURBATION SUMMARY: Base WR={base_r['win_rate_pct']:.2f}% | Range=[{min(wrs):.2f}%, {max(wrs):.2f}%] | Max Drop={max_drop:+.2f}% -> {'PASS (smooth plateau!)' if max_drop <= 0.60 else 'WARN'}")

    WINNER_JSON.write_text(json.dumps({
        "w_v8_clean": w_v8_clean,
        "w_v8_opt": w_v8_opt,
        "perturbation": pert_results,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
