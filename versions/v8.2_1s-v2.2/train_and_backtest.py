"""
Production V7 Dual-Representation 6-Family Mirror-Symmetric Super-Ensemble Training &
3-Month Strict Zero-Leakage OOS Backtest for BTCUSDT & ETHUSDT Binance Event Contracts (Index-Price Settled).

Architecture (V7 Mirror-Symmetric 6-Family Super-Ensemble):
  - Representation A (441 Full Multi-Exchange + 1s Micro + MPB 3-Way Flow-Reaction + MTF/Macro features):
      1. `bohn_full` : 4-Head Exact L2 Bohning Logistic Ensemble (l2=45k, AVX2 float32 SGEMM)
      2. `bohn_core` : 4-Head High-SNR Core Specialist Bohning Ensemble (l2=16k)
  - Representation B (198 Spoof-Free Bell-Depth + MPB Flow-Reaction + MTF/Macro + Symmetric Regime),
    trained with Exact Market-Reflection Mirror Symmetry (T(x): UP <-> DOWN) + Antisymmetric TTA:
      3. `cb_sym`    : Mirror-Symmetric CatBoost Oblivious SymmetricTree Classifier
      4. `xgb_sym`   : Mirror-Symmetric XGBoost Hist Depthwise Classifier
      5. `lgb_sym`   : Mirror-Symmetric LightGBM Hist Leafwise Classifier
      6. `mlp_sym`   : BaggedAntiSymMLP (Pure-NumPy AVX2 Exact Antisymmetric 2-Layer SiLU Neural Net)
  - Cross-Horizon Consensus (10m + 30m + 60m)
  - Causal Forward-Volatility Surprise Adjustment (`ForwardMagnitudeModel`, HAR-RV + Diurnal UTC)
  - Causal Linear-vs-NonLinear Epistemic Disagreement Gating (`/(1 + 0.20 * |z_lin_n - z_nl_n|)`)
  - Strict Causal 1-D Unit-Variance Platt Calibration + 7-Day Rolling Adaptive Portfolio + 1/4 Fractional Kelly Sizing.

Strict Anti-Overfitting & Zero-Lookahead Guarantees:
  - All trade-based klines across Binance, MultiPair, Coinbase, OKX, KuCoin, Bitget, Bitstamp, and 1s Spot strictly `<= t - 1`.
  - Only clock-driven 1s index snapshots (`idx_open[t]`, `prem_open[t]`, `mark_open[t]`) read at `t:00:00.000`.
  - `metrics` shifted +4m so `t - 1` strictly sees completed 5m buckets (`create_time <= t - 5`).
  - Strict `horizon`-minute embargo (`train < fold_start - horizon`) on every walk-forward fold & calibrator fit.
  - All V7 hyperparameters (mirror symmetry, AntiSymMLP, LinNL-Gap lam=0.20) locked strictly on the 46-day Pre-Test!

Usage:
  python train_and_backtest.py                  # Full 10m + 30m + 60m backtest + export V7 live models
  python train_and_backtest.py --rebuild-oof    # Force full Stage-1 walk-forward recomputation from scratch
  python train_and_backtest.py --only-10m       # Run 10-minute primary horizon only
"""

import argparse
import json
import pickle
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

from backtest_engine import (
    evaluate_adaptive_portfolio_rolling,
    evaluate_adaptive_rolling,
    evaluate_by_daily_volume,
    evaluate_combined_portfolio,
    evaluate_kelly_tiered_sizing,
    evaluate_non_overlapping,
    monthly_breakdown,
    simulate_trades_vectorized,
)
from config import (
    CACHE_DIR,
    MODEL_DIR,
    PAYOUT_BY_HORIZON,
    REPORT_DIR,
    STAKE_PER_TRADE,
    TEST_END_UTC,
    TEST_START_UTC,
)
from features import (
    build_forward_magnitude_features,
    build_v6_linear_features,
    build_v6_spoof_free_gbdt_features,
)
from models_core import (
    BaggedAntiSymMLP,
    DualRepSuperEnsemble,
    ForwardMagnitudeModel,
    FourHeadBohningEnsemble,
    _logit_clip,
    apply_mirror,
    build_gbdt_symmetry_spec,
    compute_time_decay_weights,
)

EPS = 1e-12
CAL_WARM_START = pd.Timestamp("2026-07-25", tz="UTC")
TEST_S = pd.Timestamp(TEST_START_UTC, tz="UTC")
TEST_E = pd.Timestamp(TEST_END_UTC, tz="UTC")
OOF_CACHE_PATH = CACHE_DIR / "v7_stage1_oof_cache.pkl"
V6_OOF_CACHE_PATH = CACHE_DIR / "v6_stage1_oof_cache.pkl"
VOL_MOD_ALPHA = {10: 0.35, 30: 0.20, 60: 0.0}
LIN_NL_GAP_LAM = 0.20


def make_walk_forward_folds(horizon: int) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    step_days = 14 if horizon == 10 else 30
    folds = []
    cur = CAL_WARM_START
    while cur < TEST_S:
        nxt = min(cur + pd.Timedelta(days=23), TEST_S)
        folds.append((f"PRE_{cur.strftime('%m%d')}", cur, nxt))
        cur = nxt
    cur = TEST_S
    end = pd.Timestamp("2026-12-09", tz="UTC")
    while cur < end:
        nxt = min(cur + pd.Timedelta(days=step_days), end)
        folds.append((cur.strftime("%Y-%m-%d"), cur, nxt))
        cur = nxt
    return folds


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


def run_stage1_walk_forward(
    horizon: int,
    Xb_lin_df: pd.DataFrame, Xe_lin_df: pd.DataFrame,
    Xb_gbdt_df: pd.DataFrame, Xe_gbdt_df: pd.DataFrame,
    Mb_mag: np.ndarray, Me_mag: np.ndarray,
    df_btc: pd.DataFrame, mb: pd.DataFrame,
    df_eth: pd.DataFrame, me: pd.DataFrame,
    core_idx: list[int],
    v6_reuse: dict | None = None,
    reuse_nl: dict | None = None,
    drop_raw_carry: bool = True,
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

    folds = make_walk_forward_folds(horizon)
    oof = {k: {"B": np.full(n, np.nan), "E": np.full(n, np.nan)} for k in ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp", "vol_mult")}

    reuse_lin = False
    reuse_nonlin = (
        reuse_nl is not None
        and reuse_nl.get("folds") == folds
        and len(reuse_nl["oof"]["cb"]["B"]) == n
        and "mlp" in reuse_nl["oof"]
    )
    if reuse_nonlin:
        for k in ("cb", "xgb", "lgb", "mlp", "vol_mult"):
            oof[k]["B"] = reuse_nl["oof"][k]["B"].copy()
            oof[k]["E"] = reuse_nl["oof"][k]["E"].copy()

    last_gm = None
    cb_m = xgb_m = lgb_m = mlp_m = None
    h_mult = max(1, horizon // 10)
    t_depth = 5 if horizon == 10 else 4
    v_alpha = VOL_MOD_ALPHA.get(horizon, 0.0)
    stride = 2 if horizon == 10 else (3 if horizon == 30 else 4)
    eff_scale = 2.0 / float(stride)
    mlp_stride = max(stride, 3)
    mlp_seeds = (42 + horizon, 137 + horizon) if horizon <= 30 else (42 + horizon,)

    print(
        f"\n================ V7.1 FULL-ANTISYM STAGE-1 WALK-FORWARD: {horizon}m "
        f"(mirror_lin=True, drop_carry={drop_raw_carry}, reuse_nl={reuse_nonlin}) ================",
        flush=True,
    )
    for fname, t_s, t_e in folds:
        tf = time.time()
        cut = t_s - pd.Timedelta(minutes=horizon)
        tr = ts < cut
        te = (ts >= t_s) & (ts < t_e)

        if not reuse_lin:
            bf = FourHeadBohningEnsemble(
                lin_names, horizon=horizon, half_life=55.0, l2_main=45000.0,
                mirror_antisym=True, drop_raw_carry=drop_raw_carry,
            )
            bf.fit(Xb_l[tr], y_b[tr], z_b[tr], ts[tr], Xe_l[tr], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
            oof["bohn_full"]["B"][te] = bf.predict_logits(Xb_l[te], "BTCUSDT")
            oof["bohn_full"]["E"][te] = bf.predict_logits(Xe_l[te], "ETHUSDT")

            bc = FourHeadBohningEnsemble(
                core_names, horizon=horizon, half_life=52.0, l2_main=16000.0,
                mirror_antisym=True, drop_raw_carry=drop_raw_carry,
            )
            bc.fit(Xb_l[tr][:, core_idx], y_b[tr], z_b[tr], ts[tr], Xe_l[tr][:, core_idx], y_e[tr], z_e[tr], ts[tr], ref_ts=t_s)
            oof["bohn_core"]["B"][te] = bc.predict_logits(Xb_l[te][:, core_idx], "BTCUSDT")
            oof["bohn_core"]["E"][te] = bc.predict_logits(Xe_l[te][:, core_idx], "ETHUSDT")

            if not reuse_nonlin:
                mag_m = ForwardMagnitudeModel(horizon=horizon, l2=2000.0, half_life=90.0)
                mag_m.fit(Mb_mag[tr], lm_b[tr], sig_b[tr], ts[tr], Me_mag[tr], lm_e[tr], sig_e[tr], ts[tr], ref_ts=t_s)
                oof["vol_mult"]["B"][te] = mag_m.vol_multiplier(Mb_mag[te], sig_b[te], "BTCUSDT", alpha=v_alpha)
                oof["vol_mult"]["E"][te] = mag_m.vol_multiplier(Me_mag[te], sig_e[te], "ETHUSDT", alpha=v_alpha)

        if reuse_nonlin:
            print(f"  [{horizon:2d}m] Fold {fname:10s} (+SYM-LIN) in {time.time()-tf:5.1f}s", flush=True)
            continue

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

            # 6th Orthogonal Paradigm: Bagged Exact Antisymmetric Smooth Neural Network
            mlp_m = BaggedAntiSymMLP(
                perm, sign, seeds=mlp_seeds,
                h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192,
            ).fit(Xtr_g[::mlp_stride], yp[::mlp_stride].astype(np.float32), wp[::mlp_stride])

            # Exact Paired Mirror-Augmented GBDTs (X[::s] + T(X[::s]), zero bull/bear leaf drift!)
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
            )
            cb_m.fit(Xtr_2, yp_2, sample_weight=wp_2)

            xgb_m = xgb.XGBClassifier(
                n_estimators=360, max_depth=t_depth, learning_rate=0.03,
                min_child_weight=int(2500 * h_mult * eff_scale),
                subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale,
                max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + horizon, eval_metric="logloss",
            )
            xgb_m.fit(Xtr_2, yp_2, sample_weight=wp_2)

            lgb_m = lgb.LGBMClassifier(
                n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03,
                min_child_samples=int(3500 * h_mult * eff_scale), subsample=0.75, subsample_freq=1, colsample_bytree=0.50,
                reg_alpha=30.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + horizon, verbose=-1,
            )
            lgb_m.fit(Xtr_2, yp_2, sample_weight=wp_2)
            del Xtr_2
            last_gm = mk

        Xte_b = np.column_stack([Xb_g[te], np.zeros(te.sum(), dtype=np.float32)])
        Xte_e = np.column_stack([Xe_g[te], np.ones(te.sum(), dtype=np.float32)])
        Xte_bm = apply_mirror(Xte_b, perm, sign)
        Xte_em = apply_mirror(Xte_e, perm, sign)

        # Antisymmetric TTA: exact 0.5 * (logit(x) - logit(T(x))) for all 3 GBDT families!
        oof["cb"]["B"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_bm)[:, 1]))
        oof["cb"]["E"][te] = 0.5 * (_logit_clip(cb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(cb_m.predict_proba(Xte_em)[:, 1]))
        oof["xgb"]["B"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_b)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_bm)[:, 1]))
        oof["xgb"]["E"][te] = 0.5 * (_logit_clip(xgb_m.predict_proba(Xte_e)[:, 1]) - _logit_clip(xgb_m.predict_proba(Xte_em)[:, 1]))
        oof["lgb"]["B"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_b)) - _logit_clip(lgb_m.booster_.predict(Xte_bm)))
        oof["lgb"]["E"][te] = 0.5 * (_logit_clip(lgb_m.booster_.predict(Xte_e)) - _logit_clip(lgb_m.booster_.predict(Xte_em)))
        oof["mlp"]["B"][te] = mlp_m.predict_logits(Xte_b)
        oof["mlp"]["E"][te] = mlp_m.predict_logits(Xte_e)
        print(f"  [{horizon:2d}m] Fold {fname:10s} ({'+SYM+MLP' if refit_g else 'predict ':8s}) in {time.time()-tf:5.1f}s", flush=True)

    print(f"  [{horizon:2d}m] Stage-1 finished in {time.time()-t0:.1f}s", flush=True)
    return {"horizon": horizon, "folds": folds, "oof": oof, "mirror_linear_v71": True, "drop_raw_carry": drop_raw_carry}


def evaluate_payout_table(sym_res: dict, n_days: float, payout: float, target_vols=(2, 5, 10, 20, 25, 50, 75, 100, 125, 150, 200)) -> pd.DataFrame:
    df = evaluate_by_daily_volume(sym_res, n_days, target_daily_volumes=list(target_vols))
    win_profit = STAKE_PER_TRADE * payout
    be = 1.0 / (1.0 + payout) * 100.0
    df["pnl"] = (df["wins"] * win_profit - (df["trades"] - df["wins"]) * STAKE_PER_TRADE).round(1)
    df["roi_pct"] = (df["pnl"] / (df["trades"] * STAKE_PER_TRADE) * 100.0).round(2)
    df["edge_vs_be_pct"] = (df["win_rate_pct"] - be).round(2)
    return df


def export_trade_log(sym_res: dict, threshold: float, payout: float, out_csv: Path) -> None:
    rows = []
    win_profit = STAKE_PER_TRADE * payout
    for sym, d in sym_res.items():
        res = simulate_trades_vectorized(d["probs"], d["entry_price"], d["settle_price"], d["valid_px"], threshold=threshold, cooldown=0)
        if res["trades"] == 0:
            continue
        idx = res["indices"]
        probs = d["probs"][idx]
        is_long = probs >= 0.5
        rows.append(pd.DataFrame({
            "timestamp_utc": d["timestamps"][idx].strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": sym,
            "direction": np.where(is_long, "LONG", "SHORT"),
            "prob_up": np.round(probs, 5),
            "confidence": np.round(np.maximum(probs, 1.0 - probs), 5),
            "entry_price": np.round(d["entry_price"][idx], 4),
            "settle_price": np.round(d["settle_price"][idx], 4),
            "result": np.where(res["is_win"], "WIN", "LOSS"),
            "pnl": np.where(res["is_win"], win_profit, -STAKE_PER_TRADE),
        }))
    if rows:
        out = pd.concat(rows, ignore_index=True).sort_values(["timestamp_utc", "symbol"])
        out["cum_pnl"] = out["pnl"].cumsum().round(2)
        out.to_csv(out_csv, index=False)


def evaluate_calibrated_pwin_portfolio(results_list: list[dict], label: str, export_trades_csv: Path | None = None) -> pd.DataFrame:
    n_days = results_list[0]["n_days"]
    all_c, all_win, all_pay, all_h, all_ts, all_sym, all_dir, all_ep, all_sp = [], [], [], [], [], [], [], [], []
    for res in results_list:
        h = res["horizon"]
        pay = res["payout"]
        for sym, d in res["sym_res"].items():
            mask = d["valid_px"] & np.isfinite(d["probs"])
            p = d["probs"][mask]
            conf = np.maximum(p, 1.0 - p)
            is_long = p >= 0.5
            diff = d["settle_price"][mask] - d["entry_price"][mask]
            is_win = np.where(is_long, diff > 0.0, diff < 0.0)
            all_c.append(conf)
            all_win.append(is_win)
            all_pay.append(np.full(len(conf), pay, dtype=np.float32))
            all_h.append(np.full(len(conf), h, dtype=np.int32))
            all_ts.append(d["timestamps"][mask].strftime("%Y-%m-%d %H:%M:%S").values)
            all_sym.append(np.full(len(conf), sym))
            all_dir.append(np.where(is_long, "LONG", "SHORT"))
            all_ep.append(d["entry_price"][mask])
            all_sp.append(d["settle_price"][mask])

    c_all = np.concatenate(all_c)
    win_all = np.concatenate(all_win)
    pay_all = np.concatenate(all_pay)
    h_all = np.concatenate(all_h)
    order = np.argsort(-c_all)

    rows = []
    for dv in (2, 5, 10, 20, 25, 50, 75, 100, 125, 150, 200):
        k = int(round(dv * n_days))
        idx = order[:k]
        w = int(np.sum(win_all[idx]))
        pnl = float(np.sum(np.where(win_all[idx], STAKE_PER_TRADE * pay_all[idx], -STAKE_PER_TRADE)))
        rows.append({
            "target_daily": dv,
            "threshold": round(float(c_all[idx[-1]]), 4),
            "trades": k,
            "wins": w,
            "win_rate_pct": round(w / k * 100.0, 2),
            "pnl": round(pnl, 1),
            "roi_pct": round(pnl / (k * STAKE_PER_TRADE) * 100.0, 2),
            "share_10m_pct": round(float(np.mean(h_all[idx] == 10)) * 100.0, 1),
            "share_30m_pct": round(float(np.mean(h_all[idx] == 30)) * 100.0, 1),
            "share_60m_pct": round(float(np.mean(h_all[idx] == 60)) * 100.0, 1),
        })

    if export_trades_csv is not None:
        k100 = int(round(100 * n_days))
        i100 = order[:k100]
        ts_a = np.concatenate(all_ts)[i100]
        sym_a = np.concatenate(all_sym)[i100]
        dir_a = np.concatenate(all_dir)[i100]
        ep_a = np.concatenate(all_ep)[i100]
        sp_a = np.concatenate(all_sp)[i100]
        pnl_a = np.where(win_all[i100], STAKE_PER_TRADE * pay_all[i100], -STAKE_PER_TRADE)
        df_tr = pd.DataFrame({
            "timestamp_utc": ts_a,
            "symbol": sym_a,
            "horizon_m": h_all[i100],
            "direction": dir_a,
            "confidence": np.round(c_all[i100], 5),
            "entry_price": np.round(ep_a, 4),
            "settle_price": np.round(sp_a, 4),
            "result": np.where(win_all[i100], "WIN", "LOSS"),
            "pnl": np.round(pnl_a, 2),
        }).sort_values(["timestamp_utc", "symbol", "horizon_m"])
        df_tr["cum_pnl"] = df_tr["pnl"].cumsum().round(2)
        df_tr.to_csv(export_trades_csv, index=False)

    df_out = pd.DataFrame(rows)
    print(f"\n================ {label} ================", flush=True)
    print(df_out.to_string(index=False), flush=True)
    return df_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-10m", action="store_true", help="Only run 10-minute primary horizon")
    parser.add_argument("--rebuild-oof", action="store_true", help="Recompute Stage-1 walk-forward OOF from scratch")
    parser.add_argument("--refit-linear-only", action="store_true", help="Refit mirror-antisymmetric linear heads + zero-intercept calibrator while reusing existing exact-mirror GBDT/MLP/mag models")
    parser.add_argument("--keep-raw-carry", action="store_true", help="Keep raw un-demeaned carry level columns in linear heads (for A/B testing)")
    parser.add_argument("--skip-live-fit", action="store_true", help="Skip final full-dataset live model fit")
    args = parser.parse_args()

    t_start = time.time()
    print("Loading cached Parquet datasets (BTC, ETH, Funding, MultiPair, External Constituents, 1s Spot Micro)...", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet") if (CACHE_DIR / "multipair_1m.parquet").exists() else None
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet") if (CACHE_DIR / "external_spot_1m.parquet").exists() else None
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet") if (CACHE_DIR / "spot_1s_micro_1m.parquet").exists() else None

    print("Building V7 Dual-Representation Zero-Leakage Features (MPB Flow-Reaction + MTF/Macro + Forward-Vol)...", flush=True)
    Xb_lin, mb, _, core_idx = build_v6_linear_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1)
    Xe_lin, me, _, _ = build_v6_linear_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1)
    Xb_gbdt = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1)
    Xe_gbdt = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1)
    Mb_mag = build_forward_magnitude_features(df_btc, mb["sig10"])
    Me_mag = build_forward_magnitude_features(df_eth, me["sig10"])
    print(f"V7 Features ready: Linear={Xb_lin.shape[1]} (Core={len(core_idx)}) | SpoofFree-GBDT/MLP={Xb_gbdt.shape[1]} | Mag={Mb_mag.shape[1]} in {time.time()-t_start:.1f}s", flush=True)

    horizons = [10] if args.only_10m else [10, 30, 60]
    stage1_cache = {}
    if OOF_CACHE_PATH.exists() and not args.rebuild_oof:
        with open(OOF_CACHE_PATH, "rb") as fp:
            stage1_cache = pickle.load(fp)
        print(f"Loaded V7 Stage-1 Walk-Forward OOF cache from {OOF_CACHE_PATH}", flush=True)

    v6_cache = {}
    if V6_OOF_CACHE_PATH.exists() and not args.rebuild_oof:
        with open(V6_OOF_CACHE_PATH, "rb") as fp:
            v6_cache = pickle.load(fp)

    drop_raw_carry = not args.keep_raw_carry
    updated_cache = False
    for h in horizons:
        cached_h = stage1_cache.get(h)
        need_refit = (
            cached_h is None
            or len(cached_h["oof"]["bohn_full"]["B"]) != len(Xb_lin)
            or "mlp" not in cached_h["oof"]
            or not cached_h.get("mirror_linear_v71")
            or cached_h.get("drop_raw_carry") != drop_raw_carry
            or args.refit_linear_only
        )
        if need_refit:
            reuse_nl = cached_h if (args.refit_linear_only and not args.rebuild_oof and cached_h is not None) else None
            stage1_cache[h] = run_stage1_walk_forward(
                h, Xb_lin, Xe_lin, Xb_gbdt, Xe_gbdt, Mb_mag, Me_mag,
                df_btc, mb, df_eth, me, core_idx,
                v6_reuse=v6_cache.get(h),
                reuse_nl=reuse_nl,
                drop_raw_carry=drop_raw_carry,
            )
            updated_cache = True
    if updated_cache:
        with open(OOF_CACHE_PATH, "wb") as fp:
            pickle.dump(stage1_cache, fp)

    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    tm = (ts >= TEST_S) & (ts <= TEST_E)
    n_days = (ts[tm].max() - ts[tm].min()).total_seconds() / 86400.0

    # Combine V7 6-family components & compute strictly causal rolling scales for LinNL-Gap gating
    z_lin_map, z_nl_map, z_dual = {}, {}, {}
    rstd_lin_last, rstd_nl_last = {}, {}
    for h in horizons:
        oo = stage1_cache[h]["oof"]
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
            z_lin_map[h][sk] = zl
            z_nl_map[h][sk] = znl
            z_dual[h][sk] = zd

    z_fin = {}
    for h in horizons:
        oo = stage1_cache[h]["oof"]
        z_fin[h] = {}
        lin_stds, nl_stds = [], []
        for sk in ("B", "E"):
            zf = z_dual[h][sk].copy()
            if h == 10 and 30 in z_dual:
                zf = zf + 0.14 * np.nan_to_num(z_dual[30][sk], nan=0.0)
                if 60 in z_dual:
                    zf = zf + 0.05 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 30 and 10 in z_dual:
                zf = zf + 0.15 * np.nan_to_num(z_dual[10][sk], nan=0.0)
                if 60 in z_dual:
                    zf = zf + 0.08 * np.nan_to_num(z_dual[60][sk], nan=0.0)
            elif h == 60 and 30 in z_dual:
                zf = zf + 0.15 * np.nan_to_num(z_dual[30][sk], nan=0.0)

            # Strictly causal Linear-vs-NonLinear Epistemic Disagreement Gating (trailing 14d rolling std, shift(1)!)
            sl = pd.Series(z_lin_map[h][sk])
            sn = pd.Series(z_nl_map[h][sk])
            rs_l = sl.rolling(20160, min_periods=2000).std().shift(1).bfill()
            rs_n = sn.rolling(20160, min_periods=2000).std().shift(1).bfill()
            lin_stds.append(float(rs_l.dropna().iloc[-1]))
            nl_stds.append(float(rs_n.dropna().iloc[-1]))
            epi_gap = np.abs((sl / np.maximum(rs_l, 1e-6)).values - (sn / np.maximum(rs_n, 1e-6)).values)
            epi_mult = 1.0 / (1.0 + LIN_NL_GAP_LAM * np.nan_to_num(epi_gap, nan=0.0))

            vm = np.nan_to_num(oo["vol_mult"][sk], nan=1.0)
            z_fin[h][sk] = zf * epi_mult * vm

        rstd_lin_last[h] = float(np.mean(lin_stds))
        rstd_nl_last[h] = float(np.mean(nl_stds))

    results = {}
    summary = {}
    seed_confs_by_h = {}
    lin_names = list(Xb_lin.columns)
    gbdt_names = list(Xb_gbdt.columns)

    for h in horizons:
        payout = PAYOUT_BY_HORIZON[h]
        ep_b, sp_b, vp_b, y_b, z_b, lm_b = make_targets(df_btc, mb, h)
        ep_e, sp_e, vp_e, y_e, z_e, lm_e = make_targets(df_eth, me, h)

        z_unit = {}
        rstd_last_list = []
        for sk in ("B", "E"):
            s = pd.Series(z_fin[h][sk])
            rstd = s.rolling(50400, min_periods=10000).std().shift(1).bfill()
            z_unit[sk] = (s / np.maximum(rstd, 1e-6)).values
            rstd_last_list.append(float(rstd.dropna().iloc[-1]))
        rstd_last = float(np.mean(rstd_last_list))

        p_cal = {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)}
        # Strictly causal Pre-Test seed confidences for trailing 7-day adaptive threshold
        seed_pre = (ts >= TEST_S - pd.Timedelta(days=10)) & (ts < TEST_S)
        cut_pre0 = TEST_S - pd.Timedelta(days=10) - pd.Timedelta(minutes=h)
        cm_b0 = (ts >= CAL_WARM_START) & (ts < cut_pre0) & np.isfinite(y_b) & np.isfinite(z_unit["B"])
        cm_e0 = (ts >= CAL_WARM_START) & (ts < cut_pre0) & np.isfinite(y_e) & np.isfinite(z_unit["E"])
        if cm_b0.sum() > 1000 and cm_e0.sum() > 1000:
            lr0 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
                np.concatenate([z_unit["B"][cm_b0], z_unit["E"][cm_e0]]).reshape(-1, 1),
                np.concatenate([y_b[cm_b0], y_e[cm_e0]]).astype(int),
            )
            p_pre_b = lr0.predict_proba(np.nan_to_num(z_unit["B"][seed_pre]).reshape(-1, 1))[:, 1]
            p_pre_e = lr0.predict_proba(np.nan_to_num(z_unit["E"][seed_pre]).reshape(-1, 1))[:, 1]
            seed_confs = np.column_stack([np.maximum(p_pre_b, 1.0 - p_pre_b), np.maximum(p_pre_e, 1.0 - p_pre_e)])
        else:
            seed_confs = np.empty((0, 2), dtype=np.float32)
        seed_confs_by_h[h] = seed_confs

        for fname, t_s, t_e in stage1_cache[h]["folds"]:
            if t_s < TEST_S:
                continue
            cut = t_s - pd.Timedelta(minutes=h)
            te = (ts >= t_s) & (ts < t_e)
            cm_b = (ts >= CAL_WARM_START) & (ts < cut) & np.isfinite(y_b) & np.isfinite(z_unit["B"])
            cm_e = (ts >= CAL_WARM_START) & (ts < cut) & np.isfinite(y_e) & np.isfinite(z_unit["E"])
            X_tr = np.concatenate([z_unit["B"][cm_b], z_unit["E"][cm_e]]).reshape(-1, 1)
            y_tr = np.concatenate([y_b[cm_b], y_e[cm_e]]).astype(int)
            lr = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(X_tr, y_tr)
            for sk in ("B", "E"):
                p_cal[sk][te] = lr.predict_proba(np.nan_to_num(z_unit[sk][te]).reshape(-1, 1))[:, 1]

        sym_res = {
            "BTCUSDT": {"probs": p_cal["B"][tm], "entry_price": ep_b[tm], "settle_price": sp_b[tm], "valid_px": vp_b[tm], "timestamps": ts[tm]},
            "ETHUSDT": {"probs": p_cal["E"][tm], "entry_price": ep_e[tm], "settle_price": sp_e[tm], "valid_px": vp_e[tm], "timestamps": ts[tm]},
        }
        auc_b = roc_auc_score(y_b[tm][np.isfinite(y_b[tm])], sym_res["BTCUSDT"]["probs"][np.isfinite(y_b[tm])])
        auc_e = roc_auc_score(y_e[tm][np.isfinite(y_e[tm])], sym_res["ETHUSDT"]["probs"][np.isfinite(y_e[tm])])

        pareto = evaluate_payout_table(sym_res, n_days, payout)
        th_table = evaluate_combined_portfolio(sym_res, n_days)
        th_table["pnl"] = (th_table["wins"] * (STAKE_PER_TRADE * payout) - th_table["losses"] * STAKE_PER_TRADE).round(1)
        th_table["roi_pct"] = np.where(th_table["trades"] > 0, (th_table["pnl"] / (th_table["trades"] * STAKE_PER_TRADE) * 100.0).round(2), 0.0)

        th100 = float(pareto[pareto["target_daily"] == 100].iloc[0]["threshold"])
        monthly = monthly_breakdown(sym_res, threshold=th100, cooldown=0)
        monthly["pnl"] = (monthly["wins"] * (STAKE_PER_TRADE * payout) - (monthly["trades"] - monthly["wins"]) * STAKE_PER_TRADE).round(1)
        monthly["roi_pct"] = (monthly["pnl"] / (monthly["trades"] * STAKE_PER_TRADE) * 100.0).round(2)

        non_ov = evaluate_non_overlapping(sym_res, n_days, horizon=h, payout=payout)
        adapt7 = evaluate_adaptive_rolling(sym_res, seed_confs.ravel(), n_days, payout=payout)

        print(f"\n[{h}m V7 6-FAMILY MIRROR-SYMMETRIC 91-DAY STRICT OOS] BTC AUC={auc_b:.4f} | ETH AUC={auc_e:.4f}", flush=True)
        print(pareto.to_string(index=False), flush=True)
        print(f"\n[{h}m Strict Non-Overlapping (1 active trade/symbol at a time)]", flush=True)
        print(non_ov.to_string(index=False), flush=True)
        print(f"\n[{h}m Strictly Causal 7-Day Adaptive Rolling Threshold]", flush=True)
        print(adapt7.to_string(index=False), flush=True)
        print(f"\n[{h}m Monthly Breakdown @ ~100 orders/day (th={th100:.4f})]", flush=True)
        print(monthly.to_string(index=False), flush=True)

        pareto.to_csv(REPORT_DIR / f"backtest_{h}m_pareto.csv", index=False)
        th_table.to_csv(REPORT_DIR / f"backtest_{h}m_thresholds.csv", index=False)
        monthly.to_csv(REPORT_DIR / f"backtest_{h}m_monthly_100d.csv", index=False)
        non_ov.to_csv(REPORT_DIR / f"backtest_{h}m_non_overlap.csv", index=False)
        adapt7.to_csv(REPORT_DIR / f"backtest_{h}m_adaptive_7d.csv", index=False)
        if h == 10:
            export_trade_log(sym_res, th100, payout, REPORT_DIR / "backtest_10m_trades_100perday.csv")

        cm_b_all = (ts >= CAL_WARM_START) & np.isfinite(y_b) & np.isfinite(z_unit["B"])
        cm_e_all = (ts >= CAL_WARM_START) & np.isfinite(y_e) & np.isfinite(z_unit["E"])
        live_cal = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
            np.concatenate([z_unit["B"][cm_b_all], z_unit["E"][cm_e_all]]).reshape(-1, 1),
            np.concatenate([y_b[cm_b_all], y_e[cm_e_all]]).astype(int),
        )
        super_pref = MODEL_DIR / f"live_super_{h}m"
        if not args.skip_live_fit:
            tl = time.time()
            ref_now = ts.max() + pd.Timedelta(minutes=1)
            if args.refit_linear_only and Path(str(super_pref) + ".pkl").exists():
                live_super = DualRepSuperEnsemble.load(super_pref)
                core_names_h = [lin_names[i] for i in core_idx]
                live_super.bohn_full = FourHeadBohningEnsemble(
                    lin_names, horizon=h, half_life=55.0, l2_main=45000.0,
                    mirror_antisym=True, drop_raw_carry=drop_raw_carry,
                ).fit(Xb_lin.values, y_b, z_b, ts, Xe_lin.values, y_e, z_e, ts, ref_ts=ref_now)
                live_super.bohn_core = FourHeadBohningEnsemble(
                    core_names_h, horizon=h, half_life=52.0, l2_main=16000.0,
                    mirror_antisym=True, drop_raw_carry=drop_raw_carry,
                ).fit(Xb_lin.values[:, core_idx], y_b, z_b, ts, Xe_lin.values[:, core_idx], y_e, z_e, ts, ref_ts=ref_now)
            else:
                live_super = DualRepSuperEnsemble(
                    lin_names, core_idx, gbdt_names, horizon=h,
                    vol_mod_alpha=VOL_MOD_ALPHA.get(h, 0.0),
                    lin_nl_gap_lam=LIN_NL_GAP_LAM,
                )
                live_super.fit_stage1(
                    Xb_lin.values, Xe_lin.values,
                    Xb_gbdt.values, Xe_gbdt.values,
                    y_b, z_b, y_e, z_e,
                    ts, ref_ts=ref_now, fit_gbdts=True,
                )
                live_mag = ForwardMagnitudeModel(horizon=h, l2=2000.0, half_life=90.0).fit(
                    Mb_mag, lm_b, mb["sig10"].values, ts,
                    Me_mag, lm_e, me["sig10"].values, ts,
                    ref_ts=ref_now,
                )
                live_super.mag_model = live_mag
            live_super.z_lin_std = rstd_lin_last[h]
            live_super.z_nl_std = rstd_nl_last[h]
            live_super.z_scale_std = rstd_last
            live_super.calibrator = live_cal
            live_super.save(super_pref)
            live_super.bohn_full.save(MODEL_DIR / f"live_model_{h}m")
            print(
                f"  Saved V7.1 Full-Antisym live models -> {super_pref}.pkl "
                f"(cal_coef={float(live_cal.coef_[0,0]):.4f}, cal_int={float(live_cal.intercept_[0]):.4f}, {time.time()-tl:.1f}s)",
                flush=True,
            )
        elif Path(str(super_pref) + ".pkl").exists():
            live_super = DualRepSuperEnsemble.load(super_pref)
            live_super.z_lin_std = rstd_lin_last[h]
            live_super.z_nl_std = rstd_nl_last[h]
            live_super.z_scale_std = rstd_last
            live_super.calibrator = live_cal
            live_super.save(super_pref)
            print(f"  Updated live calibrator on existing {super_pref}.pkl", flush=True)

        results[h] = {
            "horizon": h, "payout": payout, "auc_btc": round(float(auc_b), 5), "auc_eth": round(float(auc_e), 5),
            "n_days": round(float(n_days), 2), "threshold_100d": round(th100, 5),
            "sym_res": sym_res, "pareto": pareto, "monthly": monthly,
        }
        summary[f"{h}m"] = {
            "payout": payout,
            "auc_btc": results[h]["auc_btc"],
            "auc_eth": results[h]["auc_eth"],
            "threshold_100d": results[h]["threshold_100d"],
            "at_100_per_day": pareto[pareto["target_daily"] == 100].iloc[0].to_dict(),
            "at_50_per_day": pareto[pareto["target_daily"] == 50].iloc[0].to_dict(),
            "at_25_per_day": pareto[pareto["target_daily"] == 25].iloc[0].to_dict(),
            "at_10_per_day": pareto[pareto["target_daily"] == 10].iloc[0].to_dict(),
            "at_5_per_day": pareto[pareto["target_daily"] == 5].iloc[0].to_dict(),
            "at_2_per_day": pareto[pareto["target_daily"] == 2].iloc[0].to_dict(),
            "adaptive_7d_100d": adapt7[adapt7["target_daily"] == 100].iloc[0].to_dict(),
            "non_overlap_60": non_ov[non_ov["threshold"] == 0.60].iloc[0].to_dict(),
        }

    if not args.only_10m:
        p10_30 = evaluate_calibrated_pwin_portfolio(
            [results[10], results[30]],
            "V7 6-FAMILY MIRROR-SYMMETRIC: 10m (80%) + 30m (85%) CAUSALLY-CALIBRATED PORTFOLIO",
            export_trades_csv=REPORT_DIR / "backtest_portfolio_trades_100perday.csv",
        )
        p10_30.to_csv(REPORT_DIR / "backtest_10m_30m_pwin_portfolio.csv", index=False)

        seed_10_30 = np.column_stack([seed_confs_by_h[10], seed_confs_by_h[30]]).ravel() if len(seed_confs_by_h[10]) > 0 else np.array([], dtype=np.float32)
        adapt_10_30 = evaluate_adaptive_portfolio_rolling([results[10], results[30]], seed_10_30)
        print("\n================ V7 10m + 30m CAUSAL 7-DAY ADAPTIVE PORTFOLIO + 1/4 KELLY SIZING ================", flush=True)
        print(adapt_10_30.to_string(index=False), flush=True)
        adapt_10_30.to_csv(REPORT_DIR / "backtest_10m_30m_adaptive_7d_kelly.csv", index=False)

        kelly_10_30 = evaluate_kelly_tiered_sizing([results[10], results[30]])
        print("\n================ V7 10m + 30m FIXED-THRESHOLD 1/4 KELLY TIERED SIZING ================", flush=True)
        print(kelly_10_30.to_string(index=False), flush=True)
        kelly_10_30.to_csv(REPORT_DIR / "backtest_10m_30m_kelly_fixed.csv", index=False)

        p_all = evaluate_calibrated_pwin_portfolio(
            [results[10], results[30], results[60]],
            "V7 6-FAMILY MIRROR-SYMMETRIC: ALL 6 STREAMS (10m + 30m + 60m) PORTFOLIO",
        )
        p_all.to_csv(REPORT_DIR / "backtest_multi_horizon_ev_portfolio.csv", index=False)

        seed_all = np.column_stack([seed_confs_by_h[10], seed_confs_by_h[30], seed_confs_by_h[60]]).ravel() if len(seed_confs_by_h[10]) > 0 else np.array([], dtype=np.float32)
        adapt_all = evaluate_adaptive_portfolio_rolling([results[10], results[30], results[60]], seed_all)
        print("\n================ V7 ALL 6 STREAMS CAUSAL 7-DAY ADAPTIVE PORTFOLIO + 1/4 KELLY ================", flush=True)
        print(adapt_all.to_string(index=False), flush=True)
        adapt_all.to_csv(REPORT_DIR / "backtest_all6_adaptive_7d_kelly.csv", index=False)

        summary["portfolio_10m_30m_100d"] = p10_30[p10_30["target_daily"] == 100].iloc[0].to_dict()
        summary["portfolio_10m_30m_50d"] = p10_30[p10_30["target_daily"] == 50].iloc[0].to_dict()
        summary["portfolio_10m_30m_25d"] = p10_30[p10_30["target_daily"] == 25].iloc[0].to_dict()
        summary["portfolio_10m_30m_10d"] = p10_30[p10_30["target_daily"] == 10].iloc[0].to_dict()
        summary["portfolio_10m_30m_5d"] = p10_30[p10_30["target_daily"] == 5].iloc[0].to_dict()
        summary["portfolio_10m_30m_adaptive_7d_100d"] = adapt_10_30[adapt_10_30["target_daily"] == 100].iloc[0].to_dict()
        summary["portfolio_10m_30m_kelly_100d"] = kelly_10_30[kelly_10_30["target_daily"] == 100].iloc[0].to_dict()
        summary["portfolio_all6_100d"] = p_all[p_all["target_daily"] == 100].iloc[0].to_dict()
        summary["portfolio_all6_adaptive_7d_100d"] = adapt_all[adapt_all["target_daily"] == 100].iloc[0].to_dict()

    (REPORT_DIR / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll V7 training, live model export & backtesting completed in {time.time()-t_start:.1f}s! Reports -> {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
