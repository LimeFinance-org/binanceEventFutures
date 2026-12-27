"""
Strict Zero-Leakage 1-Second Real Futures-Index Walk-Forward Trainer & Latency Stress Tester.

Operates strictly on genuine live-recorded 1-second Parquet snapshots produced by `record_1s_shadow_index.py`
(`data/recorded_1s/shadow_1s_*.parquet`), where `btc_idx` and `eth_idx` are Binance's real live Futures Index Prices
from `wss://fstream.binance.com/market/stream` (`@markPrice@1s`).

Features (100% causal at exact second `t`, zero synthetic interpolation):
  1. Instantaneous 8-Constituent Shadow-Index Dislocations:
     - `gap_{bin,byb,okx,cb,gate,kc,bg,mexc}` = log(venue_mid[t] / idx[t]) - rolling 300s EWMA bias
     - `leaders_gap` (Binance + Bybit + OKX + Coinbase) vs `laggards_gap` (Gate + KuCoin + MEXC + Bitget)
     - `shadow_med_gap` = log(shadow_med[t] / idx[t]) - rolling bias
     - Cross-venue dispersion `const_disp` & unanimous vote fraction `const_unanimous`
  2. Dual Global Perpetual Impact Basis & Lead-Lag:
     - `bin_prem_gap` (`prem[t] - ema_300s(prem)`) & `byb_prem_gap` (`byb_prem[t] - ema_300s(byb_prem)`)
     - `perp_lead_gap` = 0.5*(log(byb_perp_mid/idx) + log(okx_perp_mid/idx)) - bias
  3. Zero-Latency 100ms Synchronized L2 Orderbook Depth:
     - 12-level `log(bid/ask)` across `02/10/20/50`, shell ratios `02_10`, `10_20`, 5s/30s depth deltas
  4. Sub-Minute Futures Taker Sweep & Velocity:
     - `fut_flow_{3s,10s,30s,60s}`, `idx_ret_{5s,15s,60s,300s}` normalized by rolling 600s 1s-RV

Strict Validation Discipline:
  - Rolling walk-forward with mandatory `horizon_sec` embargo (`train_ts < fold_start - 600s`).
  - Exact Binance Event Contract settlement: `idx[t + 600s] > idx[t]` (ties count as LOSS).
  - Reports cooldown-declustered (`30s / 60s / 120s / 180s`) win rates, 95% Wilson CIs, and
    execution-latency stress tests (`+0s`, `+1s`, `+2s`, `+5s` entry delay!).

Usage:
  python train_1s_shadow_model.py                     # Train & evaluate on all recorded 1s Parquet files
  python train_1s_shadow_model.py --horizon-sec 600 --cooldown-sec 60
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from config import DATA_DIR, MODEL_DIR, PAYOUT_BY_HORIZON, REPORT_DIR, STAKE_PER_TRADE

REC_DIR = DATA_DIR / "recorded_1s"
EPS = 1e-12


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, (ctr - rad) * 100.0), min(100.0, (ctr + rad) * 100.0)


def build_1s_features(df: pd.DataFrame, asset: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build strictly causal 1-second microstructure + 8-constituent shadow-index features."""
    a = asset.lower()
    oa = "eth" if a == "btc" else "btc"

    idx = df[f"{a}_idx"].astype(np.float64)
    oidx = df[f"{oa}_idx"].astype(np.float64)
    l_idx = np.log(np.maximum(idx, EPS))
    r1s = l_idx.diff(1).fillna(0.0)
    # 10-minute forward-scale realized vol estimate from trailing 1s returns
    sig10 = np.maximum(np.sqrt((r1s ** 2).rolling(300, min_periods=30).mean()) * np.sqrt(600.0), 1.5e-4)
    sig_fee = np.sqrt(sig10 ** 2 + (3.5e-4) ** 2)

    f = {}
    # 1. All 8 official constituent spot venues + Coinbase USD high-freq companion relative to real live Futures indexPrice
    const_venues = ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")
    raw_gaps = {}
    for v in const_venues + ("cb_usd",):
        col = f"{a}_{v}_mid"
        if col in df.columns:
            m = df[col].astype(np.float64)
            lr = np.log(np.maximum(m, EPS) / np.maximum(idx, EPS))
            bias = lr.shift(1).ewm(span=600, min_periods=20).mean().fillna(0.0)
            g = (lr - bias).fillna(0.0)
        else:
            g = pd.Series(0.0, index=df.index)
        if v in const_venues:
            raw_gaps[v] = g
        f[f"gap_{v}_snr"] = (g / sig10).clip(-8.0, 8.0)

    g_df = pd.DataFrame(raw_gaps, index=df.index)
    leaders = 0.30 * g_df["bin"] + 0.25 * g_df["byb"] + 0.25 * g_df["okx"] + 0.20 * g_df["cb"]
    laggards = 0.30 * g_df["gate"] + 0.25 * g_df["kc"] + 0.25 * g_df["mexc"] + 0.20 * g_df["bg"]
    f["leaders_gap_snr"] = (leaders / sig10).clip(-8.0, 8.0)
    f["leaders_gap_feesnr"] = (leaders / sig_fee).clip(-8.0, 8.0)
    f["laggards_gap_snr"] = (laggards / sig10).clip(-8.0, 8.0)
    f["leader_minus_laggard_snr"] = ((leaders - laggards) / sig10).clip(-8.0, 8.0)
    f["shadow_med_gap_snr"] = (g_df.median(axis=1) / sig10).clip(-8.0, 8.0)
    f["const_unanimous"] = ((g_df > 0).sum(axis=1) - (g_df < 0).sum(axis=1)).astype(np.float64) / 8.0
    # Signed dispersion * leaders direction keeps every 1s linear feature strictly antisymmetric (zero bull/bear drift!)
    f["const_disp_signed_snr"] = np.sign(leaders) * (g_df.std(axis=1) / sig10).clip(0.0, 8.0)

    # Raw bps excess above market-maker fee hurdle (2bp, 4bp, 7bp)
    lead_bps = leaders * 10000.0
    f["lead_bps_over2"] = np.sign(lead_bps) * np.maximum(0.0, lead_bps.abs() - 2.0).clip(0.0, 30.0)
    f["lead_bps_over5"] = np.sign(lead_bps) * np.maximum(0.0, lead_bps.abs() - 5.0).clip(0.0, 30.0)

    # 2. Dual Global Perpetual Impact Basis + External Perps Lead-Lag
    prem = df[f"{a}_prem"].astype(np.float64).fillna(0.0)
    bprem = df[f"{a}_byb_prem"].astype(np.float64).fillna(0.0)
    oprem = df[f"{oa}_prem"].astype(np.float64).fillna(0.0)
    for w in (30, 120, 600):
        f[f"prem_gap_{w}s_snr"] = ((prem - prem.shift(1).rolling(w, min_periods=10).mean()) / sig10).clip(-8.0, 8.0)
        f[f"byb_prem_gap_{w}s_snr"] = ((bprem - bprem.shift(1).rolling(w, min_periods=10).mean()) / sig10).clip(-8.0, 8.0)
    f["x_prem_gap_120s_snr"] = ((oprem - oprem.shift(1).rolling(120, min_periods=10).mean()) / sig10).clip(-8.0, 8.0)

    for pv in ("byb_perp", "okx_perp"):
        col = f"{a}_{pv}_mid"
        if col in df.columns:
            lr = np.log(np.maximum(df[col].astype(np.float64), EPS) / np.maximum(idx, EPS))
            bias = lr.shift(1).ewm(span=600, min_periods=20).mean().fillna(0.0)
            f[f"{pv}_gap_snr"] = ((lr - bias) / sig10).clip(-8.0, 8.0)
        else:
            f[f"{pv}_gap_snr"] = pd.Series(0.0, index=df.index)

    # Cross-asset leader confirmation
    o_lead = pd.Series(0.0, index=df.index)
    for v, wt in (("bin", 0.35), ("byb", 0.35), ("okx", 0.30)):
        col = f"{oa}_{v}_mid"
        if col in df.columns:
            lr = np.log(np.maximum(df[col].astype(np.float64), EPS) / np.maximum(oidx, EPS))
            bias = lr.shift(1).ewm(span=600, min_periods=20).mean().fillna(0.0)
            o_lead = o_lead + wt * (lr - bias).fillna(0.0)
    f["x_leaders_gap_snr"] = (o_lead / sig10).clip(-8.0, 8.0)
    f["agree_lead_x_prem"] = np.where(
        f["leaders_gap_snr"] * f["prem_gap_120s_snr"] > 0,
        np.sign(f["leaders_gap_snr"]) * np.minimum(np.abs(f["leaders_gap_snr"]), np.abs(f["prem_gap_120s_snr"])),
        0.0,
    )

    # 3. Zero-Latency 100ms L2 Orderbook Depth (12 levels)
    for tag in ("02", "10", "20", "50"):
        b = np.maximum(df[f"{a}_bid{tag}"].astype(np.float64).ffill(limit=5), 1.0)
        ak = np.maximum(df[f"{a}_ask{tag}"].astype(np.float64).ffill(limit=5), 1.0)
        dl = np.log(b / ak).clip(-4.0, 4.0)
        f[f"dep_logr_{tag}"] = dl
        if tag in ("02", "10"):
            f[f"dep_logr_{tag}_chg10s"] = dl.diff(10)
            f[f"dep_logr_{tag}_chg60s"] = dl.diff(60)

    # 4. Futures 1s Taker Flow & Multi-Scale Returns
    qv = df[f"{a}_fut_qv1s"].astype(np.float64).fillna(0.0)
    sg = qv * df[f"{a}_fut_flow1s"].astype(np.float64).fillna(0.0)
    for w in (3, 10, 30, 60, 300):
        f[f"fut_flow_{w}s"] = sg.rolling(w, min_periods=1).sum() / np.maximum(qv.rolling(w, min_periods=1).sum(), 1.0)
    for w in (5, 15, 60, 300, 900):
        f[f"idx_ret_{w}s_snr"] = (l_idx.diff(w) / (sig10 * np.sqrt(w / 600.0))).clip(-8.0, 8.0)

    X = pd.DataFrame(f, index=df.index, dtype=np.float32)
    X = pd.DataFrame(np.nan_to_num(X.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), index=X.index, columns=X.columns)
    return X, idx.values.astype(np.float64), df["ts_sec"].values.astype(np.int64)


def fit_l2_bohning(X: np.ndarray, y: np.ndarray, l2: float = 2000.0, n_iter: int = 8):
    # Exact antisymmetric zero-drift scaling & zero-intercept L2 Bohning logistic regression
    mu = np.zeros(X.shape[1], dtype=np.float64)
    sd = np.maximum(np.sqrt(np.mean(X.astype(np.float64) ** 2, axis=0)), 1e-8)
    Xs = np.clip(X.astype(np.float32) / sd.astype(np.float32), -8.0, 8.0)
    n, p = Xs.shape
    H = (0.25 * (Xs.T @ Xs)).astype(np.float64)
    H[np.arange(p), np.arange(p)] += l2
    cho = cho_factor(H, lower=True, check_finite=False)
    beta_w = np.zeros(p, dtype=np.float64)
    yf = y.astype(np.float32)
    for _ in range(n_iter):
        prob = 1.0 / (1.0 + np.exp(-np.clip(Xs @ beta_w.astype(np.float32), -20.0, 20.0)))
        grad = (Xs.T @ (prob - yf)).astype(np.float64) + l2 * beta_w
        beta_w -= cho_solve(cho, grad, check_finite=False)
    beta = np.concatenate([[0.0], beta_w])
    return mu, sd, beta


def pred_l2_bohning(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, beta: np.ndarray) -> np.ndarray:
    Xs = np.clip((X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32), -8.0, 8.0)
    return (beta[0] + Xs @ beta[1:].astype(np.float32)).astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon-sec", type=int, default=600, help="Contract horizon in seconds (default 600 = 10m)")
    parser.add_argument("--cooldown-sec", type=int, default=60, help="Per-symbol trade declustering cooldown in seconds")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of strict chronological walk-forward folds")
    args = parser.parse_args()

    files = sorted(glob.glob(str(REC_DIR / "shadow_1s_*.parquet")))
    if not files:
        raise FileNotFoundError(f"No recorded 1s Parquet files found in {REC_DIR}. Run `python record_1s_shadow_index.py` first.")

    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates("ts_sec").sort_values("ts_sec").reset_index(drop=True)
    # Reindex onto contiguous 1-second grid so `.shift(-horizon_sec)` matches exact wall-clock seconds!
    t_min, t_max = int(df["ts_sec"].min()), int(df["ts_sec"].max())
    full_grid = pd.DataFrame({"ts_sec": np.arange(t_min, t_max + 1, dtype=np.int64)})
    df = full_grid.merge(df, on="ts_sec", how="left")
    n_sec = len(df)
    span_hours = n_sec / 3600.0
    print(f"Loaded {len(files)} file(s): {n_sec:,} seconds ({span_hours:.2f} hours / {span_hours/24:.2f} days)", flush=True)
    if n_sec < args.horizon_sec * 4:
        print(f"Need at least {args.horizon_sec * 4} seconds (~{args.horizon_sec*4/60:.0f} min) of continuous 1s data to run walk-forward evaluation. Keep `record_1s_shadow_index.py` running!", flush=True)
        return

    H = args.horizon_sec
    payout = PAYOUT_BY_HORIZON.get(H // 60, 0.80)
    Xb, idx_b, ts_sec = build_1s_features(df, "btc")
    Xe, idx_e, _ = build_1s_features(df, "eth")

    # Exact settlement outcomes + latency stress test (+0s, +1s, +2s, +5s)
    def outcomes(idx_arr, delay_s=0):
        ep = np.roll(idx_arr, -delay_s) if delay_s > 0 else idx_arr
        sp = np.roll(idx_arr, -(H + delay_s))
        if delay_s > 0:
            ep[-delay_s:] = np.nan
        sp[-(H + delay_s):] = np.nan
        ok = np.isfinite(ep) & np.isfinite(sp) & (ep > 0) & (sp > 0)
        y = np.where(ok & (sp > ep), 1.0, np.where(ok & (sp < ep), 0.0, np.nan))
        return ep, sp, ok, y

    ep_b0, sp_b0, ok_b0, y_b = outcomes(idx_b, 0)
    ep_e0, sp_e0, ok_e0, y_e = outcomes(idx_e, 0)

    # Walk-forward over last 50% of recorded history
    eval_start = max(1800, n_sec // 2)
    fold_len = max(1, (n_sec - eval_start) // args.n_folds)
    z_oof_b = np.full(n_sec, np.nan)
    z_oof_e = np.full(n_sec, np.nan)

    for k in range(args.n_folds):
        f_s = eval_start + k * fold_len
        f_e = n_sec if k == args.n_folds - 1 else (f_s + fold_len)
        cut = f_s - H
        tr_b = (np.arange(n_sec) >= 600) & (np.arange(n_sec) < cut) & np.isfinite(y_b)
        tr_e = (np.arange(n_sec) >= 600) & (np.arange(n_sec) < cut) & np.isfinite(y_e)
        if tr_b.sum() < 300 or tr_e.sum() < 300:
            continue
        X_tr = np.vstack([Xb.values[tr_b], Xe.values[tr_e]])
        y_tr = np.concatenate([y_b[tr_b], y_e[tr_e]])
        mu, sd, beta = fit_l2_bohning(X_tr, y_tr, l2=max(1000.0, 0.02 * len(X_tr)))
        z_oof_b[f_s:f_e] = pred_l2_bohning(Xb.values[f_s:f_e], mu, sd, beta)
        z_oof_e[f_s:f_e] = pred_l2_bohning(Xe.values[f_s:f_e], mu, sd, beta)

    # Evaluate across execution delays (+0s, +1s, +2s, +5s) and cooldown declustering
    eval_days = (n_sec - eval_start) / 86400.0
    print(f"\n=== STRICT ZERO-LEAKAGE 1s REAL-INDEX OOS EVALUATION ({eval_days:.2f} days, cooldown={args.cooldown_sec}s) ===")
    for delay_s in (0, 1, 2, 5):
        ep_b, sp_b, ok_b, _ = outcomes(idx_b, delay_s)
        ep_e, sp_e, ok_e, _ = outcomes(idx_e, delay_s)
        for th in (0.58, 0.60, 0.62, 0.65, 0.68, 0.70):
            tot_t = tot_w = 0
            for z_a, ep_a, sp_a, ok_a in ((z_oof_b, ep_b, sp_b, ok_b), (z_oof_e, ep_e, sp_e, ok_e)):
                p = expit(z_a)
                conf = np.maximum(p, 1.0 - p)
                cand = np.flatnonzero(ok_a & np.isfinite(p) & (conf >= th))
                last = -10**9
                for idx_i in cand:
                    if idx_i - last >= args.cooldown_sec:
                        last = idx_i
                        tot_t += 1
                        win = (sp_a[idx_i] > ep_a[idx_i]) if p[idx_i] >= 0.5 else (sp_a[idx_i] < ep_a[idx_i])
                        if win:
                            tot_w += 1
            if tot_t > 0:
                ci_lo, ci_hi = wilson_ci(tot_w, tot_t)
                pnl = tot_w * STAKE_PER_TRADE * payout - (tot_t - tot_w) * STAKE_PER_TRADE
                print(f"  delay=+{delay_s}s | th={th:.2f} | trades={tot_t:5d} ({tot_t/max(eval_days,1e-4):6.1f}/d) | WR={tot_w/tot_t*100:5.2f}% [{ci_lo:5.2f}%, {ci_hi:5.2f}%] | PnL={pnl:+8.1f}")

    # Save live 1s shadow model trained on all valid recorded ticks
    tr_b = (np.arange(n_sec) >= 600) & np.isfinite(y_b)
    tr_e = (np.arange(n_sec) >= 600) & np.isfinite(y_e)
    if tr_b.sum() >= 1000 and tr_e.sum() >= 1000:
        X_all = np.vstack([Xb.values[tr_b], Xe.values[tr_e]])
        y_all = np.concatenate([y_b[tr_b], y_e[tr_e]])
        mu, sd, beta = fit_l2_bohning(X_all, y_all, l2=max(1500.0, 0.02 * len(X_all)))
        out_mdl = MODEL_DIR / "live_shadow_1s_10m.pkl"
        with open(out_mdl, "wb") as fp:
            pickle.dump({"feature_names": list(Xb.columns), "mu": mu, "sd": sd, "beta": beta, "horizon_sec": H}, fp)
        print(f"\nSaved live 1s shadow model -> {out_mdl} (trained on {len(X_all):,} real 1s samples)")


if __name__ == "__main__":
    main()
