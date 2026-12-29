"""
1s V2.2 Deep Orthogonal Iterations (Rounds S7-S11) on STRICTLY SEALED Dev Pools (< vault_1s_start_ts).

ZERO BLIND VAULT ACCESS: Strictly evaluates on ALL DEV (111.9h, 10 purged blocks) and
633-DEV (23.54h, 8 purged blocks, >=65m Purge Embargo).
Primary Yardstick: STRICT UNBIASED TOKYO LOCK-IN WR = 0.87 * WR(+1s) + 0.13 * WR(+2s).

Rounds:
  - S7: Purged-CV Zero-Intercept L2 Logistic Regression directly targeting `+1s` POST-LOCK-IN WIN
        on the 5 core orthogonal ODD physics components (ALL 111.9h, 10-block Leave-One-Block-Out
        with +-65m purge embargo!) -> discovers true empirical +1s NetEdge weights vs V2.1 hand weights!
  - S8: Impulse Acceleration (`score[t] - score[t-k]`, fresh breakout vs decaying tail) &
        Exact Slippage-Adjusted Trigger Ratio (`NetEdge / E[slip1]`) on ALL 111.9h!
  - S9: Full 633-Col Microstructure Discovery on `633-DEV` (23.54h, 8 purged blocks):
        * Cross-exchange indexes (`byb_idx`, `okx_idx`, `gate_idx` vs `bin_idx`)
        * Binance Futures trade price (`fut_last` vs `idx`) & COIN-M / Bybit Inverse (`cm_mid`, `byb_inv_mid`)
        * Western institutional USD venues (`krk_usd`, `bstp_usd`, `bfx_usd`, `cb_usd`)
        * Zero-fee MM spot (`usdc_eq`, `fdusd_eq`, `byb_usdc_eq`)
        * Live Bybit Event Contract MM Odds (`byb_ev_5m_up/dn_odds`, `byb_ev_15m_up/dn_odds`)
        * 6-Exchange normalized 5s/15s active taker flow (Spot vs Perp vs CB-USD)
        * Cross-exchange 10s/30s liquidation climax veto & reversal test
        * 435-col 1m strictly-closed `byb_opt1_rr25_skew`, `cm_q1_basis`, `byb_acct_ls`, `byb_opt1_atm_iv`
  - S10: Clean Low-DOF Combined `1s V2.2` Candidates (<= 5 free params) tested across BOTH
         111.9h (10 purged blocks) AND 633-DEV (8 purged blocks) + +-15% Perturbation!
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from vault_seal import (
    build_exact_settlement_lookup,
    load_1m_435_dev_dataset,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


def make_sigs_from_score(
    df: pd.DataFrame,
    vec: dict,
    scores_by_a: dict[str, np.ndarray],
    *,
    thr: float,
    min_lead_bps: float = 0.0,
    allow_by_a: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    sigs = []
    for a in ("btc", "eth"):
        d = vec[a]
        sc = scores_by_a[a]
        ld = d["lead_bps"]
        nl = d["n_live"]
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (nl >= 5) & (np.abs(sc) >= thr)
        if min_lead_bps > 0.0:
            ok &= ((sgn * ld) >= min_lead_bps)
        if allow_by_a is not None and a in allow_by_a:
            ok &= allow_by_a[a]
        for i in np.flatnonzero(ok):
            sigs.append({
                "ts_sec": int(ts[i]),
                "asset": a,
                "direction": "LONG" if sc[i] >= 0.0 else "SHORT",
                "horizon_m": 10,
                "score": float(sc[i]),
                "lead_bps": float(ld[i]),
                "trigger_idx": float(d["idx"][i]),
            })
    return sigs


def round_s7_purged_cv_weights(df_all: pd.DataFrame, vec_all: dict, ext_all: dict, idx_all: dict, s_all: int, e_all: int, b_all: dict):
    print("\n================ ROUND S7: PURGED-CV +1s POST-LOCK-IN WEIGHT DISCOVERY (ALL 111.9h, 10 BLOCKS) ================", flush=True)
    # Build exact 6-feature strictly-ODD matrix on ALL candidate rows where |v2_score| >= 0.45 (informative active seconds!)
    ts = df_all["ts_sec"].to_numpy(dtype=np.int64)
    n_blocks = 10
    purge = 3900  # 65 min embargo on BOTH sides!
    span = e_all - s_all
    step = span / float(n_blocks)

    # Feature names (ALL 100% ODD -> zero-intercept LR guarantees exact mirror-antisymmetry!)
    # 1. bin_snr (Binance Spot / sig10)
    # 2. ext_spot_snr (Bybit+OKX+CB Spot / sig10)
    # 3. shadow_med_snr (8-venue median / sig10)
    # 4. ext_perp_snr (Bybit+OKX Perp / sig10)
    # 5. prem_gap_snr (Binance prem_gap / sig10)
    # 6. mom10_snr (10s index chase / sig10)
    # 7. d_score_3s (3s impulse acceleration = score[t] - score[t-3])
    feat_names = ["bin_snr", "ext_spot_snr", "med_snr", "ext_perp_snr", "prem_snr", "mom10_snr", "acc3_snr"]

    X_by_a = {}
    y1_by_a = {}
    for a in ("btc", "eth"):
        d = vec_all[a]
        e = ext_all[a]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], 1.0)
        sc = pd.Series(d["score"])
        acc3 = np.nan_to_num((sc - sc.shift(3)).to_numpy(dtype=np.float64), nan=0.0)
        X = np.column_stack([
            np.clip(np.nan_to_num(e["bin_g"], nan=0.0) / sig, -8, 8),
            np.clip(np.nan_to_num(e["ext_mean"], nan=0.0) / sig, -8, 8),
            np.clip(np.nan_to_num(d["shadow_med"], nan=0.0) / sig, -8, 8),
            np.clip(np.nan_to_num(d["ext_perp"], nan=0.0) / sig, -8, 8),
            np.clip(np.nan_to_num(d["prem_gap"], nan=0.0) / sig, -8, 8),
            np.clip(e["mom10_snr"], -6, 6),
            np.clip(acc3, -4, 4),
        ])
        X_by_a[a] = X
        # Exact +1s binary label: 1 if idx[t+1+600] > idx[t+1], 0 if <, NaN if missing or crosses e_all!
        imap = idx_all[a]
        y1 = np.full(len(ts), np.nan, dtype=np.float64)
        for i in range(len(ts)):
            t = int(ts[i])
            if t < s_all or (t + 602) > e_all:
                continue
            ep1 = imap.get(t + 1)
            sp1 = imap.get(t + 601)
            if ep1 and sp1 and sp1 != ep1:
                y1[i] = 1.0 if sp1 > ep1 else 0.0
        y1_by_a[a] = y1

    # Purged 10-block Leave-One-Block-Out CV (stride=5s on training to reduce autocorrelation!)
    oof_z = {"btc": np.full(len(ts), np.nan), "eth": np.full(len(ts), np.nan)}
    oof_z5 = {"btc": np.full(len(ts), np.nan), "eth": np.full(len(ts), np.nan)}
    coefs_all = []
    coefs_5 = []
    idx5 = [0, 1, 3, 4, 5]  # 5 core physics features: bin, ext_spot, ext_perp, prem, mom10

    for b in range(n_blocks):
        lo = s_all + b * step
        hi = s_all + (b + 1) * step
        te_m = (ts >= lo) & (ts < hi)
        tr_m = ((ts >= s_all) & (ts < lo - purge)) | ((ts >= hi + purge) & (ts <= e_all))

        Xtr_l, ytr_l = [], []
        for a in ("btc", "eth"):
            ok = tr_m & np.isfinite(y1_by_a[a]) & np.isfinite(vec_all[a]["score"]) & (np.abs(vec_all[a]["score"]) >= 0.35)
            ids = np.flatnonzero(ok)[::5]
            Xtr_l.append(X_by_a[a][ids])
            ytr_l.append(y1_by_a[a][ids])
        Xtr = np.vstack(Xtr_l)
        ytr = np.concatenate(ytr_l).astype(int)
        # Mirror-augment training set explicitly too (double guarantee!)
        Xtr2 = np.vstack([Xtr, -Xtr])
        ytr2 = np.concatenate([ytr, 1 - ytr])

        clf7 = LogisticRegression(C=0.05, fit_intercept=False, max_iter=300).fit(Xtr2, ytr2)
        clf5 = LogisticRegression(C=0.05, fit_intercept=False, max_iter=300).fit(Xtr2[:, idx5], ytr2)
        coefs_all.append(clf7.coef_[0])
        coefs_5.append(clf5.coef_[0])

        for a in ("btc", "eth"):
            oof_z[a][te_m] = X_by_a[a][te_m] @ clf7.coef_[0]
            oof_z5[a][te_m] = X_by_a[a][te_m][:, idx5] @ clf5.coef_[0]

    cm7 = np.mean(coefs_all, axis=0)
    cs7 = np.std(coefs_all, axis=0)
    print("  Purged 10-Block CV Learned +1s Win Weights (Zero-Intercept Mirror LR, C=0.05):")
    for nm, m, sd in zip(feat_names, cm7, cs7):
        print(f"    {nm:14s}: mean={m:+.4f} ± {sd:.4f} (t={m/max(sd,1e-6):+.2f})")

    cm5 = np.mean(coefs_5, axis=0)
    cs5 = np.std(coefs_5, axis=0)
    print("  5-Param Core Physics Weights (bin, ext_spot, ext_perp, prem, mom10):")
    for i, m, sd in zip(idx5, cm5, cs5):
        print(f"    {feat_names[i]:14s}: mean={m:+.4f} ± {sd:.4f} (t={m/max(sd,1e-6):+.2f})")

    # Evaluate STRICTLY OUT-OF-FOLD Purged CV logit scores in exact 5-slot simulator!
    print("\n  -- Strictly OOF Purged-CV 10-Block 5-Slot Results (ALL 111.9h) --")
    for name, oz in [("OOF-5param", oof_z5), ("OOF-7param", oof_z)]:
        for thr, mld, cd in [
            (0.45, 0.0, 180), (0.55, 0.0, 180), (0.65, 0.0, 180), (0.75, 0.0, 180),
            (0.55, 6.0, 120), (0.65, 6.0, 120), (0.75, 6.0, 90), (0.85, 6.0, 90),
            (0.50, 8.0, 120), (0.60, 8.0, 120),
        ]:
            sigs = make_sigs_from_score(df_all, vec_all, oz, thr=thr, min_lead_bps=mld)
            r = simulate_1s_5slot(sigs, idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
            if 25.0 <= r["per_day"] <= 130.0:
                report_line(f"S7 {name} thr={thr:.2f} ld>={mld:.0f} cd={cd}", r, b_all)

    return X_by_a, cm7, cm5


def round_s8_impulse_and_physics(df_all: pd.DataFrame, vec_all: dict, ext_all: dict, idx_all: dict, s_all: int, e_all: int, b_all: dict):
    print("\n================ ROUND S8: IMPULSE ACCELERATION & CLEAN PHYSICS WEIGHTS (ALL 111.9h) ================", flush=True)
    # Build clean physics scores directly inspired by S7 empirical +1s weights & impulse freshness!
    for tag, fn_score, thr, mld, cd, allow_fn in [
        # Test impulse freshness on top of V2.1: score[t] must be rising or fresh breakout
        ("S8a: V2.1 + rising(sc[t]>=sc[t-1])", lambda a: vec_all[a]["score"], 0.70, 10.0, 180,
         lambda a: (np.abs(vec_all[a]["score"]) >= np.nan_to_num(pd.Series(np.abs(vec_all[a]["score"])).shift(1).to_numpy(), nan=0.0))),
        ("S8b: V2.1 + fresh3s(acc3 >= +0.15)", lambda a: vec_all[a]["score"], 0.70, 10.0, 180,
         lambda a: (np.sign(vec_all[a]["score"]) * np.nan_to_num((pd.Series(vec_all[a]["score"]) - pd.Series(vec_all[a]["score"]).shift(3)).to_numpy(), nan=0.0) >= 0.15)),
        ("S8c: V2.1 + fresh3s(acc3 >= +0.30)", lambda a: vec_all[a]["score"], 0.70, 10.0, 180,
         lambda a: (np.sign(vec_all[a]["score"]) * np.nan_to_num((pd.Series(vec_all[a]["score"]) - pd.Series(vec_all[a]["score"]).shift(3)).to_numpy(), nan=0.0) >= 0.30)),
        ("S8d: V2.1 + additive acc3 (c=0.15) .75/10", lambda a: vec_all[a]["score"] + 0.15 * np.clip(np.nan_to_num((pd.Series(vec_all[a]["score"]) - pd.Series(vec_all[a]["score"]).shift(3)).to_numpy(), nan=0.0), -3, 3), 0.75, 10.0, 180, None),
        # Test Perp+Binance-Heavy Physics Score (less weight on slow laggard median, more on Binance Spot + Global Perps + Prem!)
        ("S8e: BinPerpHeavy (.40bin+.10ext+.30prp+.20prm)", lambda a: (
            0.40 * np.clip(np.nan_to_num(ext_all[a]["bin_g"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.10 * np.clip(np.nan_to_num(ext_all[a]["ext_mean"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.30 * np.clip(np.nan_to_num(vec_all[a]["ext_perp"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.20 * np.clip(np.nan_to_num(vec_all[a]["prem_gap"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
        ), 0.85, 8.0, 180, None),
        ("S8f: BinPerpHeavy (.40bin+.10ext+.30prp+.20prm) .95/6", lambda a: (
            0.40 * np.clip(np.nan_to_num(ext_all[a]["bin_g"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.10 * np.clip(np.nan_to_num(ext_all[a]["ext_mean"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.30 * np.clip(np.nan_to_num(vec_all[a]["ext_perp"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.20 * np.clip(np.nan_to_num(vec_all[a]["prem_gap"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
        ), 0.95, 6.0, 180, None),
        ("S8g: BinPerpHeavy - 0.15*mom10 (.95/6 cd=120)", lambda a: (
            0.40 * np.clip(np.nan_to_num(ext_all[a]["bin_g"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.10 * np.clip(np.nan_to_num(ext_all[a]["ext_mean"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.30 * np.clip(np.nan_to_num(vec_all[a]["ext_perp"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.20 * np.clip(np.nan_to_num(vec_all[a]["prem_gap"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            - 0.15 * ext_all[a]["mom10_snr"]
        ), 0.95, 6.0, 120, None),
        ("S8h: BinPerpHeavy - 0.15*mom10 (1.05/6 cd=90)", lambda a: (
            0.40 * np.clip(np.nan_to_num(ext_all[a]["bin_g"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.10 * np.clip(np.nan_to_num(ext_all[a]["ext_mean"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.30 * np.clip(np.nan_to_num(vec_all[a]["ext_perp"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            + 0.20 * np.clip(np.nan_to_num(vec_all[a]["prem_gap"], nan=0.0) / np.maximum(vec_all[a]["sig10"], 1e-4), -8, 8)
            - 0.15 * ext_all[a]["mom10_snr"]
        ), 1.05, 6.0, 90, None),
        ("S8i: Pure V2.1 thr=0.95 (no lead floor!) cd=120", lambda a: vec_all[a]["score"], 0.95, 0.0, 120, None),
        ("S8j: Pure V2.1 thr=1.05 (no lead floor!) cd=90",  lambda a: vec_all[a]["score"], 1.05, 0.0, 90, None),
        ("S8k: Pure V2.1 thr=0.85, ld>=8bp, cd=120",        lambda a: vec_all[a]["score"], 0.85, 8.0, 120, None),
        ("S8l: Pure V2.1 thr=0.90, ld>=8bp, cd=90",         lambda a: vec_all[a]["score"], 0.90, 8.0, 90, None),
    ]:
        sc_d = {a: fn_score(a) for a in ("btc", "eth")}
        al_d = {a: allow_fn(a) for a in ("btc", "eth")} if allow_fn is not None else None
        sigs = make_sigs_from_score(df_all, vec_all, sc_d, thr=thr, min_lead_bps=mld, allow_by_a=al_d)
        r = simulate_1s_5slot(sigs, idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
        report_line(tag, r, b_all)


def round_s9_full_633_discovery(df_633: pd.DataFrame, df_1m: pd.DataFrame, mf: dict):
    print("\n================ ROUND S9: FULL 633-COL + 435-COL 1m DISCOVERY ON 633-DEV (23.54h, 8 BLOCKS) ================", flush=True)
    vec6 = compute_dynamic_v2_vectorized(df_633)
    idx6 = build_exact_settlement_lookup(df_633)
    s6, e6 = int(df_633["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
    ts = df_633["ts_sec"].to_numpy(dtype=np.int64)
    n = len(df_633)
    alpha = 2.0 / 601.0

    # Baseline on 633-DEV
    sigs_b = make_sigs_from_score(df_633, vec6, {a: vec6[a]["score"] for a in ("btc", "eth")}, thr=0.70, min_lead_bps=10.0)
    b6 = simulate_1s_5slot(sigs_b, idx6, eval_start_ts=s6, eval_end_ts=e6, cooldown_sec=180, n_blocks=8)
    sigs_w = make_sigs_from_score(df_633, vec6, {a: vec6[a]["score"] for a in ("btc", "eth")}, thr=0.55, min_lead_bps=5.0)
    w6 = simulate_1s_5slot(sigs_w, idx6, eval_start_ts=s6, eval_end_ts=e6, cooldown_sec=120, n_blocks=8)
    report_line("633-DEV BASE V2.1 (0.70/10bp cd=180)", b6)
    report_line("633-DEV WIDE V2.1 (0.55/ 5bp cd=120)", w6)

    # Extract ALL brand-new 633-col & 435-col strictly causal ODD features & rank their correlation with +1s win on WIDE pool!
    m1_ts = df_1m["ts_sec"].to_numpy(dtype=np.int64) if len(df_1m) > 0 else np.array([], dtype=np.int64)
    f6 = {}
    for a in ("btc", "eth"):
        d = vec6[a]
        idx = d["idx"]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], 1e-3)
        v_idx = np.isfinite(idx) & (idx > 0)

        def _g(c):
            return df_633[c].to_numpy(dtype=np.float64) if c in df_633.columns else np.full(n, np.nan)

        def _dgap(c):
            px = _g(c)
            ok = v_idx & np.isfinite(px) & (px > 0)
            lr = np.where(ok, np.log(np.where(ok, px, 1.0) / np.where(v_idx, idx, 1.0)), np.nan)
            s_lr = pd.Series(lr)
            ew = s_lr.ewm(alpha=alpha, adjust=False, ignore_na=True).mean().shift(1).to_numpy(dtype=np.float64)
            cnt = s_lr.notna().cumsum().shift(1, fill_value=0).to_numpy(dtype=np.int64)
            return np.clip(np.where(ok, (lr - np.where(cnt >= 20, np.nan_to_num(ew, nan=0.0), 0.0)) / sig, 0.0), -8, 8)

        def _rf(c, w):
            return pd.Series(np.nan_to_num(_g(c), nan=0.0)).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float64)

        # Cross-exchange official index gaps vs Binance idx!
        xidx_byb = _dgap(f"{a}_byb_idx")
        xidx_okx = _dgap(f"{a}_okx_idx")
        xidx_gate = _dgap(f"{a}_gate_idx")
        xidx_mean = (xidx_byb + xidx_okx + xidx_gate) / 3.0

        # Binance Futures last trade & COIN-M & Bybit Inverse & Gate Perp
        fut_last_g = _dgap(f"{a}_fut_last")
        cm_g = _dgap(f"{a}_cm_mid")
        byb_inv_g = _dgap(f"{a}_byb_inv_mid")
        gate_p_g = _dgap(f"{a}_gate_perp_mid")

        # Zero-fee MM spot & Western USD institutional venues
        usdc_g = _dgap(f"{a}_usdc_eq_mid")
        fdusd_g = _dgap(f"{a}_fdusd_eq_mid")
        byb_usdc_g = _dgap(f"{a}_byb_usdc_eq_mid")
        krk_g = _dgap(f"{a}_krk_usd_mid")
        bstp_g = _dgap(f"{a}_bstp_usd_mid")
        bfx_g = _dgap(f"{a}_bfx_usd_mid")
        west_usd = (krk_g + bstp_g + bfx_g + _dgap(f"{a}_cb_usd_mid")) / 4.0

        # Bybit live Event Contract MM odds! (Up odds vs Dn odds -> ODD signal: lower odds = higher implied prob!)
        # Note: Bybit event odds payout ratio or price? Let's check up - dn directly (exact ODD!)
        ev5_u, ev5_d = _g(f"{a}_byb_ev_5m_up_odds"), _g(f"{a}_byb_ev_5m_dn_odds")
        ev15_u, ev15_d = _g(f"{a}_byb_ev_15m_up_odds"), _g(f"{a}_byb_ev_15m_dn_odds")
        ev5_diff = np.nan_to_num(ev5_u - ev5_d, nan=0.0)
        ev15_diff = np.nan_to_num(ev15_u - ev15_d, nan=0.0)

        # Normalized 5s & 15s active taker flows across 6 exchanges!
        def _nflow(fc, qc, w):
            f_s = _rf(fc, w)
            q_s = _rf(qc, w)
            q_ma = pd.Series(q_s).rolling(120, min_periods=10).mean().shift(1).bfill().to_numpy(dtype=np.float64)
            return np.clip(f_s / np.maximum(q_ma, 1e4), -5.0, 5.0)

        nf_bin_fut5 = _nflow(f"{a}_fut_flow1s", f"{a}_fut_qv1s", 5)
        nf_bin_spot5 = _nflow(f"{a}_spot_flow1s", f"{a}_spot_qv1s", 5)
        nf_bin_usdc5 = _nflow(f"{a}_usdc_flow1s", f"{a}_usdc_qv1s", 5)
        nf_cb_usd10 = _nflow(f"{a}_cb_usd_flow1s", f"{a}_cb_usd_qv1s", 10)
        nf_byb_perp5 = _nflow(f"{a}_byb_perp_flow1s", f"{a}_byb_perp_qv1s", 5)
        nf_okx_perp5 = _nflow(f"{a}_okx_perp_flow1s", f"{a}_okx_perp_qv1s", 5)
        nf_gate_perp5 = _nflow(f"{a}_gate_perp_flow1s", f"{a}_gate_perp_qv1s", 5)
        nf_all_spot5 = (nf_bin_spot5 + nf_bin_usdc5 + nf_cb_usd10) / 3.0
        nf_all_perp5 = (nf_bin_fut5 + nf_byb_perp5 + nf_okx_perp5 + nf_gate_perp5) / 4.0

        # Cross-exchange 10s liquidations (USD)
        liq_b10 = sum(_rf(f"{a}_{p}liq_buy_qv1s", 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_"))
        liq_s10 = sum(_rf(f"{a}_{p}liq_sell_qv1s", 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_"))
        liq_net10 = liq_b10 - liq_s10

        # L2 near walls
        b005, a005 = _g(f"{a}_bid005"), _g(f"{a}_ask005")
        l2_005 = np.where(np.isfinite(b005) & np.isfinite(a005) & ((b005 + a005) > 0), (b005 - a005) / np.maximum(b005 + a005, 1.0), 0.0)
        b010, a010 = _g(f"{a}_bid010"), _g(f"{a}_ask010")
        l2_010 = np.where(np.isfinite(b010) & np.isfinite(a010) & ((b010 + a010) > 0), (b010 - a010) / np.maximum(b010 + a010, 1.0), 0.0)
        bbo_imb = np.nan_to_num(_g(f"{a}_bbo_imb"), nan=0.0)
        byb_pt5 = np.nan_to_num(_g(f"{a}_byb_perp_top5_imb"), nan=0.0)
        gate_pt5 = np.nan_to_num(_g(f"{a}_gate_perp_top5_imb"), nan=0.0)

        # 435-col 1m strictly closed previous minute (<= t - 60)
        opt_rr25 = np.zeros(n, dtype=np.float64)
        opt_iv = np.zeros(n, dtype=np.float64)
        cm_q1 = np.zeros(n, dtype=np.float64)
        byb_ls = np.zeros(n, dtype=np.float64)
        if len(m1_ts) > 0:
            pos = np.searchsorted(m1_ts, ts - 60, side="right") - 1
            ok_m = (pos >= 0) & ((ts - m1_ts[np.maximum(pos, 0)]) <= 300)
            p_ok = pos[ok_m]
            for dst, col in [
                (opt_rr25, f"{a}_byb_opt1_rr25_skew"),
                (opt_iv, f"{a}_byb_opt1_atm_iv"),
                (cm_q1, f"{a}_cm_q1_basis"),
                (byb_ls, f"{a}_byb_acct_ls"),
            ]:
                if col in df_1m.columns:
                    v1m = df_1m[col].to_numpy(dtype=np.float64)[p_ok]
                    dst[ok_m] = np.nan_to_num(v1m, nan=0.0)

        f6[a] = {
            "xidx_byb": xidx_byb, "xidx_okx": xidx_okx, "xidx_gate": xidx_gate, "xidx_mean": xidx_mean,
            "fut_last_g": fut_last_g, "cm_g": cm_g, "byb_inv_g": byb_inv_g, "gate_p_g": gate_p_g,
            "usdc_g": usdc_g, "fdusd_g": fdusd_g, "byb_usdc_g": byb_usdc_g, "west_usd": west_usd,
            "ev5_diff": ev5_diff, "ev15_diff": ev15_diff,
            "nf_bin_fut5": nf_bin_fut5, "nf_bin_spot5": nf_bin_spot5, "nf_bin_usdc5": nf_bin_usdc5,
            "nf_cb_usd10": nf_cb_usd10, "nf_byb_perp5": nf_byb_perp5, "nf_okx_perp5": nf_okx_perp5,
            "nf_all_spot5": nf_all_spot5, "nf_all_perp5": nf_all_perp5,
            "liq_net10": liq_net10, "liq_b10": liq_b10, "liq_s10": liq_s10,
            "bbo_imb": bbo_imb, "l2_005": l2_005, "l2_010": l2_010, "byb_pt5": byb_pt5, "gate_pt5": gate_pt5,
            "opt_rr25": opt_rr25, "opt_iv": opt_iv, "cm_q1": cm_q1, "byb_ls": byb_ls,
        }

    # Print systematic correlation table on WIDE 633-DEV trades!
    ts_to_i = {int(t): i for i, t in enumerate(ts)}
    rows = []
    for tr in w6["trades"]:
        i = ts_to_i.get(tr["ts_sec"])
        if i is None: continue
        a = tr["asset"]
        sgn = 1.0 if tr["direction"] == "LONG" else -1.0
        row = {"wu": tr["wu"], "slip1": tr["slip1_bp"], "v2_sc": abs(tr["score"])}
        for k, arr in f6[a].items():
            if k in ("opt_iv", "byb_ls"):
                row[k] = float(arr[i])  # EVEN
            elif k in ("liq_b10", "liq_s10"):
                continue
            else:
                row[k] = sgn * float(arr[i])  # Signed ODD
        row["liq_same10"] = float(f6[a]["liq_b10"][i] if sgn > 0 else f6[a]["liq_s10"][i])
        rows.append(row)
    tdf = pd.DataFrame(rows)
    print(f"  --- 633-DEV WIDE POOL FEATURE SCREEN (n={len(tdf)}, base UNB={w6['wru']:.2f}%) ---")
    print(f"  {'Feature':16s} | {'Corr(sl1)':9s} | {'Corr(wu)':8s} | {'Bot50 WRu':9s} | {'Top50 WRu':9s} | {'Diff(T-B)':9s}")
    stats = []
    for c in tdf.columns:
        if c in ("wu", "slip1"): continue
        s = tdf[[c, "wu", "slip1"]].dropna()
        if s[c].nunique() < 3: continue
        med = s[c].median()
        b, t = s[s[c] <= med], s[s[c] > med]
        if len(b) < 8 or len(t) < 8: continue
        stats.append((abs(s[c].corr(s["wu"])), c, s[c].corr(s["slip1"]), s[c].corr(s["wu"]), b["wu"].mean()*100, t["wu"].mean()*100, (t["wu"].mean()-b["wu"].mean())*100))
    stats.sort(reverse=True)
    for _, c, csl, cwu, wb, wt, df_tb in stats[:24]:
        print(f"  {c:16s} | {csl:+9.3f} | {cwu:+8.3f} | {wb:8.2f}% | {wt:8.2f}% | {df_tb:+8.2f}%")

    # Test top clean orthogonal 633-col enhancements directly on 633-DEV (8 purged blocks)!
    print("\n  --- 633-DEV Direct 8-Block Purged Tests (0.70/10bp & High-Vol 0.75/6bp cd=90) ---")
    for lbl, base_r, thr, mld, cd in [
        ("STD(.70/10 c180)", b6, 0.70, 10.0, 180),
        ("HIV(.75/6  c90)",  simulate_1s_5slot(make_sigs_from_score(df_633, vec6, {a: vec6[a]["score"] for a in ("btc","eth")}, thr=0.75, min_lead_bps=6.0), idx6, eval_start_ts=s6, eval_end_ts=e6, cooldown_sec=90, n_blocks=8), 0.75, 6.0, 90),
    ]:
        print(f"\n  [{lbl}]")
        report_line("  BASE V2.1", base_r)
        for tag, sc_fn, al_fn in [
            ("  + fut_last_g (c=0.18)", lambda a: vec6[a]["score"] + 0.18 * (f6[a]["fut_last_g"] - vec6[a]["leaders"]/np.maximum(vec6[a]["sig10"],1e-4)), None),
            ("  + xidx_mean (c=0.15)",  lambda a: vec6[a]["score"] + 0.15 * f6[a]["xidx_mean"], None),
            ("  + bin_mm(usdc+fdusd) (.15)", lambda a: vec6[a]["score"] + 0.15 * (0.5*f6[a]["usdc_g"] + 0.5*f6[a]["fdusd_g"]), None),
            ("  + all_spot_flow5 (c=0.10)",  lambda a: vec6[a]["score"] + 0.10 * f6[a]["nf_all_spot5"], None),
            ("  + all_perp_flow5 (c=0.10)",  lambda a: vec6[a]["score"] + 0.10 * f6[a]["nf_all_perp5"], None),
            ("  + liq_veto(>50k 10s)",       lambda a: vec6[a]["score"], lambda a: np.where(vec6[a]["score"] >= 0, f6[a]["liq_b10"], f6[a]["liq_s10"]) <= 50000.0),
            ("  + liq_pen(0.15*tanh)",       lambda a: vec6[a]["score"] - 0.15 * np.tanh(f6[a]["liq_net10"] / 100000.0), None),
            ("  + ev5_odds_agree (c=0.10)",  lambda a: vec6[a]["score"] - 0.10 * np.clip(f6[a]["ev5_diff"], -1.0, 1.0), None),
            ("  + opt1_rr25_skew (c=0.05)",  lambda a: vec6[a]["score"] + 0.05 * np.clip(f6[a]["opt_rr25"] / 0.05, -2.0, 2.0), None),
        ]:
            sc_d = {a: sc_fn(a) for a in ("btc", "eth")}
            al_d = {a: al_fn(a) for a in ("btc", "eth")} if al_fn is not None else None
            r = simulate_1s_5slot(make_sigs_from_score(df_633, vec6, sc_d, thr=thr, min_lead_bps=mld, allow_by_a=al_d), idx6, eval_start_ts=s6, eval_end_ts=e6, cooldown_sec=cd, n_blocks=8)
            report_line(tag, r, base_r)


def main():
    t0 = time.time()
    core_cols = [
        "ts_sec", "btc_idx", "eth_idx", "btc_prem", "eth_prem",
        "btc_bin_mid", "btc_byb_mid", "btc_okx_mid", "btc_cb_mid", "btc_cb_usd_mid",
        "btc_gate_mid", "btc_kc_mid", "btc_bg_mid", "btc_mexc_mid", "btc_byb_perp_mid", "btc_okx_perp_mid",
        "eth_bin_mid", "eth_byb_mid", "eth_okx_mid", "eth_cb_mid", "eth_cb_usd_mid",
        "eth_gate_mid", "eth_kc_mid", "eth_bg_mid", "eth_mexc_mid", "eth_byb_perp_mid", "eth_okx_perp_mid",
    ]
    df_all, mf = load_1s_dev_dataset(mode="all", keep_cols=core_cols)
    vec_all = compute_dynamic_v2_vectorized(df_all)
    ext_all = precompute_rich_1s_features(df_all, vec_all, None)
    idx_all = build_exact_settlement_lookup(df_all)
    s_all, e_all = int(df_all["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
    b_all = simulate_1s_5slot(make_sigs_from_score(df_all, vec_all, {a: vec_all[a]["score"] for a in ("btc", "eth")}, thr=0.70, min_lead_bps=10.0), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=180, n_blocks=10)
    report_line("ALL 111.9h BASELINE V2.1 (0.70/10bp)", b_all)

    round_s7_purged_cv_weights(df_all, vec_all, ext_all, idx_all, s_all, e_all, b_all)
    round_s8_impulse_and_physics(df_all, vec_all, ext_all, idx_all, s_all, e_all, b_all)

    df_633, _ = load_1s_dev_dataset(mode="633")
    df_1m, _ = load_1m_435_dev_dataset()
    round_s9_full_633_discovery(df_633, df_1m, mf)
    print(f"\nCompleted Deep Rounds S7-S9 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
