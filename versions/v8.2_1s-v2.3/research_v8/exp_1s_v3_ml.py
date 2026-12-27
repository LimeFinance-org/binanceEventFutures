"""
Attack Direction #3C: Strict Zero-Leakage 1s Hybrid Physics + Antisymmetric Microstructure Model (`bot_1s_v3`)
Evaluated on Genuine 1s Recorded `@markPrice@1s` Official Index Data (241,346 rows, ZERO synthetic interpolation!).

Strict Anti-Snooping Chronological Split:
  - Train (Pre-Test 50%): rows [600 .. split - 600)   (strict 600s embargo!)
  - Blind Test (50%)    : rows [split .. N)
All models are 100% EXACT mirror-antisymmetric (zero intercept, zero-mean odd features, P(UP|0)=0.500000).
Tests both `+1s` (event-driven live lock) and `+2s` (stress test) under EXACT Binance 5-slot FIFO cap!
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.metrics import roc_auc_score

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, PAYOUT_BY_HORIZON, STAKE_PER_TRADE
from exp_1s_engine import compute_1s_physics_signals_vectorized, simulate_1s_5slot
from train_1s_shadow_model import build_1s_features, fit_l2_bohning, pred_l2_bohning

REC_DIR = DATA_DIR / "recorded_1s"


def eval_custom_score_5slot(
    ts_sec: np.ndarray,
    idx_b: np.ndarray, idx_e: np.ndarray,
    sc_b: np.ndarray, sc_e: np.ndarray,
    lead_b: np.ndarray, lead_e: np.ndarray,
    nl_b: np.ndarray, nl_e: np.ndarray,
    start_i: int, end_i: int,
    *,
    score_thr: float,
    min_lead_bps: float,
    cooldown_sec: int = 180,
    delay_sec: int = 1,
    horizon_sec: int = 600,
    max_open_orders: int = 5,
):
    payout = PAYOUT_BY_HORIZON[horizon_sec // 60]
    n_days = max((ts_sec[end_i - 1] - ts_sec[start_i]) / 86400.0, 1e-6)
    open_pos: list[int] = []
    last_fire = {"btc": -10**12, "eth": -10**12}
    wins = losses = longs = 0
    slips = []
    n_all = len(ts_sec)

    for i in range(start_i, end_i):
        t = int(ts_sec[i])
        if open_pos:
            open_pos = [ex for ex in open_pos if ex > t]
        if i + delay_sec + horizon_sec >= n_all:
            break

        cands = []
        for nm, idx_a, sc_a, ld_a, nl_a in (("btc", idx_b, sc_b, lead_b, nl_b), ("eth", idx_e, sc_e, lead_e, nl_e)):
            sc = sc_a[i]
            if not np.isfinite(sc) or nl_a[i] < 5 or abs(sc) < score_thr:
                continue
            is_l = sc >= 0.0
            sgn = 1.0 if is_l else -1.0
            if sgn * ld_a[i] < min_lead_bps:
                continue
            cands.append((-abs(sc), nm, is_l, idx_a))
        if len(cands) > 1:
            cands.sort(key=lambda x: x[0])

        for _, nm, is_l, idx_a in cands:
            if (t - last_fire[nm]) < cooldown_sec:
                continue
            if len(open_pos) >= max_open_orders:
                continue
            ep0, ep, sp = idx_a[i], idx_a[i + delay_sec], idx_a[i + delay_sec + horizon_sec]
            if not (np.isfinite(ep0) and np.isfinite(ep) and np.isfinite(sp) and ep > 0 and sp > 0):
                continue
            if (ts_sec[i + delay_sec] - t) != delay_sec or (ts_sec[i + delay_sec + horizon_sec] - ts_sec[i + delay_sec]) != horizon_sec:
                continue
            w = (sp > ep) if is_l else (sp < ep)
            slips.append(((ep - ep0) / ep0 * 10000.0) if is_l else ((ep0 - ep) / ep0 * 10000.0))
            if w:
                wins += 1
            else:
                losses += 1
            if is_l:
                longs += 1
            last_fire[nm] = t
            open_pos.append(t + delay_sec + horizon_sec)

    tot = wins + losses
    wr = (wins / tot * 100.0) if tot > 0 else 0.0
    pnl = wins * STAKE_PER_TRADE * payout - losses * STAKE_PER_TRADE
    return {
        "trades": tot, "per_day": round(tot / n_days, 1),
        "wr": round(wr, 2), "pnl": round(pnl, 1),
        "long_pct": round(longs / tot * 100.0, 1) if tot > 0 else 50.0,
        "slip_bp": round(float(np.mean(slips)), 2) if slips else 0.0,
    }


def main():
    files = sorted(glob.glob(str(REC_DIR / "shadow_1s_*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates("ts_sec").sort_values("ts_sec").reset_index(drop=True)
    t_min, t_max = int(df["ts_sec"].min()), int(df["ts_sec"].max())
    df = pd.DataFrame({"ts_sec": np.arange(t_min, t_max + 1, dtype=np.int64)}).merge(df, on="ts_sec", how="left")
    ts_sec = df["ts_sec"].values.astype(np.int64)
    n = len(df)
    split = n // 2
    H = 600

    btc = compute_1s_physics_signals_vectorized(df, "btc")
    eth = compute_1s_physics_signals_vectorized(df, "eth")
    Xb, idx_b, _ = build_1s_features(df, "btc")
    Xe, idx_e, _ = build_1s_features(df, "eth")

    # CRITICAL: Train directly on REAL +1s LOCK-IN TARGET (`idx[t + 1 + 600] > idx[t + 1]`)!!
    # Why? Training on +0s teaches the model to chase fast-vanishing 1s glitches that get eaten by lock-in!
    # Training on +1s teaches the model ONLY persistent leads that SURVIVE real Binance +1s lock-in!
    def make_y(idx_a, delay_s):
        ep = np.roll(idx_a, -delay_s) if delay_s > 0 else idx_a
        sp = np.roll(idx_a, -(H + delay_s))
        if delay_s > 0:
            ep[-delay_s:] = np.nan
        sp[-(H + delay_s):] = np.nan
        ok = np.isfinite(ep) & np.isfinite(sp) & (ep > 0) & (sp > 0)
        return np.where(ok & (sp > ep), 1.0, np.where(ok & (sp < ep), 0.0, np.nan))

    yb_0, ye_0 = make_y(idx_b, 0), make_y(idx_e, 0)
    yb_1, ye_1 = make_y(idx_b, 1), make_y(idx_e, 1)

    tr_end = split - H - 5
    tr_b = (np.arange(n) >= 600) & (np.arange(n) < tr_end) & np.isfinite(yb_0) & np.isfinite(yb_1)
    tr_e = (np.arange(n) >= 600) & (np.arange(n) < tr_end) & np.isfinite(ye_0) & np.isfinite(ye_1)
    X_tr = np.vstack([Xb.values[tr_b], Xe.values[tr_e]])
    y_tr0 = np.concatenate([yb_0[tr_b], ye_0[tr_e]])
    y_tr1 = np.concatenate([yb_1[tr_b], ye_1[tr_e]])

    # Fit exact zero-intercept antisymmetric Bohning on +0s target vs +1s target!
    mu0, sd0, beta0 = fit_l2_bohning(X_tr, y_tr0, l2=max(4000.0, 0.03 * len(X_tr)))
    mu1, sd1, beta1 = fit_l2_bohning(X_tr, y_tr1, l2=max(4000.0, 0.03 * len(X_tr)))

    zb0, ze0 = pred_l2_bohning(Xb.values, mu0, sd0, beta0), pred_l2_bohning(Xe.values, mu0, sd0, beta0)
    zb1, ze1 = pred_l2_bohning(Xb.values, mu1, sd1, beta1), pred_l2_bohning(Xe.values, mu1, sd1, beta1)

    # Standardize z1 & physics V2 on train half only (strict zero lookahead!)
    s_v2 = float(np.nanstd(np.concatenate([btc["score_v2"][tr_b], eth["score_v2"][tr_e]])))
    s_z1 = float(np.nanstd(np.concatenate([zb1[tr_b], ze1[tr_e]])))
    # Hybrid: 50% pure 0-param physics V2 + 50% +1s-target-trained antisymmetric microstructure Bohning!
    hyb_b = 0.50 * (btc["score_v2"] / s_v2) + 0.50 * (zb1 / s_z1)
    hyb_e = 0.50 * (eth["score_v2"] / s_v2) + 0.50 * (ze1 / s_z1)

    # Check blind-half AUC against REAL +1s target!
    te_b = (np.arange(n) >= split) & np.isfinite(yb_1) & np.isfinite(btc["score_v2"])
    te_e = (np.arange(n) >= split) & np.isfinite(ye_1) & np.isfinite(eth["score_v2"])
    print("=== 1s BLIND-HALF (second 50%) AUC vs REAL +1s LOCK-IN TARGET ===")
    for nm, sb, se in [
        ("Champion 1s Physics", btc["score_champ"], eth["score_champ"]),
        ("V2 DynWt Physics", btc["score_v2"], eth["score_v2"]),
        ("ML Bohning (+0s tgt)", zb0, ze0),
        ("ML Bohning (+1s tgt)", zb1, ze1),
        ("Hybrid (50% V2 + 50% ML+1s)", hyb_b, hyb_e),
    ]:
        ab = roc_auc_score(yb_1[te_b], sb[te_b])
        ae = roc_auc_score(ye_1[te_e], se[te_e])
        print(f"  {nm:30s}: BTC={ab:.5f} | ETH={ae:.5f} | Avg={(ab+ae)/2:.5f}")

    # Top weights of +1s-target Bohning
    cols = list(Xb.columns)
    top_i = np.argsort(-np.abs(beta1[1:]))[:10]
    print("  Top +1s-target ML weights:", ", ".join(f"{cols[i]}:{beta1[i+1]:+.3f}" for i in top_i))

    print("\n=== 1s BLIND-HALF 5-SLOT FIFO SIMULATION (+1s and +2s lock latency, cd=180s & 120s) ===")
    for nm, sb, se, thrs in [
        ("Champion Physics (lead>=12bp)", btc["score_champ"], eth["score_champ"], [(0.70, 12.0, 180)]),
        ("V2 DynWt Physics (lead>=8/10bp)", btc["score_v2"], eth["score_v2"], [(0.70, 8.0, 180), (0.70, 10.0, 180), (0.75, 8.0, 120)]),
        ("ML +1s-target Bohning (lead>=8bp)", zb1 / s_z1, ze1 / s_z1, [(2.0, 8.0, 180), (2.4, 8.0, 180), (2.8, 8.0, 120)]),
        ("Hybrid V2 + ML+1s (lead>=8bp)", hyb_b, hyb_e, [(2.2, 8.0, 180), (2.5, 8.0, 180), (2.8, 8.0, 120), (2.5, 10.0, 120)]),
    ]:
        for th, ld, cd in thrs:
            r1 = eval_custom_score_5slot(ts_sec, idx_b, idx_e, sb, se, btc["lead_bps_dyn"], eth["lead_bps_dyn"], btc["n_live_eff"], eth["n_live_eff"], split, n, score_thr=th, min_lead_bps=ld, cooldown_sec=cd, delay_sec=1)
            r2 = eval_custom_score_5slot(ts_sec, idx_b, idx_e, sb, se, btc["lead_bps_dyn"], eth["lead_bps_dyn"], btc["n_live_eff"], eth["n_live_eff"], split, n, score_thr=th, min_lead_bps=ld, cooldown_sec=cd, delay_sec=2)
            print(f"  {nm:35s} th={th:.2f} ld>={ld:4.1f} cd={cd:3d}s | +1s: {r1['per_day']:4.1f}/d ({r1['trades']:3d}) WR={r1['wr']:5.1f}% slip={r1['slip_bp']:+4.1f}bp | +2s: WR={r2['wr']:5.1f}% L%={r1['long_pct']:4.1f}%")


if __name__ == "__main__":
    main()
