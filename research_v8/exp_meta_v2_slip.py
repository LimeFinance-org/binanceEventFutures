"""
Deep Attack #4 & Slippage-Aware Epistemic Meta-Labeling / Volatility-Floor Experiment
on strictly isolated 86-day Pre-Test (2026-06-15 .. 2026-09-08) using cached Champion V7.1 OOF.

Tests WHY `meta_lr` beat `platt` on 0bp WR (`61.82% -> 62.05%`, `minM 57.04% -> 58.62%`, `PnL +388U`)
while hurting `+2.8bp` slipped WR, and fixes BOTH:
  1. Compact 6-8 feature Epistemic Meta-Labeler (eliminating 24-feature 60m overfitting!)
  2. Slippage-Aware Meta-Labeler (trained on `WIN_at_1.5bp` and `WIN_at_2.8bp`!)
  3. Volatility-Floor / Raw-Arb-BPS Gate (skipping ultra-low-vol dead zones where 2.8bp execution lag
     eats >20% of 10m sigma!)
  4. Per-Horizon Z-Rank / Horizon-Neutral Meta Multiplier (prevents 30m/60m meta-inflation from
     starving high-turnover 10m slots!)
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import OOS_EVAL_START, PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START, simulate_binance_5slot
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from exp_attacks_2_4_6b import build_base_and_epistemic_arrays
from run_champion_pretest import V71_PRETEST_OOF, make_targets


def main():
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p = df_btc.loc[pre_cut].copy()
    df_eth_p = df_eth.loc[pre_cut].copy()

    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    with open(V71_PRETEST_OOF, "rb") as fp:
        stage1 = pickle.load(fp)

    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    _, ev_b = build_v8_extra_features("BTCUSDT", df_btc_p, df_eth_p, sig_b, fund_btc, df_ext, df_s1, df_v7)
    _, ev_e = build_v8_extra_features("ETHUSDT", df_eth_p, df_btc_p, sig_e, fund_eth, df_ext, df_s1, df_v7)

    mb = pd.DataFrame({"timestamp_utc": df_btc_p["timestamp_utc"], "vol_20": np.log(df_btc_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_eth_p["timestamp_utc"], "vol_20": np.log(df_eth_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    ts = pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True))
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)

    z_unit, meta_feats, meta_names = build_base_and_epistemic_arrays(stage1, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    idx_m = {k: i for i, k in enumerate(meta_names)}

    # Compact high-SNR EVEN epistemic subset (zero bloat, zero 60m overfitting!)
    compact_cols = ["abs_zu", "abs_zu_sqrt", "fam_cv", "fam_agree", "lin_nl_gap", "xh_10", "xh_30", "xasset", "spoof", "iv_rv", "log_sig"]
    c_idx = [idx_m[k] for k in compact_cols]
    # Pure epistemic (no vol bias)
    pure_epi_cols = ["abs_zu", "abs_zu_sqrt", "fam_cv", "fam_agree", "lin_nl_gap", "xh_10", "xh_30", "xasset", "spoof"]
    pe_idx = [idx_m[k] for k in pure_epi_cols]

    modes = ("platt", "meta_compact_0bp", "meta_pure_epi", "meta_slip15", "meta_slip28", "meta_blend_platt_s15")
    streams = {m: [] for m in modes}
    seeds = {m: [] for m in modes}
    sig10_pt = {"B": sig_b.values[pt_mask] * 10000.0, "E": sig_e.values[pt_mask] * 10000.0}  # in bps

    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc_p, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth_p, me, h)

        def _win_label(ep, sp, zu, slip_bp: float):
            is_l = zu >= 0.0
            sl = slip_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            w = np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64)
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), w, np.nan)

        w0_b, w0_e = _win_label(ep_b, sp_b, z_unit[h]["B"], 0.0), _win_label(ep_e, sp_e, z_unit[h]["E"], 0.0)
        w15_b, w15_e = _win_label(ep_b, sp_b, z_unit[h]["B"], 1.5), _win_label(ep_e, sp_e, z_unit[h]["E"], 1.5)
        w28_b, w28_e = _win_label(ep_b, sp_b, z_unit[h]["B"], 2.8), _win_label(ep_e, sp_e, z_unit[h]["E"], 2.8)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z_unit[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z_unit[h]["E"])

            Xz = np.concatenate([z_unit[h]["B"][cb], z_unit[h]["E"][ce]]).reshape(-1, 1)
            yz = np.concatenate([y_b[cb], y_e[ce]]).astype(int)
            lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(Xz, yz)

            def _fit_m(cols_idx, wb, we, C=0.02):
                M = np.vstack([meta_feats[h]["B"][cb][:, cols_idx], meta_feats[h]["E"][ce][:, cols_idx]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
                Ms = np.clip((M - mu) / sd, -5.0, 5.0)
                clf = LogisticRegression(C=C, fit_intercept=True, max_iter=400).fit(Ms, y)
                return clf, mu, sd

            mc0 = _fit_m(c_idx, w0_b, w0_e, C=0.02)
            mpe = _fit_m(pe_idx, w0_b, w0_e, C=0.02)
            ms15 = _fit_m(c_idx, w15_b, w15_e, C=0.02)
            ms28 = _fit_m(c_idx, w28_b, w28_e, C=0.02)

            out = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_unit[h][sk][te_mask], nan=0.0)
                p1 = lr1.predict_proba(zt.reshape(-1, 1))[:, 1]
                conf1 = np.maximum(p1, 1.0 - p1)

                def _pm(mdl_tup, cols_idx):
                    clf, mu, sd = mdl_tup
                    Mt = np.clip((meta_feats[h][sk][te_mask][:, cols_idx] - mu) / sd, -5.0, 5.0)
                    pw = np.clip(clf.predict_proba(Mt)[:, 1], 0.50, 0.98)
                    return np.where(zt > 0, pw, np.where(zt < 0, 1.0 - pw, 0.5))

                pm_c0 = _pm(mc0, c_idx)
                pm_pe = _pm(mpe, pe_idx)
                pm_s15 = _pm(ms15, c_idx)
                pm_s28 = _pm(ms28, c_idx)
                # Blend Platt confidence + Slip-1.5bp Meta (best of both worlds!)
                pw_b = 0.55 * conf1 + 0.45 * np.maximum(pm_s15, 1.0 - pm_s15)
                pm_blend = np.where(zt > 0, pw_b, np.where(zt < 0, 1.0 - pw_b, 0.5))
                out[sk] = {
                    "platt": p1, "meta_compact_0bp": pm_c0, "meta_pure_epi": pm_pe,
                    "meta_slip15": pm_s15, "meta_slip28": pm_s28, "meta_blend_platt_s15": pm_blend,
                }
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
                streams[m].append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": pf[m][sk][pt_mask],
                    "entry_price": ep[pt_mask], "settle_price": sp[pt_mask], "valid_px": vp[pt_mask],
                })

    seeds_flat = {m: np.column_stack(seeds[m]).ravel() for m in modes}
    pt_ts = ts[pt_mask]

    print("=== DEEP ATTACK #4: COMPACT & SLIPPAGE-AWARE META-LABELING (86d PRE-TEST, 5-SLOT, cap={60:1,30:2}) ===")
    for m in modes:
        print(f"\n--- {m} ---")
        for td in (80, 140, 200, 260):
            r = simulate_binance_5slot(
                streams[m], pt_ts, max_open_orders=5, cooldown_min=2,
                max_slots_by_horizon={60: 1, 30: 2},
                adaptive_target_daily=td, adaptive_seed_scores=seeds_flat[m], adaptive_min_floor=0.54,
            )
            print(
                f"  td={td:3d} -> real={r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl2.8:{r['wr_slipped_pct']:5.2f}%) "
                f"ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}%"
            )

    # Also test Volatility Floor Gate on Platt (skip dead low-vol minutes where sig10 < X bps!)
    print("\n=== VOLATILITY-FLOOR GATE ON PLATT (5-SLOT, target=200/d) ===")
    for min_sig_bp in (0.0, 10.0, 15.0, 20.0, 25.0):
        st_v = []
        for s in streams["platt"]:
            s2 = dict(s)
            sk = "B" if s["symbol"].startswith("BTC") else "E"
            s2["meta_pass"] = sig10_pt[sk] >= min_sig_bp
            st_v.append(s2)
        r = simulate_binance_5slot(
            st_v, pt_ts, max_open_orders=5, cooldown_min=2,
            max_slots_by_horizon={60: 1, 30: 2},
            adaptive_target_daily=200, adaptive_seed_scores=seeds_flat["platt"], adaptive_min_floor=0.55,
        )
        print(
            f"  min_sig10>={min_sig_bp:4.1f}bp -> real={r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl2.8:{r['wr_slipped_pct']:5.2f}%) "
            f"ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% rej_meta={r['rejected_meta']}"
        )


if __name__ == "__main__":
    main()
