"""
Deep Pre-Test R&D Rounds A & B (STRICTLY on 86-day Pre-Test `< 2026-09-09`, ZERO Blind OOS access!):

Tests 5 orthogonal levers on top of our V8 8-Family Pre-Test OOF:
  0. Exact LONG/SHORT symmetry diagnosis (`mean(z)`, `LONG WR` vs `SHORT WR`, rolling median check)
  1. Round A1: Properly wired `allow_mask` Attack #3B (`:00` Cross-Venue Shadow Conflict Veto) & Volatility-Floor Gate
  2. Round A2: Enhanced Strictly-EVEN Epistemic + Shadow-Agreement (`sgn * sh_score`) + Microstructure Meta-Labelers
               (Linear L2-LR vs Nonlinear Regularized LightGBM Meta — BOTH 100% strictly EVEN!)
  3. Round B1: Per-Horizon Opportunity-Cost Scheduling (`EV / h^alpha`, horizon confidence offsets `delta_h`)
  4. Round B2: Cross-Horizon 27-Head (9 families × 3 horizons) Strictly Causal Pre-Warmup Meta-Stacking!
"""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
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
from exp_v8_ablation_and_gates import (
    ALL_V8_HEADS,
    build_ensemble_and_meta,
    causal_std,
    fit_causal_simplex_weights,
)
from run_champion_pretest import make_targets
from run_v8_pretest import V8_PRETEST_OOF


def eval_row(label: str, st, pt_ts, sd, td: int, *, cap=None, res10=0, fl=0.55, pmode="conf"):
    r = simulate_binance_5slot(
        st, pt_ts, max_open_orders=5, cooldown_min=2,
        priority_mode=pmode, max_slots_by_horizon=cap, reserve_slots_for_10m=res10,
        adaptive_target_daily=td, adaptive_seed_scores=sd, adaptive_min_floor=fl,
    )
    mdf = r["monthly"]
    ms = " ".join(f"{row['month'][-2:]}:{row['win_rate_pct']:.1f}%" for _, row in mdf.iterrows()) if len(mdf) else ""
    hs = " ".join(f"{k}m:{v['share_pct']:.0f}%({v['wr_pct']:.1f}%)" for k, v in r["by_horizon"].items())
    print(
        f"  {label:48s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) "
        f"ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}% "
        f"rejM={r['rejected_meta']:4d} | {hs} | {ms}",
        flush=True,
    )
    return r


def main():
    print("Loading 86-day Pre-Test (< 2026-09-09) + V8 8-family OOF...", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p, df_eth_p = df_btc.loc[pre_cut].copy(), df_eth.loc[pre_cut].copy()
    ts = pd.DatetimeIndex(pd.to_datetime(df_btc_p["timestamp_utc"], utc=True))
    pt = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    pt_ts = ts[pt]

    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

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

    w_opt = fit_causal_simplex_weights(s1_v8, ALL_V8_HEADS, df_btc_p, mb, df_eth_p, me, ts)
    z_opt, m_opt, mn = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)

    # 0. Exact L% / Skew Diagnosis & Causal Rolling Centering Test!
    print("\n================ 0. LONG/SHORT SYMMETRY DIAGNOSIS & CAUSAL ROLLING CENTERING (86d PRE-TEST) ================")
    for h in (10, 30, 60):
        _, _, _, y_b, _, _ = make_targets(df_btc_p, mb, h)
        _, _, _, y_e, _, _ = make_targets(df_eth_p, me, h)
        for sym, sk, y in (("BTC", "B", y_b), ("ETH", "E", y_e)):
            z = z_opt[h][sk][pt]
            ok = np.isfinite(z) & np.isfinite(y[pt])
            zk, yk = z[ok], y[pt][ok]
            top5 = np.abs(zk) >= np.quantile(np.abs(zk), 0.95)
            wr_l = (yk[top5 & (zk >= 0)] == 1).mean() * 100
            wr_s = (yk[top5 & (zk < 0)] == 0).mean() * 100
            print(f"  [{h:2d}m {sym}] RAW  mean={zk.mean():+.4f} med={np.median(zk):+.4f} | top5 L%={(zk[top5]>=0).mean()*100:4.1f}% | L_WR={wr_l:5.2f}% S_WR={wr_s:5.2f}% | top5_ALL={(yk[top5]==(zk[top5]>=0)).mean()*100:5.2f}%")

    # Test strictly causal rolling mean/median re-centering (W = 3d, 7d, 14d, 30d) on 5-slot Platt first!
    for c_tag, c_win in (("RAW (no center)", 0), ("Causal 3d mean-center", 4320), ("Causal 7d mean-center", 10080), ("Causal 14d mean-center", 20160), ("Causal 30d mean-center", 43200)):
        st_c, sd_c = [], []
        for h in (10, 30, 60):
            ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc_p, mb, h)
            ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth_p, me, h)
            zc = {}
            for sk in ("B", "E"):
                s = pd.Series(z_opt[h][sk])
                if c_win > 0:
                    rm = s.rolling(c_win, min_periods=min(1440, c_win)).mean().shift(1).fillna(0.0)
                    zc[sk] = (s - rm).values
                else:
                    zc[sk] = s.values

            def _pl(cut_ts, te_mask):
                cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(zc["B"])
                ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(zc["E"])
                lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
                    np.concatenate([zc["B"][cb], zc["E"][ce]]).reshape(-1, 1),
                    np.concatenate([y_b[cb], y_e[ce]]).astype(int),
                )
                return {sk: lr1.predict_proba(np.nan_to_num(zc[sk][te_mask], nan=0.0).reshape(-1, 1))[:, 1] for sk in ("B", "E")}

            seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
            sr = _pl(PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h), seed_pre)
            sd_c.append(np.column_stack([np.maximum(sr["B"], 1.0 - sr["B"]), np.maximum(sr["E"], 1.0 - sr["E"])]))
            pf = {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)}
            for _, t_s, t_e in s1_v8[h]["folds"]:
                if t_s < PRE_EVAL_START:
                    continue
                te = (ts >= t_s) & (ts < t_e)
                fr = _pl(t_s - pd.Timedelta(minutes=h), te)
                pf["B"][te], pf["E"][te] = fr["B"], fr["E"]
            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                st_c.append({"symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h], "probs": pf[sk][pt], "entry_price": ep[pt], "settle_price": sp[pt], "valid_px": vp[pt]})
        eval_row(f"CenterTest {c_tag} (td=250)", st_c, pt_ts, np.column_stack(sd_c).ravel(), 250, cap={60: 1, 30: 2})

    # Apply causal 14d mean-centering to z_opt for Rounds A & B as well, and compare!
    z_opt_raw = z_opt
    z_opt = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s = pd.Series(z_opt_raw[h][sk])
            z_opt[h][sk] = (s - s.rolling(20160, min_periods=1440).mean().shift(1).fillna(0.0)).values

    # Full-length `:00` shadow score (strictly causal <= t-1 close vs idx_open[t]!)
    sh_full = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Gb["prem_gap15_snr"].values),
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Ge["prem_gap15_snr"].values),
    }

    # Build RICH Strictly-EVEN Epistemic + Shadow-Agreement + Microstructure Meta-Feature Matrix!
    tod_rad = 2.0 * np.pi * (ts.hour.values + ts.minute.values / 60.0) / 24.0
    tod_sin = np.sin(tod_rad)
    tod_cos = np.cos(tod_rad)
    rich_meta = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            G_s = Gb if sk == "B" else Ge
            ev_s = ev_b if sk == "B" else ev_e
            zu = z_opt[h][sk]
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            sh_agree = np.clip(sgn * np.nan_to_num(sh_full[sk], nan=0.0), -5.0, 5.0)
            abs_sh = np.clip(np.abs(np.nan_to_num(sh_full[sk], nan=0.0)), 0.0, 5.0)
            # Update abs_zu & abs_zu_sqrt in m_opt to use centered z_opt!
            m_base = m_opt[h][sk].copy()
            m_base[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m_base[:, 1] = np.sqrt(np.maximum(m_base[:, 0], 0.0))
            extra = np.column_stack([
                sh_agree,
                abs_sh,
                np.clip(ev_s["sym_v8_global7_disp"].values, 0, 6),
                np.clip(ev_s["sym_v8_liq_deplete_02"].values, -3, 3),
                np.clip(G_s["sym_jump1s"].values, 0, 1),
                np.clip(G_s["sym_vr15"].values, 0.1, 4.0),
                np.clip(ev_s["sym_v8_perp_spot_agree"].values, -1, 1),
                tod_sin,
                tod_cos,
            ])
            rich_meta[h][sk] = np.hstack([m_base, np.nan_to_num(extra, nan=0.0)])

    # Check feature indices: m_opt has 11 cols (0..8 pure_epi, 9=iv_rv, 10=log_sig), extra has 9 cols (11=sh_agree, 12=abs_sh, ..., 19=tod_cos)
    pe_idx = list(range(9))
    pe_sh_idx = list(range(9)) + [11, 12]
    rich_0bp_idx = list(range(9)) + [9, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    rich_all_idx = list(range(20))

    # Build calibrated streams for: PureEpi-LR, PureEpi+Shadow-LR, Rich-LR, Rich-LGB (nonlinear strictly-EVEN!), Rich-LGB+LR Blend, Rich-Slip15-LGB+LR Blend!
    modes = ("pure_epi_lr", "epi_sh_lr", "rich_lr", "rich_lgb", "blend_lr_lgb", "blend_lgb_s15")
    streams = {m: [] for m in modes}
    seeds = {m: [] for m in modes}

    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc_p, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth_p, me, h)

        def _wlab(ep, sp, zu, slip_bp: float):
            is_l = zu >= 0.0
            sl = slip_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wlab(ep_b, sp_b, z_opt[h]["B"], 0.0), _wlab(ep_e, sp_e, z_opt[h]["E"], 0.0)
        w15_b, w15_e = _wlab(ep_b, sp_b, z_opt[h]["B"], 1.5), _wlab(ep_e, sp_e, z_opt[h]["E"], 1.5)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z_opt[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z_opt[h]["E"])

            def _fit_lr(cidx, wb, we, C=0.02):
                M = np.vstack([rich_meta[h]["B"][cb][:, cidx], rich_meta[h]["E"][ce][:, cidx]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
                clf = LogisticRegression(C=C, fit_intercept=True, max_iter=400).fit(np.clip((M - mu) / sd, -5, 5), y)
                return clf, mu, sd

            lr_pe = _fit_lr(pe_idx, w0_b, w0_e, C=0.02)
            lr_psh = _fit_lr(pe_sh_idx, w0_b, w0_e, C=0.02)
            lr_rich = _fit_lr(rich_0bp_idx, w0_b, w0_e, C=0.015)

            # Shallow, heavily regularized LightGBM Meta-Labeler on STRICTLY EVEN features (stride=2 for speed & anti-overfit)
            M_lg = np.vstack([rich_meta[h]["B"][cb][::2][:, rich_all_idx], rich_meta[h]["E"][ce][::2][:, rich_all_idx]]).astype(np.float32)
            y0_lg = np.concatenate([w0_b[cb][::2], w0_e[ce][::2]]).astype(np.int32)
            y15_lg = np.concatenate([w15_b[cb][::2], w15_e[ce][::2]]).astype(np.int32)
            lgb_0 = lgb.LGBMClassifier(
                n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=2500, subsample=0.75, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=20.0, reg_lambda=80.0, n_jobs=8, random_state=42 + h, verbose=-1,
            ).fit(M_lg, y0_lg)
            lgb_15 = lgb.LGBMClassifier(
                n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=2500, subsample=0.75, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=20.0, reg_lambda=80.0, n_jobs=8, random_state=142 + h, verbose=-1,
            ).fit(M_lg, y15_lg)

            out = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_opt[h][sk][te_mask], nan=0.0)

                def _pred_lr(mt, cidx):
                    clf, mu, sd = mt
                    return np.clip(clf.predict_proba(np.clip((rich_meta[h][sk][te_mask][:, cidx] - mu) / sd, -5, 5))[:, 1], 0.50, 0.98)

                pw_pe = _pred_lr(lr_pe, pe_idx)
                pw_psh = _pred_lr(lr_psh, pe_sh_idx)
                pw_rich = _pred_lr(lr_rich, rich_0bp_idx)
                Mt_lg = rich_meta[h][sk][te_mask][:, rich_all_idx].astype(np.float32)
                pw_lg0 = np.clip(lgb_0.booster_.predict(Mt_lg), 0.50, 0.98)
                pw_lg15 = np.clip(lgb_15.booster_.predict(Mt_lg), 0.50, 0.98)
                pw_bl = 0.50 * pw_psh + 0.50 * pw_lg0
                pw_bls = 0.55 * pw_bl + 0.45 * pw_lg15

                def _to_up(pw):
                    return np.where(zt > 0, pw, np.where(zt < 0, 1.0 - pw, 0.5))

                out[sk] = {
                    "pure_epi_lr": _to_up(pw_pe),
                    "epi_sh_lr": _to_up(pw_psh),
                    "rich_lr": _to_up(pw_rich),
                    "rich_lgb": _to_up(pw_lg0),
                    "blend_lr_lgb": _to_up(pw_bl),
                    "blend_lgb_s15": _to_up(pw_bls),
                }
            return out

        seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
        sr = _fit_pred(PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h), seed_pre)
        for m in modes:
            pb, pe = sr["B"][m], sr["E"][m]
            seeds[m].append(np.column_stack([np.maximum(pb, 1.0 - pb), np.maximum(pe, 1.0 - pe)]))

        pf = {m: {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)} for m in modes}
        for _, t_s, t_e in s1_v8[h]["folds"]:
            if t_s < PRE_EVAL_START:
                continue
            te = (ts >= t_s) & (ts < t_e)
            fr = _fit_pred(t_s - pd.Timedelta(minutes=h), te)
            for m in modes:
                pf[m]["B"][te], pf[m]["E"][te] = fr["B"][m], fr["E"][m]

        for m in modes:
            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                streams[m].append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": pf[m][sk][pt], "entry_price": ep[pt], "settle_price": sp[pt], "valid_px": vp[pt],
                })

    seeds_flat = {m: np.column_stack(seeds[m]).ravel() for m in modes}

    print("\n================ 1. ROUND A2: NONLINEAR & SHADOW-AGREE STRICTLY-EVEN META-LABELERS (5-SLOT, td=230 & td=100) ================")
    for td, fl in ((230, 0.55), (100, 0.58)):
        print(f"\n--- target_daily={td}/d (5-slot, cap={{60:1,30:2}}) ---")
        for m in modes:
            eval_row(f"{m} (td={td})", streams[m], pt_ts, seeds_flat[m], td, cap={60: 1, 30: 2}, fl=fl)

    print("\n================ 2. ROUND A1: FIXED `allow_mask` SHADOW VETO & VOLATILITY FLOOR (on best Meta, td=230) ================")
    best_m = "blend_lr_lgb"
    sh_pt = {"B": sh_full["B"][pt], "E": sh_full["E"][pt]}
    sig_pt = {"B": sig_b.values[pt] * 10000.0, "E": sig_e.values[pt] * 10000.0}
    for vthr in (None, -0.35, -0.15, 0.0, +0.10):
        st_v = []
        for s in streams[best_m]:
            s2 = dict(s)
            if vthr is not None:
                sk = "B" if s["symbol"].startswith("BTC") else "E"
                sgn = np.where(s["probs"] >= 0.5, 1.0, -1.0)
                s2["allow_mask"] = (sgn * sh_pt[sk]) >= vthr
            st_v.append(s2)
        eval_row(f"ShadowVeto(sh>={vthr}) on {best_m}", st_v, pt_ts, seeds_flat[best_m], 230, cap={60: 1, 30: 2})

    for vfl in (0.0, 22.0, 28.0, 35.0):
        st_v = []
        for s in streams[best_m]:
            s2 = dict(s)
            sk = "B" if s["symbol"].startswith("BTC") else "E"
            s2["allow_mask"] = sig_pt[sk] >= vfl
            st_v.append(s2)
        eval_row(f"VolFloor(sig10>={vfl:4.1f}bp) on {best_m}", st_v, pt_ts, seeds_flat[best_m], 230, cap={60: 1, 30: 2})

    print("\n================ 3. ROUND B1: HORIZON OPPORTUNITY-COST OFFSET SCHEDULING (5-SLOT, td=230) ================")
    for tag, offsets in (
        ("No offset {10:0, 30:0, 60:0}", {10: 0.0, 30: 0.0, 60: 0.0}),
        ("Mild fast-pref {10:0, 30:-0.008, 60:-0.015}", {10: 0.0, 30: -0.008, 60: -0.015}),
        ("Strong fast-pref {10:0, 30:-0.015, 60:-0.025}", {10: 0.0, 30: -0.015, 60: -0.025}),
        ("10m ONLY {10:0, 30:-0.50, 60:-0.50}", {10: 0.0, 30: -0.50, 60: -0.50}),
        ("EV / sqrt(h) priority", "ev_sqrt"),
    ):
        st_r = []
        for s in streams[best_m]:
            s2 = dict(s)
            c = np.maximum(s["probs"], 1.0 - s["probs"])
            if offsets == "ev_sqrt":
                ev = c * s["payout"] - (1.0 - c)
                s2["rank_score"] = ev / np.sqrt(float(s["horizon"]))
            else:
                s2["rank_score"] = c + offsets[s["horizon"]]
            st_r.append(s2)
        eval_row(tag, st_r, pt_ts, None, 230, cap={60: 1, 30: 2}, fl=(-1.0 if offsets == "ev_sqrt" else 0.54), pmode="custom_rank")

    print("\n================ 4. ROUND B2: 27-HEAD CROSS-HORIZON CAUSAL PRE-WARMUP STACKING (AUC CHECK) ================")
    pw = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START)
    all_aucs = []
    for h in (10, 30, 60):
        _, _, _, y_b, _, _ = make_targets(df_btc_p, mb, h)
        _, _, _, y_e, _, _ = make_targets(df_eth_p, me, h)
        # 27 standardized columns: (9 families x 3 horizons)
        cols_b, cols_e = [], []
        for hh in (10, 30, 60):
            for fk in ALL_V8_HEADS:
                cols_b.append(causal_std(s1_v8[hh]["oof"][fk]["B"]))
                cols_e.append(causal_std(s1_v8[hh]["oof"][fk]["E"]))
        Xb27 = np.column_stack(cols_b)
        Xe27 = np.column_stack(cols_e)
        mb_tr = pw & np.isfinite(y_b) & np.all(np.isfinite(Xb27), axis=1)
        me_tr = pw & np.isfinite(y_e) & np.all(np.isfinite(Xe27), axis=1)
        X_tr = np.vstack([Xb27[mb_tr], Xe27[me_tr]])
        y_tr = np.concatenate([y_b[mb_tr], y_e[me_tr]]).astype(int)
        # Strictly ZERO-INTERCEPT L2 logistic stacker on 27 standardized antisymmetric heads!
        stk = LogisticRegression(C=0.002, fit_intercept=False, max_iter=300).fit(X_tr, y_tr)
        ob = pt & np.isfinite(y_b) & np.all(np.isfinite(Xb27), axis=1)
        oe = pt & np.isfinite(y_e) & np.all(np.isfinite(Xe27), axis=1)
        ab = roc_auc_score(y_b[ob], Xb27[ob] @ stk.coef_[0])
        ae = roc_auc_score(y_e[oe], Xe27[oe] @ stk.coef_[0])
        a_opt = 0.5 * (roc_auc_score(y_b[ob], z_opt[h]["B"][ob]) + roc_auc_score(y_e[oe], z_opt[h]["E"][oe]))
        all_aucs.append((0.5 * (ab + ae), a_opt))
        print(f"  [{h:2d}m] 27-Head Causal Stack AUC={0.5*(ab+ae):.5f} (B:{ab:.5f}/E:{ae:.5f}) vs V8 OptWt={a_opt:.5f} (diff={0.5*(ab+ae)-a_opt:+.5f})")
    print(f"  MEAN 27-Head Stack={np.mean([x[0] for x in all_aucs]):.5f} vs V8 OptWt={np.mean([x[1] for x in all_aucs]):.5f}")


if __name__ == "__main__":
    main()
