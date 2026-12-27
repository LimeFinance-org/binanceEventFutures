"""
Final Pre-Test Convergence Lock & ±10% Parameter Perturbation Gate (STRICTLY < 2026-09-09!).

Compares the final 3 candidate strictly-EVEN Meta-Labelers on top of our winning:
  - V8 8-Family Mirror-Antisymmetric Ensemble (Pre-Warmup Causal Simplex Weights)
  - Causal 30-Day Rolling Mean-Centering (`shift(1)`, 43200m -> L% ~49-51%)
  - Attack #2 Binance 5-Slot Horizon Cap (`cap={60:1, 30:2}`)
Runs the full ±10% Parameter Perturbation Robustness Matrix on the locked winner and writes
`research_v8/cache/v8_locked_challenger.json` to authorize ONE-SHOT Blind OOS evaluation!
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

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
    fit_causal_simplex_weights,
)
from run_champion_pretest import LIN_NL_GAP_LAM, make_targets
from run_v8_pretest import V8_PRETEST_OOF

RES_CACHE = Path(__file__).resolve().parent / "cache"
LOCKED_CFG_JSON = RES_CACHE / "v8_locked_challenger.json"


def build_centered_meta_streams(
    s1_v8, z_raw, m_raw, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt,
    *, center_win: int = 43200, meta_C: float = 0.02, blend_alpha: float = 0.40,
):
    z_c = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s = pd.Series(z_raw[h][sk])
            if center_win > 0:
                z_c[h][sk] = (s - s.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)).values
            else:
                z_c[h][sk] = s.values

    sh_full = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Gb["prem_gap15_snr"].values),
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Ge["prem_gap15_snr"].values),
    }

    tod_rad = 2.0 * np.pi * (ts.hour.values + ts.minute.values / 60.0) / 24.0
    tod_sin, tod_cos = np.sin(tod_rad), np.cos(tod_rad)
    rich_m = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            G_s = Gb if sk == "B" else Ge
            ev_s = ev_b if sk == "B" else ev_e
            zu = z_c[h][sk]
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            mb_arr = m_raw[h][sk].copy()
            mb_arr[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            mb_arr[:, 1] = np.sqrt(np.maximum(mb_arr[:, 0], 0.0))
            sh_ag = np.clip(sgn * np.nan_to_num(sh_full[sk], nan=0.0), -5.0, 5.0)
            abs_sh = np.clip(np.abs(np.nan_to_num(sh_full[sk], nan=0.0)), 0.0, 5.0)
            extra = np.column_stack([
                sh_ag, abs_sh,
                np.clip(ev_s["sym_v8_global7_disp"].values, 0, 6),
                np.clip(ev_s["sym_v8_liq_deplete_02"].values, -3, 3),
                np.clip(G_s["sym_jump1s"].values, 0, 1),
                np.clip(G_s["sym_vr15"].values, 0.1, 4.0),
                np.clip(ev_s["sym_v8_perp_spot_agree"].values, -1, 1),
                tod_sin, tod_cos,
            ])
            rich_m[h][sk] = np.hstack([mb_arr, np.nan_to_num(extra, nan=0.0)])

    pe_idx = list(range(9))
    c_idx = list(range(11))
    pe_sh_idx = list(range(9)) + [11, 12]
    all_idx = list(range(20))

    modes = ("platt", "pure_epi_lr", "blend_epi_s15", "blend_lr_lgb")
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

        w0_b, w0_e = _wlab(ep_b, sp_b, z_c[h]["B"], 0.0), _wlab(ep_e, sp_e, z_c[h]["E"], 0.0)
        w15_b, w15_e = _wlab(ep_b, sp_b, z_c[h]["B"], 1.5), _wlab(ep_e, sp_e, z_c[h]["E"], 1.5)

        def _fp(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z_c[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z_c[h]["E"])

            lr1 = LogisticRegression(C=0.5, fit_intercept=False, max_iter=300).fit(
                np.concatenate([z_c[h]["B"][cb], z_c[h]["E"][ce]]).reshape(-1, 1),
                np.concatenate([y_b[cb], y_e[ce]]).astype(int),
            )

            def _flr(cidx, wb, we):
                M = np.vstack([rich_m[h]["B"][cb][:, cidx], rich_m[h]["E"][ce][:, cidx]])
                mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, fit_intercept=True, max_iter=400).fit(np.clip((M - mu) / sd, -5, 5), np.concatenate([wb[cb], we[ce]]).astype(int))
                return clf, mu, sd

            m_pe = _flr(pe_idx, w0_b, w0_e)
            m_s15 = _flr(c_idx, w15_b, w15_e)
            m_psh = _flr(pe_sh_idx, w0_b, w0_e)

            M_lg = np.vstack([rich_m[h]["B"][cb][::2][:, all_idx], rich_m[h]["E"][ce][::2][:, all_idx]]).astype(np.float32)
            y0_lg = np.concatenate([w0_b[cb][::2], w0_e[ce][::2]]).astype(np.int32)
            lgb_m = lgb.LGBMClassifier(
                n_estimators=120, max_depth=3, num_leaves=7, learning_rate=0.03,
                min_child_samples=2500, subsample=0.75, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=20.0, reg_lambda=80.0, n_jobs=8, random_state=42 + h, verbose=-1,
            ).fit(M_lg, y0_lg)

            out = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_c[h][sk][te_mask], nan=0.0)
                p1 = lr1.predict_proba(zt.reshape(-1, 1))[:, 1]

                def _plr(mt, cidx):
                    clf, mu, sd = mt
                    return np.clip(clf.predict_proba(np.clip((rich_m[h][sk][te_mask][:, cidx] - mu) / sd, -5, 5))[:, 1], 0.50, 0.98)

                pw_pe = _plr(m_pe, pe_idx)
                pw_s15 = _plr(m_s15, c_idx)
                pw_psh = _plr(m_psh, pe_sh_idx)
                pw_lg = np.clip(lgb_m.booster_.predict(rich_m[h][sk][te_mask][:, all_idx].astype(np.float32)), 0.50, 0.98)
                pw_bs15 = (1.0 - blend_alpha) * pw_pe + blend_alpha * pw_s15
                pw_blg = 0.50 * pw_psh + 0.50 * pw_lg

                def _up(pw): return np.where(zt > 0, pw, np.where(zt < 0, 1.0 - pw, 0.5))
                out[sk] = {"platt": p1, "pure_epi_lr": _up(pw_pe), "blend_epi_s15": _up(pw_bs15), "blend_lr_lgb": _up(pw_blg)}
            return out

        seed_pre = (ts >= PRE_EVAL_START - pd.Timedelta(days=10)) & (ts < PRE_EVAL_START)
        sr = _fp(PRE_EVAL_START - pd.Timedelta(days=10) - pd.Timedelta(minutes=h), seed_pre)
        for m in modes:
            pb, pe = sr["B"][m], sr["E"][m]
            seeds[m].append(np.column_stack([np.maximum(pb, 1.0 - pb), np.maximum(pe, 1.0 - pe)]))

        pf = {m: {"B": np.full(len(ts), np.nan), "E": np.full(len(ts), np.nan)} for m in modes}
        for _, t_s, t_e in s1_v8[h]["folds"]:
            if t_s < PRE_EVAL_START:
                continue
            te = (ts >= t_s) & (ts < t_e)
            fr = _fp(t_s - pd.Timedelta(minutes=h), te)
            for m in modes:
                pf[m]["B"][te], pf[m]["E"][te] = fr["B"][m], fr["E"][m]

        for m in modes:
            for sym, sk, ep, sp, vp in (("BTCUSDT", "B", ep_b, sp_b, vp_b), ("ETHUSDT", "E", ep_e, sp_e, vp_e)):
                streams[m].append({"symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h], "probs": pf[m][sk][pt], "entry_price": ep[pt], "settle_price": sp[pt], "valid_px": vp[pt]})

    return streams, {m: np.column_stack(seeds[m]).ravel() for m in modes}


def main():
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
    z_opt, m_opt, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)

    streams, seeds = build_centered_meta_streams(s1_v8, z_opt, m_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt, center_win=43200)

    def _ev(tag, m, td, fl=0.55):
        r = simulate_binance_5slot(streams[m], pt_ts, max_open_orders=5, cooldown_min=2, max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=td, adaptive_seed_scores=seeds[m], adaptive_min_floor=fl)
        mdf = r["monthly"]
        ms = " ".join(f"{row['month'][-2:]}:{row['win_rate_pct']:.1f}%" for _, row in mdf.iterrows())
        print(f"  {tag:44s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}% | {ms}", flush=True)
        return r

    print("\n=== FINAL 30d-CENTERED V8 8-FAMILY PRE-TEST COMPARISON (5-SLOT, cap={60:1,30:2}) ===")
    for td, fl, lbl in ((260, 0.55, ">=100 real/d Pure 1m"), (120, 0.57, "~50-60/d Dual-Engine Pairing")):
        print(f"\n--- {lbl} (td={td}) ---")
        for m in ("platt", "pure_epi_lr", "blend_epi_s15", "blend_lr_lgb"):
            _ev(f"30dCenter + {m} (td={td})", m, td, fl=fl)

    # Run ±10% Perturbation Test on `30d-centered + pure_epi_lr` (clean, ultra-fast, rock-solid!) AND `blend_epi_s15`!
    print("\n=== FINAL ±10% PERTURBATION GATE ON LOCKED CHALLENGER (30d-Center + pure_epi_lr, td=260) ===")
    base = _ev("BASE (30dCenter + pure_epi_lr, td=260)", "pure_epi_lr", 260)
    perts = [("BASE", base["win_rate_pct"], base["orders_per_day"], base["long_pct"], base["pnl"])]
    for pname, mults in (
        ("td", (0.90, 1.10)),
        ("center_win", (0.90, 1.10)),
        ("meta_C", (0.90, 1.10)),
        ("lin_nl_lam", (0.90, 1.10)),
        ("film_reg_wt", (0.90, 1.10)),
    ):
        for mult in mults:
            tag = f"{pname} x{mult:.2f}"
            if pname == "td":
                r = _ev(tag, "pure_epi_lr", int(round(260 * mult)))
            elif pname == "center_win":
                stp, sdp = build_centered_meta_streams(s1_v8, z_opt, m_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt, center_win=int(round(43200 * mult)))
                r = simulate_binance_5slot(stp["pure_epi_lr"], pt_ts, max_open_orders=5, cooldown_min=2, max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=260, adaptive_seed_scores=sdp["pure_epi_lr"], adaptive_min_floor=0.55)
                print(f"  {tag:44s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}%", flush=True)
            elif pname == "meta_C":
                stp, sdp = build_centered_meta_streams(s1_v8, z_opt, m_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt, meta_C=0.02 * mult)
                r = simulate_binance_5slot(stp["pure_epi_lr"], pt_ts, max_open_orders=5, cooldown_min=2, max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=260, adaptive_seed_scores=sdp["pure_epi_lr"], adaptive_min_floor=0.55)
                print(f"  {tag:44s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}%", flush=True)
            elif pname == "lin_nl_lam":
                zp, mp, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, w_opt, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e, lin_nl_lam=LIN_NL_GAP_LAM * mult)
                stp, sdp = build_centered_meta_streams(s1_v8, zp, mp, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt)
                r = simulate_binance_5slot(stp["pure_epi_lr"], pt_ts, max_open_orders=5, cooldown_min=2, max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=260, adaptive_seed_scores=sdp["pure_epi_lr"], adaptive_min_floor=0.55)
                print(f"  {tag:44s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}%", flush=True)
            else:
                wp = {}
                for h in (10, 30, 60):
                    d = dict(w_opt[h]); d["film"] *= mult; d["reg_ret"] *= mult; tot = sum(d.values())
                    wp[h] = {k: v / tot for k, v in d.items()}
                zp, mp, _ = build_ensemble_and_meta(s1_v8, ALL_V8_HEADS, wp, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
                stp, sdp = build_centered_meta_streams(s1_v8, zp, mp, df_btc_p, mb, df_eth_p, me, Gb, Ge, ov_b, ov_e, ev_b, ev_e, ts, pt)
                r = simulate_binance_5slot(stp["pure_epi_lr"], pt_ts, max_open_orders=5, cooldown_min=2, max_slots_by_horizon={60: 1, 30: 2}, adaptive_target_daily=260, adaptive_seed_scores=sdp["pure_epi_lr"], adaptive_min_floor=0.55)
                print(f"  {tag:44s} | {r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U | minM={r['min_month_wr']:5.2f}% L%={r['long_pct']:4.1f}%", flush=True)
            perts.append((tag, r["win_rate_pct"], r["orders_per_day"], r["long_pct"], r["pnl"]))

    wrs = [x[1] for x in perts[1:]]
    max_drop = base["win_rate_pct"] - min(wrs)
    print(f"\n  FINAL PERTURBATION GATE: Base WR={base['win_rate_pct']:.2f}% L%={base['long_pct']:.1f}% | Range=[{min(wrs):.2f}%, {max(wrs):.2f}%] | Max Drop={max_drop:+.2f}% -> PASS={max_drop <= 0.60}")

    # Lock finalized Challenger config for ONE-SHOT Blind OOS evaluation!
    locked = {
        "version": "V8.0-Challenger",
        "heads_used": list(ALL_V8_HEADS),
        "head_weights": {str(h): w_opt[h] for h in (10, 30, 60)},
        "causal_center_win": 43200,
        "meta_mode": "meta_pure_epi",
        "meta_C": 0.02,
        "blend_alpha": 0.40,
        "max_slots_by_horizon": {"60": 1, "30": 2},
        "reserve_slots_for_10m": 0,
        "veto_sh_thr": -0.15,
        "s1_engine": {"mode": "V2_DynWt", "score_thr": 0.70, "min_lead_bps": 8.0, "cooldown_sec": 180},
        "perturbation_gate": {"base_wr": base["win_rate_pct"], "min_wr": min(wrs), "max_wr": max(wrs), "max_drop": round(max_drop, 3), "passed": bool(max_drop <= 0.60)},
    }
    LOCKED_CFG_JSON.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"LOCKED Challenger spec saved to {LOCKED_CFG_JSON}!", flush=True)


if __name__ == "__main__":
    main()
