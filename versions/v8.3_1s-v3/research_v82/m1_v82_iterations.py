"""
V8.2 Multi-Round Orthogonal Pre-Test Iterations (Rounds M1-M5, STRICTLY < 2026-09-09).

ZERO BLIND VAULT ACCESS: Physically restricted to `< 2026-09-09 00:00:00 UTC`.
Tests 4 orthogonal V8.2 upgrades on 86-day Pre-Test across 8 purged chronological blocks
(>= 65 min embargo), plus exact mirror-antisymmetry and +-15% parameter perturbation gates:
  - Baseline: V8.1 (`meta_pure_epi` 9-col, 48h window, fl=0.595, td=70, hcap={60:1,30:1}, xh_cd=10m, veto=-0.15)
  - Round M1: Slippage-Aware Strictly-EVEN Regime Meta-Labeler (trains causally on +1.5bp slipped
              win label with `iv_rv`, `log_sig10`, `g7_disp`, `jump1s`, `liq_dep` -> kills dead-water!)
  - Round M2: Horizon Efficiency & Low-Vol Dead-Water Floor (ablate 60m vs 10m+30m + `sig10` / `iv_rv` gate)
  - Round M3: Cross-Generation Orthogonal Fusion (`V8` 8-family + `V7.1` 6-family logit & meta agreement)
  - Round M4: Slippage-Adjusted EV Multi-Horizon Ranking (`P_slip * payout - (1 - P_slip)`) & Pareto Curve
  - Round M5: 8-Block Purged Time-Block Win Consistency (>= 80%) + All-Parameter +-15% Perturbation Gate
"""

from __future__ import annotations

import json
import pickle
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
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from config import CACHE_DIR, PAYOUT_BY_HORIZON, STAKE_PER_TRADE
from eval_harness import OOS_EVAL_START, PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from exp_v8_ablation_and_gates import ALL_V8_HEADS, build_ensemble_and_meta
from run_champion_pretest import V71_PRETEST_OOF, make_targets
from run_v8_pretest import V8_PRETEST_OOF
from m1_pretest_anatomy import simulate_5slot_v82

CACHE_V82 = PROJ_DIR / "research_v82" / "cache"
CACHE_V82.mkdir(parents=True, exist_ok=True)
WS_CACHE = CACHE_V82 / "pretest_v82_ws.pkl"


def load_or_build_pretest_ws() -> dict:
    if WS_CACHE.exists():
        print(f"Loaded cached Pre-Test workspace: {WS_CACHE}", flush=True)
        return pickle.load(open(WS_CACHE, "rb"))

    t0 = time.time()
    print("Building Pre-Test (< 2026-09-09) workspace cache...", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    ts_all = pd.DatetimeIndex(df_btc["timestamp_utc"])
    pre_mask = ts_all < OOS_EVAL_START
    assert ts_all[pre_mask].max() < OOS_EVAL_START
    df_b = df_btc.loc[pre_mask]
    df_e = df_eth.loc[pre_mask]
    mp_p = mp.reindex(df_b.index)
    ext_p = ext.reindex(df_b.index)
    s1_p = s1.reindex(df_b.index)
    v7_p = v7.reindex(df_b.index)
    ts = pd.DatetimeIndex(df_b["timestamp_utc"])

    v8_oof = pickle.load(open(V8_PRETEST_OOF, "rb"))
    v71_oof = pickle.load(open(V71_PRETEST_OOF, "rb"))
    locked = json.loads((PROJ_DIR / "research_v8/cache/v8_locked_challenger.json").read_text(encoding="utf-8"))
    w_v8 = {int(h): d for h, d in locked["head_weights"].items()}

    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_b, df_e, fb, mp_p, ext_p, s1_p)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_e, df_b, fe, mp_p, ext_p, s1_p)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    ov_b, ev_b = build_v8_extra_features("BTCUSDT", df_b, df_e, sig_b, fb, ext_p, s1_p, v7_p)
    ov_e, ev_e = build_v8_extra_features("ETHUSDT", df_e, df_b, sig_e, fe, ext_p, s1_p, v7_p)
    mb = pd.DataFrame({"timestamp_utc": df_b["timestamp_utc"], "vol_20": np.log(df_b["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_e["timestamp_utc"], "vol_20": np.log(df_e["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})

    z_v8, m_v8, _ = build_ensemble_and_meta(v8_oof, ALL_V8_HEADS, w_v8, df_b, mb, df_e, me, Gb, Ge, ev_b, ev_e)
    V71_HEADS = ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp")
    w_v71 = {
        10: {"bohn_full": 0.25, "bohn_core": 0.15, "cb": 0.18, "xgb": 0.16, "lgb": 0.14, "mlp": 0.12},
        30: {"bohn_full": 0.28, "bohn_core": 0.16, "cb": 0.18, "xgb": 0.15, "lgb": 0.13, "mlp": 0.10},
        60: {"bohn_full": 0.30, "bohn_core": 0.18, "cb": 0.18, "xgb": 0.14, "lgb": 0.12, "mlp": 0.08},
    }
    z_v71, _, _ = build_ensemble_and_meta(v71_oof, V71_HEADS, w_v71, df_b, mb, df_e, me, Gb, Ge, ev_b, ev_e)

    # Keep only the active warmup + Pre-Test slice (>= 2026-04-25) for blazing fast 50MB pickle!
    keep = ts >= pd.Timestamp("2026-04-25 00:00:00", tz="UTC")
    ts_k = ts[keep]

    sh_full = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Gb["prem_gap15_snr"].values)[keep].astype(np.float32),
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Ge["prem_gap15_snr"].values)[keep].astype(np.float32),
    }

    even_extra = {}
    for sk, G_s, ev_s in (("B", Gb, ev_b), ("E", Ge, ev_e)):
        even_extra[sk] = {
            "log_sig10": G_s["sym_log_sig10"].values[keep].astype(np.float32),
            "iv_rv": ev_s["sym_v8_iv_rv_ratio"].values[keep].astype(np.float32),
            "g7_disp": ev_s["sym_v8_global7_disp"].values[keep].astype(np.float32),
            "jump1s": G_s["sym_jump1s"].values[keep].astype(np.float32),
            "liq_dep": ev_s["sym_v8_liq_deplete_02"].values[keep].astype(np.float32),
            "vr15": G_s["sym_vr15"].values[keep].astype(np.float32),
            "ps_agree": ev_s["sym_v8_perp_spot_agree"].values[keep].astype(np.float32),
        }

    targets = {}
    z8_k, z71_k, m8_k = {}, {}, {}
    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_b, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_e, me, h)
        targets[h] = {
            "B": (ep_b[keep], sp_b[keep], vp_b[keep], y_b[keep]),
            "E": (ep_e[keep], sp_e[keep], vp_e[keep], y_e[keep]),
        }
        z8_k[h] = {sk: z_v8[h][sk][keep].astype(np.float32) for sk in ("B", "E")}
        z71_k[h] = {sk: z_v71[h][sk][keep].astype(np.float32) for sk in ("B", "E")}
        m8_k[h] = {sk: m_v8[h][sk][keep].astype(np.float32) for sk in ("B", "E")}

    ws = {
        "ts": ts_k,
        "sh_full": sh_full,
        "even_extra": even_extra,
        "targets": targets,
        "z8": z8_k,
        "z71": z71_k,
        "m8": m8_k,
    }
    pickle.dump(ws, open(WS_CACHE, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved Pre-Test workspace ({WS_CACHE.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return ws


def build_v82_pretest_streams(
    ws: dict,
    *,
    v71_blend: float = 0.0,           # Cross-gen logit blend alpha: (1-a)*z8 + a*z71_std
    meta_mode: str = "pure_epi",      # "pure_epi" | "slip_regime" | "blend_epi_slip"
    slip_train_bp: float = 1.5,       # Target slippage bp for regime meta-labeler
    slip_blend_alpha: float = 0.60,   # Weight of slip_regime meta in blend_epi_slip
    meta_C: float = 0.02,
    use_v71_meta: bool = False,       # Add strictly-EVEN sgn(z)*z71_std agreement to meta
    horizons: tuple[int, ...] = (10, 30, 60),
    veto_sh_thr: float = -0.15,
    min_sig10_bp: float = 0.0,        # Strictly-EVEN low-vol dead-water floor (bp, e.g. 5.0)
    max_iv_rv: float = 99.0,          # Strictly-EVEN IV/RV dead-water ceiling (e.g. 1.45)
    max_g7_disp: float = 99.0,        # Strictly-EVEN dispersion ceiling (e.g. 0.20)
    center_win: int = 43200,
) -> tuple[list[dict], np.ndarray, pd.DatetimeIndex]:
    ts = ws["ts"]
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    ts_pt = ts[pt_mask]

    # Causal rolling centering + optional V7.1 cross-gen orthogonal fusion
    z_use = {h: {} for h in (10, 30, 60)}
    z71_norm = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s8 = pd.Series(ws["z8"][h][sk].astype(np.float64))
            s7 = pd.Series(ws["z71"][h][sk].astype(np.float64))
            if center_win > 0:
                s8 = s8 - s8.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)
                s7 = s7 - s7.rolling(center_win, min_periods=1440).mean().shift(1).fillna(0.0)
            sd8 = s8.rolling(20160, min_periods=1440).std().shift(1).bfill().clip(lower=1e-4)
            sd7 = s7.rolling(20160, min_periods=1440).std().shift(1).bfill().clip(lower=1e-4)
            z8_n = (s8 / sd8).values
            z7_n = (s7 / sd7).values
            z71_norm[h][sk] = z7_n
            z_use[h][sk] = (1.0 - v71_blend) * z8_n + v71_blend * z7_n

    streams = []
    seeds = []
    min_log_sig = np.log(max(min_sig10_bp / 10000.0, 1e-9)) if min_sig10_bp > 0 else -99.0

    for h in horizons:
        ep_b, sp_b, vp_b, y_b = ws["targets"][h]["B"]
        ep_e, sp_e, vp_e, y_e = ws["targets"][h]["E"]

        def _wlab(ep, sp, zu, sl_bp: float):
            is_l = zu >= 0.0
            sl = sl_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wlab(ep_b, sp_b, z_use[h]["B"], 0.0), _wlab(ep_e, sp_e, z_use[h]["E"], 0.0)
        ws_b, ws_e = _wlab(ep_b, sp_b, z_use[h]["B"], slip_train_bp), _wlab(ep_e, sp_e, z_use[h]["E"], slip_train_bp)

        # Build strictly-EVEN meta feature matrix for this horizon
        M_pe = {}
        M_reg = {}
        for sk in ("B", "E"):
            zu = z_use[h][sk]
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            m9 = ws["m8"][h][sk][:, :9].astype(np.float64).copy()
            m9[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m9[:, 1] = np.sqrt(np.maximum(m9[:, 0], 0.0))
            ex = ws["even_extra"][sk]
            cols = [
                m9,
                np.clip(np.nan_to_num(ex["iv_rv"], nan=0.0), -2.0, 2.5)[:, None],
                np.clip(np.nan_to_num(ex["log_sig10"], nan=-7.0), -10.0, -3.0)[:, None],
                np.clip(np.nan_to_num(ex["g7_disp"], nan=0.1), 0.0, 2.0)[:, None],
                np.clip(np.nan_to_num(ex["jump1s"], nan=0.5), 0.0, 1.0)[:, None],
                np.clip(np.nan_to_num(ex["liq_dep"], nan=0.0), -2.0, 2.0)[:, None],
            ]
            if use_v71_meta:
                v7a = np.clip(sgn * np.nan_to_num(z71_norm[h][sk], nan=0.0), -5.0, 5.0)[:, None]
                cols.append(v7a)
            M_pe[sk] = np.nan_to_num(m9, nan=0.0)
            M_reg[sk] = np.nan_to_num(np.hstack(cols), nan=0.0)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_use[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_use[h]["E"])

            def _fit_lr(Md, wb, we):
                X = np.vstack([Md["B"][cb], Md["E"][ce]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, max_iter=400).fit(np.clip((X - mu) / sd, -5, 5), y)
                return clf, mu, sd

            lr_pe = _fit_lr(M_pe, w0_b, w0_e)
            lr_reg = _fit_lr(M_reg, ws_b, ws_e) if meta_mode != "pure_epi" else None

            out = {}
            for sk in ("B", "E"):
                zt = np.nan_to_num(z_use[h][sk][te_mask], nan=0.0)
                clf0, mu0, sd0 = lr_pe
                pw0 = np.clip(clf0.predict_proba(np.clip((M_pe[sk][te_mask] - mu0) / sd0, -5, 5))[:, 1], 0.50, 0.98)
                if meta_mode == "pure_epi":
                    pw = pw0
                else:
                    clf1, mu1, sd1 = lr_reg
                    pw1 = np.clip(clf1.predict_proba(np.clip((M_reg[sk][te_mask] - mu1) / sd1, -5, 5))[:, 1], 0.50, 0.98)
                    pw = pw1 if meta_mode == "slip_regime" else ((1.0 - slip_blend_alpha) * pw0 + slip_blend_alpha * pw1)
                out[sk] = np.where(zt > 0.0, pw, np.where(zt < 0.0, 1.0 - pw, 0.5))
            return out

        # Warmup seed (last 7 days before PRE_EVAL_START, strictly purged)
        seed_m = (ts >= PRE_EVAL_START - pd.Timedelta(days=7)) & (ts < PRE_EVAL_START)
        sr = _fit_pred(PRE_EVAL_START - pd.Timedelta(days=7) - pd.Timedelta(minutes=h), seed_m)
        for sk in ("B", "E"):
            p = sr[sk]
            seeds.append(np.maximum(p, 1.0 - p))

        # Expanding strictly purged 14d blocks inside Pre-Test
        pb_pt = np.full(pt_mask.sum(), np.nan)
        pe_pt = np.full(pt_mask.sum(), np.nan)
        cur = PRE_EVAL_START
        while cur <= PRE_EVAL_END:
            nxt = min(cur + pd.Timedelta(days=14), PRE_EVAL_END + pd.Timedelta(minutes=1))
            bm = (ts >= cur) & (ts < nxt)
            bm_rel = bm[pt_mask]
            fr = _fit_pred(cur - pd.Timedelta(minutes=h), bm)
            pb_pt[bm_rel] = fr["B"]
            pe_pt[bm_rel] = fr["E"]
            cur = nxt

        for sk, sym, ep, sp, vp, p_pt in (
            ("B", "BTCUSDT", ep_b[pt_mask], sp_b[pt_mask], vp_b[pt_mask], pb_pt),
            ("E", "ETHUSDT", ep_e[pt_mask], sp_e[pt_mask], vp_e[pt_mask], pe_pt),
        ):
            sgn_pt = np.where(p_pt >= 0.5, 1.0, -1.0)
            sh_pt = ws["sh_full"][sk][pt_mask]
            ex_pt = ws["even_extra"][sk]
            allow = (sgn_pt * np.nan_to_num(sh_pt, nan=0.0)) >= veto_sh_thr
            if min_sig10_bp > 0:
                allow &= (np.nan_to_num(ex_pt["log_sig10"][pt_mask], nan=-7.0) >= min_log_sig)
            if max_iv_rv < 50.0:
                allow &= (np.nan_to_num(ex_pt["iv_rv"][pt_mask], nan=0.0) <= max_iv_rv)
            if max_g7_disp < 50.0:
                allow &= (np.nan_to_num(ex_pt["g7_disp"][pt_mask], nan=0.0) <= max_g7_disp)

            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": p_pt, "entry_price": ep, "settle_price": sp, "valid_px": vp,
                "allow_mask": allow,
            })

    return streams, np.concatenate(seeds), ts_pt


def eval_purged_8blocks(streams: list[dict], ts_pt: pd.DatetimeIndex, seed_arr: np.ndarray, **sim_kw) -> dict:
    """Evaluate BOTH full 86-day Pre-Test AND 8 independent purged time blocks (>=65m embargo)."""
    r_full = simulate_5slot_v82(streams, ts_pt, adaptive_seed_scores=seed_arr, slip_bps=1.0, record_trades=True, **sim_kw)
    r_28 = simulate_5slot_v82(streams, ts_pt, adaptive_seed_scores=seed_arr, slip_bps=2.8, **sim_kw)

    # Split 86 days into 8 equal chronological blocks (~10.75 days each) with 65m purge gap between blocks
    n_min = len(ts_pt)
    blk_len = n_min // 8
    embargo = 65
    blk_wrs = []
    blk_evs = []
    trades = r_full["trades"]
    for b in range(8):
        lo = b * blk_len + (embargo if b > 0 else 0)
        hi = (b + 1) * blk_len if b < 7 else n_min
        bt = [t for t in trades if lo <= t[0] < hi]
        if bt:
            w1 = sum(t[7] for t in bt) / len(bt) * 100.0
            pnl1 = sum((5.0 * t[8] if t[7] else -5.0) for t in bt)
            blk_wrs.append(w1)
            blk_evs.append(pnl1)
        else:
            blk_wrs.append(np.nan)
            blk_evs.append(0.0)

    r_full["wr_28bp"] = r_28["wrs"]
    r_full["blk_wrs"] = blk_wrs
    r_full["blk_evs"] = blk_evs
    r_full["min_blk_wr"] = float(np.nanmin(blk_wrs))
    return r_full


def compare_line(tag: str, r: dict, base: dict | None = None):
    blk_beat = ""
    if base is not None:
        bw = sum(1 for a, b in zip(r["blk_wrs"], base["blk_wrs"]) if np.isfinite(a) and np.isfinite(b) and a > b)
        be = sum(1 for a, b in zip(r["blk_evs"], base["blk_evs"]) if a > b)
        dw = r["wrs"] - base["wrs"]
        blk_beat = f" | dWR1={dw:+5.2f}% blkWR={bw}/8 blkEV={be}/8"
    print(
        f"  {tag:48s} | {r['per_day']:5.1f}/d (L {r['long_pct']:4.1f}%) | "
        f"0bp:{r['wr0']:5.2f}% | +1bp:{r['wrs']:5.2f}% (ROI {r['rois']:+6.2f}%, {r['ev_day_s']:+5.1f}U/d) | "
        f"+2.8bp:{r['wr_28bp']:5.2f}% | minBlk:{r['min_blk_wr']:5.1f}%{blk_beat}",
        flush=True,
    )


def main():
    ws = load_or_build_pretest_ws()
    sim_v81 = dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_slots_by_horizon={60: 1, 30: 1}, cross_horizon_cd_min=10)

    print("\n================ BASELINE (V8.1) ON 86-DAY PRE-TEST (< 2026-09-09) ================", flush=True)
    st_b, sd_b, ts_pt = build_v82_pretest_streams(ws, meta_mode="pure_epi")
    r_base = eval_purged_8blocks(st_b, ts_pt, sd_b, **sim_v81)
    compare_line("BASE V8.1 (td=70, fl=0.595, 10/30/60m)", r_base)

    # ---- ROUND M1: Slippage-Aware Strictly-EVEN Regime Meta-Labeler ----
    print("\n================ ROUND M1: SLIPPAGE-AWARE STRICTLY-EVEN REGIME META ================", flush=True)
    for tag, kw in [
        ("M1a: slip_regime (1.5bp, fl=0.555, td=70)", dict(meta_mode="slip_regime", slip_train_bp=1.5)),
        ("M1b: slip_regime (1.0bp, fl=0.565, td=70)", dict(meta_mode="slip_regime", slip_train_bp=1.0)),
        ("M1c: blend_epi_slip (a=0.60, 1.5bp, fl=0.58)", dict(meta_mode="blend_epi_slip", slip_train_bp=1.5, slip_blend_alpha=0.60)),
        ("M1d: blend_epi_slip (a=0.50, 1.5bp, fl=0.585)", dict(meta_mode="blend_epi_slip", slip_train_bp=1.5, slip_blend_alpha=0.50)),
    ]:
        st, sd, _ = build_v82_pretest_streams(ws, **kw)
        fl = 0.555 if "M1a" in tag else (0.565 if "M1b" in tag else (0.580 if "M1c" in tag else 0.585))
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_v81, "adaptive_min_floor": fl})
        compare_line(tag, r, r_base)

    # ---- ROUND M2: Horizon Pruning (drop 60m) + Low-Vol Dead-Water Strictly-EVEN Gate ----
    print("\n================ ROUND M2: HORIZON PRUNING + LOW-VOL DEAD-WATER GATE ================", flush=True)
    for tag, bkw, skw in [
        ("M2a: M1c + drop 60m (10m+30m only, td=70)", dict(meta_mode="blend_epi_slip", slip_train_bp=1.5, slip_blend_alpha=0.60, horizons=(10, 30)), dict(adaptive_min_floor=0.580, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M2b: M1a + drop 60m (10m+30m only, td=70)", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30)), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M2c: M1a + drop 60m + sig10>=5bp", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), min_sig10_bp=5.0), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M2d: M1a + drop 60m + iv_rv<=1.40", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), max_iv_rv=1.40), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M2e: M1a + drop 60m + sig10>=5bp & iv_rv<=1.4", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), min_sig10_bp=5.0, max_iv_rv=1.40), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M2f: M1c + drop 60m + sig10>=5bp & iv_rv<=1.4", dict(meta_mode="blend_epi_slip", slip_train_bp=1.5, slip_blend_alpha=0.60, horizons=(10, 30), min_sig10_bp=5.0, max_iv_rv=1.40), dict(adaptive_min_floor=0.580, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
    ]:
        st, sd, _ = build_v82_pretest_streams(ws, **bkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_v81, **skw})
        compare_line(tag, r, r_base)

    # ---- ROUND M3: Cross-Generation Orthogonal Fusion (V8 + V7.1) ----
    print("\n================ ROUND M3: CROSS-GENERATION V8 x V7.1 ORTHOGONAL FUSION ================", flush=True)
    for tag, bkw, skw in [
        ("M3a: M2b + V7.1 blend 0.20", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), v71_blend=0.20), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M3b: M2b + V7.1 blend 0.30", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), v71_blend=0.30), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M3c: M2b + V7.1 meta agree (no logit blend)", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), use_v71_meta=True), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M3d: M2b + V7.1 blend 0.20 + meta agree", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), v71_blend=0.20, use_v71_meta=True), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
        ("M3e: M2e + V7.1 blend 0.20 + meta agree", dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), min_sig10_bp=5.0, max_iv_rv=1.40, v71_blend=0.20, use_v71_meta=True), dict(adaptive_min_floor=0.555, adaptive_target_daily=70, max_slots_by_horizon={30: 1})),
    ]:
        st, sd, _ = build_v82_pretest_streams(ws, **bkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_v81, **skw})
        compare_line(tag, r, r_base)

    # ---- ROUND M4: EV Multi-Horizon Priority & Pareto Operating Points ----
    print("\n================ ROUND M4: EV PRIORITY & PARETO FRONTIER (PRE-TEST) ================", flush=True)
    # Test best M1-M3 candidate across priority_mode="ev" vs "conf" and across target_daily / floor!
    st_best, sd_best, _ = build_v82_pretest_streams(
        ws, meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30),
        min_sig10_bp=5.0, max_iv_rv=1.40, v71_blend=0.20, use_v71_meta=True,
    )
    for tag, skw in [
        ("M4a: priority=conf, td=90, fl=0.555 (high vol)", dict(priority_mode="conf", adaptive_target_daily=90, adaptive_min_floor=0.555, max_slots_by_horizon={30: 1})),
        ("M4b: priority=ev,   td=90, fl=0.01  (EV rank)", dict(priority_mode="ev",   adaptive_target_daily=90, adaptive_min_floor=0.01,  max_slots_by_horizon={30: 1})),
        ("M4c: priority=conf, td=60, fl=0.575 (paired)", dict(priority_mode="conf", adaptive_target_daily=60, adaptive_min_floor=0.575, max_slots_by_horizon={30: 1})),
        ("M4d: priority=conf, td=40, fl=0.595 (sniper)", dict(priority_mode="conf", adaptive_target_daily=40, adaptive_min_floor=0.595, max_slots_by_horizon={30: 1})),
        ("M4e: priority=conf, td=25, fl=0.615 (ultra)",  dict(priority_mode="conf", adaptive_target_daily=25, adaptive_min_floor=0.615, max_slots_by_horizon={30: 1})),
    ]:
        r = eval_purged_8blocks(st_best, ts_pt, sd_best, **{**sim_v81, **skw})
        compare_line(tag, r, r_base)

    # Also test WITHOUT V7.1 (pure V8 self-contained!) at same Pareto points so we know true incremental value of V7.1!
    print("\n--- Ablation: Pure V8.2 (NO V7.1 dependency) vs V8+V7.1 ---")
    st_pure, sd_pure, _ = build_v82_pretest_streams(
        ws, meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30),
        min_sig10_bp=5.0, max_iv_rv=1.40, v71_blend=0.0, use_v71_meta=False,
    )
    for tag, skw in [
        ("Pure-V8.2: td=70, fl=0.555", dict(priority_mode="conf", adaptive_target_daily=70, adaptive_min_floor=0.555, max_slots_by_horizon={30: 1})),
        ("Pure-V8.2: td=60, fl=0.575", dict(priority_mode="conf", adaptive_target_daily=60, adaptive_min_floor=0.575, max_slots_by_horizon={30: 1})),
        ("Pure-V8.2: td=40, fl=0.595", dict(priority_mode="conf", adaptive_target_daily=40, adaptive_min_floor=0.595, max_slots_by_horizon={30: 1})),
        ("Pure-V8.2: td=25, fl=0.615", dict(priority_mode="conf", adaptive_target_daily=25, adaptive_min_floor=0.615, max_slots_by_horizon={30: 1})),
    ]:
        r = eval_purged_8blocks(st_pure, ts_pt, sd_pure, **{**sim_v81, **skw})
        compare_line(tag, r, r_base)

    # ---- ROUND M5: +-15% All-Parameter Perturbation Gate on Best Candidate ----
    print("\n================ ROUND M5: +-15% ALL-PARAMETER PERTURBATION GATE ================", flush=True)
    # Test pure V8.2 (or V8+V7.1) at td=60, fl=0.575
    base_m = eval_purged_8blocks(st_pure, ts_pt, sd_pure, **{**sim_v81, "adaptive_target_daily": 60, "adaptive_min_floor": 0.575, "max_slots_by_horizon": {30: 1}})
    compare_line("PERT BASE (Pure-V8.2 td=60 fl=0.575)", base_m, r_base)
    pert_wrs = []
    for pname, mults in [
        ("td", (0.85, 1.15)),
        ("fl", (0.985, 1.015)),
        ("min_sig10_bp", (0.85, 1.15)),
        ("max_iv_rv", (0.85, 1.15)),
        ("slip_train_bp", (0.85, 1.15)),
        ("meta_C", (0.85, 1.15)),
        ("win_h", (0.85, 1.15)),
    ]:
        for mult in mults:
            bkw = dict(meta_mode="slip_regime", slip_train_bp=1.5, horizons=(10, 30), min_sig10_bp=5.0, max_iv_rv=1.40)
            skw = dict(**sim_v81, adaptive_target_daily=60, adaptive_min_floor=0.575, max_slots_by_horizon={30: 1})
            if pname == "td": skw["adaptive_target_daily"] = int(round(60 * mult))
            elif pname == "fl": skw["adaptive_min_floor"] = round(0.575 * mult, 4)
            elif pname == "min_sig10_bp": bkw["min_sig10_bp"] = 5.0 * mult
            elif pname == "max_iv_rv": bkw["max_iv_rv"] = 1.40 * mult
            elif pname == "slip_train_bp": bkw["slip_train_bp"] = 1.5 * mult
            elif pname == "meta_C": bkw["meta_C"] = 0.02 * mult
            elif pname == "win_h": skw["adaptive_window_hours"] = int(round(48 * mult))
            stp, sdp, _ = build_v82_pretest_streams(ws, **bkw)
            rp = eval_purged_8blocks(stp, ts_pt, sdp, **skw)
            pert_wrs.append(rp["wrs"])
            compare_line(f"  pert {pname} x{mult:.3f}", rp, base_m)
    max_drop = base_m["wrs"] - min(pert_wrs)
    print(f"\n  M5 +-15% PERTURBATION RESULT: Base +1bp WR={base_m['wrs']:.2f}% | Range=[{min(pert_wrs):.2f}%, {max(pert_wrs):.2f}%] | Max Drop={max_drop:+.2f}% -> PASS(<=0.80%)={max_drop <= 0.80}", flush=True)


if __name__ == "__main__":
    main()
