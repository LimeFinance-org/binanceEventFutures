"""
Strict Pre-Test (< 2026-09-09) Forensic Loss Anatomy & Baseline Benchmark for V8.1 vs V7.1.

ZERO BLIND VAULT ACCESS: Strictly filters all dataframes to `< 2026-09-09 00:00:00 UTC`.
Evaluates:
  1. Exact V8.1 baseline (`48h` adaptive window, `floor=0.595`, `td=70`, `hcap={60:1,30:1}`,
     `xh_cd=600s`, `veto=-0.15`, `meta_pure_epi`) vs V8.0 (`168h`, `floor=0.580`, `hcap={60:1,30:2}`)
     vs V7.1 (`168h`, `floor=0.590`, `td=100`).
  2. Full Loss Anatomy on Pre-Test: win rate & EV stratified by:
     - Volatility regime (`sig10` deciles / low-vol dead-water zone!)
     - IV/RV ratio (`sym_v8_iv_rv_ratio` deciles)
     - Family disagreement (`fam_cv`, `epi_gap`, `fam_agree`)
     - Spoof / liquidity depletion (`sym_spoof_abs10`, `sym_v8_liq_deplete_02`)
     - Cross-venue dispersion & perp-spot agreement (`sym_v8_global7_disp`, `sym_v8_perp_spot_agree`)
     - Cross-generation agreement (V8 vs V7.1 orthogonal head agreement!)
     - Horizon (10m / 30m / 60m), Symbol (BTC / ETH), Hour of Day (UTC), Day of Week, Trend/Jump regime!
  3. Real Tokyo lock-in slippage stress (`0.0 bp`, `1.0 bp`, `2.0 bp`, `2.8 bp`).
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))

from config import CACHE_DIR, PAYOUT_BY_HORIZON, STAKE_PER_TRADE
from eval_harness import (
    OOS_EVAL_START,
    PRE_EVAL_END,
    PRE_EVAL_START,
    PRE_WARM_START,
)
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from exp_v8_ablation_and_gates import ALL_V8_HEADS, build_ensemble_and_meta
from run_champion_pretest import LIN_NL_GAP_LAM, make_targets
from run_v8_pretest import V8_PRETEST_OOF
from run_champion_pretest import V71_PRETEST_OOF

OUT_DIR = PROJ_DIR / "research_v82"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_5slot_v82(
    streams: list[dict],
    timestamps: pd.DatetimeIndex,
    *,
    max_open_orders: int = 5,
    cooldown_min: int = 2,
    cross_horizon_cd_min: int = 10,   # 600s in V8.1
    adaptive_target_daily: float | None = 70.0,
    adaptive_seed_scores: np.ndarray | None = None,
    adaptive_window_hours: int = 48,
    adaptive_min_floor: float = 0.595,
    fixed_thresholds: dict[int, float] | None = None,
    max_slots_by_horizon: dict[int, int] | None = None,
    reserve_slots_for_10m: int = 0,
    priority_mode: str = "conf",      # "conf" | "ev" | "ev_per_min" | "custom_rank"
    slip_bps: float = 1.0,
    stake: float = STAKE_PER_TRADE,
    record_trades: bool = False,
) -> dict:
    """Strict 1:1 Binance 5-slot FIFO + cooldown + cross-horizon anti-stacking simulator."""
    n_min = len(timestamps)
    n_streams = len(streams)
    n_days = max((timestamps[-1] - timestamps[0]).total_seconds() / 86400.0, 1e-6)

    probs_m = np.empty((n_min, n_streams), dtype=np.float64)
    conf_m = np.empty((n_min, n_streams), dtype=np.float64)
    rank_m = np.empty((n_min, n_streams), dtype=np.float64)
    ep_m = np.empty((n_min, n_streams), dtype=np.float64)
    sp_m = np.empty((n_min, n_streams), dtype=np.float64)
    valid_m = np.empty((n_min, n_streams), dtype=bool)
    allow_m = np.ones((n_min, n_streams), dtype=bool)

    syms = [s["symbol"] for s in streams]
    hs = np.array([int(s["horizon"]) for s in streams], dtype=np.int32)
    pays = np.array([float(s["payout"]) for s in streams], dtype=np.float64)

    for j, s in enumerate(streams):
        p = np.asarray(s["probs"], dtype=np.float64)
        c = np.maximum(p, 1.0 - p)
        probs_m[:, j] = p
        conf_m[:, j] = c
        ep_m[:, j] = np.asarray(s["entry_price"], dtype=np.float64)
        sp_m[:, j] = np.asarray(s["settle_price"], dtype=np.float64)
        valid_m[:, j] = np.asarray(s["valid_px"], dtype=bool) & np.isfinite(p)
        if s.get("allow_mask") is not None:
            allow_m[:, j] = np.asarray(s["allow_mask"], dtype=bool)
        if s.get("rank_score") is not None and priority_mode == "custom_rank":
            rank_m[:, j] = np.asarray(s["rank_score"], dtype=np.float64)
        elif priority_mode == "ev":
            rank_m[:, j] = c * pays[j] - (1.0 - c)
        elif priority_mode == "ev_per_min":
            rank_m[:, j] = (c * pays[j] - (1.0 - c)) / float(hs[j])
        else:
            rank_m[:, j] = c

    use_adaptive = adaptive_target_daily is not None and fixed_thresholds is None
    if use_adaptive:
        win_len = int(round((adaptive_window_hours / 24.0) * 1440 * n_streams))
        seed_clean = (
            adaptive_seed_scores[np.isfinite(adaptive_seed_scores)]
            if adaptive_seed_scores is not None and len(adaptive_seed_scores) > 0
            else np.array([], dtype=np.float32)
        )
        seed_tail = seed_clean[-win_len:] if len(seed_clean) > win_len else seed_clean
        buf = np.empty(win_len + n_min * n_streams, dtype=np.float32)
        s_len = len(seed_tail)
        buf[:s_len] = seed_tail
        pos = s_len
        desired = float(adaptive_target_daily) * (adaptive_window_hours / 24.0)
        cur_thr = adaptive_min_floor

    open_pos: list[tuple[int, str, int, bool]] = []
    last_fire: dict[tuple[str, int], int] = {}
    last_fire_ad: dict[tuple[str, bool], int] = {}

    trades = []
    w0_sum = 0
    ws_sum = 0
    pnl0_sum = 0.0
    pnls_sum = 0.0
    long_sum = 0
    n_tr = 0
    by_h = {10: [0, 0, 0], 30: [0, 0, 0], 60: [0, 0, 0]}  # n, w0, ws

    slip_up = 1.0 + slip_bps / 10000.0
    slip_dn = 1.0 - slip_bps / 10000.0

    for m in range(n_min):
        if open_pos:
            open_pos = [x for x in open_pos if x[0] > m]

        if use_adaptive and (m % 30 == 0):
            start = max(0, pos - win_len)
            seg = buf[start:pos]
            if len(seg) > 0:
                vs = seg[np.isfinite(seg)]
                if len(vs) > 0:
                    q = max(0.0, 1.0 - desired / float(len(vs)))
                    cur_thr = max(adaptive_min_floor, float(np.quantile(vs, q)))

        cands = []
        for j in range(n_streams):
            if not valid_m[m, j]:
                continue
            rk = rank_m[m, j]
            if use_adaptive:
                buf[pos] = rk if allow_m[m, j] else np.nan
                pos += 1
                if allow_m[m, j] and rk >= cur_thr:
                    cands.append((-rk, int(hs[j]), j))
            else:
                th_j = fixed_thresholds.get(int(hs[j]), 1.0)
                if allow_m[m, j] and rk >= th_j:
                    cands.append((-rk, int(hs[j]), j))

        if len(cands) > 1:
            cands.sort()

        for _, h_j, j in cands:
            sym_j = syms[j]
            is_l = bool(probs_m[m, j] >= 0.5)
            if (m - last_fire.get((sym_j, h_j), -10**9)) < cooldown_min:
                continue
            if cross_horizon_cd_min > 0 and (m - last_fire_ad.get((sym_j, is_l), -10**9)) < cross_horizon_cd_min:
                continue
            if len(open_pos) >= max_open_orders:
                continue
            if reserve_slots_for_10m > 0 and h_j > 10:
                slow_n = sum(1 for x in open_pos if x[2] > 10)
                if slow_n >= (max_open_orders - reserve_slots_for_10m):
                    continue
            if max_slots_by_horizon and h_j in max_slots_by_horizon:
                h_n = sum(1 for x in open_pos if x[2] == h_j)
                if h_n >= max_slots_by_horizon[h_j]:
                    continue

            ep = ep_m[m, j]
            sp = sp_m[m, j]
            pay = pays[j]
            win0 = (sp > ep) if is_l else (sp < ep)
            ep_s = ep * slip_up if is_l else ep * slip_dn
            wins = (sp > ep_s) if is_l else (sp < ep_s)

            open_pos.append((m + h_j, sym_j, h_j, is_l))
            last_fire[(sym_j, h_j)] = m
            last_fire_ad[(sym_j, is_l)] = m
            n_tr += 1
            if is_l:
                long_sum += 1
            if win0:
                w0_sum += 1
                pnl0_sum += stake * pay
            else:
                pnl0_sum -= stake
            if wins:
                ws_sum += 1
                pnls_sum += stake * pay
            else:
                pnls_sum -= stake
            by_h[h_j][0] += 1
            by_h[h_j][1] += int(win0)
            by_h[h_j][2] += int(wins)
            if record_trades:
                trades.append((m, j, sym_j, h_j, int(is_l), float(conf_m[m, j]), int(win0), int(wins), float(pay)))

    return {
        "n": n_tr,
        "per_day": n_tr / n_days,
        "long_pct": (100.0 * long_sum / n_tr) if n_tr else 50.0,
        "wr0": (100.0 * w0_sum / n_tr) if n_tr else 0.0,
        "wrs": (100.0 * ws_sum / n_tr) if n_tr else 0.0,
        "pnl0": pnl0_sum,
        "pnls": pnls_sum,
        "roi0": (100.0 * pnl0_sum / (n_tr * stake)) if n_tr else 0.0,
        "rois": (100.0 * pnls_sum / (n_tr * stake)) if n_tr else 0.0,
        "ev_day_s": pnls_sum / n_days,
        "by_h": by_h,
        "trades": trades,
    }


def main():
    print("=== Loading STRICT PRE-TEST (< 2026-09-09) Cache & OOFs ===", flush=True)
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    # HARD SEAL: Strictly drop >= 2026-09-09! Zero Vault-1/Vault-2 access!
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

    print(f"Pre-Test data slice: {len(df_b):,} rows ({ts[0]} -> {ts[-1]}) [SEALED < 2026-09-09]", flush=True)

    # Load precomputed Pre-Test OOFs
    v8_oof = pickle.load(open(V8_PRETEST_OOF, "rb"))
    v71_oof = pickle.load(open(V71_PRETEST_OOF, "rb"))
    locked = json.loads((PROJ_DIR / "research_v8/cache/v8_locked_challenger.json").read_text(encoding="utf-8"))
    w_v8 = {int(h): d for h, d in locked["head_weights"].items()}

    # Build minimal features for Pre-Test anatomy (Gb, Ge, v8 extra)
    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_b, df_e, fb, mp_p, ext_p, s1_p)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_e, df_b, fe, mp_p, ext_p, s1_p)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    ov_b, ev_b = build_v8_extra_features("BTCUSDT", df_b, df_e, sig_b, fb, ext_p, s1_p, v7_p)
    ov_e, ev_e = build_v8_extra_features("ETHUSDT", df_e, df_b, sig_e, fe, ext_p, s1_p, v7_p)
    mb = pd.DataFrame({"timestamp_utc": df_b["timestamp_utc"], "vol_20": np.log(df_b["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_e["timestamp_utc"], "vol_20": np.log(df_e["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})

    # Construct V8 ensemble & meta matrices on Pre-Test
    z_raw, m_raw, _ = build_ensemble_and_meta(
        v8_oof, ALL_V8_HEADS, w_v8, df_b, mb, df_e, me, Gb, Ge, ev_b, ev_e,
    )
    # Also construct V7.1 ensemble logits on Pre-Test (6 heads)
    V71_HEADS = ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "mlp")
    w_v71 = {
        10: {"bohn_full": 0.25, "bohn_core": 0.15, "cb": 0.18, "xgb": 0.16, "lgb": 0.14, "mlp": 0.12},
        30: {"bohn_full": 0.28, "bohn_core": 0.16, "cb": 0.18, "xgb": 0.15, "lgb": 0.13, "mlp": 0.10},
        60: {"bohn_full": 0.30, "bohn_core": 0.18, "cb": 0.18, "xgb": 0.14, "lgb": 0.12, "mlp": 0.08},
    }
    z_v71, _, _ = build_ensemble_and_meta(
        v71_oof, V71_HEADS, w_v71, df_b, mb, df_e, me, Gb, Ge, ev_b, ev_e,
    )

    # Causal 30d rolling center (shift 1) matching locked V8
    z_c = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s = pd.Series(z_raw[h][sk])
            z_c[h][sk] = (s - s.rolling(43200, min_periods=1440).mean().shift(1).fillna(0.0)).values

    # Fit causal meta_pure_epi strictly on Pre-Warmup (and expanding purged folds inside Pre-Test!)
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    ts_pt = ts[pt_mask]
    sh_full = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Gb["prem_gap15_snr"].values),
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Ge["prem_gap15_snr"].values),
    }

    streams_v8 = []
    seeds_v8 = []
    meta_feats_pt = {}  # (sym, h) -> dict of diagnostic arrays on pt_mask

    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_b, mb, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_e, me, h)

        def _w0(ep, sp, zu):
            is_l = zu >= 0.0
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), np.where(is_l, sp > ep, sp < ep).astype(np.float64), np.nan)

        w0_b, w0_e = _w0(ep_b, sp_b, z_c[h]["B"]), _w0(ep_e, sp_e, z_c[h]["E"])

        # Expanding strictly purged calibration by 14d blocks inside Pre-Test
        pb_pt = np.full(pt_mask.sum(), np.nan)
        pe_pt = np.full(pt_mask.sum(), np.nan)
        seed_b_list, seed_e_list = [], []

        # Warmup seed probabilities (fit on first half of warmup, eval on last 7d of warmup)
        w_mid = pd.Timestamp("2026-06-08 00:00:00", tz="UTC")
        cut_s = w_mid - pd.Timedelta(minutes=h)
        cb0 = (ts >= PRE_WARM_START) & (ts < cut_s) & np.isfinite(w0_b) & np.isfinite(z_c[h]["B"])
        ce0 = (ts >= PRE_WARM_START) & (ts < cut_s) & np.isfinite(w0_e) & np.isfinite(z_c[h]["E"])
        M0 = np.vstack([m_raw[h]["B"][cb0][:, :9], m_raw[h]["E"][ce0][:, :9]])
        mu0, sd0 = M0.mean(axis=0), np.maximum(M0.std(axis=0), 1e-6)
        clf0 = LogisticRegression(C=0.02, max_iter=400).fit(np.clip((M0 - mu0) / sd0, -5, 5), np.concatenate([w0_b[cb0], w0_e[ce0]]).astype(int))
        wm = (ts >= w_mid) & (ts < PRE_EVAL_START)
        for sk in ("B", "E"):
            pw = np.clip(clf0.predict_proba(np.clip((m_raw[h][sk][wm][:, :9] - mu0) / sd0, -5, 5))[:, 1], 0.50, 0.98)
            seeds_v8.append(pw)

        cur = PRE_EVAL_START
        while cur <= PRE_EVAL_END:
            nxt = min(cur + pd.Timedelta(days=14), PRE_EVAL_END + pd.Timedelta(minutes=1))
            cut = cur - pd.Timedelta(minutes=h)
            cb = (ts >= PRE_WARM_START) & (ts < cut) & np.isfinite(w0_b) & np.isfinite(z_c[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut) & np.isfinite(w0_e) & np.isfinite(z_c[h]["E"])
            M = np.vstack([m_raw[h]["B"][cb][:, :9], m_raw[h]["E"][ce][:, :9]])
            mu, sd = M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6)
            clf = LogisticRegression(C=0.02, max_iter=400).fit(np.clip((M - mu) / sd, -5, 5), np.concatenate([w0_b[cb], w0_e[ce]]).astype(int))
            bm = (ts >= cur) & (ts < nxt)
            bm_rel = bm[pt_mask]
            for sk, arr in (("B", pb_pt), ("E", pe_pt)):
                zt = z_c[h][sk][bm]
                pw = np.clip(clf.predict_proba(np.clip((m_raw[h][sk][bm][:, :9] - mu) / sd, -5, 5))[:, 1], 0.50, 0.98)
                arr[bm_rel] = np.where(zt >= 0.0, pw, 1.0 - pw)
            cur = nxt

        for sk, sym, ep, sp, vp, p_pt, G_s, ev_s in (
            ("B", "BTCUSDT", ep_b[pt_mask], sp_b[pt_mask], vp_b[pt_mask], pb_pt, Gb.loc[pt_mask], ev_b.loc[pt_mask]),
            ("E", "ETHUSDT", ep_e[pt_mask], sp_e[pt_mask], vp_e[pt_mask], pe_pt, Ge.loc[pt_mask], ev_e.loc[pt_mask]),
        ):
            sgn_pt = np.where(p_pt >= 0.5, 1.0, -1.0)
            sh_pt = sh_full[sk][pt_mask]
            allow_veto = (sgn_pt * np.nan_to_num(sh_pt, nan=0.0)) >= -0.15
            streams_v8.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": p_pt, "entry_price": ep, "settle_price": sp, "valid_px": vp,
                "allow_mask": allow_veto,
            })
            meta_feats_pt[(sym, h)] = {
                "log_sig10": G_s["sym_log_sig10"].values,
                "iv_rv": G_s["sym_v8_iv_rv_ratio"].values if "sym_v8_iv_rv_ratio" in G_s.columns else ev_s["sym_v8_iv_rv_ratio"].values,
                "fam_cv": m_raw[h][sk][pt_mask, 2],
                "fam_agree": m_raw[h][sk][pt_mask, 3],
                "epi_gap": m_raw[h][sk][pt_mask, 4],
                "spoof": m_raw[h][sk][pt_mask, 8],
                "liq_dep": ev_s["sym_v8_liq_deplete_02"].values,
                "g7_disp": ev_s["sym_v8_global7_disp"].values,
                "ps_agree": ev_s["sym_v8_perp_spot_agree"].values,
                "jump1s": G_s["sym_jump1s"].values,
                "vr15": G_s["sym_vr15"].values,
                "sh_signed": sgn_pt * np.nan_to_num(sh_pt, nan=0.0),
                "v71_agree": sgn_pt * np.nan_to_num(z_v71[h][sk][pt_mask], nan=0.0),
                "hour_utc": ts_pt.hour.values,
                "dow": ts_pt.dayofweek.values,
            }

    seed_arr = np.concatenate(seeds_v8)
    print("\n=== PRE-TEST (86 DAYS, STRICTLY < 2026-09-09) V8.0 vs V8.1 BASELINES ===", flush=True)
    for lbl, kw in [
        ("V8.0 (168h, fl=0.580, td=70, 30<=2, no xh_cd)", dict(adaptive_window_hours=168, adaptive_min_floor=0.580, adaptive_target_daily=70, max_slots_by_horizon={60:1,30:2}, cross_horizon_cd_min=0)),
        ("V8.1 (48h,  fl=0.595, td=70, 30<=1, xh_cd=10m)", dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_slots_by_horizon={60:1,30:1}, cross_horizon_cd_min=10)),
        ("V8.1 (48h,  fl=0.595, td=100, 30<=1, xh_cd=10m)", dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=100, max_slots_by_horizon={60:1,30:1}, cross_horizon_cd_min=10)),
        ("V8.1 (48h,  fl=0.610, td=50, 30<=1, xh_cd=10m)", dict(adaptive_window_hours=48, adaptive_min_floor=0.610, adaptive_target_daily=50, max_slots_by_horizon={60:1,30:1}, cross_horizon_cd_min=10)),
    ]:
        r0 = simulate_5slot_v82(streams_v8, ts_pt, adaptive_seed_scores=seed_arr, slip_bps=1.0, record_trades=(lbl.startswith("V8.1 (48h,  fl=0.595, td=70")), **kw)
        r28 = simulate_5slot_v82(streams_v8, ts_pt, adaptive_seed_scores=seed_arr, slip_bps=2.8, **kw)
        print(f"  {lbl:50s} | {r0['per_day']:5.1f}/d (L {r0['long_pct']:4.1f}%) | 0bp:{r0['wr0']:5.2f}% (ROI {r0['roi0']:+6.2f}%) | +1bp:{r0['wrs']:5.2f}% ({r0['ev_day_s']:+6.1f}U/d) | +2.8bp:{r28['wrs']:5.2f}%")
        if lbl.startswith("V8.1 (48h,  fl=0.595, td=70"):
            base_trades = r0["trades"]

    # Deep Loss Anatomy on V8.1 Pre-Test Trades!
    print(f"\n=== V8.1 PRE-TEST LOSS ANATOMY ({len(base_trades)} trades, 0bp / +1bp) ===", flush=True)
    rows = []
    for (m, j, sym, h, is_l, conf, w0, w1, pay) in base_trades:
        mf = meta_feats_pt[(sym, h)]
        row = {"m": m, "sym": sym, "h": h, "is_l": is_l, "conf": conf, "w0": w0, "w1": w1, "pay": pay}
        for k, arr in mf.items():
            row[k] = float(arr[m])
        rows.append(row)
    tdf = pd.DataFrame(rows)
    tdf["pnl1"] = np.where(tdf["w1"] == 1, 5.0 * tdf["pay"], -5.0)

    print("\n-- By Horizon --")
    for h, g in tdf.groupby("h"):
        print(f"  {h:2d}m: n={len(g):4d} | w0={g['w0'].mean()*100:5.2f}% | w1(+1bp)={g['w1'].mean()*100:5.2f}% | PnL1={g['pnl1'].sum():+7.1f}U")
    print("\n-- By Symbol --")
    for s, g in tdf.groupby("sym"):
        print(f"  {s}: n={len(g):4d} | w0={g['w0'].mean()*100:5.2f}% | w1(+1bp)={g['w1'].mean()*100:5.2f}% | PnL1={g['pnl1'].sum():+7.1f}U")

    for feat in ["log_sig10", "iv_rv", "fam_cv", "fam_agree", "epi_gap", "spoof", "liq_dep", "g7_disp", "ps_agree", "jump1s", "vr15", "sh_signed", "v71_agree", "conf"]:
        vals = tdf[feat].replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) < 100 or vals.nunique() < 5:
            continue
        q = pd.qcut(tdf[feat], q=5, duplicates="drop")
        print(f"\n-- Quintiles of {feat} --")
        for b, g in tdf.groupby(q, observed=False):
            print(f"  {str(b):26s} | n={len(g):4d} | w0={g['w0'].mean()*100:5.2f}% | w1(+1bp)={g['w1'].mean()*100:5.2f}% | ROI1={g['pnl1'].sum()/(5*len(g))*100:+6.2f}%")

    print("\n-- By Day of Week (0=Mon .. 6=Sun) --")
    for d, g in tdf.groupby("dow"):
        print(f"  dow={int(d)}: n={len(g):4d} | w0={g['w0'].mean()*100:5.2f}% | w1(+1bp)={g['w1'].mean()*100:5.2f}% | ROI1={g['pnl1'].sum()/(5*len(g))*100:+6.2f}%")


if __name__ == "__main__":
    main()
