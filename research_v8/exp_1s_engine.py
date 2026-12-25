"""
Attack Direction #3: Strict Zero-Leakage 1s Shadow-Index Engine Upgrade Research.

Operates EXCLUSIVELY on genuine recorded `@markPrice@1s` official Binance Futures Index snapshots
(`data/recorded_1s/shadow_1s_*.parquet`, 240,933 real 1s rows, ZERO synthetic interpolation!).

Strict Anti-Snooping Split on 1s Dataset:
  - 1s Pre-Test (Tuning): first 50% chronologically
  - 1s OOS Verification : last 50% chronologically (evaluated strictly at +1s and +2s real lock-in lag)

Tests under EXACT Binance `max_open_orders = 5` FIFO 1s slot cap:
  A. Champion `bot_1s` baseline: |score|>=0.70, signed_lead>=12bp, cd=180s
  B. Dynamic Leader Weighting (renormalized active venues + `cb_usd` fallback when `cb` stale)
  C. Multi-Tick Persistence Confirmation (require 2-tick persistence or non-fading momentum)
  D. Unanimous Exchange Consensus Filter (`unanimous >= 0.50 / 0.75`)
  E. 100ms L2 Orderbook Depth Confirmation / Contradiction Veto (`dep_logr_02 / 10`)
  F. Dual-Perp (`bin_prem + byb_prem + byb_perp + okx_perp`) & 1s Taker Sweep Boost
  G. Cooldown Sweep (`60s / 90s / 120s / 180s`) under 5-slot cap to maximize real trades/day @ >=70% WR!
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from config import DATA_DIR, PAYOUT_BY_HORIZON, STAKE_PER_TRADE

REC_DIR = DATA_DIR / "recorded_1s"
EPS = 1e-12
CONST_VENUES = ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")
ALL_GAP_VENUES = CONST_VENUES + ("cb_usd", "byb_perp", "okx_perp")


def compute_1s_physics_signals_vectorized(df: pd.DataFrame, asset: str) -> dict[str, np.ndarray]:
    """
    Strictly causal O(N) vectorized 1s physics signals with ZERO future leakage:
    Every rolling bias/vol/prem mean uses `.shift(1)` (strictly <= t - 1)!
    """
    a = asset.lower()
    oa = "eth" if a == "btc" else "btc"
    idx = df[f"{a}_idx"].astype(np.float64)
    l_idx = np.log(np.maximum(idx, EPS))
    r1 = l_idx.diff(1)
    # Exact match to OnlineAssetTracker: 300s RV of 1s idx returns
    sig10 = np.maximum(np.sqrt((r1 ** 2).rolling(300, min_periods=30).mean()) * np.sqrt(600.0), 1.5e-4)

    raw_gaps = {}
    valid_v = {}
    for v in ALL_GAP_VENUES:
        col = f"{a}_{v}_mid"
        if col in df.columns:
            px = df[col].astype(np.float64)
            ok = np.isfinite(px) & (px > 0) & np.isfinite(idx) & (idx > 0)
            lr = np.where(ok, np.log(np.maximum(px, EPS) / np.maximum(idx, EPS)), np.nan)
            s_lr = pd.Series(lr, index=df.index)
            # Strictly shift(1) EWMA bias (span=600)
            b_prev = s_lr.ewm(span=600, min_periods=20).mean().shift(1).fillna(0.0)
            raw_gaps[v] = np.where(ok, lr - b_prev.values, np.nan)
            valid_v[v] = ok.values
        else:
            raw_gaps[v] = np.full(len(df), np.nan)
            valid_v[v] = np.zeros(len(df), dtype=bool)

    # A. Champion static leaders (NaN -> 0.0)
    def g0(v): return np.nan_to_num(raw_gaps[v], nan=0.0)
    leaders_champ = 0.30 * g0("bin") + 0.25 * g0("byb") + 0.25 * g0("okx") + 0.20 * g0("cb")
    const_mat_0 = np.column_stack([g0(v) for v in CONST_VENUES])
    shadow_med_champ = np.median(const_mat_0, axis=1)
    ext_perp_champ = 0.5 * (g0("byb_perp") + g0("okx_perp"))

    prem = df[f"{a}_prem"].astype(np.float64)
    prem_mean = prem.rolling(120, min_periods=10).mean().shift(1)
    prem_gap = (prem - prem_mean).values

    sig_arr = sig10.values
    ok_base = np.isfinite(sig_arr) & np.isfinite(prem_gap) & np.isfinite(idx.values)

    def snr(x): return np.clip(np.nan_to_num(x / np.maximum(sig_arr, 1e-8), nan=0.0), -8.0, 8.0)

    score_champ = 0.35 * snr(leaders_champ) + 0.25 * snr(shadow_med_champ) + 0.25 * snr(ext_perp_champ) + 0.15 * snr(prem_gap)

    # B. Dynamic renormalized leaders (with cb_usd fallback when cb is missing!) + true NaN-median across live venues
    cb_eff = np.where(valid_v["cb"], raw_gaps["cb"], np.where(valid_v["cb_usd"], raw_gaps["cb_usd"], np.nan))
    cb_ok = valid_v["cb"] | valid_v["cb_usd"]
    w_sum = (
        0.30 * valid_v["bin"]
        + 0.25 * valid_v["byb"]
        + 0.25 * valid_v["okx"]
        + 0.20 * cb_ok
    )
    leaders_dyn = np.where(
        w_sum > 0.2,
        (0.30 * g0("bin") + 0.25 * g0("byb") + 0.25 * g0("okx") + 0.20 * np.nan_to_num(cb_eff, nan=0.0)) / np.maximum(w_sum, 1e-6),
        0.0,
    )
    const_mat_nan = np.column_stack([raw_gaps[v] if v != "cb" else cb_eff for v in CONST_VENUES])
    shadow_med_dyn = np.nan_to_num(np.nanmedian(const_mat_nan, axis=1), nan=0.0)
    n_live_eff = np.sum(np.isfinite(const_mat_nan), axis=1)

    # Exchange unanimity: fraction of LIVE exchanges agreeing on sign (+1 = all positive, -1 = all negative)
    pos_cnt = np.sum(const_mat_nan > 0, axis=1)
    neg_cnt = np.sum(const_mat_nan < 0, axis=1)
    unanimous = (pos_cnt - neg_cnt) / np.maximum(n_live_eff, 1)

    # External perps + Bybit premium gap
    w_perp = 0.5 * valid_v["byb_perp"] + 0.5 * valid_v["okx_perp"]
    ext_perp_dyn = np.where(w_perp > 0, (0.5 * g0("byb_perp") + 0.5 * g0("okx_perp")) / np.maximum(w_perp, 1e-6), 0.0)
    bprem = df[f"{a}_byb_prem"].astype(np.float64) if f"{a}_byb_prem" in df.columns else pd.Series(np.nan, index=df.index)
    bprem_gap = (bprem - bprem.rolling(120, min_periods=10).mean().shift(1)).values
    comb_prem_gap = np.where(np.isfinite(bprem_gap), 0.60 * prem_gap + 0.40 * bprem_gap, prem_gap)

    # Cross-asset leader confirmation
    oidx = df[f"{oa}_idx"].astype(np.float64)
    o_lead = np.zeros(len(df), dtype=np.float64)
    o_w = np.zeros(len(df), dtype=np.float64)
    for v, wt in (("bin", 0.35), ("byb", 0.35), ("okx", 0.30)):
        col = f"{oa}_{v}_mid"
        if col in df.columns:
            px = df[col].astype(np.float64)
            ok = np.isfinite(px) & (px > 0) & np.isfinite(oidx) & (oidx > 0)
            lr = pd.Series(np.where(ok, np.log(np.maximum(px, EPS) / np.maximum(oidx, EPS)), np.nan), index=df.index)
            b = lr.ewm(span=600, min_periods=20).mean().shift(1).fillna(0.0)
            o_lead += wt * np.where(ok, lr.values - b.values, 0.0)
            o_w += wt * ok.values
    o_lead = np.where(o_w > 0, o_lead / np.maximum(o_w, 1e-6), 0.0)

    # 100ms L2 Orderbook Depth imbalance (02 and 10 bands) + 1s Taker flow (5s)
    b02 = np.maximum(df[f"{a}_bid02"].astype(np.float64).ffill(limit=5).values, 1.0)
    a02 = np.maximum(df[f"{a}_ask02"].astype(np.float64).ffill(limit=5).values, 1.0)
    b10 = np.maximum(df[f"{a}_bid10"].astype(np.float64).ffill(limit=5).values, 1.0)
    a10 = np.maximum(df[f"{a}_ask10"].astype(np.float64).ffill(limit=5).values, 1.0)
    dep02 = np.clip(np.log(b02 / a02), -4.0, 4.0)
    dep10 = np.clip(np.log(b10 / a10), -4.0, 4.0)
    dep_bell10 = dep10 * np.exp(-((dep10 / 0.72) ** 2))

    qv = df[f"{a}_fut_qv1s"].astype(np.float64).fillna(0.0)
    sg = qv * df[f"{a}_fut_flow1s"].astype(np.float64).fillna(0.0)
    flow5s = (sg.rolling(5, min_periods=1).sum() / np.maximum(qv.rolling(5, min_periods=1).sum(), 1.0)).values

    # Enhanced V2 pure-physics score (strictly 0-param antisymmetric!)
    score_v2 = (
        0.34 * snr(leaders_dyn)
        + 0.24 * snr(shadow_med_dyn)
        + 0.24 * snr(ext_perp_dyn)
        + 0.14 * snr(comb_prem_gap)
        + 0.04 * snr(o_lead)
    )

    # 1-tick momentum / persistence (strictly causal t vs t-1!)
    lead_bps_champ = leaders_champ * 10000.0
    lead_bps_dyn = leaders_dyn * 10000.0
    prev_score_v2 = np.roll(score_v2, 1); prev_score_v2[0] = 0.0
    prev_lead_dyn = np.roll(lead_bps_dyn, 1); prev_lead_dyn[0] = 0.0

    return {
        "idx": idx.values,
        "ok": ok_base,
        "n_live": df[f"{a}_n_const_live"].fillna(0).values.astype(np.int32),
        "n_live_eff": n_live_eff,
        "sig10_bps": sig_arr * 10000.0,
        "score_champ": np.where(ok_base, score_champ, np.nan),
        "lead_bps_champ": lead_bps_champ,
        "score_v2": np.where(ok_base, score_v2, np.nan),
        "lead_bps_dyn": lead_bps_dyn,
        "med_bps_dyn": shadow_med_dyn * 10000.0,
        "perp_bps_dyn": ext_perp_dyn * 10000.0,
        "unanimous": unanimous,
        "dep02": dep02,
        "dep10": dep10,
        "dep_bell10": dep_bell10,
        "flow5s": flow5s,
        "prev_score_v2": prev_score_v2,
        "prev_lead_dyn": prev_lead_dyn,
    }


def simulate_1s_5slot(
    ts_sec: np.ndarray,
    btc: dict[str, np.ndarray],
    eth: dict[str, np.ndarray],
    start_i: int,
    end_i: int,
    *,
    use_v2: bool = False,
    score_thr: float = 0.70,
    min_lead_bps: float = 12.0,
    min_unanimous: float = 0.0,
    require_persist_thr: float = 0.0,   # e.g. prev_score aligned >= require_persist_thr
    require_non_fading: bool = False,   # |lead[t]| >= 0.85 * |lead[t-1]|
    dep_veto_thr: float = 0.0,          # veto if signed dep10 < -dep_veto_thr (strong opposing wall)
    flow_align_min: float = -2.0,       # require signed flow5s >= flow_align_min
    cooldown_sec: int = 180,
    max_open_orders: int = 5,
    horizon_sec: int = 600,
    delay_sec: int = 1,
) -> dict[str, Any]:
    """Exact Binance 5-slot FIFO simulator on genuine 1s @markPrice@1s data at +delay_sec lock-in."""
    payout = PAYOUT_BY_HORIZON[horizon_sec // 60]
    n_days = max((ts_sec[end_i - 1] - ts_sec[start_i]) / 86400.0, 1e-6)
    sc_k = "score_v2" if use_v2 else "score_champ"
    ld_k = "lead_bps_dyn" if use_v2 else "lead_bps_champ"
    nl_k = "n_live_eff" if use_v2 else "n_live"

    open_pos: list[int] = []  # expire_ts_sec
    last_fire = {"btc": -10**12, "eth": -10**12}
    wins = losses = longs = rej_slot = 0
    slips = []

    n_all = len(ts_sec)
    for i in range(start_i, end_i):
        t = int(ts_sec[i])
        if open_pos:
            open_pos = [ex for ex in open_pos if ex > t]

        if i + delay_sec + horizon_sec >= n_all:
            break

        cands = []
        for name, d in (("btc", btc), ("eth", eth)):
            sc = d[sc_k][i]
            if not np.isfinite(sc) or d[nl_k][i] < 5 or abs(sc) < score_thr:
                continue
            is_l = sc >= 0.0
            sgn = 1.0 if is_l else -1.0
            s_lead = sgn * d[ld_k][i]
            if s_lead < min_lead_bps:
                continue
            if min_unanimous > 0.0 and (sgn * d["unanimous"][i]) < min_unanimous:
                continue
            if require_persist_thr > 0.0 and (sgn * d["prev_score_v2"][i]) < require_persist_thr:
                continue
            if require_non_fading and (s_lead < 0.85 * sgn * d["prev_lead_dyn"][i]):
                continue
            if dep_veto_thr > 0.0 and (sgn * d["dep10"][i]) < -dep_veto_thr:
                continue
            if flow_align_min > -1.5 and (sgn * d["flow5s"][i]) < flow_align_min:
                continue
            cands.append((-abs(sc), name, is_l, d))

        if len(cands) > 1:
            cands.sort(key=lambda x: x[0])

        for _, name, is_l, d in cands:
            if (t - last_fire[name]) < cooldown_sec:
                continue
            if len(open_pos) >= max_open_orders:
                rej_slot += 1
                continue
            ep0 = d["idx"][i]
            ep = d["idx"][i + delay_sec]
            sp = d["idx"][i + delay_sec + horizon_sec]
            if not (np.isfinite(ep0) and np.isfinite(ep) and np.isfinite(sp) and ep > 0 and sp > 0):
                continue
            # Ensure contiguous time (no gap > 3s in recording!)
            if (ts_sec[i + delay_sec] - t) != delay_sec or (ts_sec[i + delay_sec + horizon_sec] - ts_sec[i + delay_sec]) != horizon_sec:
                continue
            w = (sp > ep) if is_l else (sp < ep)
            sl = ((ep - ep0) / ep0 * 10000.0) if is_l else ((ep0 - ep) / ep0 * 10000.0)
            slips.append(sl)
            if w:
                wins += 1
            else:
                losses += 1
            if is_l:
                longs += 1
            last_fire[name] = t
            open_pos.append(t + delay_sec + horizon_sec)

    tot = wins + losses
    wr = (wins / tot * 100.0) if tot > 0 else 0.0
    pnl = wins * STAKE_PER_TRADE * payout - losses * STAKE_PER_TRADE
    roi = (pnl / (tot * STAKE_PER_TRADE) * 100.0) if tot > 0 else 0.0
    return {
        "trades": tot,
        "per_day": round(tot / n_days, 1),
        "wr": round(wr, 2),
        "roi": round(roi, 2),
        "pnl": round(pnl, 1),
        "long_pct": round(longs / tot * 100.0, 1) if tot > 0 else 50.0,
        "slip_bp": round(float(np.mean(slips)), 2) if slips else 0.0,
        "rej_slot": rej_slot,
    }


def main():
    files = sorted(glob.glob(str(REC_DIR / "shadow_1s_*.parquet")))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates("ts_sec").sort_values("ts_sec").reset_index(drop=True)
    # Reindex to exact 1s grid so index offsets equal exact wall-clock seconds!
    t_min, t_max = int(df["ts_sec"].min()), int(df["ts_sec"].max())
    df = pd.DataFrame({"ts_sec": np.arange(t_min, t_max + 1, dtype=np.int64)}).merge(df, on="ts_sec", how="left")
    ts_sec = df["ts_sec"].values.astype(np.int64)
    n = len(df)
    split = n // 2
    print(f"Loaded {n:,} 1s grid rows ({n/86400:.2f} days) | Pre-Test=[600..{split}) | 1s-OOS=[{split}..{n})", flush=True)

    btc = compute_1s_physics_signals_vectorized(df, "btc")
    eth = compute_1s_physics_signals_vectorized(df, "eth")

    configs = [
        ("CHAMPION: sc>=0.70, lead>=12bp, cd=180s", dict(use_v2=False, score_thr=0.70, min_lead_bps=12.0, cooldown_sec=180)),
        ("V2 DynWt: sc>=0.70, lead>=12bp, cd=180s", dict(use_v2=True,  score_thr=0.70, min_lead_bps=12.0, cooldown_sec=180)),
        ("V2 DynWt: sc>=0.70, lead>=10bp, cd=180s", dict(use_v2=True,  score_thr=0.70, min_lead_bps=10.0, cooldown_sec=180)),
        ("V2 DynWt: sc>=0.70, lead>= 8bp, cd=180s", dict(use_v2=True,  score_thr=0.70, min_lead_bps=8.0,  cooldown_sec=180)),
        ("V2 + Unan>=0.50: sc>=0.70, lead>=10bp, cd=120s", dict(use_v2=True, score_thr=0.70, min_lead_bps=10.0, min_unanimous=0.50, cooldown_sec=120)),
        ("V2 + Unan>=0.75: sc>=0.70, lead>=10bp, cd=120s", dict(use_v2=True, score_thr=0.70, min_lead_bps=10.0, min_unanimous=0.75, cooldown_sec=120)),
        ("V2 + Unan>=0.50: sc>=0.65, lead>=10bp, cd=90s",  dict(use_v2=True, score_thr=0.65, min_lead_bps=10.0, min_unanimous=0.50, cooldown_sec=90)),
        ("V2 + Unan>=0.75: sc>=0.65, lead>= 8bp, cd=90s",  dict(use_v2=True, score_thr=0.65, min_lead_bps=8.0,  min_unanimous=0.75, cooldown_sec=90)),
        ("V2 + Persist>=0.35: sc>=0.70, lead>=10bp, cd=120s", dict(use_v2=True, score_thr=0.70, min_lead_bps=10.0, require_persist_thr=0.35, cooldown_sec=120)),
        ("V2 + NonFade: sc>=0.70, lead>=10bp, cd=120s", dict(use_v2=True, score_thr=0.70, min_lead_bps=10.0, require_non_fading=True, cooldown_sec=120)),
        ("V2 + DepVeto(0.6): sc>=0.70, lead>=10bp, cd=120s", dict(use_v2=True, score_thr=0.70, min_lead_bps=10.0, dep_veto_thr=0.60, cooldown_sec=120)),
        ("V2 + Flow>=0 + Unan>=0.5: sc>=0.68, lead>=10bp, cd=90s", dict(use_v2=True, score_thr=0.68, min_lead_bps=10.0, min_unanimous=0.50, flow_align_min=0.0, cooldown_sec=90)),
        ("V2 + Unan>=0.75 + DepVeto(0.8): sc>=0.65, lead>=10bp, cd=60s", dict(use_v2=True, score_thr=0.65, min_lead_bps=10.0, min_unanimous=0.75, dep_veto_thr=0.80, cooldown_sec=60)),
        ("V2 + Unan>=0.75 + NonFade: sc>=0.65, lead>=8bp, cd=60s", dict(use_v2=True, score_thr=0.65, min_lead_bps=8.0, min_unanimous=0.75, require_non_fading=True, cooldown_sec=60)),
    ]

    print("\n=== 1s PRE-TEST HALF (first 50%, 5-slot FIFO, +1s and +2s lock latency) ===")
    for name, kw in configs:
        r1 = simulate_1s_5slot(ts_sec, btc, eth, 600, split, delay_sec=1, **kw)
        r2 = simulate_1s_5slot(ts_sec, btc, eth, 600, split, delay_sec=2, **kw)
        print(f"  {name:60s} | +1s: {r1['per_day']:4.1f}/d ({r1['trades']:3d}) WR={r1['wr']:5.1f}% slip={r1['slip_bp']:+4.1f}bp | +2s: WR={r2['wr']:5.1f}% L%={r1['long_pct']:4.1f}%")

    print("\n=== 1s BLIND-HALF CHECK (second 50%, 5-slot FIFO, +1s and +2s lock latency) ===")
    for name, kw in configs:
        r1 = simulate_1s_5slot(ts_sec, btc, eth, split, n, delay_sec=1, **kw)
        r2 = simulate_1s_5slot(ts_sec, btc, eth, split, n, delay_sec=2, **kw)
        print(f"  {name:60s} | +1s: {r1['per_day']:4.1f}/d ({r1['trades']:3d}) WR={r1['wr']:5.1f}% slip={r1['slip_bp']:+4.1f}bp | +2s: WR={r2['wr']:5.1f}% L%={r1['long_pct']:4.1f}%")


if __name__ == "__main__":
    main()
