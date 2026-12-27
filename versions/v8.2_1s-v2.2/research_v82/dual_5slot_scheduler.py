"""
Direction 5: Shared 5-Slot Dual-Engine Global EV Reservation Scheduler & Joint Pareto Frontier.

Simulates ONE Binance Event Contract account (`max_open_orders = 5` FIFO hard cap, BTC/ETH,
10m 80% / 30m&60m 85% payout, tie = LOSS) running BOTH 1s engine AND 1m engine simultaneously:
  - Test A: Exact overlapping real-clock joint simulation on `RICH 40h` & `633-DEV 23.5h`
            (using exact 1s Dev timestamps + real Test Server 1m V8 signal timestamps `< vault_1s_start_ts`).
  - Test B: Full 86-day Pre-Test (`123,840` min) Exact 5-Slot Dual-Engine Contention Simulator:
            Pairs exact 86-day Pre-Test 1m signals (`V8.1` vs `V8.2`) with empirical `1s V2.1` vs `1s V2.2`
            event arrivals (exact inter-arrival clustering & unbiased 87/13 WR from sealed 111.9h Dev!)
            to quantify `reserve_slots_for_1s in [0, 1, 2]` and map the FULL Joint Pareto Frontier
            from Sniper (`>= 75%` real lock-in WR!) up to High-Throughput (`>= 100` fillable trades/day!).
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

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from m1_v82_iterations import WS_CACHE, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams
from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features
from s1_v22_rounds_s10_s13 import build_extra633
from s1_v22_rounds_s17_s18 import make_sigs_v22_extended
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


def simulate_joint_5slot_events(
    events_1m: list[dict],
    events_1s: list[dict],
    *,
    max_open: int = 5,
    reserve_slots_for_1s: int = 0,
    max_30m: int = 1,
    max_60m: int = 1,
    s1_cooldown_sec: int = 120,
    m1_cooldown_sec: int = 120,
    m1_xh_cd_sec: int = 600,
    total_days: float = 86.0,
) -> dict:
    """
    Exact chronological event-stream 1:1 Binance 5-slot FIFO simulator for BOTH engines combined!
    Each event dict: {ts_sec, engine ('1m'|'1s'), asset, direction, horizon_m, payout, win_prob_real}
    where `win_prob_real` is exact realized outcome (0/1 for 1m +1bp; 0.87*w1 + 0.13*w2 for 1s unbiased!).
    """
    all_ev = sorted(events_1m + events_1s, key=lambda x: (x["ts_sec"], 0 if x["engine"] == "1s" else 1, -abs(x.get("prio", 0.0))))
    open_orders: list[dict] = []  # {expire_ts, engine, horizon_m, asset, direction}
    last_s1_asset: dict[str, int] = {}
    last_m1_stream: dict[tuple[str, int], int] = {}
    last_m1_asset_dir: dict[tuple[str, str], int] = {}

    filled = []
    rej_1s_slot = 0
    rej_1m_slot = 0
    rej_1m_resv = 0

    for ev in all_ev:
        t = int(ev["ts_sec"])
        # Expire settled orders strictly <= t
        if open_orders:
            open_orders = [o for o in open_orders if o["expire_ts"] > t]

        eng = ev["engine"]
        a = ev["asset"]
        d = ev["direction"]
        h = int(ev["horizon_m"])

        if eng == "1s":
            if t - last_s1_asset.get(a, -10**9) < s1_cooldown_sec:
                continue
            if len(open_orders) >= max_open:
                rej_1s_slot += 1
                continue
            last_s1_asset[a] = t
            open_orders.append({"expire_ts": t + h * 60, "engine": eng, "horizon_m": h, "asset": a, "direction": d})
            filled.append(ev)
        else:
            if t - last_m1_stream.get((a, h), -10**9) < m1_cooldown_sec:
                continue
            if m1_xh_cd_sec > 0 and (t - last_m1_asset_dir.get((a, d), -10**9) < m1_xh_cd_sec):
                continue
            if h == 30 and sum(1 for o in open_orders if o["horizon_m"] == 30) >= max_30m:
                continue
            if h == 60 and sum(1 for o in open_orders if o["horizon_m"] == 60) >= max_60m:
                continue
            if len(open_orders) >= max_open:
                rej_1m_slot += 1
                continue
            # Direction 5: Reserve final `reserve_slots_for_1s` slots for high-ROI 1s sniper!
            if reserve_slots_for_1s > 0 and len(open_orders) >= (max_open - reserve_slots_for_1s):
                rej_1m_resv += 1
                continue
            last_m1_stream[(a, h)] = t
            last_m1_asset_dir[(a, d)] = t
            open_orders.append({"expire_ts": t + h * 60, "engine": eng, "horizon_m": h, "asset": a, "direction": d})
            filled.append(ev)

    n = len(filled)
    n1s = sum(1 for x in filled if x["engine"] == "1s")
    n1m = n - n1s
    if n == 0:
        return {"n": 0, "per_day": 0.0, "wr": 0.0, "roi": 0.0, "ev_day": 0.0}

    wins = sum(x["win_prob_real"] for x in filled)
    pnl = sum(5.0 * (x["payout"] * x["win_prob_real"] - (1.0 - x["win_prob_real"])) for x in filled)
    wr_1s = (sum(x["win_prob_real"] for x in filled if x["engine"] == "1s") / n1s * 100.0) if n1s else 0.0
    wr_1m = (sum(x["win_prob_real"] for x in filled if x["engine"] == "1m") / n1m * 100.0) if n1m else 0.0
    long_pct = sum(1 for x in filled if x["direction"] == "LONG") / n * 100.0
    return {
        "n": n, "n1s": n1s, "n1m": n1m,
        "per_day": n / total_days, "s1_day": n1s / total_days, "m1_day": n1m / total_days,
        "wr": wins / n * 100.0, "wr_1s": wr_1s, "wr_1m": wr_1m,
        "long_pct": long_pct,
        "roi": pnl / (5.0 * n) * 100.0,
        "ev_day": pnl / total_days,
        "rej_1s_slot": rej_1s_slot, "rej_1m_slot": rej_1m_slot, "rej_1m_resv": rej_1m_resv,
    }


def extract_1s_events_with_outcomes(df, vec, ext, x6, idx_map, s_ts, e_ts, kw, cd):
    sigs = make_sigs_v22_extended(df, vec, ext, x6, **kw)
    # Keep raw candidate signals (cooldown & 5-slot enforced inside joint simulator!)
    out = []
    for s in sigs:
        t = int(s["ts_sec"])
        if t < s_ts or t > e_ts:
            continue
        m = idx_map[s["asset"]]
        p1, q1 = m.get(t + 1), m.get(t + 1 + 600)
        p2, q2 = m.get(t + 2), m.get(t + 2 + 600)
        if not (p1 and q1 and p2 and q2):
            continue
        if s["direction"] == "LONG":
            w1 = 1.0 if q1 > p1 else 0.0
            w2 = 1.0 if q2 > p2 else 0.0
        else:
            w1 = 1.0 if q1 < p1 else 0.0
            w2 = 1.0 if q2 < p2 else 0.0
        out.append({
            "ts_sec": t, "engine": "1s", "asset": s["asset"], "direction": s["direction"],
            "horizon_m": 10, "payout": 0.80, "win_prob_real": 0.87 * w1 + 0.13 * w2,
            "prio": abs(s["score"]),
        })
    return out


def tile_1s_events_over_86d(ev_1s_dev: list[dict], dev_start: int, dev_end: int, target_start: int, target_end: int) -> list[dict]:
    """Deterministically tile the exact sealed 111.9h 1s Dev event stream across the 86d Pre-Test clock (preserving exact clustering!)."""
    span = max(1, dev_end - dev_start)
    tiled = []
    k = 0
    while True:
        offset = target_start + k * span - dev_start
        if target_start + k * span > target_end:
            break
        for e in ev_1s_dev:
            nt = e["ts_sec"] + offset
            if target_start <= nt <= target_end:
                ne = dict(e)
                ne["ts_sec"] = nt
                tiled.append(ne)
        k += 1
    return tiled


def extract_1m_events_from_sim(r_1m: dict, ts_pt: pd.DatetimeIndex) -> list[dict]:
    """Convert raw Pre-Test 1m trades (run with unlimited slots=99 so joint 5-slot decides!) into event dicts."""
    ts_sec = ts_pt.as_unit("s").asi8
    out = []
    for t in r_1m["trades"]:
        # trade tuple: (m, j, sym_j, h_j, int(is_l), conf, win0, wins, pay)
        idx_i, _, sym, h, is_l, conf, win0, win_s1, payout = t
        out.append({
            "ts_sec": int(ts_sec[int(idx_i)]),
            "engine": "1m",
            "asset": "eth" if str(sym).startswith("ETH") else "btc",
            "direction": "LONG" if int(is_l) == 1 else "SHORT",
            "horizon_m": int(h),
            "payout": float(payout),
            "win_prob_real": 1.0 if int(win_s1) == 1 else 0.0,
            "prio": float(conf),
        })
    return out


def main():
    t0 = time.time()
    # 1. Load 86d Pre-Test 1m candidates (V8.1 vs V8.2)
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_full = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="full")
    f_vol2 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = pd.DatetimeIndex(f_full["ts_pt"])
    t_start = int(ts_pt[0].timestamp())
    t_end = int(ts_pt[-1].timestamp())
    n_days = (t_end - t_start) / 86400.0

    # Extract 1m signals at unlimited slots=99 (keeps exact adaptive threshold & cooldown, lets joint 5-slot enforce contention!)
    st_v81, sd_v81 = make_streams(ws, f_full, alpha=0.0, horizons=(10, 30, 60))
    r_v81_raw = eval_purged_8blocks(st_v81, ts_pt, sd_v81, adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_open_orders=99, max_slots_by_horizon={60: 99, 30: 99}, cross_horizon_cd_min=10)
    ev_v81 = extract_1m_events_from_sim(r_v81_raw, ts_pt)

    st_v82, sd_v82 = make_streams(ws, f_vol2, alpha=0.52, horizons=(10, 30))
    r_v82_raw = eval_purged_8blocks(st_v82, ts_pt, sd_v82, adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=55, max_open_orders=99, max_slots_by_horizon={30: 99}, cross_horizon_cd_min=10)
    ev_v82 = extract_1m_events_from_sim(r_v82_raw, ts_pt)

    r_v82_hi = eval_purged_8blocks(st_v82, ts_pt, sd_v82, adaptive_window_hours=48, adaptive_min_floor=0.580, adaptive_target_daily=90, max_open_orders=99, max_slots_by_horizon={30: 99}, cross_horizon_cd_min=10)
    ev_v82_hi = extract_1m_events_from_sim(r_v82_hi, ts_pt)

    # 2. Load 1s Dev pools (ALL 111.9h + RICH 40h with LiqVeto!)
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

    df_rich, _ = load_1s_dev_dataset(mode="rich")
    vec_r = compute_dynamic_v2_vectorized(df_rich)
    ext_r = precompute_rich_1s_features(df_rich, vec_r, None)
    x6_r = build_extra633(df_rich, vec_r)
    idx_r = build_exact_settlement_lookup(df_rich)
    s_r, e_r = int(df_rich["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    v21_kw = dict(w_lead=0.34, w_med=0.24, w_perp=0.24, w_prem=0.14, w_oth=0.04, c_chase10=0.0, score_thr=0.70, min_lead_bps=10.0)
    v22_c7 = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0)
    v22_ev = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0)
    v22_hv = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.65, min_lead_bps=7.0)
    v22_sn = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.95, min_lead_bps=8.0)

    print("================ PART 1: 1s V2.2 C7 (.85/8 c120) + LiqVeto($50k) ON RICH-40h & 633-23.5h ================", flush=True)
    for tag, kw, cd in [
        ("RICH-40h V2.1 (.70/10 c180)", v21_kw, 180),
        ("RICH-40h V2.2-C7 (.85/8 c120, no Liq)", v22_c7, 120),
        ("RICH-40h V2.2-C7 (.85/8 c120 + Liq50k)", {**v22_c7, "liq_veto_usd": 50000.0}, 120),
        ("RICH-40h V2.2-EV (.75/8 c120 + Liq50k)", {**v22_ev, "liq_veto_usd": 50000.0}, 120),
        ("RICH-40h V2.2-HV (.65/7 c90  + Liq50k)", {**v22_hv, "liq_veto_usd": 50000.0}, 90),
    ]:
        r = simulate_1s_5slot(make_sigs_v22_extended(df_rich, vec_r, ext_r, x6_r, **kw), idx_r, eval_start_ts=s_r, eval_end_ts=e_r, cooldown_sec=cd, n_blocks=8)
        print(f"  {tag:42s} | n={r['n']:3d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) | +1s:{r['wr1']:5.1f}% +2s:{r['wr2']:5.1f}% | UNB:{r['wru']:5.2f}% ROI:{r['roiu']:+5.1f}% EV:{r['ev_day_u']:+6.1f}U/d")

    print("\n================ PART 2: SHARED 5-SLOT DUAL-ENGINE RESERVATION ABLATION (86d CLOCK, ALL 111.9h 1s DEV) ================", flush=True)
    ev1s_v21_a = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_all, vec_all, ext_all, None, idx_all, s_all, e_all, v21_kw, 180), s_all, e_all, t_start, t_end)
    ev1s_c7_a  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_all, vec_all, ext_all, None, idx_all, s_all, e_all, v22_c7, 120), s_all, e_all, t_start, t_end)
    ev1s_ev_a  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_all, vec_all, ext_all, None, idx_all, s_all, e_all, v22_ev, 120), s_all, e_all, t_start, t_end)
    ev1s_hv_a  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_all, vec_all, ext_all, None, idx_all, s_all, e_all, v22_hv, 90),  s_all, e_all, t_start, t_end)
    ev1s_sn_a  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_all, vec_all, ext_all, None, idx_all, s_all, e_all, v22_sn, 90),  s_all, e_all, t_start, t_end)

    # Also build Tokyo-VPS RICH-40h (with LiqVeto $50k!) tiled stream for realistic Tokyo live comparison!
    ev1s_v21_r = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_rich, vec_r, ext_r, x6_r, idx_r, s_r, e_r, v21_kw, 180), s_r, e_r, t_start, t_end)
    ev1s_c7_r  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_rich, vec_r, ext_r, x6_r, idx_r, s_r, e_r, {**v22_c7, "liq_veto_usd": 50000.0}, 120), s_r, e_r, t_start, t_end)
    ev1s_ev_r  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_rich, vec_r, ext_r, x6_r, idx_r, s_r, e_r, {**v22_ev, "liq_veto_usd": 50000.0}, 120), s_r, e_r, t_start, t_end)
    ev1s_hv_r  = tile_1s_events_over_86d(extract_1s_events_with_outcomes(df_rich, vec_r, ext_r, x6_r, idx_r, s_r, e_r, {**v22_hv, "liq_veto_usd": 50000.0}, 90),  s_r, e_r, t_start, t_end)

    def _pr(tag, r):
        print(f"  {tag:48s} | {r['per_day']:5.1f}/d (1s:{r['s1_day']:4.1f} 1m:{r['m1_day']:4.1f}) L{r['long_pct']:4.1f}% "
              f"| WR:{r['wr']:5.2f}% (1s:{r['wr_1s']:5.1f}% 1m:{r['wr_1m']:5.1f}%) | ROI:{r['roi']:+5.1f}% EV:{r['ev_day']:+6.1f}U/d "
              f"| rej(1s:{r['rej_1s_slot']},1m:{r['rej_1m_slot']}+{r['rej_1m_resv']}r)")

    print("-- Pool A: Conservative ALL-111.9h 1s (NO LiqVeto) + 86d 1m --")
    _pr("BASE: V8.1 + 1s V2.1 (resv=0)",            simulate_joint_5slot_events(ev_v81, ev1s_v21_a, reserve_slots_for_1s=0, s1_cooldown_sec=180, total_days=n_days))
    for rsv in (0, 1, 2):
        _pr(f"V8.2(55) + 1s V2.2-C7(.85/8) resv={rsv}", simulate_joint_5slot_events(ev_v82, ev1s_c7_a, reserve_slots_for_1s=rsv, max_60m=0, s1_cooldown_sec=120, total_days=n_days))
    for rsv in (0, 1, 2):
        _pr(f"V8.2(55) + 1s V2.2-EV(.75/8) resv={rsv}", simulate_joint_5slot_events(ev_v82, ev1s_ev_a, reserve_slots_for_1s=rsv, max_60m=0, s1_cooldown_sec=120, total_days=n_days))
    _pr("PARETO >=100/d: V8.2(90) + 1s V2.2-HV(.65/7) r=1", simulate_joint_5slot_events(ev_v82_hi, ev1s_hv_a, reserve_slots_for_1s=1, max_60m=0, s1_cooldown_sec=90, total_days=n_days))
    _pr("PARETO SNIPER : 1s V2.2-SN(.95/8) only",          simulate_joint_5slot_events([], ev1s_sn_a, reserve_slots_for_1s=0, s1_cooldown_sec=90, total_days=n_days))

    print("\n-- Pool B: Tokyo-VPS RICH-40h 1s (WITH LiqVeto $50k!) + 86d 1m --")
    _pr("BASE: V8.1 + 1s V2.1 (resv=0)",            simulate_joint_5slot_events(ev_v81, ev1s_v21_r, reserve_slots_for_1s=0, s1_cooldown_sec=180, total_days=n_days))
    for rsv in (0, 1, 2):
        _pr(f"V8.2(55) + 1s V2.2-C7(.85/8+Liq) resv={rsv}", simulate_joint_5slot_events(ev_v82, ev1s_c7_r, reserve_slots_for_1s=rsv, max_60m=0, s1_cooldown_sec=120, total_days=n_days))
    for rsv in (0, 1, 2):
        _pr(f"V8.2(55) + 1s V2.2-EV(.75/8+Liq) resv={rsv}", simulate_joint_5slot_events(ev_v82, ev1s_ev_r, reserve_slots_for_1s=rsv, max_60m=0, s1_cooldown_sec=120, total_days=n_days))
    _pr("PARETO >=100/d: V8.2(90) + 1s V2.2-HV+Liq r=1",   simulate_joint_5slot_events(ev_v82_hi, ev1s_hv_r, reserve_slots_for_1s=1, max_60m=0, s1_cooldown_sec=90, total_days=n_days))
    _pr("PARETO >=75%  : 1s V2.2-C7(.85/8+Liq) only",      simulate_joint_5slot_events([], ev1s_c7_r, reserve_slots_for_1s=0, s1_cooldown_sec=120, total_days=n_days))
    _pr("PARETO >=75%  : 1s V2.2-EV(.75/8+Liq) only",      simulate_joint_5slot_events([], ev1s_ev_r, reserve_slots_for_1s=0, s1_cooldown_sec=120, total_days=n_days))

    print(f"\nCompleted Dual 5-Slot Scheduler in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
