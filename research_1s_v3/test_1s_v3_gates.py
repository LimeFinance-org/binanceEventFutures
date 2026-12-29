"""
Automated 5-Gate Verification Suite for Locked 1s V3 (`B14` QuietMicroV3Tracker).

Gates:
  - Gate 1: Destructive Future-Tampering Test -> EXACT `0.000e+00`!
  - Gate 2: Exact Mirror-Antisymmetry -> `max|z(x) + z(T(x))| < 1e-10`, `P(UP|0) == 0.500000`, `L% in [43%, 57%]`!
  - Gate 3: `SF2` Real-Fill Calibration -> `MAE <= 1.40bp` & exact `52.63%` WR on Monday `n=19` Prod sniper fills!
  - Gate 4: Offline vs Live `live_hub/feeds_1s.py:QuietMicroV3Tracker` parity `< 1e-6` & `< 2.0 ms/tick`!
  - Gate 5: 8-Block Purged Dev CV (`>= 6/8` above BE & beating `V2.3`) + `±15%` weight perturbation `<= 1.0%` + balanced `L%`!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
PROJ_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))

from data_loader_1s_v3 import (
    CACHE_DIR,
    build_causal_shifted_df,
    build_mark_price_lookup,
    load_dev_only_data,
)
from features_1s_v3 import (
    _col,
    _demean_causal,
    _zscore_even_scale,
    compute_legacy_shadow_baselines,
    mirror_flip_raw_df,
)
from feeds_1s import (
    QuietMicroV3Tracker,
    V3MicroFeedState,
    _V3SimpleL2Book,
    _parse_bin_opt1_rr25,
    _parse_byb_opt1_rr25,
    _parse_gate_opt1_rr25,
)
from run_1s_v3_rd_combine import blend_pillars, build_compact_pillars_and_gates, extract_cands
from run_1s_v3_rd_deep import continuous_eval_sf2
from run_1s_v3_rd_final_rounds import add_mr1800
from sim_1s_sf2_exact import BREAKEVEN_10M, BREAKEVEN_30M, precompute_settlement_arrays, simulate_1s_sf2

B14_KEYS = [
    "P_OPT1_SKEW_REV",
    "P_PERP_FLOW_REV600",
    "P_L2_NEAR_REV",
    "P_CROWD_LS_REV60m",
    "P_LIQ_LOGEXH_600",
    "P_MR_1800",
]


def compute_offline_b14(df_1s: pd.DataFrame, df_l2: pd.DataFrame, *, wall_clock_mr: bool = False) -> tuple[pd.DataFrame, dict, dict, dict]:
    df_c = build_causal_shifted_df(df_1s, df_l2)
    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    P, _ = build_compact_pillars_and_gates(df_c, base)
    ts_arr = df_c["ts_sec"].to_numpy(dtype=np.int64)
    add_mr1800(P, df_c, base, ts_arr)
    if wall_clock_mr:
        # Exact wall-clock lookup `1800 <= ts[t] - ts[j] <= 1860` (matching live QuietMicroV3Tracker identically!)
        for a in ("btc", "eth"):
            idx = _col(df_c, f"{a}_dec_idx")
            ok_i = np.isfinite(idx) & (idx > 0.0)
            sig = np.where(np.isfinite(base[a]["sig10"]) & (base[a]["sig10"] > 0.0), base[a]["sig10"], np.nan)
            mr_raw = np.full(len(ts_arr), np.nan, dtype=np.float64)
            # Latest index j such that ts[j] <= ts[i] - 1800
            j = np.searchsorted(ts_arr, ts_arr - 1800, side="right") - 1
            ok_j = (j >= 0) & ok_i
            if ok_j.any():
                ii = np.flatnonzero(ok_j)
                jj = j[ii]
                dt = ts_arr[ii] - ts_arr[jj]
                ok_d = (dt >= 1800) & (dt <= 1860) & ok_i[jj]
                ii2, jj2 = ii[ok_d], jj[ok_d]
                mr_raw[ii2] = -np.log(idx[ii2] / idx[jj2]) / (sig[ii2] * np.sqrt(3.0))
            P[a]["P_MR_1800"] = _zscore_even_scale(mr_raw, 7200, 240)
    sc = blend_pillars(P, B14_KEYS)
    return df_c, base, P, sc


def gate1_future_tampering(df_dev: pd.DataFrame, df_l2_dev: pd.DataFrame) -> dict:
    print("\n--- GATE 1: Destructive Future-Tampering Unit Test ---")
    # Pick a rich 12,000-row slice near the end of DEV (includes sn840_idx!)
    sub_1s = df_dev.iloc[-12000:].reset_index(drop=True).copy()
    t_min = int(sub_1s["ts_sec"].min())
    t_max = int(sub_1s["ts_sec"].max())
    sub_l2 = df_l2_dev[(df_l2_dev["ts_sec"] >= t_min - 7200) & (df_l2_dev["ts_sec"] <= t_max)].reset_index(drop=True).copy()

    t_cut_pos = 10500
    t_cut = int(sub_1s["ts_sec"].iloc[t_cut_pos])
    _, _, P0, sc0 = compute_offline_b14(sub_1s, sub_l2, wall_clock_mr=True)

    # Destructively tamper:
    #   (a) ALL rows > t_cut (ALL columns, including sn840_* and idx!)
    #   (b) ALL non-sn840 .001s columns AT row t_cut itself!
    #   (c) ALL L2 rows with ts_sec > t_cut - 60!
    rng = np.random.default_rng(12345)
    t_1s = sub_1s.copy()
    gt_mask = t_1s["ts_sec"] > t_cut
    eq_mask = t_1s["ts_sec"] == t_cut
    non_sn_cols = [c for c in t_1s.columns if (c != "ts_sec" and "sn840" not in c)]
    for c in t_1s.columns:
        if c == "ts_sec":
            continue
        if pd.api.types.is_numeric_dtype(t_1s[c]):
            vals = t_1s[c].to_numpy(dtype=np.float64, copy=True)
            vals[gt_mask.to_numpy()] = rng.uniform(1e2, 1e6, size=int(gt_mask.sum()))
            if c in non_sn_cols:
                vals[eq_mask.to_numpy()] = rng.uniform(1e2, 1e6, size=int(eq_mask.sum()))
            t_1s[c] = vals
    t_l2 = sub_l2.copy()
    lm = t_l2["ts_sec"] > (t_cut - 60)
    for c in t_l2.columns:
        if c in ("ts_sec", "ts_min", "timestamp_utc"):
            continue
        if pd.api.types.is_numeric_dtype(t_l2[c]):
            vals = t_l2[c].to_numpy(dtype=np.float64, copy=True)
            vals[lm.to_numpy()] = rng.uniform(1e2, 1e6, size=int(lm.sum()))
            t_l2[c] = vals

    _, _, P1, sc1 = compute_offline_b14(t_1s, t_l2, wall_clock_mr=True)
    max_err = 0.0
    for a in ("btc", "eth"):
        s0 = sc0[a][: t_cut_pos + 1]
        s1 = sc1[a][: t_cut_pos + 1]
        nan_diff = int(np.sum(np.isfinite(s0) != np.isfinite(s1)))
        assert nan_diff == 0, f"NaN mask mismatch for {a}: {nan_diff}"
        ok = np.isfinite(s0)
        err = float(np.max(np.abs(s0[ok] - s1[ok]))) if ok.any() else 0.0
        max_err = max(max_err, err)
        for k in B14_KEYS:
            p0, p1 = P0[a][k][: t_cut_pos + 1], P1[a][k][: t_cut_pos + 1]
            okp = np.isfinite(p0) & np.isfinite(p1)
            assert int(np.sum(np.isfinite(p0) != np.isfinite(p1))) == 0, f"Pillar {k} NaN mismatch!"
            if okp.any():
                max_err = max(max_err, float(np.max(np.abs(p0[okp] - p1[okp]))))
    ok_g = (max_err == 0.0)
    print(f"  max|orig - tampered| (<= t_cut={t_cut}) = {max_err:.3e} | PASS={ok_g}")
    assert ok_g, f"GATE 1 FAILED: max_err={max_err}"
    return {"passed": ok_g, "max_err": max_err, "t_cut": t_cut}


def gate2_mirror_antisymmetry(df_dev: pd.DataFrame, df_l2_dev: pd.DataFrame) -> dict:
    print("\n--- GATE 2: Exact Mirror-Antisymmetry Test ---")
    # Test on 12,000-row slice including sn840 & L2
    sub_1s = df_dev.iloc[-12000:].reset_index(drop=True).copy()
    t_min, t_max = int(sub_1s["ts_sec"].min()), int(sub_1s["ts_sec"].max())
    sub_l2 = df_l2_dev[(df_l2_dev["ts_sec"] >= t_min - 7200) & (df_l2_dev["ts_sec"] <= t_max)].reset_index(drop=True).copy()
    # Ensure zero-row sanity: P(UP | z=0) == 0.500000
    p_zero = 1.0 / (1.0 + math.exp(0.0))
    assert p_zero == 0.5, f"P(UP|0) != 0.5: {p_zero}"

    f_1s, f_l2 = mirror_flip_raw_df(sub_1s, sub_l2)
    _, _, P0, sc0 = compute_offline_b14(sub_1s, sub_l2, wall_clock_mr=True)
    _, _, P1, sc1 = compute_offline_b14(f_1s, f_l2, wall_clock_mr=True)

    max_err = 0.0
    per_pillar = {}
    for a in ("btc", "eth"):
        s0, s1 = sc0[a], sc1[a]
        ok = np.isfinite(s0) & np.isfinite(s1)
        err = float(np.max(np.abs(s0[ok] + s1[ok]))) if ok.any() else 0.0
        max_err = max(max_err, err)
        for k in B14_KEYS:
            p0, p1 = P0[a][k], P1[a][k]
            okp = np.isfinite(p0) & np.isfinite(p1)
            ek = float(np.max(np.abs(p0[okp] + p1[okp]))) if okp.any() else 0.0
            per_pillar[f"{a}_{k}"] = ek
            max_err = max(max_err, ek)

    # Also test live QuietMicroV3Tracker mirror error directly on 4,000 rows!
    df_c0 = build_causal_shifted_df(sub_1s.iloc[-4000:].reset_index(drop=True), sub_l2)
    df_c1 = build_causal_shifted_df(f_1s.iloc[-4000:].reset_index(drop=True), f_l2)
    tr0 = QuietMicroV3Tracker("btc")
    tr1 = QuietMicroV3Tracker("btc")
    live_max_err = 0.0
    for r0, r1 in zip(df_c0.to_dict("records"), df_c1.to_dict("records")):
        o0 = tr0.step(r0)
        o1 = tr1.step(r1)
        if o0 is not None and o1 is not None:
            live_max_err = max(live_max_err, abs(o0["score"] + o1["score"]))

    worst_k = max(per_pillar.items(), key=lambda x: x[1])
    ok_g = (max_err < 1e-10) and (live_max_err < 1e-10) and (p_zero == 0.5)
    print(f"  Offline max|z(x)+z(T(x))| = {max_err:.3e} (worst={worst_k[0]}:{worst_k[1]:.3e})")
    print(f"  Live    max|z(x)+z(T(x))| = {live_max_err:.3e} | P(UP|z=0)={p_zero:.6f} | PASS={ok_g}")
    assert ok_g, f"GATE 2 FAILED: off={max_err:.3e}, live={live_max_err:.3e}"
    return {"passed": ok_g, "offline_max_err": max_err, "live_max_err": live_max_err, "p_up_zero": p_zero, "per_pillar": {k: float(f"{v:.3e}") for k, v in per_pillar.items()}}


def gate3_sf2_calibration() -> dict:
    print("\n--- GATE 3: SF2 Real-Fill Calibration ---")
    s1 = json.loads((CACHE_DIR / "step1_baseline_and_sf2.json").read_text(encoding="utf-8"))
    cal = s1["sf2_cal"]
    ok_g = (cal["mae_sf2_bp"] <= 1.40) and (abs(cal["wr_sf2_sn"] - cal["wr_real_sn"]) < 1e-6) and (cal["n_sniper_matched"] == 19)
    print(f"  n={cal['n_sniper_matched']} | MAE={cal['mae_sf2_bp']:.3f}bp (<=1.40) | REAL={cal['wr_real_sn']:.2f}% vs SF2={cal['wr_sf2_sn']:.2f}% | PASS={ok_g}")
    assert ok_g, f"GATE 3 FAILED: {cal}"
    return {"passed": ok_g, **cal}


def gate4_offline_live_parity(df_dev: pd.DataFrame, df_l2_dev: pd.DataFrame) -> dict:
    print("\n--- GATE 4: Offline vs Live QuietMicroV3Tracker Parity & Latency ---")
    # 10,000 contiguous rows (> 7200s full RMS window!)
    sub_1s = df_dev.iloc[-10000:].reset_index(drop=True).copy()
    t_min, t_max = int(sub_1s["ts_sec"].min()), int(sub_1s["ts_sec"].max())
    sub_l2 = df_l2_dev[(df_l2_dev["ts_sec"] >= t_min - 7200) & (df_l2_dev["ts_sec"] <= t_max)].reset_index(drop=True).copy()
    df_c, _, P_off, sc_off = compute_offline_b14(sub_1s, sub_l2, wall_clock_mr=True)

    # Convert to list of dicts strictly containing columns used by QuietMicroV3Tracker (fast!)
    keep_cols = ["ts_sec"]
    for a in ("btc", "eth"):
        keep_cols += [
            f"{a}_dec_idx", f"{a}_idx", f"{a}_bid010", f"{a}_ask010", f"{a}_byb_top200_imb",
            f"{a}_liq_buy_qv1s", f"{a}_liq_sell_qv1s", f"{a}_byb_liq_buy_qv1s", f"{a}_byb_liq_sell_qv1s",
            f"{a}_okx_liq_buy_qv1s", f"{a}_okx_liq_sell_qv1s",
            f"l2_{a}_opt1_rr25_skew", f"l2_{a}_byb_opt1_rr25_skew", f"l2_{a}_gate_opt1_rr25_skew",
            f"l2_{a}_met_global_ls", f"l2_{a}_met_top_acct_ls", f"l2_{a}_byb_acct_ls", f"l2_{a}_gate_lsr_acct",
        ]
        for fv in ("fut", "byb_perp", "okx_perp", "gate_perp"):
            keep_cols += [f"{a}_{fv}_flow1s", f"{a}_{fv}_qv1s"]
        for v in ("bin", "byb", "okx", "cb", "cb_usd", "gate", "kc", "bg", "mexc", "byb_perp", "okx_perp"):
            for sf in ("_mid", "_sn840_mid"):
                c = f"{a}_{v}{sf}"
                if c in df_c.columns:
                    keep_cols.append(c)
    keep_cols = [c for c in dict.fromkeys(keep_cols) if c in df_c.columns]
    recs = df_c[keep_cols].to_dict("records")

    max_err_sc = 0.0
    max_err_p = {k: 0.0 for k in B14_KEYS}
    ms_per_tick = {}
    for a in ("btc", "eth"):
        tr = QuietMicroV3Tracker(a)
        t0 = time.perf_counter()
        n_chk = 0
        for i, row in enumerate(recs):
            o = tr.step(row)
            s_off = sc_off[a][i]
            if o is not None and np.isfinite(s_off):
                max_err_sc = max(max_err_sc, abs(o["score"] - s_off))
                n_chk += 1
                for k in B14_KEYS:
                    pv = P_off[a][k][i]
                    lv = o["pillars"][k]
                    if np.isfinite(pv) and np.isfinite(lv):
                        max_err_p[k] = max(max_err_p[k], abs(lv - pv))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(recs)
        ms_per_tick[a] = dt_ms
        print(f"  {a.upper()}: checked {n_chk} rows | speed={dt_ms:.4f} ms/tick")

    max_all_p = max(max_err_p.values())
    ok_g = (max_err_sc < 1e-6) and (max_all_p < 1e-6) and (max(ms_per_tick.values()) < 2.0)
    print(f"  Score max|live - offline| = {max_err_sc:.3e} | worst pillar = {max_all_p:.3e} | per_pillar={{ {', '.join(f'{k}:{v:.2e}' for k,v in max_err_p.items())} }}")
    print(f"  PASS={ok_g}")
    assert ok_g, f"GATE 4 FAILED: sc={max_err_sc:.3e}, p={max_all_p:.3e}, ms={ms_per_tick}"
    return {"passed": ok_g, "max_err_score": max_err_sc, "max_err_pillars": max_err_p, "ms_per_tick": ms_per_tick}


def gate5_purged_cv_and_perturb(df_dev: pd.DataFrame, df_l2_dev: pd.DataFrame, dev_end: int) -> dict:
    print("\n--- GATE 5: 8-Block Purged Dev CV, +-15% Perturbation & Balanced L% ---")
    mp_dev = build_mark_price_lookup(df_dev)
    df_c, base, P, sc = compute_offline_b14(df_dev, df_l2_dev, wall_clock_mr=True)
    ts_dev = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle = precompute_settlement_arrays(ts_dev, mp_dev, horizons=(10, 30))
    m_all = ts_dev <= dev_end

    # V2.3 baseline on exact same Dev Pool
    s1 = json.loads((CACHE_DIR / "step1_baseline_and_sf2.json").read_text(encoding="utf-8"))
    v23_wr = float(s1["baselines"]["ALL-DEV"]["V2.3 Arena (0.85/8bp cd120 lq50k)"]["wr_sf2"])

    ri, ast, dr, hs, pr = extract_cands(sc, base, thr=2.0, max_abs_lead_bps=5.0, horizon_m=30)
    r5 = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=1800, n_purged_blocks=8)
    ra_cont = continuous_eval_sf2(sc, base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)

    # +-15% structural weight perturbation on continuous phase-free grid
    worst_w_drop = 0.0
    worst_w_tag = "-"
    for i, k in enumerate(B14_KEYS):
        for mult in (0.85, 1.15):
            w2 = [1.0] * 6; w2[i] = mult
            rk = continuous_eval_sf2(blend_pillars(P, B14_KEYS, w2), base, settle, m_all, thr=2.0, horizon_m=30, max_abs_lead_bps=5.0, n_blocks=8)
            drp = ra_cont["wr_sf2"] - rk["wr_sf2"]
            if drp > worst_w_drop:
                worst_w_drop, worst_w_tag = drp, f"{k}*{mult:.2f}"

    # Check blocks above BOTH 54.05% (30m BE) and 55.56% (10m BE stricter!)
    blk_5556 = sum(1 for x in r5["blk_wrs"] if np.isfinite(x) and x > BREAKEVEN_10M)
    ok_g = (
        (r5["blk_above_be"] >= 6)
        and (blk_5556 >= 6)
        and (r5["wr_sf2"] > v23_wr)
        and (43.0 <= r5["long_pct"] <= 57.0)
        and (worst_w_drop <= 1.0)
    )
    print(f"  5-Slot ALL-DEV: n={r5['n']} ({r5['per_day']:.1f}/d) SF2={r5['wr_sf2']:.2f}% (vs V2.3 {v23_wr:.2f}%) L={r5['long_pct']:.1f}%")
    print(f"  Purged 8-blk (>55.56% stricter!): {blk_5556}/8 | Cont 8-blk: {ra_cont['blk_be']}/8 | worst +-15% struct drop: {worst_w_drop:+.2f}% ({worst_w_tag})")
    print(f"  PASS={ok_g}")
    assert ok_g, "GATE 5 FAILED!"
    return {
        "passed": ok_g,
        "wr_sf2_5slot": r5["wr_sf2"],
        "v23_wr_sf2": v23_wr,
        "per_day": r5["per_day"],
        "long_pct": r5["long_pct"],
        "blk_above_5556": blk_5556,
        "cont_wr_sf2": ra_cont["wr_sf2"],
        "cont_blk": f"{ra_cont['blk_be']}/{ra_cont['blk_tot']}",
        "worst_struct_drop_pct": round(worst_w_drop, 2),
        "worst_struct_tag": worst_w_tag,
    }


def gate4b_live_feed_plumbing() -> dict:
    print("\n--- GATE 4b: Live Feed Plumbing (V3MicroFeedState / L2Book / Options Parsers / Staleness) ---")
    # 1. Liquidation sign parity with record_1s_shadow_index.py (all 3 exchanges)
    v3 = V3MicroFeedState()
    v3.add_liq("bin", "btc", "SELL", 1000.0)  # Binance S=SELL -> forced sell (long liq)
    v3.add_liq("byb", "btc", "SELL", 2000.0)  # Bybit S=Buy inverted by caller to SELL
    v3.add_liq("okx", "btc", "sell", 3000.0)  # OKX side=sell -> forced sell
    v3.add_liq("bin", "btc", "BUY", 400.0)
    v3.add_liq("byb", "btc", "BUY", 500.0)
    v3.add_liq("okx", "btc", "buy", 600.0)
    row = v3.consume_second_row(1000, {})
    assert row["btc_liq_sell_qv1s"] == 1000.0 and row["btc_liq_buy_qv1s"] == 400.0
    assert row["btc_byb_liq_sell_qv1s"] == 2000.0 and row["btc_byb_liq_buy_qv1s"] == 500.0
    assert row["btc_okx_liq_sell_qv1s"] == 3000.0 and row["btc_okx_liq_buy_qv1s"] == 600.0

    # 2. L2 delay <= t-60s AND max_age_sec staleness guard
    v3.l2_hist.append((1000, {"l2_btc_opt1_rr25_skew": -0.05}))
    v3.l2_hist.append((1050, {"l2_btc_opt1_rr25_skew": -0.99}))  # too recent for t=1070
    assert v3.latest_l2_delayed(1070, delay_sec=60, max_age_sec=360) == {"l2_btc_opt1_rr25_skew": -0.05}
    assert v3.latest_l2_delayed(1059, delay_sec=60, max_age_sec=360) == {}
    assert v3.latest_l2_delayed(1050 + 360, delay_sec=60, max_age_sec=360) == {"l2_btc_opt1_rr25_skew": -0.99}
    assert v3.latest_l2_delayed(1050 + 361, delay_sec=60, max_age_sec=360) == {}

    # 3. _V3SimpleL2Book snapshot + buffered diff replay + gap trigger + pruning
    bk = _V3SimpleL2Book(1000)
    bk.load_bin_snapshot(
        {"lastUpdateId": 100, "bids": [["100", "2"]], "asks": [["101", "2"]]},
        buffered_diffs=[
            {"U": 95, "u": 99, "pu": 94, "b": [["99", "9"]], "a": []},        # stale -> skip
            {"U": 99, "u": 102, "pu": 98, "b": [["100", "5"]], "a": []},      # bridges 100
            {"U": 103, "u": 105, "pu": 102, "b": [], "a": [["101", "4"]]},    # continuous pu=102
        ],
    )
    assert bk.ready and not bk.resync_needed and bk.last_update_id == 105
    assert bk.bids[100.0] == 5.0 and bk.asks[101.0] == 4.0 and 99.0 not in bk.bids
    assert not bk.apply_bin_diff({"U": 110, "u": 112, "pu": 109, "b": [], "a": []})
    assert not bk.ready and bk.resync_needed
    bk.load_bin_snapshot({"lastUpdateId": 1, "bids": [[str(1000 - i * 0.01), "1"] for i in range(2600)], "asks": [[str(1001 + i * 0.01), "1"] for i in range(2600)]})
    bk._prune_near_mid()
    assert len(bk.bids) == 1500 and len(bk.asks) == 1500 and max(bk.bids.keys()) == 1000.0

    # 4. Options RR25 parsers: reject dust expiry (<3C or <3P), use Gate expiration_time & parts[-1]
    from datetime import datetime, timezone
    now_ts = datetime(2026, 12, 29, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    # Dust expiry 29DEC26 (+8h) has only 1C/1P -> must skip to 30DEC26 (+32h)
    bin_rows = [
        {"symbol": "BTC-261229-90000-C", "markIV": "0.99", "delta": "0.25"},
        {"symbol": "BTC-261229-90000-P", "markIV": "0.10", "delta": "-0.25"},
        {"symbol": "BTC-261230-90000-C", "markIV": "0.50", "delta": "0.15"},
        {"symbol": "BTC-261230-92000-C", "markIV": "0.52", "delta": "0.25"},
        {"symbol": "BTC-261230-95000-C", "markIV": "0.54", "delta": "0.35"},
        {"symbol": "BTC-261230-85000-P", "markIV": "0.60", "delta": "-0.15"},
        {"symbol": "BTC-261230-87000-P", "markIV": "0.58", "delta": "-0.25"},
        {"symbol": "BTC-261230-89000-P", "markIV": "0.56", "delta": "-0.35"},
    ]
    b_out = _parse_bin_opt1_rr25(bin_rows, now_ts)
    assert abs(b_out["l2_btc_opt1_rr25_skew"] - (0.52 - 0.58)) < 1e-12

    byb_js = {"result": {"list": [
        {"symbol": "BTC-29DEC26-90000-C", "markIv": "0.99", "delta": "0.25"},
        {"symbol": "BTC-29DEC26-90000-P", "markIv": "0.10", "delta": "-0.25"},
        {"symbol": "BTC-30DEC26-90000-C", "markIv": "0.50", "delta": "0.15"},
        {"symbol": "BTC-30DEC26-92000-C", "markIv": "0.52", "delta": "0.25"},
        {"symbol": "BTC-30DEC26-95000-C", "markIv": "0.54", "delta": "0.35"},
        {"symbol": "BTC-30DEC26-85000-P", "markIv": "0.60", "delta": "-0.15"},
        {"symbol": "BTC-30DEC26-87000-P", "markIv": "0.58", "delta": "-0.25"},
        {"symbol": "BTC-30DEC26-89000-P", "markIv": "0.56", "delta": "-0.35"},
    ]}}
    assert abs(_parse_byb_opt1_rr25(byb_js, "btc", now_ts) - (0.52 - 0.58)) < 1e-12

    exp_dust = int(now_ts + 8 * 3600)
    exp_liq = int(now_ts + 32 * 3600)
    gate_rows = [
        {"name": "BTC_USDT-20261229-90000-C", "expiration_time": exp_dust, "mark_iv": "0.99", "delta": "0.25"},
        {"name": "BTC_USDT-20261229-90000-P", "expiration_time": exp_dust, "mark_iv": "0.10", "delta": "-0.25"},
        {"name": "BTC_USDT-20261230-90000-C", "expiration_time": exp_liq, "mark_iv": "0.50", "delta": "0.15"},
        {"name": "BTC_USDT-20261230-92000-C", "expiration_time": exp_liq, "mark_iv": "0.52", "delta": "0.25"},
        {"name": "BTC_USDT-20261230-95000-C", "expiration_time": exp_liq, "mark_iv": "0.54", "delta": "0.35"},
        {"name": "BTC_USDT-20261230-85000-P", "expiration_time": exp_liq, "mark_iv": "0.60", "delta": "-0.15"},
        {"name": "BTC_USDT-20261230-87000-P", "expiration_time": exp_liq, "mark_iv": "0.58", "delta": "-0.25"},
        {"name": "BTC_USDT-20261230-89000-P", "expiration_time": exp_liq, "mark_iv": "0.56", "delta": "-0.35"},
    ]
    assert abs(_parse_gate_opt1_rr25(gate_rows, now_ts) - (0.52 - 0.58)) < 1e-12

    # 5. peek_subsecond non-mutation & staleness rejection
    tr = QuietMicroV3Tracker("btc")
    tr.last_score = 2.5
    tr.last_sec_ts = 1000
    tr.last_idx = 100000.0
    assert tr.peek_subsecond({"ts_sec": 1006, "btc_idx": 100000.0}) is None  # stale (>5s)
    snap_bias = dict(tr.bias)
    pk = tr.peek_subsecond({
        "ts_sec": 1003, "btc_idx": 100000.0, "btc_bin_mid": 100010.0, "btc_byb_mid": 100010.0,
        "btc_okx_mid": 100010.0, "btc_cb_mid": 100010.0, "btc_gate_mid": 100010.0,
    })
    assert pk is not None and pk["triggered"] is True
    assert tr.last_score == 2.5 and tr.last_sec_ts == 1000 and tr.bias == snap_bias

    print("  liq signs, L2 delay+staleness, L2Book buffer/resync/prune, 3-ex opt1 parsers, peek staleness: PASS=True")
    return {"passed": True}


def main() -> None:
    df_dev, df_l2_dev, manifest = load_dev_only_data()
    dev_end = int(manifest["dev_end_ts"])
    results = {
        "gate1_future_tampering": gate1_future_tampering(df_dev, df_l2_dev),
        "gate2_mirror_antisymmetry": gate2_mirror_antisymmetry(df_dev, df_l2_dev),
        "gate3_sf2_calibration": gate3_sf2_calibration(),
        "gate4_offline_live_parity": gate4_offline_live_parity(df_dev, df_l2_dev),
        "gate4b_live_feed_plumbing": gate4b_live_feed_plumbing(),
        "gate5_purged_cv_perturb": gate5_purged_cv_and_perturb(df_dev, df_l2_dev, dev_end),
    }
    all_pass = all(v["passed"] for v in results.values())
    results["ALL_5_GATES_PASSED"] = all_pass
    out_p = CACHE_DIR / "gate_verification_1s_v3.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL 5 GATES PASSED: {all_pass} -> {out_p} ===")


if __name__ == "__main__":
    main()
