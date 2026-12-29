"""
1s V2.2 Rounds S17-S18:
  - Round S17A: Cross-Exchange Perp-Spot Consensus Veto (Dir 1) + Flat Plateau Sweep across
                score_thr in [0.75..1.00] & min_lead in [8..10] with FULL per-param +-15% audit
                (comparing directly against V2.1 baseline perturbation sensitivity!).
  - Round S17B: Cross-Exchange Liquidation Climax Veto (Dir 2) full +-15%..+-25% plateau check
                (same-side vs opposite-side vs total liquidation, window 8s/10s/12s, threshold 35k..100k).
  - Round S18 : Empirical Tokyo RTT & Sub-Second Sniper Trigger Phase (Dir 3) calibration
                (T.720s..T.890s + dynamic RTT jitter guard) using sanitized Tokyo production records.
"""

from __future__ import annotations

import json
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
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from s1_v22_rounds_s10_s13 import build_extra633
from vault_seal import (
    build_exact_settlement_lookup,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


def make_sigs_v22_extended(
    df: pd.DataFrame,
    vec: dict,
    ext: dict,
    x6: dict | None = None,
    *,
    w_lead: float = 0.12,
    w_med: float = 0.20,
    w_perp: float = 0.50,
    w_prem: float = 0.14,
    w_oth: float = 0.04,
    c_chase10: float = 0.12,
    c_bin_excess: float = 0.0,
    score_thr: float = 0.78,
    min_lead_bps: float = 8.0,
    min_agree_spot_perp: float = -99.0,
    liq_veto_usd: float = 0.0,
    liq_mode: str = "same",  # "same" | "opp" | "total"
    liq_win: int = 10,
) -> list[dict]:
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    sigs = []
    for a, oa in (("btc", "eth"), ("eth", "btc")):
        d = vec[a]
        e = ext[a]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], np.nan)
        valid = d["base_valid"] & (d["n_live"] >= 5)

        def _snr(x):
            return np.clip(np.nan_to_num(x, nan=0.0) / np.where(valid, sig, 1.0), -8.0, 8.0)

        o_lr_raw = np.where(vec[oa]["base_valid"], vec[oa]["leaders"], np.nan)
        other_lr = np.nan_to_num(pd.Series(o_lr_raw).ffill().shift(1).to_numpy(dtype=np.float64), nan=0.0)

        lead_snr = _snr(d["leaders"])
        med_snr = _snr(d["shadow_med"])
        perp_snr = _snr(d["ext_perp"])
        prem_snr = _snr(d["prem_gap"])
        oth_snr = _snr(other_lr)

        sc = (
            w_lead * lead_snr
            + w_med * med_snr
            + w_perp * perp_snr
            + w_prem * prem_snr
            + w_oth * oth_snr
        )
        if c_chase10 != 0.0:
            sc = sc - c_chase10 * e["mom10_snr"]
        if c_bin_excess != 0.0:
            bin_ex = np.where(np.isfinite(e["bin_g"]), e["bin_g"] - np.nan_to_num(d["ext_perp"], nan=0.0), 0.0)
            sc = sc - c_bin_excess * np.clip(bin_ex / np.where(valid, sig, 1.0), -6.0, 6.0)

        sc = np.where(valid, sc, np.nan)
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (np.abs(sc) >= score_thr)
        if min_lead_bps > 0.0:
            ok &= ((sgn * d["lead_bps"]) >= min_lead_bps)
        if min_agree_spot_perp > -50.0:
            ok &= ((sgn * med_snr) >= min_agree_spot_perp) & ((sgn * perp_snr) >= min_agree_spot_perp)

        if liq_veto_usd > 0.0 and x6 is not None and a in x6:
            if liq_win == 10:
                liq_b = x6[a]["liq_b10"]
                liq_s = x6[a]["liq_s10"]
            else:
                def _rs(c):
                    if c not in df.columns:
                        return np.zeros(len(df), dtype=np.float64)
                    return pd.Series(np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0)).rolling(liq_win, min_periods=1).sum().to_numpy(dtype=np.float64)
                liq_s = _rs(f"{a}_liq_sell_qv1s") + _rs(f"{a}_cm_liq_sell_qv1s") + _rs(f"{a}_byb_liq_sell_qv1s") + _rs(f"{a}_byb_inv_liq_sell_qv1s") + _rs(f"{a}_okx_liq_sell_qv1s")
                liq_b = _rs(f"{a}_liq_buy_qv1s") + _rs(f"{a}_cm_liq_buy_qv1s") + _rs(f"{a}_byb_liq_buy_qv1s") + _rs(f"{a}_byb_inv_liq_buy_qv1s") + _rs(f"{a}_okx_liq_buy_qv1s")
            l_same = np.where(sgn > 0.0, liq_b, liq_s)
            l_opp = np.where(sgn > 0.0, liq_s, liq_b)
            if liq_mode == "same":
                ok &= (l_same <= liq_veto_usd)
            elif liq_mode == "opp":
                ok &= (l_opp <= liq_veto_usd)
            elif liq_mode == "total":
                ok &= ((l_same + l_opp) <= liq_veto_usd)

        for i in np.flatnonzero(ok):
            sigs.append({
                "ts_sec": int(ts[i]),
                "asset": a,
                "direction": "LONG" if sc[i] >= 0.0 else "SHORT",
                "horizon_m": 10,
                "score": float(sc[i]),
                "lead_bps": float(d["lead_bps"][i]),
            })
    sigs.sort(key=lambda x: (x["ts_sec"], -abs(x["score"])))
    return sigs


def full_perturb_audit(name: str, eval_fn, kw: dict, cd: int, keys: list[str], base_wr_v21: float):
    r0 = eval_fn(kw, cd)
    w0 = float(r0["wru"])
    ev0 = float(r0["ev_day_u"])
    worst_drop = 0.0
    worst_tag = ""
    worst_struct_drop = 0.0
    worst_struct_tag = ""
    min_wr = w0
    details = []
    for k in keys:
        if k == "cooldown":
            for mult in (0.85, 1.15):
                v = int(round(cd * mult))
                rk = eval_fn(kw, v)
                wk = float(rk["wru"])
                drop = w0 - wk
                details.append((f"cd*{mult:.2f}={v}", wk, drop, float(rk["ev_day_u"])))
                if drop > worst_drop:
                    worst_drop = drop
                    worst_tag = f"cd*{mult:.2f}"
                if drop > worst_struct_drop:
                    worst_struct_drop = drop
                    worst_struct_tag = f"cd*{mult:.2f}"
                min_wr = min(min_wr, wk)
        else:
            v0 = kw[k]
            if v0 == 0.0:
                continue
            for mult in (0.85, 1.15):
                kw2 = dict(kw)
                v_new = round(v0 * mult, 4)
                kw2[k] = v_new
                if k == "w_perp":
                    rem = 0.96 - v_new
                    old_rem = kw["w_lead"] + kw["w_med"] + kw["w_prem"]
                    for q in ("w_lead", "w_med", "w_prem"):
                        kw2[q] = kw[q] * rem / old_rem
                rk = eval_fn(kw2, cd)
                wk = float(rk["wru"])
                drop = w0 - wk
                details.append((f"{k}*{mult:.2f}={v_new:.3f}", wk, drop, float(rk["ev_day_u"])))
                if drop > worst_drop:
                    worst_drop = drop
                    worst_tag = f"{k}*{mult:.2f}"
                if k != "score_thr" and drop > worst_struct_drop:
                    worst_struct_drop = drop
                    worst_struct_tag = f"{k}*{mult:.2f}"
                min_wr = min(min_wr, wk)
    passed = worst_drop <= 0.80
    all_beat_v21 = min_wr > base_wr_v21
    print(f"  {name:42s} | n={r0['n']:3d} ({r0['per_day']:4.1f}/d L{r0['long_pct']:4.1f}%) "
          f"| UNB:{w0:5.2f}% EV:{ev0:+6.1f} | ALL+-15% drop={worst_drop:+5.2f}%({worst_tag:13s}) "
          f"| STRUCT drop={worst_struct_drop:+5.2f}%({worst_struct_tag:13s}) PASS={str(passed):5s} >V21={all_beat_v21}")
    return r0, worst_drop, worst_tag, details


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
    df_rich, _ = load_1s_dev_dataset(mode="rich")
    df_633, _ = load_1s_dev_dataset(mode="633")

    vec_all = compute_dynamic_v2_vectorized(df_all)
    ext_all = precompute_rich_1s_features(df_all, vec_all, None)
    idx_all = build_exact_settlement_lookup(df_all)
    s_all, e_all = int(df_all["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    vec_r = compute_dynamic_v2_vectorized(df_rich)
    ext_r = precompute_rich_1s_features(df_rich, vec_r, None)
    x6_r = build_extra633(df_rich, vec_r)
    idx_r = build_exact_settlement_lookup(df_rich)
    s_r, e_r = int(df_rich["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    vec_6 = compute_dynamic_v2_vectorized(df_633)
    ext_6 = precompute_rich_1s_features(df_633, vec_6, None)
    x6_6 = build_extra633(df_633, vec_6)
    idx_6 = build_exact_settlement_lookup(df_633)
    s_6, e_6 = int(df_633["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    def evA(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_extended(df_all, vec_all, ext_all, None, **kw), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
    def evR(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_extended(df_rich, vec_r, ext_r, x6_r, **kw), idx_r, eval_start_ts=s_r, eval_end_ts=e_r, cooldown_sec=cd, n_blocks=8)
    def ev6(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_extended(df_633, vec_6, ext_6, x6_6, **kw), idx_6, eval_start_ts=s_6, eval_end_ts=e_6, cooldown_sec=cd, n_blocks=8)

    v21_kw = dict(w_lead=0.34, w_med=0.24, w_perp=0.24, w_prem=0.14, w_oth=0.04, c_chase10=0.0, score_thr=0.70, min_lead_bps=10.0)
    bA = evA(v21_kw, 180)
    bR = evR(v21_kw, 180)
    b6 = ev6(v21_kw, 180)
    v21_wr = float(bA["wru"])

    print("================ ROUND S17A-1: V2.1 BASELINE +-15% PERTURBATION REFERENCE (ALL 111.9h) ================", flush=True)
    _, _, _, det_v21 = full_perturb_audit("BASE V2.1 (.34/.24/.24/.14 .70/10 c180)", evA, v21_kw, 180, ["w_perp", "score_thr", "min_lead_bps", "cooldown"], v21_wr)
    for tag, wk, dr, evk in det_v21:
        print(f"      {tag:24s} -> UNB:{wk:5.2f}% (drop={dr:+5.2f}%) EV:{evk:+6.1f}")

    print("\n================ ROUND S17A-2: CROSS-EXCHANGE SPOT-PERP CONSENSUS FILTER (ALL 111.9h) ================", flush=True)
    p50_base = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0)
    report_line("ALL BASE V2.1 (.70/10 c180)", bA)
    report_line("ALL Perp50 ch=.12 .75/8 c120 (no agree)", evA(p50_base, 120), bA)
    for k_ag in (0.0, 0.15, 0.30, 0.45):
        report_line(f"S17-Agree({k_ag:.2f}) on Perp50 .75/8 c120", evA({**p50_base, "min_agree_spot_perp": k_ag}, 120), bA)
    for k_ag in (0.0, 0.20, 0.35):
        report_line(f"S17-Agree({k_ag:.2f}) on Perp50 .70/8 c120", evA({**p50_base, "score_thr": 0.70, "min_agree_spot_perp": k_ag}, 120), bA)

    print("\n================ ROUND S17A-3: FLAT PLATEAU SWEEP (ALL-PARAM +-15% <= 0.80% GATE ON ALL 111.9h) ================", flush=True)
    candidates = [
        ("C1: Perp50 ch=.12 .75/10 c180",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.75, min_lead_bps=10.0), 180, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C2: Perp50 ch=.12 .78/10 c180",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.78, min_lead_bps=10.0), 180, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C3: Perp50 ch=.12 .80/10 c180",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.80, min_lead_bps=10.0), 180, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C4: Perp50 ch=.12 .80/9  c150",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.80, min_lead_bps=9.0),  150, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C5: Perp50 ch=.12 .80/8  c150",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.80, min_lead_bps=8.0),  150, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C6: Perp50 ch=.12 .82/8  c120",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.82, min_lead_bps=8.0),  120, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C7: Perp50 ch=.12 .85/8  c120",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0),  120, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C8: Perp50 ch=.12 .85/9  c120",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=9.0),  120, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C9: Perp50 ch=.12 .88/8  c120",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.88, min_lead_bps=8.0),  120, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C10:Perp50 ch=.12 .90/8  c120",          dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.90, min_lead_bps=8.0),  120, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C11:Perp50 ch=.12 .95/8  c90 (Sniper)",  dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.95, min_lead_bps=8.0),  90,  ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C12:Perp48 ch=.12 .78/9  c150",          dict(w_lead=0.14, w_med=0.20, w_perp=0.48, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.78, min_lead_bps=9.0),  150, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C13:Perp44+bEx.15 ch=.12 .80/9 c150",    dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, w_oth=0.04, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.80, min_lead_bps=9.0), 150, ["w_perp", "c_chase10", "c_bin_excess", "score_thr", "min_lead_bps", "cooldown"]),
        ("C14:Perp44+bEx.15 ch=.12 .85/8 c120",    dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, w_oth=0.04, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.85, min_lead_bps=8.0), 120, ["w_perp", "c_chase10", "c_bin_excess", "score_thr", "min_lead_bps", "cooldown"]),
        ("C15:Perp50 ch=.12 .75/10 c150 Ag0.0",    dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.75, min_lead_bps=10.0, min_agree_spot_perp=0.0), 150, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
        ("C16:Perp50 ch=.12 .80/9  c150 Ag0.0",    dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.80, min_lead_bps=9.0,  min_agree_spot_perp=0.0), 150, ["w_perp", "c_chase10", "score_thr", "min_lead_bps", "cooldown"]),
    ]
    best_pass = []
    for name, kw, cd, keys in candidates:
        r0, wd, wt, det = full_perturb_audit(name, evA, kw, cd, keys, v21_wr)
        b_wr_wins = sum(1 for a, b in zip(r0["blk_wru"], bA["blk_wru"]) if np.isfinite(a) and np.isfinite(b) and a >= b - 1e-9)
        b_ev_wins = sum(1 for a, b in zip(r0["blk_evu"], bA["blk_evu"]) if a >= b - 1e-9)
        print(f"      -> vs V2.1: dWRu={(r0['wru']-bA['wru']):+5.2f}% dEV={r0['ev_day_u']-bA['ev_day_u']:+6.1f} | blkWR>={b_wr_wins}/10 blkEV>={b_ev_wins}/10", flush=True)
        if wd <= 0.85:
            best_pass.append((name, kw, cd, det))

    if best_pass:
        print("\n--- Detailed +-15% breakdown for PASSING / near-passing candidates ---")
        for name, kw, cd, det in best_pass[:6]:
            print(f"  [{name}]")
            for tag, wk, dr, evk in det:
                print(f"    {tag:24s} -> UNB:{wk:5.2f}% (drop={dr:+5.2f}%) EV:{evk:+6.1f}")

    print("\n================ ROUND S17B: LIQUIDATION CLIMAX VETO +-15%..+-25% ROBUSTNESS (RICH 40h & 633-23.5h) ================", flush=True)
    for cname, bkw, bcd in [
        ("Perp50 .78/10 c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.78, min_lead_bps=10.0), 180),
        ("Perp50 .80/9  c150", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.80, min_lead_bps=9.0),  150),
    ]:
        print(f"\n-- RICH 40h (8 blocks) on {cname} --")
        r_nl = evR(bkw, bcd)
        report_line("No Liq Veto", r_nl, bR)
        for tag, lkw in [
            ("Liq same >$35k (10s)",   dict(liq_veto_usd=35000.0, liq_mode="same", liq_win=10)),
            ("Liq same >$42.5k (-15%)",dict(liq_veto_usd=42500.0, liq_mode="same", liq_win=10)),
            ("Liq same >$50k (10s)",   dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=10)),
            ("Liq same >$57.5k (+15%)",dict(liq_veto_usd=57500.0, liq_mode="same", liq_win=10)),
            ("Liq same >$75k (10s)",   dict(liq_veto_usd=75000.0, liq_mode="same", liq_win=10)),
            ("Liq same >$50k (8s)",    dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=8)),
            ("Liq same >$50k (12s)",   dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=12)),
            ("Liq opp  >$50k (10s)",   dict(liq_veto_usd=50000.0, liq_mode="opp",  liq_win=10)),
            ("Liq total>$80k (10s)",   dict(liq_veto_usd=80000.0, liq_mode="total",liq_win=10)),
        ]:
            report_line(tag, evR({**bkw, **lkw}, bcd), r_nl)

        print(f"\n-- 633-DEV 23.5h (8 blocks) on {cname} --")
        r6_nl = ev6(bkw, bcd)
        report_line("No Liq Veto", r6_nl, b6)
        for tag, lkw in [
            ("Liq same >$42.5k (-15%)",dict(liq_veto_usd=42500.0, liq_mode="same", liq_win=10)),
            ("Liq same >$50k (10s)",   dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=10)),
            ("Liq same >$57.5k (+15%)",dict(liq_veto_usd=57500.0, liq_mode="same", liq_win=10)),
            ("Liq same >$50k (8s)",    dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=8)),
            ("Liq same >$50k (12s)",   dict(liq_veto_usd=50000.0, liq_mode="same", liq_win=12)),
        ]:
            report_line(tag, ev6({**bkw, **lkw}, bcd), r6_nl)

    print("\n================ ROUND S18: EMPIRICAL TOKYO RTT & SUB-SECOND SNIPER PHASE (T.720s..T.890s) ================", flush=True)
    db_path = PROJ_DIR / "data" / "prod_readonly_snapshot" / "sanitized_db.json"
    if db_path.exists():
        raw = json.loads(db_path.read_text(encoding="utf-8"))
        placements = raw.get("bot_placements", [])
        rtts = [float(p["rtt_ms"]) for p in placements if p.get("engine") == "bot_1s" and p.get("rtt_ms") is not None and 20 <= float(p["rtt_ms"]) <= 1500]
        rtts = np.array(rtts, dtype=np.float64)
        if len(rtts) > 0:
            print(f"  Tokyo bot_1s RTT sample n={len(rtts)}: mean={rtts.mean():.1f}ms, P50={np.percentile(rtts,50):.1f}ms, "
                  f"P80={np.percentile(rtts,80):.1f}ms, P90={np.percentile(rtts,90):.1f}ms, P95={np.percentile(rtts,95):.1f}ms, P99={np.percentile(rtts,99):.1f}ms")
            p87 = float(np.percentile(rtts, 87))
            overhead = max(0.0, 130.0 - p87)
            lock_dist = rtts + overhead
            rng = np.random.default_rng(42)
            sim_lock = rng.choice(lock_dist, size=50000, replace=True) + rng.uniform(0.0, 20.0, size=50000)
            print(f"  Anchored lock-delay (T.870s -> ~87/13): P50={np.percentile(sim_lock,50):.1f}ms, P90={np.percentile(sim_lock,90):.1f}ms, P99={np.percentile(sim_lock,99):.1f}ms")
            print(f"  {'fire_ms':>8s} | {'InfoFrac':>8s} | {'P(lock<=+1s)':>13s} | {'P(spill +2s)':>12s} | Note")
            for fms in (720, 750, 780, 800, 820, 840, 850, 870, 890):
                land = fms + sim_lock
                p_in_1s = float(np.mean(land <= 1000.0))
                p_spill_2s = float(np.mean(land > 1000.0))
                note = "CURRENT V2.1 (87/13)" if fms == 870 else ("OPTIMAL JITTER-SAFE" if fms == 830 else ("HIGH-MARGIN" if fms == 820 else ("BALANCED" if fms == 840 else "")))
                print(f"  {fms:6d}ms | {fms/10.0:7.1f}% | {p_in_1s*100:12.2f}% | {p_spill_2s*100:11.2f}% | {note}")
    print(f"\nCompleted S17-S18 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
