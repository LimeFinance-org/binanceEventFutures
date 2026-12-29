"""
1s V2.2 Rounds S14-S16:
  - Round S14: TRUE volume-weighted 6-exchange active taker flow (`sum(flow1s * qv1s) / sum(qv1s)`)
               separating Spot Real Flow (Binance Spot + USDC + CB-USD + Bybit Spot + OKX Spot) vs
               Perp Flow (Binance Fut + Bybit Perp + OKX Perp + Gate Perp), plus Flow-Surge Burstiness!
  - Round S15: Ultra-Near L2 Wall Asymmetry (Binance `bid005/ask005`, `bid010/ask010`, `bbo_imb`,
               Bybit 200-lvl `top5/top20`, Gate `top5`) & Venue Freshness (`age_ms` / `spread_bps`) Gate.
  - Round S16: Broad Flat Plateau Selection & Strict +-15% Perturbation (`<= 0.80%`) + >=80% Block Consistency
               across ALL 111.9h (10 purged blocks), RICH 40h (8 purged blocks), and 633-DEV (8 purged blocks)!
"""

from __future__ import annotations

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
from s1_v22_rounds_s10_s13 import build_extra633, make_sigs_v22_clean
from vault_seal import (
    build_exact_settlement_lookup,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


def compute_true_vw_flow_and_l2(df: pd.DataFrame) -> dict:
    """Compute TRUE volume-weighted signed taker orderflow (`flow1s * qv1s`) and L2 wall ratios (100% causal & ODD)."""
    n = len(df)
    out = {}
    for a in ("btc", "eth"):
        def _g(c):
            return df[c].to_numpy(dtype=np.float64) if c in df.columns else np.zeros(n, dtype=np.float64)

        def _vw_imb(pairs: list[tuple[str, str]], win: int) -> tuple[np.ndarray, np.ndarray]:
            num = np.zeros(n, dtype=np.float64)
            den = np.zeros(n, dtype=np.float64)
            for fc, qc in pairs:
                if fc in df.columns and qc in df.columns:
                    f = np.nan_to_num(df[fc].to_numpy(dtype=np.float64), nan=0.0)
                    q = np.nan_to_num(df[qc].to_numpy(dtype=np.float64), nan=0.0)
                    num += f * q
                    den += q
            rn = pd.Series(num).rolling(win, min_periods=1).sum().to_numpy(dtype=np.float64)
            rd = pd.Series(den).rolling(win, min_periods=1).sum().to_numpy(dtype=np.float64)
            imb = np.where(rd > 1e3, np.clip(rn / np.maximum(rd, 1.0), -1.0, 1.0), 0.0)
            return imb, rn

        spot_pairs = [
            (f"{a}_spot_flow1s", f"{a}_spot_qv1s"),
            (f"{a}_usdc_flow1s", f"{a}_usdc_qv1s"),
            (f"{a}_cb_usd_flow1s", f"{a}_cb_usd_qv1s"),
            (f"{a}_byb_flow1s", f"{a}_byb_qv1s"),
            (f"{a}_okx_flow1s", f"{a}_okx_qv1s"),
        ]
        perp_pairs = [
            (f"{a}_fut_flow1s", f"{a}_fut_qv1s"),
            (f"{a}_byb_perp_flow1s", f"{a}_byb_perp_qv1s"),
            (f"{a}_okx_perp_flow1s", f"{a}_okx_perp_qv1s"),
            (f"{a}_gate_perp_flow1s", f"{a}_gate_perp_qv1s"),
        ]
        sp_imb5, sp_usd5 = _vw_imb(spot_pairs, 5)
        sp_imb15, sp_usd15 = _vw_imb(spot_pairs, 15)
        pr_imb5, pr_usd5 = _vw_imb(perp_pairs, 5)
        bin_sp_imb5, _ = _vw_imb([(f"{a}_spot_flow1s", f"{a}_spot_qv1s"), (f"{a}_usdc_flow1s", f"{a}_usdc_qv1s")], 5)
        bin_fut_imb5, _ = _vw_imb([(f"{a}_fut_flow1s", f"{a}_fut_qv1s")], 5)
        cb_imb15, _ = _vw_imb([(f"{a}_cb_usd_flow1s", f"{a}_cb_usd_qv1s")], 15)

        # Ultra-near L2 walls (ODD in [-1, 1])
        b005, a005 = _g(f"{a}_bid005"), _g(f"{a}_ask005")
        b010, a010 = _g(f"{a}_bid010"), _g(f"{a}_ask010")
        l2_005 = np.where((b005 + a005) > 0, (b005 - a005) / np.maximum(b005 + a005, 1.0), 0.0)
        l2_010 = np.where((b010 + a010) > 0, (b010 - a010) / np.maximum(b010 + a010, 1.0), 0.0)
        bbo_imb = np.nan_to_num(_g(f"{a}_bbo_imb"), nan=0.0)

        # Max spread across 4 core venues (EVEN!)
        sps = np.column_stack([np.nan_to_num(_g(f"{a}_{v}_spread_bps"), nan=0.0) for v in ("bin", "byb", "okx", "cb_usd")])
        max_sp4 = np.max(sps, axis=1)

        out[a] = {
            "sp_imb5": sp_imb5, "sp_imb15": sp_imb15, "pr_imb5": pr_imb5,
            "sp_minus_pr5": sp_imb5 - pr_imb5,
            "bin_sp_imb5": bin_sp_imb5, "bin_fut_imb5": bin_fut_imb5, "cb_imb15": cb_imb15,
            "l2_005": l2_005, "l2_010": l2_010, "bbo_imb": bbo_imb, "max_sp4": max_sp4,
        }
    return out


def eval_with_vw(df, vec, ext, x6, vw, idx_map, s_ts, e_ts, n_blk, base_kw, cd=120,
                 c_sp5=0.0, c_pr5=0.0, c_sp_pr=0.0, c_cb15=0.0, c_l2_005=0.0, c_bbo=0.0,
                 veto_opp_spot=False, max_sp4_cap=999.0):
    # Inject custom score term into x6['spot_flow_tanh'] cleanly or compute directly
    x6_mod = {a: dict(x6[a]) for a in ("btc", "eth")}
    for a in ("btc", "eth"):
        v = vw[a]
        bonus = (
            c_sp5 * v["sp_imb5"]
            + c_pr5 * v["pr_imb5"]
            + c_sp_pr * v["sp_minus_pr5"]
            + c_cb15 * v["cb_imb15"]
            + c_l2_005 * v["l2_005"]
            + c_bbo * v["bbo_imb"]
        )
        x6_mod[a]["spot_flow_tanh"] = bonus

    kw = dict(base_kw, c_spot_flow=1.0)
    sigs = make_sigs_v22_clean(df, vec, ext, x6_mod, **kw)
    if veto_opp_spot or max_sp4_cap < 500.0:
        ts_to_i = {int(t): i for i, t in enumerate(df["ts_sec"].to_numpy(dtype=np.int64))}
        filt = []
        for s in sigs:
            i = ts_to_i[s["ts_sec"]]
            a = s["asset"]
            sgn = 1.0 if s["direction"] == "LONG" else -1.0
            if veto_opp_spot and (sgn * vw[a]["sp_imb5"][i]) < -0.25:
                continue
            if max_sp4_cap < 500.0 and vw[a]["max_sp4"][i] > max_sp4_cap:
                continue
            filt.append(s)
        sigs = filt
    return simulate_1s_5slot(sigs, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=cd, n_blocks=n_blk)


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
    vw_r = compute_true_vw_flow_and_l2(df_rich)
    idx_r = build_exact_settlement_lookup(df_rich)
    s_r, e_r = int(df_rich["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    vec_6 = compute_dynamic_v2_vectorized(df_633)
    ext_6 = precompute_rich_1s_features(df_633, vec_6, None)
    x6_6 = build_extra633(df_633, vec_6)
    vw_6 = compute_true_vw_flow_and_l2(df_633)
    idx_6 = build_exact_settlement_lookup(df_633)
    s_6, e_6 = int(df_633["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1

    print("=== TRUE VW FLOW DIAGNOSTICS (633-DEV) ===")
    for k in ("sp_imb5", "pr_imb5", "cb_imb15", "l2_005", "bbo_imb", "max_sp4"):
        arr = vw_6["btc"][k]
        print(f"  btc {k:10s}: mean={arr.mean():+.3f} std={arr.std():.3f} p95_abs={np.percentile(np.abs(arr),95):.3f}")

    base_v22 = dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, liq_veto_usd=50000.0, score_thr=0.75, min_lead_bps=8.0)

    print("\n================ ROUND S14-S15: TRUE VW 6-EXCH FLOW & L2 WALLS (RICH 40h & 633-DEV 23.5h) ================", flush=True)
    for pname, dfx, vecx, extx, x6x, vwx, idxx, sx, ex, nb in [
        ("RICH-40h", df_rich, vec_r, ext_r, x6_r, vw_r, idx_r, s_r, e_r, 8),
        ("633-23.5h", df_633, vec_6, ext_6, x6_6, vw_6, idx_6, s_6, e_6, 8),
    ]:
        print(f"\n-- [{pname}] Base = Perp44+binEx(.15)+ch(.12)+LiqVeto(50k) (.75/8 c120) --")
        rb = eval_with_vw(dfx, vecx, extx, x6x, vwx, idxx, sx, ex, nb, base_v22, cd=120)
        report_line("BASE V2.2-core+Liq50k", rb)
        for tag, kw in [
            ("S14a: + 5-Exch Spot VW Flow5 (c=0.12)",    dict(c_sp5=0.12)),
            ("S14b: + 5-Exch Spot VW Flow5 (c=0.20)",    dict(c_sp5=0.20)),
            ("S14c: + 4-Exch Perp VW Flow5 (c=0.12)",    dict(c_pr5=0.12)),
            ("S14d: + Spot-minus-Perp Flow5 (c=0.15)",   dict(c_sp_pr=0.15)),
            ("S14e: + CB-USD Institutional Flow15(.12)", dict(c_cb15=0.12)),
            ("S14f: + Veto Opposing Spot Flow (<-0.25)", dict(veto_opp_spot=True)),
            ("S15a: + Binance +-5bp L2 Wall (c=0.12)",   dict(c_l2_005=0.12)),
            ("S15b: + Binance Fut BBO Imb (c=0.10)",     dict(c_bbo=0.10)),
            ("S15c: + Max Spread4 Cap (<= 3.0bp)",       dict(max_sp4_cap=3.0)),
            ("S15d: + SpotFlow(.12) + VetoOppSpot",      dict(c_sp5=0.12, veto_opp_spot=True)),
        ]:
            r = eval_with_vw(dfx, vecx, extx, x6x, vwx, idxx, sx, ex, nb, base_v22, cd=120, **kw)
            report_line(tag, r, rb)

    # ---- ROUND S16: Broad Flat Plateau Search & Strict +-15% Perturbation Gate on ALL 111.9h! ----
    print("\n================ ROUND S16: BROAD FLAT PLATEAU SEARCH & +-15% GATE ON ALL 111.9h ================", flush=True)
    v21_kw = dict(w_lead=0.34, w_med=0.24, w_perp=0.24, w_prem=0.14, w_oth=0.04, c_chase10=0.0, score_thr=0.70, min_lead_bps=10.0)
    bA = simulate_1s_5slot(make_sigs_v22_clean(df_all, vec_all, ext_all, None, **v21_kw), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=180, n_blocks=10)
    report_line("ALL 111.9h BASE V2.1 (.70/10 c180)", bA)

    # Test clean 3-parameter Perp-Led NetEdge across grid of (score_thr, min_lead_bps, cd) to find the FLATTEST plateau where MaxDrop <= 0.80%!
    cands = [
        ("P1: Perp50 ch=.12 .70/9  c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.70, min_lead_bps=9.0), 180),
        ("P2: Perp50 ch=.12 .70/8  c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.70, min_lead_bps=8.0), 180),
        ("P3: Perp50 ch=.12 .72/9  c180", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.72, min_lead_bps=9.0), 180),
        ("P4: Perp50 ch=.12 .72/8  c120", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.72, min_lead_bps=8.0), 120),
        ("P5: Perp44+bEx.15 ch=.12 .70/9 c180", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.70, min_lead_bps=9.0), 180),
        ("P6: Perp44+bEx.15 ch=.12 .72/9 c180", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.72, min_lead_bps=9.0), 180),
        ("P7: Perp44+bEx.15 ch=.12 .70/8 c120", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.70, min_lead_bps=8.0), 120),
        ("P8: Perp50 ch=.12 .65/8  c120", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.65, min_lead_bps=8.0), 120),
        ("P9: Perp50 ch=.12 .65/7  c90 (HiVol)", dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, c_chase10=0.12, score_thr=0.65, min_lead_bps=7.0), 90),
    ]
    for cname, kw, cd in cands:
        rb = simulate_1s_5slot(make_sigs_v22_clean(df_all, vec_all, ext_all, None, **kw), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
        pwrs = []
        plist = [k for k in ("score_thr", "min_lead_bps", "w_perp", "c_chase10", "c_bin_excess") if kw.get(k, 0.0) > 0]
        worst_p = ""
        worst_wr = 999.0
        for p in plist + ["cd"]:
            for mult in (0.85, 1.15):
                kw2 = dict(kw)
                cd2 = cd
                if p == "cd": cd2 = int(round(cd * mult))
                elif p == "w_perp":
                    wp2 = kw["w_perp"] * mult
                    rem = 0.96 - wp2
                    old_rem = kw["w_lead"] + kw["w_med"] + kw["w_prem"]
                    kw2["w_perp"] = wp2
                    for q in ("w_lead", "w_med", "w_prem"):
                        kw2[q] = kw[q] * rem / old_rem
                else:
                    kw2[p] = round(kw[p] * mult, 4)
                rp = simulate_1s_5slot(make_sigs_v22_clean(df_all, vec_all, ext_all, None, **kw2), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd2, n_blocks=10)
                pwrs.append(rp["wru"])
                if rp["wru"] < worst_wr:
                    worst_wr = rp["wru"]
                    worst_p = f"{p}x{mult:.2f}"
        md = rb["wru"] - worst_wr
        bw = sum(1 for a, b in zip(rb["blk_wru"], bA["blk_wru"]) if np.isfinite(a) and np.isfinite(b) and a >= b - 1e-9)
        be = sum(1 for a, b in zip(rb["blk_evu"], bA["blk_evu"]) if a > b + 1e-9)
        print(
            f"  {cname:38s} | {rb['per_day']:5.1f}/d L{rb['long_pct']:4.1f}% | +1s:{rb['wr1']:5.1f}%({rb['slip1_bp']:+4.1f}bp) | "
            f"UNB:{rb['wru']:5.2f}% ({rb['wru']-bA['wru']:+5.2f}%) EV:{rb['ev_day_u']:+6.1f}U/d (ev>{be}/10 wr>={bw}/10) | "
            f"+-15% min={worst_wr:5.2f}% ({worst_p:15s}) drop={md:+.2f}% PASS={md<=0.80}",
            flush=True,
        )

    print(f"\nCompleted S14-S16 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
