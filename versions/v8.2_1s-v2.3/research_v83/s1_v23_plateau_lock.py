"""
1s V2.3 Round S25-S26 (STRICTLY SEALED DEV < 1798299812 ONLY!):
  - Round S25: Clean <= 5-DOF Plateau Optimization (`w_perp ~ 0.42..0.46` dead-center on plateau,
               unified multi-scale anti-chase `c_chase * 0.5 * (mom10_snr + r30_snr)`,
               `c_perp_ex`, `vol_exp_pow`) + FULL +-15% Structural & Operating-Point Perturbation
               across ALL 3 sealed Dev pools (ALL 111.9h 10 blk, RICH 40h 8 blk, 633-23.5h 6 blk)!
  - Round S26: Test 435-col 1m Options RR25 Skew / COIN-M Basis / Bybit Options (strictly shifted
               <= t - 60s causal!) on RICH-40h as an orthogonal macro-regime filter on 1s V2.3!
  - Round S27: Exact 80%+ Real Lock-In WR Sniper Frontier (ALL-111.9h & RICH-40h) with L% balance audit!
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
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from s1_v22_rounds_s10_s13 import build_extra633
from s1_v23_iterations import precompute_v23_physics
from vault_seal import build_exact_settlement_lookup, load_1m_435_dev_dataset, load_1s_dev_dataset, simulate_1s_5slot


def make_sigs_v23_clean(
    df: pd.DataFrame,
    vec: dict,
    ext: dict,
    v23: dict,
    x6: dict | None = None,
    *,
    w_perp: float = 0.44,          # Param 1 (other 3 weights scale proportionally from V2.1 0.34/0.24/0.14; w_oth=0.04)
    c_chase: float = 0.22,         # Param 2 (unified multi-scale anti-chase: 0.5*(mom10_snr + r30_snr))
    c_perp_ex: float = 0.20,       # Param 3 (Spot-Perp sync: -(ext_perp - bin_gap)/sig)
    vol_exp_pow: float = 0.35,     # Param 4 (Vol ignition: clip(rv30/rv300, 0.5, 2.0) ** p)
    liq_veto_usd: float = 0.0,     # Param 5 (Cross-exchange 10s climax veto, inherited from V2.2!)
    score_thr: float = 0.90,
    min_lead_bps: float = 8.0,
) -> list[dict]:
    """EXACTLY <= 5 structural parameters total vs V2.1 (exact mirror-antisymmetric, 0 lookahead!)."""
    # Proportional simplex weights (sum = 1.00, 0 extra DOF!)
    rem = 0.96 - w_perp
    # V2.2 base non-perp ratios: w_lead=0.12, w_med=0.20, w_prem=0.14 (sum=0.46)
    w_lead = rem * (0.12 / 0.46)
    w_med  = rem * (0.20 / 0.46)
    w_prem = rem * (0.14 / 0.46)
    w_oth  = 0.04

    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    sigs = []
    for a, oa in (("btc", "eth"), ("eth", "btc")):
        d = vec[a]
        e = ext[a]
        p = v23[a]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], np.nan)
        valid = d["base_valid"] & (d["n_live"] >= 5)

        def _snr(x):
            return np.clip(np.nan_to_num(x, nan=0.0) / np.where(valid, sig, 1.0), -8.0, 8.0)

        o_lr_raw = np.where(vec[oa]["base_valid"], vec[oa]["leaders"], np.nan)
        other_lr = np.nan_to_num(pd.Series(o_lr_raw).ffill().shift(1).to_numpy(dtype=np.float64), nan=0.0)

        chase_ms = 0.5 * (e["mom10_snr"] + p["r30_snr"])
        sc = (
            w_lead * _snr(d["leaders"])
            + w_med * _snr(d["shadow_med"])
            + w_perp * _snr(d["ext_perp"])
            + w_prem * _snr(d["prem_gap"])
            + w_oth * _snr(other_lr)
            - c_chase * chase_ms
            - c_perp_ex * p["perp_minus_bin_snr"]
        ) * (np.clip(p["vol_exp"], 0.5, 2.0) ** vol_exp_pow)

        sc = np.where(valid, sc, np.nan)
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (np.abs(sc) >= score_thr)
        if min_lead_bps > 0.0:
            ok &= ((sgn * d["lead_bps"]) >= min_lead_bps)
        if liq_veto_usd > 0.0 and x6 is not None and a in x6:
            l_same = np.where(sgn > 0.0, x6[a]["liq_b10"], x6[a]["liq_s10"])
            ok &= (l_same <= liq_veto_usd)

        for i in np.flatnonzero(ok):
            sigs.append({
                "ts_sec": int(ts[i]), "asset": a,
                "direction": "LONG" if sc[i] >= 0.0 else "SHORT",
                "horizon_m": 10, "score": float(sc[i]), "lead_bps": float(d["lead_bps"][i]),
            })
    sigs.sort(key=lambda x: (x["ts_sec"], -abs(x["score"])))
    return sigs


def eval_with_perturb(name, eval_fn, kw, cd, base_r, nb):
    r0 = eval_fn(kw, cd)
    w0 = float(r0["wru"])
    ev0 = float(r0["ev_day_u"])
    bw = sum(1 for a, b in zip(r0["blk_wru"], base_r["blk_wru"]) if np.isfinite(a) and np.isfinite(b) and a >= b - 1e-9)

    s_keys = ["w_perp", "c_chase", "c_perp_ex", "vol_exp_pow"]
    o_keys = ["score_thr", "min_lead_bps", "cd"]

    def _worst(keys):
        wdr, wtag, mwr = 0.0, "-", w0
        for k in keys:
            if k == "cd":
                for m in (0.85, 1.15):
                    wk = float(eval_fn(kw, int(round(cd * m)))["wru"])
                    if w0 - wk > wdr:
                        wdr, wtag = w0 - wk, f"cd*{m:.2f}"
                    mwr = min(mwr, wk)
            else:
                v0 = kw.get(k, 0.0)
                if v0 == 0.0:
                    continue
                for m in (0.85, 1.15):
                    kw2 = dict(kw)
                    kw2[k] = round(v0 * m, 4)
                    wk = float(eval_fn(kw2, cd)["wru"])
                    if w0 - wk > wdr:
                        wdr, wtag = w0 - wk, f"{k}*{m:.2f}"
                    mwr = min(mwr, wk)
        return wdr, wtag, mwr

    sdr, stag, smwr = _worst(s_keys)
    odr, otag, omwr = _worst(o_keys)
    print(f"  {name:42s} | n={r0['n']:3d}({r0['per_day']:4.1f}/d L{r0['long_pct']:4.1f}%) "
          f"| +1s:{r0['wr1']:5.1f}% +2s:{r0['wr2']:5.1f}% | UNB:{w0:5.2f}%({w0-base_r['wru']:+5.2f}%) EV:{ev0:+6.1f}({ev0-base_r['ev_day_u']:+5.1f}) "
          f"| blk>={bw:2d}/{nb} | S15={sdr:+5.2f}%({stag:13s}) O15={odr:+5.2f}%({otag:13s})", flush=True)
    return r0, sdr, odr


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

    pools = {}
    for name, df, nb, use_x6 in (("ALL-111.9h", df_all, 10, False), ("RICH-40h", df_rich, 8, True), ("633-23.5h", df_633, 6, True)):
        vec = compute_dynamic_v2_vectorized(df)
        ext = precompute_rich_1s_features(df, vec, None)
        v23 = precompute_v23_physics(df, vec, ext)
        x6 = build_extra633(df, vec) if use_x6 else None
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
        pools[name] = (df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb)

    def make_ev(pname):
        df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools[pname]
        def _fn(kw, cd=120):
            kw2 = dict(kw)
            if x6 is not None and "liq_veto_usd" not in kw2:
                kw2["liq_veto_usd"] = 50000.0
            return simulate_1s_5slot(make_sigs_v23_clean(df, vec, ext, v23, x6, **kw2), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=cd, n_blocks=nb)
        return _fn, nb

    evA, nbA = make_ev("ALL-111.9h")
    evR, nbR = make_ev("RICH-40h")
    ev6, nb6 = make_ev("633-23.5h")

    # Exact V2.2-C7 baseline via clean helper (`c_perp_ex=0, vol_exp_pow=0, w_perp=0.50, c_chase=0.24` wait - use exact V2.2!)
    from s1_v23_iterations import make_sigs_v23
    def base_eval(pname):
        df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools[pname]
        kw = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0, liq_veto_usd=(50000.0 if x6 is not None else 0.0))
        return simulate_1s_5slot(make_sigs_v23(df, vec, ext, v23, x6, **kw), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=nb)

    bA, bR, b6 = base_eval("ALL-111.9h"), base_eval("RICH-40h"), base_eval("633-23.5h")

    cands = [
        ("C1: wp=.42 ch=.22 pEx=.20 vp=.35 (.85/8)", dict(w_perp=0.42, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0), 120),
        ("C2: wp=.44 ch=.22 pEx=.20 vp=.35 (.85/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0), 120),
        ("C3: wp=.44 ch=.22 pEx=.20 vp=.35 (.90/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C4: wp=.44 ch=.22 pEx=.20 vp=.35 (.95/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.95, min_lead_bps=8.0), 120),
        ("C5: wp=.42 ch=.22 pEx=.20 vp=.35 (.90/8)", dict(w_perp=0.42, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C6: wp=.42 ch=.22 pEx=.15 vp=.35 (.90/8)", dict(w_perp=0.42, c_chase=0.22, c_perp_ex=0.15, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C7: wp=.44 ch=.22 pEx=.15 vp=.30 (.90/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.15, vol_exp_pow=0.30, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C8: wp=.46 ch=.22 pEx=.20 vp=.35 (.90/8)", dict(w_perp=0.46, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C9: wp=.48 ch=.22 pEx=.20 vp=.35 (.90/8)", dict(w_perp=0.48, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0), 120),
        ("C10:wp=.44 ch=.22 pEx=.20 vp=.35 (1.00/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.00, min_lead_bps=8.0), 120),
        ("C11:wp=.44 ch=.22 pEx=.20 vp=.35 (1.10/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.10, min_lead_bps=8.0), 120),
        ("C12:wp=.44 ch=.22 pEx=.20 vp=.35 (1.25/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.25, min_lead_bps=8.0), 120),
        ("C13:wp=.44 ch=.22 pEx=.20 vp=.35 (1.40/8)", dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=1.40, min_lead_bps=8.0), 120),
    ]

    print("================ ROUND S25A: CLEAN <=5-DOF PLATEAU ON ALL-111.9h (10 PURGED BLOCKS) ================", flush=True)
    print(f"  BASE V2.2-C7: n={bA['n']} ({bA['per_day']:.1f}/d L{bA['long_pct']:.1f}%) UNB:{bA['wru']:.2f}% EV:{bA['ev_day_u']:+.1f}U/d")
    for name, kw, cd in cands:
        eval_with_perturb(name, evA, kw, cd, bA, nbA)

    print("\n================ ROUND S25B: CLEAN <=5-DOF PLATEAU ON RICH-40h (8 PURGED BLOCKS + LIQ50k) ================", flush=True)
    print(f"  BASE V2.2-C7: n={bR['n']} ({bR['per_day']:.1f}/d L{bR['long_pct']:.1f}%) UNB:{bR['wru']:.2f}% EV:{bR['ev_day_u']:+.1f}U/d")
    for name, kw, cd in cands:
        eval_with_perturb(name, evR, kw, cd, bR, nbR)

    print("\n================ ROUND S25C: SAME CANDIDATES ON 633-23.5h (+LIQ50k) ================", flush=True)
    report_line("BASE V2.2-C7", b6)
    for name, kw, cd in cands:
        report_line(name, ev6(kw, cd), b6)

    # Round S26: Test 435-col 1m Options RR25 Skew / COIN-M Basis / Bybit Options (strictly <= t - 60s causal!) on RICH-40h!
    print("\n================ ROUND S26: 435-COL 1m OPTIONS SKEW / COIN-M BASIS ANATOMY ON RICH-40h ================", flush=True)
    df_l2, _ = load_1m_435_dev_dataset()
    print(f"  Loaded 1m 435-col dev: {len(df_l2)} rows, {len(df_l2.columns)} cols, span={pd.Timestamp(df_l2['ts_sec'].min(), unit='s', tz='UTC')} .. {pd.Timestamp(df_l2['ts_sec'].max(), unit='s', tz='UTC')}", flush=True)
    l2_ts = df_l2["ts_sec"].to_numpy(dtype=np.int64)
    opt_cols = [c for c in df_l2.columns if any(k in c for k in ("rr25", "atm_iv", "bf10", "cm_perp_prem", "cm_q1_basis", "pc_vol", "byb_opt"))]
    print(f"  Found {len(opt_cols)} options/basis cols, sample: {opt_cols[:12]}", flush=True)

    df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools["RICH-40h"]
    c3_kw = {**cands[2][1], "liq_veto_usd": 50000.0}
    r_c3 = simulate_1s_5slot(make_sigs_v23_clean(df, vec, ext, v23, x6, **c3_kw), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=0)
    rows = []
    for tr in r_c3["trades"]:
        # Strictly causal: ONLY read 1m snapshot with l2_ts <= tr["ts_sec"] - 60!
        pos = int(np.searchsorted(l2_ts, tr["ts_sec"] - 60, side="right")) - 1
        if pos < 0 or (tr["ts_sec"] - int(l2_ts[pos])) > 300:
            continue
        a = tr["asset"]
        sgn = 1.0 if tr["direction"] == "LONG" else -1.0
        row = {"wu": tr["wu"], "slip1": tr["slip1_bp"]}
        for suf, is_odd in (
            ("opt_near_atm_iv", False), ("opt_near_rr25_skew", True), ("opt_near_bf10_tail", False),
            ("byb_opt_near_atm_iv", False), ("byb_opt_near_rr25_skew", True),
            ("cm_perp_prem", True), ("cm_q1_basis", True),
        ):
            cn = f"{a}_{suf}"
            if cn in df_l2.columns:
                v = float(df_l2.iloc[pos][cn])
                if np.isfinite(v):
                    row[suf] = (sgn * v) if is_odd else v
        rows.append(row)
    if rows:
        odf = pd.DataFrame(rows)
        print(f"  Matched {len(odf)} C3 trades with 1m 435-col options/basis (causal <= t-60s, UNB={odf['wu'].mean()*100:.2f}%):")
        for k in [c for c in odf.columns if c not in ("wu", "slip1")]:
            sub = odf.dropna(subset=[k])
            if len(sub) < 16 or sub[k].std() < 1e-9:
                continue
            med = sub[k].median()
            g1, g2 = sub[sub[k] <= med], sub[sub[k] > med]
            if len(g1) >= 8 and len(g2) >= 8:
                print(f"    {k:24s} | <=med: {g1['wu'].mean()*100:5.1f}% (n={len(g1):2d}) | >med: {g2['wu'].mean()*100:5.1f}% (n={len(g2):2d}) | spread={(g2['wu'].mean()-g1['wu'].mean())*100:+6.2f}%")

    print(f"\nCompleted S25-S26 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
