"""
1s V2.3 Rounds S23-S24 (STRICTLY SEALED DEV < 1798299812 ONLY!):
  1. Apples-to-Apples Per-Parameter +-15% Perturbation Audit: BASE V2.2-C7 vs V2.3 candidates,
     explicitly separating STRUCTURAL parameters (vol_exp_pow, c_perp_ex, c_chase30, w_perp, c_chase10)
     from OPERATING-POINT thresholds (score_thr, min_lead_bps, cd)!
  2. Round S23: Test 5 genuinely NEW orthogonal physical mechanisms on ALL-111.9h & RICH-40h:
     - U1: Multi-Venue Sign Consensus Breadth (`agree_frac`, strictly EVEN)
     - U2: Dual-Perp Unanimity (`min_2perp_bp` & `perp_disp` penalty, strictly EVEN)
     - U3: 10m (80%) vs 30m (85%) Horizon Routing on V2.3 signals
     - U4: Fresh Onset / Acceleration (`d_score_1s > 0`, `|sc[t-1]| < thr`, `d_perp_1s`, `d_med_1s`)
     - U5: Complete 633-column Microstructure Forensic Scan on RICH-40h & 633-23.5h
           (L2 near-book walls, Binance fut/spot/USDC flow, Bybit 200L OB & perp flow, CB USD flow, Kraken, spread, age_ms)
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
from s1_v23_iterations import make_sigs_v23, precompute_v23_physics
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


def per_param_perturb(name: str, eval_fn, kw: dict, cd: int, struct_keys: list[str], op_keys: list[str]):
    r0 = eval_fn(kw, cd)
    w0 = float(r0["wru"])
    ev0 = float(r0["ev_day_u"])

    def _sweep(keys):
        worst_dr, worst_tag, details = 0.0, "-", []
        for k in keys:
            if k == "cd":
                for mult in (0.85, 1.15):
                    wk = float(eval_fn(kw, int(round(cd * mult)))["wru"])
                    dr = w0 - wk
                    details.append(f"cd*{mult:.2f}:{dr:+.2f}%")
                    if dr > worst_dr:
                        worst_dr, worst_tag = dr, f"cd*{mult:.2f}"
            else:
                v0 = kw.get(k, 0.0)
                if v0 == 0.0:
                    continue
                for mult in (0.85, 1.15):
                    kw2 = dict(kw)
                    vn = round(v0 * mult, 4)
                    kw2[k] = vn
                    if k == "w_perp":
                        rem = 0.96 - vn
                        old_rem = kw.get("w_lead", 0.12) + kw.get("w_med", 0.20) + kw.get("w_prem", 0.14)
                        for q, dv in (("w_lead", 0.12), ("w_med", 0.20), ("w_prem", 0.14)):
                            kw2[q] = kw.get(q, dv) * rem / old_rem
                    wk = float(eval_fn(kw2, cd)["wru"])
                    dr = w0 - wk
                    details.append(f"{k}*{mult:.2f}:{dr:+.2f}%")
                    if dr > worst_dr:
                        worst_dr, worst_tag = dr, f"{k}*{mult:.2f}"
        return worst_dr, worst_tag, details

    s_dr, s_tag, s_det = _sweep(struct_keys)
    o_dr, o_tag, o_det = _sweep(op_keys)
    print(f"  {name:34s} | UNB:{w0:5.2f}% EV:{ev0:+6.1f} | STRUCT_drop={s_dr:+5.2f}%({s_tag:14s}) | OP_drop={o_dr:+5.2f}%({o_tag:15s})", flush=True)
    print(f"     Struct details: {'  '.join(s_det)}", flush=True)
    print(f"     Op     details: {'  '.join(o_det)}", flush=True)


def precompute_u1_u4(df: pd.DataFrame, vec: dict, ext: dict, v23: dict) -> dict:
    """Strictly causal (<= t) & mirror-symmetric extra features for U1..U4."""
    out = {}
    venues = ("bin", "byb", "okx", "cb_usd", "gate", "kc", "bg", "mexc", "byb_perp", "okx_perp")
    for a in ("btc", "eth"):
        idx = np.maximum(df[f"{a}_idx"].to_numpy(dtype=np.float64), 1e-9)
        gaps = {}
        for v in venues:
            col = f"{a}_{v}_mid"
            if col not in df.columns:
                continue
            px = df[col].to_numpy(dtype=np.float64)
            ok = np.isfinite(px) & (px > 0)
            lr = np.where(ok, np.log(np.where(ok, px, 1.0) / idx), np.nan)
            b = pd.Series(lr).ewm(span=600, min_periods=20).mean().shift(1).fillna(0.0).to_numpy()
            gaps[v] = lr - b

        # Count venues with gap > +1bp vs < -1bp (ODD / EVEN)
        n_pos = np.zeros(len(df), dtype=np.float64)
        n_neg = np.zeros(len(df), dtype=np.float64)
        n_tot = np.zeros(len(df), dtype=np.float64)
        for v, g in gaps.items():
            fin = np.isfinite(g)
            n_tot += fin
            n_pos += fin & (g > 1e-4)
            n_neg += fin & (g < -1e-4)
        pos_frac = n_pos / np.maximum(n_tot, 1.0)
        neg_frac = n_neg / np.maximum(n_tot, 1.0)

        g_bp = gaps.get("byb_perp", np.full(len(df), np.nan))
        g_op = gaps.get("okx_perp", np.full(len(df), np.nan))
        perp_disp_bp = np.where(np.isfinite(g_bp) & np.isfinite(g_op), np.abs(g_bp - g_op) * 10000.0, 0.0)
        d_med_1s_bp = pd.Series(np.nan_to_num(vec[a]["shadow_med"], nan=0.0)).diff(1).fillna(0.0).to_numpy() * 10000.0

        # Also check V23-7 raw score series & 1s delta for fresh onset / acceleration!
        d = vec[a]
        e = ext[a]
        p = v23[a]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], np.nan)
        valid = d["base_valid"] & (d["n_live"] >= 5)
        def _snr(x):
            return np.clip(np.nan_to_num(x, nan=0.0) / np.where(valid, sig, 1.0), -8.0, 8.0)
        oa = "eth" if a == "btc" else "btc"
        o_lr_raw = np.where(vec[oa]["base_valid"], vec[oa]["leaders"], np.nan)
        other_lr = np.nan_to_num(pd.Series(o_lr_raw).ffill().shift(1).to_numpy(dtype=np.float64), nan=0.0)
        sc_raw = (
            0.12 * _snr(d["leaders"]) + 0.20 * _snr(d["shadow_med"]) + 0.50 * _snr(d["ext_perp"])
            + 0.14 * _snr(d["prem_gap"]) + 0.04 * _snr(other_lr)
            - 0.12 * e["mom10_snr"] - 0.10 * p["r30_snr"] - 0.20 * p["perp_minus_bin_snr"]
        ) * (np.clip(p["vol_exp"], 0.5, 2.0) ** 0.35)
        sc_raw = np.where(valid, sc_raw, np.nan)
        sc_prev1 = pd.Series(sc_raw).shift(1).to_numpy()
        sc_prev2 = pd.Series(sc_raw).shift(2).to_numpy()

        out[a] = {
            "pos_frac": pos_frac, "neg_frac": neg_frac,
            "g_bp_bp": np.nan_to_num(g_bp, nan=0.0) * 10000.0,
            "g_op_bp": np.nan_to_num(g_op, nan=0.0) * 10000.0,
            "perp_disp_bp": perp_disp_bp,
            "d_med_1s_bp": d_med_1s_bp,
            "sc_raw": sc_raw, "sc_prev1": sc_prev1, "sc_prev2": sc_prev2,
        }
    return out


def scan_633_microstructure(df: pd.DataFrame, vec: dict, ext: dict, v23: dict, x6: dict, idx_map: dict, s_ts: int, e_ts: int, label: str):
    """Forensic scan of ALL rich/633-column microstructure fields inside V23-7 signals (thr=0.75/8)."""
    kw = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04,
              c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35,
              score_thr=0.75, min_lead_bps=8.0, liq_veto_usd=50000.0)
    sigs = make_sigs_v23(df, vec, ext, v23, x6, **kw)
    res = simulate_1s_5slot(sigs, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=0)
    ts_to_i = {int(t): i for i, t in enumerate(df["ts_sec"].to_numpy(dtype=np.int64))}
    cols_set = set(df.columns)

    # Precompute causal rolling 5s/10s aggregates of rich columns
    cache = {}
    for a in ("btc", "eth"):
        c = {}
        idx = np.maximum(df[f"{a}_idx"].to_numpy(dtype=np.float64), 1e-9)
        def _col(name):
            return df[name].to_numpy(dtype=np.float64) if name in cols_set else None
        # 1. Binance Futures & Spot 1s active flow (5s sum, ODD!)
        for fn in ("fut_flow1s", "spot_flow1s", "usdc_flow1s", "byb_perp_flow1s", "byb_spot_flow1s", "cb_usd_flow1s"):
            arr = _col(f"{a}_{fn}")
            if arr is not None:
                c[f"{fn}_5s"] = pd.Series(np.nan_to_num(arr, nan=0.0)).rolling(5, min_periods=1).sum().to_numpy()
        # 2. Near-book L2 imbalance (ODD!)
        for bn in ("bbo_imb", "byb_perp_ob_imb5", "byb_perp_ob_imb20", "byb_spot_ob_imb5", "bin_imb", "byb_perp_imb", "okx_perp_imb", "cb_usd_imb", "usdc_imb"):
            arr = _col(f"{a}_{bn}")
            if arr is not None:
                c[bn] = np.nan_to_num(arr, nan=0.0)
        # 3. Near-book ±5bp / ±10bp wall imbalance (ODD!)
        for suf in ("005", "010"):
            b_arr, a_arr = _col(f"{a}_bid{suf}"), _col(f"{a}_ask{suf}")
            if b_arr is not None and a_arr is not None:
                c[f"bin_wall_{suf}"] = (b_arr - a_arr) / np.maximum(b_arr + a_arr, 1.0)
        # 4. USDC / FDUSD / Kraken spot gap vs idx (ODD!)
        for vn in ("usdc_eq_mid", "fdusd_eq_mid", "krk_usd_mid", "byb_usdc_eq_mid"):
            arr = _col(f"{a}_{vn}")
            if arr is not None:
                ok = np.isfinite(arr) & (arr > 0)
                lr = np.where(ok, np.log(np.where(ok, arr, 1.0) / idx), np.nan)
                b = pd.Series(lr).ewm(span=600, min_periods=20).mean().shift(1).fillna(0.0).to_numpy()
                c[f"{vn}_gap_bp"] = np.nan_to_num(lr - b, nan=0.0) * 10000.0
        # 5. Spread & staleness (EVEN!)
        for sn in ("fut_spread_bps", "bin_spread_bps", "byb_perp_spread_bps", "bin_age_ms", "byb_perp_age_ms", "cb_usd_age_ms"):
            arr = _col(f"{a}_{sn}")
            if arr is not None:
                c[sn] = np.nan_to_num(arr, nan=0.0)
        cache[a] = c

    rows = []
    even_fields = {"fut_spread_bps", "bin_spread_bps", "byb_perp_spread_bps", "bin_age_ms", "byb_perp_age_ms", "cb_usd_age_ms"}
    for tr in res["trades"]:
        i = ts_to_i[tr["ts_sec"]]
        a = tr["asset"]
        sgn = 1.0 if tr["direction"] == "LONG" else -1.0
        row = {"wu": tr["wu"], "w1": tr["w1"], "slip1": tr["slip1_bp"]}
        for k, arr in cache[a].items():
            val = float(arr[i])
            row[k] = val if k in even_fields else (sgn * val)
        rows.append(row)
    tdf = pd.DataFrame(rows)
    print(f"\n================ ROUND S23-U5: 633-COL MICROSTRUCTURE FORENSIC SCAN [{label}] (n={len(tdf)}, UNB={res['wru']:.2f}%) ================", flush=True)
    print(f"  {'Micro Feature':24s} | {'Low 50% (<=med)':26s} | {'High 50% (>med)':26s} | Spread(Hi-Lo)")
    for k in sorted([c for c in tdf.columns if c not in ("wu", "w1", "slip1")]):
        v = tdf[k].to_numpy()
        if np.nanstd(v) < 1e-9 or (v == 0).mean() > 0.70:
            continue
        med = np.nanmedian(v)
        g1 = tdf[v <= med]
        g2 = tdf[v > med]
        if len(g1) < 8 or len(g2) < 8:
            continue
        sp = (g2["wu"].mean() - g1["wu"].mean()) * 100.0
        print(f"  {k:24s} | {g1['wu'].mean()*100:5.1f}% (n={len(g1):3d} sl={g1['slip1'].mean():+4.1f}) "
              f"| {g2['wu'].mean()*100:5.1f}% (n={len(g2):3d} sl={g2['slip1'].mean():+4.1f}) | {sp:+6.2f}%", flush=True)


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
        u14 = precompute_u1_u4(df, vec, ext, v23)
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
        pools[name] = (df, vec, ext, v23, x6, u14, idx_map, s_ts, e_ts, nb)

    def make_ev(pname):
        df, vec, ext, v23, x6, u14, idx_map, s_ts, e_ts, nb = pools[pname]
        def _fn(kw, cd=120):
            kw2 = dict(kw)
            if x6 is not None and "liq_veto_usd" not in kw2:
                kw2["liq_veto_usd"] = 50000.0
            return simulate_1s_5slot(make_sigs_v23(df, vec, ext, v23, x6, **kw2), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=cd, n_blocks=nb)
        return _fn

    evA = make_ev("ALL-111.9h")
    evR = make_ev("RICH-40h")

    v22_kw = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0)
    a1_kw  = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0)
    a2_kw  = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.0,  c_chase30=0.15, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.85, min_lead_bps=8.0)
    a4_kw  = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, c_chase30=0.10, c_perp_ex=0.20, vol_exp_pow=0.35, score_thr=0.90, min_lead_bps=8.0)
    a5_kw  = dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, c_perp_ex=0.20, c_d_perp1=0.10, vol_exp_pow=0.35, score_thr=0.95, min_lead_bps=8.0)

    s_keys = ["w_perp", "c_chase10", "c_chase30", "c_perp_ex", "c_d_perp1", "vol_exp_pow"]
    o_keys = ["score_thr", "min_lead_bps", "cd"]

    print("================ APPLES-TO-APPLES +-15% PERTURBATION BREAKDOWN: ALL-111.9h ================", flush=True)
    for tag, kw in [("BASE V2.2-C7 (.85/8)", v22_kw), ("A1: V23-7 (.85/8)", a1_kw), ("A2: V23-7b (ch30 only .85)", a2_kw), ("A4: V23-7d (.90/8)", a4_kw), ("A5: V23-14 (+dp1 .95)", a5_kw)]:
        per_param_perturb(tag, evA, kw, 120, s_keys, o_keys)

    print("\n================ APPLES-TO-APPLES +-15% PERTURBATION BREAKDOWN: RICH-40h (+LIQ50k) ================", flush=True)
    for tag, kw in [("BASE V2.2-C7 (.85/8)", v22_kw), ("A1: V23-7 (.85/8)", a1_kw), ("A2: V23-7b (ch30 only .85)", a2_kw), ("A4: V23-7d (.90/8)", a4_kw), ("A5: V23-14 (+dp1 .95)", a5_kw)]:
        per_param_perturb(tag, evR, kw, 120, s_keys, o_keys)

    # Round S23: Test U1 (venue breadth), U2 (dual-perp unanimity), U3 (30m horizon), U4 (fresh onset / accel) on top of A1 (V23-7)!
    print("\n================ ROUND S23: ORTHOGONAL MECHANISMS U1-U4 ON TOP OF A1 (V23-7) ================", flush=True)
    for pname in ("ALL-111.9h", "RICH-40h"):
        df, vec, ext, v23, x6, u14, idx_map, s_ts, e_ts, nb = pools[pname]
        ts_to_i = {int(t): i for i, t in enumerate(df["ts_sec"].to_numpy(dtype=np.int64))}
        kw_use = {**a1_kw, "liq_veto_usd": (50000.0 if x6 is not None else 0.0)}
        sigs_a1 = make_sigs_v23(df, vec, ext, v23, x6, **kw_use)
        rb = simulate_1s_5slot(sigs_a1, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=nb)
        print(f"\n--- [{pname}] Base = A1 (V23-7) ---", flush=True)
        report_line("A1: V23-7 (Baseline)", rb)

        def _filt(tag, pred_fn, horizon_override=None):
            fs = []
            for s in sigs_a1:
                i = ts_to_i[s["ts_sec"]]
                a = s["asset"]
                sgn = 1.0 if s["direction"] == "LONG" else -1.0
                if pred_fn(s, i, a, sgn, u14[a], v23[a]):
                    if horizon_override is not None:
                        s = {**s, "horizon_m": horizon_override}
                    fs.append(s)
            r = simulate_1s_5slot(fs, idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=nb)
            report_line(tag, r, rb)

        # U1: Venue sign consensus breadth
        _filt("U1a: venue agree_frac >= 0.60", lambda s, i, a, sg, u, p: (u["pos_frac"][i] if sg > 0 else u["neg_frac"][i]) >= 0.60)
        _filt("U1b: venue agree_frac >= 0.70", lambda s, i, a, sg, u, p: (u["pos_frac"][i] if sg > 0 else u["neg_frac"][i]) >= 0.70)
        _filt("U1c: venue agree_frac >= 0.80", lambda s, i, a, sg, u, p: (u["pos_frac"][i] if sg > 0 else u["neg_frac"][i]) >= 0.80)
        # U2: Dual-perp unanimity
        _filt("U2a: min_2perp >= 0bp (both agree)", lambda s, i, a, sg, u, p: min(sg * u["g_bp_bp"][i], sg * u["g_op_bp"][i]) >= 0.0)
        _filt("U2b: min_2perp >= 3bp", lambda s, i, a, sg, u, p: min(sg * u["g_bp_bp"][i], sg * u["g_op_bp"][i]) >= 3.0)
        _filt("U2c: min_2perp >= 6bp", lambda s, i, a, sg, u, p: min(sg * u["g_bp_bp"][i], sg * u["g_op_bp"][i]) >= 6.0)
        _filt("U2d: perp_disp <= 8bp", lambda s, i, a, sg, u, p: u["perp_disp_bp"][i] <= 8.0)
        # U3: 30m horizon (85% payout!) vs 10m (80% payout!)
        _filt("U3a: ALL V23-7 routed to 30m (85% pay!)", lambda s, i, a, sg, u, p: True, horizon_override=30)
        # U4: Fresh onset / impulse acceleration
        _filt("U4a: Fresh onset (|sc[t-1]| < 0.85)", lambda s, i, a, sg, u, p: (not np.isfinite(u["sc_prev1"][i])) or (abs(u["sc_prev1"][i]) < 0.85))
        _filt("U4b: Sustained 2-tick (sg*sc[t-1] >= 0.40)", lambda s, i, a, sg, u, p: np.isfinite(u["sc_prev1"][i]) and (sg * u["sc_prev1"][i] >= 0.40))
        _filt("U4c: Accelerating (sg*(sc-sc_prev1) > 0)", lambda s, i, a, sg, u, p: np.isfinite(u["sc_prev1"][i]) and (sg * (u["sc_raw"][i] - u["sc_prev1"][i]) > 0.0))
        _filt("U4d: Accelerating perp (sg*d_perp_1s >= 0)", lambda s, i, a, sg, u, p: (sg * p["d_perp_1s_bp"][i]) >= 0.0)
        _filt("U4e: Accelerating med (sg*d_med_1s >= 0)", lambda s, i, a, sg, u, p: (sg * u["d_med_1s_bp"][i]) >= 0.0)
        _filt("U4f: Combined U1b(>=.70)+U4c(accel)", lambda s, i, a, sg, u, p: ((u["pos_frac"][i] if sg > 0 else u["neg_frac"][i]) >= 0.70) and np.isfinite(u["sc_prev1"][i]) and (sg * (u["sc_raw"][i] - u["sc_prev1"][i]) > 0.0))
        _filt("U4g: Combined U2b(>=3bp)+U4c(accel)", lambda s, i, a, sg, u, p: (min(sg * u["g_bp_bp"][i], sg * u["g_op_bp"][i]) >= 3.0) and np.isfinite(u["sc_prev1"][i]) and (sg * (u["sc_raw"][i] - u["sc_prev1"][i]) > 0.0))

    # U5: Forensic scan of ALL rich/633 columns on RICH-40h & 633-23.5h
    for pname in ("RICH-40h", "633-23.5h"):
        df, vec, ext, v23, x6, u14, idx_map, s_ts, e_ts, nb = pools[pname]
        scan_633_microstructure(df, vec, ext, v23, x6, idx_map, s_ts, e_ts, pname)

    print(f"\nCompleted S23-U1..U5 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
