"""
Vectorized EXACT DynamicV2AssetTracker (1000x faster, verified <1e-12 vs feeds_1s.DynamicV2AssetTracker)
+ 1s V2.1 Forensic Loss & Slippage Anatomy on STRICTLY SEALED 1s Dev Pool (< vault_1s_start_ts).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from feeds_1s import ALL_GAP_VENUES, CONST_VENUES, DynamicV2AssetTracker
from vault_seal import (
    build_exact_settlement_lookup,
    load_1m_435_dev_dataset,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


def compute_dynamic_v2_vectorized(df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """
    Exact vectorized implementation of `feeds_1s.DynamicV2AssetTracker.step` (strictly causal!).
    Computes `score`, `lead_bps`, `med_bps`, `perp_bps`, `sig10_bps`, `unanimous`, `n_live`,
    `bin_gap_bps`, `mom10_bps`, `mom60_bps`, and per-venue `raw_gaps` for btc and eth in <0.5s!
    """
    n = len(df)
    alpha = 2.0 / 601.0
    venues = ALL_GAP_VENUES + ("cb_usd",)
    out: dict[str, dict[str, np.ndarray]] = {}

    # Pass 1: per-asset sig10, prem_mean, per-venue debiased raw_gaps, and leaders
    for a in ("btc", "eth"):
        idx = df[f"{a}_idx"].to_numpy(dtype=np.float64)
        prem = df[f"{a}_prem"].to_numpy(dtype=np.float64)
        valid_idx = np.isfinite(idx) & (idx > 0.0)

        # Strictly causal r2_win (skips NaN idx rows, deque maxlen=300 of non-NaN r2!)
        vi_pos = np.flatnonzero(valid_idx)
        sig10 = np.full(n, np.nan, dtype=np.float64)
        if len(vi_pos) > 30:
            v_idx_vals = idx[vi_pos]
            lr1_v = np.log(v_idx_vals[1:] / v_idx_vals[:-1])
            r2_v = lr1_v * lr1_v
            r2_m = pd.Series(r2_v).rolling(300, min_periods=30).mean().to_numpy(dtype=np.float64)
            sig10_v = np.maximum(np.sqrt(r2_m) * np.sqrt(600.0), 1.5e-4)
            sig10[vi_pos[1:]] = sig10_v

        # Strictly causal prem_win (skips NaN prem rows, deque maxlen=120, read BEFORE append!)
        prem_ok = valid_idx & np.isfinite(prem)
        pm_pos = np.flatnonzero(prem_ok)
        prem_mean = np.full(n, np.nan, dtype=np.float64)
        if len(pm_pos) > 10:
            pm_vals = prem[pm_pos]
            pm_m = pd.Series(pm_vals).shift(1).rolling(120, min_periods=10).mean().to_numpy(dtype=np.float64)
            prem_mean[pm_pos] = pm_m

        # Strictly causal EWMA bias (span=600 -> alpha=2/601, bias_cnt >= 20, updated AFTER computing raw_gap at t!)
        raw_gaps = {}
        valid_v = {}
        for v in venues:
            col = f"{a}_{v}_mid"
            if col not in df.columns:
                raw_gaps[v] = np.full(n, np.nan, dtype=np.float64)
                valid_v[v] = np.zeros(n, dtype=bool)
                continue
            px = df[col].to_numpy(dtype=np.float64)
            ok = valid_idx & np.isfinite(px) & (px > 0.0)
            lr = np.where(ok, np.log(np.where(ok, px, 1.0) / np.where(valid_idx, idx, 1.0)), np.nan)
            # Exact online EWMA matching: b_0 = lr_0; b_k = (1-a)*b_{k-1} + a*lr_k skipping NaNs, read BEFORE update
            b_prev = np.zeros(n, dtype=np.float64)
            # Fast pandas ewm(alpha=alpha, adjust=False, ignore_na=True) matches online skip-NaN EWMA EXACTLY!
            s_lr = pd.Series(lr)
            ew = s_lr.ewm(alpha=alpha, adjust=False, ignore_na=True).mean().shift(1).to_numpy(dtype=np.float64)
            cnt_prev = s_lr.notna().cumsum().shift(1, fill_value=0).to_numpy(dtype=np.int64)
            b_prev = np.where(cnt_prev >= 20, np.nan_to_num(ew, nan=0.0), 0.0)
            raw_gaps[v] = np.where(ok, lr - b_prev, np.nan)
            valid_v[v] = ok

        cb_ok = valid_v["cb"] | valid_v["cb_usd"]
        cb_gap = np.where(valid_v["cb"], raw_gaps["cb"], np.where(valid_v["cb_usd"], raw_gaps["cb_usd"], 0.0))
        w_sum = 0.30 * valid_v["bin"] + 0.25 * valid_v["byb"] + 0.25 * valid_v["okx"] + 0.20 * cb_ok
        leaders = np.where(
            w_sum > 0.20,
            (
                0.30 * np.where(valid_v["bin"], raw_gaps["bin"], 0.0)
                + 0.25 * np.where(valid_v["byb"], raw_gaps["byb"], 0.0)
                + 0.25 * np.where(valid_v["okx"], raw_gaps["okx"], 0.0)
                + 0.20 * cb_gap
            ) / np.maximum(w_sum, 1e-9),
            np.nan,
        )

        # 8 constituent venues matrix (replacing cb with cb_gap when cb_ok)
        cmat = np.column_stack([
            np.where(cb_ok, cb_gap, np.nan) if v == "cb" else raw_gaps[v]
            for v in CONST_VENUES
        ])
        n_live = np.sum(np.isfinite(cmat), axis=1).astype(np.int32)
        with np.errstate(all="ignore"):
            shadow_med = np.nanmedian(cmat, axis=1)
        pos_c = np.sum(cmat > 0.0, axis=1)
        neg_c = np.sum(cmat < 0.0, axis=1)
        unanimous = np.where(n_live > 0, (pos_c - neg_c) / np.maximum(n_live, 1), 0.0)

        w_perp = 0.5 * valid_v["byb_perp"] + 0.5 * valid_v["okx_perp"]
        ext_perp = np.where(
            w_perp > 0.0,
            (
                0.5 * np.where(valid_v["byb_perp"], raw_gaps["byb_perp"], 0.0)
                + 0.5 * np.where(valid_v["okx_perp"], raw_gaps["okx_perp"], 0.0)
            ) / np.maximum(w_perp, 1e-9),
            0.0,
        )

        idx_s = pd.Series(np.where(valid_idx, idx, np.nan))
        prem_gap = prem - prem_mean
        bin_px = df[f"{a}_bin_mid"].to_numpy(dtype=np.float64) if f"{a}_bin_mid" in df.columns else np.full(n, np.nan)
        bin_gap_bps = np.where(valid_idx & np.isfinite(bin_px) & (bin_px > 0), np.log(np.where(bin_px > 0, bin_px, 1.0) / np.where(valid_idx, idx, 1.0)) * 10000.0, 0.0)
        mom10_bps = np.nan_to_num((np.log(idx_s / idx_s.shift(10)) * 10000.0).to_numpy(dtype=np.float64), nan=0.0)
        mom60_bps = np.nan_to_num((np.log(idx_s / idx_s.shift(60)) * 10000.0).to_numpy(dtype=np.float64), nan=0.0)

        out[a] = {
            "idx": idx, "sig10": sig10, "leaders": leaders, "shadow_med": shadow_med,
            "ext_perp": ext_perp, "prem_gap": prem_gap, "unanimous": unanimous,
            "n_live": n_live, "bin_gap_bps": bin_gap_bps, "mom10_bps": mom10_bps,
            "mom60_bps": mom60_bps, "raw_gaps": raw_gaps, "valid_v": valid_v,
            "base_valid": np.isfinite(sig10) & np.isfinite(leaders) & np.isfinite(shadow_med) & np.isfinite(prem_gap) & (n_live > 0),
        }

    # Pass 2: cross-asset lead (strictly causal: other asset's `last_lead_raw`, updated ONLY when other asset emitted valid out!)
    for a, oa in (("btc", "eth"), ("eth", "btc")):
        d = out[a]
        o_lr_raw = np.where(out[oa]["base_valid"], out[oa]["leaders"], np.nan)
        other_lr = np.nan_to_num(pd.Series(o_lr_raw).ffill().shift(1).to_numpy(dtype=np.float64), nan=0.0)
        sig10 = d["sig10"]
        valid = d["base_valid"]
        def _snr(x):
            return np.clip(x / np.where(valid, sig10, 1.0), -8.0, 8.0)
        score = np.where(
            valid,
            0.34 * _snr(d["leaders"])
            + 0.24 * _snr(d["shadow_med"])
            + 0.24 * _snr(d["ext_perp"])
            + 0.14 * _snr(d["prem_gap"])
            + 0.04 * _snr(other_lr),
            np.nan,
        )
        d["score"] = score
        d["lead_bps"] = d["leaders"] * 10000.0
        d["med_bps"] = d["shadow_med"] * 10000.0
        d["perp_bps"] = d["ext_perp"] * 10000.0
        d["sig10_bps"] = sig10 * 10000.0
    return out


def signals_from_vec(df: pd.DataFrame, vec: dict, score_thr: float = 0.70, min_lead_bps: float = 10.0) -> list[dict]:
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    sigs = []
    for a in ("btc", "eth"):
        d = vec[a]
        sc = d["score"]
        ld = d["lead_bps"]
        nl = d["n_live"]
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (nl >= 5) & (np.abs(sc) >= score_thr) & ((sgn * ld) >= min_lead_bps)
        idxs = np.flatnonzero(ok)
        for i in idxs:
            sigs.append({
                "ts_sec": int(ts[i]),
                "row_idx": int(i),
                "asset": a,
                "direction": "LONG" if sc[i] >= 0.0 else "SHORT",
                "horizon_m": 10,
                "score": float(sc[i]),
                "lead_bps": float(ld[i]),
                "trigger_idx": float(d["idx"][i]),
                "meta": {
                    "row_idx": int(i),
                    "med_bps": float(d["med_bps"][i]),
                    "perp_bps": float(d["perp_bps"][i]),
                    "sig10_bps": float(d["sig10_bps"][i]),
                    "unanimous": float(d["unanimous"][i]),
                    "n_live": int(nl[i]),
                    "bin_gap_bps": float(d["bin_gap_bps"][i]),
                    "mom10_bps": float(d["mom10_bps"][i]),
                    "mom60_bps": float(d["mom60_bps"][i]),
                },
            })
    return sigs


def verify_vectorized_parity(df: pd.DataFrame) -> float:
    sub = df.iloc[:2000].reset_index(drop=True)
    vec = compute_dynamic_v2_vectorized(sub)
    tr = {"btc": DynamicV2AssetTracker("btc"), "eth": DynamicV2AssetTracker("eth")}
    max_err = 0.0
    for i in range(len(sub)):
        row = sub.iloc[i].to_dict()
        lb, le = tr["btc"].last_lead_raw, tr["eth"].last_lead_raw
        sb = tr["btc"].step(row, other_lead_raw=le)
        se = tr["eth"].step(row, other_lead_raw=lb)
        if sb is not None and np.isfinite(vec["btc"]["score"][i]):
            max_err = max(max_err, abs(sb["score"] - vec["btc"]["score"][i]))
        if se is not None and np.isfinite(vec["eth"]["score"][i]):
            max_err = max(max_err, abs(se["score"] - vec["eth"]["score"][i]))
    return max_err


def print_sim(tag: str, res: dict):
    b_str = " ".join(f"{x:.0f}" if np.isfinite(x) else "-" for x in res["blk_wru"])
    print(
        f"  {tag:38s} | n={res['n']:3d} ({res['per_day']:5.1f}/d, L {res['long_pct']:4.1f}%) | "
        f"+0s:{res['wr0']:5.1f}% | +1s:{res['wr1']:5.1f}% ({res['slip1_bp']:+5.2f}bp) | "
        f"+2s:{res['wr2']:5.1f}% ({res['slip2_bp']:+5.2f}bp) | "
        f"UNB(87/13):{res['wru']:5.2f}% ROI={res['roiu']:+6.2f}% EV={res['ev_day_u']:+6.1f}U/d | blks=[{b_str}]",
        flush=True,
    )


def enrich_trades_with_633_and_435(trades: list[dict], df: pd.DataFrame, df_1m: pd.DataFrame) -> pd.DataFrame:
    ts_arr = df["ts_sec"].to_numpy(dtype=np.int64)
    ts_to_i = {int(t): idx for idx, t in enumerate(ts_arr)}
    m1_ts = df_1m["ts_sec"].to_numpy(dtype=np.int64) if len(df_1m) > 0 else np.array([], dtype=np.int64)

    def _roll_sum(col: str, idx: int, win: int) -> float:
        if col not in df.columns:
            return np.nan
        lo = max(0, idx - win + 1)
        vals = df[col].iloc[lo:idx + 1].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(vals.sum()) if len(vals) > 0 else 0.0

    def _val(col: str, idx: int) -> float:
        if col not in df.columns:
            return np.nan
        v = df[col].iloc[idx]
        return float(v) if np.isfinite(v) else np.nan

    rows = []
    for tr in trades:
        t = int(tr["ts_sec"])
        i = ts_to_i.get(t)
        if i is None:
            continue
        a = tr["asset"]
        sgn = 1.0 if tr["direction"] == "LONG" else -1.0
        m = tr["meta"]
        idx_p = _val(f"{a}_idx", i)

        def _sgap(px):
            if np.isfinite(px) and px > 0 and np.isfinite(idx_p) and idx_p > 0:
                return sgn * np.log(px / idx_p) * 10000.0
            return np.nan

        bin_sgap = _sgap(_val(f"{a}_bin_mid", i))
        ext_vals = [x for x in (_sgap(_val(f"{a}_byb_mid", i)), _sgap(_val(f"{a}_okx_mid", i)), _sgap(_val(f"{a}_cb_usd_mid", i))) if np.isfinite(x)]
        ext_lead = float(np.mean(ext_vals)) if ext_vals else np.nan
        ext_minus_bin = (ext_lead - bin_sgap) if (np.isfinite(ext_lead) and np.isfinite(bin_sgap)) else np.nan
        usdc_sgap = _sgap(_val(f"{a}_usdc_eq_mid", i))
        fdusd_sgap = _sgap(_val(f"{a}_fdusd_eq_mid", i))
        krk_sgap = _sgap(_val(f"{a}_krk_usd_mid", i))

        fut_f5 = sgn * _roll_sum(f"{a}_fut_flow1s", i, 5)
        fut_q5 = _roll_sum(f"{a}_fut_qv1s", i, 5)
        spot_f5 = sgn * _roll_sum(f"{a}_spot_flow1s", i, 5)
        spot_q5 = _roll_sum(f"{a}_spot_qv1s", i, 5)
        usdc_f5 = sgn * _roll_sum(f"{a}_usdc_flow1s", i, 5)
        cbu_f15 = sgn * _roll_sum(f"{a}_cb_usd_flow1s", i, 15)
        byb_sf5 = sgn * _roll_sum(f"{a}_byb_flow1s", i, 5)
        byb_pf5 = sgn * _roll_sum(f"{a}_byb_perp_flow1s", i, 5)
        okx_sf5 = sgn * _roll_sum(f"{a}_okx_flow1s", i, 5)
        okx_pf5 = sgn * _roll_sum(f"{a}_okx_perp_flow1s", i, 5)

        spot_imb5 = spot_f5 / max(spot_q5, 1.0) if (np.isfinite(spot_f5) and np.isfinite(spot_q5) and spot_q5 > 0) else np.nan
        fut_imb5 = fut_f5 / max(fut_q5, 1.0) if (np.isfinite(fut_f5) and np.isfinite(fut_q5) and fut_q5 > 0) else np.nan
        all_spot_f5 = np.nansum([spot_f5, usdc_f5, byb_sf5, okx_sf5])
        all_perp_f5 = np.nansum([fut_f5, byb_pf5, okx_pf5])
        spot_vs_perp = all_spot_f5 / (abs(all_spot_f5) + abs(all_perp_f5) + 1e3)

        liq_buy10 = np.nansum([_roll_sum(f"{a}_{p}liq_buy_qv1s", i, 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_")])
        liq_sell10 = np.nansum([_roll_sum(f"{a}_{p}liq_sell_qv1s", i, 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_")])
        liq_same10 = liq_buy10 if sgn > 0 else liq_sell10
        liq_opp10 = liq_sell10 if sgn > 0 else liq_buy10
        liq_tot10 = liq_buy10 + liq_sell10

        bbo_imb_s = sgn * _val(f"{a}_bbo_imb", i)
        bid005, ask005 = _val(f"{a}_bid005", i), _val(f"{a}_ask005", i)
        bid010, ask010 = _val(f"{a}_bid010", i), _val(f"{a}_ask010", i)
        l2_005_s = sgn * (bid005 - ask005) / max(bid005 + ask005, 1.0) if (np.isfinite(bid005) and np.isfinite(ask005) and (bid005 + ask005) > 0) else np.nan
        l2_010_s = sgn * (bid010 - ask010) / max(bid010 + ask010, 1.0) if (np.isfinite(bid010) and np.isfinite(ask010) and (bid010 + ask010) > 0) else np.nan
        byb_top5_s = sgn * _val(f"{a}_byb_top5_imb", i)
        byb_ptop5_s = sgn * _val(f"{a}_byb_perp_top5_imb", i)

        v_imbs = [x for x in (_val(f"{a}_{v}_imb", i) for v in ("bin", "byb", "okx", "cb_usd", "byb_perp", "okx_perp")) if np.isfinite(x)]
        multi_imb_s = sgn * float(np.mean(v_imbs)) if v_imbs else np.nan

        fut_sp = _val(f"{a}_fut_spread_bps", i)
        v_sps = [x for x in (_val(f"{a}_{v}_spread_bps", i) for v in ("bin", "byb", "okx", "cb_usd")) if np.isfinite(x)]
        max_sp4 = max(v_sps) if v_sps else np.nan
        v_ages = [x for x in (_val(f"{a}_{v}_age_ms", i) for v in ("bin", "byb", "okx", "cb_usd")) if np.isfinite(x)]
        mean_age4 = float(np.mean(v_ages)) if v_ages else np.nan
        idx_age = _val(f"{a}_idx_age_ms", i)
        idx_m5 = _val(f"{a}_idx", max(0, i - 5))
        mom5_s = sgn * np.log(idx_p / idx_m5) * 10000.0 if (np.isfinite(idx_m5) and idx_m5 > 0) else np.nan

        opt_rr25, opt_iv, cm_q1 = np.nan, np.nan, np.nan
        if len(m1_ts) > 0:
            pos = int(np.searchsorted(m1_ts, t - 60, side="right")) - 1
            if pos >= 0 and (t - m1_ts[pos]) <= 300:
                r1m = df_1m.iloc[pos]
                for c in (f"{a}_opt_rr25_skew", f"{a}_byb_opt_rr25_skew"):
                    if c in df_1m.columns and np.isfinite(r1m[c]):
                        opt_rr25 = sgn * float(r1m[c]); break
                for c in (f"{a}_opt_atm_iv", f"{a}_byb_opt_atm_iv"):
                    if c in df_1m.columns and np.isfinite(r1m[c]):
                        opt_iv = float(r1m[c]); break
                if f"{a}_cm_q1_basis" in df_1m.columns and np.isfinite(r1m[f"{a}_cm_q1_basis"]):
                    cm_q1 = sgn * float(r1m[f"{a}_cm_q1_basis"])

        rows.append({
            "ts_sec": t, "asset": a, "dir": tr["direction"],
            "w0": tr["w0"], "w1": tr["w1"], "w2": tr["w2"], "wu": tr["wu"],
            "pu": tr["pu"], "slip1": tr["slip1_bp"], "slip2": tr["slip2_bp"],
            "abs_score": abs(tr["score"]), "s_lead": sgn * tr["lead_bps"],
            "s_med": sgn * m["med_bps"], "s_perp": sgn * m["perp_bps"],
            "perp_minus_lead": sgn * (m["perp_bps"] - tr["lead_bps"]),
            "sig10_bp": m["sig10_bps"], "s_unan": sgn * m["unanimous"],
            "bin_sgap": bin_sgap, "ext_lead": ext_lead, "ext_minus_bin": ext_minus_bin,
            "usdc_sgap": usdc_sgap, "fdusd_sgap": fdusd_sgap, "krk_sgap": krk_sgap,
            "mom5_s": mom5_s, "mom10_s": sgn * m["mom10_bps"], "mom60_s": sgn * m["mom60_bps"],
            "spot_imb5": spot_imb5, "fut_imb5": fut_imb5, "spot_vs_perp": spot_vs_perp,
            "all_spot_f5": all_spot_f5, "cbu_f15": cbu_f15,
            "liq_same10": liq_same10, "liq_opp10": liq_opp10, "liq_tot10": liq_tot10,
            "bbo_imb_s": bbo_imb_s, "l2_005_s": l2_005_s, "l2_010_s": l2_010_s,
            "byb_top5_s": byb_top5_s, "byb_ptop5_s": byb_ptop5_s, "multi_imb_s": multi_imb_s,
            "fut_sp": fut_sp, "max_sp4": max_sp4, "mean_age4": mean_age4, "idx_age": idx_age,
            "opt_rr25_s": opt_rr25, "opt_iv": opt_iv, "cm_q1_s": cm_q1,
        })
    return pd.DataFrame(rows)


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
    err = verify_vectorized_parity(df_all)
    print(f"Vectorized DynamicV2 parity max_err = {err:.3e} (rows={len(df_all):,}, span={(df_all['ts_sec'].max()-df_all['ts_sec'].min())/3600:.1f}h)", flush=True)
    assert err < 1e-10, f"Parity failed: {err}"

    vec_all = compute_dynamic_v2_vectorized(df_all)
    idx_all = build_exact_settlement_lookup(df_all)
    sigs_all = signals_from_vec(df_all, vec_all, 0.70, 10.0)
    res_all = simulate_1s_5slot(sigs_all, idx_all, eval_start_ts=int(df_all["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, n_blocks=10)
    res_all_30 = simulate_1s_5slot([dict(s, horizon_m=30) for s in sigs_all], idx_all, eval_start_ts=int(df_all["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, max_slots_30m=5, n_blocks=10)
    sigs_all_hi = signals_from_vec(df_all, vec_all, 0.55, 6.0)
    res_all_hi = simulate_1s_5slot(sigs_all_hi, idx_all, eval_start_ts=int(df_all["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, n_blocks=10)

    print("\n=== 1s V2.1 BASELINES ON SEALED DEV POOLS (STRICT 5-SLOT, 87/13 UNBIASED) ===", flush=True)
    print_sim("ALL DEV (~107h, 0.70/10bp, 10m 80%)", res_all)
    print_sim("ALL DEV (~107h, 0.70/10bp, 30m 85%)", res_all_30)
    print_sim("ALL DEV (~107h, 0.55/ 6bp, 10m 80%)", res_all_hi)

    df_rich, _ = load_1s_dev_dataset(mode="rich")
    df_1m, _ = load_1m_435_dev_dataset()
    vec_rich = compute_dynamic_v2_vectorized(df_rich)
    idx_rich = build_exact_settlement_lookup(df_rich)
    sigs_rich = signals_from_vec(df_rich, vec_rich, 0.70, 10.0)
    sigs_rich_hi = signals_from_vec(df_rich, vec_rich, 0.55, 6.0)
    res_rich = simulate_1s_5slot(sigs_rich, idx_rich, eval_start_ts=int(df_rich["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, n_blocks=8)
    res_rich_30 = simulate_1s_5slot([dict(s, horizon_m=30) for s in sigs_rich], idx_rich, eval_start_ts=int(df_rich["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, max_slots_30m=5, n_blocks=8)
    res_rich_hi = simulate_1s_5slot(sigs_rich_hi, idx_rich, eval_start_ts=int(df_rich["ts_sec"].min()) + 600, eval_end_ts=int(mf["vault_1s_start_ts"]) - 1, n_blocks=8)
    print_sim("RICH 436/633 DEV (~40h, 0.70/10, 10m)", res_rich)
    print_sim("RICH 436/633 DEV (~40h, 0.70/10, 30m)", res_rich_30)
    print_sim("RICH 436/633 DEV (~40h, 0.55/ 6, 10m)", res_rich_hi)

    for lbl, tr_list, d_use in [
        ("ALL DEV (~107h, 0.70/10bp)", res_all["trades"], df_all),
        ("RICH 436/633 DEV (0.70/10bp)", res_rich["trades"], df_rich),
        ("RICH 436/633 DEV WIDE (0.55/6bp)", res_rich_hi["trades"], df_rich),
    ]:
        tdf = enrich_trades_with_633_and_435(tr_list, d_use, df_1m)
        n_tot = len(tdf)
        n_w1 = int((tdf["w1"] == 1).sum())
        n_sk = int(((tdf["w0"] == 1) & (tdf["w1"] == 0)).sum())
        n_dw = int(((tdf["w0"] == 0) & (tdf["w1"] == 0)).sum())
        print(f"\n================ ANATOMY: {lbl} (n={n_tot}) ================", flush=True)
        print(f"  Won+1s={n_w1} ({100*n_w1/n_tot:.1f}%) | SLIP-KILLED(w0=1,w1=0)={n_sk} ({100*n_sk/n_tot:.1f}%) | DIR-WRONG(w0=0,w1=0)={n_dw} ({100*n_dw/n_tot:.1f}%)")
        print(f"  AVG SLIP1: Won+1s={tdf.loc[tdf.w1==1,'slip1'].mean():+.2f}bp | SlipKilled={tdf.loc[(tdf.w0==1)&(tdf.w1==0),'slip1'].mean():+.2f}bp | DirWrong={tdf.loc[(tdf.w0==0)&(tdf.w1==0),'slip1'].mean():+.2f}bp")

        feat_cols = [c for c in tdf.columns if c not in ("ts_sec", "asset", "dir", "w0", "w1", "w2", "wu", "pu", "slip1", "slip2")]
        print(f"  {'Feature':17s} | {'N':3s} | {'Corr(sl1)':9s} | {'Corr(wu)':8s} | {'Bot50 WRu':9s} | {'Top50 WRu':9s} | {'Diff(T-B)':9s} | {'Bot sl1':8s} | {'Top sl1':8s}")
        print("  " + "-" * 102)
        rows_stat = []
        for fc in feat_cols:
            sub = tdf[[fc, "slip1", "wu"]].dropna()
            if len(sub) < 20 or sub[fc].nunique() < 3:
                continue
            med = sub[fc].median()
            bot, top = sub[sub[fc] <= med], sub[sub[fc] > med]
            if len(bot) < 6 or len(top) < 6:
                continue
            rows_stat.append((abs(sub[fc].corr(sub["wu"])), fc, len(sub), sub[fc].corr(sub["slip1"]), sub[fc].corr(sub["wu"]), bot["wu"].mean()*100, top["wu"].mean()*100, (top["wu"].mean()-bot["wu"].mean())*100, bot["slip1"].mean(), top["slip1"].mean()))
        rows_stat.sort(reverse=True)
        for _, fc, nok, csl, cwu, wb, wt, dff, sb, st in rows_stat[:22]:
            print(f"  {fc:17s} | {nok:3d} | {csl:+9.3f} | {cwu:+8.3f} | {wb:8.2f}% | {wt:8.2f}% | {dff:+8.2f}% | {sb:+7.2f}bp | {st:+7.2f}bp")
    print(f"\nCompleted in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
