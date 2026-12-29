"""
1s V2.2 Rounds S10-S13: Perp-Led NetEdge Physics + 633-Col Multi-Perp/L2/LiqVeto/EvOdds + Cooldown/Pareto Sweep.

STRICTLY SEALED DEV ONLY (`ts_sec < vault_1s_start_ts`):
  - Pool A: ALL DEV (111.9h, 10 purged blocks, 65m embargo)
  - Pool B: RICH 436/633 DEV (39.7h, 8 purged blocks, 65m embargo)
  - Pool C: 633-DEV (23.54h, 8 purged blocks, 65m embargo)
Primary Yardstick: STRICT UNBIASED 87% WR(+1s) + 13% WR(+2s), 5-slot FIFO, 10m 80% payout, tie=LOSS.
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
from vault_seal import (
    build_exact_settlement_lookup,
    load_1s_dev_dataset,
    simulate_1s_5slot,
)


def make_sigs_v22_clean(
    df: pd.DataFrame,
    vec: dict,
    ext: dict,
    extra633: dict | None,
    *,
    # Core physics weights (sum of positive price weights = 1.00 -> same scale as V2.1!)
    w_lead: float = 0.22,
    w_med: float = 0.20,
    w_perp: float = 0.40,
    w_prem: float = 0.14,
    w_oth: float = 0.04,
    c_chase10: float = 0.12,       # Anti-chase 10s index momentum (ODD)
    c_bin_excess: float = 0.0,     # Subtract c_bin_excess * (bin_gap - ext_perp)/sig10 (ODD!)
    # 633-col graceful enhancements (fall back to 0 when columns missing!)
    use_5perp: bool = False,       # Expand ext_perp to 5-perp composite (byb_p, okx_p, gate_p, bin_cm, byb_inv)
    c_byb_l2: float = 0.0,         # Add c_byb_l2 * byb_perp_top5_imb (ODD)
    c_ev_odds: float = 0.0,        # Subtract c_ev_odds * (ev_up_odds - ev_dn_odds) (ODD)
    c_spot_flow: float = 0.0,      # Add c_spot_flow * tanh(spot_flow5 / 50000) (ODD)
    liq_veto_usd: float = 0.0,     # Veto if cross-exchange 10s same-dir liquidations > liq_veto_usd (EVEN!)
    # Entry thresholds
    score_thr: float = 0.75,
    min_lead_bps: float = 8.0,
    min_perp_bps: float = 0.0,     # Optional signed perp lead floor (bp)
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

        # Cross-asset lead (strictly causal shift(1))
        o_lr_raw = np.where(vec[oa]["base_valid"], vec[oa]["leaders"], np.nan)
        other_lr = np.nan_to_num(pd.Series(o_lr_raw).ffill().shift(1).to_numpy(dtype=np.float64), nan=0.0)

        # Perp gap: 2-perp (byb_p, okx_p) or 5-perp composite when 633-col present
        perp_raw = d["ext_perp"]
        if use_5perp and extra633 is not None and a in extra633:
            perp_raw = extra633[a]["perp5_raw"]

        sc = (
            w_lead * _snr(d["leaders"])
            + w_med * _snr(d["shadow_med"])
            + w_perp * _snr(perp_raw)
            + w_prem * _snr(d["prem_gap"])
            + w_oth * _snr(other_lr)
        )
        if c_chase10 != 0.0:
            sc = sc - c_chase10 * e["mom10_snr"]
        if c_bin_excess != 0.0:
            bin_ex = np.where(np.isfinite(e["bin_g"]), e["bin_g"] - np.nan_to_num(perp_raw, nan=0.0), 0.0)
            sc = sc - c_bin_excess * np.clip(bin_ex / np.where(valid, sig, 1.0), -6.0, 6.0)

        if extra633 is not None and a in extra633:
            x6 = extra633[a]
            if c_byb_l2 != 0.0:
                sc = sc + c_byb_l2 * x6["byb_pt5"]
            if c_ev_odds != 0.0:
                sc = sc - c_ev_odds * x6["ev_blend_diff"]
            if c_spot_flow != 0.0:
                sc = sc + c_spot_flow * x6["spot_flow_tanh"]

        sc = np.where(valid, sc, np.nan)
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (np.abs(sc) >= score_thr)
        if min_lead_bps > 0.0:
            ok &= ((sgn * d["lead_bps"]) >= min_lead_bps)
        if min_perp_bps > 0.0:
            ok &= ((sgn * np.nan_to_num(perp_raw, nan=0.0) * 10000.0) >= min_perp_bps)
        if liq_veto_usd > 0.0 and extra633 is not None and a in extra633:
            liq_same = np.where(sgn > 0.0, extra633[a]["liq_b10"], extra633[a]["liq_s10"])
            ok &= (liq_same <= liq_veto_usd)

        for i in np.flatnonzero(ok):
            sigs.append({
                "ts_sec": int(ts[i]),
                "asset": a,
                "direction": "LONG" if sc[i] >= 0.0 else "SHORT",
                "horizon_m": 10,
                "score": float(sc[i]),
                "lead_bps": float(d["lead_bps"][i]),
                "trigger_idx": float(d["idx"][i]),
            })
    return sigs


def build_extra633(df: pd.DataFrame, vec: dict) -> dict:
    n = len(df)
    alpha = 2.0 / 601.0
    out = {}
    for a in ("btc", "eth"):
        d = vec[a]
        idx = d["idx"]
        v_idx = np.isfinite(idx) & (idx > 0.0)

        def _g(c):
            return df[c].to_numpy(dtype=np.float64) if c in df.columns else np.full(n, np.nan)

        def _dgap_raw(c):
            px = _g(c)
            ok = v_idx & np.isfinite(px) & (px > 0.0)
            lr = np.where(ok, np.log(np.where(ok, px, 1.0) / np.where(v_idx, idx, 1.0)), np.nan)
            s_lr = pd.Series(lr)
            ew = s_lr.ewm(alpha=alpha, adjust=False, ignore_na=True).mean().shift(1).to_numpy(dtype=np.float64)
            cnt = s_lr.notna().cumsum().shift(1, fill_value=0).to_numpy(dtype=np.int64)
            return np.where(ok, lr - np.where(cnt >= 20, np.nan_to_num(ew, nan=0.0), 0.0), np.nan), ok

        def _rsum(c, w):
            arr = _g(c)
            if not np.isfinite(arr).any():
                return np.zeros(n, dtype=np.float64)
            return pd.Series(np.nan_to_num(arr, nan=0.0)).rolling(w, min_periods=1).sum().to_numpy(dtype=np.float64)

        # 5-Perp Global Composite (graceful dynamic renormalization over live perp feeds!)
        p_specs = [
            (d["raw_gaps"]["byb_perp"], d["valid_v"]["byb_perp"], 0.30),
            (d["raw_gaps"]["okx_perp"], d["valid_v"]["okx_perp"], 0.30),
        ]
        for col, wt in [(f"{a}_gate_perp_mid", 0.12), (f"{a}_cm_mid", 0.14), (f"{a}_byb_inv_mid", 0.14)]:
            g, ok = _dgap_raw(col)
            p_specs.append((g, ok, wt))
        p_num = sum(wt * np.where(ok, g, 0.0) for g, ok, wt in p_specs)
        p_den = sum(wt * ok for _, ok, wt in p_specs)
        perp5_raw = np.where(p_den > 0.0, p_num / np.maximum(p_den, 1e-9), d["ext_perp"])

        # Bybit Perp Top-5 L2 Imbalance (ODD in [-1, 1])
        byb_pt5 = np.nan_to_num(_g(f"{a}_byb_perp_top5_imb"), nan=0.0)

        # Bybit Live 5m/15m Event Contract MM Odds diff (ODD!)
        ev5 = np.nan_to_num(_g(f"{a}_byb_ev_5m_up_odds") - _g(f"{a}_byb_ev_5m_dn_odds"), nan=0.0)
        ev15 = np.nan_to_num(_g(f"{a}_byb_ev_15m_up_odds") - _g(f"{a}_byb_ev_15m_dn_odds"), nan=0.0)
        ev_blend = np.clip(0.5 * ev5 + 0.5 * ev15, -1.0, 1.0)

        # Spot flow (USD 5s, tanh-scaled so bounded in [-1, 1] and 100% ODD!)
        sf5 = _rsum(f"{a}_spot_flow1s", 5) + _rsum(f"{a}_usdc_flow1s", 5) + _rsum(f"{a}_byb_flow1s", 5) + _rsum(f"{a}_okx_flow1s", 5) + _rsum(f"{a}_cb_usd_flow1s", 5)
        spot_flow_tanh = np.tanh(sf5 / 100000.0)

        # Cross-exchange 10s liquidations (USD)
        liq_b10 = sum(_rsum(f"{a}_{p}liq_buy_qv1s", 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_"))
        liq_s10 = sum(_rsum(f"{a}_{p}liq_sell_qv1s", 10) for p in ("", "cm_", "byb_", "byb_inv_", "okx_"))

        out[a] = {
            "perp5_raw": perp5_raw,
            "byb_pt5": byb_pt5,
            "ev_blend_diff": ev_blend,
            "spot_flow_tanh": spot_flow_tanh,
            "liq_b10": liq_b10,
            "liq_s10": liq_s10,
        }
    return out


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

    # Quick diagnostic on 633-DEV feature magnitudes
    print("=== QUICK 633-DEV DIAGNOSTICS (non-zero std) ===")
    for k in ("byb_pt5", "ev_blend_diff", "spot_flow_tanh", "liq_b10", "liq_s10"):
        arr = x6_6["btc"][k]
        print(f"  btc {k:16s}: mean={arr.mean():+.4f} std={arr.std():.4f} p95={np.percentile(np.abs(arr),95):.4f} p99={np.percentile(np.abs(arr),99):.4f}")

    def evA(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_all, vec_all, ext_all, None, **kw), idx_all, eval_start_ts=s_all, eval_end_ts=e_all, cooldown_sec=cd, n_blocks=10)
    def evR(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_rich, vec_r, ext_r, x6_r, **kw), idx_r, eval_start_ts=s_r, eval_end_ts=e_r, cooldown_sec=cd, n_blocks=8)
    def ev6(kw, cd=180):
        return simulate_1s_5slot(make_sigs_v22_clean(df_633, vec_6, ext_6, x6_6, **kw), idx_6, eval_start_ts=s_6, eval_end_ts=e_6, cooldown_sec=cd, n_blocks=8)

    v21_kw = dict(w_lead=0.34, w_med=0.24, w_perp=0.24, w_prem=0.14, w_oth=0.04, c_chase10=0.0, score_thr=0.70, min_lead_bps=10.0)
    bA = evA(v21_kw, 180)
    bR = evR(v21_kw, 180)
    b6 = ev6(v21_kw, 180)

    print("\n================ ROUND S10: PERP-LED NETEDGE CORE ON ALL 111.9h (10 PURGED BLOCKS) ================", flush=True)
    report_line("ALL 111.9h BASE V2.1 (.34/.24/.24/.14 .70/10)", bA)
    for tag, kw, cd in [
        ("S10a: PerpLed(.20/.20/.42/.14) ch=.12 .70/10", dict(w_lead=0.20, w_med=0.20, w_perp=0.42, w_prem=0.14, c_chase10=0.12, score_thr=0.70, min_lead_bps=10.0), 180),
        ("S10b: PerpLed(.18/.20/.44/.14) ch=.12 .75/8",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=8.0),  180),
        ("S10c: PerpLed(.18/.20/.44/.14) ch=.12 .80/8",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.80, min_lead_bps=8.0),  180),
        ("S10d: PerpLed(.18/.20/.44/.14) ch=.12 .85/8",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.85, min_lead_bps=8.0),  180),
        ("S10e: PerpLed(.18/.20/.44/.14) ch=.12 .90/6",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.90, min_lead_bps=6.0),  180),
        ("S10f: PerpLed(.18/.20/.44/.14) ch=.12 1.0/6",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=1.00, min_lead_bps=6.0),  120),
        ("S10g: PerpLed + binEx(.15) .75/8 cd=180",      dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.75, min_lead_bps=8.0), 180),
        ("S10h: PerpLed + binEx(.15) .85/6 cd=120",      dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, c_bin_excess=0.15, score_thr=0.85, min_lead_bps=6.0), 120),
        ("S10i: PerpLed + min_perp>=10bp .80/0 cd=120",  dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.80, min_lead_bps=0.0, min_perp_bps=10.0), 120),
        ("S10j: PerpLed + min_perp>=12bp .85/0 cd=90",   dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.85, min_lead_bps=0.0, min_perp_bps=12.0), 90),
        ("S10k: PerpLed + min_perp>=10bp .95/0 cd=90",   dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.95, min_lead_bps=0.0, min_perp_bps=10.0), 90),
        ("S10l: PerpLed + min_perp>=8bp  .75/0 cd=60",   dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=0.0, min_perp_bps=8.0),  60),
        ("S10m: PerpLed + min_perp>=8bp  .85/0 cd=60",   dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.85, min_lead_bps=0.0, min_perp_bps=8.0),  60),
        ("S10n: PerpLed + min_perp>=8bp  .95/0 cd=60",   dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.95, min_lead_bps=0.0, min_perp_bps=8.0),  60),
    ]:
        report_line(tag, evA(kw, cd=cd), bA)

    print("\n================ ROUND S11: 633-COL ENHANCEMENTS ON RICH (40h) & 633-DEV (23.5h) ================", flush=True)
    # Use winning S10 core: PerpLed(.18/.20/.44/.14) + ch=.12 + min_perp>=10bp (or .80/8)
    core_std = dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.80, min_lead_bps=8.0)
    core_hiv = dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.75, min_lead_bps=0.0, min_perp_bps=8.0)
    print("\n-- On RICH 40h (8 purged blocks) --")
    report_line("RICH BASE V2.1 (0.70/10bp cd=180)", bR)
    r_cstd = evR(core_std, 120)
    r_chiv = evR(core_hiv, 60)
    report_line("S11-R0: PerpLed core (.80/8 cd=120)", r_cstd, bR)
    for tag, add in [
        ("S11-R1: + 5-Perp Global Composite",             dict(use_5perp=True)),
        ("S11-R2: + Liq Climax Veto (>50k 10s)",          dict(liq_veto_usd=50000.0)),
        ("S11-R3: + Liq Climax Veto (>80k 10s)",          dict(liq_veto_usd=80000.0)),
        ("S11-R4: + Bybit Perp Top5 L2 Imb (c=0.12)",     dict(c_byb_l2=0.12)),
        ("S11-R5: + Bybit Event Odds Agree (c=0.12)",     dict(c_ev_odds=0.12)),
        ("S11-R6: + Spot Active Flow tanh (c=0.10)",      dict(c_spot_flow=0.10)),
        ("S11-R7: + 5Perp + LiqVeto(50k)",                dict(use_5perp=True, liq_veto_usd=50000.0)),
        ("S11-R8: + 5Perp + LiqVeto(50k) + BybL2(.10)",   dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10)),
        ("S11-R9: + 5Perp + LiqVeto(50k) + EvOdds(.10)",  dict(use_5perp=True, liq_veto_usd=50000.0, c_ev_odds=0.10)),
        ("S11-R10: + 5Perp + LiqVeto(50k) + L2 + EvOdds", dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10, c_ev_odds=0.10)),
    ]:
        report_line(tag, evR({**core_std, **add}, 120), r_cstd)

    print("\n-- On RICH 40h High-Volume (core_hiv cd=60s) --")
    report_line("S11-H0: PerpLed HiVol (.75 min_perp=8 c60)", r_chiv, bR)
    for tag, add in [
        ("S11-H1: + 5Perp + LiqVeto(50k)",                dict(use_5perp=True, liq_veto_usd=50000.0)),
        ("S11-H2: + 5Perp + LiqVeto(50k) + BybL2(.10)",   dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10)),
        ("S11-H3: + 5Perp + LiqVeto(50k) + L2 + EvOdds",  dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10, c_ev_odds=0.10)),
        ("S11-H4: + 5Perp + LiqVeto(50k) + SpotFlow(.10)",dict(use_5perp=True, liq_veto_usd=50000.0, c_spot_flow=0.10)),
    ]:
        report_line(tag, evR({**core_hiv, **add}, 60), r_chiv)

    print("\n-- On 633-DEV 23.54h (8 purged blocks) --")
    report_line("633 BASE V2.1 (0.70/10bp cd=180)", b6)
    r6_0 = ev6(core_std, 120)
    report_line("S11-60: PerpLed core (.80/8 cd=120)", r6_0, b6)
    for tag, add in [
        ("S11-61: + 5Perp",                               dict(use_5perp=True)),
        ("S11-62: + LiqVeto(50k)",                        dict(liq_veto_usd=50000.0)),
        ("S11-63: + 5Perp + LiqVeto(50k)",                dict(use_5perp=True, liq_veto_usd=50000.0)),
        ("S11-64: + 5Perp + LiqVeto(50k) + BybL2(.10)",   dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10)),
        ("S11-65: + 5Perp + LiqVeto(50k) + L2 + EvOdds",  dict(use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10, c_ev_odds=0.10)),
    ]:
        report_line(tag, ev6({**core_std, **add}, 120), r6_0)

    print("\n================ ROUND S12: +-15% PERTURBATION ON TOP PERP-LED CANDIDATES (ALL 111.9h & RICH 40h) ================", flush=True)
    for cname, kw, cd, ev_fn, ref in [
        ("ALL-111.9h PerpLed(.18/.20/.44/.14 ch=.12 .95 mp=10 c90)", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.95, min_lead_bps=0.0, min_perp_bps=10.0), 90, evA, bA),
        ("ALL-111.9h PerpLed(.18/.20/.44/.14 ch=.12 .80 ld=8 c120)", dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, score_thr=0.80, min_lead_bps=8.0, min_perp_bps=0.0), 120, evA, bA),
        ("RICH-40h   5Perp+Liq50k+L2 (.80 ld=8 c120)",               dict(w_lead=0.18, w_med=0.20, w_perp=0.44, w_prem=0.14, c_chase10=0.12, use_5perp=True, liq_veto_usd=50000.0, c_byb_l2=0.10, score_thr=0.80, min_lead_bps=8.0), 120, evR, bR),
    ]:
        rb = ev_fn(kw, cd)
        print(f"\n--- Perturbation: {cname} ---")
        report_line("BASE", rb, ref)
        pwrs = []
        plist = [k for k in ("score_thr", "min_lead_bps", "min_perp_bps", "w_perp", "c_chase10", "liq_veto_usd", "c_byb_l2") if kw.get(k, 0.0) > 0]
        for p in plist + ["cd"]:
            for mult in (0.85, 1.15):
                kw2 = dict(kw)
                cd2 = cd
                if p == "cd":
                    cd2 = int(round(cd * mult))
                elif p == "w_perp":
                    # Renormalize w_lead/w_med/w_perp/w_prem to sum to 0.96
                    wp2 = kw["w_perp"] * mult
                    rem = 0.96 - wp2
                    old_rem = kw["w_lead"] + kw["w_med"] + kw["w_prem"]
                    kw2["w_perp"] = wp2
                    for q in ("w_lead", "w_med", "w_prem"):
                        kw2[q] = kw[q] * rem / old_rem
                else:
                    kw2[p] = round(kw[p] * mult, 4)
                rp = ev_fn(kw2, cd2)
                pwrs.append(rp["wru"])
                report_line(f"  pert {p} x{mult:.2f}", rp, rb)
        md = rb["wru"] - min(pwrs)
        print(f"  => {cname} +-15% GATE: Base WRu={rb['wru']:.2f}% Range=[{min(pwrs):.2f}%, {max(pwrs):.2f}%] MaxDrop={md:+.2f}% PASS(<=0.80%)={md <= 0.80}", flush=True)

    print(f"\nCompleted S10-S12 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
