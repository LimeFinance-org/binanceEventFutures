"""
1s V2.3 Rounds S19-S21 (STRICTLY SEALED DEV < 1798299812 ONLY!):
Tests the 5 newly discovered cross-pool orthogonal physical mechanisms from Step 1 Loss Anatomy:
  1. Volatility Expansion Ignition (`vol_exp = rv30 / rv300` — strictly EVEN!)
  2. Spot-Perp Synchronization (`perp_minus_bin_bp` cap/penalty — strictly EVEN/ODD, filters unbacked perp hype!)
  3. Instantaneous Stale-Index Freeze (`s_r1_bp` — avoids firing AFTER Binance index already jumped!)
  4. 30s Anti-Chase Decay (`r30_snr` — strictly ODD!)
  5. Fresh 1s Perp Impulse Acceleration (`d_perp_1s_snr` — strictly ODD!)
Evaluates across ALL 3 sealed Dev pools (ALL 111.9h 10 blk, RICH 40h 8 blk, 633-DEV 23.5h 8 blk)
under STRICT unbiased 87% WR(+1s) + 13% WR(+2s), 5-slot FIFO, and full +-15% Perturbation Gate!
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
from s1_v22_rounds_s10_s13 import build_extra633
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


def precompute_v23_physics(df: pd.DataFrame, vec: dict, ext: dict) -> dict:
    """Strictly causal (<= t) & exact mirror-symmetric V2.3 microstructure features."""
    out = {}
    n = len(df)
    for a in ("btc", "eth"):
        d = vec[a]
        sig = np.where(np.isfinite(d["sig10"]) & (d["sig10"] > 0), d["sig10"], np.nan)
        idx_s = pd.Series(df[f"{a}_idx"].to_numpy(dtype=np.float64))
        r1 = np.log(idx_s / idx_s.shift(1)).fillna(0.0).to_numpy()
        r30 = np.log(idx_s / idx_s.shift(30)).fillna(0.0).to_numpy()

        # 1. Volatility expansion ratio: rv30 / rv300 (strictly EVEN, causal <= t!)
        r1_sq = pd.Series(r1 * r1)
        rv30 = np.sqrt(r1_sq.rolling(30, min_periods=10).mean().to_numpy() * 600.0)
        rv300 = np.sqrt(r1_sq.rolling(300, min_periods=30).mean().to_numpy() * 600.0)
        vol_exp = rv30 / np.maximum(rv300, 1e-5)

        # 2. Spot-Perp excess gap: ext_perp - bin_gap (ODD! sgn*(ext_perp - bin_gap) is EVEN!)
        bin_g = ext[a]["bin_g"]  # exact debiased bin_mid log(bin/idx) - bias
        ext_perp = np.nan_to_num(d["ext_perp"], nan=0.0)
        perp_minus_bin_bp = np.where(np.isfinite(bin_g), (ext_perp - bin_g) * 10000.0, 0.0)
        perp_minus_bin_snr = np.where(np.isfinite(bin_g) & np.isfinite(sig), np.clip((ext_perp - bin_g) / sig, -6.0, 6.0), 0.0)

        # 3. 30s index anti-chase SNR (ODD!)
        r30_snr = np.where(np.isfinite(sig), np.clip(r30 / sig, -6.0, 6.0), 0.0)

        # 4. 1s perp impulse delta (ODD!)
        d_perp_1s = pd.Series(ext_perp).diff(1).fillna(0.0).to_numpy()
        d_perp_1s_snr = np.where(np.isfinite(sig), np.clip(d_perp_1s / sig, -6.0, 6.0), 0.0)

        out[a] = {
            "vol_exp": vol_exp,
            "perp_minus_bin_bp": perp_minus_bin_bp,
            "perp_minus_bin_snr": perp_minus_bin_snr,
            "r1_bp": r1 * 10000.0,
            "r30_snr": r30_snr,
            "d_perp_1s_snr": d_perp_1s_snr,
            "d_perp_1s_bp": d_perp_1s * 10000.0,
        }
    return out


def make_sigs_v23(
    df: pd.DataFrame,
    vec: dict,
    ext: dict,
    v23: dict,
    x6: dict | None = None,
    *,
    w_lead: float = 0.12,
    w_med: float = 0.20,
    w_perp: float = 0.50,
    w_prem: float = 0.14,
    w_oth: float = 0.04,
    c_chase10: float = 0.12,
    c_chase30: float = 0.0,
    c_perp_ex: float = 0.0,        # Soft penalty on (ext_perp - bin_gap)/sig (ODD!)
    c_d_perp1: float = 0.0,        # Bonus on 1s perp impulse acceleration (ODD!)
    vol_exp_pow: float = 0.0,      # Soft multiplier clip(vol_exp, 0.5, 2.0) ** vol_exp_pow (EVEN!)
    min_vol_exp: float = 0.0,      # Hard EVEN gate: vol_exp >= min_vol_exp
    max_perp_ex_bp: float = 999.0, # Hard EVEN gate: sgn*(ext_perp - bin_gap)*1e4 <= max_perp_ex_bp
    max_r1_bp: float = 999.0,      # Hard EVEN gate: sgn*r1_bp <= max_r1_bp
    min_d_perp1_bp: float = -999.0,# Hard EVEN gate: sgn*d_perp_1s_bp >= min_d_perp1_bp
    liq_veto_usd: float = 0.0,
    score_thr: float = 0.85,
    min_lead_bps: float = 8.0,
) -> list[dict]:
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

        sc = (
            w_lead * _snr(d["leaders"])
            + w_med * _snr(d["shadow_med"])
            + w_perp * _snr(d["ext_perp"])
            + w_prem * _snr(d["prem_gap"])
            + w_oth * _snr(other_lr)
            - c_chase10 * e["mom10_snr"]
        )
        if c_chase30 != 0.0:
            sc = sc - c_chase30 * p["r30_snr"]
        if c_perp_ex != 0.0:
            sc = sc - c_perp_ex * p["perp_minus_bin_snr"]
        if c_d_perp1 != 0.0:
            sc = sc + c_d_perp1 * p["d_perp_1s_snr"]
        if vol_exp_pow != 0.0:
            sc = sc * (np.clip(p["vol_exp"], 0.5, 2.0) ** vol_exp_pow)

        sc = np.where(valid, sc, np.nan)
        sgn = np.where(sc >= 0.0, 1.0, -1.0)
        ok = np.isfinite(sc) & (np.abs(sc) >= score_thr)
        if min_lead_bps > 0.0:
            ok &= ((sgn * d["lead_bps"]) >= min_lead_bps)
        if min_vol_exp > 0.0:
            ok &= (p["vol_exp"] >= min_vol_exp)
        if max_perp_ex_bp < 500.0:
            ok &= ((sgn * p["perp_minus_bin_bp"]) <= max_perp_ex_bp)
        if max_r1_bp < 500.0:
            ok &= ((sgn * p["r1_bp"]) <= max_r1_bp)
        if min_d_perp1_bp > -500.0:
            ok &= ((sgn * p["d_perp_1s_bp"]) >= min_d_perp1_bp)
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
    for name, df, nb, use_x6 in (("ALL-111.9h", df_all, 10, False), ("RICH-40h", df_rich, 8, True), ("633-23.5h", df_633, 8, True)):
        vec = compute_dynamic_v2_vectorized(df)
        ext = precompute_rich_1s_features(df, vec, None)
        v23 = precompute_v23_physics(df, vec, ext)
        x6 = build_extra633(df, vec) if use_x6 else None
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
        pools[name] = (df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb)

    def ev(pname, kw, cd=120):
        df, vec, ext, v23, x6, idx_map, s_ts, e_ts, nb = pools[pname]
        kw2 = dict(kw)
        if x6 is not None and "liq_veto_usd" not in kw2:
            kw2["liq_veto_usd"] = 50000.0
        return simulate_1s_5slot(make_sigs_v23(df, vec, ext, v23, x6, **kw2), idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=cd, n_blocks=nb)

    base_v22 = dict(score_thr=0.85, min_lead_bps=8.0)

    print("================ ROUND S19: INDIVIDUAL ORTHOGONAL MECHANISM ABLATIONS (vs V2.2-C7) ================", flush=True)
    for pname in ("ALL-111.9h", "RICH-40h"):
        print(f"\n--- [{pname}] ---", flush=True)
        rb = ev(pname, base_v22, 120)
        report_line("BASE 1s V2.2-C7 (.85/8 c120)", rb)
        for tag, add in [
            ("S19a: vol_exp >= 0.85 (hard EVEN)",       dict(min_vol_exp=0.85)),
            ("S19b: vol_exp >= 1.00 (ignition!)",       dict(min_vol_exp=1.00)),
            ("S19c: vol_exp >= 1.15 (strong ign)",      dict(min_vol_exp=1.15)),
            ("S19d: vol_exp soft pow=0.25",             dict(vol_exp_pow=0.25)),
            ("S19e: vol_exp soft pow=0.40",             dict(vol_exp_pow=0.40)),
            ("S19f: perp_ex_bp <= +10bp (Spot+Perp)",   dict(max_perp_ex_bp=10.0)),
            ("S19g: perp_ex_bp <= +6bp  (Tight sync)",  dict(max_perp_ex_bp=6.0)),
            ("S19h: perp_ex_bp <= +3bp  (Strict sync)", dict(max_perp_ex_bp=3.0)),
            ("S19i: soft c_perp_ex=0.15",               dict(c_perp_ex=0.15)),
            ("S19j: soft c_perp_ex=0.25",               dict(c_perp_ex=0.25)),
            ("S19k: stale idx freeze r1 <= +2bp",       dict(max_r1_bp=2.0)),
            ("S19l: stale idx freeze r1 <= +0.5bp",     dict(max_r1_bp=0.5)),
            ("S19m: 30s anti-chase c_chase30=0.08",     dict(c_chase30=0.08)),
            ("S19n: 30s anti-chase c_chase30=0.15",     dict(c_chase30=0.15)),
            ("S19o: 1s perp accel c_d_perp1=0.12",      dict(c_d_perp1=0.12)),
            ("S19p: 1s perp accel d_perp1 >= 0bp",      dict(min_d_perp1_bp=0.0)),
            ("S19q: high score tail thr=1.15",          dict(score_thr=1.15)),
            ("S19r: high score tail thr=1.35",          dict(score_thr=1.35)),
            ("S19s: high score tail thr=1.55",          dict(score_thr=1.55)),
        ]:
            report_line(tag, ev(pname, {**base_v22, **add}, 120), rb)

    print("\n================ ROUND S20: COMBINED ORTHOGONAL V2.3 CANDIDATES TOWARD 80%+ WR ================", flush=True)
    combos = [
        ("V23-1: vol_exp>=1.00 + perp_ex<=6bp (.80/8)",        dict(score_thr=0.80, min_lead_bps=8.0, min_vol_exp=1.00, max_perp_ex_bp=6.0)),
        ("V23-2: vol_exp>=1.00 + perp_ex<=6bp (.85/8)",        dict(score_thr=0.85, min_lead_bps=8.0, min_vol_exp=1.00, max_perp_ex_bp=6.0)),
        ("V23-3: vol_exp>=1.05 + perp_ex<=5bp (.85/8)",        dict(score_thr=0.85, min_lead_bps=8.0, min_vol_exp=1.05, max_perp_ex_bp=5.0)),
        ("V23-4: vol_exp>=1.00 + c_perp_ex=.20 (.80/8)",       dict(score_thr=0.80, min_lead_bps=8.0, min_vol_exp=1.00, c_perp_ex=0.20)),
        ("V23-5: vol_exp^0.35 + c_perp_ex=.20 (.85/8)",        dict(score_thr=0.85, min_lead_bps=8.0, vol_exp_pow=0.35, c_perp_ex=0.20)),
        ("V23-6: vol_exp^0.35 + c_perp_ex=.20 (.95/8)",        dict(score_thr=0.95, min_lead_bps=8.0, vol_exp_pow=0.35, c_perp_ex=0.20)),
        ("V23-7: vol_exp^0.35 + c_perp_ex=.20 + ch30=.10 (.85)", dict(score_thr=0.85, min_lead_bps=8.0, vol_exp_pow=0.35, c_perp_ex=0.20, c_chase30=0.10)),
        ("V23-8: vol_exp^0.35 + c_perp_ex=.20 + ch30=.10 (1.0)", dict(score_thr=1.00, min_lead_bps=8.0, vol_exp_pow=0.35, c_perp_ex=0.20, c_chase30=0.10)),
        ("V23-9: vol_exp^0.35 + perp_ex<=6bp + ch30=.10 (.90)",  dict(score_thr=0.90, min_lead_bps=8.0, vol_exp_pow=0.35, max_perp_ex_bp=6.0, c_chase30=0.10)),
        ("V23-10:vol_exp>=1.00 + perp_ex<=6bp + r1<=2bp (.85)",  dict(score_thr=0.85, min_lead_bps=8.0, min_vol_exp=1.00, max_perp_ex_bp=6.0, max_r1_bp=2.0)),
        ("V23-11:vol_exp^0.40 + c_perp_ex=.20 (1.15/8 Sniper)",  dict(score_thr=1.15, min_lead_bps=8.0, vol_exp_pow=0.40, c_perp_ex=0.20)),
        ("V23-12:vol_exp^0.40 + c_perp_ex=.20 (1.30/8 Sniper)",  dict(score_thr=1.30, min_lead_bps=8.0, vol_exp_pow=0.40, c_perp_ex=0.20)),
        ("V23-13:vol_exp>=1.05 + perp_ex<=6bp (1.05/8 Sniper)",  dict(score_thr=1.05, min_lead_bps=8.0, min_vol_exp=1.05, max_perp_ex_bp=6.0)),
        ("V23-14:vol_exp^0.35 + c_perp_ex=.20 + d_p1=.10 (.95)", dict(score_thr=0.95, min_lead_bps=8.0, vol_exp_pow=0.35, c_perp_ex=0.20, c_d_perp1=0.10)),
    ]
    for pname in ("ALL-111.9h", "RICH-40h", "633-23.5h"):
        print(f"\n--- [{pname}] ---", flush=True)
        rb = ev(pname, base_v22, 120)
        report_line("BASE 1s V2.2-C7 (.85/8 c120)", rb)
        for tag, kw in combos:
            report_line(tag, ev(pname, kw, 120), rb)

    print(f"\nCompleted S19-S20 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
