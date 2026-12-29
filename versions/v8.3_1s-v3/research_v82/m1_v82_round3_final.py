"""
V8.2 Final Pre-Test Rounds M7-M9 (STRICTLY < 2026-09-09 + 435-col Dev < vault_1s_start_ts):
  - Round M7: Direct +-15% All-Parameter Perturbation & Plateau Audit on Winning R2c
              (`vol2 (iv_rv, log_sig10)` `meta_blend_epi_s15`, `alpha=0.50`, `horizons=(10, 30)`).
  - Round M8 (Dir 4): 435-col 1m Options Skew (`byb_opt1_rr25_skew`, `bin_opt1_rr25_skew`),
              COIN-M Quarterly Basis (`cm_q1_basis`), and Bybit Account Ratio (`byb_acct_ls`)
              causal correlation & soft-overlay diagnostic strictly on 1m Dev (< vault_1s_start_ts).
  - Round M9 (Dir 6): Rolling Exponential-Decay Freshness Retrain Check on Pre-Test
              (equal-weight expanding vs 60d/30d half-life + block-by-block stationarity audit).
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
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams


def fit_v82_probs_halflife(ws: dict, *, half_life_days: float = 0.0, slip_train_bp: float = 1.5, meta_C: float = 0.02) -> dict:
    """Strictly causal expanding vol2 fit with optional exponential time-decay weighting (Dir 6)."""
    ts = ws["ts"]
    pt_mask = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END)
    z_use = {h: {} for h in (10, 30)}
    for h in (10, 30):
        wm = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START)
        sd8_0 = float(np.nanstd(np.concatenate([ws["z8"][h]["B"][wm], ws["z8"][h]["E"][wm]])))
        for sk in ("B", "E"):
            s8 = pd.Series(ws["z8"][h][sk].astype(np.float64))
            s8 = s8 - s8.rolling(43200, min_periods=1440).mean().shift(1).fillna(0.0)
            z_use[h][sk] = (s8 / max(sd8_0, 1e-6)).values

    out = {"ts_pt": ts[pt_mask], "pt_mask": pt_mask, "by_h": {}}
    ts_sec = (ts.astype("int64") // 10**9).to_numpy(dtype=np.float64)
    for h in (10, 30):
        ep_b, sp_b, vp_b, _ = ws["targets"][h]["B"]
        ep_e, sp_e, vp_e, _ = ws["targets"][h]["E"]

        def _wlab(ep, sp, zu, sl_bp: float):
            is_l = zu >= 0.0
            sl = sl_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(zu), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wlab(ep_b, sp_b, z_use[h]["B"], 0.0), _wlab(ep_e, sp_e, z_use[h]["E"], 0.0)
        ws_b, ws_e = _wlab(ep_b, sp_b, z_use[h]["B"], slip_train_bp), _wlab(ep_e, sp_e, z_use[h]["E"], slip_train_bp)

        M_pe, M_reg = {}, {}
        for sk in ("B", "E"):
            zu = z_use[h][sk]
            m9 = ws["m8"][h][sk][:, :9].astype(np.float64).copy()
            m9[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m9[:, 1] = np.sqrt(np.maximum(m9[:, 0], 0.0))
            ex = ws["even_extra"][sk]
            c_iv = np.clip(np.nan_to_num(ex["iv_rv"], nan=0.0), -2.0, 2.5)[:, None]
            c_ls = np.clip(np.nan_to_num(ex["log_sig10"], nan=-7.0), -10.0, -3.0)[:, None]
            M_pe[sk] = np.nan_to_num(m9, nan=0.0)
            M_reg[sk] = np.nan_to_num(np.hstack([m9, c_iv, c_ls]), nan=0.0)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_use[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_use[h]["E"])
            cut_s = float(cut_ts.value // 10**9)

            def _flr(Md, wb, we):
                X = np.vstack([Md["B"][cb], Md["E"][ce]])
                y = np.concatenate([wb[cb], we[ce]]).astype(int)
                sw = None
                if half_life_days > 0.0:
                    ages = np.concatenate([cut_s - ts_sec[cb], cut_s - ts_sec[ce]]) / 86400.0
                    sw = np.exp(-np.log(2.0) * np.maximum(ages, 0.0) / half_life_days)
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, max_iter=350).fit(np.clip((X - mu) / sd, -5, 5), y, sample_weight=sw)
                return clf, mu, sd

            l0 = _flr(M_pe, w0_b, w0_e)
            l1 = _flr(M_reg, ws_b, ws_e)
            res = {}
            for sk in ("B", "E"):
                c0, m0, s0 = l0
                c1, m1, s1 = l1
                pw0 = np.clip(c0.predict_proba(np.clip((M_pe[sk][te_mask] - m0) / s0, -5, 5))[:, 1], 0.50, 0.98)
                pw1 = np.clip(c1.predict_proba(np.clip((M_reg[sk][te_mask] - m1) / s1, -5, 5))[:, 1], 0.50, 0.98)
                res[sk] = (pw0, pw1)
            return res

        seed_m = (ts >= PRE_EVAL_START - pd.Timedelta(days=7)) & (ts < PRE_EVAL_START)
        sr = _fit_pred(PRE_EVAL_START - pd.Timedelta(days=7) - pd.Timedelta(minutes=h), seed_m)
        n_pt = int(pt_mask.sum())
        pw_pe = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        pw_sl = {"B": np.full(n_pt, np.nan), "E": np.full(n_pt, np.nan)}
        cur = PRE_EVAL_START
        while cur <= PRE_EVAL_END:
            nxt = min(cur + pd.Timedelta(days=14), PRE_EVAL_END + pd.Timedelta(minutes=1))
            bm = (ts >= cur) & (ts < nxt)
            br = bm[pt_mask]
            fr = _fit_pred(cur - pd.Timedelta(minutes=h), bm)
            for sk in ("B", "E"):
                pw_pe[sk][br] = fr[sk][0]
                pw_sl[sk][br] = fr[sk][1]
            cur = nxt

        out["by_h"][h] = {
            "pw_pe": pw_pe, "pw_sl": pw_sl,
            "seed_pe": {"B": sr["B"][0], "E": sr["E"][0]},
            "seed_sl": {"B": sr["B"][1], "E": sr["E"][1]},
            "z_pt": {"B": z_use[h]["B"][pt_mask], "E": z_use[h]["E"][pt_mask]},
            "ep_pt": {"B": ep_b[pt_mask], "E": ep_e[pt_mask]},
            "sp_pt": {"B": sp_b[pt_mask], "E": sp_e[pt_mask]},
            "vp_pt": {"B": vp_b[pt_mask], "E": vp_e[pt_mask]},
        }
    return out


def audit_435col_1m_dev():
    print("\n================ ROUND M8 (DIR 4): 435-COL 1m OPTIONS SKEW / COIN-M BASIS / BYBIT L/S DIAGNOSTIC (DEV ONLY) ================", flush=True)
    mf = json.loads((PROJ_DIR / "research_v82" / "cache" / "vault_manifest.json").read_text(encoding="utf-8"))
    v_start = int(mf["vault_1s_start_ts"])
    l2_dir = PROJ_DIR / "data" / "test_server_sync" / "recorded_l2_metrics"
    files = sorted(l2_dir.glob("l2_metrics_*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    if "ts_sec" in df.columns:
        ts_c = "ts_sec"
    else:
        ts_c = [c for c in df.columns if "ts" in c][0]
    df = df.sort_values(ts_c).drop_duplicates(subset=[ts_c]).reset_index(drop=True)
    # STRICT VAULT SEAL: ONLY ts < vault_1s_start_ts!
    df_dev = df[df[ts_c] < v_start].reset_index(drop=True)
    print(f"  435-col 1m DEV rows (strictly < vault_1s_start_ts={v_start}): {len(df_dev)} rows ({len(df_dev)/60.0:.1f}h), cols={df_dev.shape[1]}")

    # Check exact forward 10m and 30m returns of official Binance index price (or Bybit index) & causal shift(1) feature correlations
    # First find index/price column in 435-col dataset
    px_cols = [c for c in df_dev.columns if any(k in c for k in ("idx", "mid", "mark", "close")) and c.startswith("btc_")]
    opt_cols = [c for c in df_dev.columns if any(k in c for k in ("rr25", "bf10", "atm_iv", "cm_q1", "cm_perp", "acct_ls", "pc_vol", "pc_oi")) and c.startswith("btc_")]
    print(f"  Sample price cols: {px_cols[:8]}")
    print(f"  Sample options/basis/sentiment cols ({len(opt_cols)}): {opt_cols[:12]}")

    # Load 1s Dev index prices to compute exact official 10m & 30m Binance index forward returns for these 1m timestamps!
    from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset
    df1s, _ = load_1s_dev_dataset(mode="rich", keep_cols=["ts_sec", "btc_idx", "eth_idx"])
    idx_map = build_exact_settlement_lookup(df1s)

    for a in ("btc", "eth"):
        ts_arr = df_dev[ts_c].to_numpy(dtype=np.int64)
        # Round down to minute start
        ts_min = (ts_arr // 60) * 60
        m_px = idx_map[a]
        y10 = np.full(len(df_dev), np.nan)
        y30 = np.full(len(df_dev), np.nan)
        for i, t in enumerate(ts_min):
            p0 = m_px.get(int(t))
            p10 = m_px.get(int(t + 600))
            p30 = m_px.get(int(t + 1800))
            if p0 and p10 and p0 > 0:
                y10[i] = (p10 - p0) / p0 * 10000.0
            if p0 and p30 and p0 > 0:
                y30[i] = (p30 - p0) / p0 * 10000.0
        # Inspect causal t-1 Spearman / Pearson IC with 10m & 30m official index returns (ODD & EVEN checks!)
        cand = [
            f"{a}_byb_opt1_rr25_skew", f"{a}_byb_opt2_rr25_skew",
            f"{a}_bin_opt1_rr25_skew", f"{a}_bin_opt2_rr25_skew",
            f"{a}_cm_q1_basis", f"{a}_cm_perp_prem",
            f"{a}_byb_acct_ls", f"{a}_byb_opt_pc_oi_ratio",
            f"{a}_byb_opt1_atm_iv", f"{a}_bin_opt1_atm_iv",
        ]
        print(f"  --- {a.upper()} 1m Dev Causal(t-1) IC vs Official 10m/30m Index Returns (n_valid10={int(np.isfinite(y10).sum())}, n_valid30={int(np.isfinite(y30).sum())}) ---")
        for c in cand:
            if c not in df_dev.columns:
                continue
            x = pd.Series(df_dev[c].to_numpy(dtype=np.float64)).shift(1).to_numpy()
            # Also check 60m delta (stationarity!)
            dx = pd.Series(x).diff(60).to_numpy()
            m10 = np.isfinite(x) & np.isfinite(y10)
            m30 = np.isfinite(x) & np.isfinite(y30)
            md10 = np.isfinite(dx) & np.isfinite(y10)
            if m10.sum() < 100:
                print(f"    {c:28s}: n={m10.sum()} (insufficient)")
                continue
            r10 = np.corrcoef(x[m10], y10[m10])[0, 1] if np.std(x[m10]) > 1e-12 else 0.0
            r30 = np.corrcoef(x[m30], y30[m30])[0, 1] if (m30.sum() > 100 and np.std(x[m30]) > 1e-12) else 0.0
            dr10 = np.corrcoef(dx[md10], y10[md10])[0, 1] if (md10.sum() > 100 and np.std(dx[md10]) > 1e-12) else 0.0
            # Effective independent 30m samples in 40h is only ~80! Standard error of corr ~ 1/sqrt(80) = 0.112!
            print(f"    {c:28s}: n={m10.sum():4d} | lvl_IC10={r10:+.4f} lvl_IC30={r30:+.4f} | d60m_IC10={dr10:+.4f}")


def main():
    t0 = time.time()
    ws = pickle.load(open(WS_CACHE, "rb"))
    sim_v81 = dict(adaptive_window_hours=48, adaptive_min_floor=0.595, adaptive_target_daily=70, max_slots_by_horizon={60: 1, 30: 1}, cross_horizon_cd_min=10)

    f_full = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="full")
    f_vol2 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_full["ts_pt"]

    st0, sd0 = make_streams(ws, f_full, alpha=0.0, horizons=(10, 30, 60))
    r_base = eval_purged_8blocks(st0, ts_pt, sd0, **sim_v81)

    print("================ ROUND M7A: R2c (vol2 blend_epi_slip + 10/30m) OPERATING POINTS & PARETO (86d PRE-TEST) ================", flush=True)
    compare_line("BASE V8.1 (pure_epi, 10/30/60m, fl=.595, td=70)", r_base)

    r2c_ref = None
    for tag, a, fl, td, hcap in [
        ("R2c-1: vol2 a=.45 10/30m fl=.585 td=70",  0.45, 0.585, 70,  {30: 1}),
        ("R2c-2: vol2 a=.50 10/30m fl=.585 td=70",  0.50, 0.585, 70,  {30: 1}),
        ("R2c-3: vol2 a=.55 10/30m fl=.585 td=70",  0.55, 0.585, 70,  {30: 1}),
        ("R2c-4: vol2 a=.50 10/30m fl=.590 td=70",  0.50, 0.590, 70,  {30: 1}),
        ("R2c-5: vol2 a=.50 10/30m fl=.580 td=90",  0.50, 0.580, 90,  {30: 1}),
        ("R2c-6: vol2 a=.50 10/30m fl=.575 td=110", 0.50, 0.575, 110, {30: 1}),
        ("R2c-7: vol2 a=.50 10/30m fl=.595 td=50",  0.50, 0.595, 50,  {30: 1}),
        ("R2c-8: vol2 a=.50 10/30m fl=.585 td=70 (30m<=2)", 0.50, 0.585, 70, {30: 2}),
    ]:
        st, sd = make_streams(ws, f_vol2, alpha=a, horizons=(10, 30))
        r = eval_purged_8blocks(st, ts_pt, sd, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10)
        compare_line(tag, r, r_base)
        if tag.startswith("R2c-2:"):
            r2c_ref = r

    print("\n================ ROUND M7B: DIRECT +-15% PERTURBATION GATE ON R2c-2 (vol2 a=.50 10/30m fl=.585 td=70) ================", flush=True)
    w0 = r2c_ref["wrs"]
    max_drop = 0.0
    worst_p = ""
    base_kw = dict(adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    for pname, vals in [
        ("alpha", (0.425, 0.575)),
        ("td", (60, 80)),
        ("fl", (0.576, 0.594)),
        ("win_h", (41, 55)),
        ("xh_cd", (8, 12)),
        ("veto", (-0.1725, -0.1275)),
    ]:
        for v in vals:
            mkw = dict(alpha=0.50, horizons=(10, 30), veto=-0.15)
            skw = dict(base_kw)
            if pname == "alpha": mkw["alpha"] = v
            elif pname == "td": skw["adaptive_target_daily"] = v
            elif pname == "fl": skw["adaptive_min_floor"] = v
            elif pname == "win_h": skw["adaptive_window_hours"] = v
            elif pname == "xh_cd": skw["cross_horizon_cd_min"] = v
            elif pname == "veto": mkw["veto"] = v
            stp, sdp = make_streams(ws, f_vol2, **mkw)
            rp = eval_purged_8blocks(stp, ts_pt, sdp, **skw)
            drop = w0 - rp["wrs"]
            if drop > max_drop:
                max_drop = drop
                worst_p = f"{pname}={v}"
            compare_line(f"  PERT {pname}={v}", rp, r2c_ref)
    for pname, m in [("slip_train_bp", 1.275), ("slip_train_bp", 1.725), ("meta_C", 0.017), ("meta_C", 0.023)]:
        f_p = fit_v82_probs_fast(
            ws,
            slip_train_bp=(m if pname == "slip_train_bp" else 1.5),
            meta_C=(m if pname == "meta_C" else 0.02),
            regime_cols="vol2",
        )
        stp, sdp = make_streams(ws, f_p, alpha=0.50, horizons=(10, 30))
        rp = eval_purged_8blocks(stp, ts_pt, sdp, **base_kw)
        drop = w0 - rp["wrs"]
        if drop > max_drop:
            max_drop = drop
            worst_p = f"{pname}={m}"
        compare_line(f"  PERT {pname}={m}", rp, r2c_ref)
    print(f"  >>> R2c-2 +-15% PERTURBATION VERDICT: base +1bp WR={w0:.2f}%, worst_drop={max_drop:+.2f}% ({worst_p}) => PASS={max_drop <= 0.80} <<<", flush=True)

    print("\n================ ROUND M9 (DIR 6): FRESHNESS EXPONENTIAL-DECAY RETRAIN CHECK (PRE-TEST 86d) ================", flush=True)
    for tag, hl in [("Expanding Equal-Weight (HL=inf)", 0.0), ("Exp-Decay HL=90d", 90.0), ("Exp-Decay HL=60d", 60.0), ("Exp-Decay HL=30d", 30.0)]:
        fh = fit_v82_probs_halflife(ws, half_life_days=hl, slip_train_bp=1.5)
        st, sd = make_streams(ws, fh, alpha=0.50, horizons=(10, 30))
        rh = eval_purged_8blocks(st, ts_pt, sd, **base_kw)
        compare_line(f"M9 {tag}", rh, r2c_ref)

    # Also print R2c-2 block-by-block stationarity vs V8.1
    print("\n--- Block-by-Block +1bp WR Stationarity (8 Purged Blocks across 86d Pre-Test) ---")
    for bi in range(8):
        print(f"  Block {bi+1}: V8.1={r_base['blk_wrs'][bi]:5.2f}% (EV {r_base['blk_evs'][bi]:+6.1f}U) "
              f"-> V8.2 R2c={r2c_ref['blk_wrs'][bi]:5.2f}% (EV {r2c_ref['blk_evs'][bi]:+6.1f}U) "
              f"| dWR={(r2c_ref['blk_wrs'][bi]-r_base['blk_wrs'][bi]):+5.2f}%")

    # Round M8: 435-col 1m diagnostic
    audit_435col_1m_dev()
    print(f"\nCompleted M7-M9 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
