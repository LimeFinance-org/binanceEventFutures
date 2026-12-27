"""
1m V8.3 Rounds M11-M14 (STRICTLY PRE-TEST < 2026-09-09, 86 DAYS, 8 PURGED BLOCKS):
Explores pushing 1m real +1bp lock-in WR from V8.2's 62.3% toward 70%-80% via:
  - Round M11: Pure Slippage-Aware Strictly-EVEN Regime Meta (`alpha in [0.7, 0.85, 1.0]`,
               `slip_train_bp in [1.5, 2.0, 2.5]`) incorporating ALL newly verified high-spread
               EVEN factors (`iv_rv`, `log_sig10`, `g7_disp`, `jump1s`, `s_shadow` anti-frontrun!).
  - Round M12: Stage-2 Tail-Specialist Mirror Meta-Labeler (trained strictly purged ONLY on top-25%
               high-conviction `|z|` rows so 100% of regularization & decision boundary targets
               separating 60% false breakouts from 72%-80% true breakouts!).
  - Round M13: Clean Low-DOF Regime Quality Gates (`iv_rv <= c1`, `log_sig10 >= c2`, `g7_disp <= c3`,
               `s_shadow <= c4`) + High-WR Sniper Frontier (`2/d .. 18/d`) + 8/8 Block Consistency!
"""

from __future__ import annotations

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

from config import PAYOUT_BY_HORIZON
from eval_harness import PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams


def fit_v83_tail_specialist(
    ws: dict,
    *,
    slip_train_bp: float = 1.5,
    meta_C: float = 0.02,
    tail_q: float = 0.0,         # 0.0 = all rows; 0.70 = fit ONLY on top 30% |z| tail!
    add_shadow_anti_frontrun: bool = False,
    add_g7_jump: bool = False,
) -> dict:
    """Strictly causal expanding-fold V8.3 meta builder (zero lookahead, 100% EVEN meta features!)."""
    ts = pd.DatetimeIndex(ws["ts"])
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
            sgn = np.where(zu >= 0.0, 1.0, -1.0)
            m9 = ws["m8"][h][sk][:, :9].astype(np.float64).copy()
            m9[:, 0] = np.abs(np.nan_to_num(zu, nan=0.0))
            m9[:, 1] = np.sqrt(np.maximum(m9[:, 0], 0.0))
            ex = ws["even_extra"][sk]
            c_iv = np.clip(np.nan_to_num(ex["iv_rv"], nan=0.0), -2.0, 2.5)[:, None]
            c_ls = np.clip(np.nan_to_num(ex["log_sig10"], nan=-7.0), -10.0, -3.0)[:, None]
            cols = [m9, c_iv, c_ls]
            if add_g7_jump:
                c_gd = np.clip(np.nan_to_num(ex["g7_disp"], nan=0.1), 0.0, 2.0)[:, None]
                c_jp = np.clip(np.nan_to_num(ex["jump1s"], nan=0.5), 0.0, 1.0)[:, None]
                cols.extend([c_gd, c_jp])
            if add_shadow_anti_frontrun:
                s_sh = np.clip(sgn * np.nan_to_num(ws["sh_full"][sk], nan=0.0), -3.0, 3.0)[:, None]
                cols.append(s_sh)
            M_pe[sk] = np.nan_to_num(m9, nan=0.0)
            M_reg[sk] = np.nan_to_num(np.hstack(cols), nan=0.0)

        def _fit_pred(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_b) & np.isfinite(z_use[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(w0_e) & np.isfinite(z_use[h]["E"])

            def _flr(Md, wb, we, use_tail: bool):
                if use_tail and tail_q > 0.0:
                    az_all = np.concatenate([np.abs(z_use[h]["B"][cb]), np.abs(z_use[h]["E"][ce])])
                    q_cut = float(np.quantile(az_all, tail_q))
                    cb_t = cb & (np.abs(z_use[h]["B"]) >= q_cut)
                    ce_t = ce & (np.abs(z_use[h]["E"]) >= q_cut)
                else:
                    cb_t, ce_t = cb, ce
                X = np.vstack([Md["B"][cb_t], Md["E"][ce_t]])
                y = np.concatenate([wb[cb_t], we[ce_t]]).astype(int)
                mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
                clf = LogisticRegression(C=meta_C, max_iter=350).fit(np.clip((X - mu) / sd, -5, 5), y)
                return clf, mu, sd

            l0 = _flr(M_pe, w0_b, w0_e, False)
            l1 = _flr(M_reg, ws_b, ws_e, True)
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


def make_streams_v83(
    ws: dict, fit_d: dict, *,
    alpha: float = 1.0,
    veto_lo: float = -0.15,
    veto_hi: float = 99.0,      # Anti-frontrun cap on sgn * shadow!
    max_iv_rv: float = 99.0,
    min_sig10_bp: float = 0.0,
    max_g7_disp: float = 99.0,
    min_xasset: float = -99.0,
):
    pt = fit_d["pt_mask"]
    streams, seeds = [], []
    min_ls = np.log(max(min_sig10_bp / 10000.0, 1e-9)) if min_sig10_bp > 0 else -99.0
    for h in (10, 30):
        bh = fit_d["by_h"][h]
        for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
            pw = (1.0 - alpha) * bh["pw_pe"][sk] + alpha * bh["pw_sl"][sk]
            zt = bh["z_pt"][sk]
            prob = np.where(zt > 0.0, pw, np.where(zt < 0.0, 1.0 - pw, 0.5))
            sd_pw = (1.0 - alpha) * bh["seed_pe"][sk] + alpha * bh["seed_sl"][sk]
            seeds.append(sd_pw)

            sgn = np.where(prob >= 0.5, 1.0, -1.0)
            s_sh = sgn * np.nan_to_num(ws["sh_full"][sk][pt], nan=0.0)
            allow = (s_sh >= veto_lo)
            if veto_hi < 50.0:
                allow &= (s_sh <= veto_hi)
            ex = ws["even_extra"][sk]
            if max_iv_rv < 50.0:
                allow &= (np.nan_to_num(ex["iv_rv"][pt], nan=0.0) <= max_iv_rv)
            if min_sig10_bp > 0.0:
                allow &= (np.nan_to_num(ex["log_sig10"][pt], nan=-7.0) >= min_ls)
            if max_g7_disp < 50.0:
                allow &= (np.nan_to_num(ex["g7_disp"][pt], nan=0.0) <= max_g7_disp)
            if min_xasset > -50.0:
                xas = ws["m8"][h][sk][pt, 7]
                allow &= (np.nan_to_num(xas, nan=0.0) >= min_xasset)

            streams.append({
                "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                "probs": prob, "entry_price": bh["ep_pt"][sk], "settle_price": bh["sp_pt"][sk],
                "valid_px": bh["vp_pt"][sk], "allow_mask": allow,
            })
    return streams, np.concatenate(seeds)


def main():
    t0 = time.time()
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_v82 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_v82["ts_pt"]

    sim_base = dict(adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    st_b, sd_b = make_streams(ws, f_v82, alpha=0.50, horizons=(10, 30), veto=-0.15)
    r_v82 = eval_purged_8blocks(st_b, ts_pt, sd_b, **sim_base)

    print("================ ROUND M11-M12: PURE SLIP META + TAIL SPECIALIST (86d PRE-TEST) ================", flush=True)
    compare_line("BASE V8.2 (vol2 a=.50 10/30m td=70 fl=.585)", r_v82)

    f_sl15_all = fit_v83_tail_specialist(ws, slip_train_bp=1.5, tail_q=0.0,  add_g7_jump=False, add_shadow_anti_frontrun=False)
    f_sl20_all = fit_v83_tail_specialist(ws, slip_train_bp=2.0, tail_q=0.0,  add_g7_jump=False, add_shadow_anti_frontrun=False)
    f_sl15_ext = fit_v83_tail_specialist(ws, slip_train_bp=1.5, tail_q=0.0,  add_g7_jump=True,  add_shadow_anti_frontrun=True)
    f_sl20_ext = fit_v83_tail_specialist(ws, slip_train_bp=2.0, tail_q=0.0,  add_g7_jump=True,  add_shadow_anti_frontrun=True)
    f_tail70   = fit_v83_tail_specialist(ws, slip_train_bp=1.5, tail_q=0.70, add_g7_jump=True,  add_shadow_anti_frontrun=True)
    f_tail80   = fit_v83_tail_specialist(ws, slip_train_bp=2.0, tail_q=0.80, add_g7_jump=True,  add_shadow_anti_frontrun=True)

    for tag, fd, a, td, fl in [
        ("M11a: vol2 pure slip15 (a=1.0, td=70 fl=.56)", f_sl15_all, 1.0, 70, 0.560),
        ("M11b: vol2 pure slip15 (a=1.0, td=40 fl=.57)", f_sl15_all, 1.0, 40, 0.570),
        ("M11c: vol2 pure slip20 (a=1.0, td=40 fl=.55)", f_sl20_all, 1.0, 40, 0.550),
        ("M11d: ext(g7+jp+sh) sl15 (a=1.0, td=70 fl=.56)", f_sl15_ext, 1.0, 70, 0.560),
        ("M11e: ext(g7+jp+sh) sl15 (a=1.0, td=40 fl=.57)", f_sl15_ext, 1.0, 40, 0.570),
        ("M11f: ext(g7+jp+sh) sl15 (a=1.0, td=25 fl=.59)", f_sl15_ext, 1.0, 25, 0.590),
        ("M11g: ext(g7+jp+sh) sl20 (a=1.0, td=30 fl=.56)", f_sl20_ext, 1.0, 30, 0.560),
        ("M12a: TailSpec(q70) sl15 (a=1.0, td=40 fl=.57)", f_tail70,   1.0, 40, 0.570),
        ("M12b: TailSpec(q70) sl15 (a=1.0, td=20 fl=.60)", f_tail70,   1.0, 20, 0.600),
        ("M12c: TailSpec(q70) sl15 (a=1.0, td=10 fl=.63)", f_tail70,   1.0, 10, 0.630),
        ("M12d: TailSpec(q80) sl20 (a=1.0, td=25 fl=.57)", f_tail80,   1.0, 25, 0.570),
        ("M12e: TailSpec(q80) sl20 (a=1.0, td=12 fl=.60)", f_tail80,   1.0, 12, 0.600),
    ]:
        st, sd = make_streams_v83(ws, fd, alpha=a)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_base, "adaptive_target_daily": td, "adaptive_min_floor": fl})
        compare_line(tag, r, r_v82)

    print("\n================ ROUND M13: REGIME QUALITY GATES ON V8.2 & V8.3 TOWARD 70-80% ================", flush=True)
    for tag, fd, a, mkw, td, fl in [
        ("M13a: V8.2 + iv_rv <= 0.60",                          f_v82,      0.50, dict(max_iv_rv=0.60),                                        70, 0.585),
        ("M13b: V8.2 + iv_rv <= 0.40",                          f_v82,      0.50, dict(max_iv_rv=0.40),                                        70, 0.585),
        ("M13c: V8.2 + iv_rv <= 0.40 & sig10 >= 6bp",           f_v82,      0.50, dict(max_iv_rv=0.40, min_sig10_bp=6.0),                      70, 0.585),
        ("M13d: V8.2 + iv_rv <= 0.30 & sig10 >= 7bp & sh<=.15", f_v82,      0.50, dict(max_iv_rv=0.30, min_sig10_bp=7.0, veto_hi=0.15),        70, 0.585),
        ("M13e: V8.2 + sh in [-.15, +.10] (no frontrun!)",      f_v82,      0.50, dict(veto_hi=0.10),                                          70, 0.585),
        ("M13f: ext sl15 a=1 + iv<=.50 + sh<=.15 (td=40)",      f_sl15_ext, 1.00, dict(max_iv_rv=0.50, veto_hi=0.15),                          40, 0.570),
        ("M13g: ext sl15 a=1 + iv<=.40 + sig>=6bp (td=30)",     f_sl15_ext, 1.00, dict(max_iv_rv=0.40, min_sig10_bp=6.0),                      30, 0.580),
        ("M13h: ext sl15 a=1 + iv<=.30 + sig>=7bp + sh<=.15",   f_sl15_ext, 1.00, dict(max_iv_rv=0.30, min_sig10_bp=7.0, veto_hi=0.15),        25, 0.585),
        ("M13i: ext sl15 a=1 + iv<=.25 + sig>=8bp + xas>=0",    f_sl15_ext, 1.00, dict(max_iv_rv=0.25, min_sig10_bp=8.0, min_xasset=0.0),      25, 0.585),
        ("M13j: ext sl15 a=1 + extreme tail (td=12 fl=.62)",    f_sl15_ext, 1.00, dict(veto_hi=0.15),                                          12, 0.620),
        ("M13k: ext sl15 a=1 + ultra tail (td=6 fl=.65)",       f_sl15_ext, 1.00, dict(veto_hi=0.15),                                          6,  0.650),
    ]:
        st, sd = make_streams_v83(ws, fd, alpha=a, **mkw)
        r = eval_purged_8blocks(st, ts_pt, sd, **{**sim_base, "adaptive_target_daily": td, "adaptive_min_floor": fl})
        compare_line(tag, r, r_v82)

    print(f"\nCompleted M11-M13 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
