"""
Step 2 (Rounds 2b, 7b, 8–12): Fast Orthogonal Pillar Construction, Low-DOF Combiners,
Nested 8-Block Purged CV, 10m vs 30m Routing, Dual-Arm, Regime Gates, Joint V8.3 5-Slot,
Pareto Frontier, and Perturbation Stability Audit — STRICTLY ON DEV POOL (ts <= dev_end).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data_loader_1s_v3 import (
    CACHE_DIR,
    build_causal_shifted_df,
    build_mark_price_lookup,
    is_sn840_weekday_mask,
    load_dev_only_data,
)
from features_1s_v3 import (
    _col,
    _demean_causal,
    _liq_exh_imbal,
    _liq_exh_log,
    _roll_mean_valid,
    _roll_sum_z,
    _safe_imb,
    _vwap_flow,
    _zscore_even_scale,
    compute_legacy_shadow_baselines,
)
from sim_1s_sf2_exact import (
    BREAKEVEN_10M,
    BREAKEVEN_30M,
    fmt_row,
    precompute_settlement_arrays,
    simulate_1s_sf2,
)


def _mean_finite(arrs: list[np.ndarray], min_k: int = 1) -> np.ndarray:
    mat = np.column_stack(arrs)
    ok = np.isfinite(mat)
    cnt = ok.sum(axis=1)
    s = np.where(ok, mat, 0.0).sum(axis=1)
    return np.where(cnt >= min_k, s / np.maximum(cnt, 1), np.nan)


def _zmean_finite(arrs: list[np.ndarray], min_k: int = 1) -> np.ndarray:
    """Average strictly-ODD unit-RMS-scaled arrays, then re-scale by sqrt(cnt) so variance stays ~1."""
    zs = [a for a in arrs if a is not None]
    mat = np.column_stack(zs)
    ok = np.isfinite(mat)
    cnt = ok.sum(axis=1)
    s = np.where(ok, mat, 0.0).sum(axis=1)
    return np.where(cnt >= min_k, s / np.sqrt(np.maximum(cnt, 1.0)), np.nan)


def build_compact_pillars_and_gates(df_c: pd.DataFrame, base: dict) -> tuple[dict, dict]:
    """
    Fast (< 10s!) builder for strictly-causal, exact mirror-symmetric cross-venue orthogonal pillars
    (each pillar aggregates multiple venues of the SAME physical mechanism — low DOF, high SNR!).
    """
    P: dict[str, dict[str, np.ndarray]] = {"btc": {}, "eth": {}}
    G: dict[str, dict[str, np.ndarray]] = {"btc": {}, "eth": {}}

    for a in ("btc", "eth"):
        b = base[a]
        sig = np.where(np.isfinite(b["sig10"]) & (b["sig10"] > 0.0), b["sig10"], np.nan)
        def zs(x: np.ndarray, w: int = 3600, mp: int = 120) -> np.ndarray:
            return _zscore_even_scale(x, w=w, min_p=mp)

        # Anchor combo3_no_ev5 components
        bin_imb50_dm60 = _demean_causal(_safe_imb(_col(df_c, f"{a}_bid50"), _col(df_c, f"{a}_ask50")), 60, 15)
        byb_perp_fl60 = _roll_mean_valid(np.nan_to_num(_col(df_c, f"{a}_byb_perp_flow1s"), nan=0.0), 60, 15)
        lb3 = (
            np.nan_to_num(_col(df_c, f"{a}_liq_buy_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_byb_liq_buy_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_okx_liq_buy_qv1s"), nan=0.0)
        )
        ls3 = (
            np.nan_to_num(_col(df_c, f"{a}_liq_sell_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_byb_liq_sell_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_okx_liq_sell_qv1s"), nan=0.0)
        )
        liq3_exh300 = _liq_exh_imbal(lb3, ls3, 300)
        liq3_logexh300 = _liq_exh_log(lb3, ls3, 300)
        liq3_exh60 = _liq_exh_imbal(lb3, ls3, 60)
        liq3_exh600 = _liq_exh_imbal(lb3, ls3, 600)
        liq3_logexh600 = _liq_exh_log(lb3, ls3, 600)
        P[a]["c3_imb50"] = zs(bin_imb50_dm60)
        P[a]["c3_liq300"] = zs(liq3_exh300)
        P[a]["c3_bybfl60"] = zs(byb_perp_fl60)

        # ---- PILLAR 1: Options RR25 Skew Reversal (3-exchange consensus, <= t-60s, ODD!) ----
        # Negative sign verified across ALL 3 exchanges (Binance, Bybit, Gate) in R7!
        sk1_list = [zs(-_demean_causal(_col(df_c, f"l2_{a}_{ex}opt1_rr25_skew"), 1800, 120), 7200, 240)
                    for ex in ("", "byb_", "gate_") if f"l2_{a}_{ex}opt1_rr25_skew" in df_c.columns]
        sk2_list = [zs(-_demean_causal(_col(df_c, f"l2_{a}_{ex}opt2_rr25_skew"), 1800, 120), 7200, 240)
                    for ex in ("", "byb_", "gate_") if f"l2_{a}_{ex}opt2_rr25_skew" in df_c.columns]
        P[a]["P_OPT1_SKEW_REV"] = _zmean_finite(sk1_list, 1)
        P[a]["P_OPT2_SKEW_REV"] = _zmean_finite(sk2_list, 1)
        P[a]["P_OPT_SKEW_ALL"] = _zmean_finite(sk1_list + sk2_list, 1)
        # Longer 60m demeaned options skew
        sk1_60m = [zs(-_demean_causal(_col(df_c, f"l2_{a}_{ex}opt1_rr25_skew"), 3600, 240), 7200, 240)
                   for ex in ("", "byb_", "gate_") if f"l2_{a}_{ex}opt1_rr25_skew" in df_c.columns]
        P[a]["P_OPT1_SKEW_REV60m"] = _zmean_finite(sk1_60m, 1)
        # Short-term raw skew (only Binance+Bybit+Gate demeaned 1800s -> strictly ODD, zero static drift)

        # ---- PILLAR 2: Multi-Venue Perp Flow Exhaustion Reversal (4-exchange 300s VWAP flow, ODD!) ----
        p_fl_300 = []
        for fv in ("fut", "byb_perp", "okx_perp", "gate_perp"):
            if f"{a}_{fv}_flow1s" in df_c.columns:
                p_fl_300.append(zs(-_vwap_flow(_col(df_c, f"{a}_{fv}_flow1s"), _col(df_c, f"{a}_{fv}_qv1s"), 300, 100.0)))
        P[a]["P_PERP_FLOW_REV300"] = _zmean_finite(p_fl_300, 1)
        # 600s perp flow reversal (matched to 30m!)
        p_fl_600 = []
        for fv in ("fut", "byb_perp", "okx_perp", "gate_perp"):
            if f"{a}_{fv}_flow1s" in df_c.columns:
                p_fl_600.append(zs(-_vwap_flow(_col(df_c, f"{a}_{fv}_flow1s"), _col(df_c, f"{a}_{fv}_qv1s"), 600, 200.0)))
        P[a]["P_PERP_FLOW_REV600"] = _zmean_finite(p_fl_600, 1)
        # Spot-minus-Perp flow divergence (300s, ODD!)
        sp_300 = []
        for fv in ("spot", "usdc", "byb", "cb_usd", "okx"):
            if f"{a}_{fv}_flow1s" in df_c.columns:
                sp_300.append(zs(_vwap_flow(_col(df_c, f"{a}_{fv}_flow1s"), _col(df_c, f"{a}_{fv}_qv1s"), 300, 100.0)))
        P[a]["P_SPOT_MINUS_PERP300"] = zs(_mean_finite(sp_300, 1) + _mean_finite(p_fl_300, 1))  # note p_fl_300 already negated!
        # Bybit spot - perp divergence
        P[a]["P_BYB_SP_PERP300"] = zs(
            _vwap_flow(_col(df_c, f"{a}_byb_flow1s"), _col(df_c, f"{a}_byb_qv1s"), 300, 100.0)
            - _vwap_flow(_col(df_c, f"{a}_byb_perp_flow1s"), _col(df_c, f"{a}_byb_perp_qv1s"), 300, 100.0)
        )
        # Bybit Inverse flow reversal (300s)
        P[a]["P_BYB_INV_REV300"] = zs(-_vwap_flow(_col(df_c, f"{a}_byb_inv_flow1s"), _col(df_c, f"{a}_byb_inv_qv1s"), 300, 100.0))

        # ---- PILLAR 3: Cross-Exchange Forced Liquidation Exhaustion (ODD!) ----
        P[a]["P_LIQ_EXH_60"] = zs(liq3_exh60)
        P[a]["P_LIQ_EXH_300"] = zs(liq3_exh300)
        P[a]["P_LIQ_LOGEXH_300"] = zs(liq3_logexh300)
        P[a]["P_LIQ_EXH_600"] = zs(liq3_exh600)
        P[a]["P_LIQ_LOGEXH_600"] = zs(liq3_logexh600)
        # OKX-heavy liq exh (strongest single venue in R5)
        lb_o = np.nan_to_num(_col(df_c, f"{a}_okx_liq_buy_qv1s"), nan=0.0)
        ls_o = np.nan_to_num(_col(df_c, f"{a}_okx_liq_sell_qv1s"), nan=0.0)
        P[a]["P_LIQ_OKX_300"] = zs(_liq_exh_imbal(lb_o, ls_o, 300))

        # ---- PILLAR 4: Crowd Long/Short Ratio Reversal (<= t-60s, ODD!) ----
        ls_list = []
        for lc in (f"l2_{a}_met_global_ls", f"l2_{a}_met_top_acct_ls", f"l2_{a}_byb_acct_ls", f"l2_{a}_gate_lsr_acct"):
            if lc in df_c.columns:
                ls_list.append(zs(-_demean_causal(np.log(np.maximum(_col(df_c, lc), 1e-6)), 1800, 120), 7200, 240))
        P[a]["P_CROWD_LS_REV"] = _zmean_finite(ls_list, 1)
        # 60m demeaned crowd L/S
        ls_60m = []
        for lc in (f"l2_{a}_met_global_ls", f"l2_{a}_met_top_acct_ls", f"l2_{a}_byb_acct_ls", f"l2_{a}_gate_lsr_acct"):
            if lc in df_c.columns:
                ls_60m.append(zs(-_demean_causal(np.log(np.maximum(_col(df_c, lc), 1e-6)), 3600, 240), 7200, 240))
        P[a]["P_CROWD_LS_REV60m"] = _zmean_finite(ls_60m, 1)

        # ---- PILLAR 5: Near-Book L2 Imbalance Absorption/Spoof Reversal (ODD!) ----
        bin_010_m60 = _roll_mean_valid(_safe_imb(_col(df_c, f"{a}_bid010"), _col(df_c, f"{a}_ask010")), 60, 15)
        byb_t200_m30 = _roll_mean_valid(_col(df_c, f"{a}_byb_top200_imb"), 30, 5)
        P[a]["P_L2_NEAR_REV"] = _zmean_finite([zs(-bin_010_m60), zs(-byb_t200_m30)], 1)
        P[a]["P_BIN_010_REV60"] = zs(-bin_010_m60)
        P[a]["P_BYB_T200_REV30"] = zs(-byb_t200_m30)

        # ---- PILLAR 6: Term-Structure Basis & Price Mean Reversion (ODD!) ----
        bs_list = []
        for bc in (f"l2_{a}_cm_q1_ann_basis", f"l2_{a}_cm_q2_ann_basis", f"l2_{a}_byb_q2_ann_basis"):
            if bc in df_c.columns:
                bs_list.append(zs(_demean_causal(_col(df_c, bc), 1800, 120), 7200, 240))
        P[a]["P_TERM_BASIS_CHG"] = _zmean_finite(bs_list, 1)
        P[a]["P_MR_600"] = zs(np.clip(-b["moms"][600] / sig, -6.0, 6.0))
        P[a]["P_MOM_60"] = zs(np.clip(b["moms"][60] / sig, -6.0, 6.0))  # 10m continuation!

        # ---- PILLAR 7: Short-Term Shadow / Perp Lead (10m) ----
        P[a]["P_SHADOW_10M"] = _zmean_finite([
            zs(np.clip(b["prem_gap"] / sig, -6.0, 6.0)),
            zs(np.clip((b["ext_perp"] - np.nan_to_num(b["gaps"]["bin"], nan=0.0)) / sig, -6.0, 6.0)),
        ], 1)

        # ---- STRICTLY EVEN REGIME GATES ----
        G[a]["sig10_bp"] = b["sig10"] * 10000.0
        G[a]["vol_exp"] = b["vol_exp"]
        G[a]["rv300_bp"] = b["rv300"] * 10000.0
        G[a]["abs_lead_bp"] = np.abs(b["lead_bps"])
        G[a]["fut_spread_bp"] = _col(df_c, f"{a}_fut_spread_bps")
        G[a]["liq3_tot300"] = np.log1p(np.maximum(_roll_sum_z(lb3 + ls3, 300), 0.0))
        G[a]["bin_tot50"] = np.log1p(np.maximum(np.nan_to_num(_col(df_c, f"{a}_bid50"), nan=0.0) + np.nan_to_num(_col(df_c, f"{a}_ask50"), nan=0.0), 0.0))
        for gc, src in (
            ("opt1_atm_iv", f"l2_{a}_opt1_atm_iv"),
            ("opt2_atm_iv", f"l2_{a}_opt2_atm_iv"),
            ("opt1_bf10", f"l2_{a}_opt1_bf10_tail"),
            ("opt2_bf10", f"l2_{a}_opt2_bf10_tail"),
            ("byb_opt1_atm_iv", f"l2_{a}_byb_opt1_atm_iv"),
            ("byb_ob500_span", f"l2_{a}_byb_ob500_span_bps"),
        ):
            if src in df_c.columns:
                G[a][gc] = _col(df_c, src)
        # Venue dispersion
        gm = np.column_stack([b["gaps"][v] for v in ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")])
        ok_d = np.sum(np.isfinite(gm), axis=1) >= 4
        disp = np.full(len(df_c), np.nan, dtype=np.float64)
        if ok_d.any():
            disp[ok_d] = np.nanstd(gm[ok_d], axis=1) * 10000.0
        G[a]["venue_disp_bp"] = disp

    # Also build cross-asset consensus (average BTC + ETH pillar -> cuts single-asset noise!)
    for pname in list(P["btc"].keys()):
        xb = P["btc"][pname]
        xe = P["eth"][pname]
        xc = _zmean_finite([xb, xe], 1)
        P["btc"][f"X_{pname}"] = xc
        P["eth"][f"X_{pname}"] = xc
    return P, G


def extract_cands(
    scores: dict[str, np.ndarray],
    base: dict,
    *,
    thr: float,
    max_abs_lead_bps: float | None = 5.0,
    horizon_m: int = 10,
    gate_mask: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ris, asts, dirs, hs, pris = [], [], [], [], []
    for a_i, a in enumerate(("btc", "eth")):
        sc = scores[a]
        ok = base[a]["valid"] & np.isfinite(sc) & (np.abs(sc) >= thr)
        if max_abs_lead_bps is not None:
            ok &= np.abs(base[a]["lead_bps"]) <= max_abs_lead_bps
        if gate_mask is not None:
            ok &= gate_mask[a]
        sgn = np.where(sc >= 0.0, 1, -1).astype(np.int8)
        idx = np.flatnonzero(ok)
        if len(idx):
            ris.append(idx)
            asts.append(np.full(len(idx), a_i, dtype=np.int8))
            dirs.append(sgn[idx])
            hs.append(np.full(len(idx), horizon_m, dtype=np.int16))
            pris.append(np.abs(sc[idx]))
    if not ris:
        z = np.empty(0, np.int64)
        return (z, z.astype(np.int8), z.astype(np.int8), z.astype(np.int16), z.astype(np.float64))
    return (np.concatenate(ris), np.concatenate(asts), np.concatenate(dirs), np.concatenate(hs), np.concatenate(pris))


def blend_pillars(P: dict, keys: list[str], weights: list[float] | None = None) -> dict[str, np.ndarray]:
    w = np.array(weights if weights is not None else [1.0] * len(keys), dtype=np.float64)
    w = w / np.sqrt(np.sum(w * w))
    out = {}
    for a in ("btc", "eth"):
        mat = np.column_stack([P[a][k] for k in keys])
        ok = np.isfinite(mat)
        # Re-normalize by active weight L2 norm if at least 2 pillars (or >= half) present
        min_req = max(1, (len(keys) + 1) // 2)
        num = (np.where(ok, mat, 0.0) * w[None, :]).sum(axis=1)
        den = np.sqrt((ok.astype(np.float64) * (w * w)[None, :]).sum(axis=1))
        out[a] = np.where(ok.sum(axis=1) >= min_req, num / np.maximum(den, 1e-9), np.nan)
    return out


def nested_purged_lr_oof(
    P: dict,
    keys: list[str],
    base: dict,
    settle: dict,
    m_all_dev: np.ndarray,
    horizon_m: int = 30,
    C: float = 0.01,
    n_blocks: int = 8,
    stride: int = 60,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Strictly nested 8-block Purged CV for mirror-antisymmetric L2 LogisticRegression(fit_intercept=False).
    Purges >= 65m (3900s) on BOTH sides of held-out validation block `b`!
    """
    ts = settle["_meta"]["ts_sec"]
    in_bo = settle["_meta"]["in_blackout"]
    valid_ts = ts[m_all_dev]
    edges = valid_ts[np.linspace(0, len(valid_ts) - 1, n_blocks + 1, dtype=np.int64)]

    # Build quiet-entry sampled training table across BTC + ETH
    s_idx = np.flatnonzero(m_all_dev & (~in_bo))[::stride]
    X_list, y_list, t_list = [], [], []
    X_full = {}
    for a in ("btc", "eth"):
        Xa = np.column_stack([np.nan_to_num(P[a][k], nan=0.0) for k in keys])
        X_full[a] = Xa
        ok_a = base[a]["valid"][s_idx] & (np.abs(base[a]["lead_bps"][s_idx]) <= 5.0) & np.all(np.isfinite(np.column_stack([P[a][k][s_idx] for k in keys])), axis=1)
        ii = s_idx[ok_a]
        m0 = settle[a]["m_0"][ii]
        mp1 = settle[a]["m_p1"][ii]
        hd = settle[a]["h"][horizon_m]
        mh0, mh1, okp = hd["m_h0"][ii], hd["m_h1"][ii], hd["ok_px"][ii]
        e50 = 0.5 * m0 + 0.5 * mp1
        s50 = 0.5 * mh0 + 0.5 * mh1
        okp &= (s50 != e50)
        ii = ii[okp]
        X_list.append(Xa[ii])
        y_list.append((s50[okp] > e50[okp]).astype(np.int32))
        t_list.append(ts[ii])

    Xtr_all = np.vstack(X_list)
    ytr_all = np.concatenate(y_list)
    ttr_all = np.concatenate(t_list)

    oof = {"btc": np.full(len(ts), np.nan), "eth": np.full(len(ts), np.nan)}
    coefs = []
    for b in range(n_blocks):
        bs = int(edges[b])
        be = int(edges[b + 1])
        # Purge 3900s on BOTH sides of [bs, be]
        tr_m = (ttr_all < bs - 3900) | (ttr_all > be + 3900)
        if tr_m.sum() < 100 or len(np.unique(ytr_all[tr_m])) < 2:
            continue
        # Mirror-augmented fit_intercept=False => exact 0 intercept & exact mirror symmetry!
        Xb = np.vstack([Xtr_all[tr_m], -Xtr_all[tr_m]])
        yb = np.concatenate([ytr_all[tr_m], 1 - ytr_all[tr_m]])
        clf = LogisticRegression(fit_intercept=False, C=C, max_iter=500, solver="lbfgs")
        clf.fit(Xb, yb)
        w = clf.coef_[0]
        coefs.append(w)
        vm = (ts >= bs) & (ts <= be) if b == n_blocks - 1 else (ts >= bs) & (ts < be)
        wn = max(float(np.linalg.norm(w)), 1e-9)
        for a in ("btc", "eth"):
            oof[a][vm] = (X_full[a][vm] @ w) / wn
    mean_coef = np.mean(coefs, axis=0) if coefs else np.zeros(len(keys))
    mean_coef = mean_coef / max(float(np.linalg.norm(mean_coef)), 1e-9)
    return oof, mean_coef


def load_real_monday_v7_orders() -> list[dict[str, Any]]:
    fp = CACHE_DIR / "prod_1s_forensics_ro.json"
    d = json.loads(fp.read_text(encoding="utf-8"))
    out = []
    for o in d["orders"]:
        if o.get("source") == "bot_v7" and o.get("open_ts"):
            out.append({
                "open_ts": int(round(o["open_ts"])),
                "asset": 1 if o["symbol"].startswith("ETH") else 0,
                "dir": 1 if o["direction"] == "LONG" else -1,
                "horizon_m": int(o.get("horizon_m") or 10),
                "conf": float(o.get("signal_score") or 0.60),
            })
    seen, uniq = set(), []
    for x in sorted(out, key=lambda r: r["open_ts"]):
        k = (x["open_ts"] // 30, x["asset"], x["dir"], x["horizon_m"])
        if k not in seen:
            seen.add(k); uniq.append(x)
    return uniq


def synthesize_v83_weekday_load(ts_all: np.ndarray, m_wkd: np.ndarray, seed: int = 7) -> list[dict[str, Any]]:
    """
    Deterministic realistic Tokyo Prod V8.3 (10m 50/d + 30m 20/d) weekday slot-contention stress load
    so we verify 5-slot capacity & opp_mutex impact even outside Monday's recorded bot_v7 hours.
    """
    rng = np.random.default_rng(seed)
    mins = np.flatnonzero(m_wkd)[::60]
    if len(mins) == 0:
        return []
    hours = len(mins) / 60.0
    n10 = int(round(50.0 * hours / 24.0))
    n30 = int(round(20.0 * hours / 24.0))
    orders = []
    for hm, cnt in ((10, n10), (30, n30)):
        picks = rng.choice(mins, size=min(cnt, len(mins)), replace=False)
        for p in picks:
            orders.append({
                "open_ts": int(ts_all[p]),
                "asset": int(rng.integers(0, 2)),
                "dir": int(rng.choice([-1, 1])),
                "horizon_m": hm,
                "conf": 0.60,
            })
    return orders


def perturb_audit(label: str, keys: list[str], base_w: list[float], thr: float, cd: int, P: dict, base: dict, settle: dict, m_all: np.ndarray, hm: int) -> dict[str, Any]:
    sc0 = blend_pillars(P, keys, base_w)
    ri, ast, dr, hs, pr = extract_cands(sc0, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=hm)
    r0 = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, n_purged_blocks=8)
    w0 = r0["wr_sf2"]
    drops = []
    worst_drop = 0.0
    worst_tag = "-"
    for i, k in enumerate(keys):
        for mult in (0.85, 1.15):
            w2 = list(base_w); w2[i] = w2[i] * mult
            sc2 = blend_pillars(P, keys, w2)
            ri2, a2, d2, h2, p2 = extract_cands(sc2, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=hm)
            rk = simulate_1s_sf2(ri2, a2, d2, h2, p2, settle, eval_mask=m_all, cooldown_sec=cd)
            drp = w0 - rk["wr_sf2"]
            drops.append((f"{k}*{mult:.2f}", round(drp, 2)))
            if drp > worst_drop:
                worst_drop, worst_tag = drp, f"{k}*{mult:.2f}"
    for mult in (0.85, 1.15):
        ri2, a2, d2, h2, p2 = extract_cands(sc0, base, thr=thr * mult, max_abs_lead_bps=5.0, horizon_m=hm)
        rk = simulate_1s_sf2(ri2, a2, d2, h2, p2, settle, eval_mask=m_all, cooldown_sec=cd)
        drp = w0 - rk["wr_sf2"]
        drops.append((f"thr*{mult:.2f}", round(drp, 2)))
        if drp > worst_drop:
            worst_drop, worst_tag = drp, f"thr*{mult:.2f}"
    for mult in (0.85, 1.15):
        rk = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=int(round(cd * mult)))
        drp = w0 - rk["wr_sf2"]
        drops.append((f"cd*{mult:.2f}", round(drp, 2)))
        if drp > worst_drop:
            worst_drop, worst_tag = drp, f"cd*{mult:.2f}"
    print(f"  [PERTURB] {label:32s} base={w0:5.2f}% n={r0['n']:3d}({r0['per_day']:4.1f}/d) | worst_drop={worst_drop:+5.2f}% ({worst_tag})")
    return {"base_wr": w0, "worst_drop": round(worst_drop, 2), "worst_tag": worst_tag, "details": drops}


def main() -> None:
    t0 = time.time()
    df_dev, df_l2_dev, manifest = load_dev_only_data()
    dev_end = int(manifest["dev_end_ts"])
    mp_dev = build_mark_price_lookup(df_dev)
    df_c = build_causal_shifted_df(df_dev, df_l2_dev)
    ts_dev = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle = precompute_settlement_arrays(ts_dev, mp_dev, horizons=(10, 30))
    m_all = ts_dev <= dev_end
    m_wkd = m_all & is_sn840_weekday_mask(df_dev, require_sn840_idx=False)
    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    P, G = build_compact_pillars_and_gates(df_c, base)
    print(f"Loaded & built compact pillars in {time.time()-t0:.1f}s | {len(P['btc'])} odd pillars, {len(G['btc'])} even gates")

    real_mon_v7 = load_real_monday_v7_orders()
    synth_v83 = synthesize_v83_weekday_load(ts_dev, m_all, seed=7)

    # =========================================================================
    # ROUND 2b: Check true high-threshold combo3_no_ev5 (unit_z 1.75..3.0, non-overlapping cd!)
    # =========================================================================
    print("\n================ ROUND 2b: High-Threshold combo3_no_ev5 Check ================")
    c3_sc = blend_pillars(P, ["c3_imb50", "c3_liq300", "c3_bybfl60"])
    c3_raw = {a: (np.nan_to_num(P[a]["c3_imb50"], nan=0.0) + np.nan_to_num(P[a]["c3_liq300"], nan=0.0) + np.nan_to_num(P[a]["c3_bybfl60"], nan=0.0)) / 3.0 for a in ("btc", "eth")}
    # Check non-zero valid mask
    for a in ("btc", "eth"):
        ok_c = np.isfinite(P[a]["c3_imb50"]) & np.isfinite(P[a]["c3_liq300"]) & np.isfinite(P[a]["c3_bybfl60"])
        c3_raw[a] = np.where(ok_c, c3_raw[a], np.nan)
    for thr, cd in [(2.0, 600), (2.25, 600), (2.5, 600), (2.75, 600), (3.0, 600), (2.25, 1200)]:
        ri, ast, dr, hs, pr = extract_cands(c3_sc, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=10)
        ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, n_purged_blocks=8)
        rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=cd, enforce_weekend_halt=True, n_purged_blocks=4)
        print("  ALL: " + fmt_row(f"c3_unit z>={thr:.2f} cd{cd} 10m", ra))
        print("  WKD: " + fmt_row(f"c3_unit z>={thr:.2f} cd{cd} 10m", rw))
    # Also check raw mean>=1.50 (= unit_z>=2.60)
    ri, ast, dr, hs, pr = extract_cands(c3_raw, base, thr=1.50, max_abs_lead_bps=5.0, horizon_m=10)
    print("  ALL: " + fmt_row("c3_rawmean>=1.50 cd600 10m", simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=600, n_purged_blocks=8)))
    print("  WKD: " + fmt_row("c3_rawmean>=1.50 cd600 10m", simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=600, enforce_weekend_halt=True, n_purged_blocks=4)))

    # =========================================================================
    # ROUND 8: Zero-Weight Equal-Blend Orthogonal Pillars (10m & 30m!)
    # =========================================================================
    print("\n================ ROUND 8: Zero-Weight Orthogonal Pillar Blends (30m & 10m) ================")
    all_ts_dev = ts_dev[m_all]
    blk_edges = all_ts_dev[np.linspace(0, len(all_ts_dev) - 1, 9, dtype=np.int64)]

    combos_30m = {
        "S1: OPT1_SKEW (3ex)": ["P_OPT1_SKEW_REV"],
        "S2: PERP_FL300 (4ex)": ["P_PERP_FLOW_REV300"],
        "S3: LIQ_LOGEXH300 (3ex)": ["P_LIQ_LOGEXH_300"],
        "S4: L2_NEAR_REV": ["P_L2_NEAR_REV"],
        "S5: CROWD_LS_REV": ["P_CROWD_LS_REV"],
        "S6: BYB_SP_PERP300": ["P_BYB_SP_PERP300"],
        "S7: OPT1+FL300": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300"],
        "S8: OPT1+LIQ300": ["P_OPT1_SKEW_REV", "P_LIQ_LOGEXH_300"],
        "S9: OPT1+FL300+LIQ300": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300"],
        "S10: OPT1+FL300+LIQ300+NEAR": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV"],
        "S11: OPT1+FL300+LIQ300+CROWD": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_CROWD_LS_REV"],
        "S12: OPT1+FL300+LIQ300+SPPERP": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_BYB_SP_PERP300"],
        "S13: 5P (OPT+FL+LQ+NR+CR)": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"],
        "S14: 6P (+MR600)": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV", "P_MR_600"],
        "S15: 4P_X (Cross-Asset)": ["X_P_OPT1_SKEW_REV", "X_P_PERP_FLOW_REV300", "X_P_LIQ_LOGEXH_300", "X_P_CROWD_LS_REV"],
        "S16: OPTALL+FL600+LIQ600+CR60": ["P_OPT_SKEW_ALL", "P_PERP_FLOW_REV600", "P_LIQ_LOGEXH_600", "P_CROWD_LS_REV60m"],
        "S17: OPT1+FL300+LIQ300+BS": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_TERM_BASIS_CHG"],
        "S18: NO_OPT (FL+LQ+NR+CR)": ["P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"],
        "S19: 1s_ONLY (FL+LQ+NR+SP)": ["P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_BYB_SP_PERP300"],
    }
    r8_30m = {}
    for nm, ks in combos_30m.items():
        sc = blend_pillars(P, ks)
        # Evaluate at cd=1800 (non-overlapping 30m!) and thr=1.25 / 1.50 aiming ~50/d
        for thr in (1.25, 1.50):
            ri, ast, dr, hs, pr = extract_cands(sc, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=30)
            ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=1800, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=1800, enforce_weekend_halt=True, n_purged_blocks=4)
            if thr == 1.25 or ra["wr_sf2"] >= 58.0:
                print(f"  ALL: " + fmt_row(f"{nm} z>={thr:.2f}", ra))
                print(f"  WKD: " + fmt_row(f"{nm} z>={thr:.2f}", rw))
            r8_30m[f"{nm}_z{thr}"] = {"all": {k: v for k, v in ra.items() if k != "trades"}, "wkd": {k: v for k, v in rw.items() if k != "trades"}}

    print("\n--- 10m Orthogonal Blends (cd=600, 10m 80% payout) ---")
    combos_10m = {
        "T1: OPT1+OPT2+CR": ["P_OPT1_SKEW_REV", "P_OPT2_SKEW_REV", "P_CROWD_LS_REV"],
        "T2: OPTALL+CR+LIQ600": ["P_OPT_SKEW_ALL", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_600"],
        "T3: OPT2+CR+LIQ600+SH10": ["P_OPT2_SKEW_REV", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_600", "P_SHADOW_10M"],
        "T4: OPT2+CR+LIQ600+NR+SH10": ["P_OPT2_SKEW_REV", "P_CROWD_LS_REV", "P_LIQ_LOGEXH_600", "P_L2_NEAR_REV", "P_SHADOW_10M"],
        "T5: 1s_ONLY (LIQ600+NR+SH10)": ["P_LIQ_LOGEXH_600", "P_L2_NEAR_REV", "P_SHADOW_10M"],
        "T6: 1s_ONLY (LIQ600+NR+MOM60)": ["P_LIQ_LOGEXH_600", "P_L2_NEAR_REV", "P_MOM_60"],
        "T7: S13_at_10m": ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"],
    }
    for nm, ks in combos_10m.items():
        sc = blend_pillars(P, ks)
        ri, ast, dr, hs, pr = extract_cands(sc, base, thr=1.50, max_abs_lead_bps=5.0, horizon_m=10)
        ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=600, n_purged_blocks=8)
        rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=600, enforce_weekend_halt=True, n_purged_blocks=4)
        print("  ALL: " + fmt_row(f"{nm} z>=1.50", ra))
        print("  WKD: " + fmt_row(f"{nm} z>=1.50", rw))

    # =========================================================================
    # ROUND 8b: Strongly L2-Regularized Mirror Linear Nested 8-Block Purged OOF
    # =========================================================================
    print("\n================ ROUND 8b: Nested 8-Block Purged OOF L2 Mirror Linear (<=6 pillars) ================")
    lr_keys = ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV", "P_BYB_SP_PERP300"]
    for hm, cd in ((30, 1800), (10, 600)):
        for C_val in (0.002, 0.01, 0.05):
            oof_sc, mean_w = nested_purged_lr_oof(P, lr_keys, base, settle, m_all, horizon_m=hm, C=C_val)
            ri, ast, dr, hs, pr = extract_cands(oof_sc, base, thr=1.25, max_abs_lead_bps=5.0, horizon_m=hm)
            ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=cd, enforce_weekend_halt=True, n_purged_blocks=4)
            print(f"  [{hm}m C={C_val}] mean_w={np.round(mean_w, 3).tolist()}")
            print("    ALL: " + fmt_row(f"NestedOOF {hm}m C={C_val} z>=1.25", ra))
            print("    WKD: " + fmt_row(f"NestedOOF {hm}m C={C_val} z>=1.25", rw))

    # =========================================================================
    # ROUND 8c: Depth-2 Monotone Consensus Combiner (Sign Agreement)
    # =========================================================================
    print("\n================ ROUND 8c: Depth-2 Monotone Sign-Agreement Combiner (30m) ================")
    m_keys = ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_CROWD_LS_REV"]
    for min_agree in (3, 4):
        sc_a = {}
        for a in ("btc", "eth"):
            mat = np.column_stack([P[a][k] for k in m_keys])
            ok = np.all(np.isfinite(mat), axis=1)
            n_pos = (mat > 0.25).sum(axis=1)
            n_neg = (mat < -0.25).sum(axis=1)
            mean_z = np.mean(np.tanh(mat), axis=1) * 2.0  # bounded monotone tanh combiner!
            agree_ok = (n_pos >= min_agree) | (n_neg >= min_agree)
            sc_a[a] = np.where(ok & agree_ok, mean_z, np.nan)
        for thr in (0.5, 0.8, 1.0):
            ri, ast, dr, hs, pr = extract_cands(sc_a, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=30)
            ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=1800, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=1800, enforce_weekend_halt=True, n_purged_blocks=4)
            print("  ALL: " + fmt_row(f"Agree>={min_agree}/4 tanh>{thr:.1f} 30m", ra))
            print("  WKD: " + fmt_row(f"Agree>={min_agree}/4 tanh>{thr:.1f} 30m", rw))

    # =========================================================================
    # ROUND 9: Check 1s_V3 Pure Quiet vs Dual-Arm (+ Filtered V2.3 Sniper)
    # =========================================================================
    print("\n================ ROUND 9: Best Quiet-Entry vs Dual-Arm (+ Filtered V2.3 Sniper) ================")
    best_ks = ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_CROWD_LS_REV"]
    sc_q = blend_pillars(P, best_ks)
    # Also test 5-pillar blend & regime gates (Round 10!)
    print("\n================ ROUND 10: EVEN Regime Gates (<= t-60s) on S11 (30m) ================")
    ri_q, a_q, d_q, h_q, p_q = extract_cands(sc_q, base, thr=1.0, max_abs_lead_bps=5.0, horizon_m=30)
    r_q_base = simulate_1s_sf2(ri_q, a_q, d_q, h_q, p_q, settle, eval_mask=m_all, cooldown_sec=1200)
    tr = r_q_base["trades"]
    if len(tr["row_idx"]) >= 40:
        for gn in sorted(G["btc"].keys()):
            vals = np.where(tr["asset"] == 0, G["btc"][gn][tr["row_idx"]], G["eth"][gn][tr["row_idx"]])
            ok = np.isfinite(vals)
            if ok.sum() < 40:
                continue
            med = float(np.nanmedian(vals[ok]))
            hi = ok & (vals >= med)
            lo = ok & (vals < med)
            if hi.sum() < 15 or lo.sum() < 15:
                continue
            w = tr["w_sf2"].astype(np.float64)
            dh = float(w[hi].mean() * 100)
            dl = float(w[lo].mean() * 100)
            wkd_t = m_wkd[tr["row_idx"]]
            hw, lw = hi & wkd_t, lo & wkd_t
            dw_s = f"{(w[hw].mean()-w[lw].mean())*100:+5.1f}%" if (hw.sum() >= 5 and lw.sum() >= 5) else "   n/a"
            print(f"  GATE {gn:18s} med={med:8.4f} | lo={dl:5.1f}%({int(lo.sum()):3d}) hi={dh:5.1f}%({int(hi.sum()):3d}) d={dh-dl:+5.1f}%/wkd={dw_s}")

    # =========================================================================
    # ROUND 11: Pareto Frontier around >= 50/d + Pair Dedup + Joint V8.3
    # =========================================================================
    print("\n================ ROUND 11: Pareto Frontier & Joint V8.3 5-Slot Contention ================")
    for nm, ks, hm in [
        ("S9 (OPT1+FL300+LQ300) 30m", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300"], 30),
        ("S11 (OPT1+FL+LQ+CR) 30m", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_CROWD_LS_REV"], 30),
        ("S13 (5P) 30m", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"], 30),
        ("S18 (NO_OPT 1s+CR) 30m", ["P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"], 30),
        ("S19 (1s_ONLY) 30m", ["P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_BYB_SP_PERP300"], 30),
    ]:
        sc = blend_pillars(P, ks)
        print(f"\n  >>> {nm}")
        for thr, cd, pd_s in [(1.0, 1800, 0), (1.25, 1800, 0), (1.50, 1800, 0), (1.75, 1800, 0), (2.00, 1800, 0), (2.25, 1800, 0), (1.75, 1200, 60)]:
            ri, ast, dr, hs, pr = extract_cands(sc, base, thr=thr, max_abs_lead_bps=5.0, horizon_m=hm)
            ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, pair_dedup_sec=pd_s, n_purged_blocks=8)
            rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd, cooldown_sec=cd, pair_dedup_sec=pd_s, enforce_weekend_halt=True, n_purged_blocks=4)
            print("    ALL: " + fmt_row(f"z>={thr:.2f} cd{cd} pd{pd_s}", ra))
            print("    WKD: " + fmt_row(f"z>={thr:.2f} cd{cd} pd{pd_s}", rw))
            if thr == 1.50 and pd_s == 0:
                rj = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all, cooldown_sec=cd, joint_v83_orders=synth_v83, v83_reserve_slots_for_1s=1, v83_max_slots_30m=1)
                print("    JNT: " + fmt_row(f"z>={thr:.2f} + V8.3(50+20/d)", rj))

    # =========================================================================
    # ROUND 12: Quick +-15% Perturbation Audit on Top Structural Blends
    # =========================================================================
    print("\n================ ROUND 12: +-15% Structural + Op Perturbation Audit ================")
    for nm, ks, thr, cd, hm in [
        ("S11_30m_z150", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_CROWD_LS_REV"], 1.50, 1800, 30),
        ("S13_30m_z150", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"], 1.50, 1800, 30),
        ("S13_30m_z175", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_CROWD_LS_REV"], 1.75, 1800, 30),
        ("S9_30m_z150", ["P_OPT1_SKEW_REV", "P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300"], 1.50, 1800, 30),
        ("S19_30m_z150", ["P_PERP_FLOW_REV300", "P_LIQ_LOGEXH_300", "P_L2_NEAR_REV", "P_BYB_SP_PERP300"], 1.50, 1800, 30),
    ]:
        perturb_audit(nm, ks, [1.0] * len(ks), thr, cd, P, base, settle, m_all, hm)

    (CACHE_DIR / "rd_rounds8_12_results.json").write_text(json.dumps({"r8_30m": r8_30m}, indent=2), encoding="utf-8")
    print(f"\nCompleted Rounds 2b, 8–12 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
