"""
Strictly causal, mirror-antisymmetric 1s microstructure & 1m L2 feature engine (`research_1s_v3/features_1s_v3.py`).

Takes a pre-shifted causal DataFrame produced by `data_loader_1s_v3.build_causal_shifted_df()` where:
  - ALL non-`sn840` `.001s` columns are ALREADY `shift(1)` (strictly <= (t-1).001s).
  - `sn840_*` columns are from `(t-1).840s`.
  - ALL `l2_*` columns are strictly from `l2.ts_sec <= t - 60s`.

Every returned directional feature is STRICTLY ODD under mirror transform T(x),
and every regime/gate feature is STRICTLY EVEN under T(x).
Note: Rolling means/sums break cleanly across `dt_prev > 5s` gaps by resetting idx-return jumps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-12
CONST_VENUES = ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")
ALL_GAP_VENUES = CONST_VENUES + ("byb_perp", "okx_perp", "cb_usd")


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name in df.columns:
        return df[name].to_numpy(dtype=np.float64)
    return np.full(len(df), np.nan, dtype=np.float64)


def _roll_mean(arr: np.ndarray, w: int, min_p: int | None = None) -> np.ndarray:
    mp = max(1, w // 4) if min_p is None else min_p
    return pd.Series(arr).rolling(w, min_periods=mp).mean().to_numpy(dtype=np.float64)


def _roll_sum_z(arr: np.ndarray, w: int) -> np.ndarray:
    """Rolling sum treating NaN as 0 (for event/flow/liq accumulators)."""
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Fast prefix-sum O(N)
    cs = np.empty(len(clean) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(clean, out=cs[1:])
    out = np.empty(len(clean), dtype=np.float64)
    ww = min(w, len(clean))
    out[:ww] = cs[1:ww + 1]
    if len(clean) > ww:
        out[ww:] = cs[ww + 1:] - cs[1:len(clean) - ww + 1]
    return out


def _roll_mean_valid(arr: np.ndarray, w: int, min_p: int = 10) -> np.ndarray:
    """O(N) prefix-sum rolling mean ignoring NaN."""
    ok = np.isfinite(arr)
    v = np.where(ok, arr, 0.0)
    cv = np.empty(len(v) + 1, dtype=np.float64); cv[0] = 0.0; np.cumsum(v, out=cv[1:])
    cc = np.empty(len(v) + 1, dtype=np.float64); cc[0] = 0.0; np.cumsum(ok.astype(np.float64), out=cc[1:])
    idx = np.arange(len(v))
    lo = np.maximum(0, idx - w + 1)
    sv = cv[idx + 1] - cv[lo]
    sc = cc[idx + 1] - cc[lo]
    return np.where(sc >= min_p, sv / np.maximum(sc, 1.0), np.nan)


def _roll_std_valid(arr: np.ndarray, w: int, min_p: int = 20) -> np.ndarray:
    m1 = _roll_mean_valid(arr, w, min_p=min_p)
    m2 = _roll_mean_valid(arr * arr, w, min_p=min_p)
    var = np.maximum(m2 - m1 * m1, 0.0)
    return np.where(np.isfinite(m1), np.sqrt(var), np.nan)


def _roll_ewm_shift1(arr: np.ndarray, span: int, min_p: int = 20) -> np.ndarray:
    return pd.Series(arr).ewm(span=span, min_periods=min_p).mean().shift(1).fillna(0.0).to_numpy(dtype=np.float64)


def _safe_imb(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    tot = bid + ask
    ok = np.isfinite(bid) & np.isfinite(ask) & (tot > 0.0)
    return np.where(ok, (bid - ask) / np.maximum(tot, EPS), np.nan)


def _safe_log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
    return np.where(ok, np.log(np.where(ok, a, 1.0) / np.where(ok, b, 1.0)), np.nan)


def _vwap_flow(flow: np.ndarray, qv: np.ndarray, w: int, min_qv: float = 1.0) -> np.ndarray:
    """Strictly causal quote-volume-weighted net taker flow imbalance in [-1, 1] (ODD)."""
    ok = np.isfinite(flow) & np.isfinite(qv) & (qv > 0.0)
    num = _roll_sum_z(np.where(ok, flow * qv, 0.0), w)
    den = _roll_sum_z(np.where(ok, qv, 0.0), w)
    return np.where(den >= min_qv, num / np.maximum(den, EPS), 0.0)


def _demean_causal(arr: np.ndarray, w: int, min_p: int = 15) -> np.ndarray:
    """Causal demeaned series: arr[t] - mean(arr[t-w..t-1]) -> strictly ODD if arr is ODD."""
    # Note: strictly exclude t from mean? Wait: including or excluding t is both strictly causal
    # (arr is already shifted by 1!), excluding t (shift(1)) gives cleaner impulse response.
    mu = _roll_mean_valid(arr, w, min_p=min_p)
    mu_prev = np.empty_like(mu)
    mu_prev[0] = np.nan
    mu_prev[1:] = mu[:-1]
    return np.where(np.isfinite(arr) & np.isfinite(mu_prev), arr - mu_prev, np.nan)


def _zscore_even_scale(arr: np.ndarray, w: int = 3600, min_p: int = 120) -> np.ndarray:
    """Strictly EVEN RMS scaling (`x / sqrt(E[x^2])`) preserves exact odd symmetry `z(-x) == -z(x)`!"""
    sq = arr * arr
    rms = np.sqrt(np.maximum(_roll_mean_valid(sq, w, min_p=min_p), 1e-12))
    rms_prev = np.empty_like(rms)
    rms_prev[0] = np.nan
    rms_prev[1:] = rms[:-1]
    return np.where(np.isfinite(arr) & np.isfinite(rms_prev) & (rms_prev > 1e-9), np.clip(arr / rms_prev, -6.0, 6.0), np.nan)


def _liq_exh_imbal(lb: np.ndarray, ls: np.ndarray, w: int) -> np.ndarray:
    """
    Signed liquidation EXHAUSTION ratio in [-1, 1] over rolling `w` seconds (ODD under lb <-> ls):
      `-(lb_sum - ls_sum) / (lb_sum + ls_sum)`
      Positive (`ls > lb`) => forced SELLs (long liquidations) dominated recently -> bounce UP exhaustion signal.
      Negative (`lb > ls`) => forced BUYs (short liquidations) dominated recently -> pullback DOWN exhaustion signal.
    """
    sb = _roll_sum_z(lb, w)
    ss = _roll_sum_z(ls, w)
    tot = sb + ss
    return np.where(tot > 100.0, -(sb - ss) / np.maximum(tot, EPS), 0.0)


def _liq_exh_log(lb: np.ndarray, ls: np.ndarray, w: int) -> np.ndarray:
    """Log-compressed liquidation exhaustion `-(log1p(lb) - log1p(ls))` (smooth, zero step jumps, ODD!)."""
    sb = np.maximum(_roll_sum_z(lb, w), 0.0)
    ss = np.maximum(_roll_sum_z(ls, w), 0.0)
    return -(np.log1p(sb) - np.log1p(ss))


def compute_legacy_shadow_baselines(
    df_c: pd.DataFrame,
    *,
    use_sn840_mids: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Compute V2.1, V2.2, and V2.3 baseline tracker signals vectorized on the causal frame `df_c`.
    When `use_sn840_mids=True`, uses `*_sn840_mid` where finite and falls back to shifted `*_mid`
    only on pre-sn840 legacy rows so ALL-Dev comparisons work cleanly across all 5 schemas!
    """
    n = len(df_c)
    dt_prev = df_c["dt_prev"].to_numpy(dtype=np.int64)
    gap_ok = (dt_prev > 0) & (dt_prev <= 5)

    # First pass: compute per-asset EWMA gaps, sig10, vol_exp, mom10, mom30, prem_gap
    base: dict[str, dict[str, Any]] = {}
    for a in ("btc", "eth"):
        idx = _col(df_c, f"{a}_dec_idx")
        ok_idx = np.isfinite(idx) & (idx > 0.0)
        idx_safe = np.where(ok_idx, idx, 1.0)
        r1 = np.zeros(n, dtype=np.float64)
        if n > 1:
            ok_pair = ok_idx[1:] & ok_idx[:-1] & gap_ok[1:]
            r1[1:] = np.where(ok_pair, np.log(idx_safe[1:] / idx_safe[:-1]), 0.0)
        r2 = r1 * r1
        # sig10 = max(sqrt(mean_300(r2) * 600), 1.5e-4)
        rv300 = np.sqrt(np.maximum(_roll_mean_valid(r2, 300, min_p=30), 0.0) * 600.0)
        rv30 = np.sqrt(np.maximum(_roll_mean_valid(r2, 30, min_p=15), 0.0) * 600.0)
        sig10 = np.where(np.isfinite(rv300), np.maximum(rv300, 1.5e-4), np.nan)
        vol_exp = np.where(np.isfinite(rv30) & np.isfinite(rv300), rv30 / np.maximum(rv300, 1e-5), 1.0)

        # Price momentum log-return over 10s / 30s / 60s / 300s (using exact shifted index history, ODD)
        idx_s = pd.Series(np.where(ok_idx, idx, np.nan))
        ts_arr = df_c["ts_sec"].to_numpy(dtype=np.int64)
        moms: dict[int, np.ndarray] = {}
        for k in (10, 30, 60, 300, 600):
            p_k = idx_s.shift(k).to_numpy(dtype=np.float64)
            dt_k = np.zeros(n, dtype=np.int64)
            if n > k:
                dt_k[k:] = ts_arr[k:] - ts_arr[:-k]
            ok_k = ok_idx & np.isfinite(p_k) & (p_k > 0.0) & (dt_k >= k) & (dt_k <= k + 15)
            moms[k] = np.where(ok_k, np.log(idx_safe / np.where(ok_k, p_k, 1.0)), 0.0)

        # Venue gaps vs EWMA-600s bias
        gaps: dict[str, np.ndarray] = {}
        valids: dict[str, np.ndarray] = {}
        for v in ALL_GAP_VENUES:
            sn_c = f"{a}_{v}_sn840_mid"
            sh_c = f"{a}_{v}_mid"
            if use_sn840_mids and sn_c in df_c.columns:
                px_sn = _col(df_c, sn_c)
                px_sh = _col(df_c, sh_c)
                px = np.where(np.isfinite(px_sn) & (px_sn > 0.0), px_sn, px_sh)
            else:
                px = _col(df_c, sh_c)
            ok_v = ok_idx & np.isfinite(px) & (px > 0.0)
            lr = np.where(ok_v, np.log(np.where(ok_v, px, 1.0) / idx_safe), np.nan)
            ok_v &= np.isfinite(lr) & (np.abs(lr) <= 0.02)
            lr = np.where(ok_v, lr, np.nan)
            b_prev = _roll_ewm_shift1(lr, span=600, min_p=20)
            g = np.where(ok_v, np.clip(lr - b_prev, -0.015, 0.015), np.nan)
            gaps[v] = g
            valids[v] = ok_v

        cb_ok = valids["cb"] | valids["cb_usd"]
        cb_gap = np.where(valids["cb"], gaps["cb"], np.where(valids["cb_usd"], gaps["cb_usd"], 0.0))
        w_sum = 0.30 * valids["bin"] + 0.25 * valids["byb"] + 0.25 * valids["okx"] + 0.20 * cb_ok
        leaders = np.where(
            w_sum > 0.20,
            (
                0.30 * np.nan_to_num(gaps["bin"], nan=0.0)
                + 0.25 * np.nan_to_num(gaps["byb"], nan=0.0)
                + 0.25 * np.nan_to_num(gaps["okx"], nan=0.0)
                + 0.20 * cb_gap
            ) / np.maximum(w_sum, EPS),
            np.nan,
        )

        # True NaN-median across 8 constituents (using cb_usd fallback for cb)
        mat = np.column_stack([
            np.where(valids["bin"], gaps["bin"], np.nan),
            np.where(valids["byb"], gaps["byb"], np.nan),
            np.where(valids["okx"], gaps["okx"], np.nan),
            np.where(cb_ok, cb_gap, np.nan),
            np.where(valids["gate"], gaps["gate"], np.nan),
            np.where(valids["kc"], gaps["kc"], np.nan),
            np.where(valids["bg"], gaps["bg"], np.nan),
            np.where(valids["mexc"], gaps["mexc"], np.nan),
        ])
        n_live = np.sum(np.isfinite(mat), axis=1).astype(np.int32)
        shadow_med = np.full(n, np.nan, dtype=np.float64)
        has_any = n_live > 0
        if has_any.any():
            shadow_med[has_any] = np.nanmedian(mat[has_any], axis=1)
        pos_c = np.sum(np.isfinite(mat) & (mat > 0.0), axis=1)
        neg_c = np.sum(np.isfinite(mat) & (mat < 0.0), axis=1)
        unanimous = np.where(n_live > 0, (pos_c - neg_c) / np.maximum(n_live, 1), 0.0)

        w_p = 0.5 * valids["byb_perp"] + 0.5 * valids["okx_perp"]
        ext_perp = np.where(
            w_p > 0.0,
            (0.5 * np.nan_to_num(gaps["byb_perp"], nan=0.0) + 0.5 * np.nan_to_num(gaps["okx_perp"], nan=0.0))
            / np.maximum(w_p, EPS),
            0.0,
        )

        prem = _col(df_c, f"{a}_dec_prem")
        prem_mean = _roll_mean_valid(prem, 120, min_p=10)
        prem_mean_prev = np.empty_like(prem_mean); prem_mean_prev[0] = np.nan; prem_mean_prev[1:] = prem_mean[:-1]
        prem_gap = np.where(np.isfinite(prem) & np.isfinite(prem_mean_prev), prem - prem_mean_prev, np.nan)

        # Cross-exchange 10s liquidations (strictly shifted non-sn840 columns!)
        lb_all = (
            np.nan_to_num(_col(df_c, f"{a}_liq_buy_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_byb_liq_buy_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_okx_liq_buy_qv1s"), nan=0.0)
        )
        ls_all = (
            np.nan_to_num(_col(df_c, f"{a}_liq_sell_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_byb_liq_sell_qv1s"), nan=0.0)
            + np.nan_to_num(_col(df_c, f"{a}_okx_liq_sell_qv1s"), nan=0.0)
        )
        liq_buy10 = _roll_sum_z(lb_all, 10)
        liq_sell10 = _roll_sum_z(ls_all, 10)

        valid_base = (
            ok_idx & np.isfinite(sig10) & np.isfinite(leaders) & np.isfinite(shadow_med)
            & np.isfinite(prem_gap) & (n_live >= 5)
        )
        base[a] = {
            "sig10": sig10,
            "vol_exp": vol_exp,
            "rv30": rv30,
            "rv300": rv300,
            "moms": moms,
            "gaps": gaps,
            "valids": valids,
            "leaders": leaders,
            "lead_bps": leaders * 10000.0,
            "shadow_med": shadow_med,
            "ext_perp": ext_perp,
            "prem_gap": prem_gap,
            "unanimous": unanimous,
            "n_live": n_live,
            "liq_buy10": liq_buy10,
            "liq_sell10": liq_sell10,
            "lb_3ex": lb_all,
            "ls_3ex": ls_all,
            "valid": valid_base,
        }

    # Second pass: compute V2.1, V2.2, V2.3 scores using lagged other_lead_raw (exact parity with live step!)
    out: dict[str, dict[str, np.ndarray]] = {}
    for a in ("btc", "eth"):
        oa = "eth" if a == "btc" else "btc"
        d = base[a]
        sig = np.where(d["valid"], d["sig10"], 1.0)
        def _snr(x: np.ndarray) -> np.ndarray:
            return np.clip(np.nan_to_num(x, nan=0.0) / sig, -8.0, 8.0)

        o_lr = pd.Series(np.where(base[oa]["valid"], base[oa]["leaders"], np.nan)).ffill().shift(1).fillna(0.0).to_numpy()
        s_lead = _snr(d["leaders"])
        s_med = _snr(d["shadow_med"])
        s_perp = _snr(d["ext_perp"])
        s_prem = _snr(d["prem_gap"])
        s_oth = _snr(o_lr)
        m10_s = np.clip(d["moms"][10] / sig, -6.0, 6.0)
        m30_s = np.clip(d["moms"][30] / sig, -6.0, 6.0)
        vol_mult = np.clip(d["vol_exp"], 0.5, 2.0) ** 0.35

        sc_v21 = np.where(d["valid"], 0.34 * s_lead + 0.24 * s_med + 0.24 * s_perp + 0.14 * s_prem + 0.04 * s_oth, np.nan)
        sc_v22 = np.where(d["valid"], 0.12 * s_lead + 0.20 * s_med + 0.50 * s_perp + 0.14 * s_prem + 0.04 * s_oth - 0.12 * m10_s, np.nan)
        sc_v23 = np.where(
            d["valid"],
            (0.12 * s_lead + 0.20 * s_med + 0.50 * s_perp + 0.14 * s_prem + 0.04 * s_oth - 0.22 * (0.5 * (m10_s + m30_s))) * vol_mult,
            np.nan,
        )
        # Note V2.3 Prod HiVol (thr=1.20/12bp) vs Arena (thr=0.85/8bp) share the exact same score series
        out[a] = {
            **d,
            "sc_v21": sc_v21,
            "sc_v22": sc_v22,
            "sc_v23": sc_v23,
            "other_lead_raw": o_lr,
        }
    return out


def build_orthogonal_feature_bank(
    df_c: pd.DataFrame,
    base: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """
    Build ALL 5 orthogonal causal, mirror-symmetric feature families on `df_c`:
      - Returns `(odd_feats, even_feats)` where each is `{asset: {feat_name: float64[N]}}`.
      - Every `odd_feats[a][k]` satisfies `f(T(x)) == -f(x)` identically!
      - Every `even_feats[a][k]` satisfies `f(T(x)) == +f(x)` identically!
    """
    odd: dict[str, dict[str, np.ndarray]] = {"btc": {}, "eth": {}}
    even: dict[str, dict[str, np.ndarray]] = {"btc": {}, "eth": {}}
    n = len(df_c)

    for a in ("btc", "eth"):
        F = odd[a]
        E = even[a]
        b = base[a]
        sig = np.where(np.isfinite(b["sig10"]) & (b["sig10"] > 0.0), b["sig10"], np.nan)

        # ---- FAMILY A: L2 Depth & BBO Imbalances (ODD) ----
        for tag in ("005", "010", "02", "10", "20", "30", "40", "50"):
            bid = _col(df_c, f"{a}_bid{tag}")
            ask = _col(df_c, f"{a}_ask{tag}")
            imb = _safe_imb(bid, ask)
            F[f"A_bin_imb{tag}_raw"] = imb
            F[f"A_bin_imb{tag}_dm60"] = _demean_causal(imb, 60, min_p=15)
            F[f"A_bin_imb{tag}_dm300"] = _demean_causal(imb, 300, min_p=30)
            if tag in ("010", "02", "50"):
                F[f"A_bin_imb{tag}_m10"] = _roll_mean_valid(imb, 10, min_p=3)
                F[f"A_bin_imb{tag}_m60"] = _roll_mean_valid(imb, 60, min_p=15)
                F[f"A_bin_imb{tag}_dm120"] = _demean_causal(imb, 120, min_p=20)
                if tag == "50":
                    E[f"E_bin_dep50_tot_log"] = np.log1p(np.maximum(np.nan_to_num(bid, nan=0.0) + np.nan_to_num(ask, nan=0.0), 0.0))

        # L2 slope (near minus far)
        F["A_bin_slope_010_50_dm60"] = F["A_bin_imb010_dm60"] - F["A_bin_imb50_dm60"]
        F["A_bin_slope_02_50_dm60"] = F["A_bin_imb02_dm60"] - F["A_bin_imb50_dm60"]
        F["A_bin_slope_005_20_raw"] = F["A_bin_imb005_raw"] - F["A_bin_imb20_raw"]

        # Binance BBO imbalance & spread
        bbo = _col(df_c, f"{a}_bbo_imb")
        F["A_bin_bbo_m10"] = _roll_mean_valid(bbo, 10, min_p=3)
        F["A_bin_bbo_m60"] = _roll_mean_valid(bbo, 60, min_p=15)
        F["A_bin_bbo_dm60"] = _demean_causal(bbo, 60, min_p=15)
        E["E_bin_spread_bps"] = _col(df_c, f"{a}_fut_spread_bps")

        # Bybit Spot & Linear Perp 200-level L2
        for pref in ("byb", "byb_perp"):
            for k in (1, 5, 20, 50, 200):
                t_i = _col(df_c, f"{a}_{pref}_top{k}_imb")
                F[f"A_{pref}_top{k}_m30"] = _roll_mean_valid(t_i, 30, min_p=5)
                F[f"A_{pref}_top{k}_dm60"] = _demean_causal(t_i, 60, min_p=15)
            for tag in ("005", "010", "020"):
                ib = _safe_imb(_col(df_c, f"{a}_{pref}_bid{tag}"), _col(df_c, f"{a}_{pref}_ask{tag}"))
                F[f"A_{pref}_b{tag}_dm60"] = _demean_causal(ib, 60, min_p=15)
                F[f"A_{pref}_b{tag}_dm300"] = _demean_causal(ib, 300, min_p=30)
            tot_i = _safe_imb(_col(df_c, f"{a}_{pref}_ob200_bid_tot"), _col(df_c, f"{a}_{pref}_ob200_ask_tot"))
            F[f"A_{pref}_ob200_dm60"] = _demean_causal(tot_i, 60, min_p=15)
            F[f"A_{pref}_ob200_dm300"] = _demean_causal(tot_i, 300, min_p=30)

        # Gate Spot 50L & Gate Perp 400L L2
        for pref in ("gate_spot", "gate_perp"):
            for k in (5, 20, 50):
                col_n = f"{a}_{pref}_top{k}_imb"
                if col_n in df_c.columns:
                    t_i = _col(df_c, col_n)
                    F[f"A_{pref}_top{k}_dm60"] = _demean_causal(t_i, 60, min_p=15)
            ib020 = _safe_imb(_col(df_c, f"{a}_{pref}_bid020"), _col(df_c, f"{a}_{pref}_ask020"))
            F[f"A_{pref}_b020_dm60"] = _demean_causal(ib020, 60, min_p=15)

        # Multi-venue BBO imbalance consensus (11 venues)
        bbo_cols = ["bin", "byb", "okx", "gate", "kc", "bg", "byb_perp", "okx_perp", "gate_perp", "cm", "usdc"]
        bbo_mat = np.column_stack([_col(df_c, f"{a}_{v}_imb") for v in bbo_cols])
        bbo_avg = np.full(n, np.nan, dtype=np.float64)
        ok_cnt = np.sum(np.isfinite(bbo_mat), axis=1)
        has_b = ok_cnt >= 3
        if has_b.any():
            bbo_avg[has_b] = np.nanmean(bbo_mat[has_b], axis=1)
        F["A_11v_bbo_avg_m10"] = _roll_mean_valid(bbo_avg, 10, min_p=3)
        F["A_11v_bbo_avg_m60"] = _roll_mean_valid(bbo_avg, 60, min_p=15)
        F["A_11v_bbo_avg_dm60"] = _demean_causal(bbo_avg, 60, min_p=15)
        F["A_11v_bbo_avg_dm300"] = _demean_causal(bbo_avg, 300, min_p=30)

        # ---- FAMILY B: Multi-Venue Trade Flow & Spot-Minus-Perp Divergence (ODD) ----
        flow_venues = ("fut", "spot", "usdc", "byb", "byb_perp", "byb_inv", "byb_usdc", "cb_usd", "okx", "okx_perp", "gate_spot", "gate_perp")
        for fv in flow_venues:
            fl = _col(df_c, f"{a}_{fv}_flow1s")
            qv = _col(df_c, f"{a}_{fv}_qv1s")
            mqv = _col(df_c, f"{a}_{fv}_max_qv1s")
            for w in (10, 30, 60, 180, 300):
                if w in (10, 60, 300) or fv in ("byb_perp", "fut", "spot", "usdc", "cb_usd"):
                    F[f"B_{fv}_fl_m{w}"] = _roll_mean_valid(np.nan_to_num(fl, nan=0.0), w, min_p=max(3, w // 4))
                    F[f"B_{fv}_vwfl_w{w}"] = _vwap_flow(fl, qv, w, min_qv=100.0)
            # Whale / max-trade signed flow (ODD)
            wfl = np.where(np.isfinite(fl) & np.isfinite(mqv), fl * np.log1p(np.maximum(mqv, 0.0)), 0.0)
            F[f"B_{fv}_whale_w60"] = _roll_mean_valid(wfl, 60, min_p=15)

        # Exact anchor match for combo3_no_ev5: simple rolling 60s mean of byb_perp_flow1s
        F["B_byb_perp_flow60_exact"] = _roll_mean_valid(np.nan_to_num(_col(df_c, f"{a}_byb_perp_flow1s"), nan=0.0), 60, min_p=15)

        # Spot-minus-Perp flow divergences (ODD)
        for w in (60, 300):
            F[f"B_div_bin_sp_fut_w{w}"] = F[f"B_spot_vwfl_w{w}"] - F[f"B_fut_vwfl_w{w}"]
            F[f"B_div_byb_sp_perp_w{w}"] = F[f"B_byb_vwfl_w{w}"] - F[f"B_byb_perp_vwfl_w{w}"]
            F[f"B_div_okx_sp_perp_w{w}"] = F[f"B_okx_vwfl_w{w}"] - F[f"B_okx_perp_vwfl_w{w}"]
            F[f"B_div_gate_sp_perp_w{w}"] = F[f"B_gate_spot_vwfl_w{w}"] - F[f"B_gate_perp_vwfl_w{w}"]
            F[f"B_div_usdc_fut_w{w}"] = F[f"B_usdc_vwfl_w{w}"] - F[f"B_fut_vwfl_w{w}"]
            F[f"B_div_byb_usdc_perp_w{w}"] = F[f"B_byb_usdc_vwfl_w{w}"] - F[f"B_byb_perp_vwfl_w{w}"]
            # Aggregate cross-exchange perp & spot flow blends
            perp_stack = np.column_stack([F[f"B_fut_vwfl_w{w}"], F[f"B_byb_perp_vwfl_w{w}"], F[f"B_okx_perp_vwfl_w{w}"], F[f"B_gate_perp_vwfl_w{w}"]])
            spot_stack = np.column_stack([F[f"B_spot_vwfl_w{w}"], F[f"B_usdc_vwfl_w{w}"], F[f"B_byb_vwfl_w{w}"], F[f"B_cb_usd_vwfl_w{w}"], F[f"B_okx_vwfl_w{w}"]])
            F[f"B_all_perp_vwfl_w{w}"] = np.nanmean(perp_stack, axis=1)
            F[f"B_all_spot_vwfl_w{w}"] = np.nanmean(spot_stack, axis=1)
            F[f"B_all_sp_minus_perp_w{w}"] = F[f"B_all_spot_vwfl_w{w}"] - F[f"B_all_perp_vwfl_w{w}"]

        # ---- FAMILY C: Multi-Exchange Liquidations Exhaustion (ODD) ----
        lb_bin = np.nan_to_num(_col(df_c, f"{a}_liq_buy_qv1s"), nan=0.0)
        ls_bin = np.nan_to_num(_col(df_c, f"{a}_liq_sell_qv1s"), nan=0.0)
        lb_cm = np.nan_to_num(_col(df_c, f"{a}_cm_liq_buy_qv1s"), nan=0.0)
        ls_cm = np.nan_to_num(_col(df_c, f"{a}_cm_liq_sell_qv1s"), nan=0.0)
        lb_byb = np.nan_to_num(_col(df_c, f"{a}_byb_liq_buy_qv1s"), nan=0.0)
        ls_byb = np.nan_to_num(_col(df_c, f"{a}_byb_liq_sell_qv1s"), nan=0.0)
        lb_bi = np.nan_to_num(_col(df_c, f"{a}_byb_inv_liq_buy_qv1s"), nan=0.0)
        ls_bi = np.nan_to_num(_col(df_c, f"{a}_byb_inv_liq_sell_qv1s"), nan=0.0)
        lb_okx = np.nan_to_num(_col(df_c, f"{a}_okx_liq_buy_qv1s"), nan=0.0)
        ls_okx = np.nan_to_num(_col(df_c, f"{a}_okx_liq_sell_qv1s"), nan=0.0)

        lb_3ex = lb_bin + lb_byb + lb_okx
        ls_3ex = ls_bin + ls_byb + ls_okx
        lb_5ex = lb_3ex + lb_cm + lb_bi
        ls_5ex = ls_3ex + ls_cm + ls_bi

        for w in (10, 30, 60, 300, 600):
            F[f"C_liq3ex_exh_w{w}"] = _liq_exh_imbal(lb_3ex, ls_3ex, w)
            F[f"C_liq3ex_logexh_w{w}"] = _liq_exh_log(lb_3ex, ls_3ex, w)
            F[f"C_liq5ex_exh_w{w}"] = _liq_exh_imbal(lb_5ex, ls_5ex, w)
            F[f"C_liq5ex_logexh_w{w}"] = _liq_exh_log(lb_5ex, ls_5ex, w)
        for nm, lbb, lss in (("bin", lb_bin, ls_bin), ("byb", lb_byb, ls_byb), ("okx", lb_okx, ls_okx), ("cm", lb_cm, ls_cm), ("bybi", lb_bi, ls_bi)):
            F[f"C_liq_{nm}_exh_w300"] = _liq_exh_imbal(lbb, lss, 300)
            F[f"C_liq_{nm}_logexh_w300"] = _liq_exh_log(lbb, lss, 300)
        E["E_liq3ex_tot60_log"] = np.log1p(np.maximum(_roll_sum_z(lb_3ex + ls_3ex, 60), 0.0))
        E["E_liq3ex_tot300_log"] = np.log1p(np.maximum(_roll_sum_z(lb_3ex + ls_3ex, 300), 0.0))

        # ---- FAMILY D: Momentum/MR, Basis, Dispersion & Lead (ODD + EVEN) ----
        for k in (10, 30, 60, 300, 600):
            F[f"D_rev{k}_snr"] = np.clip(-b["moms"][k] / sig, -6.0, 6.0)
        F["D_lead_snr"] = np.clip(b["leaders"] / sig, -6.0, 6.0)
        F["D_med_snr"] = np.clip(b["shadow_med"] / sig, -6.0, 6.0)
        F["D_perp_snr"] = np.clip(b["ext_perp"] / sig, -6.0, 6.0)
        F["D_prem_gap_snr"] = np.clip(b["prem_gap"] / sig, -6.0, 6.0)
        F["D_perp_minus_bin_snr"] = np.clip((b["ext_perp"] - np.nan_to_num(b["gaps"]["bin"], nan=0.0)) / sig, -6.0, 6.0)

        # Venue perp-spot basis demeaned (ODD)
        for nm, col_p in (("byb", f"{a}_byb_prem"), ("bybi", f"{a}_byb_inv_prem"), ("gate", f"{a}_gate_prem")):
            pv = _col(df_c, col_p)
            F[f"D_{nm}_prem_dm300"] = _demean_causal(pv, 300, min_p=30)
            F[f"D_{nm}_prem_dm600"] = _demean_causal(pv, 600, min_p=60)

        # Spot cross-venue dispersion (EVEN) & western-vs-eastern basis (ODD)
        g_list = [b["gaps"][v] for v in CONST_VENUES if v in b["gaps"]]
        gm = np.column_stack(g_list)
        disp = np.full(n, np.nan, dtype=np.float64)
        ok_d = np.sum(np.isfinite(gm), axis=1) >= 4
        if ok_d.any():
            disp[ok_d] = np.nanstd(gm[ok_d], axis=1) * 10000.0
        E["E_venue_disp_bp"] = disp
        E["E_abs_lead_bp"] = np.abs(b["lead_bps"])
        E["E_sig10_bp"] = b["sig10"] * 10000.0
        E["E_vol_exp"] = b["vol_exp"]
        E["E_rv30_bp"] = b["rv30"] * 10000.0
        E["E_rv300_bp"] = b["rv300"] * 10000.0

        # Western USD spot vs Binance USDT spot basis (ODD, demeaned 600s)
        idx_safe = np.maximum(_col(df_c, f"{a}_dec_idx"), 1e-9)
        west_lr = _safe_log_ratio(_col(df_c, f"{a}_cb_usd_mid"), _col(df_c, f"{a}_bin_mid"))
        F["D_cb_vs_bin_dm300"] = _demean_causal(west_lr, 300, min_p=30)
        usdc_lr = _safe_log_ratio(_col(df_c, f"{a}_usdc_eq_mid"), _col(df_c, f"{a}_bin_mid"))
        F["D_usdc_vs_bin_dm300"] = _demean_causal(usdc_lr, 300, min_p=30)
        # Kraken / Bitstamp / Bitfinex USD vs Binance
        for wv in ("krk_usd", "bstp_usd", "bfx_usd"):
            wlr = _safe_log_ratio(_col(df_c, f"{a}_{wv}_mid"), _col(df_c, f"{a}_bin_mid"))
            if np.isfinite(wlr).any():
                F[f"D_{wv}_vs_bin_dm300"] = _demean_causal(wlr, 300, min_p=30)

        # ---- FAMILY E: 1m `recorded_l2_metrics` (STRICTLY <= t - 60s) ----
        for pfx in ("l2_",):
            # EVEN options regime gates
            for oc in (
                f"{pfx}{a}_opt1_atm_iv", f"{pfx}{a}_opt2_atm_iv",
                f"{pfx}{a}_opt1_bf10_tail", f"{pfx}{a}_opt2_bf10_tail",
                f"{pfx}{a}_byb_opt1_atm_iv", f"{pfx}{a}_byb_opt2_atm_iv",
                f"{pfx}{a}_byb_opt1_bf10", f"{pfx}{a}_byb_opt2_bf10",
                f"{pfx}{a}_gate_opt1_atm_iv", f"{pfx}{a}_gate_opt2_atm_iv",
                f"{pfx}{a}_gate_opt1_bf10", f"{pfx}{a}_gate_opt2_bf10",
                f"{pfx}{a}_opt_tot_amt", f"{pfx}{a}_byb_opt_tot_oi",
                f"{pfx}{a}_byb_ob500_span_bps",
            ):
                if oc in df_c.columns:
                    E[f"E_{oc[len(pfx)+4:]}"] = _col(df_c, oc)
            # ODD options skew & change (30m = 1800s)
            for oc in (
                f"{pfx}{a}_opt1_rr25_skew", f"{pfx}{a}_opt2_rr25_skew",
                f"{pfx}{a}_byb_opt1_rr25_skew", f"{pfx}{a}_byb_opt2_rr25_skew",
                f"{pfx}{a}_gate_opt1_rr25_skew", f"{pfx}{a}_gate_opt2_rr25_skew",
            ):
                if oc in df_c.columns:
                    v = _col(df_c, oc)
                    F[f"L2_{oc[len(pfx)+4:]}_raw"] = v
                    F[f"L2_{oc[len(pfx)+4:]}_dm1800"] = _demean_causal(v, 1800, min_p=120)
            # Put/Call ratio log centered (ODD candidate)
            for pc in (
                f"{pfx}{a}_opt_pc_vol_ratio", f"{pfx}{a}_opt_pc_amt_ratio",
                f"{pfx}{a}_byb_opt_pc_oi_ratio", f"{pfx}{a}_byb_opt_pc_turnover_ratio",
            ):
                if pc in df_c.columns:
                    lp = np.log(np.maximum(_col(df_c, pc), 1e-6))
                    F[f"L2_{pc[len(pfx)+4:]}_logdm1800"] = _demean_causal(lp, 1800, min_p=120)
            # COIN-M, Bybit & Gate Q1/Q2 basis change (ODD)
            for bc in (
                f"{pfx}{a}_cm_perp_prem", f"{pfx}{a}_cm_q1_ann_basis", f"{pfx}{a}_cm_q2_ann_basis",
                f"{pfx}{a}_byb_q1_ann_basis", f"{pfx}{a}_byb_q2_ann_basis",
                f"{pfx}{a}_gate_q1_ann_basis", f"{pfx}{a}_gate_q2_ann_basis",
            ):
                if bc in df_c.columns:
                    F[f"L2_{bc[len(pfx)+4:]}_dm1800"] = _demean_causal(_col(df_c, bc), 1800, min_p=120)
            # Bybit 500-level L2 depth band imbalances (from recorded_l2_metrics)
            for tag in ("005", "010", "02", "10", "20", "50"):
                bb = f"{pfx}{a}_byb_dep_bid{tag}"
                ba = f"{pfx}{a}_byb_dep_ask{tag}"
                if bb in df_c.columns and ba in df_c.columns:
                    ib = _safe_imb(_col(df_c, bb), _col(df_c, ba))
                    F[f"L2_byb_dep_imb{tag}_dm600"] = _demean_causal(ib, 600, min_p=60)
                    F[f"L2_byb_dep_imb{tag}_dm1800"] = _demean_causal(ib, 1800, min_p=120)
            # L2 long/short ratios (log-ratio demeaned 1800s, ODD!)
            for lc in (
                f"{pfx}{a}_byb_acct_ls", f"{pfx}{a}_met_top_acct_ls",
                f"{pfx}{a}_met_top_pos_ls", f"{pfx}{a}_met_global_ls", f"{pfx}{a}_met_taker_ls",
                f"{pfx}{a}_gate_lsr_taker", f"{pfx}{a}_gate_lsr_acct", f"{pfx}{a}_gate_top_lsr_size",
            ):
                if lc in df_c.columns:
                    lv = np.log(np.maximum(_col(df_c, lc), 1e-6))
                    F[f"L2_{lc[len(pfx)+4:]}_dm1800"] = _demean_causal(lv, 1800, min_p=120)
            # Also handle OI change * return sign (ODD!)
            oi_col = f"{pfx}{a}_met_oi"
            if oi_col in df_c.columns:
                oi = _col(df_c, oi_col)
                oi_s = pd.Series(oi)
                oi_chg = np.log(np.maximum(oi, 1.0) / np.maximum(oi_s.shift(600).to_numpy(dtype=np.float64), 1.0))
                E["E_oi_chg600"] = np.where(np.isfinite(oi_chg), oi_chg, 0.0)
                F["L2_oi_x_r600"] = np.where(np.isfinite(oi_chg), oi_chg * np.clip(b["moms"][600] / sig, -6.0, 6.0), 0.0)
            # Funding rate demeaned
            fc = f"{pfx}{a}_live_fund"
            if fc in df_c.columns:
                F["L2_fund_dm3600"] = _demean_causal(_col(df_c, fc), 3600, min_p=120)
            # L2 total liquidity (EVEN)
            bd50 = _col(df_c, f"{pfx}{a}_dep_bid50")
            ad50 = _col(df_c, f"{pfx}{a}_dep_ask50")
            if np.isfinite(bd50).any():
                E["E_l2_bin_tot50_log"] = np.log1p(np.maximum(np.nan_to_num(bd50, nan=0.0) + np.nan_to_num(ad50, nan=0.0), 0.0))
                E["E_l2_bin_spread_bp"] = _col(df_c, f"{pfx}{a}_spread_bps")

    # Cross-asset BTC <-> ETH features (must run after both assets populated)
    for a in ("btc", "eth"):
        oa = "eth" if a == "btc" else "btc"
        sig_a = np.where(np.isfinite(base[a]["sig10"]) & (base[a]["sig10"] > 0.0), base[a]["sig10"], np.nan)
        sig_o = np.where(np.isfinite(base[oa]["sig10"]) & (base[oa]["sig10"] > 0.0), base[oa]["sig10"], np.nan)
        # Beta-residual reversal: (r_self - r_other * sig_a / sig_o)
        for k in (60, 300, 600):
            rs = np.clip(base[a]["moms"][k] / sig_a, -6.0, 6.0)
            ro = np.clip(base[oa]["moms"][k] / sig_o, -6.0, 6.0)
            odd[a][f"D_xasset_rev_resid{k}"] = -(rs - ro)
            odd[a][f"D_other_rev{k}"] = -ro
        odd[a]["D_other_bid50_dm60"] = odd[oa]["A_bin_imb50_dm60"]
        odd[a]["D_other_liq3ex_exh_w300"] = odd[oa]["C_liq3ex_exh_w300"]
        odd[a]["D_other_byb_perp_fl_m60"] = odd[oa]["B_byb_perp_flow60_exact"]
        # Cross-asset joint combo3 anchor
        even[a]["E_xasset_vol_ratio"] = np.log(np.maximum(base[a]["sig10"], 1e-6) / np.maximum(base[oa]["sig10"], 1e-6))

    return odd, even


def mirror_flip_raw_df(df_1s: pd.DataFrame, df_l2: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Construct the EXACT mathematical mirror transform T(df_1s, df_l2) for automated Gate 2 verification:
      - Prices P -> 1/P (so log-returns, gaps, prem, basis negate cleanly!)
      - Bids <-> Asks (so imbalances negate cleanly!)
      - Trade flow1s -> -flow1s (`qv1s`, `cnt1s`, `max_qv1s` unchanged!)
      - Liquidations buy <-> sell!
      - Prem / fund -> -prem / -fund!
      - Options rr25_skew -> -rr25_skew, L/S ratio -> 1/(L/S), P/C ratio -> 1/(P/C)!
    """
    d = df_1s.copy()
    cols = set(d.columns)
    paired_swaps: set[str] = set()
    for c in list(d.columns):
        if c in paired_swaps or c in ("ts_sec", "sn840_snap_ms"):
            continue
        if "_bid" in c and ("_ask" not in c):
            partner = c.replace("_bid", "_ask")
            if partner in cols:
                tmp = d[c].copy()
                d[c] = d[partner]
                d[partner] = tmp
                paired_swaps.update((c, partner))
                continue
        if "_liq_buy" in c:
            partner = c.replace("_liq_buy", "_liq_sell")
            if partner in cols:
                tmp = d[c].copy()
                d[c] = d[partner]
                d[partner] = tmp
                paired_swaps.update((c, partner))
                continue
        if c.endswith("_idx") or c.endswith("_mark") or c.endswith("_mid") or c.endswith("_last") or c.endswith("_shadow_med"):
            if "age_ms" not in c:
                v = d[c].to_numpy(dtype=np.float64)
                d[c] = np.where(np.isfinite(v) & (v > 0.0), 1.0 / np.where(v > 0.0, v, 1.0), np.nan)
                continue
        if "flow1s" in c or c.endswith("_imb") or c.endswith("_prem") or c.endswith("_fund") or c.endswith("_fund_ind"):
            d[c] = -d[c].to_numpy(dtype=np.float64)
            continue

    dl = None
    if df_l2 is not None and len(df_l2):
        dl = df_l2.copy()
        lcols = set(dl.columns)
        sw = set()
        for c in list(dl.columns):
            if c in sw or c in ("ts_sec", "ts_min", "timestamp_utc"):
                continue
            if "_bid" in c:
                p = c.replace("_bid", "_ask")
                if p in lcols:
                    tmp = dl[c].copy(); dl[c] = dl[p]; dl[p] = tmp
                    sw.update((c, p)); continue
            if "rr25_skew" in c or c.endswith("_imb") or "prem" in c or "basis" in c or "fund" in c:
                dl[c] = -dl[c].to_numpy(dtype=np.float64); continue
            if c.endswith("_ls") or "pc_vol_ratio" in c or "pc_amt_ratio" in c or "pc_oi_ratio" in c or "pc_turnover_ratio" in c or "lsr" in c:
                v = dl[c].to_numpy(dtype=np.float64)
                dl[c] = np.where(np.isfinite(v) & (v > 0.0), 1.0 / np.where(v > 0.0, v, 1.0), np.nan)
    return d, dl
