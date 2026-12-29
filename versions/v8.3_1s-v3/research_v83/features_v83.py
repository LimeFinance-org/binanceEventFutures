"""
V8.3 Anti-Slippage Orthogonal Feature Engine (100% Zero-Leakage & Mirror-Antisymmetric Safe).

Extends V8 (`features_v8.py`) with cross-regime sign-stable, 100% live-available anti-slippage
microstructure features strictly verified on Pre-Warmup (2025-12..2026-06-14) AND Pre-Test
(2026-06-15..2026-09-08) without touching any blind vault:

  - Family V83-A (Unused Multipair Taker Flow Imbalances, strictly <= t-1, 100% live via MP_SPECS):
      Zero-fee FDUSD Spot flow (`1m`, `5m`, cross-asset, divergence vs USDT spot & futures),
      USDC Futures & Spot flow (`1m`), SOL Futures flow (`1m`), BTCDOM Futures flow (`1m`, `5m`).
      Empirically penetrates `[1m -> 10m]` and `[1m -> 30m]` (immune to 1st-second lock-in slip!).
  - Family V83-B (8-Venue Clean Cross-Venue Close Location Value, strictly <= t-1, 100% live):
      `v83_clv_lead4_1m` (Coinbase + OKX + Bybit Spot + Bybit Perp), `v83_clv_all8_1m`,
      `v83_clv_all8_3m`, `v83_clv_perp2_1m`, `v83_mkt_clv_lead4_1m`, and EVEN `sym_v83_clv8_disp`.
  - Family V83-C (Causal 7-Day Demeaned `prem_vs_mark`, strictly ODD & mirror-equivariant):
      Removes Binance's structural `+0.01%` interest-rate funding floor asymmetry at the feature
      level (`prem_vs_mark - rolling_7d_mean.shift(1)`).
  - Optional Family V83-D (`fut_aggTrades` fast-prototype sub-minute velocity & flow, <= t-1):
      Included ONLY when `df_fa` is provided (for A2 prototype ablation: `fa_ret3s/5s`, `fa_flow3s/5s`).

Permanently Excluded (Falsified):
  - `cb_usdt_*` (lag+1 historical anomaly)
  - `byb_prem_*` (1m historical lag)
  - `dep_30/40` (negative partial IC)
  - `fut_aggTrades` whale/mid/retail/sweep splits (|t| < 0.8 noise)
  - `sv15` rolling semivariance (flipped sign between mean-reverting Warmup & trending Pre-Test)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))
if str(PROJ_DIR / "research_v8") not in sys.path:
    sys.path.insert(0, str(PROJ_DIR / "research_v8"))

from features import EPS
from features_v8 import (
    build_v8_extra_features,
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)


def _signed_flow_imb(df: pd.DataFrame | None, pref: str, idx: pd.Index, win: int = 1) -> pd.Series:
    qcol = f"{pref}_quote_volume"
    tcol = f"{pref}_taker_buy_quote_volume"
    if df is None or qcol not in df.columns or tcol not in df.columns:
        return pd.Series(0.0, index=idx, dtype=np.float64)
    qv = df[qcol].astype(np.float64).fillna(0.0)
    tb = df[tcol].astype(np.float64).fillna(0.0)
    sg = 2.0 * tb - qv
    if win <= 1:
        return np.where(qv > EPS, np.clip(sg / np.maximum(qv, EPS), -1.0, 1.0), 0.0)
    qv_s = qv.rolling(win, min_periods=1).sum()
    sg_s = sg.rolling(win, min_periods=1).sum()
    return pd.Series(
        np.where(qv_s > EPS, np.clip(sg_s / np.maximum(qv_s, EPS), -1.0, 1.0), 0.0),
        index=idx,
        dtype=np.float64,
    )


def _clv_1m(df: pd.DataFrame | None, pref: str, idx: pd.Index) -> pd.Series | None:
    cc, hc, lc = f"{pref}_close", f"{pref}_high", f"{pref}_low"
    if df is None or cc not in df.columns or hc not in df.columns or lc not in df.columns:
        return None
    c = df[cc].astype(np.float64)
    h = df[hc].astype(np.float64)
    l = df[lc].astype(np.float64)
    rng = h - l
    clv = np.where(rng > 1e-6, np.clip((2.0 * c - h - l) / np.maximum(rng, 1e-6), -1.0, 1.0), 0.0)
    return pd.Series(np.where(np.isfinite(c) & np.isfinite(h) & np.isfinite(l), clv, np.nan), index=idx, dtype=np.float64)


def build_v83_extra_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    sig10: pd.Series,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_v7: pd.DataFrame | None = None,
    df_fa: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build strictly causal (`<= t-1` for all trade/kline/CLV/flow; `idx_open[t]`, `prem_open[t]`,
    `mk_*_open[t]` at `t:00:00`) V8.3 orthogonal features split into:
      - `odd_df`  : Strictly ODD (mirror-antisymmetric) features for Linear & GBDT/MLP/FiLM
      - `even_df` : Strictly EVEN (`sym_v83_*`) conditioners for GBDT/MLP/FiLM ONLY
    """
    is_eth = sym.upper().startswith("ETH")
    a = "eth" if is_eth else "btc"
    oa = "btc" if is_eth else "eth"
    idx = df_own.index

    d = df_own.shift(1)
    mp_al = df_mp.reindex(idx) if (df_mp is not None and len(df_mp) > 0) else None
    mp_p = mp_al.shift(1) if mp_al is not None else None
    ext_p = df_ext.reindex(idx).shift(1) if (df_ext is not None and len(df_ext) > 0) else None
    v7_p = df_v7.reindex(idx).shift(1) if (df_v7 is not None and len(df_v7) > 0) else None
    fa_p = df_fa.reindex(idx).shift(1) if (df_fa is not None and len(df_fa) > 0) else None

    sig = np.maximum(sig10.astype(np.float64), 1e-5)
    odd: dict[str, pd.Series] = {}
    even: dict[str, pd.Series] = {}

    # ------------------------------------------------------------------
    # Family V83-A: Cross-Regime Verified Multipair Taker Flow (<= t-1)
    # ------------------------------------------------------------------
    fd_1m = pd.Series(_signed_flow_imb(mp_p, f"sp_{a}fdusd", idx, 1), index=idx, dtype=np.float64)
    fd_5m = _signed_flow_imb(mp_p, f"sp_{a}fdusd", idx, 5)
    o_fd_1m = pd.Series(_signed_flow_imb(mp_p, f"sp_{oa}fdusd", idx, 1), index=idx, dtype=np.float64)

    fqv = d["fut_quote_volume"].astype(np.float64).fillna(0.0)
    ftb = d["fut_taker_buy_quote_volume"].astype(np.float64).fillna(0.0)
    fut_1m = pd.Series(np.where(fqv > EPS, np.clip((2.0 * ftb - fqv) / np.maximum(fqv, EPS), -1.0, 1.0), 0.0), index=idx)
    sqv = d["spot_quote_volume"].astype(np.float64).fillna(0.0)
    stb = d["spot_taker_buy_quote_volume"].astype(np.float64).fillna(0.0)
    spot_1m = pd.Series(np.where(sqv > EPS, np.clip((2.0 * stb - sqv) / np.maximum(sqv, EPS), -1.0, 1.0), 0.0), index=idx)

    odd["v83_mp_fdusd_flow_1m"] = fd_1m.clip(-1.0, 1.0)
    odd["v83_mp_fdusd_flow_5m"] = fd_5m.clip(-1.0, 1.0)
    odd["v83_mp_fdusd_vs_spot_1m"] = (fd_1m - spot_1m).clip(-2.0, 2.0)
    odd["v83_mp_fdusd_vs_fut_1m"] = (fd_1m - fut_1m).clip(-2.0, 2.0)
    odd["v83_x_mp_fdusd_flow_1m"] = o_fd_1m.clip(-1.0, 1.0)
    odd["v83_mkt_mp_fdusd_flow_1m"] = (0.5 * (fd_1m + o_fd_1m)).clip(-1.0, 1.0)

    odd["v83_mp_usdc_fu_flow_1m"] = pd.Series(_signed_flow_imb(mp_p, f"fu_{a}usdc", idx, 1), index=idx).clip(-1.0, 1.0)
    odd["v83_mp_usdc_sp_flow_1m"] = pd.Series(_signed_flow_imb(mp_p, f"sp_{a}usdc", idx, 1), index=idx).clip(-1.0, 1.0)
    odd["v83_mp_sol_fu_flow_1m"] = pd.Series(_signed_flow_imb(mp_p, "fu_sol", idx, 1), index=idx).clip(-1.0, 1.0)
    odd["v83_mp_btcdom_flow_1m"] = pd.Series(_signed_flow_imb(mp_p, "fu_btcdom", idx, 1), index=idx).clip(-1.0, 1.0)
    odd["v83_mp_btcdom_flow_5m"] = _signed_flow_imb(mp_p, "fu_btcdom", idx, 5).clip(-1.0, 1.0)

    # ------------------------------------------------------------------
    # Family V83-B: Clean 8-Venue Cross-Venue 1m/3m CLV Consensus (<= t-1)
    # ------------------------------------------------------------------
    def _build_clv_group(asset_tag: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        s_cb = _clv_1m(ext_p, f"cb_{asset_tag}", idx)
        s_okx = _clv_1m(ext_p, f"okx_{asset_tag}", idx)
        s_kc = _clv_1m(ext_p, f"kc_{asset_tag}", idx)
        s_bg = _clv_1m(ext_p, f"bg_{asset_tag}", idx)
        s_bs = _clv_1m(ext_p, f"bs_{asset_tag}", idx)
        s_bybs = _clv_1m(v7_p, f"byb_spot_{asset_tag}", idx)
        s_bybp = _clv_1m(v7_p, f"byb_perp_{asset_tag}", idx)
        s_okxs = _clv_1m(v7_p, f"okx_swap_{asset_tag}", idx)

        lead_list = [s for s in (s_cb, s_okx, s_bybs, s_bybp) if s is not None]
        all8_list = [s for s in (s_cb, s_okx, s_kc, s_bg, s_bs, s_bybs, s_bybp, s_okxs) if s is not None]
        perp_list = [s for s in (s_bybp, s_okxs) if s is not None]

        lead4 = pd.concat(lead_list, axis=1).mean(axis=1).fillna(0.0) if lead_list else pd.Series(0.0, index=idx)
        if all8_list:
            df8 = pd.concat(all8_list, axis=1)
            all8 = df8.mean(axis=1).fillna(0.0)
            disp8 = df8.std(axis=1).fillna(0.0)
        else:
            all8 = pd.Series(0.0, index=idx)
            disp8 = pd.Series(0.0, index=idx)
        perp2 = pd.concat(perp_list, axis=1).mean(axis=1).fillna(0.0) if perp_list else pd.Series(0.0, index=idx)
        return lead4, all8, perp2, disp8

    clv_l4, clv_a8, clv_p2, clv_d8 = _build_clv_group(a)
    o_clv_l4, _, _, _ = _build_clv_group(oa)

    odd["v83_clv_lead4_1m"] = clv_l4.clip(-1.0, 1.0)
    odd["v83_clv_all8_1m"] = clv_a8.clip(-1.0, 1.0)
    odd["v83_clv_all8_3m"] = clv_a8.rolling(3, min_periods=1).mean().clip(-1.0, 1.0)
    odd["v83_clv_perp2_1m"] = clv_p2.clip(-1.0, 1.0)
    odd["v83_mkt_clv_lead4_1m"] = (0.5 * (clv_l4 + o_clv_l4)).clip(-1.0, 1.0)
    even["sym_v83_clv8_disp"] = clv_d8.clip(0.0, 2.0)

    # ------------------------------------------------------------------
    # Family V83-C: Causal 7D Demeaned `prem_vs_mark` (Zero +0.01% Funding Bias!)
    # Strictly ODD & time-series mirror-equivariant: T(x - mu(x)) = -(x - mu(x))!
    # ------------------------------------------------------------------
    io = df_own["idx_open"].astype(np.float64)
    po = df_own["prem_open"].astype(np.float64)
    if mp_al is not None and f"mk_{a}_open" in mp_al.columns:
        mk_o = mp_al[f"mk_{a}_open"].astype(np.float64)
        raw_pmk = po - ((mk_o / np.maximum(io, EPS)) - 1.0)
        # Strictly causal shift(1) baseline using completed t-1 prem_close vs mark_close
        mk_c_p = d["mark_close"].astype(np.float64)
        ic_p = d["idx_close"].astype(np.float64)
        pc_p = d["prem_close"].astype(np.float64)
        pmk_prev = pc_p - ((mk_c_p / np.maximum(ic_p, EPS)) - 1.0)
        # 7-day rolling mean (10,080m) with graceful short-buffer min_periods=120 for live parity
        pmk_mu_7d = pmk_prev.rolling(10080, min_periods=120).mean().fillna(0.0)
        odd["v83_prem_vs_mark_dem7d_snr"] = ((raw_pmk - pmk_mu_7d) / sig).clip(-8.0, 8.0)
    else:
        odd["v83_prem_vs_mark_dem7d_snr"] = pd.Series(0.0, index=idx, dtype=np.float64)

    # ------------------------------------------------------------------
    # Optional Family V83-D: Futures aggTrades sub-minute micro (<= t-1, A2 prototype)
    # ------------------------------------------------------------------
    if fa_p is not None and f"fa_{a}_ret3s" in fa_p.columns:
        r3 = fa_p[f"fa_{a}_ret3s"].astype(np.float64).fillna(0.0)
        r5 = fa_p[f"fa_{a}_ret5s"].astype(np.float64).fillna(0.0)
        f3 = fa_p[f"fa_{a}_flow3s"].astype(np.float64).fillna(0.0)
        f5 = fa_p[f"fa_{a}_flow5s"].astype(np.float64).fillna(0.0)
        lpx = fa_p[f"fa_{a}_last_px"].astype(np.float64)
        odd["v83_fa_ret3s_snr"] = (r3 / sig).clip(-6.0, 6.0)
        odd["v83_fa_ret5s_snr"] = (r5 / sig).clip(-6.0, 6.0)
        odd["v83_fa_flow3s"] = f3.clip(-1.0, 1.0)
        odd["v83_fa_flow5s"] = f5.clip(-1.0, 1.0)
        odd["v83_fa_last_vs_io_snr"] = (np.log(np.maximum(lpx, EPS) / np.maximum(io, EPS)) / sig).clip(-8.0, 8.0)

    def _clean(dct: dict[str, pd.Series]) -> pd.DataFrame:
        tmp = pd.DataFrame(dct, index=idx, dtype=np.float32)
        return pd.DataFrame(
            np.nan_to_num(tmp.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
            index=idx,
            columns=tmp.columns,
        )

    return _clean(odd), _clean(even)


def build_v83_linear_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
    df_v7: pd.DataFrame | None = None,
    df_fa: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    X8, meta, _, core8 = build_v8_linear_features(sym, df_own, df_oth, df_fund, df_mp, df_ext, df_s1, df_v7)
    odd_83, _ = build_v83_extra_features(sym, df_own, df_oth, meta["sig10"], df_mp, df_ext, df_v7, df_fa)
    X_out = pd.concat([X8, odd_83], axis=1)
    lin_idx = list(range(X_out.shape[1]))
    extra_core = list(range(X8.shape[1], X_out.shape[1]))
    return X_out, meta, lin_idx, sorted(set(core8 + extra_core))


def build_v83_gbdt_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
    df_v7: pd.DataFrame | None = None,
    df_fa: pd.DataFrame | None = None,
) -> pd.DataFrame:
    G8 = build_v8_gbdt_features(sym, df_own, df_oth, df_fund, df_mp, df_ext, df_s1, df_v7)
    d = df_own.shift(1)
    pk1 = np.log(np.maximum(d["idx_high"].astype(np.float64), EPS) / np.maximum(d["idx_low"].astype(np.float64), EPS)) / np.sqrt(4.0 * np.log(2.0))
    r1 = np.log(np.maximum(d["idx_close"].astype(np.float64), EPS)).diff(1)
    rv10 = np.sqrt((r1 ** 2).rolling(10, min_periods=5).mean())
    sig10 = np.maximum(
        0.35 * pk1.rolling(5, min_periods=2).mean()
        + 0.30 * pk1.rolling(15, min_periods=5).mean()
        + 0.20 * rv10
        + 0.15 * pk1.rolling(60, min_periods=15).mean(),
        1e-5,
    ) * np.sqrt(10.0)
    odd_83, even_83 = build_v83_extra_features(sym, df_own, df_oth, sig10, df_mp, df_ext, df_v7, df_fa)
    return pd.concat([G8, odd_83, even_83], axis=1)


def build_v83_forward_magnitude_features(
    sym: str,
    df_own: pd.DataFrame,
    meta_sig10: pd.Series,
    df_v7: pd.DataFrame | None = None,
) -> np.ndarray:
    return build_v8_forward_magnitude_features(sym, df_own, meta_sig10, df_v7)
