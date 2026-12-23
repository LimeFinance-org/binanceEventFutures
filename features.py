"""
High-performance vectorized V2 feature engineering for BTC & ETH Event Contracts.

STRICT ZERO-LOOKAHEAD GUARANTEE:
  - Input DataFrames are indexed by minute `m`, where row `m` contains data finalized
    at or before `(m + 1):00:00.000` (end of minute `m`).
  - All completed-bar features use `.shift(1)` (strictly <= t - 1).
  - Opening-tick instantaneous basis features use strictly `idx_open[t]`, `fut_open[t]`,
    `spot_open[t]` (the opening tick at `t:00:00.000`, which IS live at order entry!).
  - `metrics` rows were shifted +4m during download so `t - 1` strictly sees ONLY completed 5m buckets.
  - Non-stationary raw levels & calendar overfitting proxies are strictly excluded.

Feature Families (295 stationary microstructure features):
  A. Multi-horizon index returns, volatility ratios, z-scores, RSI, Donchian, trend efficiency
  B. Futures-Spot-Index basis & instantaneous t:00:00 price-discovery lead-lag
  C. Futures & Spot exact order-flow imbalance (1m..480m), volume surges, whale trade size, Amihud
  D. Full 12-level orderbook depth: bounded imbalance + unbounded log(bid/ask) + shells + EMAs
  E. Strictly-aligned 5m OI/L-S/Taker changes, funding rate, stop-hunt wicks, liquidation cascade proxy
  F. Rolling Futures & Spot VWAP distances (15m..720m)
  G. Cross-asset BTC <-> ETH lead-lag, relative returns, and market-wide combined basis & depth pressure
  H. Nonlinear tail-emphasis terms (signed square/sqrt) & cross-family interaction composites
"""

import numpy as np
import pandas as pd

from config import HORIZON_MINUTES

EPS = 1e-9

NON_STATIONARY_DROP_COLS = {
    "met_top_acct_ls", "met_top_pos_ls", "met_global_ls", "met_smart_minus_retail",
    "x_met_smart_minus_retail",
    "idx_vol_5", "idx_vol_15", "idx_vol_20", "idx_vol_60", "idx_vol_240", "x_idx_vol_20",
    "time_day_sin", "time_day_cos", "time_dow_sin", "time_dow_cos", "is_weekend",
    "time_mod_60", "time_mod_15",
}


def _safe_log_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.log(np.maximum(a, EPS) / np.maximum(b, EPS))


def _imbalance(bid: pd.Series, ask: pd.Series) -> pd.Series:
    denom = bid + ask
    return ((bid - ask) / np.where(denom > EPS, denom, np.nan)).astype(np.float32)


def _rolling_zscore(s: pd.Series, win: int) -> pd.Series:
    m = s.rolling(win, min_periods=max(5, win // 4)).mean()
    sd = s.rolling(win, min_periods=max(5, win // 4)).std()
    return ((s - m) / np.maximum(sd, 1e-8)).astype(np.float32)


def _rsi(close: pd.Series, win: int) -> pd.Series:
    diff = close.diff()
    up = diff.clip(lower=0.0).rolling(win, min_periods=win).mean()
    dn = (-diff.clip(upper=0.0)).rolling(win, min_periods=win).mean()
    rs = up / np.maximum(dn, EPS)
    return (100.0 - 100.0 / (1.0 + rs)).astype(np.float32)


def attach_funding_rate(df: pd.DataFrame, df_fund: pd.DataFrame | None) -> pd.Series:
    if df_fund is None or len(df_fund) == 0:
        return pd.Series(0.0, index=df.index, dtype=np.float32)
    fmin = (df_fund["calc_time"].astype(np.int64) // 60000).values
    fr = df_fund["last_funding_rate"].astype(np.float32).values
    s = pd.Series(fr, index=fmin).groupby(level=0).last()
    return s.reindex(df.index).ffill().shift(1).fillna(0.0).astype(np.float32)


def build_single_asset_features(df_raw: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Build causal base features for one symbol using strictly finalized bars <= t - 1."""
    obs_cols = [c for c in df_raw.columns if c != "timestamp_utc"]
    d = df_raw[obs_cols].shift(1)
    f = {}

    idx_c = d["idx_close"].astype(np.float64)
    idx_o = d["idx_open"].astype(np.float64)
    idx_h = d["idx_high"].astype(np.float64)
    idx_l = d["idx_low"].astype(np.float64)

    fut_c = d["fut_close"].astype(np.float64)
    fut_o = d["fut_open"].astype(np.float64)
    fut_h = d["fut_high"].astype(np.float64)
    fut_l = d["fut_low"].astype(np.float64)
    fut_qv = d["fut_quote_volume"].astype(np.float64)
    fut_tbqv = d["fut_taker_buy_quote_volume"].astype(np.float64)
    fut_cnt = d["fut_count"].astype(np.float64)

    spot_c = d["spot_close"].astype(np.float64)
    spot_qv = d["spot_quote_volume"].astype(np.float64)
    spot_tbqv = d["spot_taker_buy_quote_volume"].astype(np.float64)
    spot_cnt = d["spot_count"].astype(np.float64)

    prem_c = d["prem_close"].astype(np.float64)
    prem_h = d["prem_high"].astype(np.float64)
    prem_l = d["prem_low"].astype(np.float64)
    mark_c = d["mark_close"].astype(np.float64)

    # Family A: Returns, Volatility, Mean-Reversion, Candle Geometry
    log_idx = np.log(np.maximum(idx_c, EPS))
    ret1 = log_idx.diff(1)
    for w in (1, 2, 3, 5, 10, 15, 30, 60, 120, 240):
        f[f"idx_ret_{w}"] = log_idx.diff(w)

    vol5 = ret1.rolling(5, min_periods=5).std()
    vol15 = ret1.rolling(15, min_periods=10).std()
    vol20 = ret1.rolling(20, min_periods=15).std()
    vol60 = ret1.rolling(60, min_periods=30).std()
    vol240 = ret1.rolling(240, min_periods=60).std()
    f["idx_vol_5"] = vol5
    f["idx_vol_15"] = vol15
    f["idx_vol_20"] = vol20
    f["idx_vol_60"] = vol60
    f["idx_vol_240"] = vol240
    f["vol_ratio_5_60"] = vol5 / np.maximum(vol60, 1e-8)
    f["vol_ratio_15_240"] = vol15 / np.maximum(vol240, 1e-8)

    v20_safe = np.maximum(vol20, 1e-8)
    for w in (1, 3, 5, 10, 15, 30):
        f[f"idx_ret_{w}_vnorm"] = f[f"idx_ret_{w}"] / (v20_safe * np.sqrt(w))
    for w in (10, 20, 60, 240):
        f[f"idx_z_{w}"] = _rolling_zscore(idx_c, w)

    f["idx_rsi_6"] = _rsi(idx_c, 6)
    f["idx_rsi_14"] = _rsi(idx_c, 14)
    f["idx_rsi_30"] = _rsi(idx_c, 30)

    rng1 = np.maximum(idx_h - idx_l, EPS)
    f["idx_body_1"] = (idx_c - idx_o) / rng1
    f["idx_clv_1"] = (2.0 * idx_c - idx_h - idx_l) / rng1
    f["idx_hl_range_1"] = np.log(np.maximum(idx_h, EPS) / np.maximum(idx_l, EPS))
    for w in (5, 15, 60):
        hi_w = idx_h.rolling(w, min_periods=w).max()
        lo_w = idx_l.rolling(w, min_periods=w).min()
        f[f"idx_donchian_pos_{w}"] = (idx_c - lo_w) / np.maximum(hi_w - lo_w, EPS)
        f[f"idx_range_{w}"] = np.log(np.maximum(hi_w, EPS) / np.maximum(lo_w, EPS))
        abs_sum = ret1.abs().rolling(w, min_periods=w).sum()
        f[f"idx_efficiency_{w}"] = f[f"idx_ret_{w}"].abs() / np.maximum(abs_sum, 1e-8)

    f["idx_accel_1_5"] = f["idx_ret_1"] - f["idx_ret_5"] / 5.0
    f["idx_accel_5_15"] = f["idx_ret_5"] / 5.0 - f["idx_ret_15"] / 15.0
    f["idx_accel_15_60"] = f["idx_ret_15"] / 15.0 - f["idx_ret_60"] / 60.0

    # Family B: Futures-Spot-Index Basis & Lead-Lag
    basis_fut_idx = _safe_log_ratio(fut_c, idx_c)
    basis_spot_idx = _safe_log_ratio(spot_c, idx_c)
    basis_fut_spot = _safe_log_ratio(fut_c, spot_c)
    basis_mark_idx = _safe_log_ratio(mark_c, idx_c)

    f["basis_fut_idx"] = basis_fut_idx
    f["basis_spot_idx"] = basis_spot_idx
    f["basis_fut_spot"] = basis_fut_spot
    f["basis_mark_idx"] = basis_mark_idx

    for w in (1, 2, 3, 5, 10, 15, 30):
        f[f"basis_fut_idx_chg_{w}"] = basis_fut_idx.diff(w)
        f[f"basis_spot_idx_chg_{w}"] = basis_spot_idx.diff(w)
        f[f"basis_fut_spot_chg_{w}"] = basis_fut_spot.diff(w)

    for w in (15, 60, 240):
        f[f"basis_fut_idx_dev_{w}"] = basis_fut_idx - basis_fut_idx.rolling(w, min_periods=10).mean()
        f[f"basis_spot_idx_dev_{w}"] = basis_spot_idx - basis_spot_idx.rolling(w, min_periods=10).mean()
        f[f"basis_fut_idx_z_{w}"] = _rolling_zscore(basis_fut_idx, w)
        f[f"basis_spot_idx_z_{w}"] = _rolling_zscore(basis_spot_idx, w)

    f["prem_close"] = prem_c
    f["prem_range_1"] = prem_h - prem_l
    f["prem_chg_1"] = prem_c.diff(1)
    f["prem_chg_5"] = prem_c.diff(5)
    f["prem_z_60"] = _rolling_zscore(prem_c, 60)

    log_fut = np.log(np.maximum(fut_c, EPS))
    log_spot = np.log(np.maximum(spot_c, EPS))
    for w in (1, 3, 5, 10):
        f[f"fut_minus_idx_ret_{w}"] = log_fut.diff(w) - f[f"idx_ret_{w}"]
        f[f"spot_minus_idx_ret_{w}"] = log_spot.diff(w) - f[f"idx_ret_{w}"]

    fut_rng1 = np.maximum(fut_h - fut_l, EPS)
    f["fut_clv_1"] = (2.0 * fut_c - fut_h - fut_l) / fut_rng1
    f["fut_body_1"] = (fut_c - fut_o) / fut_rng1

    # Family C: Order Flow & Volume
    fut_signed = 2.0 * fut_tbqv - fut_qv
    spot_signed = 2.0 * spot_tbqv - spot_qv

    for w in (1, 2, 3, 5, 10, 15, 20, 30, 60):
        f[f"fut_flow_imb_{w}"] = fut_signed.rolling(w, min_periods=1).sum() / np.maximum(fut_qv.rolling(w, min_periods=1).sum(), EPS)
    for w in (1, 3, 5, 10, 15, 30, 60):
        f[f"spot_flow_imb_{w}"] = spot_signed.rolling(w, min_periods=1).sum() / np.maximum(spot_qv.rolling(w, min_periods=1).sum(), EPS)

    for w in (1, 5, 15, 60):
        f[f"spot_minus_fut_flow_{w}"] = f[f"spot_flow_imb_{w}"] - f[f"fut_flow_imb_{w}"]

    f["fut_flow_accel_1_5"] = f["fut_flow_imb_1"] - f["fut_flow_imb_5"]
    f["fut_flow_accel_5_20"] = f["fut_flow_imb_5"] - f["fut_flow_imb_20"]
    f["spot_flow_accel_1_5"] = f["spot_flow_imb_1"] - f["spot_flow_imb_5"]

    fut_qv_ma60 = fut_qv.rolling(60, min_periods=15).mean()
    spot_qv_ma60 = spot_qv.rolling(60, min_periods=15).mean()
    f["fut_vol_surge_1"] = np.log1p(fut_qv / np.maximum(fut_qv_ma60, EPS))
    f["fut_vol_surge_5"] = np.log1p(fut_qv.rolling(5).mean() / np.maximum(fut_qv_ma60, EPS))
    f["spot_vol_surge_1"] = np.log1p(spot_qv / np.maximum(spot_qv_ma60, EPS))
    f["spot_vol_share_1"] = spot_qv / np.maximum(spot_qv + fut_qv, EPS)
    f["spot_vol_share_15"] = spot_qv.rolling(15).sum() / np.maximum((spot_qv + fut_qv).rolling(15).sum(), EPS)

    fut_avg_sz = fut_qv / np.maximum(fut_cnt, 1.0)
    spot_avg_sz = spot_qv / np.maximum(spot_cnt, 1.0)
    f["fut_avg_trade_sz_z60"] = _rolling_zscore(np.log1p(fut_avg_sz), 60)
    f["spot_avg_trade_sz_z60"] = _rolling_zscore(np.log1p(spot_avg_sz), 60)
    f["fut_amihud_5"] = f["idx_ret_5"].abs() / np.maximum(np.log1p(fut_qv.rolling(5).sum()), 1.0)

    ret5_vnorm = f["idx_ret_5"] / v20_safe
    f["mpb_flow5_x_ret5vn"] = f["fut_flow_imb_5"] * ret5_vnorm
    f["mpb_signflow5_x_ret5vn"] = np.sign(f["fut_flow_imb_5"]) * ret5_vnorm
    f["fut_flow_price_div_5"] = f["fut_flow_imb_5"] - np.tanh(ret5_vnorm / 2.0)
    f["spot_flow_price_div_5"] = f["spot_flow_imb_5"] - np.tanh(ret5_vnorm / 2.0)
    f["fut_signed_vol_5_z60"] = _rolling_zscore(fut_signed.rolling(5).sum(), 60)
    f["spot_signed_vol_5_z60"] = _rolling_zscore(spot_signed.rolling(5).sum(), 60)

    # Family D: 12-Level Order Book Depth
    if "dep_bid02" in d.columns:
        for lvl in ("02", "10", "20", "30", "40", "50"):
            b = d[f"dep_bid{lvl}"].astype(np.float64)
            a = d[f"dep_ask{lvl}"].astype(np.float64)
            f[f"dep_imb_{lvl}"] = _imbalance(b, a)

        b02, a02 = d["dep_bid02"].astype(np.float64), d["dep_ask02"].astype(np.float64)
        b10, a10 = d["dep_bid10"].astype(np.float64), d["dep_ask10"].astype(np.float64)
        b20, a20 = d["dep_bid20"].astype(np.float64), d["dep_ask20"].astype(np.float64)
        b50, a50 = d["dep_bid50"].astype(np.float64), d["dep_ask50"].astype(np.float64)

        f["dep_shell_02_10"] = _imbalance(np.maximum(b10 - b02, 0.0), np.maximum(a10 - a02, 0.0))
        f["dep_shell_10_20"] = _imbalance(np.maximum(b20 - b10, 0.0), np.maximum(a20 - a10, 0.0))
        f["dep_shell_20_50"] = _imbalance(np.maximum(b50 - b20, 0.0), np.maximum(a50 - a20, 0.0))
        f["dep_skew_02_10"] = f["dep_imb_02"] - f["dep_imb_10"]
        f["dep_skew_02_50"] = f["dep_imb_02"] - f["dep_imb_50"]
        f["dep_liq_02_z60"] = _rolling_zscore(np.log1p(b02 + a02), 60)
        f["dep_liq_10_z60"] = _rolling_zscore(np.log1p(b10 + a10), 60)

        for w in (1, 3, 5, 15, 30):
            f[f"dep_imb_02_chg_{w}"] = f["dep_imb_02"].diff(w)
            f[f"dep_imb_10_chg_{w}"] = f["dep_imb_10"].diff(w)
        f["dep_imb_02_z60"] = _rolling_zscore(f["dep_imb_02"], 60)
        f["dep_imb_10_z60"] = _rolling_zscore(f["dep_imb_10"], 60)
        f["dep_imb_02_x_flow5"] = f["dep_imb_02"] * f["fut_flow_imb_5"]

    # Family E: Strictly-Aligned 5m Metrics (zero leakage)
    if "met_oi" in d.columns:
        oi = d["met_oi"].astype(np.float64)
        log_oi = np.log(np.maximum(oi, EPS))
        for w in (5, 15, 30, 60, 240):
            f[f"met_oi_chg_{w}"] = log_oi.diff(w)

        top_acct = np.log(np.maximum(d["met_top_acct_ls"].astype(np.float64), EPS))
        top_pos = np.log(np.maximum(d["met_top_pos_ls"].astype(np.float64), EPS))
        glob_ls = np.log(np.maximum(d["met_global_ls"].astype(np.float64), EPS))
        taker_ls = np.log(np.maximum(d["met_taker_ls"].astype(np.float64), EPS))

        f["met_top_acct_ls"] = top_acct
        f["met_top_pos_ls"] = top_pos
        f["met_global_ls"] = glob_ls
        f["met_taker_ls"] = taker_ls
        f["met_smart_minus_retail"] = top_pos - glob_ls
        f["met_top_pos_chg_15"] = top_pos.diff(15)
        f["met_top_pos_chg_60"] = top_pos.diff(60)
        f["met_global_ls_chg_15"] = glob_ls.diff(15)
        f["met_global_ls_chg_60"] = glob_ls.diff(60)
        f["met_top_pos_z240"] = _rolling_zscore(top_pos, 240)
        f["met_global_ls_z240"] = _rolling_zscore(glob_ls, 240)
        f["mpb_oi5_x_ret5vn"] = f["met_oi_chg_5"] * ret5_vnorm

    out = pd.DataFrame(f, index=df_raw.index, dtype=np.float32)
    if prefix:
        out.columns = [f"{prefix}{c}" for c in out.columns]
    return out


def build_dataset_with_cross_asset(
    df_own: pd.DataFrame,
    df_other: pd.DataFrame,
    horizon: int = HORIZON_MINUTES,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    feat_own = build_single_asset_features(df_own)
    other_aligned = df_other.reindex(df_own.index)
    feat_other_all = build_single_asset_features(other_aligned)

    cross_cols = [
        "idx_ret_1", "idx_ret_3", "idx_ret_5", "idx_ret_10", "idx_ret_15", "idx_ret_60",
        "idx_vol_20", "idx_z_20", "idx_rsi_14",
        "basis_fut_idx", "basis_spot_idx", "basis_fut_idx_chg_1", "basis_fut_idx_chg_5",
        "fut_flow_imb_1", "fut_flow_imb_5", "fut_flow_imb_15",
        "spot_flow_imb_1", "spot_flow_imb_5",
        "dep_imb_02", "dep_imb_10", "dep_imb_02_chg_5",
        "met_oi_chg_15", "met_smart_minus_retail",
    ]
    cross_cols = [c for c in cross_cols if c in feat_other_all.columns]
    feat_cross = feat_other_all[cross_cols].copy()
    feat_cross.columns = [f"x_{c}" for c in cross_cols]

    rel = {}
    for w in (1, 3, 5, 10, 15, 60):
        rel[f"rel_ret_{w}"] = feat_own[f"idx_ret_{w}"] - feat_other_all[f"idx_ret_{w}"]
    rel["rel_flow_5"] = feat_own["fut_flow_imb_5"] - feat_other_all["fut_flow_imb_5"]
    rel["rel_basis_fut_idx"] = feat_own["basis_fut_idx"] - feat_other_all["basis_fut_idx"]
    if "dep_imb_02" in feat_own.columns and "dep_imb_02" in feat_other_all.columns:
        rel["rel_dep_imb_02"] = feat_own["dep_imb_02"] - feat_other_all["dep_imb_02"]

    ts = pd.to_datetime(df_own["timestamp_utc"], utc=True)
    mod_day = (ts.dt.hour * 60 + ts.dt.minute).astype(np.float32)
    mod_8h = (mod_day % 480.0).astype(np.float32)
    rel["time_to_funding_min"] = (480.0 - mod_8h).astype(np.float32)

    feat_rel = pd.DataFrame(rel, index=df_own.index, dtype=np.float32)
    X = pd.concat([feat_own, feat_cross, feat_rel], axis=1)

    entry_price = df_own["idx_open"].astype(np.float64).values
    settle_price = df_own["idx_open"].shift(-horizon).astype(np.float64).values
    valid_px = np.isfinite(entry_price) & np.isfinite(settle_price) & (entry_price > 0) & (settle_price > 0)
    is_tie = valid_px & (settle_price == entry_price)

    y = np.full(len(df_own), np.nan, dtype=np.float32)
    y[valid_px & (settle_price > entry_price)] = 1.0
    y[valid_px & (settle_price < entry_price)] = 0.0
    future_ret = np.where(valid_px, np.log(np.maximum(settle_price, EPS) / np.maximum(entry_price, EPS)), np.nan)

    meta = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "entry_price": entry_price,
            "settle_price": settle_price,
            "future_ret": future_ret.astype(np.float32),
            "is_tie": is_tie,
            "valid_px": valid_px,
        },
        index=df_own.index,
    )
    return X, y, meta


def build_v4_strict_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Production V4 100%-Zero-Leakage Stationary Feature Engine (353 features):
      - Trade-based klines (fut, spot, fdusd, usdc, ethbtc, sol, btcdom, fx): strictly `<= t - 1`!
      - Clock-driven 1s index snapshots at `t:00:00.000`: `idx_open[t]`, `prem_open[t]`, `mark_open[t]`!
      - Includes HAR-RV + Parkinson 10m volatility SNR ratios, unbounded log(bid/ask) 12-level depth,
        ReLU hinge splines, and physical Case-A reversal+catchup interaction terms.
    """
    is_eth = sym.upper().startswith("ETH")
    feat_own = build_single_asset_features(df_own)
    oth_al = df_oth.reindex(df_own.index)
    feat_oth = build_single_asset_features(oth_al)

    cross_cols = [
        "idx_ret_1", "idx_ret_3", "idx_ret_5", "idx_ret_10", "idx_ret_15", "idx_ret_60",
        "idx_z_20", "idx_z_60", "idx_rsi_14",
        "basis_fut_idx", "basis_spot_idx", "basis_fut_idx_chg_1", "basis_fut_idx_chg_5",
        "fut_flow_imb_1", "fut_flow_imb_5", "fut_flow_imb_15", "fut_flow_imb_60",
        "spot_flow_imb_1", "spot_flow_imb_5",
        "dep_imb_02", "dep_imb_10", "dep_imb_20", "dep_imb_02_chg_5",
        "met_oi_chg_15",
    ]
    cross_cols = [c for c in cross_cols if c in feat_oth.columns]
    fc = feat_oth[cross_cols].copy()
    fc.columns = [f"x_{c}" for c in cross_cols]

    d = df_own.shift(1)
    o_d = oth_al.shift(1)
    mp_al = df_mp.reindex(df_own.index) if df_mp is not None and len(df_mp) > 0 else pd.DataFrame(index=df_own.index)
    mp_prev = mp_al.shift(1)

    idx_c = d["idx_close"].astype(np.float64)
    idx_h = d["idx_high"].astype(np.float64)
    idx_l = d["idx_low"].astype(np.float64)
    fut_c = d["fut_close"].astype(np.float64)
    fut_h = d["fut_high"].astype(np.float64)
    fut_l = d["fut_low"].astype(np.float64)
    fut_v = d["fut_volume"].astype(np.float64)
    fut_qv = d["fut_quote_volume"].astype(np.float64)
    fut_sg = 2.0 * d["fut_taker_buy_quote_volume"].astype(np.float64) - fut_qv
    spot_c = d["spot_close"].astype(np.float64)
    spot_v = d["spot_volume"].astype(np.float64)
    spot_qv = d["spot_quote_volume"].astype(np.float64)
    spot_sg = 2.0 * d["spot_taker_buy_quote_volume"].astype(np.float64) - spot_qv
    prem_prev = d["prem_close"].astype(np.float64)
    log_idx = np.log(np.maximum(idx_c, EPS))

    idx_o = df_own["idx_open"].astype(np.float64)
    prem_o = df_own["prem_open"].astype(np.float64)
    o_prem_o = oth_al["prem_open"].astype(np.float64)
    o_prem_prev = o_d["prem_close"].astype(np.float64)

    r1 = log_idx.diff(1)
    pk1 = np.log(np.maximum(idx_h, EPS) / np.maximum(idx_l, EPS)) / np.sqrt(4.0 * np.log(2.0))
    rv10 = np.sqrt((r1 ** 2).rolling(10, min_periods=5).mean())
    pk5 = pk1.rolling(5, min_periods=3).mean()
    pk15 = pk1.rolling(15, min_periods=5).mean()
    pk60 = pk1.rolling(60, min_periods=15).mean()
    sig10 = np.maximum(0.35 * pk5 + 0.30 * pk15 + 0.20 * rv10 + 0.15 * pk60, 1e-5) * np.sqrt(10.0)

    ext = {}
    ext["last_funding_rate"] = attach_funding_rate(df_own, df_fund)
    ts = pd.to_datetime(df_own["timestamp_utc"], utc=True)
    mod_day = (ts.dt.hour * 60 + ts.dt.minute).astype(np.float32)
    ext["time_to_funding_min"] = (480.0 - (mod_day % 480.0)).astype(np.float32)

    for w in (1, 3, 5, 10, 15, 60):
        ext[f"rel_ret_{w}"] = feat_own[f"idx_ret_{w}"] - feat_oth[f"idx_ret_{w}"]
    ext["rel_flow_5"] = feat_own["fut_flow_imb_5"] - feat_oth["fut_flow_imb_5"]
    ext["rel_basis_fut_idx"] = feat_own["basis_fut_idx"] - feat_oth["basis_fut_idx"]

    for w in (3, 5, 15, 30, 60, 240, 720):
        pm = prem_prev.rolling(w, min_periods=2).mean()
        ps = np.maximum(prem_prev.rolling(w, min_periods=3).std(), 1e-8)
        ext[f"prem_open_gap{w}_snr"] = (prem_o - pm) / sig10
        if w in (15, 60, 240):
            ext[f"prem_open_z{w}"] = (prem_o - pm) / ps

    ext["prem_jump_1s_snr"] = (prem_o - prem_prev) / sig10
    ext["idx_jump_1s_snr"] = np.log(np.maximum(idx_o, EPS) / np.maximum(idx_c, EPS)) / sig10

    bf_c_vs_io = np.log(np.maximum(fut_c, EPS) / np.maximum(idx_o, EPS))
    bs_c_vs_io = np.log(np.maximum(spot_c, EPS) / np.maximum(idx_o, EPS))
    bf_prev = feat_own["basis_fut_idx"].astype(np.float64)
    bs_prev = feat_own["basis_spot_idx"].astype(np.float64)
    for w in (15, 60, 240):
        ext[f"strict_fut_c_io_gap{w}_snr"] = (bf_c_vs_io - bf_prev.rolling(w, min_periods=5).mean()) / sig10
        ext[f"strict_spot_c_io_gap{w}_snr"] = (bs_c_vs_io - bs_prev.rolling(w, min_periods=5).mean()) / sig10

    ext["impact_1s_push_snr"] = (prem_o - bf_c_vs_io) / sig10

    mk_col = "mk_eth_open" if is_eth else "mk_btc_open"
    if mk_col in mp_al.columns:
        mk_o = mp_al[mk_col].astype(np.float64)
        mk_b = np.log(np.maximum(mk_o, EPS) / np.maximum(idx_o, EPS))
        mk_prv = np.log(np.maximum(d["mark_close"].astype(np.float64), EPS) / np.maximum(idx_c, EPS))
        ext["mark_open_gap60_snr"] = (mk_b - mk_prv.rolling(60, min_periods=10).mean()) / sig10
    else:
        ext["mark_open_gap60_snr"] = pd.Series(0.0, index=df_own.index)

    op_gap15 = (o_prem_o - o_prem_prev.rolling(15, min_periods=5).mean()) / sig10
    op_gap60 = (o_prem_o - o_prem_prev.rolling(60, min_periods=10).mean()) / sig10
    ext["x_prem_open_gap15_snr"] = op_gap15
    ext["x_prem_open_gap60_snr"] = op_gap60
    ext["mkt_prem_open_gap15_snr"] = 0.5 * (ext["prem_open_gap15_snr"] + op_gap15)
    ext["mkt_prem_open_gap60_snr"] = 0.5 * (ext["prem_open_gap60_snr"] + op_gap60)
    ext["rel_prem_open_gap15_snr"] = ext["prem_open_gap15_snr"] - op_gap15

    # Strict <= t-1 Multi-Pair Order Flow & FX-Clean Basis (falls back cleanly to 0 if absent in live lightweight mode)
    sp_fd_p = "sp_ethfdusd" if is_eth else "sp_btcfdusd"
    sp_uc_p = "sp_ethusdc" if is_eth else "sp_btcusdc"
    fu_uc_p = "fu_ethusdc" if is_eth else "fu_btcusdc"

    if "fx_fdusd_close" in mp_prev.columns and f"{sp_fd_p}_close" in mp_prev.columns:
        fx_fd_c = mp_prev["fx_fdusd_close"].astype(np.float64)
        fx_uc_c = mp_prev["fx_usdc_close"].astype(np.float64)
        fd_eq_c = mp_prev[f"{sp_fd_p}_close"].astype(np.float64) * fx_fd_c
        uc_fu_eq_c = mp_prev[f"{fu_uc_p}_close"].astype(np.float64) * fx_uc_c
        ext["strict_fdusd_c_vs_io_snr"] = np.log(np.maximum(fd_eq_c, EPS) / np.maximum(idx_o, EPS)) / sig10
        ext["strict_fdusd_c_vs_ic_snr"] = np.log(np.maximum(fd_eq_c, EPS) / np.maximum(idx_c, EPS)) / sig10
        ext["strict_usdc_fu_c_vs_io_snr"] = np.log(np.maximum(uc_fu_eq_c, EPS) / np.maximum(idx_o, EPS)) / sig10
    else:
        for k in ("strict_fdusd_c_vs_io_snr", "strict_fdusd_c_vs_ic_snr", "strict_usdc_fu_c_vs_io_snr"):
            ext[k] = pd.Series(0.0, index=df_own.index)

    for tag, pref in [("fdusd_sp", sp_fd_p), ("usdc_sp", sp_uc_p), ("usdc_fu", fu_uc_p)]:
        if f"{pref}_quote_volume" in mp_prev.columns:
            qv = mp_prev[f"{pref}_quote_volume"].astype(np.float64)
            sg = 2.0 * mp_prev[f"{pref}_taker_buy_quote_volume"].astype(np.float64) - qv
            for w in (1, 5, 15, 60):
                ext[f"{tag}_flow_{w}"] = sg.rolling(w, min_periods=1).sum() / np.maximum(qv.rolling(w, min_periods=1).sum(), EPS)
        else:
            for w in (1, 5, 15, 60):
                ext[f"{tag}_flow_{w}"] = pd.Series(0.0, index=df_own.index)

    sign_tri = 1.0 if is_eth else -1.0
    if "sp_ethbtc_close" in mp_prev.columns:
        eb_c = mp_prev["sp_ethbtc_close"].astype(np.float64)
        eb_qv = mp_prev["sp_ethbtc_quote_volume"].astype(np.float64)
        eb_sg = 2.0 * mp_prev["sp_ethbtc_taker_buy_quote_volume"].astype(np.float64) - eb_qv
        ext["ethbtc_flow_5"] = sign_tri * eb_sg.rolling(5, min_periods=1).sum() / np.maximum(eb_qv.rolling(5, min_periods=1).sum(), EPS)
        ext["ethbtc_flow_15"] = sign_tri * eb_sg.rolling(15, min_periods=3).sum() / np.maximum(eb_qv.rolling(15, min_periods=3).sum(), EPS)
        ext["ethbtc_ret_15"] = sign_tri * np.log(np.maximum(eb_c, EPS)).diff(15)
    else:
        for k in ("ethbtc_flow_5", "ethbtc_flow_15", "ethbtc_ret_15"):
            ext[k] = pd.Series(0.0, index=df_own.index)

    for pref in ("fu_sol", "fu_btcdom"):
        if f"{pref}_close" in mp_prev.columns:
            lc = np.log(np.maximum(mp_prev[f"{pref}_close"].astype(np.float64), EPS))
            ext[f"{pref}_ret_5"] = lc.diff(5)
            ext[f"{pref}_ret_60"] = lc.diff(60)
            qv = mp_prev[f"{pref}_quote_volume"].astype(np.float64)
            sg = 2.0 * mp_prev[f"{pref}_taker_buy_quote_volume"].astype(np.float64) - qv
            ext[f"{pref}_flow_15"] = sg.rolling(15, min_periods=3).sum() / np.maximum(qv.rolling(15, min_periods=3).sum(), EPS)
        else:
            for k in (f"{pref}_ret_5", f"{pref}_ret_60", f"{pref}_flow_15"):
                ext[k] = pd.Series(0.0, index=df_own.index)

    for lvl in ("02", "10", "20", "30", "40", "50"):
        b = np.maximum(d[f"dep_bid{lvl}"].astype(np.float64), 1.0)
        a = np.maximum(d[f"dep_ask{lvl}"].astype(np.float64), 1.0)
        lr = np.log(b / a)
        ext[f"dep_logr_{lvl}"] = lr
        if lvl in ("02", "10", "20"):
            ext[f"dep_logr_{lvl}_ema5"] = lr.ewm(span=5, min_periods=2).mean()
            ext[f"dep_logr_{lvl}_ema15"] = lr.ewm(span=15, min_periods=5).mean()
            ext[f"dep_logr_{lvl}_ema60"] = lr.ewm(span=60, min_periods=15).mean()
            ext[f"dep_logr_{lvl}_dev60"] = lr - ext[f"dep_logr_{lvl}_ema60"]

    b02, a02 = d["dep_bid02"].astype(np.float64), d["dep_ask02"].astype(np.float64)
    b10, a10 = d["dep_bid10"].astype(np.float64), d["dep_ask10"].astype(np.float64)
    b20, a20 = d["dep_bid20"].astype(np.float64), d["dep_ask20"].astype(np.float64)
    ext["dep_shell_logr_02_10"] = np.log(np.maximum(b10 - b02, 1.0) / np.maximum(a10 - a02, 1.0))
    ext["dep_shell_logr_10_20"] = np.log(np.maximum(b20 - b10, 1.0) / np.maximum(a20 - a10, 1.0))

    o_dl10 = np.log(np.maximum(o_d["dep_bid10"].astype(np.float64), 1.0) / np.maximum(o_d["dep_ask10"].astype(np.float64), 1.0))
    o_dl20 = np.log(np.maximum(o_d["dep_bid20"].astype(np.float64), 1.0) / np.maximum(o_d["dep_ask20"].astype(np.float64), 1.0))
    ext["x_dep_logr_10"] = o_dl10
    ext["mkt_dep_logr_10"] = 0.5 * (ext["dep_logr_10"] + o_dl10)
    ext["mkt_dep_logr_20"] = 0.5 * (ext["dep_logr_20"] + o_dl20)

    for w in (15, 60, 240, 720):
        f_vwap = fut_qv.rolling(w, min_periods=5).sum() / np.maximum(fut_v.rolling(w, min_periods=5).sum(), EPS)
        s_vwap = spot_qv.rolling(w, min_periods=5).sum() / np.maximum(spot_v.rolling(w, min_periods=5).sum(), EPS)
        ext[f"idx_vs_fut_vwap_{w}"] = np.log(np.maximum(idx_c, EPS) / np.maximum(f_vwap, EPS))
        ext[f"idx_vs_spot_vwap_{w}"] = np.log(np.maximum(idx_c, EPS) / np.maximum(s_vwap, EPS))

    for w in (120, 240, 480):
        ext[f"fut_flow_imb_{w}"] = fut_sg.rolling(w, min_periods=30).sum() / np.maximum(fut_qv.rolling(w, min_periods=30).sum(), EPS)
        ext[f"spot_flow_imb_{w}"] = spot_sg.rolling(w, min_periods=30).sum() / np.maximum(spot_qv.rolling(w, min_periods=30).sum(), EPS)

    for w in (480, 720, 1440, 2880):
        ext[f"idx_ret_{w}"] = log_idx.diff(w)
        ext[f"idx_z_{w}"] = _rolling_zscore(idx_c, w)

    ext["wick_fut_vs_idx_hi1"] = np.log(np.maximum(fut_h, EPS) / np.maximum(idx_h, EPS)) - np.log(np.maximum(fut_c, EPS) / np.maximum(idx_c, EPS))
    ext["wick_fut_vs_idx_lo1"] = np.log(np.maximum(fut_l, EPS) / np.maximum(idx_l, EPS)) - np.log(np.maximum(fut_c, EPS) / np.maximum(idx_c, EPS))
    oi_chg15 = feat_own["met_oi_chg_15"].astype(np.float64).fillna(0.0)
    ext["liq_cascade_15"] = np.minimum(oi_chg15, 0.0) * feat_own["idx_ret_15"].astype(np.float64).fillna(0.0) * np.maximum(feat_own["fut_vol_surge_5"].astype(np.float64).fillna(0.0), 0.0)

    p15 = ext["prem_open_gap15_snr"]
    p60 = ext["prem_open_gap60_snr"]
    mp15 = ext["mkt_prem_open_gap15_snr"]
    dl10 = ext["dep_logr_10"]
    dl20 = ext["dep_logr_20"]
    zr60 = feat_own["idx_z_60"].astype(np.float64)
    zr240 = feat_own["idx_z_240"].astype(np.float64)
    fl60 = feat_own["fut_flow_imb_60"].astype(np.float64)

    ext["comp_strict_core"] = (
        0.7 * p15.clip(-8, 8) + 0.5 * p60.clip(-8, 8) + 0.4 * mp15.clip(-8, 8)
        + 0.8 * dl10.clip(-4, 4) + 0.8 * dl20.clip(-4, 4)
        - 0.6 * zr60.clip(-8, 8) - 0.4 * zr240.clip(-8, 8) - 1.5 * fl60
    )

    for nm, s in [("p15", p15), ("p60", p60), ("mp15", mp15), ("dl10", dl10), ("dl20", dl20), ("zr60", zr60), ("zr240", zr240), ("fl60", fl60 * 5.0)]:
        sc = s.clip(-10.0, 10.0)
        for knot in (0.75, 1.75, 3.0):
            ext[f"hinge_pos_{nm}_{knot}"] = np.maximum(0.0, sc - knot)
            ext[f"hinge_neg_{nm}_{knot}"] = np.maximum(0.0, -sc - knot)

    dep_avg = (0.5 * dl10 + 0.5 * dl20).clip(-3, 3)
    rev60 = (-zr60).clip(-5, 5)
    ext["caseA_prem_x_dep"] = p15.clip(-6, 6) * dep_avg
    ext["caseA_prem_x_rev"] = p15.clip(-6, 6) * rev60
    ext["caseA_dep_x_rev"] = dep_avg * rev60
    ext["log_sig_10m_est"] = np.log(sig10)

    v20 = r1.rolling(20, min_periods=10).std()
    v1440 = r1.rolling(1440, min_periods=240).std()
    ext["vol_ratio_20_1440"] = v20 / np.maximum(v1440, 1e-8)

    df_ext = pd.DataFrame(ext, index=df_own.index, dtype=np.float32)
    X_all = pd.concat([feat_own, fc, df_ext], axis=1)
    X_all = X_all.loc[:, ~X_all.columns.duplicated()]
    keep = [c for c in X_all.columns if c not in NON_STATIONARY_DROP_COLS]

    v20_arr = np.where(np.isfinite(v20.values) & (v20.values > 1e-4), v20.values, 1e-3)
    meta = pd.DataFrame({
        "timestamp_utc": ts,
        "vol_20": v20_arr.astype(np.float32),
        "sig10": sig10.values.astype(np.float32),
    }, index=df_own.index)
    return X_all[keep], meta


def build_v2_features(
    df_own: pd.DataFrame,
    df_other: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    horizon: int = HORIZON_MINUTES,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Production V2 stationary feature builder (295 high-signal microstructure features).
    Zero lookahead leakage guaranteed.
    """
    X_base, y, meta = build_dataset_with_cross_asset(df_own, df_other, horizon=horizon)
    d = df_own.shift(1)
    idx_c = d["idx_close"].astype(np.float64)
    idx_h = d["idx_high"].astype(np.float64)
    idx_l = d["idx_low"].astype(np.float64)
    fut_c = d["fut_close"].astype(np.float64)
    fut_h = d["fut_high"].astype(np.float64)
    fut_l = d["fut_low"].astype(np.float64)
    fut_v = d["fut_volume"].astype(np.float64)
    fut_qv = d["fut_quote_volume"].astype(np.float64)
    fut_signed = 2.0 * d["fut_taker_buy_quote_volume"].astype(np.float64) - fut_qv
    spot_c = d["spot_close"].astype(np.float64)
    spot_v = d["spot_volume"].astype(np.float64)
    spot_qv = d["spot_quote_volume"].astype(np.float64)
    spot_signed = 2.0 * d["spot_taker_buy_quote_volume"].astype(np.float64) - spot_qv
    log_idx = np.log(np.maximum(idx_c, EPS))

    extra = {}
    extra["last_funding_rate"] = attach_funding_rate(df_own, df_fund)

    # 1. Unbounded log(bid/ask) orderbook depth ratios (preserves extreme tail wall imbalances!)
    if "dep_bid02" in d.columns:
        for lvl in ("02", "10", "20", "30", "40", "50"):
            b = np.maximum(d[f"dep_bid{lvl}"].astype(np.float64), 1.0)
            a = np.maximum(d[f"dep_ask{lvl}"].astype(np.float64), 1.0)
            lr = np.log(b / a)
            extra[f"dep_logr_{lvl}"] = lr
            if lvl in ("02", "10", "20"):
                extra[f"dep_logr_{lvl}_ema5"] = lr.ewm(span=5, min_periods=2).mean()
                extra[f"dep_logr_{lvl}_ema15"] = lr.ewm(span=15, min_periods=5).mean()
                extra[f"dep_logr_{lvl}_ema60"] = lr.ewm(span=60, min_periods=15).mean()
                extra[f"dep_logr_{lvl}_dev60"] = lr - extra[f"dep_logr_{lvl}_ema60"]
                extra[f"dep_logr_{lvl}_z60"] = _rolling_zscore(lr, 60)

        b02, a02 = d["dep_bid02"].astype(np.float64), d["dep_ask02"].astype(np.float64)
        b10, a10 = d["dep_bid10"].astype(np.float64), d["dep_ask10"].astype(np.float64)
        b20, a20 = d["dep_bid20"].astype(np.float64), d["dep_ask20"].astype(np.float64)
        extra["dep_shell_logr_02_10"] = np.log(np.maximum(b10 - b02, 1.0) / np.maximum(a10 - a02, 1.0))
        extra["dep_shell_logr_10_20"] = np.log(np.maximum(b20 - b10, 1.0) / np.maximum(a20 - a10, 1.0))

    # 2. Rolling Futures & Spot VWAP distances
    for w in (15, 60, 240, 720):
        f_vwap = fut_qv.rolling(w, min_periods=5).sum() / np.maximum(fut_v.rolling(w, min_periods=5).sum(), EPS)
        s_vwap = spot_qv.rolling(w, min_periods=5).sum() / np.maximum(spot_v.rolling(w, min_periods=5).sum(), EPS)
        extra[f"idx_vs_fut_vwap_{w}"] = np.log(np.maximum(idx_c, EPS) / np.maximum(f_vwap, EPS))
        extra[f"idx_vs_spot_vwap_{w}"] = np.log(np.maximum(idx_c, EPS) / np.maximum(s_vwap, EPS))

    # 3. Longer flow imbalances
    for w in (120, 240, 480):
        extra[f"fut_flow_imb_{w}"] = fut_signed.rolling(w, min_periods=30).sum() / np.maximum(fut_qv.rolling(w, min_periods=30).sum(), EPS)
        extra[f"spot_flow_imb_{w}"] = spot_signed.rolling(w, min_periods=30).sum() / np.maximum(spot_qv.rolling(w, min_periods=30).sum(), EPS)

    # 4. Stop-hunt wick asymmetry & forced liquidation proxy
    extra["wick_fut_vs_idx_hi1"] = np.log(np.maximum(fut_h, EPS) / np.maximum(idx_h, EPS)) - np.log(np.maximum(fut_c, EPS) / np.maximum(idx_c, EPS))
    extra["wick_fut_vs_idx_lo1"] = np.log(np.maximum(fut_l, EPS) / np.maximum(idx_l, EPS)) - np.log(np.maximum(fut_c, EPS) / np.maximum(idx_c, EPS))
    if "met_oi_chg_15" in X_base.columns:
        oi_chg15 = X_base["met_oi_chg_15"].astype(np.float64).fillna(0.0)
        ret15 = X_base["idx_ret_15"].astype(np.float64).fillna(0.0)
        vol_surge5 = X_base["fut_vol_surge_5"].astype(np.float64).fillna(0.0)
        extra["liq_cascade_15"] = np.minimum(oi_chg15, 0.0) * ret15 * np.maximum(vol_surge5, 0.0)
        extra["oi_build_15"] = np.maximum(oi_chg15, 0.0) * ret15

    # 5. Opening-tick instantaneous basis (strictly known at t:00:00)
    idx_o = df_own["idx_open"].astype(np.float64)
    fut_o = df_own["fut_open"].astype(np.float64)
    spot_o = df_own["spot_open"].astype(np.float64)
    b_fut = X_base["basis_fut_idx"].astype(np.float64)
    b_spot = X_base["basis_spot_idx"].astype(np.float64)
    b_fut_o = np.log(np.maximum(fut_o, EPS) / np.maximum(idx_o, EPS))
    b_spot_o = np.log(np.maximum(spot_o, EPS) / np.maximum(idx_o, EPS))

    for w in (5, 15, 60, 240, 720):
        mf = b_fut.rolling(w, min_periods=3).mean()
        sf = np.maximum(b_fut.rolling(w, min_periods=3).std(), 1e-8)
        ms = b_spot.rolling(w, min_periods=3).mean()
        ss = np.maximum(b_spot.rolling(w, min_periods=3).std(), 1e-8)
        extra[f"open_basis_fut_dev{w}"] = b_fut_o - mf
        extra[f"open_basis_fut_z{w}"] = (b_fut_o - mf) / sf
        extra[f"open_basis_spot_dev{w}"] = b_spot_o - ms
        extra[f"open_basis_spot_z{w}"] = (b_spot_o - ms) / ss

    extra["open_idx_jump_1s"] = np.log(np.maximum(idx_o, EPS) / np.maximum(idx_c, EPS))
    extra["open_fut_jump_1s"] = np.log(np.maximum(fut_o, EPS) / np.maximum(fut_c, EPS))
    extra["open_spot_jump_1s"] = np.log(np.maximum(spot_o, EPS) / np.maximum(spot_c, EPS))
    extra["open_lead_fut_1s"] = extra["open_fut_jump_1s"] - extra["open_idx_jump_1s"]
    extra["open_lead_spot_1s"] = extra["open_spot_jump_1s"] - extra["open_idx_jump_1s"]

    # 6. Cross-asset market-wide basis & depth pressure
    o_al = df_other.reindex(df_own.index)
    o_d = o_al.shift(1)
    o_bf = np.log(np.maximum(o_al["fut_open"].astype(np.float64), EPS) / np.maximum(o_al["idx_open"].astype(np.float64), EPS))
    o_bf_prev = np.log(np.maximum(o_d["fut_close"].astype(np.float64), EPS) / np.maximum(o_d["idx_close"].astype(np.float64), EPS))
    o_bf_z60 = (o_bf - o_bf_prev.rolling(60, min_periods=10).mean()) / np.maximum(o_bf_prev.rolling(60, min_periods=10).std(), 1e-8)
    extra["x_open_basis_fut_z60"] = o_bf_z60
    extra["mkt_open_basis_z60"] = 0.5 * (extra["open_basis_fut_z60"] + o_bf_z60)
    extra["rel_open_basis_z60"] = extra["open_basis_fut_z60"] - o_bf_z60

    if "dep_bid10" in o_d.columns and "dep_logr_10" in extra:
        o_dl10 = np.log(np.maximum(o_d["dep_bid10"].astype(np.float64), 1.0) / np.maximum(o_d["dep_ask10"].astype(np.float64), 1.0))
        o_dl20 = np.log(np.maximum(o_d["dep_bid20"].astype(np.float64), 1.0) / np.maximum(o_d["dep_ask20"].astype(np.float64), 1.0))
        extra["x_dep_logr_10"] = o_dl10
        extra["x_dep_logr_20"] = o_dl20
        extra["mkt_dep_logr_10"] = 0.5 * (extra["dep_logr_10"] + o_dl10)
        extra["mkt_dep_logr_20"] = 0.5 * (extra["dep_logr_20"] + o_dl20)

    # 7. Composite & Nonlinear Tail Emphasis Terms
    zb = extra["open_basis_fut_z60"].fillna(X_base["basis_fut_idx_z_60"])
    zsb = extra["open_basis_spot_z60"].fillna(X_base["basis_spot_idx_z_60"])
    zr60 = X_base["idx_z_60"]
    zr240 = X_base["idx_z_240"]
    dl10 = extra.get("dep_logr_10", pd.Series(0.0, index=X_base.index))
    dl20 = extra.get("dep_logr_20", pd.Series(0.0, index=X_base.index))
    f60 = X_base["fut_flow_imb_60"]

    extra["comp_v2"] = (
        0.6 * zb.clip(-8, 8) + 0.4 * zsb.clip(-8, 8)
        + 0.8 * dl10.clip(-4, 4) + 0.8 * dl20.clip(-4, 4)
        - 0.6 * zr60.clip(-8, 8) - 0.4 * zr240.clip(-8, 8) - 1.5 * f60
    )
    for nm, s in [("zb", zb), ("zsb", zsb), ("zr60", zr60), ("zr240", zr240), ("dl10", dl10), ("dl20", dl20), ("f60", f60)]:
        sc = s.clip(-10, 10)
        extra[f"nl_sq_{nm}"] = np.sign(sc) * (sc ** 2)
        extra[f"nl_sqrt_{nm}"] = np.sign(sc) * np.sqrt(np.abs(sc))

    extra["int_zb_x_neg_zr60"] = zb.clip(-8, 8) * (-zr60.clip(-8, 8))
    extra["int_zb_x_dl10"] = zb.clip(-8, 8) * dl10.clip(-4, 4)
    extra["int_dl10_x_neg_zr60"] = dl10.clip(-4, 4) * (-zr60.clip(-8, 8))
    extra["int_agree_4"] = np.sign(zb.fillna(0)) + np.sign(dl10.fillna(0)) - np.sign(zr60.fillna(0)) - np.sign(f60.fillna(0))

    ret1 = log_idx.diff(1)
    v20 = ret1.rolling(20, min_periods=10).std()
    v240 = ret1.rolling(240, min_periods=60).std()
    v1440 = ret1.rolling(1440, min_periods=240).std()
    vr = v20 / np.maximum(v1440, 1e-8)
    extra["vol_ratio_20_240"] = v20 / np.maximum(v240, 1e-8)
    extra["vol_ratio_20_1440"] = vr
    extra["int_comp_x_lowvol"] = extra["comp_v2"] / np.maximum(vr.clip(0.3, 4.0), 0.3)

    df_ext = pd.DataFrame(extra, index=X_base.index, dtype=np.float32)
    df_ext = df_ext[[c for c in df_ext.columns if c not in X_base.columns]]
    X_all = pd.concat([X_base, df_ext], axis=1)

    keep = [c for c in X_all.columns if c not in NON_STATIONARY_DROP_COLS]
    v20_arr = np.where(np.isfinite(v20.values) & (v20.values > 1e-4), v20.values, 1e-3)
    meta["vol_ratio"] = vr.values.astype(np.float32)
    meta["vol_20"] = v20_arr.astype(np.float32)
    meta["z_ret_10"] = np.clip(meta["future_ret"].values / (v20_arr * np.sqrt(float(horizon))), -4.0, 4.0).astype(np.float32)
    return X_all[keep], y, meta


def _bell_depth(x: pd.Series, scale: float = 0.72) -> pd.Series:
    return x * np.exp(-((x / scale) ** 2))


def _fix_missing_depth_snapshots(df_in: pd.DataFrame) -> pd.DataFrame:
    """Causally forward-fill genuinely missing (<= $100 or NaN) bookDepth snapshots while preserving all real walls."""
    dfc = df_in.copy()
    for lvl in ("02", "10", "20", "30", "40", "50"):
        bc, ac = f"dep_bid{lvl}", f"dep_ask{lvl}"
        if bc in dfc.columns and ac in dfc.columns:
            b = dfc[bc].astype(np.float64)
            ask = dfc[ac].astype(np.float64)
            bad = b.isna() | ask.isna() | (b <= 100.0) | (ask <= 100.0)
            if bad.any():
                dfc.loc[bad, bc] = np.nan
                dfc.loc[bad, ac] = np.nan
                dfc[bc] = dfc[bc].ffill(limit=30).astype(np.float32)
                dfc[ac] = dfc[ac].ffill(limit=30).astype(np.float32)
    return dfc


def _safe_col(df: pd.DataFrame | None, col: str, index: pd.Index, default: float = np.nan) -> pd.Series:
    if df is not None and col in df.columns:
        return df[col].astype(np.float64)
    return pd.Series(default, index=index, dtype=np.float64)


def compute_raw_arb_spread_bps(
    sym: str,
    df_own: pd.DataFrame,
    df_ext: pd.DataFrame | None = None,
) -> np.ndarray:
    """Strictly causal raw arbitrage dislocation magnitude in basis points (perpetual impact + Coinbase/OKX vs Index)."""
    a = "eth" if sym.upper().startswith("ETH") else "btc"
    d = df_own.shift(1)
    idx_o = df_own["idx_open"].astype(np.float64)
    idx_c = d["idx_close"].astype(np.float64)
    prem_o = df_own["prem_open"].astype(np.float64)
    prem_p = d["prem_close"].astype(np.float64)
    rp = (prem_o - prem_p.rolling(15, min_periods=3).mean()).abs() * 10000.0

    if df_ext is not None and f"cb_{a}_close" in df_ext.columns and f"okx_{a}_close" in df_ext.columns:
        ext_p = df_ext.reindex(df_own.index).shift(1)
        cb = ext_p[f"cb_{a}_close"].astype(np.float64)
        okx = ext_p[f"okx_{a}_close"].astype(np.float64)
        cb_b = np.log(np.maximum(cb.shift(1), EPS) / np.maximum(idx_c.shift(1), EPS)).ewm(span=180, min_periods=20).mean()
        okx_b = np.log(np.maximum(okx.shift(1), EPS) / np.maximum(idx_c.shift(1), EPS)).ewm(span=180, min_periods=20).mean()
        re = (
            0.5 * np.log(np.maximum(cb * np.exp(-cb_b), EPS) / np.maximum(idx_o, EPS))
            + 0.5 * np.log(np.maximum(okx * np.exp(-okx_b), EPS) / np.maximum(idx_o, EPS))
        ).abs() * 10000.0
        out = 0.55 * rp + 0.45 * re
    else:
        out = rp
    return np.nan_to_num(out.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_v5_linear_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """
    Representation A (397 directional features for Full & Core-SNR 4-Head Bohning Linear Extrapolation):
      - Intact V4 353 features (with missing-side <= $100 bookDepth ffill)
      - + 5 External Constituent Spot Exchanges (Coinbase, OKX, KuCoin, Bitget, Bitstamp strictly <= t-1)
      - + Instantaneous Mark-Price Internal 1s-EMA Shock (`prem_vs_mark_ema_snr`)
      - + Multi-Scale Structural Vol (`sig60`, `sig240`) & Institutional 3.8bp Fee-Hurdle SNRs & Raw BPS Hinges
      - + 1-Second Sub-Minute Spot & Zero-Fee FDUSD Microstructure (`ret3s/5s`, `flow5s/15s`, `semivar1s`, `jump_exhaust_fade_1`)
    """
    is_eth = sym.upper().startswith("ETH")
    a = "eth" if is_eth else "btc"
    oa = "btc" if is_eth else "eth"

    df_oc = _fix_missing_depth_snapshots(df_own)
    df_tc = _fix_missing_depth_snapshots(df_oth)

    X4, meta = build_v4_strict_features(sym, df_oc, df_tc, df_fund, df_mp)
    sig10 = meta["sig10"].astype(np.float64)
    sig_fee = np.sqrt(sig10 ** 2 + (3.8e-4) ** 2)

    o_al = df_tc.reindex(df_oc.index)
    d = df_oc.shift(1)
    od = o_al.shift(1)
    mp_al = df_mp.reindex(df_oc.index) if df_mp is not None and len(df_mp) > 0 else pd.DataFrame(index=df_oc.index)
    ext_p = df_ext.reindex(df_oc.index).shift(1) if df_ext is not None and len(df_ext) > 0 else None
    s1_p = df_s1.reindex(df_oc.index).shift(1) if df_s1 is not None and len(df_s1) > 0 else None

    pk1 = np.log(np.maximum(d["idx_high"].astype(np.float64), EPS) / np.maximum(d["idx_low"].astype(np.float64), EPS)) / np.sqrt(4.0 * np.log(2.0))
    sig60 = np.maximum(pk1.rolling(60, min_periods=15).mean(), 1e-5) * np.sqrt(10.0)
    sig240 = np.maximum(pk1.rolling(240, min_periods=45).mean(), 1e-5) * np.sqrt(10.0)
    sig_hyb = np.sqrt(sig10 * sig240)

    idx_o = df_oc["idx_open"].astype(np.float64)
    idx_c = d["idx_close"].astype(np.float64)
    prem_o = df_oc["prem_open"].astype(np.float64)
    prem_prev = d["prem_close"].astype(np.float64)

    o_idx_o = o_al["idx_open"].astype(np.float64)
    o_idx_c = od["idx_close"].astype(np.float64)
    o_prem_o = o_al["prem_open"].astype(np.float64)
    o_pk1 = np.log(np.maximum(od["idx_high"].astype(np.float64), EPS) / np.maximum(od["idx_low"].astype(np.float64), EPS)) / np.sqrt(4.0 * np.log(2.0))
    o_sig10 = np.maximum(o_pk1.rolling(15, min_periods=5).mean(), 1e-5) * np.sqrt(10.0)

    mark_o = _safe_col(mp_al, f"mk_{a}_open", df_oc.index, np.nan).fillna(d["mark_close"].astype(np.float64))
    o_mark_o = _safe_col(mp_al, f"mk_{oa}_open", df_oc.index, np.nan).fillna(od["mark_close"].astype(np.float64))

    nf = {}
    raw_p15 = prem_o - prem_prev.rolling(15, min_periods=3).mean()
    raw_p60 = prem_o - prem_prev.rolling(60, min_periods=10).mean()
    raw_pmk = prem_o - ((mark_o / np.maximum(idx_o, EPS)) - 1.0)

    nf["prem_gap15_feesnr"] = (raw_p15 / sig_fee).clip(-8, 8)
    nf["prem_gap15_sig60"] = (raw_p15 / sig60).clip(-8, 8)
    nf["prem_gap15_sighyb"] = (raw_p15 / sig_hyb).clip(-8, 8)
    nf["prem_gap60_feesnr"] = (raw_p60 / sig_fee).clip(-8, 8)
    nf["prem_gap60_sig240"] = (raw_p60 / sig240).clip(-8, 8)
    nf["prem_vs_mark_ema_snr"] = (raw_pmk / sig10).clip(-8, 8)
    nf["prem_vs_mark_ema_feesnr"] = (raw_pmk / sig_fee).clip(-8, 8)
    nf["x_prem_vs_mark_ema_snr"] = ((o_prem_o - ((o_mark_o / np.maximum(o_idx_o, EPS)) - 1.0)) / o_sig10).clip(-8, 8)
    nf["mkt_prem_vs_mark_ema_snr"] = 0.5 * (nf["prem_vs_mark_ema_snr"] + nf["x_prem_vs_mark_ema_snr"])

    dl10 = X4["dep_logr_10"].astype(np.float64)
    dl20 = X4["dep_logr_20"].astype(np.float64)
    nf["dep_excess_185_10"] = np.sign(dl10) * np.maximum(0.0, dl10.abs() - 1.85)
    nf["dep_excess_185_20"] = np.sign(dl20) * np.maximum(0.0, dl20.abs() - 1.85)

    def exch_raw_gaps(tag: str, bc: pd.Series, io: pd.Series, ic_p: pd.Series, span: int = 180):
        out = {"bin": np.log(np.maximum(bc, EPS) / np.maximum(io, EPS))}
        for k in ("cb", "okx", "kc", "bg", "bs"):
            col = f"{k}_{tag}_close"
            if ext_p is not None and col in ext_p.columns:
                px = ext_p[col].astype(np.float64)
                bias = np.log(np.maximum(px.shift(1), EPS) / np.maximum(ic_p.shift(1), EPS)).ewm(span=span, min_periods=15).mean()
                out[k] = np.log(np.maximum(px * np.exp(-bias), EPS) / np.maximum(io, EPS))
            else:
                out[k] = pd.Series(0.0, index=df_oc.index, dtype=np.float64)
        return pd.DataFrame(out, index=df_oc.index)

    rg180 = exch_raw_gaps(a, d["spot_close"].astype(np.float64), idx_o, idx_c, 180)
    rg45 = exch_raw_gaps(a, d["spot_close"].astype(np.float64), idx_o, idx_c, 45)
    org180 = exch_raw_gaps(oa, od["spot_close"].astype(np.float64), o_idx_o, o_idx_c, 180)

    for k in ("cb", "okx", "kc", "bg", "bs"):
        nf[f"ext_{k}_gap180_snr"] = (rg180[k] / sig10).clip(-8, 8)
    nf["ext_cb_gap45_snr"] = (rg45["cb"] / sig10).clip(-8, 8)
    nf["ext_okx_gap45_snr"] = (rg45["okx"] / sig10).clip(-8, 8)

    raw_leaders = 0.38 * rg180["okx"] + 0.37 * rg180["cb"] + 0.25 * rg180["bin"]
    raw_laggards = 0.55 * rg180["bs"] + 0.45 * rg180["kc"]
    o_raw_leaders = 0.38 * org180["okx"] + 0.37 * org180["cb"] + 0.25 * org180["bin"]

    leaders_snr = (raw_leaders / sig10).clip(-8, 8)
    leaders_feesnr = (raw_leaders / sig_fee).clip(-8, 8)
    o_leaders_snr = (o_raw_leaders / o_sig10).clip(-8, 8)

    nf["ext_leaders_snr"] = leaders_snr
    nf["ext_leaders_feesnr"] = leaders_feesnr
    nf["ext_leaders_sighyb"] = (raw_leaders / sig_hyb).clip(-8, 8)
    nf["ext_leader_minus_laggard_snr"] = ((raw_leaders - raw_laggards) / sig10).clip(-8, 8)
    nf["ext_all6_med_snr"] = (rg180.median(axis=1) / sig10).clip(-8, 8)
    nf["x_ext_leaders_snr"] = o_leaders_snr
    nf["mkt_ext_leaders_snr"] = 0.5 * (leaders_snr + o_leaders_snr)

    for ex_k in ("cb", "okx"):
        if ext_p is not None and f"{ex_k}_{a}_high" in ext_p.columns:
            c_e, h_e, l_e = ext_p[f"{ex_k}_{a}_close"], ext_p[f"{ex_k}_{a}_high"], ext_p[f"{ex_k}_{a}_low"]
            nf[f"{ex_k}_clv_1m"] = ((2.0 * c_e - h_e - l_e) / np.maximum(h_e - l_e, 1e-6)).clip(-1, 1)
        else:
            nf[f"{ex_k}_clv_1m"] = pd.Series(0.0, index=df_oc.index)

    if s1_p is not None and f"s1_{a}_c59" in s1_p.columns:
        nf["s1_c59_vs_io_snr"] = (np.log(np.maximum(s1_p[f"s1_{a}_c59"].astype(np.float64), EPS) / np.maximum(idx_o, EPS)) / sig10).clip(-8, 8)
        nf["s1_ret3s_snr"] = (s1_p[f"s1_{a}_ret3s"].astype(np.float64) / sig10).clip(-6, 6)
        nf["s1_ret5s_snr"] = (s1_p[f"s1_{a}_ret5s"].astype(np.float64) / sig10).clip(-6, 6)
        nf["s1_flow5s"] = 0.6 * s1_p[f"s1_{a}_flow5s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_flow5s", df_oc.index, 0.0)
        nf["s1_flow15s"] = 0.6 * s1_p[f"s1_{a}_flow15s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_flow15s", df_oc.index, 0.0)
        nf["s1_semivar1s"] = 0.6 * s1_p[f"s1_{a}_semivar1s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_semivar1s", df_oc.index, 0.0)
        jump1s = s1_p[f"s1_{a}_jump1s"].astype(np.float64)
        nf["jump_exhaust_fade_1"] = (-X4["idx_ret_1_vnorm"].astype(np.float64)).clip(-6, 6) * jump1s
    else:
        for k in ("s1_c59_vs_io_snr", "s1_ret3s_snr", "s1_ret5s_snr", "s1_flow5s", "s1_flow15s", "s1_semivar1s", "jump_exhaust_fade_1"):
            nf[k] = pd.Series(0.0, index=df_oc.index)

    p15 = X4["prem_open_gap15_snr"].astype(np.float64)
    same_pe = (p15 * leaders_snr) > 0.0
    nf["agree_prem_x_ext"] = np.where(same_pe, np.sign(p15) * np.minimum(np.abs(p15), np.abs(leaders_snr)), 0.0)
    sfair = 0.40 * nf["prem_gap15_feesnr"] + 0.25 * nf["prem_vs_mark_ema_feesnr"] + 0.35 * leaders_feesnr
    nf["super_fair_feesnr"] = sfair
    for knot in (0.75, 1.75, 3.0):
        nf[f"hinge_pos_sfair_{knot}"] = np.maximum(0.0, sfair - knot)
        nf[f"hinge_neg_sfair_{knot}"] = np.maximum(0.0, -sfair - knot)

    raw_arb_bps = (0.55 * raw_p15 + 0.45 * raw_leaders) * 10000.0
    nf["arb_bps_over_3"] = np.sign(raw_arb_bps) * np.maximum(0.0, raw_arb_bps.abs() - 3.0).clip(0, 25)
    nf["arb_bps_over_6"] = np.sign(raw_arb_bps) * np.maximum(0.0, raw_arb_bps.abs() - 6.0).clip(0, 25)

    X_out = pd.concat([X4, pd.DataFrame(nf, index=df_oc.index, dtype=np.float32)], axis=1)
    X_clean = pd.DataFrame(
        np.nan_to_num(X_out.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        index=X_out.index,
        columns=X_out.columns,
    )
    cols = list(X_clean.columns)
    lin_idx = list(range(len(cols)))
    core_kw = (
        "prem_open_gap", "prem_gap15_", "prem_gap60_", "prem_vs_mark_ema", "mkt_prem", "x_prem", "mark_open_gap",
        "ext_leaders", "ext_leader_minus_laggard", "ext_cb_gap", "ext_okx_gap", "ext_all6_med", "mkt_ext_leaders", "x_ext_leaders",
        "dep_logr_02", "dep_logr_10", "dep_logr_20", "dep_shell_logr", "mkt_dep_logr", "dep_excess_185",
        "s1_c59_vs_io", "s1_ret3s", "s1_ret5s", "s1_flow5s", "s1_flow15s", "s1_semivar1s", "jump_exhaust_fade_1",
        "agree_prem_x_ext", "super_fair_feesnr", "hinge_pos_sfair", "hinge_neg_sfair", "arb_bps_over_",
        "comp_strict_core", "hinge_pos_p15", "hinge_neg_p15", "caseA_", "cb_clv_1m", "okx_clv_1m",
        "idx_z_20", "idx_z_60", "idx_z_240", "idx_ret_1_vnorm", "idx_ret_5_vnorm", "idx_ret_15_vnorm",
        "fut_flow_imb_5", "fut_flow_imb_15", "fut_flow_imb_60", "spot_flow_imb_15",
        "idx_vs_fut_vwap_15", "idx_vs_spot_vwap_15", "idx_vs_spot_vwap_60",
    )
    core_idx = [i for i in lin_idx if any(cols[i].startswith(k) or k in cols[i] for k in core_kw)]
    return X_clean, meta, lin_idx, core_idx


def build_v5_spoof_free_gbdt_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Representation B (142 Spoof-Free Bell-Depth Core + Symmetric Regime Conditioners for CatBoost / XGBoost / LightGBM).
    Prevents tree splits from overfitting single-sided extreme orderbook wall noise while explicitly providing
    Variance Ratios, 1s Jump Ratios, Cross-Exchange Dispersion, and Funding Cycle conditioners.
    """
    is_eth = sym.upper().startswith("ETH")
    a = "eth" if is_eth else "btc"
    oa = "btc" if is_eth else "eth"

    o_al = df_oth.reindex(df_own.index)
    d = df_own.shift(1)
    od = o_al.shift(1)
    mp_al = df_mp.reindex(df_own.index) if df_mp is not None and len(df_mp) > 0 else pd.DataFrame(index=df_own.index)
    mp_p = mp_al.shift(1)
    ext_p = df_ext.reindex(df_own.index).shift(1) if df_ext is not None and len(df_ext) > 0 else None
    s1_p = df_s1.reindex(df_own.index).shift(1) if df_s1 is not None and len(df_s1) > 0 else None

    idx_c = d["idx_close"].astype(np.float64)
    idx_h = d["idx_high"].astype(np.float64)
    idx_l = d["idx_low"].astype(np.float64)
    fut_c = d["fut_close"].astype(np.float64)
    fut_v = d["fut_volume"].astype(np.float64)
    fut_qv = d["fut_quote_volume"].astype(np.float64)
    fut_sg = 2.0 * d["fut_taker_buy_quote_volume"].astype(np.float64) - fut_qv
    spot_c = d["spot_close"].astype(np.float64)
    spot_v = d["spot_volume"].astype(np.float64)
    spot_qv = d["spot_quote_volume"].astype(np.float64)
    spot_sg = 2.0 * d["spot_taker_buy_quote_volume"].astype(np.float64) - spot_qv
    prem_prev = d["prem_close"].astype(np.float64)

    o_idx_c = od["idx_close"].astype(np.float64)
    o_prem_prev = od["prem_close"].astype(np.float64)
    o_fut_qv = od["fut_quote_volume"].astype(np.float64)
    o_fut_sg = 2.0 * od["fut_taker_buy_quote_volume"].astype(np.float64) - o_fut_qv

    idx_o = df_own["idx_open"].astype(np.float64)
    prem_o = df_own["prem_open"].astype(np.float64)
    mark_o = _safe_col(mp_al, f"mk_{a}_open", df_own.index, np.nan).fillna(d["mark_close"].astype(np.float64))
    o_idx_o = o_al["idx_open"].astype(np.float64)
    o_prem_o = o_al["prem_open"].astype(np.float64)
    o_mark_o = _safe_col(mp_al, f"mk_{oa}_open", df_own.index, np.nan).fillna(od["mark_close"].astype(np.float64))

    log_idx = np.log(np.maximum(idx_c, EPS))
    o_log_idx = np.log(np.maximum(o_idx_c, EPS))
    r1 = log_idx.diff(1)

    pk1 = np.log(np.maximum(idx_h, EPS) / np.maximum(idx_l, EPS)) / np.sqrt(4.0 * np.log(2.0))
    rv10 = np.sqrt((r1 ** 2).rolling(10, min_periods=5).mean())
    sig10 = np.maximum(0.35 * pk1.rolling(5, min_periods=2).mean() + 0.30 * pk1.rolling(15, min_periods=5).mean() + 0.20 * rv10 + 0.15 * pk1.rolling(60, min_periods=15).mean(), 1e-5) * np.sqrt(10.0)
    o_pk1 = np.log(np.maximum(od["idx_high"].astype(np.float64), EPS) / np.maximum(od["idx_low"].astype(np.float64), EPS)) / np.sqrt(4.0 * np.log(2.0))
    o_sig10 = np.maximum(0.45 * o_pk1.rolling(5, min_periods=2).mean() + 0.35 * o_pk1.rolling(15, min_periods=5).mean() + 0.20 * o_pk1.rolling(60, min_periods=15).mean(), 1e-5) * np.sqrt(10.0)

    f = {}
    for w in (3, 5, 15, 30, 60, 240, 720):
        f[f"prem_gap{w}_snr"] = ((prem_o - prem_prev.rolling(w, min_periods=2).mean()) / sig10).clip(-8, 8)
    f["prem_vs_mark_ema_snr"] = ((prem_o - ((mark_o / np.maximum(idx_o, EPS)) - 1.0)) / sig10).clip(-8, 8)
    f["x_prem_vs_mark_ema_snr"] = ((o_prem_o - ((o_mark_o / np.maximum(o_idx_o, EPS)) - 1.0)) / o_sig10).clip(-8, 8)
    f["mkt_prem_vs_mark_ema_snr"] = 0.5 * (f["prem_vs_mark_ema_snr"] + f["x_prem_vs_mark_ema_snr"])
    f["prem_jump_1s_snr"] = ((prem_o - prem_prev) / sig10).clip(-8, 8)
    f["idx_jump_1s_snr"] = (np.log(np.maximum(idx_o, EPS) / np.maximum(idx_c, EPS)) / sig10).clip(-8, 8)

    op15 = ((o_prem_o - o_prem_prev.rolling(15, min_periods=3).mean()) / o_sig10).clip(-8, 8)
    op60 = ((o_prem_o - o_prem_prev.rolling(60, min_periods=10).mean()) / o_sig10).clip(-8, 8)
    f["x_prem_gap15_snr"] = op15
    f["x_prem_gap60_snr"] = op60
    f["mkt_prem_gap15_snr"] = 0.5 * (f["prem_gap15_snr"] + op15)
    f["mkt_prem_gap60_snr"] = 0.5 * (f["prem_gap60_snr"] + op60)
    f["rel_prem_gap15_snr"] = f["prem_gap15_snr"] - op15

    bf_c_io = np.log(np.maximum(fut_c, EPS) / np.maximum(idx_o, EPS))
    bf_prev = np.log(np.maximum(fut_c, EPS) / np.maximum(idx_c, EPS))
    f["fut_c_io_gap15_snr"] = ((bf_c_io - bf_prev.rolling(15, min_periods=3).mean()) / sig10).clip(-8, 8)
    f["fut_c_io_gap60_snr"] = ((bf_c_io - bf_prev.rolling(60, min_periods=10).mean()) / sig10).clip(-8, 8)
    f["impact_1s_push_snr"] = ((prem_o - bf_c_io) / sig10).clip(-8, 8)

    def exch_gaps(tag: str, bc: pd.Series, io: pd.Series, ic_p: pd.Series, sig: pd.Series, span: int = 180):
        out = {"bin": (np.log(np.maximum(bc, EPS) / np.maximum(io, EPS)) / sig).clip(-8, 8)}
        for k in ("cb", "okx", "kc", "bg", "bs"):
            col = f"{k}_{tag}_close"
            if ext_p is not None and col in ext_p.columns:
                px = ext_p[col].astype(np.float64)
                bias = np.log(np.maximum(px.shift(1), EPS) / np.maximum(ic_p.shift(1), EPS)).ewm(span=span, min_periods=15).mean()
                out[k] = (np.log(np.maximum(px * np.exp(-bias), EPS) / np.maximum(io, EPS)) / sig).clip(-8, 8)
            else:
                out[k] = pd.Series(0.0, index=df_own.index, dtype=np.float64)
        return pd.DataFrame(out, index=df_own.index)

    g180 = exch_gaps(a, spot_c, idx_o, idx_c, sig10, 180)
    g45 = exch_gaps(a, spot_c, idx_o, idx_c, sig10, 45)
    og180 = exch_gaps(oa, od["spot_close"].astype(np.float64), o_idx_o, o_idx_c, o_sig10, 180)

    for k in ("cb", "okx", "bg", "kc", "bs", "bin"):
        f[f"ext_{k}_gap180_snr"] = g180[k]
    f["ext_cb_gap45_snr"] = g45["cb"]
    f["ext_okx_gap45_snr"] = g45["okx"]

    leaders_180 = 0.38 * g180["okx"] + 0.37 * g180["cb"] + 0.25 * g180["bin"]
    leaders_45 = 0.42 * g45["okx"] + 0.42 * g45["cb"] + 0.16 * g45["bin"]
    laggards_180 = 0.55 * g180["bs"] + 0.45 * g180["kc"]
    o_leaders_180 = 0.38 * og180["okx"] + 0.37 * og180["cb"] + 0.25 * og180["bin"]

    f["ext_leaders180_snr"] = leaders_180
    f["ext_leaders45_snr"] = leaders_45
    f["ext_leader_minus_laggard_snr"] = (leaders_180 - laggards_180).clip(-8, 8)
    f["ext_all6_med_snr"] = g180.median(axis=1)
    f["ext_unanimous"] = ((g180 > 0).sum(axis=1) - (g180 < 0).sum(axis=1)).astype(np.float64) / 6.0
    f["x_ext_leaders180_snr"] = o_leaders_180
    f["mkt_ext_leaders180_snr"] = 0.5 * (leaders_180 + o_leaders_180)

    for ex_k in ("cb", "okx"):
        if ext_p is not None and f"{ex_k}_{a}_high" in ext_p.columns:
            c_e, h_e, l_e = ext_p[f"{ex_k}_{a}_close"], ext_p[f"{ex_k}_{a}_high"], ext_p[f"{ex_k}_{a}_low"]
            f[f"{ex_k}_clv_1m"] = ((2.0 * c_e - h_e - l_e) / np.maximum(h_e - l_e, 1e-6)).clip(-1, 1)
        else:
            f[f"{ex_k}_clv_1m"] = pd.Series(0.0, index=df_own.index)

    if s1_p is not None and f"s1_{a}_c59" in s1_p.columns:
        f["s1_c59_vs_io_snr"] = (np.log(np.maximum(s1_p[f"s1_{a}_c59"].astype(np.float64), EPS) / np.maximum(idx_o, EPS)) / sig10).clip(-8, 8)
        f["s1_ret3s_snr"] = (s1_p[f"s1_{a}_ret3s"].astype(np.float64) / sig10).clip(-6, 6)
        f["s1_ret5s_snr"] = (s1_p[f"s1_{a}_ret5s"].astype(np.float64) / sig10).clip(-6, 6)
        f["s1_ret15s_snr"] = (s1_p[f"s1_{a}_ret15s"].astype(np.float64) / sig10).clip(-6, 6)
        f["s1_flow5s"] = 0.6 * s1_p[f"s1_{a}_flow5s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_flow5s", df_own.index, 0.0)
        f["s1_flow15s"] = 0.6 * s1_p[f"s1_{a}_flow15s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_flow15s", df_own.index, 0.0)
        f["x_s1_flow5s"] = 0.6 * _safe_col(s1_p, f"s1_{oa}_flow5s", df_own.index, 0.0) + 0.4 * _safe_col(s1_p, f"s1_{oa}fd_flow5s", df_own.index, 0.0)
        f["s1_semivar1s"] = 0.6 * s1_p[f"s1_{a}_semivar1s"].astype(np.float64) + 0.4 * _safe_col(s1_p, f"s1_{a}fd_semivar1s", df_own.index, 0.0)
        jump1s = s1_p[f"s1_{a}_jump1s"].astype(np.float64)
    else:
        for k in ("s1_c59_vs_io_snr", "s1_ret3s_snr", "s1_ret5s_snr", "s1_ret15s_snr", "s1_flow5s", "s1_flow15s", "x_s1_flow5s", "s1_semivar1s"):
            f[k] = pd.Series(0.0, index=df_own.index)
        jump1s = pd.Series(0.0, index=df_own.index)

    b02, a02 = np.maximum(d["dep_bid02"].astype(np.float64), 1.0), np.maximum(d["dep_ask02"].astype(np.float64), 1.0)
    b10, a10 = np.maximum(d["dep_bid10"].astype(np.float64), 1.0), np.maximum(d["dep_ask10"].astype(np.float64), 1.0)
    b20, a20 = np.maximum(d["dep_bid20"].astype(np.float64), 1.0), np.maximum(d["dep_ask20"].astype(np.float64), 1.0)
    dl02, dl10, dl20 = np.log(b02 / a02), np.log(b10 / a10), np.log(b20 / a20)
    sh02_10 = np.log(np.maximum(b10 - b02, 1.0) / np.maximum(a10 - a02, 1.0))
    sh10_20 = np.log(np.maximum(b20 - b10, 1.0) / np.maximum(a20 - a10, 1.0))
    o_dl10 = np.log(np.maximum(od["dep_bid10"].astype(np.float64), 1.0) / np.maximum(od["dep_ask10"].astype(np.float64), 1.0))
    o_dl20 = np.log(np.maximum(od["dep_bid20"].astype(np.float64), 1.0) / np.maximum(od["dep_ask20"].astype(np.float64), 1.0))

    f["dep_bell_02"] = _bell_depth(dl02, 0.85)
    f["dep_bell_10"] = _bell_depth(dl10, 0.72)
    f["dep_bell_20"] = _bell_depth(dl20, 0.72)
    f["dep_bell_10_ema5"] = _bell_depth(dl10.ewm(span=5, min_periods=2).mean(), 0.72)
    f["dep_bell_10_ema15"] = _bell_depth(dl10.ewm(span=15, min_periods=5).mean(), 0.72)
    f["dep_bell_20_ema15"] = _bell_depth(dl20.ewm(span=15, min_periods=5).mean(), 0.72)
    f["dep_bell_shell_02_10"] = _bell_depth(sh02_10, 0.75)
    f["dep_bell_shell_10_20"] = _bell_depth(sh10_20, 0.75)
    f["x_dep_bell_10"] = _bell_depth(o_dl10, 0.72)
    f["mkt_dep_bell_10"] = 0.5 * (f["dep_bell_10"] + f["x_dep_bell_10"])
    f["mkt_dep_bell_20"] = 0.5 * (f["dep_bell_20"] + _bell_depth(o_dl20, 0.72))

    for w in (1, 3, 5, 10, 15, 30, 60, 240):
        f[f"idx_ret_{w}_snr"] = (log_idx.diff(w) / (sig10 * np.sqrt(max(w / 10.0, 0.25)))).clip(-8, 8)
    for w in (10, 20, 60, 240, 720):
        f[f"idx_z_{w}"] = _rolling_zscore(idx_c, w).clip(-8, 8)
    f["x_idx_z_20"] = _rolling_zscore(o_idx_c, 20).clip(-8, 8)
    f["x_idx_z_60"] = _rolling_zscore(o_idx_c, 60).clip(-8, 8)
    f["rel_ret_5_snr"] = ((log_idx.diff(5) - o_log_idx.diff(5)) / sig10).clip(-8, 8)
    f["rel_ret_15_snr"] = ((log_idx.diff(15) - o_log_idx.diff(15)) / sig10).clip(-8, 8)
    f["idx_rsi_14_c"] = (_rsi(idx_c, 14) - 50.0) / 25.0

    for w in (1, 15, 60, 240):
        f_vw = fut_qv.rolling(w, min_periods=1).sum() / np.maximum(fut_v.rolling(w, min_periods=1).sum(), EPS)
        s_vw = spot_qv.rolling(w, min_periods=1).sum() / np.maximum(spot_v.rolling(w, min_periods=1).sum(), EPS)
        f[f"io_vs_fvwap_{w}_snr"] = (np.log(np.maximum(idx_o, EPS) / np.maximum(f_vw, EPS)) / (sig10 * np.sqrt(max(w / 10.0, 0.5)))).clip(-8, 8)
        f[f"io_vs_svwap_{w}_snr"] = (np.log(np.maximum(idx_o, EPS) / np.maximum(s_vw, EPS)) / (sig10 * np.sqrt(max(w / 10.0, 0.5)))).clip(-8, 8)

    for w in (1, 5, 15, 60, 240):
        f[f"fut_flow_{w}"] = fut_sg.rolling(w, min_periods=1).sum() / np.maximum(fut_qv.rolling(w, min_periods=1).sum(), EPS)
        f[f"spot_flow_{w}"] = spot_sg.rolling(w, min_periods=1).sum() / np.maximum(spot_qv.rolling(w, min_periods=1).sum(), EPS)
    f["x_fut_flow_5"] = o_fut_sg.rolling(5, min_periods=1).sum() / np.maximum(o_fut_qv.rolling(5, min_periods=1).sum(), EPS)
    f["x_fut_flow_60"] = o_fut_sg.rolling(60, min_periods=10).sum() / np.maximum(o_fut_qv.rolling(60, min_periods=10).sum(), EPS)

    sp_fd_p = "sp_ethfdusd" if is_eth else "sp_btcfdusd"
    fu_uc_p = "fu_ethusdc" if is_eth else "fu_btcusdc"
    for tag, pref in [("fd_sp", sp_fd_p), ("uc_fu", fu_uc_p)]:
        if f"{pref}_quote_volume" in mp_p.columns:
            qv = mp_p[f"{pref}_quote_volume"].astype(np.float64)
            sg = 2.0 * mp_p[f"{pref}_taker_buy_quote_volume"].astype(np.float64) - qv
            f[f"{tag}_flow_15"] = sg.rolling(15, min_periods=2).sum() / np.maximum(qv.rolling(15, min_periods=2).sum(), EPS)
            f[f"{tag}_flow_60"] = sg.rolling(60, min_periods=10).sum() / np.maximum(qv.rolling(60, min_periods=10).sum(), EPS)
        else:
            f[f"{tag}_flow_15"] = pd.Series(0.0, index=df_own.index)
            f[f"{tag}_flow_60"] = pd.Series(0.0, index=df_own.index)

    f["last_funding_rate"] = attach_funding_rate(df_own, df_fund)
    f["met_oi_chg_15"] = np.log(np.maximum(d["met_oi"].astype(np.float64), EPS)).diff(15)
    top_pos = np.log(np.maximum(d["met_top_pos_ls"].astype(np.float64), EPS))
    glob_ls = np.log(np.maximum(d["met_global_ls"].astype(np.float64), EPS))
    f["met_smart_chg_60"] = top_pos.diff(60) - glob_ls.diff(60)

    p15 = f["prem_gap15_snr"]
    p60 = f["prem_gap60_snr"]
    pmk = f["prem_vs_mark_ema_snr"]
    ld = f["ext_leaders180_snr"]
    db = 0.5 * (f["dep_bell_10"] + f["dep_bell_20"])
    rev60 = -f["idx_z_60"]

    same_pe = (p15 * ld) > 0.0
    f["agree_prem_x_ext"] = np.where(same_pe, np.sign(p15) * np.minimum(np.abs(p15), np.abs(ld)), 0.0)
    f["jump_exhaust_fade_1"] = (-f["idx_ret_1_snr"]) * jump1s

    super_fair = 0.38 * p15 + 0.24 * pmk + 0.38 * ld
    f["super_fair_snr"] = super_fair
    f["comp_core_v7"] = (
        0.55 * p15 + 0.35 * pmk + 0.35 * p60 + 0.55 * ld
        + 0.85 * f["dep_bell_10"] + 0.85 * f["dep_bell_20"]
        - 0.60 * f["idx_z_60"] - 0.35 * f["idx_z_240"] - 1.25 * f["fut_flow_60"]
    )

    for nm, s in [("sfair", super_fair), ("p15", p15), ("ld", ld), ("zr60", f["idx_z_60"])]:
        for knot in (0.7, 1.6, 2.8):
            f[f"hpos_{nm}_{knot}"] = np.maximum(0.0, s - knot)
            f[f"hneg_{nm}_{knot}"] = np.maximum(0.0, -s - knot)

    f["caseA_sfair_x_dbell"] = super_fair.clip(-6, 6) * db
    f["caseA_sfair_x_rev"] = super_fair.clip(-6, 6) * rev60.clip(-5, 5)

    r5 = log_idx.diff(5); r15 = log_idx.diff(15)
    vr5 = (r5.rolling(60, min_periods=20).var() / np.maximum(5.0 * r1.rolling(60, min_periods=20).var(), EPS)).clip(0.1, 4.0)
    vr15 = (r15.rolling(120, min_periods=30).var() / np.maximum(15.0 * r1.rolling(120, min_periods=30).var(), EPS)).clip(0.1, 4.0)

    ts = pd.to_datetime(df_own["timestamp_utc"], utc=True)
    mod_8h = ((ts.dt.hour * 60 + ts.dt.minute) % 480).astype(np.float64)
    fund_cos = np.cos(2.0 * np.pi * mod_8h / 480.0)
    f["mod_rev60_x_lowvr"] = rev60 * np.clip(1.15 - vr15, -0.8, 0.8)
    f["mod_sfair_x_fundcos"] = super_fair * fund_cos

    f["sym_vr5"] = vr5
    f["sym_vr15"] = vr15
    f["sym_jump1s"] = jump1s
    f["sym_ext_disp"] = g180.std(axis=1).clip(0, 8)
    f["sym_spoof_abs10"] = np.maximum(0.0, dl10.abs() - 0.75)
    f["sym_log_sig10"] = np.log(sig10)
    f["sym_vol_ratio_5_60"] = (pk1.rolling(5, min_periods=2).mean() / np.maximum(pk1.rolling(60, min_periods=15).mean(), EPS)).clip(0.2, 4.0)
    f["sym_dep_liq10_z60"] = _rolling_zscore(np.log1p(b10 + a10), 60).clip(-5, 5)
    f["sym_fund_cos"] = fund_cos

    df_all = pd.DataFrame(f, index=df_own.index, dtype=np.float32)
    return pd.DataFrame(
        np.nan_to_num(df_all.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        index=df_own.index,
        columns=df_all.columns,
    )


def build_mpb_mtf_macro_features(
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Strictly causal (<= t - 1) V6 upgrade features inspired by MPB-WebSocket-17 + Macro Multi-Timeframe structure:
      1. Signed (44 purely antisymmetric zero-drift features for BOTH Linear Bohning & GBDT):
         - MPB 3-Way Flow-Price Reaction Decomposition (Push / Diverge-Absorption / Stall-Iceberg) across 1m/5m/15m Fut+Spot + Cross 5m
         - MPB Multi-Timeframe Rolling Candle Geometry (5m, 15m, 60m, 240m, 1440m vol-normalized 1-bar & 3-bar returns, signed efficiency, S/R position)
         - Macro 1D & 3D Institutional Orderflow, VWAP distance, and explicit '顺大逆小' (1D flow x 4h pullback) interaction
      2. Unsigned (12 symmetric regime conditioners ONLY for GBDT trees — keeps linear model 100% free of bull/bear intercept bias):
         - Multi-timeframe relative candle ranges & unsigned trend efficiencies (5m..1440m), plus 1h/1d & 1d/7d volatility ratios
    """
    d = df_own.shift(1)
    od = df_oth.reindex(df_own.index).shift(1)
    ic = d["idx_close"].astype(np.float64)
    ih = d["idx_high"].astype(np.float64)
    il = d["idx_low"].astype(np.float64)
    lp = np.log(np.maximum(ic, EPS))
    r1 = lp.diff(1)
    abs_r1 = r1.abs()

    fqv = d["fut_quote_volume"].astype(np.float64)
    fv = d["fut_volume"].astype(np.float64)
    fsg = 2.0 * d["fut_taker_buy_quote_volume"].astype(np.float64) - fqv
    sqv = d["spot_quote_volume"].astype(np.float64)
    ssg = 2.0 * d["spot_taker_buy_quote_volume"].astype(np.float64) - sqv

    ofqv = od["fut_quote_volume"].astype(np.float64)
    ofsg = 2.0 * od["fut_taker_buy_quote_volume"].astype(np.float64) - ofqv
    olp = np.log(np.maximum(od["idx_close"].astype(np.float64), EPS))

    vol20 = np.maximum(r1.rolling(20, min_periods=10).std(), 1e-5)
    vol60 = np.maximum(r1.rolling(60, min_periods=20).std(), 1e-5)
    vol1440 = np.maximum(r1.rolling(1440, min_periods=180).std(), 1e-5)
    vol7d = np.maximum(r1.rolling(10080, min_periods=1440).std(), 1e-5)
    ovol20 = np.maximum(olp.diff(1).rolling(20, min_periods=10).std(), 1e-5)

    signed = {}
    unsigned = {}

    # A. MPB 3-Way Flow-Price Reaction Decomposition (Push / Diverge-Absorption / Stall-Iceberg)
    for w in (1, 5, 15):
        norm_ret = (lp.diff(w) / (vol20 * np.sqrt(w))).clip(-8.0, 8.0)
        for tag, sg, qv in (("fut", fsg, fqv), ("spot", ssg, sqv)):
            fl = sg.rolling(w, min_periods=1).sum() / np.maximum(qv.rolling(w, min_periods=1).sum(), EPS)
            resp = np.tanh(np.sign(fl) * norm_ret)
            signed[f"fr_{tag}_push_{w}"] = fl * np.maximum(0.0, resp)
            signed[f"fr_{tag}_diverge_{w}"] = fl * np.maximum(0.0, -resp)
            signed[f"fr_{tag}_absorb_{w}"] = fl * (1.0 - np.abs(resp))

    onorm5 = (olp.diff(5) / (ovol20 * np.sqrt(5.0))).clip(-8.0, 8.0)
    ofl5 = ofsg.rolling(5, min_periods=1).sum() / np.maximum(ofqv.rolling(5, min_periods=1).sum(), EPS)
    oresp5 = np.tanh(np.sign(ofl5) * onorm5)
    signed["x_fr_fut_push_5"] = ofl5 * np.maximum(0.0, oresp5)
    signed["x_fr_fut_diverge_5"] = ofl5 * np.maximum(0.0, -oresp5)
    signed["x_fr_fut_absorb_5"] = ofl5 * (1.0 - np.abs(oresp5))

    # B. Multi-Timeframe Rolling Candle Geometry & S/R (5m, 15m, 60m, 240m, 1440m)
    for p in (5, 15, 60, 240, 1440):
        ret_p = lp.diff(p)
        ret_3p = lp.diff(3 * p)
        hi_p = ih.rolling(p, min_periods=max(2, p // 2)).max()
        lo_p = il.rolling(p, min_periods=max(2, p // 2)).min()
        rng_p = np.log(np.maximum(hi_p, EPS) / np.maximum(lo_p, EPS))
        path_3p = abs_r1.rolling(3 * p, min_periods=max(3, p)).sum()
        eff_3p = (ret_3p.abs() / np.maximum(path_3p, 1e-8)).clip(0.0, 1.0)

        signed[f"mtf_ret_{p}_vn"] = (ret_p / (vol60 * np.sqrt(p))).clip(-8.0, 8.0)
        signed[f"mtf_ret3_{p}_vn"] = (ret_3p / (vol60 * np.sqrt(3.0 * p))).clip(-8.0, 8.0)
        signed[f"mtf_signed_eff3_{p}"] = np.sign(ret_3p) * eff_3p
        if p in (60, 240, 1440):
            signed[f"mtf_sr_pos_{p}"] = ((ic - lo_p) / np.maximum(hi_p - lo_p, EPS) - 0.5).clip(-0.5, 0.5)

        unsigned[f"sym_mtf_rng_{p}_rel"] = (rng_p / (vol60 * np.sqrt(p))).clip(0.0, 12.0)
        unsigned[f"sym_mtf_eff3_{p}"] = eff_3p

    # C. Macro 1D & 3D Institutional Orderflow, VWAP, and Volatility Regime
    for w, tag in ((1440, "1d"), (4320, "3d")):
        f_fl = fsg.rolling(w, min_periods=max(30, w // 4)).sum() / np.maximum(fqv.rolling(w, min_periods=max(30, w // 4)).sum(), EPS)
        s_fl = ssg.rolling(w, min_periods=max(30, w // 4)).sum() / np.maximum(sqv.rolling(w, min_periods=max(30, w // 4)).sum(), EPS)
        signed[f"mac_comb_flow_{tag}"] = 0.5 * (f_fl + s_fl)
        vw = fqv.rolling(w, min_periods=max(30, w // 4)).sum() / np.maximum(fv.rolling(w, min_periods=max(30, w // 4)).sum(), EPS)
        signed[f"mac_vs_fvwap_{tag}_vn"] = (np.log(np.maximum(ic, EPS) / np.maximum(vw, EPS)) / (vol1440 * np.sqrt(w))).clip(-8.0, 8.0)

    signed["mtf_macro1d_x_rev4h"] = signed["mac_comb_flow_1d"] * (-signed["mtf_ret_240_vn"])
    unsigned["sym_vol_ratio_1h_1d"] = (vol60 / vol1440).clip(0.15, 5.0)
    unsigned["sym_vol_ratio_1d_7d"] = (vol1440 / vol7d).clip(0.25, 4.0)

    def _clean(dct: dict) -> pd.DataFrame:
        df_tmp = pd.DataFrame(dct, index=df_own.index, dtype=np.float32)
        return pd.DataFrame(
            np.nan_to_num(df_tmp.values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
            index=df_own.index,
            columns=df_tmp.columns,
        )

    return _clean(signed), _clean(unsigned)


def build_forward_magnitude_features(df_own: pd.DataFrame, meta_sig10: pd.Series) -> np.ndarray:
    """
    Strictly causal (<= t - 1) 25-feature HAR-RV + Diurnal UTC Volatility predictor matrix
    for ForwardMagnitudeModel: predicts E[log(|ret_{t -> t+H}| + 1e-6)].
    """
    d = df_own.shift(1)
    ic = d["idx_close"].astype(np.float64)
    ih = d["idx_high"].astype(np.float64)
    il = d["idx_low"].astype(np.float64)
    r1 = np.log(np.maximum(ic, EPS)).diff(1)
    pk1 = np.log(np.maximum(ih, EPS) / np.maximum(il, EPS)) / np.sqrt(4.0 * np.log(2.0))
    vol60 = np.maximum(r1.rolling(60, min_periods=15).std(), 1e-5)
    vol1440 = np.maximum(r1.rolling(1440, min_periods=180).std(), 1e-5)
    vol7d = np.maximum(r1.rolling(10080, min_periods=1440).std(), 1e-5)

    ts_l = pd.to_datetime(df_own["timestamp_utc"], utc=True)
    mod = (ts_l.dt.hour * 60 + ts_l.dt.minute).astype(np.float64).values

    cols = [
        np.log(np.maximum(np.nan_to_num(meta_sig10.values.astype(np.float64), nan=1e-3), 1e-5)),
        np.log(np.maximum(pk1.rolling(5, min_periods=2).mean().values, 1e-5)),
        np.log(np.maximum(pk1.rolling(15, min_periods=5).mean().values, 1e-5)),
        np.log(np.maximum(pk1.rolling(60, min_periods=15).mean().values, 1e-5)),
        np.log(np.maximum(pk1.rolling(240, min_periods=45).mean().values, 1e-5)),
        np.log(np.maximum(pk1.rolling(1440, min_periods=180).mean().values, 1e-5)),
        np.log(np.maximum(np.sqrt((r1 ** 2).rolling(10, min_periods=5).mean().values), 1e-5)),
        np.log(np.maximum(np.sqrt((r1 ** 2).rolling(60, min_periods=15).mean().values), 1e-5)),
        (vol60 / vol1440).clip(0.15, 5.0).values,
        (vol1440 / vol7d).clip(0.25, 4.0).values,
        (ts_l.dt.dayofweek >= 5).astype(np.float64).values,
    ]
    for k in range(1, 7):
        ang = 2.0 * np.pi * k * mod / 1440.0
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    cols.append(np.exp(-0.5 * (np.minimum(np.abs(mod - 810.0), np.abs(mod - 870.0)) / 18.0) ** 2))
    cols.append(np.exp(-0.5 * (np.minimum(mod % 60.0, 60.0 - (mod % 60.0)) / 4.0) ** 2))

    M = np.column_stack([np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for v in cols]).astype(np.float32)
    return M


def build_v6_linear_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """
    V6 Representation A (441 directional features):
      V5 397 features + 44 strictly antisymmetric MPB Flow-Price Reaction, Multi-Timeframe Rolling Candle/S&R,
      and Macro 1D/3D Institutional Orderflow features.
    """
    X5, meta, _, core_idx = build_v5_linear_features(sym, df_own, df_oth, df_fund, df_mp, df_ext, df_s1)
    signed_df, _ = build_mpb_mtf_macro_features(df_own, df_oth)
    X_out = pd.concat([X5, signed_df], axis=1)
    cols = list(X_out.columns)
    lin_idx = list(range(len(cols)))
    # Include the top signed MTF S/R & Flow-Divergence signals in Core-SNR specialist as well
    extra_core_kw = ("mtf_sr_pos_", "mtf_ret_240_vn", "mtf_ret_1440_vn", "mtf_ret3_1440_vn", "fr_fut_diverge_5", "x_fr_fut_diverge_5", "mtf_macro1d_x_rev4h")
    extra_core = [i for i in range(X5.shape[1], len(cols)) if any(cols[i].startswith(k) for k in extra_core_kw)]
    return X_out, meta, lin_idx, sorted(set(core_idx + extra_core))


def build_v6_spoof_free_gbdt_features(
    sym: str,
    df_own: pd.DataFrame,
    df_oth: pd.DataFrame,
    df_fund: pd.DataFrame | None = None,
    df_mp: pd.DataFrame | None = None,
    df_ext: pd.DataFrame | None = None,
    df_s1: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    V6 Representation B (198 Spoof-Free Bell-Depth + MPB Flow-Reaction + Multi-Timeframe Macro & Symmetric Regime features).
    """
    G5 = build_v5_spoof_free_gbdt_features(sym, df_own, df_oth, df_fund, df_mp, df_ext, df_s1)
    signed_df, unsigned_df = build_mpb_mtf_macro_features(df_own, df_oth)
    return pd.concat([G5, signed_df, unsigned_df], axis=1)
