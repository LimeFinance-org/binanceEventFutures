"""
High-performance vectorized backtest & Pareto-frontier evaluator for Event Contracts.
"""

import numpy as np
import pandas as pd

from config import BREAKEVEN_WIN_RATE, HORIZON_MINUTES, PAYOUT_RATIO, STAKE_PER_TRADE


def simulate_trades_vectorized(
    probs: np.ndarray,
    entry_price: np.ndarray,
    settle_price: np.ndarray,
    valid_px: np.ndarray,
    threshold: float,
    cooldown: int = 0,
    extra_mask: np.ndarray | None = None,
) -> dict:
    """
    Evaluate binary event-contract predictions at confidence >= threshold.
    Ties (settle_price == entry_price) count as LOSS (strict Binance Event Contract rule).
    """
    conf = np.maximum(probs, 1.0 - probs)
    mask = valid_px & np.isfinite(probs) & (conf >= threshold)
    if extra_mask is not None:
        mask = mask & extra_mask

    idx = np.flatnonzero(mask)
    if cooldown > 0 and len(idx) > 1:
        kept = [idx[0]]
        last = idx[0]
        for k in idx[1:]:
            if k - last >= cooldown:
                kept.append(k)
                last = k
        idx = np.array(kept, dtype=np.int64)

    n = len(idx)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "pnl": 0.0, "roi_pct": 0.0, "long_trades": 0, "long_wr": 0.0,
            "short_trades": 0, "short_wr": 0.0, "indices": idx, "is_win": np.array([], dtype=bool),
        }

    is_long = probs[idx] >= 0.5
    diff = settle_price[idx] - entry_price[idx]
    is_win = np.where(is_long, diff > 0.0, diff < 0.0)

    wins = int(np.sum(is_win))
    losses = n - wins
    wr = wins / n
    win_profit = STAKE_PER_TRADE * PAYOUT_RATIO
    pnl = wins * win_profit - losses * STAKE_PER_TRADE
    roi_pct = pnl / (n * STAKE_PER_TRADE) * 100.0

    l_n = int(np.sum(is_long))
    s_n = n - l_n
    l_wr = float(np.mean(is_win[is_long])) if l_n > 0 else 0.0
    s_wr = float(np.mean(is_win[~is_long])) if s_n > 0 else 0.0

    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate": wr,
        "pnl": pnl,
        "roi_pct": roi_pct,
        "long_trades": l_n,
        "long_wr": l_wr,
        "short_trades": s_n,
        "short_wr": s_wr,
        "indices": idx,
        "is_win": is_win,
    }


def evaluate_combined_portfolio(
    symbol_results: dict[str, dict],
    n_days: float,
    thresholds: list[float] | None = None,
    cooldown: int = 0,
) -> pd.DataFrame:
    """
    Sweep confidence thresholds across combined BTC + ETH portfolio.
    symbol_results[sym] = {
        'probs': np.ndarray, 'entry_price': np.ndarray, 'settle_price': np.ndarray,
        'valid_px': np.ndarray, 'timestamps': pd.DatetimeIndex, 'extra_mask': optional
    }
    """
    if thresholds is None:
        thresholds = [
            0.50, 0.52, 0.54, 0.5556, 0.57, 0.58, 0.60, 0.62, 0.64,
            0.65, 0.66, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80,
        ]
    rows = []
    for th in thresholds:
        tot_t = tot_w = 0
        tot_pnl = 0.0
        per_sym = {}
        for sym, d in symbol_results.items():
            res = simulate_trades_vectorized(
                d["probs"], d["entry_price"], d["settle_price"], d["valid_px"],
                threshold=th, cooldown=cooldown, extra_mask=d.get("extra_mask"),
            )
            tot_t += res["trades"]
            tot_w += res["wins"]
            tot_pnl += res["pnl"]
            per_sym[sym] = res
        wr = (tot_w / tot_t * 100.0) if tot_t > 0 else 0.0
        orders_per_day = tot_t / max(n_days, 1e-6)
        roi = (tot_pnl / (tot_t * STAKE_PER_TRADE) * 100.0) if tot_t > 0 else 0.0
        row = {
            "threshold": th,
            "trades": tot_t,
            "orders_per_day": round(orders_per_day, 2),
            "wins": tot_w,
            "losses": tot_t - tot_w,
            "win_rate_pct": round(wr, 2),
            "edge_vs_be_pct": round(wr - BREAKEVEN_WIN_RATE * 100.0, 2) if tot_t > 0 else 0.0,
            "pnl": round(tot_pnl, 1),
            "roi_pct": round(roi, 2),
        }
        for sym, res in per_sym.items():
            row[f"{sym}_trades"] = res["trades"]
            row[f"{sym}_wr"] = round(res["win_rate"] * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_by_daily_volume(
    symbol_results: dict[str, dict],
    n_days: float,
    target_daily_volumes: list[int] = (10, 25, 50, 100, 150, 200, 300, 500),
    cooldown: int = 0,
) -> pd.DataFrame:
    """
    Evaluate exact accuracy at fixed daily order volumes (top-K most confident signals
    across BTC + ETH combined, or using a threshold calibrated to yield ~K orders/day).
    """
    # Collect all valid candidate signals
    all_conf, all_win, all_sym, all_ts = [], [], [], []
    for sym, d in symbol_results.items():
        mask = d["valid_px"] & np.isfinite(d["probs"])
        if d.get("extra_mask") is not None:
            mask = mask & d["extra_mask"]
        idx = np.flatnonzero(mask)
        probs = d["probs"][idx]
        conf = np.maximum(probs, 1.0 - probs)
        is_long = probs >= 0.5
        diff = d["settle_price"][idx] - d["entry_price"][idx]
        is_win = np.where(is_long, diff > 0.0, diff < 0.0)
        all_conf.append(conf)
        all_win.append(is_win)
        all_sym.append(np.full(len(idx), sym))
        all_ts.append(d["timestamps"][idx])

    conf_all = np.concatenate(all_conf)
    win_all = np.concatenate(all_win)
    order = np.argsort(-conf_all)
    conf_sorted = conf_all[order]
    win_sorted = win_all[order]

    rows = []
    for dv in target_daily_volumes:
        k = min(int(round(dv * n_days)), len(conf_sorted))
        if k == 0:
            continue
        th = float(conf_sorted[k - 1])
        if cooldown > 0:
            # Re-simulate with cooldown at threshold th
            tot_t = tot_w = 0
            tot_pnl = 0.0
            for sym, d in symbol_results.items():
                res = simulate_trades_vectorized(
                    d["probs"], d["entry_price"], d["settle_price"], d["valid_px"],
                    threshold=th, cooldown=cooldown, extra_mask=d.get("extra_mask"),
                )
                tot_t += res["trades"]
                tot_w += res["wins"]
                tot_pnl += res["pnl"]
        else:
            tot_t = k
            tot_w = int(np.sum(win_sorted[:k]))
            tot_pnl = tot_w * (STAKE_PER_TRADE * PAYOUT_RATIO) - (tot_t - tot_w) * STAKE_PER_TRADE
        wr = tot_w / tot_t * 100.0 if tot_t > 0 else 0.0
        roi = tot_pnl / (tot_t * STAKE_PER_TRADE) * 100.0 if tot_t > 0 else 0.0
        rows.append({
            "target_daily": dv,
            "actual_daily": round(tot_t / max(n_days, 1e-6), 2),
            "threshold": round(th, 4),
            "trades": tot_t,
            "wins": tot_w,
            "win_rate_pct": round(wr, 2),
            "pnl": round(tot_pnl, 1),
            "roi_pct": round(roi, 2),
        })
    return pd.DataFrame(rows)


def monthly_breakdown(
    symbol_results: dict[str, dict],
    threshold: float,
    cooldown: int = 0,
) -> pd.DataFrame:
    """Compute month-by-month performance breakdown on the combined portfolio."""
    records = []
    for sym, d in symbol_results.items():
        res = simulate_trades_vectorized(
            d["probs"], d["entry_price"], d["settle_price"], d["valid_px"],
            threshold=threshold, cooldown=cooldown, extra_mask=d.get("extra_mask"),
        )
        if res["trades"] == 0:
            continue
        ts = pd.DatetimeIndex(d["timestamps"][res["indices"]])
        df_t = pd.DataFrame({
            "month": ts.strftime("%Y-%m"),
            "date": ts.strftime("%Y-%m-%d"),
            "symbol": sym,
            "is_win": res["is_win"],
            "pnl": np.where(res["is_win"], STAKE_PER_TRADE * PAYOUT_RATIO, -STAKE_PER_TRADE),
        })
        records.append(df_t)
    if not records:
        return pd.DataFrame()
    all_df = pd.concat(records, ignore_index=True)
    agg = all_df.groupby("month").agg(
        days=("date", "nunique"),
        trades=("is_win", "count"),
        wins=("is_win", "sum"),
        pnl=("pnl", "sum"),
    ).reset_index()
    agg["orders_per_day"] = (agg["trades"] / agg["days"]).round(2)
    agg["win_rate_pct"] = (agg["wins"] / agg["trades"] * 100.0).round(2)
    agg["roi_pct"] = (agg["pnl"] / (agg["trades"] * STAKE_PER_TRADE) * 100.0).round(2)
    return agg


def evaluate_non_overlapping(
    symbol_results: dict[str, dict],
    n_days: float,
    horizon: int,
    payout: float,
    thresholds: list[float] = (0.58, 0.59, 0.60, 0.61, 0.62, 0.63, 0.64, 0.65),
) -> pd.DataFrame:
    """
    Strict non-overlapping evaluation (inspired by MpbEventBacktest.reportNonOverlapping):
    At most 1 active contract per symbol at any moment (next_entry >= entry + horizon).
    """
    win_profit = STAKE_PER_TRADE * payout
    rows = []
    for th in thresholds:
        tot_t = tot_w = 0
        for sym, d in symbol_results.items():
            res = simulate_trades_vectorized(
                d["probs"], d["entry_price"], d["settle_price"], d["valid_px"],
                threshold=th, cooldown=horizon, extra_mask=d.get("extra_mask"),
            )
            tot_t += res["trades"]
            tot_w += res["wins"]
        pnl = tot_w * win_profit - (tot_t - tot_w) * STAKE_PER_TRADE
        wr = (tot_w / tot_t * 100.0) if tot_t > 0 else 0.0
        roi = (pnl / (tot_t * STAKE_PER_TRADE) * 100.0) if tot_t > 0 else 0.0
        rows.append({
            "threshold": th,
            "trades": tot_t,
            "orders_per_day": round(tot_t / max(n_days, 1e-6), 2),
            "wins": tot_w,
            "win_rate_pct": round(wr, 2),
            "pnl": round(pnl, 1),
            "roi_pct": round(roi, 2),
        })
    return pd.DataFrame(rows)


def evaluate_adaptive_rolling(
    symbol_results: dict[str, dict],
    seed_confs: np.ndarray,
    n_days: float,
    payout: float,
    target_daily_list: tuple[int, ...] = (25, 50, 100),
    window_days: int = 7,
) -> pd.DataFrame:
    """
    Strictly causal trailing 7-day rolling quantile threshold evaluation (inspired by MpbEventBacktest.reportAdaptive).
    Updates the confidence threshold every 30 minutes using ONLY past 7 days of observed confidences (zero future peek!).
    """
    win_profit = STAKE_PER_TRADE * payout
    # Interleave BTC & ETH chronologically (same minute grid)
    syms = list(symbol_results.keys())
    n_min = len(symbol_results[syms[0]]["probs"])
    confs = np.column_stack([
        np.where(symbol_results[s]["valid_px"] & np.isfinite(symbol_results[s]["probs"]),
                 np.maximum(symbol_results[s]["probs"], 1.0 - symbol_results[s]["probs"]), np.nan)
        for s in syms
    ])
    wins = np.column_stack([
        np.where(symbol_results[s]["probs"] >= 0.5,
                 symbol_results[s]["settle_price"] > symbol_results[s]["entry_price"],
                 symbol_results[s]["settle_price"] < symbol_results[s]["entry_price"])
        for s in syms
    ])

    win_len = window_days * 1440 * len(syms)
    seed_clean = seed_confs[np.isfinite(seed_confs)]
    seed_tail = seed_clean[-win_len:] if len(seed_clean) > win_len else seed_clean

    rows = []
    for td in target_daily_list:
        desired = td * window_days
        # Maintain rolling ring buffer of confidences
        buf = np.empty(win_len + n_min * len(syms), dtype=np.float32)
        s_len = len(seed_tail)
        buf[:s_len] = seed_tail
        pos = s_len
        tot_t = tot_w = 0
        th = 1.0
        for m in range(n_min):
            if m % 30 == 0:
                start = max(0, pos - win_len)
                seg = buf[start:pos]
                seg = seg[np.isfinite(seg)]
                if len(seg) > 0:
                    q = max(0.0, 1.0 - desired / float(len(seg)))
                    th = float(np.quantile(seg, q))
            for j in range(len(syms)):
                c = confs[m, j]
                if np.isfinite(c):
                    if c >= th:
                        tot_t += 1
                        if wins[m, j]:
                            tot_w += 1
                    buf[pos] = c
                    pos += 1
        pnl = tot_w * win_profit - (tot_t - tot_w) * STAKE_PER_TRADE
        wr = (tot_w / tot_t * 100.0) if tot_t > 0 else 0.0
        roi = (pnl / (tot_t * STAKE_PER_TRADE) * 100.0) if tot_t > 0 else 0.0
        rows.append({
            "target_daily": td,
            "actual_daily": round(tot_t / max(n_days, 1e-6), 2),
            "trades": tot_t,
            "wins": tot_w,
            "win_rate_pct": round(wr, 2),
            "pnl": round(pnl, 1),
            "roi_pct": round(roi, 2),
        })
    return pd.DataFrame(rows)


def evaluate_adaptive_portfolio_rolling(
    results_list: list[dict],
    seed_confs: np.ndarray,
    target_daily_list: tuple[int, ...] = (10, 25, 50, 100),
    window_days: int = 7,
) -> pd.DataFrame:
    """
    Strictly causal trailing 7-day rolling quantile threshold across a multi-horizon portfolio
    (e.g., 10m + 30m BTC+ETH). Updates the threshold every 30 minutes using ONLY past 7 days of
    observed portfolio confidences (zero future peek!). Also reports 1/4 Fractional Kelly tiered sizing.
    """
    n_days = results_list[0]["n_days"]
    streams_conf, streams_win, streams_pay, streams_h = [], [], [], []
    for res in results_list:
        h = int(res["horizon"])
        pay = float(res["payout"])
        for sym in ("BTCUSDT", "ETHUSDT"):
            if sym not in res["sym_res"]:
                continue
            d = res["sym_res"][sym]
            p = d["probs"]
            c = np.where(d["valid_px"] & np.isfinite(p), np.maximum(p, 1.0 - p), np.nan)
            w = np.where(p >= 0.5, d["settle_price"] > d["entry_price"], d["settle_price"] < d["entry_price"])
            streams_conf.append(c)
            streams_win.append(w)
            streams_pay.append(pay)
            streams_h.append(h)

    confs = np.column_stack(streams_conf)
    wins = np.column_stack(streams_win)
    pays = np.array(streams_pay, dtype=np.float64)
    hs = np.array(streams_h, dtype=np.int32)
    n_min, n_streams = confs.shape

    win_len = window_days * 1440 * n_streams
    seed_clean = seed_confs[np.isfinite(seed_confs)]
    seed_tail = seed_clean[-win_len:] if len(seed_clean) > win_len else seed_clean

    rows = []
    for td in target_daily_list:
        desired = td * window_days
        buf = np.empty(win_len + n_min * n_streams, dtype=np.float32)
        s_len = len(seed_tail)
        buf[:s_len] = seed_tail
        pos = s_len
        tot_t = tot_w = n10 = 0
        flat_pnl = 0.0
        kelly_stake_sum = 0.0
        kelly_win_stake = 0.0
        kelly_pnl = 0.0
        th = 1.0

        for m in range(n_min):
            if m % 30 == 0:
                start = max(0, pos - win_len)
                seg = buf[start:pos]
                seg = seg[np.isfinite(seg)]
                if len(seg) > 0:
                    q = max(0.0, 1.0 - desired / float(len(seg)))
                    th = float(np.quantile(seg, q))
            for j in range(n_streams):
                c = confs[m, j]
                if np.isfinite(c):
                    if c >= th:
                        tot_t += 1
                        pay = pays[j]
                        if hs[j] == 10:
                            n10 += 1
                        # Causal 1/4 Fractional Kelly sizing normalized around 8% full-Kelly edge, clipped [0.5x, 3.0x]
                        f_star = max(0.0, c - (1.0 - c) / pay)
                        k_mult = float(np.clip(f_star / 0.08, 0.5, 3.0))
                        k_stake = STAKE_PER_TRADE * k_mult
                        kelly_stake_sum += k_stake
                        if wins[m, j]:
                            tot_w += 1
                            flat_pnl += STAKE_PER_TRADE * pay
                            kelly_win_stake += k_stake
                            kelly_pnl += k_stake * pay
                        else:
                            flat_pnl -= STAKE_PER_TRADE
                            kelly_pnl -= k_stake
                    buf[pos] = c
                    pos += 1

        wr = (tot_w / tot_t * 100.0) if tot_t > 0 else 0.0
        roi = (flat_pnl / (tot_t * STAKE_PER_TRADE) * 100.0) if tot_t > 0 else 0.0
        k_wr = (kelly_win_stake / kelly_stake_sum * 100.0) if kelly_stake_sum > 0 else 0.0
        k_roi = (kelly_pnl / kelly_stake_sum * 100.0) if kelly_stake_sum > 0 else 0.0
        rows.append({
            "target_daily": td,
            "actual_daily": round(tot_t / max(n_days, 1e-6), 2),
            "trades": tot_t,
            "wins": tot_w,
            "win_rate_pct": round(wr, 2),
            "pnl": round(flat_pnl, 1),
            "roi_pct": round(roi, 2),
            "share_10m_pct": round((n10 / tot_t * 100.0) if tot_t > 0 else 0.0, 1),
            "kelly_dollar_wr_pct": round(k_wr, 2),
            "kelly_roi_pct": round(k_roi, 2),
            "kelly_pnl": round(kelly_pnl, 1),
            "kelly_avg_stake": round(kelly_stake_sum / max(tot_t, 1), 2),
        })
    return pd.DataFrame(rows)


def evaluate_kelly_tiered_sizing(
    results_list: list[dict],
    target_daily_list: tuple[int, ...] = (10, 25, 50, 100),
) -> pd.DataFrame:
    """
    Evaluate Fixed-Threshold Portfolio with Causal 1/4 Fractional Kelly Tiered Sizing (`[0.5x, 3.0x]` base stake).
    Reports BOTH flat-stake accuracy/ROI AND dollar-weighted accuracy/ROI.
    """
    n_days = results_list[0]["n_days"]
    all_c, all_w, all_p = [], [], []
    for res in results_list:
        pay = float(res["payout"])
        for d in res["sym_res"].values():
            m = d["valid_px"] & np.isfinite(d["probs"])
            p = d["probs"][m]
            c = np.maximum(p, 1.0 - p)
            w = np.where(p >= 0.5, d["settle_price"][m] > d["entry_price"][m], d["settle_price"][m] < d["entry_price"][m])
            all_c.append(c)
            all_w.append(w)
            all_p.append(np.full(len(c), pay, dtype=np.float64))
    c_all = np.concatenate(all_c)
    w_all = np.concatenate(all_w)
    p_all = np.concatenate(all_p)
    order = np.argsort(-c_all)

    rows = []
    for dv in target_daily_list:
        k = min(int(round(dv * n_days)), len(order))
        if k == 0:
            continue
        idx = order[:k]
        ci, wi, pi = c_all[idx], w_all[idx], p_all[idx]
        f_star = np.maximum(0.0, ci - (1.0 - ci) / pi)
        stakes = STAKE_PER_TRADE * np.clip(f_star / 0.08, 0.5, 3.0)
        flat_pnl = float(np.sum(np.where(wi, STAKE_PER_TRADE * pi, -STAKE_PER_TRADE)))
        k_pnl = float(np.sum(np.where(wi, stakes * pi, -stakes)))
        tot_stake = float(np.sum(stakes))
        win_stake = float(np.sum(stakes[wi]))
        rows.append({
            "target_daily": dv,
            "trades": k,
            "flat_wr_pct": round(float(np.mean(wi)) * 100.0, 2),
            "flat_roi_pct": round(flat_pnl / (k * STAKE_PER_TRADE) * 100.0, 2),
            "flat_pnl": round(flat_pnl, 1),
            "kelly_dollar_wr_pct": round(win_stake / max(tot_stake, 1e-9) * 100.0, 2),
            "kelly_roi_pct": round(k_pnl / max(tot_stake, 1e-9) * 100.0, 2),
            "kelly_pnl": round(k_pnl, 1),
            "avg_stake": round(tot_stake / k, 2),
        })
    return pd.DataFrame(rows)
