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
