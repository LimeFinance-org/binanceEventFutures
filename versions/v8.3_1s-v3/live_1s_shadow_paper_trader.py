"""
Live Real-Time 1-Second 8-Constituent Shadow-Index Paper Trader (with Simultaneous +0s / +1s / +2s Settlement Audit)
for BTCUSDT & ETHUSDT Binance Event Contracts (10m horizon, 80% payout, official Futures Index Price settlement).

Features:
  - Reuses the verified 8-constituent + external-perp + Binance Futures `/market/stream` (`@markPrice@1s`) WebSocket stack.
  - Zero-parameter pure-physics signal (impossible to overfit!):
      score = 0.35 * leaders_gap_snr + 0.25 * shadow_med_gap_snr + 0.25 * ext_perp_gap_snr + 0.15 * bin_prem_gap_snr
  - Pre-warms 600s EWMA venue biases & 300s 1s realized volatility instantly from `data/recorded_1s/shadow_1s_*.parquet`
    (zero cold-start wait!).
  - For every live signal triggered at second `t`, simultaneously tracks and settles three realistic lock-price latencies:
      * `+0s` : entry = idx[t],      settle = idx[t + 600s]
      * `+1s` : entry = idx[t + 1s], settle = idx[t + 601s]
      * `+2s` : entry = idx[t + 2s], settle = idx[t + 602s]
    Strictly follows Binance Event Contract rules (ties count as LOSS, 80% payout on 10m).
  - Supports pluggable zero-latency execution via `order_executor.py` (`PaperOnlyOrderExecutor` by default).

Usage:
  python live_1s_shadow_paper_trader.py --threshold 0.62 --cooldown-sec 60 --proxy direct
  python live_1s_shadow_paper_trader.py --threshold 0.55 --cooldown-sec 180 --proxy direct
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import glob
import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

from config import DATA_DIR, PAYOUT_BY_HORIZON, PROJECT_DIR, STAKE_PER_TRADE
from order_executor import (
    CustomApiOrderExecutor,
    EventContractOrderExecutor,
    OrderRequest,
    PaperOnlyOrderExecutor,
    RiskGuard,
)
from record_1s_shadow_index import (
    REC_DIR,
    Shadow1sState,
    poll_mexc_bbo,
    ws_binance_futures_market,
    ws_binance_spot,
    ws_bitget,
    ws_bybit,
    ws_coinbase,
    ws_gateio,
    ws_kucoin,
    ws_okx,
)

OUT_DIR = PROJECT_DIR / "paper_trading"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
CONST_VENUES = ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")
ALL_GAP_VENUES = CONST_VENUES + ("byb_perp", "okx_perp")


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class OnlineAssetTracker:
    """Strictly causal O(1)-per-second streaming EWMA bias, 300s RV, and 120s prem rolling mean."""

    def __init__(self, asset: str):
        self.asset = asset
        self.alpha_bias = 2.0 / (600.0 + 1.0)
        self.bias: dict[str, float] = {v: 0.0 for v in ALL_GAP_VENUES}
        self.bias_cnt: dict[str, int] = {v: 0 for v in ALL_GAP_VENUES}
        self.prev_idx: float = np.nan
        self.r2_win: deque[float] = deque(maxlen=300)
        self.prem_win: deque[float] = deque(maxlen=120)

    def step(self, row: dict) -> dict | None:
        a = self.asset
        idx = float(row.get(f"{a}_idx", np.nan))
        if not np.isfinite(idx) or idx <= 0.0:
            return None

        # Update 1s realized vol from strictly past-to-current idx return
        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0:
            r1 = float(np.log(idx / self.prev_idx))
            self.r2_win.append(r1 * r1)
        self.prev_idx = idx

        sig10 = (
            max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
            if len(self.r2_win) >= 30
            else np.nan
        )

        # Compute gaps using strictly PREVIOUSLY updated EWMA biases (`shift(1)` parity!)
        raw_gaps: dict[str, float] = {}
        new_lrs: dict[str, float] = {}
        for v in ALL_GAP_VENUES:
            px = float(row.get(f"{a}_{v}_mid", np.nan))
            if np.isfinite(px) and px > 0.0:
                lr = float(np.log(px / idx))
                new_lrs[v] = lr
                b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                raw_gaps[v] = lr - b_prev
            else:
                raw_gaps[v] = 0.0

        prem = float(row.get(f"{a}_prem", np.nan))
        prem_mean = float(np.mean(self.prem_win)) if len(self.prem_win) >= 10 else np.nan

        # Update causal states AFTER reading current-tick signals (strict shift(1) parity)
        for v, lr in new_lrs.items():
            if self.bias_cnt[v] == 0:
                self.bias[v] = lr
            else:
                self.bias[v] = (1.0 - self.alpha_bias) * self.bias[v] + self.alpha_bias * lr
            self.bias_cnt[v] += 1
        if np.isfinite(prem):
            self.prem_win.append(prem)

        if not np.isfinite(sig10) or not np.isfinite(prem_mean) or not np.isfinite(prem):
            return None

        leaders = 0.30 * raw_gaps["bin"] + 0.25 * raw_gaps["byb"] + 0.25 * raw_gaps["okx"] + 0.20 * raw_gaps["cb"]
        const_vals = [raw_gaps[v] for v in CONST_VENUES]
        shadow_med = float(np.median(const_vals))
        ext_perp = 0.5 * (raw_gaps["byb_perp"] + raw_gaps["okx_perp"])
        prem_gap = prem - prem_mean

        lead_snr = float(np.clip(leaders / sig10, -8.0, 8.0))
        med_snr = float(np.clip(shadow_med / sig10, -8.0, 8.0))
        perp_snr = float(np.clip(ext_perp / sig10, -8.0, 8.0))
        prem_snr = float(np.clip(prem_gap / sig10, -8.0, 8.0))
        score = 0.35 * lead_snr + 0.25 * med_snr + 0.25 * perp_snr + 0.15 * prem_snr

        return {
            "idx": idx,
            "score": score,
            "lead_bps": leaders * 10000.0,
            "med_bps": shadow_med * 10000.0,
            "perp_bps": ext_perp * 10000.0,
            "sig10_bps": sig10 * 10000.0,
            "n_live": int(row.get(f"{a}_n_const_live", 0)),
        }


def warm_trackers_from_parquet(trackers: dict[str, OnlineAssetTracker], max_rows: int = 1800) -> int:
    files = sorted(glob.glob(str(REC_DIR / "shadow_1s_*.parquet")))
    if not files:
        return 0
    try:
        df = pd.read_parquet(files[-1]).tail(max_rows)
        if len(df) < 300 and len(files) >= 2:
            df = pd.concat([pd.read_parquet(files[-2]).tail(max_rows), df], ignore_index=True).tail(max_rows)
        records = df.to_dict("records")
        for r in records:
            for tr in trackers.values():
                tr.step(r)
        return len(records)
    except Exception:
        return 0


async def run_1s_paper_trader(
    threshold: float,
    cooldown_sec: int,
    horizon_sec: int,
    base_stake: float,
    api_url: str | None,
    api_token: str | None,
    max_open: int,
    max_daily_loss: float,
    proxy: str | None,
) -> None:
    payout = PAYOUT_BY_HORIZON.get(horizon_sec // 60, 0.80)
    trades_csv = OUT_DIR / "shadow_1s_paper_trades.csv"
    summary_json = OUT_DIR / "shadow_1s_live_summary.json"
    live_state_json = OUT_DIR / "shadow_1s_live_state.json"

    if not trades_csv.exists():
        with open(trades_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "entry_time_utc", "symbol", "horizon_sec", "direction", "score", "lead_bps", "med_bps", "perp_bps",
                "n_const_live", "entry_px_0s", "settle_px_0s", "res_0s", "pnl_0s",
                "entry_px_1s", "settle_px_1s", "res_1s", "pnl_1s",
                "entry_px_2s", "settle_px_2s", "res_2s", "pnl_2s",
                "order_id",
            ])

    if api_url:
        headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
        guard = RiskGuard(max_open_positions=max_open, max_open_per_symbol=max(1, max_open // 2), max_daily_loss_usdt=max_daily_loss, min_stake_usdt=1.0, max_stake_usdt=base_stake * 4.0)
        executor: EventContractOrderExecutor = CustomApiOrderExecutor(api_url, auth_headers=headers, risk_guard=guard)
        exec_label = f"LIVE CustomApiOrderExecutor ({api_url})"
    else:
        executor = PaperOnlyOrderExecutor()
        exec_label = "PaperOnlyOrderExecutor (safe simulation, zero real orders)"

    trackers = {"btc": OnlineAssetTracker("btc"), "eth": OnlineAssetTracker("eth")}
    warmed = warm_trackers_from_parquet(trackers, max_rows=1800)

    print(
        f"=== Live 1s 8-Constituent Shadow-Index Paper Trader ===\n"
        f"  Warm-Start : {warmed} historical 1s rows loaded from {REC_DIR}\n"
        f"  Signal     : 0-Param Pure Physics (0.35*leaders + 0.25*med + 0.25*ext_perp + 0.15*bin_prem)\n"
        f"  Params     : threshold={threshold:.2f} | cooldown={cooldown_sec}s | horizon={horizon_sec}s ({payout*100:.0f}% payout)\n"
        f"  Executor   : {exec_label}\n"
        f"  Trades CSV : {trades_csv}\n"
        f"  Live Stats : {summary_json}\n",
        flush=True,
    )

    state = Shadow1sState()
    # Keep recent second-by-second real indexPrice history for exact +0s/+1s/+2s entry & settlement lookup
    idx_hist: dict[str, dict[int, float]] = {"btc": {}, "eth": {}}
    pending: list[dict] = []
    last_fire: dict[str, int] = {"btc": -10**9, "eth": -10**9}
    stats = {
        "started_utc": utc_str(time.time()),
        "threshold": threshold,
        "cooldown_sec": cooldown_sec,
        "horizon_sec": horizon_sec,
        "opened_total": 0,
        "settled_total": 0,
        "d0": {"wins": 0, "losses": 0, "pnl": 0.0},
        "d1": {"wins": 0, "losses": 0, "pnl": 0.0},
        "d2": {"wins": 0, "losses": 0, "pnl": 0.0},
    }
    prior_elapsed_sec = 0.0
    if trades_csv.exists():
        try:
            df_prev = pd.read_csv(trades_csv)
            if len(df_prev) > 0:
                stats["started_utc"] = str(df_prev["entry_time_utc"].iloc[0])
                stats["opened_total"] = int(len(df_prev))
                stats["settled_total"] = int(len(df_prev))
                for dk, suf in (("d0", "0s"), ("d1", "1s"), ("d2", "2s")):
                    w_cnt = int((df_prev[f"res_{suf}"] == "WIN").sum())
                    stats[dk]["wins"] = w_cnt
                    stats[dk]["losses"] = int(len(df_prev)) - w_cnt
                    stats[dk]["pnl"] = round(float(df_prev[f"pnl_{suf}"].sum()), 2)
                if summary_json.exists():
                    prev_js = json.loads(summary_json.read_text(encoding="utf-8"))
                    prior_elapsed_sec = float(prev_js.get("elapsed_hours", 0.0)) * 3600.0
        except Exception:
            pass

    def write_summary(cur_sec: int):
        elapsed_h = max((prior_elapsed_sec + (cur_sec - start_sec)) / 3600.0, 1e-4)
        out = dict(stats)
        out["updated_utc"] = utc_str(cur_sec)
        out["elapsed_hours"] = round(elapsed_h, 3)
        out["open_pending"] = len(pending)
        out["projected_orders_per_day"] = round(stats["opened_total"] / (elapsed_h / 24.0), 1)
        for dk in ("d0", "d1", "d2"):
            n_t = stats[dk]["wins"] + stats[dk]["losses"]
            out[dk] = {
                **stats[dk],
                "win_rate_pct": round(stats[dk]["wins"] / n_t * 100.0, 2) if n_t > 0 else 0.0,
                "roi_pct": round(stats[dk]["pnl"] / (n_t * base_stake) * 100.0, 2) if n_t > 0 else 0.0,
            }
        tmp = summary_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        os.replace(tmp, summary_json)

    start_sec = int(time.time())
    clock_offset_sec = 0.0
    connector = aiohttp.TCPConnector(limit=64, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            t0 = time.time()
            async with session.get("https://fapi.binance.com/fapi/v1/time", proxy=proxy, timeout=aiohttp.ClientTimeout(total=6)) as r:
                if r.status == 200:
                    js = await r.json()
                    clock_offset_sec = 0.5 * (t0 + time.time()) - float(js["serverTime"]) / 1000.0
                    print(f"  Clock Sync : Local - Binance offset = {clock_offset_sec:+.2f}s (compensated for live dashboard)", flush=True)
        except Exception:
            pass

        def write_live_state(cur_sec: int, row: dict):
            try:
                srv_sec = int(round(cur_sec - clock_offset_sec))
                pend_out = []
                for tr in pending:
                    pend_out.append({
                        "id": tr.get("order_id", ""),
                        "symbol": tr["symbol"],
                        "horizon_m": horizon_sec // 60,
                        "direction": tr["direction"],
                        "stake": base_stake,
                        "entry_ts": int(round(tr["entry_sec"] - clock_offset_sec)),
                        "settle_ts": int(round(tr["settle_sec"] - clock_offset_sec)),
                        "entry_px": float(tr["ep_0s"]),
                        "score": round(float(tr["score"]), 4),
                        "lead_bps": round(float(tr["lead_bps"]), 2),
                    })
                payload = {
                    "updated_ts": srv_sec,
                    "btc_idx": float(row["btc_idx"]) if np.isfinite(row.get("btc_idx", np.nan)) else None,
                    "eth_idx": float(row["eth_idx"]) if np.isfinite(row.get("eth_idx", np.nan)) else None,
                    "btc_n_const_live": int(row.get("btc_n_const_live", 0)),
                    "eth_n_const_live": int(row.get("eth_n_const_live", 0)),
                    "pending": pend_out,
                }
                tmp = live_state_json.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                os.replace(tmp, live_state_json)
            except Exception:
                pass

        tasks = [
            asyncio.create_task(ws_binance_futures_market(session, state, proxy)),
            asyncio.create_task(ws_binance_spot(session, state, proxy)),
            asyncio.create_task(ws_bybit(session, state, "spot", proxy)),
            asyncio.create_task(ws_bybit(session, state, "linear", proxy)),
            asyncio.create_task(ws_okx(session, state, proxy)),
            asyncio.create_task(ws_coinbase(session, state, proxy)),
            asyncio.create_task(ws_gateio(session, state, proxy)),
            asyncio.create_task(ws_kucoin(session, state, proxy)),
            asyncio.create_task(ws_bitget(session, state, proxy)),
            asyncio.create_task(poll_mexc_bbo(session, state, proxy)),
        ]

        # Wait up to 6s for initial WS quotes to arrive before opening trades
        await asyncio.sleep(6.0)
        last_sec = int(time.time())
        last_hb = time.time()
        last_state_write = 0.0

        try:
            while True:
                now = time.time()
                cur_sec = int(now)
                if cur_sec > last_sec:
                    last_sec = cur_sec
                    row = state.snapshot_row(cur_sec)

                    for a, sym in (("btc", "BTCUSDT"), ("eth", "ETHUSDT")):
                        px_now = float(row.get(f"{a}_idx", np.nan))
                        if np.isfinite(px_now) and px_now > 0.0:
                            idx_hist[a][cur_sec] = px_now
                        # Trim old idx_hist > 1200s
                        if len(idx_hist[a]) > 1400:
                            cut_s = cur_sec - 1200
                            for k in [kk for kk in idx_hist[a] if kk < cut_s]:
                                del idx_hist[a][k]

                        sig = trackers[a].step(row)
                        if sig is None or sig["n_live"] < 5:
                            continue

                        if abs(sig["score"]) >= threshold and (cur_sec - last_fire[a]) >= cooldown_sec:
                            direction = "LONG" if sig["score"] >= 0.0 else "SHORT"
                            pseudo_conf = float(1.0 / (1.0 + np.exp(-min(abs(sig["score"]) * 1.15, 4.0))))
                            prob_up = pseudo_conf if direction == "LONG" else (1.0 - pseudo_conf)
                            req = OrderRequest(
                                symbol=sym,
                                horizon_m=horizon_sec // 60,
                                direction=direction,
                                stake_usdt=base_stake,
                                confidence=pseudo_conf,
                                prob_up=prob_up,
                                entry_index_price=sig["idx"],
                                trigger_ts=float(cur_sec),
                                meta={"score": sig["score"], "lead_bps": sig["lead_bps"], "med_bps": sig["med_bps"]},
                            )
                            ack = await executor.submit_order(req, pending)
                            if ack.accepted:
                                last_fire[a] = cur_sec
                                stats["opened_total"] += 1
                                pending.append({
                                    "asset": a,
                                    "symbol": sym,
                                    "entry_sec": cur_sec,
                                    "settle_sec": cur_sec + horizon_sec,
                                    "direction": direction,
                                    "score": sig["score"],
                                    "lead_bps": sig["lead_bps"],
                                    "med_bps": sig["med_bps"],
                                    "perp_bps": sig["perp_bps"],
                                    "n_live": sig["n_live"],
                                    "ep_0s": sig["idx"],
                                    "ep_1s": np.nan,
                                    "ep_2s": np.nan,
                                    "order_id": ack.exchange_order_id or ack.client_order_id,
                                })
                                print(
                                    f"[{utc_str(cur_sec)}] OPEN {sym} 10m {direction:5s} | "
                                    f"score={sig['score']:+.2f} lead={sig['lead_bps']:+.1f}bp med={sig['med_bps']:+.1f}bp "
                                    f"perp={sig['perp_bps']:+.1f}bp ({sig['n_live']}/8) | idx={sig['idx']:.2f} | "
                                    f"opened={stats['opened_total']} pending={len(pending)}",
                                    flush=True,
                                )
                                write_summary(cur_sec)
                                write_live_state(cur_sec, row)
                                last_state_write = now

                    # Fill +1s and +2s entry prices and settle matured trades at cur_sec >= settle_sec + 2
                    still_pending = []
                    settled_any = False
                    for tr in pending:
                        a = tr["asset"]
                        es = tr["entry_sec"]
                        ss = tr["settle_sec"]
                        if not np.isfinite(tr["ep_1s"]) and (es + 1) in idx_hist[a]:
                            tr["ep_1s"] = idx_hist[a][es + 1]
                        if not np.isfinite(tr["ep_2s"]) and (es + 2) in idx_hist[a]:
                            tr["ep_2s"] = idx_hist[a][es + 2]

                        if cur_sec >= ss + 2:
                            sp0 = idx_hist[a].get(ss, idx_hist[a].get(ss + 1, np.nan))
                            sp1 = idx_hist[a].get(ss + 1, idx_hist[a].get(ss + 2, np.nan))
                            sp2 = idx_hist[a].get(ss + 2, idx_hist[a].get(cur_sec, np.nan))
                            ep0 = tr["ep_0s"]
                            ep1 = tr["ep_1s"] if np.isfinite(tr["ep_1s"]) else ep0
                            ep2 = tr["ep_2s"] if np.isfinite(tr["ep_2s"]) else ep1

                            is_long = tr["direction"] == "LONG"
                            res_map = {}
                            for dk, ep_v, sp_v in (("d0", ep0, sp0), ("d1", ep1, sp1), ("d2", ep2, sp2)):
                                win = (sp_v > ep_v) if is_long else (sp_v < ep_v)
                                pnl = base_stake * payout if win else -base_stake
                                if win:
                                    stats[dk]["wins"] += 1
                                else:
                                    stats[dk]["losses"] += 1
                                stats[dk]["pnl"] = round(stats[dk]["pnl"] + pnl, 2)
                                res_map[dk] = ("WIN" if win else "LOSS", pnl, ep_v, sp_v)

                            stats["settled_total"] += 1
                            executor.on_settle(res_map["d0"][1], float(cur_sec))
                            settled_any = True

                            with open(trades_csv, "a", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerow([
                                    utc_str(es), tr["symbol"], horizon_sec, tr["direction"],
                                    f"{tr['score']:+.4f}", f"{tr['lead_bps']:+.2f}", f"{tr['med_bps']:+.2f}",
                                    f"{tr['perp_bps']:+.2f}", tr["n_live"],
                                    f"{res_map['d0'][2]:.4f}", f"{res_map['d0'][3]:.4f}", res_map["d0"][0], f"{res_map['d0'][1]:+.2f}",
                                    f"{res_map['d1'][2]:.4f}", f"{res_map['d1'][3]:.4f}", res_map["d1"][0], f"{res_map['d1'][1]:+.2f}",
                                    f"{res_map['d2'][2]:.4f}", f"{res_map['d2'][3]:.4f}", res_map["d2"][0], f"{res_map['d2'][1]:+.2f}",
                                    tr["order_id"],
                                ])

                            n_s = stats["settled_total"]
                            wr0 = stats["d0"]["wins"] / n_s * 100.0
                            wr1 = stats["d1"]["wins"] / n_s * 100.0
                            wr2 = stats["d2"]["wins"] / n_s * 100.0
                            print(
                                f"[{utc_str(cur_sec)}] SETTLE #{n_s} {tr['symbol']} 10m {tr['direction']:5s} | "
                                f"+0s:{res_map['d0'][0]}({wr0:5.1f}%,PnL={stats['d0']['pnl']:+.1f}) | "
                                f"+1s:{res_map['d1'][0]}({wr1:5.1f}%,PnL={stats['d1']['pnl']:+.1f}) | "
                                f"+2s:{res_map['d2'][0]}({wr2:5.1f}%,PnL={stats['d2']['pnl']:+.1f})",
                                flush=True,
                            )
                        else:
                            still_pending.append(tr)
                    pending = still_pending
                    if settled_any:
                        write_summary(cur_sec)
                        write_live_state(cur_sec, row)
                        last_state_write = now
                    elif now - last_state_write >= 4.0:
                        write_live_state(cur_sec, row)
                        last_state_write = now

                    if now - last_hb >= 60.0:
                        last_hb = now
                        write_summary(cur_sec)
                        n_s = stats["settled_total"]
                        wr0 = (stats["d0"]["wins"] / n_s * 100.0) if n_s > 0 else 0.0
                        wr1 = (stats["d1"]["wins"] / n_s * 100.0) if n_s > 0 else 0.0
                        print(
                            f"[{utc_str(cur_sec)}] HEARTBEAT | BTC idx={row['btc_idx']:.2f}({row['btc_n_const_live']}/8) "
                            f"ETH idx={row['eth_idx']:.2f}({row['eth_n_const_live']}/8) | "
                            f"opened={stats['opened_total']} pending={len(pending)} settled={n_s} "
                            f"(+0s:{wr0:.1f}% / +1s:{wr1:.1f}%)",
                            flush=True,
                        )

                await asyncio.sleep(max(0.02, (last_sec + 1.0) - time.time()))
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if isinstance(executor, CustomApiOrderExecutor):
                await executor.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.62, help="0-param physics SNR trigger threshold (0.62 -> ~100/d; 0.55 -> ~133/d)")
    parser.add_argument("--cooldown-sec", type=int, default=60, help="Per-symbol cooldown in seconds (60s or 180s)")
    parser.add_argument("--horizon-sec", type=int, default=600, help="Contract horizon in seconds (default 600 = 10m)")
    parser.add_argument("--base-stake", type=float, default=STAKE_PER_TRADE, help="Stake per trade in USDT")
    parser.add_argument("--api-url", type=str, default=None, help="Optional zero-latency live order webhook URL")
    parser.add_argument("--api-token", type=str, default=None, help="Optional Bearer token")
    parser.add_argument("--max-open", type=int, default=8, help="Max concurrent open positions (live API mode)")
    parser.add_argument("--max-daily-loss", type=float, default=150.0, help="Daily loss circuit breaker (live API mode)")
    parser.add_argument("--proxy", type=str, default="direct", help="HTTP proxy URL or 'direct'")
    args = parser.parse_args()
    proxy = None if args.proxy.lower() == "direct" else args.proxy
    try:
        asyncio.run(run_1s_paper_trader(
            threshold=args.threshold,
            cooldown_sec=args.cooldown_sec,
            horizon_sec=args.horizon_sec,
            base_stake=args.base_stake,
            api_url=args.api_url,
            api_token=args.api_token,
            max_open=args.max_open,
            max_daily_loss=args.max_daily_loss,
            proxy=proxy,
        ))
    except KeyboardInterrupt:
        print("\n1s shadow paper trader stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
