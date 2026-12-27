"""
Fast Read-Only Comparison of ALL Versions on the Brand-New 16.80h Live Window
(2026-12-27 03:48:34 UTC .. 2026-12-27 20:36:24 UTC):
  Part 1: Exact Live Arena Scoreboard from synced champion_trades.csv & challenger_trades.csv
          (split by bot_v7 1m vs bot_1s 1s, +0s/+1s/+2s/UNB, AND live T.840s V2.3 sub-tiers:
           all >=8bp, >=10bp HiWR, |score|>=1.40 Ultra80!).
  Part 2: Exact Streaming Replay of ALL 1s versions side-by-side on the SAME 16.80h virgin 633-col
          recorded parquet files (V2.1 vs V2.2 vs V2.3-Core vs V2.3-HiWR vs V2.3-Ultra80)
          + combined full 28.7h virgin post-seal holdout (2026-12-26 15:43 .. 2026-12-27 20:36 UTC)!
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections import deque
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from feeds_1s import ALL_GAP_VENUES, DynamicV2AssetTracker, DynamicV22AssetTracker, DynamicV23AssetTracker
from vault_seal import SYNC_DIR, build_exact_settlement_lookup, load_1s_blind_vault_oneshot, simulate_1s_5slot

LIVE_START_TS = int(pd.Timestamp("2026-12-27 03:48:34+00:00").timestamp())


def summarize_csv_subset(name: str, df: pd.DataFrame):
    n = len(df)
    if n == 0:
        print(f"  {name:44s} | n= 0")
        return
    w0 = df["w0"].mean() * 100.0
    w1 = df["w1"].mean() * 100.0
    w2 = df["w2"].mean() * 100.0
    wu = 0.87 * w1 + 0.13 * w2
    pay = np.where(df["horizon_m"] == 10, 0.80, 0.85)
    p1 = float(np.sum(np.where(df["w1"] == 1, 5.0 * pay, -5.0)))
    p2 = float(np.sum(np.where(df["w2"] == 1, 5.0 * pay, -5.0)))
    pu = 0.87 * p1 + 0.13 * p2
    sl1 = df["slip1_bp"].mean()
    sl2 = df["slip2_bp"].mean()
    lp = (df["direction"] == "LONG").mean() * 100.0
    print(
        f"  {name:44s} | n={n:2d} (L{lp:4.1f}%) | +0s:{w0:5.1f}% +1s:{w1:5.1f}%({sl1:+4.2f}bp) +2s:{w2:5.1f}%({sl2:+4.2f}bp) "
        f"| UNB:{wu:5.2f}% | P1:{p1:+6.1f}U PU:{pu:+6.1f}U"
    )


def part1_live_arena():
    arena_dir = SYNC_DIR / "arena"
    ch_df = pd.read_csv(arena_dir / "champion_trades.csv")
    cl_df = pd.read_csv(arena_dir / "challenger_trades.csv")
    print("================ PART 1: EXACT LIVE TEST SERVER ARENA (16.80h REAL-TIME STREAM) ================", flush=True)
    summarize_csv_subset("Track A TOTAL (V8.1 + 1s V2.1 @ T.870s)", ch_df)
    summarize_csv_subset("  -> Track A 1m V8.1", ch_df[ch_df["engine"] == "bot_v7"])
    summarize_csv_subset("  -> Track A 1s V2.1 (.70/10bp T.870s)", ch_df[ch_df["engine"] == "bot_1s"])
    print("-" * 115)
    summarize_csv_subset("Track B TOTAL (V8.2 + 1s V2.3 @ T.840s)", cl_df)
    summarize_csv_subset("  -> Track B 1m V8.2 (10/30m)", cl_df[cl_df["engine"] == "bot_v7"])
    cl_1s = cl_df[cl_df["engine"] == "bot_1s"]
    summarize_csv_subset("  -> Track B 1s V2.3-Core (.85/8bp T.840s)", cl_1s)
    # Exact live T.840s sub-tiers (what if user ran HiWR 10bp or Ultra80 1.40 live!)
    s_lead = np.where(cl_1s["direction"] == "LONG", cl_1s["lead_bps"], -cl_1s["lead_bps"])
    summarize_csv_subset("     * Live V2.3 subset: lead >= 10bp", cl_1s[s_lead >= 10.0])
    summarize_csv_subset("     * Live V2.3 subset: |score| >= 1.20", cl_1s[cl_1s["score"].abs() >= 1.20])
    summarize_csv_subset("     * Live V2.3 subset: |score| >= 1.40", cl_1s[cl_1s["score"].abs() >= 1.40])


def run_once_tracker(df: pd.DataFrame, tracker_cls, tracker_kw: dict, use_liq_veto: bool) -> list[dict]:
    """Run tracker ONCE and keep all candidate ticks with |score|>=0.65 & s_lead>=7bp for instant tier slicing!"""
    tb = tracker_cls("btc", **tracker_kw)
    te = tracker_cls("eth", **tracker_kw)

    liq_cols = {
        a: {
            "b": [c for c in (f"{a}_liq_buy_qv1s", f"{a}_byb_liq_buy_qv1s", f"{a}_okx_liq_buy_qv1s") if c in df.columns],
            "s": [c for c in (f"{a}_liq_sell_qv1s", f"{a}_byb_liq_sell_qv1s", f"{a}_okx_liq_sell_qv1s") if c in df.columns],
        }
        for a in ("btc", "eth")
    }
    lb_win = {"btc": deque(maxlen=10), "eth": deque(maxlen=10)}
    ls_win = {"btc": deque(maxlen=10), "eth": deque(maxlen=10)}

    need_cols = {"ts_sec", "btc_idx", "eth_idx", "btc_prem", "eth_prem"}
    for a in ("btc", "eth"):
        for v in ALL_GAP_VENUES + ("cb_usd",):
            need_cols.add(f"{a}_{v}_mid")
        for c in liq_cols[a]["b"] + liq_cols[a]["s"]:
            need_cols.add(c)
    cols = [c for c in df.columns if c in need_cols]

    raw_sigs = []
    for row in df[cols].to_dict("records"):
        ts = int(row["ts_sec"])
        for a in ("btc", "eth"):
            lb = sum(float(row.get(c) or 0.0) for c in liq_cols[a]["b"] if np.isfinite(row.get(c, np.nan)))
            ls = sum(float(row.get(c) or 0.0) for c in liq_cols[a]["s"] if np.isfinite(row.get(c, np.nan)))
            lb_win[a].append(lb)
            ls_win[a].append(ls)
            row[f"{a}_liq_buy10_usd"] = float(sum(lb_win[a]))
            row[f"{a}_liq_sell10_usd"] = float(sum(ls_win[a]))

        ob = tb.step(row, te.last_lead_raw)
        oe = te.step(row, tb.last_lead_raw)
        for a, o in (("btc", ob), ("eth", oe)):
            if o is None or int(o.get("n_live", 0)) < 5:
                continue
            sc = float(o["score"])
            lbp = float(o["lead_bps"])
            sgn = 1.0 if sc >= 0.0 else -1.0
            if abs(sc) < 0.65 or (sgn * lbp) < 7.0:
                continue
            if use_liq_veto and bool(o.get("liq_vetoed", False)):
                continue
            raw_sigs.append({
                "ts_sec": ts, "asset": a, "direction": "LONG" if sc >= 0.0 else "SHORT",
                "horizon_m": 10, "score": sc, "lead_bps": lbp, "s_lead": sgn * lbp,
            })
    return raw_sigs


def part2_virgin_1s_replay():
    t0 = time.time()
    df_v, v_start, _ = load_1s_blind_vault_oneshot(warmup_sec=3600)
    v_end = int(df_v["ts_sec"].max())
    idx_map = build_exact_settlement_lookup(df_v)

    print(f"\n================ PART 2: EXACT STREAMING 1s REPLAY ACROSS ALL VERSIONS (100% VIRGIN DATA) ================", flush=True)
    print(f"  Window 1 (Brand-New Live 16.8h) : {pd.Timestamp(LIVE_START_TS, unit='s', tz='UTC')} .. {pd.Timestamp(v_end, unit='s', tz='UTC')} ({(v_end-LIVE_START_TS)/3600:.2f}h)")
    print(f"  Window 2 (Full Sealed Holdout)  : {pd.Timestamp(v_start, unit='s', tz='UTC')} .. {pd.Timestamp(v_end, unit='s', tz='UTC')} ({(v_end-v_start)/3600:.2f}h)", flush=True)

    # Only run 3 trackers ONCE each (V2.1, V2.2, V2.3) -> 3x faster!
    r21 = run_once_tracker(df_v, DynamicV2AssetTracker, {}, use_liq_veto=False)
    r22 = run_once_tracker(df_v, DynamicV22AssetTracker, dict(liq_veto_usd=50000.0), use_liq_veto=True)
    r23 = run_once_tracker(df_v, DynamicV23AssetTracker, dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, liq_veto_usd=50000.0), use_liq_veto=True)

    specs = [
        ("1s V2.1 (Prod .70/12bp c180)",       r21, 0.70, 12.0, 180),
        ("1s V2.1 (Arena .70/10bp c180)",      r21, 0.70, 10.0, 180),
        ("1s V2.2-C7 (Prev .85/8bp c120)",     r22, 0.85,  8.0, 120),
        ("1s V2.3-Core (New .85/8bp c120)",    r23, 0.85,  8.0, 120),
        ("1s V2.3-HiWR (New .85/10bp c120)",   r23, 0.85, 10.0, 120),
        ("1s V2.3-Ultra80 (New 1.40/8bp c120)",r23, 1.40,  8.0, 120),
    ]

    for wtag, ws_ts, we_ts in (
        (f"BRAND-NEW 16.8h ONLY ({(v_end-LIVE_START_TS)/3600:.2f}h)", LIVE_START_TS, v_end),
        (f"FULL POST-SEAL BLIND HOLDOUT ({(v_end-v_start)/3600:.2f}h)", v_start, v_end),
    ):
        print(f"\n--- [{wtag}] ---", flush=True)
        for name, raw, thr, ml, cd in specs:
            fs = [s for s in raw if abs(s["score"]) >= thr and s["s_lead"] >= ml]
            r = simulate_1s_5slot(fs, idx_map, eval_start_ts=ws_ts, eval_end_ts=we_ts, cooldown_sec=cd, n_blocks=0)
            print(
                f"  {name:38s} | n={r['n']:2d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) "
                f"| +0s:{r['wr0']:5.1f}% +1s:{r['wr1']:5.1f}%({r['slip1_bp']:+4.1f}bp) +2s:{r['wr2']:5.1f}% "
                f"| UNB:{r['wru']:5.2f}% ROI:{r['roiu']:+5.1f}% EV:{r['ev_day_u']:+6.1f}U/d",
                flush=True,
            )
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    part1_live_arena()
    part2_virgin_1s_replay()
