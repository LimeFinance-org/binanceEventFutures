"""
STEP 6: ONE-SHOT SEALED EXTENDED HOLDOUT VERIFICATION FOR LOCKED 1s V2.3 (C2)!

STRICT ANTI-SNOOPING & PRODUCTION STREAMING PARITY:
  - Runs the EXACT streaming production classes row-by-row (`DynamicV2AssetTracker`,
    `DynamicV22AssetTracker`, `DynamicV23AssetTracker`) with 1h causal warmup BEFORE
    `vault_1s_start_ts = 1798299812`.
  - Evaluates ONLY trades with `ts_sec >= 1798299812` under exact 1:1 Binance 5-slot FIFO,
    cooldown, 10m 80% payout, tie=LOSS, and unbiased lock-in yardstick `87% WR(+1s) + 13% WR(+2s)`.
  - Reports THREE non-overlapping / nested blind windows:
      (A) Full Extended Holdout (`ts_sec >= 1798299812` through latest synced Test Server hour)
      (B) Original V8.2 Blind Vault (`1798299812 .. 1798336130`, 10.088h)
      (C) Brand-New 100% Virgin Post-V8.2 Hours (`ts_sec > 1798336130`)
  - Also prints exact trade-by-trade diffs between V2.2-C7 and V2.3-Core so every single
    added/removed trade is 100% auditable!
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

from feeds_1s import ALL_GAP_VENUES, DynamicV2AssetTracker, DynamicV22AssetTracker
from step4_5_frontier_and_gates import DynamicV23AssetTracker
from vault_seal import build_exact_settlement_lookup, load_1s_blind_vault_oneshot, simulate_1s_5slot

ORIG_VAULT_END_TS = 1798336130  # Exact end of original 10.088h V8.2 blind vault!


def run_streaming_tracker(
    df: pd.DataFrame,
    tracker_cls,
    tracker_kw: dict,
    *,
    score_thr: float,
    min_lead_bps: float,
    use_liq_veto: bool,
) -> list[dict]:
    """Run exact production streaming tracker row-by-row (100% identical to live arena_runner.py!)."""
    tb = tracker_cls("btc", **tracker_kw)
    te = tracker_cls("eth", **tracker_kw)

    # Causal rolling 10s cross-exchange liquidation sums (Binance USDT + Bybit Linear + OKX Swap)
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
    sub = df[cols]

    sigs = []
    for row in sub.to_dict("records"):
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
            if abs(sc) < score_thr:
                continue
            if (sgn * lbp) < min_lead_bps:
                continue
            if use_liq_veto and bool(o.get("liq_vetoed", False)):
                continue
            sigs.append({
                "ts_sec": ts,
                "asset": a,
                "direction": "LONG" if sc >= 0.0 else "SHORT",
                "horizon_m": 10,
                "score": sc,
                "lead_bps": lbp,
                "vol_exp": float(o.get("vol_exp", 1.0)),
            })
    sigs.sort(key=lambda x: (x["ts_sec"], -abs(x["score"])))
    return sigs


def fmt_res(tag: str, r: dict, base: dict | None = None) -> str:
    extra = ""
    if base is not None:
        extra = f" | dWRu={r['wru']-base['wru']:+5.2f}% dEV={r['ev_day_u']-base['ev_day_u']:+5.1f}"
    return (
        f"  {tag:40s} | n={r['n']:2d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) "
        f"| +0s:{r['wr0']:5.1f}% +1s:{r['wr1']:5.1f}%({r['slip1_bp']:+4.1f}bp) +2s:{r['wr2']:5.1f}% "
        f"| UNB:{r['wru']:5.2f}% ROI:{r['roiu']:+5.1f}% EV:{r['ev_day_u']:+6.1f}U/d{extra}"
    )


def main():
    t0 = time.time()
    df_v, v_start, mf = load_1s_blind_vault_oneshot(warmup_sec=3600)
    v_end = int(df_v["ts_sec"].max())
    idx_map = build_exact_settlement_lookup(df_v)

    total_h = (v_end - v_start) / 3600.0
    virgin_h = max(0.0, (v_end - ORIG_VAULT_END_TS) / 3600.0)
    print("============================================================================================")
    print("STEP 6: ONE-SHOT SEALED EXTENDED HOLDOUT AUDIT (EXACT STREAMING PRODUCTION TRACKERS)")
    print(f"  Full Extended Holdout : {pd.Timestamp(v_start, unit='s', tz='UTC')} .. {pd.Timestamp(v_end, unit='s', tz='UTC')} ({total_h:.2f}h)")
    print(f"  Orig V8.2 Vault Slice : {pd.Timestamp(v_start, unit='s', tz='UTC')} .. {pd.Timestamp(ORIG_VAULT_END_TS, unit='s', tz='UTC')} ({(ORIG_VAULT_END_TS-v_start)/3600.0:.2f}h)")
    print(f"  Brand-New Virgin Slice: {pd.Timestamp(ORIG_VAULT_END_TS+1, unit='s', tz='UTC')} .. {pd.Timestamp(v_end, unit='s', tz='UTC')} ({virgin_h:.2f}h)")
    print("============================================================================================", flush=True)

    models = [
        ("1s V2.1 (Prod Baseline .70/12 c180)",       DynamicV2AssetTracker,  {},                                                                       0.70, 12.0, False, 180),
        ("1s V2.2-C7 (Arena TrackB .85/8 c120)",     DynamicV22AssetTracker, dict(w_lead=0.12, w_med=0.20, w_perp=0.50, w_prem=0.14, w_oth=0.04, c_chase10=0.12, liq_veto_usd=50000.0), 0.85, 8.0, True, 120),
        ("1s V2.3-Core (C2 .85/8 c120) [PRIMARY]",   DynamicV23AssetTracker, dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, liq_veto_usd=50000.0), 0.85, 8.0, True, 120),
        ("1s V2.3-HiWR (C2 .85/10bp c120) [SNIPER]", DynamicV23AssetTracker, dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, liq_veto_usd=50000.0), 0.85, 10.0, True, 120),
        ("1s V2.3-Ultra80 (C2 1.40/8 c120) [80%+]",  DynamicV23AssetTracker, dict(w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, liq_veto_usd=50000.0), 1.40, 8.0, True, 120),
    ]

    sigs_by_name = {}
    for name, cls, kw, thr, ml, uliq, cd in models:
        sigs_by_name[name] = (run_streaming_tracker(df_v, cls, kw, score_thr=thr, min_lead_bps=ml, use_liq_veto=uliq), cd)

    windows = [
        ("A_FULL_EXTENDED_HOLDOUT", v_start, v_end),
        ("B_ORIG_V82_VAULT_10H", v_start, ORIG_VAULT_END_TS),
        ("C_BRAND_NEW_VIRGIN_HOURS", ORIG_VAULT_END_TS + 1, v_end),
    ]

    out_json = {"meta": {"v_start": v_start, "v_end": v_end, "total_h": round(total_h, 3), "virgin_h": round(virgin_h, 3)}, "windows": {}}
    for wname, ws_ts, we_ts in windows:
        print(f"\n--- [{wname}] ({(we_ts-ws_ts)/3600.0:.2f}h) ---", flush=True)
        res_w = {}
        r_v22 = None
        for name, _, _, _, _, _, _ in models:
            sigs, cd = sigs_by_name[name]
            r = simulate_1s_5slot(sigs, idx_map, eval_start_ts=ws_ts, eval_end_ts=we_ts, cooldown_sec=cd, n_blocks=0)
            if "V2.2-C7" in name:
                r_v22 = r
            res_w[name] = r
        for name, _, _, _, _, _, _ in models:
            r = res_w[name]
            print(fmt_res(name, r, None if "V2.2-C7" in name else r_v22), flush=True)
        out_json["windows"][wname] = {
            k: {m: v[m] for m in ("n", "per_day", "long_pct", "wr0", "wr1", "wr2", "wru", "roi1", "roiu", "ev_day_u", "slip1_bp", "slip2_bp")}
            for k, v in res_w.items()
        }

        if wname == "A_FULL_EXTENDED_HOLDOUT":
            # Exact trade-by-trade comparison between V2.2-C7 and V2.3-Core
            t22 = {(x["ts_sec"], x["asset"]): x for x in res_w["1s V2.2-C7 (Arena TrackB .85/8 c120)"]["trades"]}
            t23 = {(x["ts_sec"], x["asset"]): x for x in res_w["1s V2.3-Core (C2 .85/8 c120) [PRIMARY]"]["trades"]}
            print("\n  --- Trade-by-Trade Audit (Full Extended Holdout: V2.2-C7 vs V2.3-Core) ---")
            only22 = [v for k, v in sorted(t22.items()) if k not in t23]
            only23 = [v for k, v in sorted(t23.items()) if k not in t22]
            both = [k for k in sorted(t22.keys()) if k in t23]
            print(f"    Shared exact trades: {len(both)} | Dropped by V2.3: {len(only22)} (UNB WR={(np.mean([x['wu'] for x in only22])*100 if only22 else 0):.1f}%) | Added by V2.3: {len(only23)} (UNB WR={(np.mean([x['wu'] for x in only23])*100 if only23 else 0):.1f}%)")
            for tag_l, lst in (("DROPPED by V2.3", only22), ("ADDED   by V2.3", only23)):
                for x in lst:
                    print(f"      [{tag_l}] {pd.Timestamp(x['ts_sec'], unit='s', tz='UTC')} {x['asset'].upper()} {x['direction']:5s} sc={x['score']:+.2f} lead={x['lead_bps']:+5.1f}bp | +1s:{x['w1']} +2s:{x['w2']} slip1={x['slip1_bp']:+4.1f}bp")

    out_path = PROJ_DIR / "research_v83" / "holdout_v23_results.json"
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved holdout results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
