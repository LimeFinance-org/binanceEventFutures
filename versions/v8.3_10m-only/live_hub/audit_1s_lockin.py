#!/usr/bin/env python3
"""
Standalone Zero-Intrusion Read-Only Audit for Live `bot_1s` T.840s Sniper Lock-In & Slippage.

Strictly READ-ONLY (`sqlite3` URI `?mode=ro`): never writes to `hub.db`, never touches
`hub_trader.py`, credentials, or order execution paths.

Fixes BOTH subtle multi-account & boundary biases:
  1. Uses true request-send lag `lag_send = round(open_ts) - floor(send_ts)` for the `<75%` alert
     (never `min(p1_bp, p1_send)` which false-alarms when a `+1s` fill's HTTP response crosses `.000s`).
  2. Reports BOTH deduplicated unique-signal stats (using WORST-account `lag_send` & `rtt_ms` per cluster,
     NOT fastest-only `ORDER BY bp.ts ASC`!) AND full all-account placement stats so slow accounts
     (e.g., 300ms-1100ms tail RTT / `+2s` fills) are NEVER hidden.

Usage:
  /opt/lime_event_hub/venv/bin/python /opt/lime_event_hub/audit_1s_lockin.py
  /opt/lime_event_hub/venv/bin/python /opt/lime_event_hub/audit_1s_lockin.py --all
  /opt/lime_event_hub/venv/bin/python /opt/lime_event_hub/audit_1s_lockin.py --since "2026-12-28T08:00:00+08:00" --verbose
"""

from __future__ import annotations

import argparse
import math
import re
import sqlite3
import statistics
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("/opt/lime_event_hub/data/hub.db")
DEFAULT_SINCE_ISO = "2026-12-28T08:00:00+08:00"  # Monday 08:00 UTC+8 (00:00 UTC) market open
UTC8 = timezone(timedelta(hours=8))
FRAC_RE = re.compile(r"frac=\.(\d{3})")
TRIG_RE = re.compile(r"trig=([^\s]+)")


def parse_since(since_str: str | None, since_ts: float | None, use_all: bool) -> tuple[float, str]:
    if use_all:
        return 0.0, "ALL HISTORY (since epoch 0)"
    if since_ts is not None:
        dt = datetime.fromtimestamp(since_ts, tz=UTC8)
        return float(since_ts), f"{dt.strftime('%Y-%m-%d %H:%M:%S')} UTC+8 (ts={since_ts:.0f})"
    iso = since_str or DEFAULT_SINCE_ISO
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC8)
    ts = dt.timestamp()
    return ts, f"{dt.astimezone(UTC8).strftime('%Y-%m-%d %H:%M:%S')} UTC+8 (UTC {dt.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')})"


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    if len(sv) == 1:
        return sv[0]
    k = (len(sv) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sv[int(k)]
    return sv[f] * (c - k) + sv[c] * (k - f)


def bucket_lag(lag_s: int) -> str:
    if lag_s <= 0:
        return "+0s"
    if lag_s == 1:
        return "+1s"
    if lag_s == 2:
        return "+2s"
    return ">=+3s"


def load_bot1s_rows(db_path: Path, since_ts: float) -> list[dict[str, Any]]:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(
            """
            SELECT bp.id, bp.account_id, bp.ts, bp.symbol, bp.direction, bp.horizon_m,
                   bp.order_amount, bp.score, bp.lead_bps, bp.idx_price, bp.rtt_ms,
                   bp.message, bp.matched_order_id,
                   ro.open_ts, ro.expire_ts, ro.open_price, ro.close_price,
                   ro.result, ro.status, ro.pnl
            FROM bot_placements bp
            JOIN real_orders ro
              ON ro.account_id = bp.account_id
             AND ro.order_id = bp.matched_order_id
            WHERE bp.engine = 'bot_1s'
              AND bp.success = 1
              AND bp.ts >= ?
              AND ro.open_ts IS NOT NULL
              AND ro.open_price IS NOT NULL
            ORDER BY (bp.ts - COALESCE(bp.rtt_ms, 0.0) / 1000.0) ASC, bp.id ASC
            """,
            (since_ts,),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _parse_placement(r: dict[str, Any]) -> dict[str, Any]:
    bp_ts = float(r["ts"])
    rtt_ms = float(r["rtt_ms"]) if r["rtt_ms"] is not None else 0.0
    send_ts = bp_ts - (rtt_ms / 1000.0)
    sym = str(r["symbol"])
    direction = str(r["direction"]).upper()
    horizon_m = int(r["horizon_m"] or 10)

    msg = str(r.get("message") or "")
    m_frac = FRAC_RE.search(msg)
    fire_frac_ms = float(int(m_frac.group(1))) if m_frac else ((send_ts % 1.0) * 1000.0)
    m_trig = TRIG_RE.search(msg)
    trig_tag = m_trig.group(1) if m_trig else "legacy"

    open_ts = float(r["open_ts"])
    open_px = float(r["open_price"])
    idx_px = float(r["idx_price"]) if r["idx_price"] is not None else 0.0
    is_long = direction == "LONG"
    slip_bp = (
        ((open_px - idx_px) / idx_px * 10000.0) if is_long else ((idx_px - open_px) / idx_px * 10000.0)
    ) if idx_px > 0.0 else float("nan")

    lag_bp = int(round(open_ts)) - int(math.floor(bp_ts))
    lag_send = int(round(open_ts)) - int(math.floor(send_ts))
    return {
        "bp_id": int(r["id"]),
        "account_id": int(r["account_id"]),
        "order_amount": float(r.get("order_amount") or 0.0),
        "symbol": sym,
        "direction": direction,
        "horizon_m": horizon_m,
        "bp_ts": bp_ts,
        "send_ts": send_ts,
        "fire_frac_ms": fire_frac_ms,
        "bp_frac_ms": (bp_ts % 1.0) * 1000.0,
        "rtt_ms": rtt_ms,
        "open_ts": open_ts,
        "lag_bp": lag_bp,
        "lag_send": lag_send,
        "idx_price": idx_px,
        "open_price": open_px,
        "slip_bp": slip_bp,
        "score": float(r["score"] or 0.0),
        "lead_bps": float(r["lead_bps"] or 0.0),
        "result": str(r.get("result") or "").upper(),
        "status": str(r.get("status") or "").upper(),
        "trig_tag": trig_tag,
    }


def cluster_signals(raw_rows: list[dict[str, Any]], cluster_sec: float = 2.5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Parse ALL raw account placements and group multi-account fan-out of the SAME `bot_1s` signal
    into unique clusters. For each cluster, preserve ALL member placements and track the
    worst-case (slowest-account) `lag_send` & `rtt_ms` so tail slippage is NEVER hidden!
    """
    parsed = [_parse_placement(r) for r in raw_rows]
    clusters: list[dict[str, Any]] = []
    last_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    for p in parsed:
        key = (p["symbol"], p["direction"], p["horizon_m"])
        prev = last_by_key.get(key)
        if prev is not None and abs(p["send_ts"] - prev["first_send_ts"]) <= cluster_sec:
            prev["members"].append(p)
            continue
        cl = {
            "first_send_ts": p["send_ts"],
            "symbol": p["symbol"],
            "direction": p["direction"],
            "horizon_m": p["horizon_m"],
            "trig_tag": p["trig_tag"],
            "members": [p],
        }
        clusters.append(cl)
        last_by_key[key] = cl

    # Aggregate each cluster across ALL accounts (median + worst-account!)
    events: list[dict[str, Any]] = []
    for cl in clusters:
        ms = cl["members"]
        worst = max(ms, key=lambda x: (x["lag_send"], x["rtt_ms"]))
        rtts = [m["rtt_ms"] for m in ms if m["rtt_ms"] > 0.0]
        slips = [m["slip_bp"] for m in ms if math.isfinite(m["slip_bp"])]
        settled = [m for m in ms if m["status"] == "SETTLED" and m["result"] in ("ITM", "OTM")]
        wins = sum(1 for m in settled if m["result"] == "ITM")
        events.append({
            "symbol": cl["symbol"],
            "direction": cl["direction"],
            "horizon_m": cl["horizon_m"],
            "trig_tag": cl["trig_tag"],
            "n_accounts": len(ms),
            "send_ts": statistics.median([m["send_ts"] for m in ms]),
            "fire_frac_ms": statistics.median([m["fire_frac_ms"] for m in ms]),
            "rtt_med_ms": statistics.median(rtts) if rtts else 0.0,
            "rtt_max_ms": max(rtts) if rtts else 0.0,
            "lag_bp": worst["lag_bp"],
            "lag_send": worst["lag_send"],
            "lag_send_min": min(m["lag_send"] for m in ms),
            "slip_bp": statistics.mean(slips) if slips else float("nan"),
            "slip_worst_bp": worst["slip_bp"],
            "status": worst["status"],
            "result": worst["result"],
            "all_settled": len(settled),
            "all_wins": wins,
            "members": ms,
        })
    return events, parsed


def _format_lag_table(items: list[dict[str, Any]], lag_field: str) -> tuple[str, float, float]:
    n = len(items)
    buckets = ("+0s", "+1s", "+2s", ">=+3s")
    lines = []
    plus1_pct = 0.0
    plus2_pct = 0.0
    for b in buckets:
        sub = [e for e in items if bucket_lag(e[lag_field]) == b]
        cnt = len(sub)
        pct = (cnt / n * 100.0) if n > 0 else 0.0
        if b == "+1s":
            plus1_pct = pct
        elif b == "+2s":
            plus2_pct = pct
        settled = [e for e in sub if e["status"] == "SETTLED" and e["result"] in ("ITM", "OTM")]
        wins = sum(1 for e in settled if e["result"] == "ITM")
        wr_str = f"{wins}/{len(settled)} ({wins / len(settled) * 100.0:5.1f}%)" if settled else "   - (  n/a)"
        slips = [e["slip_bp"] for e in sub if math.isfinite(e["slip_bp"])]
        sl_str = f"{statistics.mean(slips):+6.2f}bp (med {statistics.median(slips):+6.2f}bp)" if slips else "    n/a"
        lines.append(f"    {b:>5s} : {cnt:3d} ({pct:5.1f}%) | ITM WR: {wr_str} | Slip: {sl_str}")
    return "\n".join(lines), plus1_pct, plus2_pct


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of live bot_1s lock-in lag, slippage & ITM WR.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help=f"Path to hub.db (default: {DEFAULT_DB})")
    parser.add_argument("--since", type=str, default=None, help=f"ISO start timestamp (default: {DEFAULT_SINCE_ISO})")
    parser.add_argument("--since-ts", type=float, default=None, help="Unix start timestamp (overrides --since)")
    parser.add_argument("--all", action="store_true", help="Audit all historical bot_1s orders (dry-run / full check)")
    parser.add_argument("--min-samples", type=int, default=20, help="Min deduplicated samples before alert check (default: 20)")
    parser.add_argument("--sniper-only", action="store_true", help="Filter to sniper@* triggered placements only")
    parser.add_argument("--verbose", action="store_true", help="Print per-signal detailed table")
    args = parser.parse_args()

    since_ts, since_label = parse_since(args.since, args.since_ts, args.all)
    raw_rows = load_bot1s_rows(args.db, since_ts)
    events, all_placements = cluster_signals(raw_rows)
    if args.sniper_only:
        events = [e for e in events if e["trig_tag"].startswith("sniper")]
        all_placements = [p for p in all_placements if p["trig_tag"].startswith("sniper")]

    print("=" * 80)
    print("  LimeEvent Live `bot_1s` Lock-In & Slippage Read-Only Audit (All-Account Safe)")
    print("=" * 80)
    print(f"  DB Path    : {args.db} (mode=ro)")
    print(f"  Window     : >= {since_label}")
    print(f"  Placements : {len(all_placements)} account fills -> {len(events)} unique bot_1s signals")

    if not events:
        print("\n  [INFO] 当前统计窗口内暂无已成交 `bot_1s` 实盘订单（休市或刚开盘）。脚本只读校验正常。")
        print("=" * 80)
        return 0

    all_rtts = [p["rtt_ms"] for p in all_placements if p["rtt_ms"] > 0.0]
    worst_rtts = [e["rtt_max_ms"] for e in events if e["rtt_max_ms"] > 0.0]
    fracs = [p["fire_frac_ms"] for p in all_placements]
    slips_all = [p["slip_bp"] for p in all_placements if math.isfinite(p["slip_bp"])]
    settled_sig = [e for e in events if e["status"] == "SETTLED" and e["result"] in ("ITM", "OTM")]
    wins_sig = sum(1 for e in settled_sig if e["result"] == "ITM")

    first_utc8 = datetime.fromtimestamp(events[0]["send_ts"], tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    last_utc8 = datetime.fromtimestamp(events[-1]["send_ts"], tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Time Span  : {first_utc8} .. {last_utc8} UTC+8")
    if all_rtts:
        print(
            f"  All-Acc RTT: med={statistics.median(all_rtts):.1f}ms | mean={statistics.mean(all_rtts):.1f}ms | "
            f"p90={percentile(all_rtts, 90):.1f}ms | p95={percentile(all_rtts, 95):.1f}ms | max={max(all_rtts):.1f}ms"
        )
    if worst_rtts:
        print(
            f"  Slowest/Sig: med={statistics.median(worst_rtts):.1f}ms | p90={percentile(worst_rtts, 90):.1f}ms | "
            f"max={max(worst_rtts):.1f}ms"
        )
    print(
        f"  Fire Phase : med={statistics.median(fracs):.1f}ms | p10={percentile(fracs, 10):.1f}ms | "
        f"p90={percentile(fracs, 90):.1f}ms (range {min(fracs):.0f}..{max(fracs):.0f}ms)"
    )
    if slips_all:
        print(
            f"  Slip vs Idx: mean={statistics.mean(slips_all):+.2f}bp | med={statistics.median(slips_all):+.2f}bp | "
            f"p90={percentile(slips_all, 90):+.2f}bp"
        )
    if settled_sig:
        print(f"  Signal ITM : {wins_sig}/{len(settled_sig)} ({wins_sig / len(settled_sig) * 100.0:.2f}%)")

    # [1] True Send-Time Lock-In Lag across ALL account fills (authoritative; immune to .000s response crossing!)
    n_cross = sum(1 for p in all_placements if p["lag_bp"] != p["lag_send"])
    tbl_all_send, p1_all_send, p2_all_send = _format_lag_table(all_placements, "lag_send")
    print(f"\n  [1] All-Account True Send-Time Lag `round(open_ts) - floor(send_ts)` (crossing .000s: {n_cross}):")
    print(tbl_all_send)

    # [2] Per-Signal Worst-Account Send-Time Lag (ensures slow accounts cannot hide behind fast accounts!)
    tbl_sig_send, p1_sig_send, p2_sig_send = _format_lag_table(events, "lag_send")
    print("\n  [2] Unique-Signal Worst-Account Send-Time Lag `max(lag_send across fan-out accounts)`:")
    print(tbl_sig_send)

    # [3] Reference post-POST timestamp delta `round(open_ts) - floor(bp.ts)` (informational ONLY!)
    tbl_all_bp, p1_all_bp, _ = _format_lag_table(all_placements, "lag_bp")
    print("\n  [3] Reference Post-POST Lag `round(open_ts) - floor(bp.ts)` (informational; drops to +0s if RTT crosses .000s):")
    print(tbl_all_bp)

    tags: dict[str, int] = {}
    for e in events:
        tags[e["trig_tag"]] = tags.get(e["trig_tag"], 0) + 1
    print(f"\n  Trigger Tags: {', '.join(f'{k}={v}' for k, v in sorted(tags.items()))}")

    # Decision rule strictly on TRUE send-time lag (both all-account and worst-account per signal)
    print("-" * 80)
    n_sig = len(events)
    if n_sig < args.min_samples:
        print(
            f"  [STATUS] 当前去重样本数 n={n_sig} (< {args.min_samples})，暂未达到调参判定阈值；"
            f"当前 +1s send口径: 全账户 {p1_all_send:.1f}% / 最慢户 {p1_sig_send:.1f}% (参考 bp={p1_all_bp:.1f}%)。"
        )
    else:
        eff_p1_send = min(p1_all_send, p1_sig_send)
        if eff_p1_send < 75.0:
            print(
                f"  [ALERT / 调参建议] 样本数 n={n_sig} >= {args.min_samples}，真实 send 口径 +1s 锁价占比仅 "
                f"全账户={p1_all_send:.1f}% / 最慢户={p1_sig_send:.1f}% (+2s占 {p2_all_send:.1f}%) < 75.0% 警戒线！\n"
                f"  >>> 强烈建议将 `engine_config.json` 中的 `shadow_1s_sniper_fire_ms` 从 840 提前至 790~810ms！"
            )
        else:
            print(
                f"  [OK] 样本数 n={n_sig} >= {args.min_samples}，真实 send 口径 +1s 锁价占比 "
                f"全账户={p1_all_send:.1f}% / 最慢户={p1_sig_send:.1f}% (>= 75.0%)，当前狙击相位表现健康。"
            )

    if args.verbose:
        print("\n  Per-Signal Detail (most recent 30; Lag=min..max send lag, RTT=med/max across fan-out):")
        print("  UTC+8 Time     | Sym     | Dir   | Acc | Frac  | RTT(med/max)  | LagSend | Slip(bp) | Res | Trig")
        for e in events[-30:]:
            ts_s = datetime.fromtimestamp(e["send_ts"], tz=UTC8).strftime("%m-%d %H:%M:%S")
            sl_s = f"{e['slip_bp']:+7.2f}" if math.isfinite(e["slip_bp"]) else "    n/a"
            lag_s = f"{e['lag_send_min']:+d}..{e['lag_send']:+d}s" if e["lag_send_min"] != e["lag_send"] else f"   {e['lag_send']:+d}s"
            print(
                f"  {ts_s} | {e['symbol']:7s} | {e['direction']:5s} | {e['n_accounts']:3d} | {e['fire_frac_ms']:5.0f} | "
                f"{e['rtt_med_ms']:5.1f}/{e['rtt_max_ms']:6.1f} | {lag_s:>7s} | {sl_s} | "
                f"{e['result'] or e['status']:3s} | {e['trig_tag']}"
            )
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
