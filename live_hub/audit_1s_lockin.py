#!/usr/bin/env python3
"""
Standalone Zero-Intrusion Read-Only Audit for Live `bot_1s` T.840s Sniper Lock-In & Slippage.

Strictly READ-ONLY (`sqlite3` URI `?mode=ro`): never writes to `hub.db`, never touches
`hub_trader.py`, credentials, or order execution paths.

Metrics per deduplicated `bot_1s` live signal (after `--since`, default Monday 2026-12-28 08:00 UTC+8):
  - `fire_frac_ms` : sub-second fire phase in milliseconds (parsed from `frac=.XXX` if present,
                     else `(bp.ts - rtt_ms/1000) % 1 * 1000`)
  - `rtt_ms`       : order placement round-trip latency (median, p75, p90, max)
  - Lock-in lag    :
      * `lag_bp   = round(open_ts) - floor(bp.ts)`   (exact post-POST timestamp delta)
      * `lag_send = round(open_ts) - floor(send_ts)` (true request-send delta, catches RTT crossing .000s!)
      * Breakdown across `+0s`, `+1s`, `+2s`, `>=+3s`
  - True directional slippage vs `bot_placements.idx_price` (bps; positive = adverse)
  - Separate real `ITM` win rates for `+1s` and `+2s` fills (settled orders only)
  - Actionable alert when `n >= 20` and true `+1s` lock-in share `< 75%`:
    recommends shifting `shadow_1s_sniper_fire_ms` earlier to `790~810ms`.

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
            ORDER BY bp.ts ASC, bp.id ASC
            """,
            (since_ts,),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def deduplicate_signals(rows: list[dict[str, Any]], cluster_sec: float = 2.5) -> list[dict[str, Any]]:
    """
    Collapse multi-account fan-out of the SAME `bot_1s` signal into one deduplicated event
    (grouped by `(symbol, direction, horizon_m)` when `send_ts` falls within `cluster_sec`).
    Keeps the earliest placement as representative and records multi-account fan-out count.
    """
    clusters: list[dict[str, Any]] = []
    last_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    for r in rows:
        bp_ts = float(r["ts"])
        rtt_ms = float(r["rtt_ms"]) if r["rtt_ms"] is not None else 0.0
        send_ts = bp_ts - (rtt_ms / 1000.0)
        key = (str(r["symbol"]), str(r["direction"]).upper(), int(r["horizon_m"] or 10))
        prev = last_by_key.get(key)
        if prev is not None and abs(send_ts - prev["first_send_ts"]) <= cluster_sec:
            prev["members"].append(r)
            continue

        msg = str(r.get("message") or "")
        m_frac = FRAC_RE.search(msg)
        fire_frac_ms = float(int(m_frac.group(1))) if m_frac else ((send_ts % 1.0) * 1000.0)
        m_trig = TRIG_RE.search(msg)
        trig_tag = m_trig.group(1) if m_trig else "legacy"

        open_ts = float(r["open_ts"])
        open_px = float(r["open_price"])
        idx_px = float(r["idx_price"]) if r["idx_price"] is not None else 0.0
        is_long = key[1] == "LONG"
        slip_bp = (
            ((open_px - idx_px) / idx_px * 10000.0) if is_long else ((idx_px - open_px) / idx_px * 10000.0)
        ) if idx_px > 0.0 else float("nan")

        lag_bp = int(round(open_ts)) - int(math.floor(bp_ts))
        lag_send = int(round(open_ts)) - int(math.floor(send_ts))

        ev = {
            "bp_id": int(r["id"]),
            "account_id": int(r["account_id"]),
            "symbol": key[0],
            "direction": key[1],
            "horizon_m": key[2],
            "bp_ts": bp_ts,
            "send_ts": send_ts,
            "first_send_ts": send_ts,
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
            "members": [r],
        }
        clusters.append(ev)
        last_by_key[key] = ev

    return clusters


def _format_lag_table(events: list[dict[str, Any]], lag_field: str) -> tuple[str, float, float]:
    n = len(events)
    buckets = ("+0s", "+1s", "+2s", ">=+3s")
    lines = []
    plus1_pct = 0.0
    plus2_pct = 0.0
    for b in buckets:
        sub = [e for e in events if bucket_lag(e[lag_field]) == b]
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
    events = deduplicate_signals(raw_rows)
    if args.sniper_only:
        events = [e for e in events if e["trig_tag"].startswith("sniper")]

    print("=" * 78)
    print("  LimeEvent Live `bot_1s` Lock-In & Slippage Read-Only Audit")
    print("=" * 78)
    print(f"  DB Path    : {args.db} (mode=ro)")
    print(f"  Window     : >= {since_label}")
    print(f"  Raw Orders : {len(raw_rows)} account placements -> {len(events)} unique bot_1s signals")

    if not events:
        print("\n  [INFO] 当前统计窗口内暂无已成交 `bot_1s` 实盘订单（休市或刚开盘）。脚本只读校验正常。")
        print("=" * 78)
        return 0

    rtts = [e["rtt_ms"] for e in events if e["rtt_ms"] > 0.0]
    fracs = [e["fire_frac_ms"] for e in events]
    slips_all = [e["slip_bp"] for e in events if math.isfinite(e["slip_bp"])]
    settled_all = [e for e in events if e["status"] == "SETTLED" and e["result"] in ("ITM", "OTM")]
    wins_all = sum(1 for e in settled_all if e["result"] == "ITM")

    first_utc8 = datetime.fromtimestamp(events[0]["send_ts"], tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    last_utc8 = datetime.fromtimestamp(events[-1]["send_ts"], tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Time Span  : {first_utc8} .. {last_utc8} UTC+8")
    if rtts:
        print(
            f"  RTT (ms)   : med={statistics.median(rtts):.1f} | mean={statistics.mean(rtts):.1f} | "
            f"p75={percentile(rtts, 75):.1f} | p90={percentile(rtts, 90):.1f} | max={max(rtts):.1f}"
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
    if settled_all:
        print(f"  Overall ITM: {wins_all}/{len(settled_all)} ({wins_all / len(settled_all) * 100.0:.2f}%)")

    # Primary exact formula requested: round(open_ts) - floor(bp.ts)
    tbl_bp, p1_bp, p2_bp = _format_lag_table(events, "lag_bp")
    print("\n  [1] Lock-In Lag `round(open_ts) - floor(bp.ts)` (post-POST timestamp):")
    print(tbl_bp)

    # True request-send lag: round(open_ts) - floor(bp.ts - rtt_ms/1000)
    # Catches edge case where fire is at .840s and RTT >= 160ms pushes bp.ts across .000s!
    n_cross = sum(1 for e in events if e["lag_bp"] != e["lag_send"])
    tbl_send, p1_send, p2_send = _format_lag_table(events, "lag_send")
    print(f"\n  [2] True Send-Time Lock-In Lag `round(open_ts) - floor(send_ts)` (boundary-crossing orders: {n_cross}):")
    print(tbl_send)

    # Trigger-tag breakdown
    tags: dict[str, int] = {}
    for e in events:
        tags[e["trig_tag"]] = tags.get(e["trig_tag"], 0) + 1
    print(f"\n  Trigger Tags: {', '.join(f'{k}={v}' for k, v in sorted(tags.items()))}")

    # Decision rule when n >= min_samples (default 20)
    print("-" * 78)
    n_sig = len(events)
    if n_sig < args.min_samples:
        print(
            f"  [STATUS] 当前样本数 n={n_sig} (< {args.min_samples})，暂未达到调参判定阈值；"
            f"当前 +1s 锁价占比: bp口径 {p1_bp:.1f}% / send口径 {p1_send:.1f}%。"
        )
    else:
        eff_p1 = min(p1_bp, p1_send)
        if eff_p1 < 75.0:
            print(
                f"  [ALERT / 调参建议] 样本数 n={n_sig} >= {args.min_samples}，真实 +1s 锁价占比仅 "
                f"{p1_send:.1f}% (bp口径 {p1_bp:.1f}% / +2s占 {p2_send:.1f}%) < 75.0% 警戒线！\n"
                f"  >>> 强烈建议将 `engine_config.json` 中的 `shadow_1s_sniper_fire_ms` 从 840 提前至 790~810ms！"
            )
        else:
            print(
                f"  [OK] 样本数 n={n_sig} >= {args.min_samples}，真实 +1s 锁价占比 "
                f"send={p1_send:.1f}% / bp={p1_bp:.1f}% (>= 75.0%)，当前狙击相位表现健康。"
            )

    if args.verbose:
        print("\n  Per-Signal Detail (most recent 30):")
        print("  UTC+8 Time          | Sym     | Dir   | Frac  | RTT   | Lag(bp/s) | Slip(bp) | Res | Trig")
        for e in events[-30:]:
            ts_s = datetime.fromtimestamp(e["send_ts"], tz=UTC8).strftime("%m-%d %H:%M:%S")
            sl_s = f"{e['slip_bp']:+7.2f}" if math.isfinite(e["slip_bp"]) else "    n/a"
            print(
                f"  {ts_s} | {e['symbol']:7s} | {e['direction']:5s} | {e['fire_frac_ms']:5.0f} | "
                f"{e['rtt_ms']:5.1f} | {e['lag_bp']:+2d}s / {e['lag_send']:+2d}s  | {sl_s} | "
                f"{e['result'] or e['status']:3s} | {e['trig_tag']}"
            )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
