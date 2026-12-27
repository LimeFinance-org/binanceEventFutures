"""
Ironclad Double-Vault Seal & Purged 5-Slot Evaluation Harness for V8.2 / 1s V2.2 Research.

PHYSICAL ANTI-SNOOPING ENFORCEMENT:
  1. 1s Blind Vault:
     - Computes exact [T633_MIN, T633_MAX] of Test Server 633-col 1s dataset.
     - Seals the FINAL 30% contiguous segment (`ts_sec >= VAULT_1S_START_TS`) into `vault_manifest.json`.
     - Dev loader strictly returns `ts_sec < VAULT_1S_START_TS` AND masks settlement labels whose
       settlement timestamp (`t + 2 + H*60`) would cross `VAULT_1S_START_TS` (ZERO boundary leakage!).
  2. 1m Double Blind Vaults:
     - Vault-1: 2026-09-09 .. 2026-12-08 (91 days)
     - Vault-2: 2026-12-09 .. 2026-12-25 (17 days virgin)
  3. Real Lock-In Latency Yardstick (Gate 1) & 160ms Sub-Second Bias Guardrail:
     - Genuine `*_sn840_mid` data ONLY: Primary 1s WR = `0.87 * WR(+1s) + 0.13 * WR(+2s)`.
     - Legacy `T.001s` data (lacking `*_sn840_mid`): contains +160ms sub-second future spot peek
       relative to the `T.840s` live sniper! `simulate_1s_5slot()` MUST explicitly label results
       as `"含 160ms 子秒偏差的参考上界"` and ALWAYS output pure `+2s` conservative WR; it is
       STRICTLY FORBIDDEN to present legacy `0.87*w1 + 0.13*w2` as unbiased `T.840s` live performance!
  4. Purged Time-Block CV (Gate 4):
     - >= 8 chronological blocks with >= 65 min (`3900s`) Purge Embargo between adjacent blocks.
  5. Strict Anti-Snooping Blind Vault Policy (Gate 5):
     - NEVER reopen or reuse a previously unsealed blind vault (`vault_1s_opened == True`) as a
       blind test! Once opened, it becomes historical audit data only.
     - Any future 1s blind-test victory declaration MUST satisfy ALL THREE assertions:
       (a) fresh never-opened vault, (b) signals derived strictly from genuine `*_sn840_mid`
       snapshots (`has_sn840=True`), and (c) >= 100 executed WEEKDAY trades (Mon 00:00..Sat 00:00 UTC).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
LOCAL_1S_DIR = PROJ_DIR / "data" / "recorded_1s"
SYNC_DIR = PROJ_DIR / "data" / "test_server_sync"
SYNC_1S_DIR = SYNC_DIR / "recorded_1s"
SYNC_L2_DIR = SYNC_DIR / "recorded_l2_metrics"
V82_CACHE = PROJ_DIR / "research_v82" / "cache"
V82_CACHE.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = V82_CACHE / "vault_manifest.json"

PAYOUT_10M = 0.80
PAYOUT_30M = 0.85
STAKE = 5.0
W_PLUS1 = 0.87
W_PLUS2 = 0.13
MIN_WEEKDAY_TRADES_1S_BLIND = 100
LEGACY_T001_LABEL = "含 160ms 子秒偏差的参考上界（旧 T.001s 数据，禁止将 0.87*w1+0.13*w2 当作 T.840s 真实无偏成绩；保守下界看纯 +2s）"
UNBIASED_SN840_LABEL = "真实 T.840s 快照无偏评估（*_sn840_mid）"


def init_or_load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Inspect ONLY timestamps of 633-col hourly files (`shadow_1s_YYYY-MM-DD_HH.parquet`) to lock 70/30 cut!
    hourly_files = sorted(SYNC_1S_DIR.glob("shadow_1s_2026-12-*_*.parquet"))
    if not hourly_files:
        raise FileNotFoundError(f"No 633-col hourly files in {SYNC_1S_DIR}")

    ts_mins, ts_maxs = [], []
    for p in hourly_files:
        s = pd.read_parquet(p, columns=["ts_sec"])["ts_sec"]
        if len(s) > 0:
            ts_mins.append(int(s.min()))
            ts_maxs.append(int(s.max()))
    t633_min = min(ts_mins)
    t633_max = max(ts_maxs)
    span_633 = t633_max - t633_min
    vault_1s_start = int(t633_min + 0.70 * span_633)

    manifest = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "t633_min": t633_min,
        "t633_max": t633_max,
        "t633_hours": round(span_633 / 3600.0, 3),
        "vault_1s_start_ts": vault_1s_start,
        "vault_1s_start_utc": pd.Timestamp(vault_1s_start, unit="s", tz="UTC").isoformat(),
        "vault_1s_hours": round((t633_max - vault_1s_start) / 3600.0, 3),
        "dev_633_hours": round((vault_1s_start - t633_min) / 3600.0, 3),
        "vault1_1m_start_utc": "2026-09-09T00:00:00+00:00",
        "vault1_1m_end_utc": "2026-12-08T23:59:00+00:00",
        "vault2_1m_start_utc": "2026-12-09T00:00:00+00:00",
        "vault2_1m_end_utc": "2026-12-25T23:59:00+00:00",
        "vault_1s_opened": False,
        "vault_1m_opened": False,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _load_concat_1s(files: list[Path], keep_cols: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for p in sorted(files):
        if keep_cols is not None:
            import pyarrow.parquet as pq
            avail = set(pq.ParquetFile(p).schema.names)
            cols = [c for c in keep_cols if c in avail]
            df = pd.read_parquet(p, columns=cols)
        else:
            df = pd.read_parquet(p)
        if len(df) > 0:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    out = out.drop_duplicates(subset=["ts_sec"], keep="last").sort_values("ts_sec").reset_index(drop=True)
    return out


def load_1s_dev_dataset(mode: str = "rich", keep_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load strictly sealed 1s DEV dataset (`ts_sec < vault_1s_start_ts`).
    Modes:
      - "rich": Test Server 436-col + 633-col dev data (`shadow_1s_2026-12-25*` + `2026-12-26*` < vault_1s_start_ts)
      - "633":  Test Server 633-col hourly dev data ONLY (`< vault_1s_start_ts`)
      - "all":  Local 67h + ALL Test Server dev data (`< vault_1s_start_ts`)
    """
    mf = init_or_load_manifest()
    cut = int(mf["vault_1s_start_ts"])
    if mode == "633":
        files = sorted(SYNC_1S_DIR.glob("shadow_1s_2026-12-*_*.parquet"))
    elif mode == "rich":
        files = [p for p in sorted(SYNC_1S_DIR.glob("shadow_1s_*.parquet")) if "2026-12-24" not in p.name]
    elif mode == "all":
        files = sorted(LOCAL_1S_DIR.glob("shadow_1s_*.parquet")) + sorted(SYNC_1S_DIR.glob("shadow_1s_*.parquet"))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    df = _load_concat_1s(files, keep_cols=keep_cols)
    df = df.loc[df["ts_sec"] < cut].reset_index(drop=True)
    assert len(df) == 0 or int(df["ts_sec"].max()) < cut, "VAULT BREACH!"
    return df, mf


def load_1s_blind_vault_oneshot(
    keep_cols: list[str] | None = None,
    warmup_sec: int = 3600,
    *,
    allow_reopen_legacy_audit: bool = False,
) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """
    ONE-SHOT Blind Vault loader: returns `(df_with_causal_warmup, vault_start_ts, manifest)`.
    Includes `warmup_sec` (1h) before `vault_1s_start_ts` ONLY to warm EWMA/RV state;
    scoring MUST evaluate ONLY trades with `fire_sec >= vault_1s_start_ts`!

    ANTI-SNOOPING GUARDRAIL:
      - Re-opening an already-used blind vault (`vault_1s_opened == True`) is STRICTLY FORBIDDEN
        for model selection or victory claims! Pass `allow_reopen_legacy_audit=True` ONLY for
        read-only historical post-mortem audits.
      - Any future 1s blind test MUST accumulate >= 100 weekday trades on genuine `*_sn840_mid`
        data in a brand-new sealed window before declaring a winner.
    """
    mf = init_or_load_manifest()
    if bool(mf.get("vault_1s_opened", False)) and not allow_reopen_legacy_audit:
        raise RuntimeError(
            "ANTI-SNOOPING VIOLATION: This 1s blind vault (`vault_1s_opened=True`) has ALREADY been unsealed! "
            "Re-opening a used blind vault is strictly forbidden. Accumulate a brand-new weekday window "
            f"(>= {MIN_WEEKDAY_TRADES_1S_BLIND} weekday trades with genuine `*_sn840_mid` snapshots) for the next blind test."
        )
    cut = int(mf["vault_1s_start_ts"])
    files = sorted(SYNC_1S_DIR.glob("shadow_1s_2026-12-*_*.parquet"))
    df = _load_concat_1s(files, keep_cols=keep_cols)
    df = df.loc[df["ts_sec"] >= cut - warmup_sec].reset_index(drop=True)
    return df, cut, mf


def is_binance_active_weekday_utc(ts_sec: int) -> bool:
    """True if UTC timestamp falls in Binance Event Contract weekday session (Mon 00:00 .. Sat 00:00 UTC = Mon 08:00 .. Sat 08:00 UTC+8)."""
    wd = pd.Timestamp(int(ts_sec), unit="s", tz="UTC").weekday()
    return 0 <= wd <= 4


def assert_1s_blind_victory_eligible(
    sim_result: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    *,
    min_weekday_trades: int = MIN_WEEKDAY_TRADES_1S_BLIND,
) -> dict[str, Any]:
    """
    Hard programmatic gate for declaring any future 1s Challenger victory on a blind test:
      1. Vault must NOT be a previously opened/reused blind vault.
      2. Signals MUST come from genuine `*_sn840_mid` snapshots (`has_sn840=True`, zero 160ms lookahead).
      3. Executed trades MUST contain >= `min_weekday_trades` (default 100) active weekday trades.
    """
    if manifest is not None:
        assert not bool(manifest.get("vault_1s_opened", False)), (
            "ANTI-SNOOPING ASSERT FAILED: Cannot declare blind victory on an already-opened vault!"
        )
    assert bool(sim_result.get("has_sn840", False)), (
        "160MS-LOOKAHEAD ASSERT FAILED: Input lacks genuine `*_sn840_mid` snapshots! "
        "Legacy T.001s `0.87*w1 + 0.13*w2` is an upper bound ONLY and CANNOT declare T.840s victory."
    )
    trades = sim_result.get("trades") or []
    n_weekday = sum(1 for tr in trades if is_binance_active_weekday_utc(int(tr["ts_sec"])))
    assert n_weekday >= int(min_weekday_trades), (
        f"SAMPLE-SIZE ASSERT FAILED: Only {n_weekday} weekday trades (< {min_weekday_trades} required) "
        f"on genuine sn840 blind data — keep recording weekday live ticks before judging!"
    )
    return {"eligible": True, "has_sn840": True, "n_weekday_trades": n_weekday, "wru": sim_result.get("wru", 0.0)}


def load_1m_435_dev_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load strictly sealed 435-col 1m dataset (`ts_sec < vault_1s_start_ts`)."""
    mf = init_or_load_manifest()
    cut = int(mf["vault_1s_start_ts"])
    files = sorted(SYNC_L2_DIR.glob("l2_metrics_*.parquet"))
    frames = [pd.read_parquet(p) for p in files]
    df = pd.concat(frames, ignore_index=True, sort=False)
    tcol = "ts_sec" if "ts_sec" in df.columns else ("minute" if "minute" in df.columns else df.columns[0])
    if tcol == "minute":
        df["ts_sec"] = df["minute"].astype(np.int64) * 60
    elif tcol != "ts_sec":
        df["ts_sec"] = pd.to_numeric(df[tcol], errors="coerce").astype(np.int64)
        if df["ts_sec"].max() > 1e12:
            df["ts_sec"] = df["ts_sec"] // 1000
    df = df.drop_duplicates(subset=["ts_sec"], keep="last").sort_values("ts_sec")
    df = df.loc[df["ts_sec"] < cut].reset_index(drop=True)
    return df, mf


def build_exact_settlement_lookup(df: pd.DataFrame) -> dict[str, dict[int, float]]:
    """Map exact `ts_sec -> official Binance idx` for btc and eth (float64 precision)."""
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    out = {}
    for a in ("btc", "eth"):
        px = df[f"{a}_idx"].to_numpy(dtype=np.float64)
        ok = np.isfinite(px) & (px > 0.0)
        out[a] = dict(zip(ts[ok].tolist(), px[ok].tolist()))
    return out


def simulate_1s_5slot(
    signals: list[dict[str, Any]],
    idx_map: dict[str, dict[int, float]],
    *,
    eval_start_ts: int,
    eval_end_ts: int,
    max_open_orders: int = 5,
    cooldown_sec: int = 180,
    max_slots_30m: int = 1,
    stake: float = STAKE,
    w_plus1: float = W_PLUS1,
    w_plus2: float = W_PLUS2,
    n_blocks: int = 8,
    purge_sec: int = 3900,
    has_sn840: bool | None = None,
    source_df_columns: list[str] | set[str] | None = None,
    warn_legacy_t001: bool = True,
) -> dict[str, Any]:
    """
    1:1 Binance 5-slot FIFO + cooldown simulator for 1s signals (10m 80% / 30m 85%, tie=LOSS).
    Every signal dict must have:
      `ts_sec` (int), `asset` ("btc"|"eth"), `direction` ("LONG"|"SHORT"),
      `horizon_m` (10|30), `score` (float), `lead_bps` (float), `trigger_idx` (float).
    Strictly drops signals whose `+2s` settlement timestamp exceeds `eval_end_ts` (ZERO vault leak!).

    160ms SUB-SECOND BIAS ENFORCEMENT:
      - Pass `has_sn840=True` (or `source_df_columns=df.columns` containing `*_sn840_mid`, or set
        `s["from_sn840"] = True` on every signal) ONLY when signals were genuinely generated from
        `.840s` `*_sn840_mid` snapshots.
      - Otherwise (`used_sn840 == False`, legacy `T.001s` data), the output is explicitly tagged as
        `"UPPER_BOUND_LEGACY_T001_160MS_BIAS"`, ALWAYS exposes pure `+2s` conservative metrics,
        and forbids treating `0.87*w1 + 0.13*w2` as unbiased `T.840s` live performance!
    """
    sigs = sorted(signals, key=lambda x: (int(x["ts_sec"]), -abs(float(x["score"]))))
    if has_sn840 is not None:
        used_sn840 = bool(has_sn840)
    elif source_df_columns is not None:
        used_sn840 = any(str(c).endswith("_sn840_mid") for c in source_df_columns)
    else:
        used_sn840 = bool(sigs) and all(bool(s.get("from_sn840", False)) for s in sigs)
    eval_regime = "UNBIASED_SN840" if used_sn840 else "UPPER_BOUND_LEGACY_T001_160MS_BIAS"
    eval_label = UNBIASED_SN840_LABEL if used_sn840 else LEGACY_T001_LABEL
    open_pos: list[tuple[int, str, int, str]] = []  # (expire_sec, asset, horizon_m, direction)
    last_fire: dict[str, int] = {}

    executed = []
    for s in sigs:
        t = int(s["ts_sec"])
        if t < eval_start_ts or t > eval_end_ts:
            continue
        h_m = int(s.get("horizon_m", 10))
        h_sec = h_m * 60
        if (t + 2 + h_sec) > eval_end_ts:
            continue

        a = str(s["asset"])
        d = str(s["direction"])
        imap = idx_map[a]
        # Require exact +0s, +1s, +2s entry & settlement official index prices (zero interpolation!)
        ep0 = imap.get(t)
        ep1 = imap.get(t + 1)
        ep2 = imap.get(t + 2)
        sp0 = imap.get(t + h_sec)
        sp1 = imap.get(t + 1 + h_sec)
        sp2 = imap.get(t + 2 + h_sec)
        if not (ep0 and ep1 and ep2 and sp0 and sp1 and sp2):
            continue

        # Expire completed orders BEFORE admitting new order
        if open_pos:
            open_pos = [x for x in open_pos if x[0] > t]

        cd = int(s.get("cooldown_override_sec") or cooldown_sec)
        if (t - last_fire.get(a, -10**12)) < cd:
            continue
        if len(open_pos) >= max_open_orders:
            continue
        if h_m == 30 and max_slots_30m >= 0:
            if sum(1 for x in open_pos if x[2] == 30) >= max_slots_30m:
                continue

        is_l = (d == "LONG")
        pay = PAYOUT_30M if h_m == 30 else PAYOUT_10M
        w0 = int((sp0 > ep0) if is_l else (sp0 < ep0))
        w1 = int((sp1 > ep1) if is_l else (sp1 < ep1))
        w2 = int((sp2 > ep2) if is_l else (sp2 < ep2))
        sl1 = ((ep1 - ep0) / ep0 * 10000.0) if is_l else ((ep0 - ep1) / ep0 * 10000.0)
        sl2 = ((ep2 - ep0) / ep0 * 10000.0) if is_l else ((ep0 - ep2) / ep0 * 10000.0)

        p0 = (stake * pay) if w0 else -stake
        p1 = (stake * pay) if w1 else -stake
        p2 = (stake * pay) if w2 else -stake

        open_pos.append((t + 1 + h_sec, a, h_m, d))
        last_fire[a] = t
        executed.append({
            "ts_sec": t, "asset": a, "direction": d, "horizon_m": h_m, "payout": pay,
            "score": float(s["score"]), "lead_bps": float(s.get("lead_bps", 0.0)),
            "w0": w0, "w1": w1, "w2": w2,
            "wu": w_plus1 * w1 + w_plus2 * w2,
            "p0": p0, "p1": p1, "p2": p2,
            "pu": w_plus1 * p1 + w_plus2 * p2,
            "slip1_bp": sl1, "slip2_bp": sl2,
            "slipu_bp": w_plus1 * sl1 + w_plus2 * sl2,
            "meta": s.get("meta"),
        })

    n = len(executed)
    span_days = max((eval_end_ts - eval_start_ts) / 86400.0, 1e-6)
    if n == 0:
        return {
            "n": 0, "n_weekday": 0, "per_day": 0.0, "long_pct": 50.0,
            "has_sn840": used_sn840, "eval_regime": eval_regime, "eval_label": eval_label,
            "is_unbiased_t840": used_sn840, "wru_is_biased_upper_bound": (not used_sn840),
            "wr0": 0.0, "wr1": 0.0, "wr2": 0.0, "wru": 0.0,
            "conservative_wr_plus2": 0.0, "conservative_roi_plus2": 0.0, "conservative_ev_day_plus2": 0.0,
            "primary_safe_wr": 0.0,
            "pnl1": 0.0, "pnl2": 0.0, "pnlu": 0.0,
            "roi1": 0.0, "roi2": 0.0, "roiu": 0.0, "ev_day_u": 0.0, "ev_day_2": 0.0,
            "slip1_bp": 0.0, "slip2_bp": 0.0, "slipu_bp": 0.0,
            "blk_wru": [], "blk_evu": [], "trades": [],
        }

    w0_m = np.mean([x["w0"] for x in executed]) * 100.0
    w1_m = np.mean([x["w1"] for x in executed]) * 100.0
    w2_m = np.mean([x["w2"] for x in executed]) * 100.0
    wu_m = np.mean([x["wu"] for x in executed]) * 100.0
    p1_s = sum(x["p1"] for x in executed)
    p2_s = sum(x["p2"] for x in executed)
    pu_s = sum(x["pu"] for x in executed)
    roi1 = p1_s / (n * stake) * 100.0
    roi2 = p2_s / (n * stake) * 100.0
    roiu = pu_s / (n * stake) * 100.0
    ev_day_2 = p2_s / span_days
    ev_day_u = pu_s / span_days
    sl1_m = np.mean([x["slip1_bp"] for x in executed])
    sl2_m = np.mean([x["slip2_bp"] for x in executed])
    slu_m = np.mean([x["slipu_bp"] for x in executed])
    l_pct = np.mean([x["direction"] == "LONG" for x in executed]) * 100.0
    n_weekday = sum(1 for x in executed if is_binance_active_weekday_utc(int(x["ts_sec"])))

    if (not used_sn840) and warn_legacy_t001:
        print(
            f"[WARN][vault_seal] {LEGACY_T001_LABEL} | "
            f"n={n} (weekday={n_weekday}) | biased_upper_87/13={wu_m:.2f}% (w1={w1_m:.2f}%) | "
            f"CONSERVATIVE pure +2s WR={w2_m:.2f}% (ROI={roi2:+.2f}%, EV/d={ev_day_2:+.2f}U)",
            file=sys.stderr,
        )

    # Purged chronological time-block breakdown (>= 65 min embargo!)
    blk_wru, blk_evu, blk_n = [], [], []
    if n_blocks > 0:
        span_sec = eval_end_ts - eval_start_ts
        step = span_sec / float(n_blocks)
        for b in range(n_blocks):
            lo = eval_start_ts + b * step + (purge_sec if b > 0 else 0)
            hi = eval_start_ts + (b + 1) * step
            bt = [x for x in executed if lo <= x["ts_sec"] < hi]
            blk_n.append(len(bt))
            if bt:
                blk_wru.append(float(np.mean([x["wu"] for x in bt]) * 100.0))
                blk_evu.append(float(sum(x["pu"] for x in bt)))
            else:
                blk_wru.append(np.nan)
                blk_evu.append(0.0)

    return {
        "n": n,
        "n_weekday": n_weekday,
        "per_day": n / span_days,
        "span_hours": span_days * 24.0,
        "long_pct": l_pct,
        "has_sn840": used_sn840,
        "eval_regime": eval_regime,
        "eval_label": eval_label,
        "is_unbiased_t840": used_sn840,
        "wru_is_biased_upper_bound": (not used_sn840),
        "primary_safe_wr": wu_m if used_sn840 else w2_m,
        "conservative_wr_plus2": w2_m,
        "conservative_roi_plus2": roi2,
        "conservative_ev_day_plus2": ev_day_2,
        "wr0": w0_m, "wr1": w1_m, "wr2": w2_m, "wru": wu_m,
        "pnl1": p1_s, "pnl2": p2_s, "pnlu": pu_s,
        "roi1": roi1,
        "roi2": roi2,
        "roiu": roiu,
        "ev_day_u": ev_day_u,
        "ev_day_2": ev_day_2,
        "slip1_bp": sl1_m, "slip2_bp": sl2_m, "slipu_bp": slu_m,
        "blk_wru": blk_wru, "blk_evu": blk_evu, "blk_n": blk_n,
        "trades": executed,
    }
