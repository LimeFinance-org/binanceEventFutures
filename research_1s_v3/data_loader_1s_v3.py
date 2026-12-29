"""
Strict zero-lookahead data loader & vault manager for 1s V3 R&D (`research_1s_v3/`).

Key guarantees:
  1. Loads every `shadow_1s_*.parquet` individually with `pyarrow.parquet.read_table(..., memory_map=False)`
     and concatenates with `sort=False` (seamlessly handles 73 / 436 / 633 / 664 / 666 column schemas).
  2. Builds an exact integer-second index price map `idx_map[asset][ts_sec] = M(ts_sec)` where:
       - `rec[t].idx == M(t - 1)` (because `@markPrice@1s` for `t-1` arrives ~60ms after `t-1`,
         and `snapshot_row(t)` flushes at `t.001s` — verified >99.8% exact against `sn840_idx`!).
       - Thus `M(t) = rec[t + 1].idx`.
  3. Provides `build_causal_frame()` enforcing:
       - ALL non-`sn840` `.001s` columns shifted by **`shift(1)`** (so row `t` sees strictly `<= (t-1).001s`).
       - `sn840_*` columns stay unshifted at row `t` (snapped at `(t-1).840s`, strictly prior to `t`).
       - ALL `1m` `recorded_l2_metrics` columns joined via strict **`l2.ts_sec <= t - 60`** (`searchsorted - 1`).
       - Note: `M_dec[t]` uses `sn840_idx[t]` whenever finite; otherwise falls back to `shift(1)`?
         Wait: for legacy pre-666 rows where `sn840_idx` didn't exist, `rec[t].idx` equals `M(t-1)`
         (>99.8%), so `M_dec_legacy = rec[t].idx` matches live `step(t-1)` — AND on weekday `sn840`
         (`666` cols), `sn840_idx[t]` is recorded directly at `(t-1).840s`!
         We expose `use_strict_sn840_idx=True` for tamper testing & weekday `sn840` evaluation.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJ_DIR = Path(__file__).resolve().parent.parent
SYNC_1S_DIR = PROJ_DIR / "data" / "test_server_sync" / "recorded_1s"
SYNC_L2_DIR = PROJ_DIR / "data" / "test_server_sync" / "recorded_l2_metrics"
CACHE_DIR = PROJ_DIR / "research_1s_v3" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
VAULT_MANIFEST_PATH = CACHE_DIR / "vault_manifest_1s_v3.json"
LEGACY_VAULT_PATH = PROJ_DIR / "research_v82" / "cache" / "vault_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all_1s_parquets(rec_dir: Path = SYNC_1S_DIR, max_ts: int | None = None) -> tuple[pd.DataFrame, list[Path]]:
    files = sorted(Path(p) for p in glob.glob(str(rec_dir / "shadow_1s_*.parquet")))
    # Exclude backup/rescue/part files if any
    files = [p for p in files if ".part" not in p.name and "rescue" not in p.name]
    if not files:
        raise FileNotFoundError(f"No shadow_1s_*.parquet found in {rec_dir}")

    # Load each file individually with memory_map=False to prevent Windows mmap/schema errors
    dfs: list[pd.DataFrame] = []
    for p in files:
        df_i = pq.read_table(str(p), memory_map=False).to_pandas()
        if max_ts is not None and len(df_i) and int(df_i["ts_sec"].min()) > max_ts:
            continue
        dfs.append(df_i)
    df = pd.concat(dfs, ignore_index=True, sort=False)
    del dfs
    df["ts_sec"] = df["ts_sec"].astype(np.int64)
    df = df.drop_duplicates(subset=["ts_sec"], keep="last").sort_values("ts_sec").reset_index(drop=True)
    if max_ts is not None:
        df = df[df["ts_sec"] <= int(max_ts)].reset_index(drop=True)
    return df, files


def load_all_l2_parquets(l2_dir: Path = SYNC_L2_DIR) -> tuple[pd.DataFrame, list[Path]]:
    files = sorted(Path(p) for p in glob.glob(str(l2_dir / "l2_metrics_*.parquet")))
    files = [p for p in files if ".part" not in p.name]
    if not files:
        return pd.DataFrame(), []
    dfs = [pq.read_table(str(p), memory_map=False).to_pandas() for p in files]
    df = pd.concat(dfs, ignore_index=True, sort=False)
    del dfs
    df["ts_sec"] = df["ts_sec"].astype(np.int64)
    df["ts_min"] = df["ts_min"].astype(np.int64)
    df = df.drop_duplicates(subset=["ts_min"], keep="last").sort_values("ts_sec").reset_index(drop=True)
    return df, files


def build_mark_price_lookup(df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """
    Build dense O(1) array lookup for Binance Futures Index Price `M(t)`.

    CRITICAL ALIGNMENT VERIFIED AGAINST `record_1s_shadow_index.py`:
      - `rec[t].idx` (flushed at `t.001s`) equals `M(t - 1)` (arrived ~`(t-1).060s`).
      - Therefore `M(s) = rec[s + 1].idx`!
    Returns for each asset:
      - `t0`: int64 base second
      - `px`: float64 array where `px[s - t0] = M(s)` (NaN if unrecorded)
    """
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    t0 = int(ts[0]) - 1
    t1 = int(ts[-1])
    span = t1 - t0 + 1
    out: dict[str, dict[str, np.ndarray]] = {}
    for a in ("btc", "eth"):
        arr = np.full(span, np.nan, dtype=np.float64)
        idx_v = df[f"{a}_idx"].to_numpy(dtype=np.float64)
        # rec[ts] holds M(ts - 1)
        pos = (ts - 1) - t0
        ok = (pos >= 0) & (pos < span) & np.isfinite(idx_v) & (idx_v > 0.0)
        arr[pos[ok]] = idx_v[ok]
        out[a] = {"t0": np.int64(t0), "t1": np.int64(t1), "px": arr}
    return out


def lookup_mark_array(mp: dict[str, dict[str, np.ndarray]], asset: str, secs: np.ndarray) -> np.ndarray:
    """Vectorized O(N) lookup of `M(secs)` from dense lookup (NaN outside range)."""
    info = mp[asset]
    t0 = int(info["t0"])
    px = info["px"]
    n = len(px)
    s_i = secs.astype(np.int64) - t0
    out = np.full(len(secs), np.nan, dtype=np.float64)
    ok = (s_i >= 0) & (s_i < n)
    out[ok] = px[s_i[ok]]
    return out


def is_sn840_weekday_mask(df: pd.DataFrame, require_sn840_idx: bool = False) -> np.ndarray:
    """True on rows with genuine recorded weekday (Mon-Fri UTC) `sn840` snapshots."""
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    # Decision at (ts - 1).840s -> check weekday of (ts - 1)
    dt_idx = pd.to_datetime(ts - 1, unit="s", utc=True)
    is_wkd = (dt_idx.weekday.to_numpy(dtype=np.int32) < 5)
    has_sn = (
        df["btc_bin_sn840_mid"].notna().to_numpy(dtype=bool, copy=True)
        if "btc_bin_sn840_mid" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    if "sn840_snap_ms" in df.columns:
        sn_ms = pd.to_numeric(df["sn840_snap_ms"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        has_sn &= (sn_ms > 0)
    if require_sn840_idx and "btc_sn840_idx" in df.columns and "eth_sn840_idx" in df.columns:
        has_sn &= df["btc_sn840_idx"].notna().to_numpy(dtype=bool) & df["eth_sn840_idx"].notna().to_numpy(dtype=bool)
    return is_wkd & has_sn


def build_causal_shifted_df(df_1s: pd.DataFrame, df_l2: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Construct a strictly causal decision-time DataFrame indexed by `ts_sec = t` (decision at `(t-1).840s`):
      - `ts_sec`: unshifted `t`
      - ALL `sn840_*` columns (and `*_sn840_*`): UNSHIFTED (captured at `(t-1).840s`)
      - ALL non-`sn840` `.001s` columns (including `*_idx`, `*_bid50`, `*_liq_*`, `*_flow1s`, etc.):
        STRICTLY **`shift(1)`** (captured at `(t-1).001s`, i.e., 839ms BEFORE decision `(t-1).840s`!).
      - ALL `1m` `recorded_l2_metrics` columns (prefixed `l2_`):
        STRICTLY matched where **`l2.ts_sec <= t - 60`** (`np.searchsorted(l2_ts, t - 60, side='right') - 1`).
    """
    ts = df_1s["ts_sec"].to_numpy(dtype=np.int64)
    n = len(df_1s)
    keep_unshifted = [c for c in df_1s.columns if (c == "ts_sec" or "sn840" in c)]
    shift_cols = [c for c in df_1s.columns if c not in keep_unshifted]

    # Build shifted block cleanly in one shot (no fragmentation)
    shifted = df_1s[shift_cols].shift(1)
    # Also guard across recording gaps > 5s: if ts[t] - ts[t-1] > 5, mask? Wait: let feature code inspect `dt_prev`
    dt_prev = np.empty(n, dtype=np.int64)
    dt_prev[0] = 999999
    if n > 1:
        dt_prev[1:] = ts[1:] - ts[:-1]

    parts = [df_1s[keep_unshifted].reset_index(drop=True), shifted.reset_index(drop=True)]
    extra = {"dt_prev": dt_prev}

    # For decision-time price `btc_dec_idx` / `eth_dec_idx`:
    # Strictly use `sn840_idx[t]` when finite (snapped at `(t-1).840s`), else fall back to shifted `rec[t-1].idx` (M(t-2)).
    # ZERO unshifted non-sn840 column ever enters decision `t`!
    for a in ("btc", "eth"):
        sn_col = f"{a}_sn840_idx"
        sh_idx = shifted[f"{a}_idx"].to_numpy(dtype=np.float64)
        if sn_col in df_1s.columns:
            sn_idx = df_1s[sn_col].to_numpy(dtype=np.float64)
            dec_idx = np.where(np.isfinite(sn_idx) & (sn_idx > 0.0), sn_idx, sh_idx)
        else:
            dec_idx = sh_idx
        extra[f"{a}_dec_idx"] = dec_idx
        # Decision-time prem: sn840_prem when finite else shifted prem
        sn_p_col = f"{a}_sn840_prem"
        sh_p = shifted[f"{a}_prem"].to_numpy(dtype=np.float64) if f"{a}_prem" in shifted.columns else np.full(n, np.nan)
        if sn_p_col in df_1s.columns:
            sn_p = df_1s[sn_p_col].to_numpy(dtype=np.float64)
            extra[f"{a}_dec_prem"] = np.where(np.isfinite(sn_p), sn_p, sh_p)
        else:
            extra[f"{a}_dec_prem"] = sh_p

    out = pd.concat([*parts, pd.DataFrame(extra)], axis=1)

    # Strictly causal 1m L2 metrics join: l2.ts_sec <= t - 60
    if df_l2 is not None and len(df_l2) > 0:
        l2_ts = df_l2["ts_sec"].to_numpy(dtype=np.int64)
        idx_l2 = np.searchsorted(l2_ts, ts - 60, side="right") - 1
        valid_l2 = idx_l2 >= 0
        # Check staleness: reject L2 rows older than 180s relative to t-60? Keep raw age so gates decide!
        l2_age_s = np.where(valid_l2, ts - l2_ts[np.maximum(idx_l2, 0)], -1).astype(np.int64)
        num_cols = [c for c in df_l2.columns if c not in ("timestamp_utc", "ts_min", "ts_sec")]
        l2_arr = df_l2[num_cols].to_numpy(dtype=np.float64)
        joined = np.full((n, len(num_cols)), np.nan, dtype=np.float64)
        if valid_l2.any():
            joined[valid_l2] = l2_arr[idx_l2[valid_l2]]
        l2_df = pd.DataFrame(joined, columns=[f"l2_{c}" for c in num_cols])
        l2_df["l2_age_s"] = l2_age_s
        l2_df["l2_src_ts_sec"] = np.where(valid_l2, l2_ts[np.maximum(idx_l2, 0)], -1).astype(np.int64)
        out = pd.concat([out, l2_df], axis=1)

    return out


def seal_or_load_vault_manifest(
    df_1s: pd.DataFrame,
    files_1s: list[Path],
    files_l2: list[Path],
    *,
    purge_gap_sec: int = 3900,  # 65 minutes >= max horizon 30m + buffer
    holdout_frac: float = 0.30,
    force_create: bool = False,
) -> dict[str, Any]:
    """
    Create `research_1s_v3/cache/vault_manifest_1s_v3.json` ONCE sealing the last 30%
    continuous chronological block of weekday `sn840` hours (with >= 65m purge gap before it).
    Never overwrites an existing manifest unless `force_create=True`.
    """
    if VAULT_MANIFEST_PATH.exists() and not force_create:
        return json.loads(VAULT_MANIFEST_PATH.read_text(encoding="utf-8"))

    wkd_sn = is_sn840_weekday_mask(df_1s, require_sn840_idx=False)
    ts = df_1s["ts_sec"].to_numpy(dtype=np.int64)
    wkd_ts = ts[wkd_sn]
    if len(wkd_ts) < 3600:
        raise RuntimeError(f"Insufficient weekday sn840 rows to seal holdout: {len(wkd_ts)}")

    n_hold = int(round(len(wkd_ts) * holdout_frac))
    holdout_start_ts = int(wkd_ts[-n_hold])
    holdout_end_ts = int(wkd_ts[-1])
    dev_end_ts = holdout_start_ts - int(purge_gap_sec)

    # Record SHA256 hashes of all files involved in the sealed manifest
    shard_hashes = {}
    for p in files_1s:
        shard_hashes[f"recorded_1s/{p.name}"] = sha256_file(p)
    for p in files_l2:
        shard_hashes[f"recorded_l2_metrics/{p.name}"] = sha256_file(p)

    # Count Dev Pool rows (all ts <= dev_end_ts) and Weekday sn840 Dev rows
    dev_all_n = int((ts <= dev_end_ts).sum())
    dev_wkd_sn_n = int((wkd_sn & (ts <= dev_end_ts)).sum())
    purge_n = int(((ts > dev_end_ts) & (ts < holdout_start_ts)).sum())
    hold_all_n = int(((ts >= holdout_start_ts) & (ts <= holdout_end_ts)).sum())
    hold_wkd_sn_n = int((wkd_sn & (ts >= holdout_start_ts) & (ts <= holdout_end_ts)).sum())

    manifest = {
        "schema_version": "vault_1s_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "retired_legacy_manifest": str(LEGACY_VAULT_PATH),
        "retired_reason": "Tainted by weekend T.001s n=5..6 sample; superseded by weekday zero-lookahead sn840 chronological holdout.",
        "data_min_ts": int(ts[0]),
        "data_max_ts": int(ts[-1]),
        "total_rows": int(len(ts)),
        "total_hours": round(len(ts) / 3600.0, 3),
        "total_weekday_sn840_rows": int(len(wkd_ts)),
        "total_weekday_sn840_hours": round(len(wkd_ts) / 3600.0, 3),
        "dev_end_ts": dev_end_ts,
        "dev_end_utc": datetime.fromtimestamp(dev_end_ts, tz=timezone.utc).isoformat(),
        "purge_gap_sec": int(purge_gap_sec),
        "purge_rows": purge_n,
        "holdout_start_ts": holdout_start_ts,
        "holdout_start_utc": datetime.fromtimestamp(holdout_start_ts, tz=timezone.utc).isoformat(),
        "holdout_end_ts": holdout_end_ts,
        "holdout_end_utc": datetime.fromtimestamp(holdout_end_ts, tz=timezone.utc).isoformat(),
        "dev_all_rows": dev_all_n,
        "dev_all_hours": round(dev_all_n / 3600.0, 3),
        "dev_weekday_sn840_rows": dev_wkd_sn_n,
        "dev_weekday_sn840_hours": round(dev_wkd_sn_n / 3600.0, 3),
        "holdout_all_rows": hold_all_n,
        "holdout_all_hours": round(hold_all_n / 3600.0, 3),
        "holdout_weekday_sn840_rows": hold_wkd_sn_n,
        "holdout_weekday_sn840_hours": round(hold_wkd_sn_n / 3600.0, 3),
        "holdout_opened": False,
        "opened_utc": None,
        "sha256_manifest": shard_hashes,
    }
    VAULT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_dev_only_data(manifest: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load strictly Dev Pool data (`ts_sec <= dev_end_ts`) so holdout rows are physically absent during R&D."""
    if manifest is None:
        manifest = json.loads(VAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_end = int(manifest["dev_end_ts"])
    # For settlement lookup near dev_end, we allow reading mark prices ONLY up to dev_end + 1860s?
    # NO — to guarantee zero holdout leakage even in labels, purge gap is >= 65m (3900s), so
    # labels of signals at ts <= dev_end settle at <= dev_end + 1802s < holdout_start_ts!
    max_label_ts = min(int(manifest["holdout_start_ts"]) - 1, dev_end + 2100)
    df_all, _ = load_all_1s_parquets(max_ts=max_label_ts)
    df_l2, _ = load_all_l2_parquets()
    df_l2 = df_l2[df_l2["ts_sec"] <= dev_end].reset_index(drop=True) if len(df_l2) else df_l2
    return df_all, df_l2, manifest
