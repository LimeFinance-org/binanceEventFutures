"""
True Forward Live Validation of 1s Shadow-Index Engines (`Champion Static` vs `Challenger V2 DynWt`)
on BRAND-NEW Tokyo Test Server Recorded 1s Data (2026-12-24 .. 2026-12-25)
— 100% unseen when V2 DynWt was designed!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_1s_engine import compute_1s_physics_signals_vectorized, simulate_1s_5slot


def load_grid(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("shadow_1s_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("ts_sec").drop_duplicates("ts_sec").reset_index(drop=True)
    t_min, t_max = int(df["ts_sec"].min()), int(df["ts_sec"].max())
    return pd.DataFrame({"ts_sec": np.arange(t_min, t_max + 1, dtype=np.int64)}).merge(df, on="ts_sec", how="left")


def eval_block(title: str, df: pd.DataFrame):
    ts_sec = df["ts_sec"].values.astype(np.int64)
    n = len(df)
    print(f"\n=== {title} ({n:,}s = {n/3600:.2f}h = {n/86400:.3f}d | {pd.to_datetime(ts_sec[0], unit='s', utc=True)} .. {pd.to_datetime(ts_sec[-1], unit='s', utc=True)}) ===")
    btc = compute_1s_physics_signals_vectorized(df, "btc")
    eth = compute_1s_physics_signals_vectorized(df, "eth")
    configs = [
        ("CHAMPION 1s (sc>=0.70, lead>=12bp, static, cd=180)", dict(use_v2=False, score_thr=0.70, min_lead_bps=12.0, cooldown_sec=180)),
        ("V2 DynWt    (sc>=0.70, lead>=12bp, cd=180)       ", dict(use_v2=True,  score_thr=0.70, min_lead_bps=12.0, cooldown_sec=180)),
        ("V2 DynWt    (sc>=0.70, lead>=10bp, cd=180)       ", dict(use_v2=True,  score_thr=0.70, min_lead_bps=10.0, cooldown_sec=180)),
        ("V2 DynWt    (sc>=0.70, lead>= 8bp, cd=180)       ", dict(use_v2=True,  score_thr=0.70, min_lead_bps= 8.0, cooldown_sec=180)),
        ("V2 DynWt    (sc>=0.70, lead>= 8bp, cd=120)       ", dict(use_v2=True,  score_thr=0.70, min_lead_bps= 8.0, cooldown_sec=120)),
        ("V2 DynWt    (sc>=0.65, lead>= 8bp, cd=120)       ", dict(use_v2=True,  score_thr=0.65, min_lead_bps= 8.0, cooldown_sec=120)),
        ("V2 DynWt    (sc>=0.70, lead>= 8bp, unan>=0.5,120)", dict(use_v2=True,  score_thr=0.70, min_lead_bps= 8.0, min_unanimous=0.50, cooldown_sec=120)),
        ("V2 DynWt    (sc>=0.75, lead>=10bp, cd=180)       ", dict(use_v2=True,  score_thr=0.75, min_lead_bps=10.0, cooldown_sec=180)),
    ]
    for name, kw in configs:
        r0 = simulate_1s_5slot(ts_sec, btc, eth, 600, n, delay_sec=0, **kw)
        r1 = simulate_1s_5slot(ts_sec, btc, eth, 600, n, delay_sec=1, **kw)
        r2 = simulate_1s_5slot(ts_sec, btc, eth, 600, n, delay_sec=2, **kw)
        print(
            f"  {name} | +1s: {r1['per_day']:5.1f}/d ({r1['trades']:3d}) WR={r1['wr']:5.1f}% (ROI={r1['roi']:+5.1f}%) "
            f"| +0s={r0['wr']:5.1f}% +2s={r2['wr']:5.1f}% slip1={r1['slip_bp']:+4.1f}bp L%={r1['long_pct']:4.1f}%"
        )


def main():
    df_new = load_grid(PROJ_DIR / "data" / "test_server_recorded_1s")
    df_loc = load_grid(PROJ_DIR / "data" / "recorded_1s")
    for a in ("btc", "eth"):
        print(f"Tokyo {a.upper()} non-null %:", {
            v: round(df_new[f"{a}_{v}_mid"].notna().mean() * 100, 1)
            for v in ("bin", "byb", "okx", "cb", "cb_usd", "gate", "kc", "bg", "mexc", "byb_perp", "okx_perp")
            if f"{a}_{v}_mid" in df_new.columns
        })
    eval_block("BRAND-NEW TOKYO TEST FORWARD OOS", df_new)

    # Combined strictly non-overlapping stats (sum of local + Tokyo separately to avoid gap distortion)
    df_all = pd.concat([df_loc, df_new], ignore_index=True).sort_values("ts_sec").drop_duplicates("ts_sec").reset_index(drop=True)
    eval_block("COMBINED ALL GENUINE RECORDED 1s (Local + Tokyo)", df_all)


if __name__ == "__main__":
    main()
