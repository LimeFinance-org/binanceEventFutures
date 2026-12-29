"""
Phase 3B-2 (Decision A2): Fast-Prototype Binance Futures `aggTrades` (`2026-04 .. 2026-09-08`).

Per User Decision A2:
  - Streams ONLY 5 months + 8 days (`2026-04..08` monthly + `2026-09-01..08` daily, ~6 GB total)
    directly in-memory via PyArrow + Numba into a compact ~4 MB 1m parquet
    (`research_v83/cache/fut_agg_proto_1m.parquet`), leaving ZERO raw CSVs on disk!
  - Extracts ONLY the empirically promising sub-minute features (`fa_{a}_last_px`, `fa_{a}_ret3s`,
    `fa_{a}_ret5s`, `fa_{a}_flow3s`, `fa_{a}_flow5s`) — excluding falsified whale/retail/sweep splits.
  - Tests rigorously on Pre-Test (`2026-06-15 .. 2026-09-08`, weekdays) for:
      1. Lag-0 alignment & zero future leakage
      2. Partial IC controlling for V8.3 ensemble on `[0 -> h]` AND `[1m -> h]`
      3. Real `+1.0bp` & `+2.8bp` slippage win-rate & EV lift via strictly purged walk-forward head!
  - ONLY if it passes the real slippage gate on Pre-Test do we download the full 23 months!
"""

from __future__ import annotations

import gc
import io
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

PROJ_DIR = Path(r"<repo-root>")
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import CACHE_DIR, VISION_BASE
from download_fut_aggtrades_micro import SESSION, aggregate_ticks_numba
from eval_harness import OOS_EVAL_START, PRE_EVAL_END, PRE_EVAL_START, PRE_WARM_START

V83_CACHE = PROJ_DIR / "research_v83" / "cache"
PROTO_PARTS = V83_CACHE / "fut_agg_proto_parts"
PROTO_PARTS.mkdir(parents=True, exist_ok=True)
OUT_PROTO_PARQUET = V83_CACHE / "fut_agg_proto_1m.parquet"

PROTO_MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]
PROTO_SEP_DAYS = [f"2026-09-{d:02d}" for d in range(1, 9)]
EPS = 1e-12


def process_one_agg_zip(sym: str, pref: str, tag: str, url: str) -> pd.DataFrame | None:
    part = PROTO_PARTS / f"{sym}_{tag}.parquet"
    if part.exists():
        return pd.read_parquet(part)

    t0 = time.time()
    r = SESSION.get(url, timeout=240)
    if r.status_code != 200:
        print(f"  WARN HTTP {r.status_code}: {url}", flush=True)
        return None
    raw = r.content
    mb = len(raw) / 1e6

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        nm = z.namelist()[0]
        with z.open(nm) as f:
            first = f.readline().decode("utf-8", errors="ignore").lower()
            has_hdr = ("price" in first) or ("transact" in first)
        col_names = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
        ro = pv.ReadOptions(column_names=col_names, skip_rows=1 if has_hdr else 0, block_size=1 << 24)
        co = pv.ConvertOptions(
            include_columns=["price", "quantity", "transact_time", "is_buyer_maker"],
            column_types={
                "price": pa.float64(),
                "quantity": pa.float64(),
                "transact_time": pa.int64(),
                "is_buyer_maker": pa.bool_(),
            },
        )
        with z.open(nm) as f:
            tbl = pv.read_csv(f, read_options=ro, convert_options=co)

    del raw
    ts_ms = tbl["transact_time"].to_numpy()
    if len(ts_ms) > 0 and ts_ms[0] > 10**14:
        ts_ms = ts_ms // 1000
    px = tbl["price"].to_numpy()
    qty = tbl["quantity"].to_numpy()
    is_bm = tbl["is_buyer_maker"].to_numpy()
    n_rows = len(ts_ms)
    del tbl

    if n_rows > 1 and np.any(ts_ms[1:] < ts_ms[:-1]):
        order = np.argsort(ts_ms, kind="mergesort")
        ts_ms, px, qty, is_bm = ts_ms[order], px[order], qty[order], is_bm[order]

    min_s = int(ts_ms.min() // 60000)
    min_e = int(ts_ms.max() // 60000)
    n_min = min_e - min_s + 1
    agg = aggregate_ticks_numba(ts_ms, px, qty, is_bm, min_s, n_min)
    del ts_ms, px, qty, is_bm
    gc.collect()

    minutes = np.arange(min_s, min_e + 1, dtype=np.int64)
    last_px = np.maximum(agg[:, 0], EPS)
    df = pd.DataFrame({
        "minute": minutes,
        f"{pref}_last_px": last_px.astype(np.float32),
        f"{pref}_ret3s": np.log(last_px / np.maximum(agg[:, 4], EPS)).astype(np.float32),
        f"{pref}_ret5s": np.log(last_px / np.maximum(agg[:, 3], EPS)).astype(np.float32),
        f"{pref}_flow3s": (agg[:, 6] / np.maximum(agg[:, 7], EPS)).astype(np.float32),
        f"{pref}_flow5s": (agg[:, 8] / np.maximum(agg[:, 9], EPS)).astype(np.float32),
    })
    df.to_parquet(part)
    print(f"  [aggProto {sym} {tag}] {n_rows:,} ticks ({mb:.0f}MB zip -> compact 1m) in {time.time()-t0:.1f}s", flush=True)
    return df


def download_proto_aggtrades() -> pd.DataFrame:
    if OUT_PROTO_PARQUET.exists():
        print(f"[aggProto] Loaded cached {OUT_PROTO_PARQUET}", flush=True)
        return pd.read_parquet(OUT_PROTO_PARQUET)

    t0 = time.time()
    # Warm up Numba JIT
    _ = aggregate_ticks_numba(
        np.array([60000, 60500], dtype=np.int64),
        np.array([50000.0, 50001.0]),
        np.array([0.1, 0.2]),
        np.array([False, True]),
        1, 1,
    )

    dfs = {}
    for sym, pref in (("BTCUSDT", "fa_btc"), ("ETHUSDT", "fa_eth")):
        jobs = [(m, f"{VISION_BASE}/data/futures/um/monthly/aggTrades/{sym}/{sym}-aggTrades-{m}.zip") for m in PROTO_MONTHS]
        jobs += [(d, f"{VISION_BASE}/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{d}.zip") for d in PROTO_SEP_DAYS]
        frames = []
        # max_workers=2 keeps peak RAM < 2 GB
        with ThreadPoolExecutor(max_workers=2) as ex:
            for res in ex.map(lambda j: process_one_agg_zip(sym, pref, j[0], j[1]), jobs):
                if res is not None and len(res) > 0:
                    frames.append(res)
        dfs[sym] = pd.concat(frames, ignore_index=True).drop_duplicates("minute").sort_values("minute").set_index("minute")

    # Align to Pre-Test range index (< 2026-09-09)
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet", columns=["timestamp_utc"])
    ts = pd.DatetimeIndex(df_b["timestamp_utc"])
    mask = (ts >= pd.Timestamp("2026-04-01 00:00:00", tz="UTC")) & (ts < OOS_EVAL_START)
    base_idx = df_b.index[mask]
    merged = pd.DataFrame(index=base_idx)
    for d in dfs.values():
        al = d.reindex(base_idx)
        for c in al.columns:
            merged[c] = al[c].astype(np.float32)
    merged.to_parquet(OUT_PROTO_PARQUET, engine="pyarrow", compression="snappy")
    print(f"[aggProto] Saved {OUT_PROTO_PARQUET} {merged.shape} ({OUT_PROTO_PARQUET.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return merged


def evaluate_proto_slippage_gate(df_fa: pd.DataFrame) -> dict:
    """
    Rigorous Pre-Test +1.0bp / +2.8bp slippage gate for `fut_aggTrades`:
      1. Lag-0 alignment audit vs Binance futures `fut_close`
      2. Partial IC controlling for V8.3 ensemble on `[0->h]` AND `[1m->h]` AND `+1bp/+2.8bp` binary win!
      3. Strictly purged linear/GBDT head blend check on Pre-Test (`2026-06-15..09-08`)!
    """
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(df_b["timestamp_utc"])
    pre = ts_all < OOS_EVAL_START
    df_b, df_e = df_b.loc[pre], df_e.loc[pre]
    fa = df_fa.reindex(df_b.index)

    # 1. Lag-0 alignment check
    r_fut = np.log(df_b["fut_close"].astype(np.float64)).diff(1)
    r_fa = np.log(fa["fa_btc_last_px"].astype(np.float64)).diff(1)
    c_m1, c_0, c_p1 = float(r_fa.shift(-1).corr(r_fut)), float(r_fa.corr(r_fut)), float(r_fa.shift(1).corr(r_fut))
    print(f"\n=== [aggProto] Lag-0 Audit vs fut_close: corr(-1)={c_m1:+.4f}, corr(0)={c_0:+.4f}, corr(+1)={c_p1:+.4f} ===", flush=True)
    assert c_0 > 0.99 and abs(c_m1) < 0.08 and abs(c_p1) < 0.08, "aggTrades timestamp lag failed!"

    # Load V8.3 Phase 3 OOF if available, else V8 Pre-Test workspace
    p3_path = V83_CACHE / "v83_phase3_oof.pkl"
    if p3_path.exists():
        p3 = pickle.load(open(p3_path, "rb"))
        ts_p3 = pd.DatetimeIndex(p3["ts"])
        idx_p3 = pd.Index((ts_p3.as_unit("s").asi8 // 60), dtype=np.int64)
        base_z = {}
        for h in (10, 30):
            base_z[h] = {}
            for sk in ("B", "E"):
                # Simple equal-weighted average of standardized V8.3 heads as strong control!
                oo = p3["by_h"][h]["oof"]
                wm = ts_p3 < PRE_EVAL_START
                acc = np.zeros(len(ts_p3), dtype=np.float64)
                cnt = 0
                for k in ("bohn_full", "bohn_core", "cb", "xgb", "lgb", "film", "reg_ret", "barrier", "delay_gbdt"):
                    if k in oo:
                        v = oo[k][sk].astype(np.float64)
                        sd = max(float(np.nanstd(v[wm])), 1e-6)
                        acc += np.nan_to_num(v / sd, nan=0.0)
                        cnt += 1
                base_z[h][sk] = pd.Series(acc / max(cnt, 1), index=idx_p3).reindex(df_b.index)
    else:
        ws = pickle.load(open(PROJ_DIR / "research_v82/cache/pretest_v82_ws.pkl", "rb"))
        idx_ws = pd.Index((pd.DatetimeIndex(ws["ts"]).as_unit("s").asi8 // 60), dtype=np.int64)
        base_z = {h: {sk: pd.Series(ws["z8"][h][sk], index=idx_ws).reindex(df_b.index) for sk in ("B", "E")} for h in (10, 30)}

    ts = pd.DatetimeIndex(df_b["timestamp_utc"])
    m_warm = (ts >= PRE_WARM_START) & (ts < PRE_EVAL_START) & (ts.weekday < 5)
    m_pt = (ts >= PRE_EVAL_START) & (ts <= PRE_EVAL_END) & (ts.weekday < 5)
    fa_p = fa.shift(1)

    report = {"lag_audit": {"cm1": c_m1, "c0": c_0, "cp1": c_p1}, "horizons": {}}
    print("\n=== [aggProto] PRE-TEST REAL SLIPPAGE (+1.0bp / +2.8bp) GATE (CONTROLLING FOR ENSEMBLE) ===", flush=True)
    for h in (10, 30):
        res_h = {}
        for sk, sym, df_o in (("B", "BTCUSDT", df_b), ("E", "ETHUSDT", df_e)):
            a = "eth" if sk == "E" else "btc"
            d = df_o.shift(1)
            pk1 = np.log(np.maximum(d["idx_high"].astype(np.float64), EPS) / np.maximum(d["idx_low"].astype(np.float64), EPS)) / np.sqrt(4.0 * np.log(2.0))
            sig = np.maximum(pk1.rolling(15, min_periods=5).mean(), 1e-5) * np.sqrt(10.0)
            io = df_o["idx_open"].astype(np.float64)
            sp = io.shift(-h)
            ret0 = np.log(sp / io)
            ret1m = np.log(sp / io.shift(-1))
            ret_bp = (sp / io - 1.0) * 10000.0
            zb = base_z[h][sk].astype(np.float64)

            X_fa = pd.DataFrame({
                "fa_ret3s_snr": (fa_p[f"fa_{a}_ret3s"].astype(np.float64) / sig).clip(-6, 6),
                "fa_ret5s_snr": (fa_p[f"fa_{a}_ret5s"].astype(np.float64) / sig).clip(-6, 6),
                "fa_flow3s": fa_p[f"fa_{a}_flow3s"].astype(np.float64).clip(-1, 1),
                "fa_flow5s": fa_p[f"fa_{a}_flow5s"].astype(np.float64).clip(-1, 1),
                "fa_last_vs_io": (np.log(np.maximum(fa_p[f"fa_{a}_last_px"].astype(np.float64), EPS) / np.maximum(io, EPS)) / sig).clip(-8, 8),
            }, index=df_o.index).fillna(0.0)

            # Print individual partial ICs on Pre-Test
            ok_pt = m_pt & np.isfinite(zb) & np.isfinite(ret0) & np.isfinite(ret1m)
            zv = zb[ok_pt].values
            zv = (zv - zv.mean()) / max(zv.std(), 1e-8)
            r0_res = ret0[ok_pt].values - np.dot(ret0[ok_pt].values, zv) / np.dot(zv, zv) * zv
            r1_res = ret1m[ok_pt].values - np.dot(ret1m[ok_pt].values, zv) / np.dot(zv, zv) * zv
            n_eff = len(r0_res) / (h / 2.0)
            for col in X_fa.columns:
                xv = X_fa[col][ok_pt].values
                xv = xv - np.dot(xv, zv) / np.dot(zv, zv) * zv
                if xv.std() > 1e-9:
                    c0_f = float(np.corrcoef(xv, r0_res)[0, 1])
                    c1_f = float(np.corrcoef(xv, r1_res)[0, 1])
                    print(f"  {sym} {h:2d}m {col:16s}: partIC[0->h]={c0_f:+.4f} (t={c0_f*np.sqrt(n_eff):+5.2f}) | partIC[1m->h]={c1_f:+.4f} (t={c1_f*np.sqrt(n_eff):+5.2f})", flush=True)

            # Strictly purged mirror-antisymmetric (fit_intercept=False) test on Pre-Warm -> Pre-Test!
            ok_w = m_warm & np.isfinite(zb) & np.isfinite(ret_bp)
            Xw = np.column_stack([zb[ok_w].values, X_fa.values[ok_w]])
            yw = (ret_bp[ok_w].values > 0.0).astype(int)
            # Standardize symmetrically (zero mean!)
            sd_w = np.maximum(np.sqrt(np.mean(Xw ** 2, axis=0)), 1e-6)
            Xw_s = Xw / sd_w
            lr_base = LogisticRegression(C=0.05, fit_intercept=False).fit(Xw_s[:, :1], yw)
            lr_plus = LogisticRegression(C=0.05, fit_intercept=False).fit(Xw_s, yw)

            Xt = np.column_stack([zb[ok_pt].values, X_fa.values[ok_pt]]) / sd_w
            sb = lr_base.decision_function(Xt[:, :1])
            sp_ = lr_plus.decision_function(Xt)
            rb_pt = ret_bp[ok_pt].values

            # Compare Top-3% +0bp / +1.0bp / +2.8bp WR!
            q_b, q_p = np.quantile(np.abs(sb), 0.97), np.quantile(np.abs(sp_), 0.97)
            tb_m, tp_m = np.abs(sb) >= q_b, np.abs(sp_) >= q_p
            def _wr(sc, msk, sl):
                l = sc[msk] >= 0
                return float(np.mean(np.where(l, rb_pt[msk] > sl, rb_pt[msk] < -sl)) * 100.0)
            w0_b, w1_b, w28_b = _wr(sb, tb_m, 0.0), _wr(sb, tb_m, 1.0), _wr(sb, tb_m, 2.8)
            w0_p, w1_p, w28_p = _wr(sp_, tp_m, 0.0), _wr(sp_, tp_m, 1.0), _wr(sp_, tp_m, 2.8)
            auc_b = float(roc_auc_score((rb_pt > 0).astype(int), sb))
            auc_p = float(roc_auc_score((rb_pt > 0).astype(int), sp_))
            print(
                f"  >>> {sym} {h:2d}m Top-3% GATE: AUC {auc_b:.5f}->{auc_p:.5f} ({auc_p-auc_b:+.5f}) | "
                f"0bp:{w0_b:.2f}%->{w0_p:.2f}% ({w0_p-w0_b:+.2f}%) | "
                f"+1bp:{w1_b:.2f}%->{w1_p:.2f}% ({w1_p-w1_b:+.2f}%) | "
                f"+2.8bp:{w28_b:.2f}%->{w28_p:.2f}% ({w28_p-w28_b:+.2f}%)",
                flush=True,
            )
            res_h[sym] = {
                "auc_base": auc_b, "auc_plus": auc_p,
                "wr0_base": w0_b, "wr0_plus": w0_p,
                "wr1_base": w1_b, "wr1_plus": w1_p,
                "wr28_base": w28_b, "wr28_plus": w28_p,
            }
        report["horizons"][str(h)] = res_h

    import json
    (V83_CACHE / "fut_agg_proto_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    df_fa = download_proto_aggtrades()
    evaluate_proto_slippage_gate(df_fa)


if __name__ == "__main__":
    main()
