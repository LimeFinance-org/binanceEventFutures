"""
Step 1: Verify data alignment, calibrate SF2 on real Tokyo Prod fills, seal Vault v3,
and compute exact V2.1 / V2.2 / V2.3 baseline tables on Dev Pool + Prod historical fills.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
PROJ_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from data_loader_1s_v3 import (
    CACHE_DIR,
    VAULT_MANIFEST_PATH,
    build_causal_shifted_df,
    build_mark_price_lookup,
    is_sn840_weekday_mask,
    load_all_1s_parquets,
    load_all_l2_parquets,
    lookup_mark_array,
    seal_or_load_vault_manifest,
)
from features_1s_v3 import compute_legacy_shadow_baselines
from sim_1s_sf2_exact import fmt_row, precompute_settlement_arrays, simulate_1s_sf2


def verify_schema_and_alignment(df_1s: pd.DataFrame, files_1s: list[Path], df_l2: pd.DataFrame) -> dict:
    import pyarrow.parquet as pq
    schemas: dict[int, int] = {}
    for p in files_1s:
        nc = pq.ParquetFile(str(p)).metadata.num_columns
        schemas[nc] = schemas.get(nc, 0) + 1
    print(f"Loaded {len(files_1s)} shadow_1s parquets -> {len(df_1s):,} unique rows ({len(df_1s)/3600:.2f}h)")
    print(f"  Schemas (n_cols: n_files): {dict(sorted(schemas.items()))}")
    print(f"  Range UTC: {datetime.fromtimestamp(int(df_1s.ts_sec.min()), timezone.utc)} -> {datetime.fromtimestamp(int(df_1s.ts_sec.max()), timezone.utc)}")
    wkd_sn = is_sn840_weekday_mask(df_1s, require_sn840_idx=False)
    wkd_sn_idx = is_sn840_weekday_mask(df_1s, require_sn840_idx=True)
    print(f"  Weekday sn840 rows: {int(wkd_sn.sum()):,} ({wkd_sn.sum()/3600:.2f}h) | with sn840_idx: {int(wkd_sn_idx.sum()):,} ({wkd_sn_idx.sum()/3600:.2f}h)")
    print(f"  L2 metrics: {len(df_l2):,} rows, {len(df_l2.columns)} cols")

    # Verify rec[t].sn840_idx == rec[t].idx (both == M(t-1))
    mp = build_mark_price_lookup(df_1s)
    m_sn = df_1s["btc_sn840_idx"].notna().to_numpy() if "btc_sn840_idx" in df_1s.columns else np.zeros(len(df_1s), dtype=bool)
    exact_match = 0
    total_sn = int(m_sn.sum())
    if total_sn > 0:
        diff = np.abs(df_1s.loc[m_sn, "btc_sn840_idx"].to_numpy() - df_1s.loc[m_sn, "btc_idx"].to_numpy())
        exact_match = int((diff < 1e-6).sum())
        max_d = float(np.nanmax(diff))
        print(f"  Alignment btc_sn840_idx == btc_idx (M(t-1)): {exact_match}/{total_sn} ({100*exact_match/total_sn:.2f}%), max_diff=${max_d:.4f}")
    # Verify M(t) == rec[t+1].idx
    ts_sample = df_1s["ts_sec"].to_numpy(dtype=np.int64)[-100:-10]
    m_t = lookup_mark_array(mp, "btc", ts_sample)
    ts_map = dict(zip(df_1s["ts_sec"].to_numpy(dtype=np.int64), df_1s["btc_idx"].to_numpy(dtype=np.float64)))
    rec_tp1 = np.array([ts_map.get(int(t + 1), np.nan) for t in ts_sample])
    ok_a = np.isfinite(m_t) & np.isfinite(rec_tp1)
    max_a = float(np.max(np.abs(m_t[ok_a] - rec_tp1[ok_a]))) if ok_a.any() else 0.0
    print(f"  Alignment M(t) == rec[t+1].idx: max_err={max_a:.3e} on {int(ok_a.sum())} samples")
    return {"schemas": schemas, "n_rows": len(df_1s), "wkd_sn_h": round(float(wkd_sn.sum()) / 3600.0, 3), "sn_exact_pct": 100 * exact_match / max(total_sn, 1)}


def calibrate_sf2_on_prod(mp: dict) -> dict:
    fore_path = CACHE_DIR / "prod_1s_forensics_ro.json"
    d = json.loads(fore_path.read_text(encoding="utf-8"))
    s1_orders = [o for o in d["orders"] if o.get("source") == "bot_1s" and o.get("status") == "SETTLED"]
    s1_sigs = [s for s in d["signals"] if s.get("engine") == "bot_1s" and s.get("action") == "PLACED"]

    # Deduplicate orders by (sym, dir, round(score,4), int(open_ts)//10)
    uniq_ord = {}
    for o in sorted(s1_orders, key=lambda x: x["open_ts"]):
        k = (o["symbol"], o["direction"], round(float(o["signal_score"] or 0), 4), int(o["open_ts"]) // 10)
        uniq_ord.setdefault(k, []).append(o)
    print(f"\n=== Tokyo Prod Forensics (Read-Only) ===")
    print(f"  Total bot_1s settled fills: {len(s1_orders)} | unique clusters: {len(uniq_ord)}")
    u_wins = sum(1 for v in uniq_ord.values() if v[0]["result"] == "ITM")
    print(f"  All-history unique first-fill WR: {u_wins}/{len(uniq_ord)} = {100*u_wins/max(len(uniq_ord),1):.2f}%")

    # Monday 2026-12-28 sniper & mark fallback calibration against Test Server mark prices
    mon_ts = datetime(2026, 12, 28, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    mon_sigs = {}
    for s in sorted(s1_sigs, key=lambda x: x["ts"]):
        if s["ts"] < mon_ts:
            continue
        k = (s["symbol"], s["direction"], int(s["ts"]) // 5)
        mon_sigs.setdefault(k, []).append(s)

    errs_sf2, errs_r50, errs_p1, errs_p2 = [], [], [], []
    w_real_sn = w_sf2_sn = w_r50_sn = w_p1_sn = w_p2_sn = 0
    n_sn = n_mk = 0
    slips_real_sn, slips_real_mk = [], []
    d01_lo, d01_hi = [], []
    for k, vs in sorted(mon_sigs.items(), key=lambda x: x[1][0]["ts"]):
        s = vs[0]
        det = s.get("detail") or ""
        is_sn = "sniper" in det
        mo = [o for o in s1_orders if o["symbol"] == s["symbol"] and o["direction"] == s["direction"] and -1 <= (o["open_ts"] - s["ts"]) <= 5]
        if not mo:
            continue
        o = mo[0]
        a = "eth" if s["symbol"].startswith("ETH") else "btc"
        sgn = 1.0 if s["direction"] == "LONG" else -1.0
        open_t = int(round(o["open_ts"]))
        h_s = int(o["horizon_m"]) * 60
        slip_r = sgn * (o["open_price"] - s["idx_price"]) / s["idx_price"] * 10000.0
        if is_sn:
            n_sn += 1
            slips_real_sn.append(slip_r)
        else:
            n_mk += 1
            slips_real_mk.append(slip_r)

        m_m1 = float(lookup_mark_array(mp, a, np.array([open_t - 1]))[0])
        m_0 = float(lookup_mark_array(mp, a, np.array([open_t]))[0])
        m_p1 = float(lookup_mark_array(mp, a, np.array([open_t + 1]))[0])
        m_h0 = float(lookup_mark_array(mp, a, np.array([open_t + h_s]))[0])
        m_h1 = float(lookup_mark_array(mp, a, np.array([open_t + 1 + h_s]))[0])
        if not all(np.isfinite([m_m1, m_0, m_p1, m_h0, m_h1])):
            continue
        d01 = sgn * (m_0 - m_m1) / m_m1 * 10000.0
        w0 = 0.15 if d01 <= 0.5 else 0.90
        e_sf2 = w0 * m_0 + (1.0 - w0) * m_p1
        s_sf2 = w0 * m_h0 + (1.0 - w0) * m_h1
        e_r50 = 0.5 * m_0 + 0.5 * m_p1
        s_r50 = 0.5 * m_h0 + 0.5 * m_h1
        if is_sn:
            errs_sf2.append(abs(e_sf2 - o["open_price"]) / o["open_price"] * 10000.0)
            errs_r50.append(abs(e_r50 - o["open_price"]) / o["open_price"] * 10000.0)
            errs_p1.append(abs(m_0 - o["open_price"]) / o["open_price"] * 10000.0)
            errs_p2.append(abs(m_p1 - o["open_price"]) / o["open_price"] * 10000.0)
            # Fit empirical weight on M(open_ts) for diagnostic
            if abs(m_0 - m_p1) > 1e-6:
                w_emp = float(np.clip((o["open_price"] - m_p1) / (m_0 - m_p1), 0.0, 1.0))
                (d01_lo if d01 <= 0.5 else d01_hi).append(w_emp)
            w_real_sn += int(o["result"] == "ITM")
            w_sf2_sn += int(sgn * (s_sf2 - e_sf2) > 0.0)
            w_r50_sn += int(sgn * (s_r50 - e_r50) > 0.0)
            w_p1_sn += int(sgn * (m_h0 - m_0) > 0.0)
            w_p2_sn += int(sgn * (m_h1 - m_p1) > 0.0)

    res = {
        "n_sniper": n_sn,
        "n_mark": n_mk,
        "n_sniper_matched": len(errs_sf2),
        "real_sniper_slip_bp": float(np.mean(slips_real_sn)) if slips_real_sn else 0.0,
        "real_mark_slip_bp": float(np.mean(slips_real_mk)) if slips_real_mk else 0.0,
        "mae_sf2_bp": float(np.mean(errs_sf2)) if errs_sf2 else np.nan,
        "mae_r50_bp": float(np.mean(errs_r50)) if errs_r50 else np.nan,
        "mae_p1_bp": float(np.mean(errs_p1)) if errs_p1 else np.nan,
        "mae_p2_bp": float(np.mean(errs_p2)) if errs_p2 else np.nan,
        "wr_real_sn": 100.0 * w_real_sn / max(len(errs_sf2), 1),
        "wr_sf2_sn": 100.0 * w_sf2_sn / max(len(errs_sf2), 1),
        "wr_r50_sn": 100.0 * w_r50_sn / max(len(errs_sf2), 1),
        "wr_p1_sn": 100.0 * w_p1_sn / max(len(errs_sf2), 1),
        "wr_p2_sn": 100.0 * w_p2_sn / max(len(errs_sf2), 1),
        "emp_w0_d01_le_05": float(np.mean(d01_lo)) if d01_lo else np.nan,
        "emp_w0_d01_gt_05": float(np.mean(d01_hi)) if d01_hi else np.nan,
        "n_d01_le_05": len(d01_lo),
        "n_d01_gt_05": len(d01_hi),
    }
    print(f"  Monday unique signals: sniper={n_sn} (slip={res['real_sniper_slip_bp']:+.2f}bp), mark={n_mk} (slip={res['real_mark_slip_bp']:+.2f}bp)")
    print(f"  SF2 Calibration (n={res['n_sniper_matched']} sniper fills):")
    print(f"    MAE  : SF2={res['mae_sf2_bp']:.3f}bp | R50={res['mae_r50_bp']:.3f}bp | +1s={res['mae_p1_bp']:.3f}bp | +2s={res['mae_p2_bp']:.3f}bp")
    print(f"    WR   : REAL={res['wr_real_sn']:.2f}% | SF2={res['wr_sf2_sn']:.2f}% | R50={res['wr_r50_sn']:.2f}% | +1s={res['wr_p1_sn']:.2f}% | +2s={res['wr_p2_sn']:.2f}%")
    print(f"    Emp w0: d01<=0.5bp: {res['emp_w0_d01_le_05']:.2f} (n={res['n_d01_le_05']}) | d01>0.5bp: {res['emp_w0_d01_gt_05']:.2f} (n={res['n_d01_gt_05']})")
    return res


def extract_cands_from_score(
    base: dict,
    score_key: str,
    thr: float,
    min_lead_bps: float,
    liq_veto_usd: float = 0.0,
    horizon_m: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ris, asts, dirs, hs, pris = [], [], [], [], []
    for a_i, a in enumerate(("btc", "eth")):
        d = base[a]
        sc = d[score_key]
        ld = d["lead_bps"]
        ok = np.isfinite(sc) & (np.abs(sc) >= thr)
        sgn = np.where(sc >= 0.0, 1, -1).astype(np.int8)
        ok &= (sgn * ld) >= min_lead_bps
        if liq_veto_usd > 0.0:
            same_liq = np.where(sgn > 0, d["liq_buy10"], d["liq_sell10"])
            ok &= same_liq <= liq_veto_usd
        idx = np.flatnonzero(ok)
        if len(idx):
            ris.append(idx)
            asts.append(np.full(len(idx), a_i, dtype=np.int8))
            dirs.append(sgn[idx])
            hs.append(np.full(len(idx), horizon_m, dtype=np.int16))
            pris.append(np.abs(sc[idx]))
    if not ris:
        return (np.empty(0, np.int64), np.empty(0, np.int8), np.empty(0, np.int8), np.empty(0, np.int16), np.empty(0, np.float64))
    return (np.concatenate(ris), np.concatenate(asts), np.concatenate(dirs), np.concatenate(hs), np.concatenate(pris))


def main() -> None:
    df_1s, files_1s = load_all_1s_parquets()
    df_l2, files_l2 = load_all_l2_parquets()
    align_info = verify_schema_and_alignment(df_1s, files_1s, df_l2)
    mp = build_mark_price_lookup(df_1s)
    sf2_cal = calibrate_sf2_on_prod(mp)

    # Seal vault manifest v3 ONCE (never overwrite if already sealed!)
    force = "--reseal" in sys.argv
    manifest = seal_or_load_vault_manifest(df_1s, files_1s, files_l2, purge_gap_sec=3900, holdout_frac=0.30, force_create=force)
    print(f"\n=== Vault Manifest 1s V3 ({VAULT_MANIFEST_PATH.name}) ===")
    print(f"  holdout_opened      : {manifest['holdout_opened']}")
    print(f"  dev_end_utc         : {manifest['dev_end_utc']} ({manifest['dev_all_hours']}h ALL / {manifest['dev_weekday_sn840_hours']}h wkd sn840)")
    print(f"  purge_gap_sec       : {manifest['purge_gap_sec']}s ({manifest['purge_rows']} rows)")
    print(f"  holdout_start..end  : {manifest['holdout_start_utc']} -> {manifest['holdout_end_utc']} ({manifest['holdout_weekday_sn840_hours']}h wkd sn840)")
    print(f"  SHA256 files sealed : {len(manifest['sha256_manifest'])}")

    # Strictly truncate to DEV ONLY (never read holdout rows during baseline tuning!)
    dev_end = int(manifest["dev_end_ts"])
    max_label_ts = min(int(manifest["holdout_start_ts"]) - 1, dev_end + 2100)
    df_dev = df_1s[df_1s["ts_sec"] <= max_label_ts].reset_index(drop=True)
    df_l2_dev = df_l2[df_l2["ts_sec"] <= dev_end].reset_index(drop=True) if len(df_l2) else df_l2
    mp_dev = build_mark_price_lookup(df_dev)
    df_c = build_causal_shifted_df(df_dev, df_l2_dev)
    ts_dev = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle_dev = precompute_settlement_arrays(ts_dev, mp_dev, horizons=(10, 30))

    m_all_dev = ts_dev <= dev_end
    m_wkd_dev = m_all_dev & is_sn840_weekday_mask(df_dev, require_sn840_idx=False)
    print(f"\n=== Dev Pool Legacy Baselines (STRICTLY ts <= dev_end) ===")
    print(f"  ALL-Dev mask: {int(m_all_dev.sum()):,} rows ({m_all_dev.sum()/3600:.2f}h) | WKD-sn840-Dev: {int(m_wkd_dev.sum()):,} rows ({m_wkd_dev.sum()/3600:.2f}h)")

    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    specs = [
        ("V2.1 Prod (0.70/12bp cd180)", "sc_v21", 0.70, 12.0, 0.0, 180),
        ("V2.2 Arena (0.85/8bp cd120 lq50k)", "sc_v22", 0.85, 8.0, 50000.0, 120),
        ("V2.3 Arena (0.85/8bp cd120 lq50k)", "sc_v23", 0.85, 8.0, 50000.0, 120),
        ("V2.3 HiVol (1.20/12bp cd120 lq50k)", "sc_v23", 1.20, 12.0, 50000.0, 120),
    ]
    out_tables = {}
    for w_lbl, w_mask, nb, wkd_halt in (("ALL-DEV", m_all_dev, 8, False), ("WKD-sn840-DEV", m_wkd_dev, 4, True)):
        print(f"\n--- {w_lbl} (8-blk/4-blk Purged CV, opp_mutex=ON, blackout=ON) ---")
        out_tables[w_lbl] = {}
        for nm, sk, thr, ld, lv, cd in specs:
            ri, ast, dr, hs, pr = extract_cands_from_score(base, sk, thr, ld, lv, horizon_m=10)
            r = simulate_1s_sf2(
                ri, ast, dr, hs, pr, settle_dev,
                eval_mask=w_mask, cooldown_sec=cd,
                enforce_blackout=True, enforce_weekend_halt=wkd_halt,
                cross_engine_opp_mutex=True, n_purged_blocks=nb,
            )
            print("  " + fmt_row(nm, r))
            out_tables[w_lbl][nm] = {k: v for k, v in r.items() if k != "trades"}

    (CACHE_DIR / "step1_baseline_and_sf2.json").write_text(
        json.dumps({"align": align_info, "sf2_cal": sf2_cal, "baselines": out_tables}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {CACHE_DIR / 'step1_baseline_and_sf2.json'}")


if __name__ == "__main__":
    main()
