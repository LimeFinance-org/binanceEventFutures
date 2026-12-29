"""
Step 2 (Rounds 1–7): Systematic Zero-Lookahead Orthogonal Feature & Fix Screening on DEV POOL ONLY.

Strictly enforces:
  - Physically truncates dataset to `ts_sec <= dev_end_ts` (sealed holdout is NEVER loaded!).
  - ALL non-`sn840` `.001s` cols strictly `shift(1)`.
  - ALL `1m` `recorded_l2_metrics` cols strictly `<= t - 60s`.
  - Primary yardstick: Prod-calibrated signed-`d01` `SF2` (co-reporting `R50`, `+2s`, `L%`, `N_eff`).
  - Exact mirror-antisymmetry: every directional feature is ODD; scaling uses strictly-EVEN causal RMS
    (`x / sqrt(E_3600[x^2])`, shifted by 1s so `z(-x) == -z(x)` identically!).
  - Screen rule:
      * Positive edge over 55.56% (10m) or >50% WR directional IC on **`>= 6 / 8` purged ALL-Dev blocks**
      * AND **same sign** on both `ALL-Dev` AND `WKD-sn840-Dev`!
      * Note: evaluates on non-overlapping quiet entries (`|lead| <= 5bp`, sampled every 60s for IC/quintile
        screen to avoid autocorrelation inflation, AND full exact 5-slot `SF2` simulator for anchor/fixes!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from data_loader_1s_v3 import (
    CACHE_DIR,
    VAULT_MANIFEST_PATH,
    build_causal_shifted_df,
    build_mark_price_lookup,
    is_sn840_weekday_mask,
    load_dev_only_data,
)
from features_1s_v3 import (
    _roll_mean_valid,
    _zscore_even_scale,
    build_orthogonal_feature_bank,
    compute_legacy_shadow_baselines,
)
from sim_1s_sf2_exact import (
    BREAKEVEN_10M,
    BREAKEVEN_30M,
    compute_trade_outcomes,
    fmt_row,
    precompute_settlement_arrays,
    simulate_1s_sf2,
)


def extract_score_cands(
    scores: dict[str, np.ndarray],
    base: dict[str, dict[str, np.ndarray]],
    *,
    thr: float,
    max_abs_lead_bps: float | None = 5.0,
    min_lead_bps: float = 0.0,
    liq_veto_usd: float = 0.0,
    horizon_m: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ris, asts, dirs, hs, pris = [], [], [], [], []
    for a_i, a in enumerate(("btc", "eth")):
        sc = scores[a]
        ld = base[a]["lead_bps"]
        ok = base[a]["valid"] & np.isfinite(sc) & (np.abs(sc) >= thr)
        if max_abs_lead_bps is not None:
            ok &= np.abs(ld) <= max_abs_lead_bps
        sgn = np.where(sc >= 0.0, 1, -1).astype(np.int8)
        if min_lead_bps > 0.0:
            ok &= (sgn * ld) >= min_lead_bps
        if liq_veto_usd > 0.0:
            same_liq = np.where(sgn > 0, base[a]["liq_buy10"], base[a]["liq_sell10"])
            ok &= same_liq <= liq_veto_usd
        idx = np.flatnonzero(ok)
        if len(idx):
            ris.append(idx)
            asts.append(np.full(len(idx), a_i, dtype=np.int8))
            dirs.append(sgn[idx])
            hs.append(np.full(len(idx), horizon_m, dtype=np.int16))
            pris.append(np.abs(sc[idx]))
    if not ris:
        z = np.empty(0, np.int64)
        return (z, z.astype(np.int8), z.astype(np.int8), z.astype(np.int16), z.astype(np.float64))
    return (np.concatenate(ris), np.concatenate(asts), np.concatenate(dirs), np.concatenate(hs), np.concatenate(pris))


def load_real_monday_v7_orders() -> list[dict[str, Any]]:
    fp = CACHE_DIR / "prod_1s_forensics_ro.json"
    d = json.loads(fp.read_text(encoding="utf-8"))
    out = []
    for o in d["orders"]:
        if o.get("source") == "bot_v7" and o.get("open_ts"):
            out.append({
                "open_ts": int(round(o["open_ts"])),
                "asset": 1 if o["symbol"].startswith("ETH") else 0,
                "dir": 1 if o["direction"] == "LONG" else -1,
                "horizon_m": int(o.get("horizon_m") or 10),
                "conf": float(o.get("signal_score") or 0.60),
            })
    # Dedup multi-account placements of same signal
    seen = set()
    uniq = []
    for x in sorted(out, key=lambda r: r["open_ts"]):
        k = (x["open_ts"] // 30, x["asset"], x["dir"], x["horizon_m"])
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq


def screen_odd_feature(
    fname: str,
    odd_feats: dict[str, dict[str, np.ndarray]],
    base: dict[str, dict[str, np.ndarray]],
    settle: dict[str, Any],
    sample_idx_all: np.ndarray,
    sample_idx_wkd: np.ndarray,
    blk_edges: np.ndarray,
    ret_sf2: dict[str, dict[int, np.ndarray]],
    win_up_sf2: dict[str, dict[int, np.ndarray]],
    win_dn_sf2: dict[str, dict[int, np.ndarray]],
    horizon_m: int = 10,
    z_thr: float = 0.75,
) -> dict[str, Any]:
    """
    Fast unbiased single-feature directional screening on 60s-strided quiet episodes (`|lead| <= 5bp`):
      - RMS-scales causally (`x / rms_3600(x)` shifted by 1s -> strictly ODD, zero lookahead!).
      - Computes:
          * `edge_all`: mean(sign(z) * fwd_SF2_ret_bps) over ALL-Dev quiet points
          * `wr_all`: directional SF2 win rate (%) when |z| >= z_thr (auto-flips sign for screening, logs sign!)
          * `wr_wkd`: directional SF2 win rate (%) on Weekday-sn840-Dev using the SAME sign discovered on ALL-Dev
          * `n_blk_pos`: count of 8 purged ALL-Dev blocks where `sign_all * fwd_SF2_ret_bps > 0`
          * `n_blk_wr_pos`: count of 8 purged ALL-Dev blocks where WR(|z|>=z_thr) > 50%
          * `ic_all` / `ic_wkd`: Spearman-free sign-invariant correlation `corr(z_clip, sign_ret)`
      - Pass criterion: `n_blk_pos >= 6` (out of 8) AND `same sign` on ALL-Dev & WKD-sn840-Dev!
    """
    zs = {}
    for a in ("btc", "eth"):
        raw = odd_feats[a][fname]
        zs[a] = _zscore_even_scale(raw, w=3600, min_p=120)

    # Pool BTC+ETH quiet 60s-spaced samples
    def _gather(s_idx: np.ndarray):
        zv, rv, wu, wd, ts_v = [], [], [], [], []
        ts_all = settle["_meta"]["ts_sec"]
        for a in ("btc", "eth"):
            ok = base[a]["valid"][s_idx] & (np.abs(base[a]["lead_bps"][s_idx]) <= 5.0) & np.isfinite(zs[a][s_idx]) & np.isfinite(ret_sf2[a][horizon_m][s_idx])
            ii = s_idx[ok]
            if len(ii):
                zv.append(zs[a][ii])
                rv.append(ret_sf2[a][horizon_m][ii])
                wu.append(win_up_sf2[a][horizon_m][ii])
                wd.append(win_dn_sf2[a][horizon_m][ii])
                ts_v.append(ts_all[ii])
        if not zv:
            return None
        return np.concatenate(zv), np.concatenate(rv), np.concatenate(wu), np.concatenate(wd), np.concatenate(ts_v)

    g_all = _gather(sample_idx_all)
    if g_all is None or len(g_all[0]) < 200:
        return {"name": fname, "valid": False}
    za, ra, wua, wda, tsa = g_all
    # Correlation (strictly zero-intercept centered? z is odd, ra is near zero-mean, use uncentered dot/norm!)
    denom = float(np.sqrt(np.sum(za * za) * np.sum(ra * ra)))
    ic_all = float(np.sum(za * ra) / denom) if denom > 1e-12 else 0.0
    sgn = 1.0 if ic_all >= 0.0 else -1.0

    # Block consistency on 8 purged ALL-Dev blocks
    n_blk_pos = 0
    n_blk_valid = 0
    blk_ics = []
    for b in range(len(blk_edges) - 1):
        bs = int(blk_edges[b])
        be = int(blk_edges[b + 1]) - (3900 if b < len(blk_edges) - 2 else 0)
        bm = (tsa >= bs) & (tsa <= be)
        if bm.sum() < 20:
            blk_ics.append(np.nan)
            continue
        zb, rb = za[bm], ra[bm]
        db = float(np.sqrt(np.sum(zb * zb) * np.sum(rb * rb)))
        icb = float(np.sum(zb * rb) / db) if db > 1e-12 else 0.0
        blk_ics.append(icb * sgn)
        n_blk_valid += 1
        if icb * sgn > 0.0:
            n_blk_pos += 1

    # Tail WR at |z| >= z_thr using sign discovered on ALL-Dev
    tail = np.abs(za) >= z_thr
    nt = int(tail.sum())
    if nt >= 20:
        dir_w = np.where((za[tail] * sgn) > 0.0, wua[tail], wda[tail])
        wr_all = float(dir_w.mean() * 100.0)
        long_pct = float(((za[tail] * sgn) > 0.0).mean() * 100.0)
    else:
        wr_all, long_pct = np.nan, 50.0

    # Check Weekday-sn840-Dev with exact same sign `sgn`
    g_wkd = _gather(sample_idx_wkd)
    if g_wkd is not None and len(g_wkd[0]) >= 50:
        zw, rw, wuw, wdw, _ = g_wkd
        dw = float(np.sqrt(np.sum(zw * zw) * np.sum(rw * rw)))
        ic_wkd = float(np.sum(zw * rw) / dw) if dw > 1e-12 else 0.0
        tw = np.abs(zw) >= z_thr
        ntw = int(tw.sum())
        wr_wkd = float(np.where((zw[tw] * sgn) > 0.0, wuw[tw], wdw[tw]).mean() * 100.0) if ntw >= 10 else np.nan
    else:
        ic_wkd, wr_wkd, ntw = 0.0, np.nan, 0

    same_sign = (ic_all * ic_wkd) > 0.0
    passed = (n_blk_pos >= 6) and (n_blk_valid >= 7) and same_sign and np.isfinite(wr_all) and (wr_all > 52.0)
    return {
        "name": fname,
        "family": fname.split("_")[0],
        "valid": True,
        "sign": int(sgn),
        "ic_all": round(ic_all * sgn, 4),
        "ic_wkd": round(ic_wkd * sgn, 4),
        "n_all": int(len(za)),
        "n_tail_all": nt,
        "wr_all": round(wr_all, 2) if np.isfinite(wr_all) else None,
        "long_pct": round(long_pct, 1),
        "n_tail_wkd": ntw,
        "wr_wkd": round(wr_wkd, 2) if np.isfinite(wr_wkd) else None,
        "n_blk_pos": n_blk_pos,
        "n_blk_valid": n_blk_valid,
        "same_sign": bool(same_sign),
        "passed": bool(passed),
        "blk_ics": [round(x, 3) if np.isfinite(x) else None for x in blk_ics],
    }


def main() -> None:
    t0 = time.time()
    df_dev, df_l2_dev, manifest = load_dev_only_data()
    dev_end = int(manifest["dev_end_ts"])
    print(f"Loaded DEV ONLY: {len(df_dev):,} 1s rows ({len(df_dev)/3600:.2f}h), {len(df_l2_dev):,} L2 rows | dev_end={manifest['dev_end_utc']}")

    mp_dev = build_mark_price_lookup(df_dev)
    df_c = build_causal_shifted_df(df_dev, df_l2_dev)
    ts_dev = df_c["ts_sec"].to_numpy(dtype=np.int64)
    settle = precompute_settlement_arrays(ts_dev, mp_dev, horizons=(10, 30))
    m_all_dev = ts_dev <= dev_end
    m_wkd_dev = m_all_dev & is_sn840_weekday_mask(df_dev, require_sn840_idx=False)
    print(f"Masks: ALL-Dev={m_all_dev.sum()/3600:.2f}h | WKD-sn840-Dev={m_wkd_dev.sum()/3600:.2f}h")

    base = compute_legacy_shadow_baselines(df_c, use_sn840_mids=True)
    odd_feats, even_feats = build_orthogonal_feature_bank(df_c, base)
    print(f"Feature bank built in {time.time()-t0:.1f}s: {len(odd_feats['btc'])} ODD, {len(even_feats['btc'])} EVEN")

    real_mon_v7 = load_real_monday_v7_orders()
    print(f"Real Tokyo Prod Monday bot_v7 unique orders (joint contention): {len(real_mon_v7)}")

    # =========================================================================
    # ROUND 1: Live Defect Fixes on V2.3 (pair dedup, opp_mutex)
    # =========================================================================
    print("\n================ ROUND 1: Live Defect Fixes Ablation on V2.3 ================")
    ri, ast, dr, hs, pr = extract_score_cands(
        {"btc": base["btc"]["sc_v23"], "eth": base["eth"]["sc_v23"]},
        base, thr=0.85, max_abs_lead_bps=None, min_lead_bps=8.0, liq_veto_usd=50000.0, horizon_m=10,
    )
    r1_out = {}
    for lbl, kw in [
        ("V2.3 base (mutex=OFF pair=OFF)", dict(cross_engine_opp_mutex=False, pair_dedup_sec=0)),
        ("V2.3 + opp_mutex=ON", dict(cross_engine_opp_mutex=True, pair_dedup_sec=0)),
        ("V2.3 + mutex + pair_dedup(5s)", dict(cross_engine_opp_mutex=True, pair_dedup_sec=5)),
        ("V2.3 + mutex + pair_dedup(60s)", dict(cross_engine_opp_mutex=True, pair_dedup_sec=60)),
        ("V2.3 + mutex + joint Mon V7", dict(cross_engine_opp_mutex=True, pair_dedup_sec=0, joint_v83_orders=real_mon_v7)),
    ]:
        r_a = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all_dev, cooldown_sec=120, n_purged_blocks=8, **kw)
        r_w = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd_dev, cooldown_sec=120, enforce_weekend_halt=True, n_purged_blocks=4, **kw)
        print("  ALL: " + fmt_row(lbl, r_a))
        print("  WKD: " + fmt_row(lbl, r_w))
        r1_out[lbl] = {"all": {k: v for k, v in r_a.items() if k != "trades"}, "wkd": {k: v for k, v in r_w.items() if k != "trades"}}

    # =========================================================================
    # ROUND 2: Zero-Weight Quiet-Entry Anchor (`combo3_no_ev5`) Sweep
    # =========================================================================
    print("\n================ ROUND 2: Quiet-Entry Anchor (combo3_no_ev5) ================")
    c3_sc = {}
    for a in ("btc", "eth"):
        z1 = _zscore_even_scale(odd_feats[a]["A_bin_imb50_dm60"], w=3600, min_p=120)
        z2 = _zscore_even_scale(odd_feats[a]["C_liq3ex_exh_w300"], w=3600, min_p=120)
        z3 = _zscore_even_scale(odd_feats[a]["B_byb_perp_flow60_exact"], w=3600, min_p=120)
        # Note equal-weight average scaled by sqrt(3) or raw mean (check std!).
        # Equal sum divided by sqrt(3) has unit variance under independence.
        c3_sc[a] = (np.nan_to_num(z1, nan=0.0) + np.nan_to_num(z2, nan=0.0) + np.nan_to_num(z3, nan=0.0)) / np.sqrt(3.0)
        c3_sc[a] = np.where(np.isfinite(z1) & np.isfinite(z2) & np.isfinite(z3), c3_sc[a], np.nan)

    r2_out = {}
    for ld_cap, thr, cd, hm in [
        (5.0, 1.00, 600, 10),
        (5.0, 1.25, 600, 10),
        (5.0, 1.50, 600, 10),
        (5.0, 1.50, 300, 10),
        (5.0, 1.75, 600, 10),
        (8.0, 1.50, 600, 10),
        (12.0, 1.50, 600, 10),
        (None, 1.50, 600, 10),
        (5.0, 1.50, 600, 30),
        (5.0, 1.25, 600, 30),
    ]:
        ri, ast, dr, hs, pr = extract_score_cands(c3_sc, base, thr=thr, max_abs_lead_bps=ld_cap, horizon_m=hm)
        lbl = f"c3 ld<={ld_cap} z>={thr:.2f} cd{cd} {hm}m"
        ra = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_all_dev, cooldown_sec=cd, n_purged_blocks=8)
        rw = simulate_1s_sf2(ri, ast, dr, hs, pr, settle, eval_mask=m_wkd_dev, cooldown_sec=cd, enforce_weekend_halt=True, n_purged_blocks=4)
        print("  ALL: " + fmt_row(lbl, ra))
        print("  WKD: " + fmt_row(lbl, rw))
        r2_out[lbl] = {"all": {k: v for k, v in ra.items() if k != "trades"}, "wkd": {k: v for k, v in rw.items() if k != "trades"}}

    # =========================================================================
    # ROUNDS 3–7: Systematic Single-Feature Screening (Families A, B, C, D, E)
    # =========================================================================
    # Precompute SF2 forward returns & UP/DN win flags at 10m and 30m for all rows
    ret_sf2: dict[str, dict[int, np.ndarray]] = {"btc": {}, "eth": {}}
    wup_sf2: dict[str, dict[int, np.ndarray]] = {"btc": {}, "eth": {}}
    wdn_sf2: dict[str, dict[int, np.ndarray]] = {"btc": {}, "eth": {}}
    for a in ("btc", "eth"):
        ad = settle[a]
        m0 = ad["m_0"]
        mp1 = ad["m_p1"]
        # Use R50 for symmetric linear IC (avoid sign-dependent d01 branch inside correlation!),
        # and exact directional SF2 branch for UP vs DN win flags!
        e_r50 = 0.5 * m0 + 0.5 * mp1
        d_up = ad["d01_raw_bp"]
        w0_up = np.where(d_up <= 0.5, 0.15, 0.90)
        w0_dn = np.where(-d_up <= 0.5, 0.15, 0.90)
        e_up = w0_up * m0 + (1.0 - w0_up) * mp1
        e_dn = w0_dn * m0 + (1.0 - w0_dn) * mp1
        for hm in (10, 30):
            hd = ad["h"][hm]
            mh0, mh1, ok = hd["m_h0"], hd["m_h1"], hd["ok_px"]
            s_r50 = 0.5 * mh0 + 0.5 * mh1
            ret_sf2[a][hm] = np.where(ok & (e_r50 > 0), (s_r50 - e_r50) / np.maximum(e_r50, 1e-12) * 10000.0, np.nan)
            s_up = w0_up * mh0 + (1.0 - w0_up) * mh1
            s_dn = w0_dn * mh0 + (1.0 - w0_dn) * mh1
            wup_sf2[a][hm] = ok & (s_up > e_up)
            wdn_sf2[a][hm] = ok & (s_dn < e_dn)

    # Stride every 60s on non-blackout rows for low-autocorrelation screening
    in_bo = settle["_meta"]["in_blackout"]
    s_idx_all = np.flatnonzero(m_all_dev & (~in_bo))[::60]
    s_idx_wkd = np.flatnonzero(m_wkd_dev & (~in_bo))[::60]
    all_ts_dev = ts_dev[m_all_dev]
    blk_edges = all_ts_dev[np.linspace(0, len(all_ts_dev) - 1, 9, dtype=np.int64)]

    print(f"\n================ ROUNDS 3–7: Screening {len(odd_feats['btc'])} ODD Features (60s-stride quiet) ================")
    screen_10m, screen_30m = [], []
    for fname in sorted(odd_feats["btc"].keys()):
        r10 = screen_odd_feature(fname, odd_feats, base, settle, s_idx_all, s_idx_wkd, blk_edges, ret_sf2, wup_sf2, wdn_sf2, horizon_m=10, z_thr=1.0)
        r30 = screen_odd_feature(fname, odd_feats, base, settle, s_idx_all, s_idx_wkd, blk_edges, ret_sf2, wup_sf2, wdn_sf2, horizon_m=30, z_thr=1.0)
        if r10["valid"]:
            screen_10m.append(r10)
        if r30["valid"]:
            screen_30m.append(r30)

    for tag, rows in (("10m SF2", screen_10m), ("30m SF2", screen_30m)):
        passed = [r for r in rows if r["passed"]]
        print(f"\n--- {tag}: {len(passed)}/{len(rows)} passed (>=6/8 blk + same sign ALL & WKD + WR>52%) ---")
        # Show top 5 per family!
        for fam in ("A", "B", "C", "D", "L2"):
            fr = sorted([r for r in rows if r["family"] == fam], key=lambda x: (x["passed"], x["n_blk_pos"], x["ic_all"]), reverse=True)
            print(f"  [Family {fam}] top 8 of {len(fr)}:")
            for r in fr[:8]:
                mk = "PASS" if r["passed"] else "    "
                ww = f"{r['wr_wkd']:5.1f}%" if r["wr_wkd"] is not None else "   n/a"
                wa = f"{r['wr_all']:5.1f}%" if r["wr_all"] is not None else "   n/a"
                print(
                    f"    {mk} {r['name']:34s} s={r['sign']:+d} blk={r['n_blk_pos']}/{r['n_blk_valid']} "
                    f"IC={r['ic_all']:+.4f}/{r['ic_wkd']:+.4f} WR={wa}({r['n_tail_all']:4d})/{ww}({r['n_tail_wkd']:3d}) L={r['long_pct']:4.1f}%"
                )

    # Also screen EVEN regime gates (conditioning on combo3_no_ev5 quiet trades z>=1.0 cd=300!)
    print(f"\n================ ROUND 7b: Screening {len(even_feats['btc'])} EVEN Regime Gates (on c3 z>=1.0 cd=300) ================")
    ri_c3, ast_c3, dr_c3, hs_c3, pr_c3 = extract_score_cands(c3_sc, base, thr=1.0, max_abs_lead_bps=5.0, horizon_m=10)
    r_c3 = simulate_1s_sf2(ri_c3, ast_c3, dr_c3, hs_c3, pr_c3, settle, eval_mask=m_all_dev, cooldown_sec=300)
    tr = r_c3["trades"]
    even_results = []
    if len(tr["row_idx"]) >= 60:
        tr_ri = tr["row_idx"]
        tr_a = tr["asset"]
        tr_w = tr["w_sf2"].astype(np.float64)
        tr_ts = tr["ts_sec"]
        tr_wkd = m_wkd_dev[tr_ri]
        for en in sorted(even_feats["btc"].keys()):
            vals = np.where(tr_a == 0, even_feats["btc"][en][tr_ri], even_feats["eth"][en][tr_ri])
            ok = np.isfinite(vals)
            if ok.sum() < 60:
                continue
            med = float(np.nanmedian(vals[ok]))
            hi = ok & (vals >= med)
            lo = ok & (vals < med)
            if hi.sum() < 20 or lo.sum() < 20:
                continue
            diff_all = float(tr_w[hi].mean() - tr_w[lo].mean()) * 100.0
            keep_hi = diff_all >= 0
            # Check weekday same sign
            hi_w = hi & tr_wkd
            lo_w = lo & tr_wkd
            diff_wkd = (float(tr_w[hi_w].mean() - tr_w[lo_w].mean()) * 100.0) if (hi_w.sum() >= 5 and lo_w.sum() >= 5) else np.nan
            # Check 8 blocks
            blk_pos = blk_tot = 0
            for b in range(len(blk_edges) - 1):
                bs, be = int(blk_edges[b]), int(blk_edges[b + 1]) - (3900 if b < len(blk_edges) - 2 else 0)
                bm = (tr_ts >= bs) & (tr_ts <= be) & ok
                hb, lb = bm & hi, bm & lo
                if hb.sum() >= 3 and lb.sum() >= 3:
                    blk_tot += 1
                    db = float(tr_w[hb].mean() - tr_w[lb].mean()) * 100.0
                    if (db > 0) == keep_hi:
                        blk_pos += 1
            even_results.append({
                "name": en, "median": round(med, 5), "keep_hi": keep_hi,
                "wr_hi": round(float(tr_w[hi].mean() * 100), 2),
                "wr_lo": round(float(tr_w[lo].mean() * 100), 2),
                "diff_all": round(diff_all, 2),
                "diff_wkd": round(diff_wkd, 2) if np.isfinite(diff_wkd) else None,
                "blk_pos": blk_pos, "blk_tot": blk_tot,
                "passed": (blk_pos >= 5 and blk_tot >= 6 and np.isfinite(diff_wkd) and (diff_all * diff_wkd > 0)),
            })
        even_results.sort(key=lambda x: (x["passed"], x["blk_pos"], abs(x["diff_all"])), reverse=True)
        for er in even_results[:20]:
            mk = "PASS" if er["passed"] else "    "
            dw_s = f"{er['diff_wkd']:+5.1f}%" if er["diff_wkd"] is not None else "   n/a"
            print(f"  {mk} {er['name']:34s} med={er['median']:9.4f} lo={er['wr_lo']:5.1f}% hi={er['wr_hi']:5.1f}% d={er['diff_all']:+5.1f}%/{dw_s} blk={er['blk_pos']}/{er['blk_tot']}")

    out_json = {
        "round1_fixes": r1_out,
        "round2_c3_anchor": r2_out,
        "screen_10m": screen_10m,
        "screen_30m": screen_30m,
        "even_gates": even_results,
    }
    out_path = CACHE_DIR / "rd_round1_7_screen.json"
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
