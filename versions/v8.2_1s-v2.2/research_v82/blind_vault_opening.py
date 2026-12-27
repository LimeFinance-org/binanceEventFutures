"""
ALL-5-GATE VERIFICATION + ONE-SHOT DOUBLE-VAULT BLIND OPENING (V8.2 + 1s V2.2 vs V8.1 + 1s V2.1).

STRICT ANTI-SNOOPING PROTOCOL:
  - Candidate V8.2 + 1s V2.2 is 100% LOCKED strictly from Pre-Test / Sealed Dev BEFORE running this script!
  - Verifies Gate 2 (Destructive Future-Tampering == 0.000e+00) & Gate 3 (Mirror-Antisymmetry < 1e-8, P(UP|0)==0.500000)
    on ACTUAL production classes (`DynamicV22AssetTracker` and `V8SuperEnsemble` `meta_blend_epi_s15`).
  - Opens ALL THREE SEALED BLIND VAULTS ONCE ONLY:
      * Vault A: 1s Blind Vault — Final 30% of 633-col dataset (`ts_sec >= 1798299812`, 10.088h)
                 Strict unbiased yardstick: 87% WR(+1s) + 13% WR(+2s), exact 5-slot FIFO, tie = LOSS!
      * Vault B: 1m Vault-1 — 91-Day Blind OOS (`2026-09-09 .. 2026-12-08`, strictly purged walk-forward!)
      * Vault C: 1m Vault-2 — 17-Day VIRGIN Blind OOS (`2026-12-09 .. 2026-12-25`, NEVER seen by ANY model!)
                 Evaluated with exact exported `live_v8_{10,30,60}m.pkl` (trained strictly <= 2026-12-08)!
  - Marks `vault_1s_opened=true` & `vault_1m_opened=true` in `vault_manifest.json` and writes full JSON audit.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import OOS_EVAL_END, OOS_EVAL_START, PRE_WARM_START
from exp_v8_ablation_and_gates import ALL_V8_HEADS, build_ensemble_and_meta
from fast_eval_engine import (
    extract_phase_a_context,
    fast_predict_head_logits_pair,
    patch_phase_b_exact,
)
from features import build_v6_spoof_free_gbdt_features
from features_v8 import (
    build_v8_extra_features,
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)
from feeds_1s import ALL_GAP_VENUES, CONST_VENUES, DynamicV2AssetTracker, DynamicV22AssetTracker
from m1_pretest_anatomy import simulate_5slot_v82
from models_core import apply_linear_mirror, apply_mirror, build_linear_symmetry_spec
from run_champion_pretest import make_targets
from v8_model_bundle import V8SuperEnsemble
from vault_seal import build_exact_settlement_lookup, simulate_1s_5slot

MANIFEST_PATH = PROJ_DIR / "research_v82" / "cache" / "vault_manifest.json"
RESULTS_PATH = PROJ_DIR / "research_v82" / "cache" / "blind_vault_results.json"
V8_MODEL_DIR = PROJ_DIR / "research_v8" / "models_v8_challenger"
VAULT2_DIR = PROJ_DIR / "research_v82" / "vault2_data"
SYNC_1S_DIR = PROJ_DIR / "data" / "test_server_sync" / "recorded_1s"


def _build_1s_row_dicts_with_liq10(df: pd.DataFrame) -> list[dict]:
    """Convert 633-col DataFrame into exact `feeds_1s` row dicts (incl. strictly causal 10s cross-exch liq sums!)."""
    n = len(df)
    ts = df["ts_sec"].to_numpy(dtype=np.int64)
    venues = ALL_GAP_VENUES + ("cb_usd",)
    cols_cache: dict[str, np.ndarray] = {}
    for a in ("btc", "eth"):
        for c in (f"{a}_idx", f"{a}_prem"):
            cols_cache[c] = df[c].to_numpy(dtype=np.float64) if c in df.columns else np.full(n, np.nan)
        for v in venues:
            c = f"{a}_{v}_mid"
            cols_cache[c] = df[c].to_numpy(dtype=np.float64) if c in df.columns else np.full(n, np.nan)
        # Strictly causal 10s rolling liquidation sum (Binance USDT + CM + Bybit Lin/Inv + OKX Swap)
        def _rs(c):
            if c not in df.columns:
                return np.zeros(n, dtype=np.float64)
            return pd.Series(np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float64)

        cols_cache[f"{a}_liq_buy10_usd"] = (
            _rs(f"{a}_liq_buy_qv1s") + _rs(f"{a}_cm_liq_buy_qv1s")
            + _rs(f"{a}_byb_liq_buy_qv1s") + _rs(f"{a}_byb_inv_liq_buy_qv1s") + _rs(f"{a}_okx_liq_buy_qv1s")
        )
        cols_cache[f"{a}_liq_sell10_usd"] = (
            _rs(f"{a}_liq_sell_qv1s") + _rs(f"{a}_cm_liq_sell_qv1s")
            + _rs(f"{a}_byb_liq_sell_qv1s") + _rs(f"{a}_byb_inv_liq_sell_qv1s") + _rs(f"{a}_okx_liq_sell_qv1s")
        )

    rows = []
    for i in range(n):
        r = {"ts_sec": int(ts[i])}
        for k, arr in cols_cache.items():
            r[k] = float(arr[i])
        rows.append(r)
    return rows


def gate2_and_gate3_1s_unit_tests(rows_sample: list[dict]) -> dict:
    print("\n================ GATE 2 & GATE 3: 1s V2.2 (`DynamicV22AssetTracker`) AUTOMATED AUDIT ================", flush=True)
    # Use 900 real 633-col seconds (first 400 warmup, next 500 evaluated)
    K = 450
    sub = rows_sample[:900]

    # --- GATE 2A: Destructive Future-Tampering == 0.000e+00 + Zero-Side-Effect peek_subsecond ---
    tr_clean = {"btc": DynamicV22AssetTracker("btc"), "eth": DynamicV22AssetTracker("eth")}
    out_clean_step = None
    out_clean_peek = None
    for i in range(K + 1):
        lb, le = tr_clean["btc"].last_lead_raw, tr_clean["eth"].last_lead_raw
        if i == K:
            # Verify peek_subsecond zero state mutation across 50 extreme calls!
            snap_before = copy.deepcopy(tr_clean["btc"].__dict__)
            out_clean_peek = tr_clean["btc"].peek_subsecond(sub[i], other_lead_raw=le)
            for _ in range(50):
                tr_clean["btc"].peek_subsecond(sub[i], other_lead_raw=le * 3.0)
            assert repr(snap_before) == repr(tr_clean["btc"].__dict__), "peek_subsecond mutated state!"
        sb = tr_clean["btc"].step(sub[i], other_lead_raw=le)
        se = tr_clean["eth"].step(sub[i], other_lead_raw=lb)
        if i == K:
            out_clean_step = (sb, se)

    # Tamper ALL rows > K destructively!
    sub_tamp = copy.deepcopy(sub)
    for j in range(K + 1, len(sub_tamp)):
        for k in list(sub_tamp[j].keys()):
            if k != "ts_sec":
                sub_tamp[j][k] = 999999.0 if "mid" in k or "idx" in k else -123.45

    tr_tamp = {"btc": DynamicV22AssetTracker("btc"), "eth": DynamicV22AssetTracker("eth")}
    out_tamp_step = None
    out_tamp_peek = None
    for i in range(K + 1):
        lb, le = tr_tamp["btc"].last_lead_raw, tr_tamp["eth"].last_lead_raw
        if i == K:
            out_tamp_peek = tr_tamp["btc"].peek_subsecond(sub_tamp[i], other_lead_raw=le)
        sb = tr_tamp["btc"].step(sub_tamp[i], other_lead_raw=le)
        se = tr_tamp["eth"].step(sub_tamp[i], other_lead_raw=lb)
        if i == K:
            out_tamp_step = (sb, se)

    diff_1s_future = max(
        abs(out_clean_step[0]["score"] - out_tamp_step[0]["score"]),
        abs(out_clean_step[1]["score"] - out_tamp_step[1]["score"]),
        abs(out_clean_peek["score"] - out_tamp_peek["score"]),
    )
    print(f"  [Gate 2A 1s V2.2 Future-Tampering] max_abs_diff = {diff_1s_future:.3e} | peek_zero_mutation = PASS")
    assert diff_1s_future == 0.0

    # --- GATE 3A: Exact Mirror-Antisymmetry (P -> 1/P, prem -> -prem, liq_buy <-> liq_sell) ---
    def _mirror_row(r: dict) -> dict:
        m = {"ts_sec": r["ts_sec"]}
        for k, v in r.items():
            if k == "ts_sec":
                continue
            if k.endswith("_idx") or k.endswith("_mid"):
                m[k] = (1.0 / v) if (np.isfinite(v) and v > 0.0) else np.nan
            elif k.endswith("_prem"):
                m[k] = -v if np.isfinite(v) else np.nan
            elif k.endswith("_liq_buy10_usd"):
                m[k] = r[k.replace("_liq_buy10_usd", "_liq_sell10_usd")]
            elif k.endswith("_liq_sell10_usd"):
                m[k] = r[k.replace("_liq_sell10_usd", "_liq_buy10_usd")]
            else:
                m[k] = v
        return m

    tr_p = {"btc": DynamicV22AssetTracker("btc"), "eth": DynamicV22AssetTracker("eth")}
    tr_m = {"btc": DynamicV22AssetTracker("btc"), "eth": DynamicV22AssetTracker("eth")}
    max_step_err = 0.0
    max_peek_err = 0.0
    liq_even_mismatch = 0
    for i, r in enumerate(sub):
        rm = _mirror_row(r)
        lb_p, le_p = tr_p["btc"].last_lead_raw, tr_p["eth"].last_lead_raw
        lb_m, le_m = tr_m["btc"].last_lead_raw, tr_m["eth"].last_lead_raw
        if i >= 400:
            pk_p = tr_p["btc"].peek_subsecond(r, other_lead_raw=le_p)
            pk_m = tr_m["btc"].peek_subsecond(rm, other_lead_raw=le_m)
            if pk_p is not None and pk_m is not None:
                max_peek_err = max(max_peek_err, abs(pk_p["score"] + pk_m["score"]))
        sp_b = tr_p["btc"].step(r, other_lead_raw=le_p)
        sp_e = tr_p["eth"].step(r, other_lead_raw=lb_p)
        sm_b = tr_m["btc"].step(rm, other_lead_raw=le_m)
        sm_e = tr_m["eth"].step(rm, other_lead_raw=lb_m)
        if i >= 400 and sp_b is not None and sm_b is not None:
            max_step_err = max(max_step_err, abs(sp_b["score"] + sm_b["score"]), abs(sp_e["score"] + sm_e["score"]))
            if sp_b["liq_vetoed"] != sm_b["liq_vetoed"]:
                liq_even_mismatch += 1

    print(f"  [Gate 3A 1s V2.2 Mirror-Antisym]   step={max_step_err:.3e} (<1e-8={max_step_err<1e-8}) | "
          f"peek={max_peek_err:.3e} (<1e-8={max_peek_err<1e-8}) | liq_even_mismatch={liq_even_mismatch}")
    assert max_step_err < 1e-8 and max_peek_err < 1e-8 and liq_even_mismatch == 0
    return {
        "future_tamper_diff": float(diff_1s_future),
        "mirror_step_err": float(max_step_err),
        "mirror_peek_err": float(max_peek_err),
        "liq_even_mismatch": int(liq_even_mismatch),
    }


def open_blind_vault_1s(mf: dict) -> dict:
    print("\n================ GATE 5A: ONE-SHOT 1s BLIND VAULT OPENING (FINAL 30% OF 633-COL = 10.088h) ================", flush=True)
    v_start = int(mf["vault_1s_start_ts"])
    # Load ONLY 633-col hourly files covering [v_start - 7200, max] (2h warmup + 10.088h sealed vault!)
    files = sorted(SYNC_1S_DIR.glob("shadow_1s_2026-12-*_*.parquet"))
    dfs = []
    for f in files:
        d = pd.read_parquet(f)
        if int(d["ts_sec"].max()) >= v_start - 7200:
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).sort_values("ts_sec").drop_duplicates(subset=["ts_sec"]).reset_index(drop=True)
    df_win = df[df["ts_sec"] >= v_start - 7200].reset_index(drop=True)
    v_end = int(df_win["ts_sec"].max())
    print(f"  1s Blind Vault window: [{v_start}, {v_end}] = {(v_end - v_start)/3600.0:.3f}h ({int((df_win['ts_sec']>=v_start).sum()):,} rows)", flush=True)

    rows = _build_1s_row_dicts_with_liq10(df_win)
    gate_1s = gate2_and_gate3_1s_unit_tests(rows)
    idx_map = build_exact_settlement_lookup(df_win)

    # Stream EXACT production trackers across warmup + sealed vault!
    def _run_tracker_stream(cls, kw_init, score_thr: float, min_lead_bps: float, use_liq_veto: bool, cd: int):
        trs = {"btc": cls("btc", **kw_init), "eth": cls("eth", **kw_init)}
        sigs = []
        n_veto = 0
        for r in rows:
            lb, le = trs["btc"].last_lead_raw, trs["eth"].last_lead_raw
            sb = trs["btc"].step(r, other_lead_raw=le)
            se = trs["eth"].step(r, other_lead_raw=lb)
            if r["ts_sec"] < v_start:
                continue
            for a, sg in (("btc", sb), ("eth", se)):
                if sg is None or sg["n_live"] < 5 or abs(sg["score"]) < score_thr:
                    continue
                d_str = "LONG" if sg["score"] >= 0.0 else "SHORT"
                s_lead = sg["lead_bps"] if d_str == "LONG" else -sg["lead_bps"]
                if s_lead < min_lead_bps:
                    continue
                if use_liq_veto and sg.get("liq_vetoed", False):
                    n_veto += 1
                    continue
                sigs.append({
                    "ts_sec": int(r["ts_sec"]),
                    "asset": a,
                    "direction": d_str,
                    "horizon_m": 10,
                    "score": float(sg["score"]),
                    "lead_bps": float(sg["lead_bps"]),
                })
        sigs.sort(key=lambda x: (x["ts_sec"], -abs(x["score"])))
        res = simulate_1s_5slot(sigs, idx_map, eval_start_ts=v_start, eval_end_ts=v_end, cooldown_sec=cd, n_blocks=0)
        res["n_liq_vetoed"] = n_veto
        return res

    r_v21    = _run_tracker_stream(DynamicV2AssetTracker,  {}, score_thr=0.70, min_lead_bps=10.0, use_liq_veto=False, cd=180)
    r_v22_nl = _run_tracker_stream(DynamicV22AssetTracker, {"liq_veto_usd": 0.0}, score_thr=0.85, min_lead_bps=8.0, use_liq_veto=False, cd=120)
    r_v22    = _run_tracker_stream(DynamicV22AssetTracker, {"liq_veto_usd": 50000.0}, score_thr=0.85, min_lead_bps=8.0, use_liq_veto=True, cd=120)
    r_v22_ev = _run_tracker_stream(DynamicV22AssetTracker, {"liq_veto_usd": 50000.0}, score_thr=0.75, min_lead_bps=8.0, use_liq_veto=True, cd=120)
    r_v22_hv = _run_tracker_stream(DynamicV22AssetTracker, {"liq_veto_usd": 50000.0}, score_thr=0.65, min_lead_bps=7.0, use_liq_veto=True, cd=90)

    for tag, r in [
        ("CHAMPION   1s V2.1 (.70/10 c180)",          r_v21),
        ("CHALLENGER 1s V2.2-C7 (.85/8 c120, noLiq)", r_v22_nl),
        ("CHALLENGER 1s V2.2-C7 (.85/8 c120+Liq50k)", r_v22),
        ("PARETO-EV  1s V2.2-EV (.75/8 c120+Liq50k)", r_v22_ev),
        ("PARETO-HV  1s V2.2-HV (.65/7 c90 +Liq50k)", r_v22_hv),
    ]:
        print(
            f"  {tag:44s} | n={r['n']:3d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) "
            f"| [+0s:{r['wr0']:5.1f}%] | +1s:{r['wr1']:5.1f}%({r['slip1_bp']:+4.1f}bp) +2s:{r['wr2']:5.1f}% "
            f"| UNB(87/13):{r['wru']:5.2f}% ROI:{r['roiu']:+6.1f}% EV:{r['ev_day_u']:+6.1f}U/d | liqVeto={r['n_liq_vetoed']}",
            flush=True,
        )

    def _strip(r):
        return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in r.items() if k not in ("trades", "blk_wru", "blk_evu")}

    return {
        "gate_1s": gate_1s,
        "vault_start_ts": v_start, "vault_end_ts": v_end, "vault_hours": round((v_end - v_start) / 3600.0, 3),
        "v21": _strip(r_v21), "v22_no_liq": _strip(r_v22_nl), "v22_locked": _strip(r_v22),
        "v22_pareto_ev": _strip(r_v22_ev), "v22_pareto_hv": _strip(r_v22_hv),
    }


def open_blind_vaults_1m() -> dict:
    print("\n================ GATE 2B & 3B + GATE 5B: 1m VAULT-1 (91 DAYS: 2026-09-09..2026-12-08) ================", flush=True)
    t0 = time.time()
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")
    ts = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))

    # --- GATE 2B FIRST (runs in ~3s!): Destructive Future-Tampering on 1m slice (2,000 rows, K=1800) ---
    sl_n = 2000
    k_i = 1800
    b_sl = df_btc.iloc[-sl_n:].reset_index(drop=True)
    e_sl = df_eth.iloc[-sl_n:].reset_index(drop=True)
    mp_sl = df_mp.iloc[-sl_n:].reset_index(drop=True)
    ex_sl = df_ext.iloc[-sl_n:].reset_index(drop=True)
    s1_sl = df_s1.iloc[-sl_n:].reset_index(drop=True)
    v7_sl = df_v7.iloc[-sl_n:].reset_index(drop=True)

    xl_c, _, _, _ = build_v8_linear_features("BTCUSDT", b_sl, e_sl, fund_btc, mp_sl, ex_sl, s1_sl, v7_sl)
    xg_c = build_v8_gbdt_features("BTCUSDT", b_sl, e_sl, fund_btc, mp_sl, ex_sl, s1_sl, v7_sl)

    b_t = b_sl.copy(); e_t = e_sl.copy(); mp_t = mp_sl.copy(); ex_t = ex_sl.copy(); s1_t = s1_sl.copy(); v7_t = v7_sl.copy()
    # Tamper ALL rows > k_i AND every unclosed column of bar k_i (preserving ONLY exact :00.000s opening-tick cols!)
    keep_open_cols = {"timestamp_utc", "open_time_ms", "idx_open", "prem_open", "mk_btc_open", "mk_eth_open"}
    for dfx in (b_t, e_t, mp_t, ex_t, s1_t, v7_t):
        num_cols = [c for c in dfx.columns if c not in ("timestamp_utc", "open_time_ms") and pd.api.types.is_numeric_dtype(dfx[c])]
        dfx.loc[k_i + 1:, num_cols] = dfx.loc[k_i + 1:, num_cols] * 3.14159 + 42.0
        unclosed = [c for c in num_cols if c not in keep_open_cols]
        dfx.loc[k_i, unclosed] = dfx.loc[k_i, unclosed] * 2.71828 + 19.0

    xl_t, _, _, _ = build_v8_linear_features("BTCUSDT", b_t, e_t, fund_btc, mp_t, ex_t, s1_t, v7_t)
    xg_t = build_v8_gbdt_features("BTCUSDT", b_t, e_t, fund_btc, mp_t, ex_t, s1_t, v7_t)
    diff_1m_feat = max(
        float(np.nanmax(np.abs(np.nan_to_num(xl_c.iloc[k_i].values) - np.nan_to_num(xl_t.iloc[k_i].values)))),
        float(np.nanmax(np.abs(np.nan_to_num(xg_c.iloc[k_i].values) - np.nan_to_num(xg_t.iloc[k_i].values)))),
    )
    print(f"  [Gate 2B 1m V8.2 Future-Tampering] max_abs_diff = {diff_1m_feat:.3e} (STRICT==0.0: {diff_1m_feat == 0.0})", flush=True)
    assert diff_1m_feat == 0.0

    Xb_g6 = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1)
    Xe_g6 = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1)
    Xb_l8, mb8, _, _ = build_v8_linear_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_l8, me8, _, _ = build_v8_linear_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1, df_v7)
    Xb_g8 = build_v8_gbdt_features("BTCUSDT", df_btc, df_eth, fund_btc, df_mp, df_ext, df_s1, df_v7)
    Xe_g8 = build_v8_gbdt_features("ETHUSDT", df_eth, df_btc, fund_eth, df_mp, df_ext, df_s1, df_v7)
    sig_b = mb8["sig10"].values.astype(np.float64)
    sig_e = me8["sig10"].values.astype(np.float64)
    ov_b, ev_b = build_v8_extra_features("BTCUSDT", df_btc, df_eth, pd.Series(sig_b, index=df_btc.index), fund_btc, df_ext, df_s1, df_v7)
    ov_e, ev_e = build_v8_extra_features("ETHUSDT", df_eth, df_btc, pd.Series(sig_e, index=df_eth.index), fund_eth, df_ext, df_s1, df_v7)

    # --- GATE 3B on Exported V8.2 (`meta_blend_epi_s15`, `alpha=0.50`) ---
    bundles = {}
    for h in (10, 30, 60):
        m = V8SuperEnsemble.load(V8_MODEL_DIR / f"live_v8_{h}m")
        bundles[h] = m

    # Gate 3B: Exact Mirror-Antisymmetry on V8.2 (`meta_blend_epi_s15`, `alpha=0.50`) across 500 bars!
    perm_l, sign_l, center_l, mask_l = build_linear_symmetry_spec(list(Xb_l8.columns), drop_raw_carry=True)
    idx_s = np.arange(len(df_btc) - 500, len(df_btc))
    gate_1m_sym = {}
    for h in (10, 30):
        mdl = copy.deepcopy(bundles[h])
        mdl.meta_mode = "meta_blend_epi_s15"
        mdl.meta_blend_alpha = 0.50
        Xl = Xb_l8.values[idx_s]
        Xg = Xb_g8[mdl.gbdt_feature_names].values[idx_s]
        Xl_m = center_l[None, :] + apply_linear_mirror(Xl, perm_l, sign_l, center_l, mask_l)
        Xg_m = apply_mirror(np.column_stack([Xg, np.zeros(len(Xg), dtype=np.float32)]), mdl.gbdt_perm, mdl.gbdt_sign)[:, :-1]
        hp = mdl.predict_head_logits(Xl, Xg, "BTCUSDT")
        hm = mdl.predict_head_logits(Xl_m, Xg_m, "BTCUSDT")
        zlp, znp, zdp, shp = mdl.combine_components(hp)
        zlm, znm, zdm, shm = mdl.combine_components(hm)
        z_err = float(np.max(np.abs(zdp + zdm)))
        # Check calibrated prob symmetry P(UP|x) + P(UP|T(x)) == 1.0!
        p_err = 0.0
        for ii in range(50):
            ep_p, eg_p = mdl.epistemic_multiplier(zlp[ii:ii+1], znp[ii:ii+1])
            ep_m, eg_m = mdl.epistemic_multiplier(zlm[ii:ii+1], znm[ii:ii+1])
            sh_pi = {k: shp[k][ii:ii+1] for k in shp}
            sh_mi = {k: shm[k][ii:ii+1] for k in shm}
            pp = mdl.predict_calibrated_prob(float(zdp[ii] * ep_p[0]), float(eg_p[0]), sh_pi, iv_rv=0.45, log_sig=-7.2)
            pm = mdl.predict_calibrated_prob(float(zdm[ii] * ep_m[0]), float(eg_m[0]), sh_mi, iv_rv=0.45, log_sig=-7.2)
            p_err = max(p_err, abs((pp + pm) - 1.0))
        p0 = mdl.predict_calibrated_prob(0.0, 0.0, {k: np.array([0.0]) for k in mdl.head_weights}, iv_rv=0.45, log_sig=-7.2)
        print(f"  [Gate 3B V8.2 {h:2d}m Mirror-Antisym]  max|z(T)+z|={z_err:.2e} | max|P(T)+P-1|={p_err:.2e} | P(UP|0)={p0:.6f}", flush=True)
        assert z_err < 1e-6 and p_err < 1e-6 and abs(p0 - 0.5) < 1e-9
        gate_1m_sym[f"{h}m"] = {"z_err": z_err, "p_err": p_err, "p0": p0}

    # --- GATE 5B: 1m VAULT-1 (91 Days: 2026-09-09..2026-12-08) ---
    locked_v8 = json.loads((PROJ_DIR / "research_v8" / "cache" / "v8_locked_challenger.json").read_text(encoding="utf-8"))
    oos_cache = pickle.load(open(PROJ_DIR / "research_v8" / "cache" / "v8_blind_oos_oof.pkl", "rb"))
    w_v8 = {int(k): v for k, v in locked_v8["head_weights"].items()}
    heads_v8 = tuple(locked_v8.get("heads_used", list(ALL_V8_HEADS)))
    z8_raw, m8, mn = build_ensemble_and_meta(oos_cache["v8"], heads_v8, w_v8, df_btc, mb8, df_eth, me8, Xb_g6, Xe_g6, ev_b, ev_e)

    # Strictly causal 30d rolling centering (matching V8.1 & V8.2)
    z8 = {h: {} for h in (10, 30, 60)}
    for h in (10, 30, 60):
        for sk in ("B", "E"):
            s = pd.Series(z8_raw[h][sk])
            zc = (s - s.rolling(43200, min_periods=1440).mean().shift(1).fillna(0.0)).values
            z8[h][sk] = zc
            m8[h][sk] = m8[h][sk].copy()
            m8[h][sk][:, 0] = np.abs(np.nan_to_num(zc, nan=0.0))
            m8[h][sk][:, 1] = np.sqrt(np.maximum(m8[h][sk][:, 0], 0.0))

    oos_mask = (ts >= OOS_EVAL_START) & (ts <= OOS_EVAL_END)
    oos_ts = ts[oos_mask]
    sh_oos = {
        "B": (0.35 * ov_b["v8_global4_lead_snr"].values + 0.25 * ov_b["v8_global7_med_snr"].values + 0.25 * ov_b["v8_ext_perp_mean_snr"].values + 0.15 * Xb_g6["prem_gap15_snr"].values)[oos_mask],
        "E": (0.35 * ov_e["v8_global4_lead_snr"].values + 0.25 * ov_e["v8_global7_med_snr"].values + 0.25 * ov_e["v8_ext_perp_mean_snr"].values + 0.15 * Xe_g6["prem_gap15_snr"].values)[oos_mask],
    }

    idx_m = {k: i for i, k in enumerate(mn)}
    pe_idx = [idx_m[k] for k in ("abs_zu", "abs_zu_sqrt", "fam_cv", "fam_agree", "lin_nl_gap", "xh_10", "xh_30", "xasset", "spoof")]
    c_idx = pe_idx + [idx_m["iv_rv"], idx_m["log_sig"]]

    # Expanding strictly purged 14d meta calibration across Vault-1 (NO peeking!)
    v1_probs = {"v81": {}, "v82": {}}
    v1_seeds = {"v81": [], "v82": []}
    v1_targets = {}
    for h in (10, 30, 60):
        ep_b, sp_b, vp_b, y_b, _, _ = make_targets(df_btc, mb8, h)
        ep_e, sp_e, vp_e, y_e, _, _ = make_targets(df_eth, me8, h)
        v1_targets[h] = {"B": (ep_b[oos_mask], sp_b[oos_mask], vp_b[oos_mask]), "E": (ep_e[oos_mask], sp_e[oos_mask], vp_e[oos_mask])}

        def _wl(ep, sp, za, sl_bp):
            is_l = za >= 0.0
            sl = sl_bp / 10000.0
            ep_s = np.where(is_l, ep * (1.0 + sl), ep * (1.0 - sl))
            return np.where(np.isfinite(ep) & np.isfinite(sp) & np.isfinite(za), np.where(is_l, sp > ep_s, sp < ep_s).astype(np.float64), np.nan)

        w0_b, w0_e = _wl(ep_b, sp_b, z8[h]["B"], 0.0), _wl(ep_e, sp_e, z8[h]["E"], 0.0)
        w15_b, w15_e = _wl(ep_b, sp_b, z8[h]["B"], 1.5), _wl(ep_e, sp_e, z8[h]["E"], 1.5)

        def _fit_fold(cut_ts, te_mask):
            cb = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_b) & np.isfinite(z8[h]["B"])
            ce = (ts >= PRE_WARM_START) & (ts < cut_ts) & np.isfinite(y_e) & np.isfinite(z8[h]["E"])
            M_pe = np.vstack([m8[h]["B"][cb][:, pe_idx], m8[h]["E"][ce][:, pe_idx]])
            mu0, sd0 = M_pe.mean(axis=0), np.maximum(M_pe.std(axis=0), 1e-6)
            c0 = LogisticRegression(C=0.02, max_iter=350).fit(np.clip((M_pe - mu0) / sd0, -5, 5), np.concatenate([w0_b[cb], w0_e[ce]]).astype(int))
            M_s = np.vstack([m8[h]["B"][cb][:, c_idx], m8[h]["E"][ce][:, c_idx]])
            mu1, sd1 = M_s.mean(axis=0), np.maximum(M_s.std(axis=0), 1e-6)
            c1 = LogisticRegression(C=0.02, max_iter=350).fit(np.clip((M_s - mu1) / sd1, -5, 5), np.concatenate([w15_b[cb], w15_e[ce]]).astype(int))
            out_r = {}
            for sk in ("B", "E"):
                zt = z8[h][sk][te_mask]
                p0 = np.clip(c0.predict_proba(np.clip((m8[h][sk][te_mask][:, pe_idx] - mu0) / sd0, -5, 5))[:, 1], 0.50, 0.98)
                p1 = np.clip(c1.predict_proba(np.clip((m8[h][sk][te_mask][:, c_idx] - mu1) / sd1, -5, 5))[:, 1], 0.50, 0.98)
                p_b = 0.50 * p0 + 0.50 * p1
                out_r[sk] = (
                    np.where(zt > 0.0, p0, np.where(zt < 0.0, 1.0 - p0, 0.5)),
                    np.where(zt > 0.0, p_b, np.where(zt < 0.0, 1.0 - p_b, 0.5)),
                )
            return out_r

        seed_m = (ts >= OOS_EVAL_START - pd.Timedelta(days=7)) & (ts < OOS_EVAL_START)
        sr = _fit_fold(OOS_EVAL_START - pd.Timedelta(days=7) - pd.Timedelta(minutes=h), seed_m)
        for sk in ("B", "E"):
            v1_seeds["v81"].append(np.maximum(sr[sk][0], 1.0 - sr[sk][0]))
            if h in (10, 30):
                v1_seeds["v82"].append(np.maximum(sr[sk][1], 1.0 - sr[sk][1]))

        p81 = {"B": np.full(int(oos_mask.sum()), np.nan), "E": np.full(int(oos_mask.sum()), np.nan)}
        p82 = {"B": np.full(int(oos_mask.sum()), np.nan), "E": np.full(int(oos_mask.sum()), np.nan)}
        cur = OOS_EVAL_START
        while cur <= OOS_EVAL_END:
            nxt = min(cur + pd.Timedelta(days=14), OOS_EVAL_END + pd.Timedelta(minutes=1))
            bm = (ts >= cur) & (ts < nxt)
            br = bm[oos_mask]
            fr = _fit_fold(cur - pd.Timedelta(minutes=h), bm)
            for sk in ("B", "E"):
                p81[sk][br] = fr[sk][0]
                p82[sk][br] = fr[sk][1]
            cur = nxt
        v1_probs["v81"][h] = p81
        v1_probs["v82"][h] = p82

    def _eval_v1(key: str, horizons, fl: float, td: int, hcap: dict, label: str):
        streams = []
        for h in horizons:
            for sk, sym in (("B", "BTCUSDT"), ("E", "ETHUSDT")):
                p = v1_probs[key][h][sk]
                sgn = np.where(p >= 0.5, 1.0, -1.0)
                ep, sp, vp = v1_targets[h][sk]
                streams.append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": p, "entry_price": ep, "settle_price": sp, "valid_px": vp,
                    "allow_mask": (sgn * np.nan_to_num(sh_oos[sk], nan=0.0)) >= -0.15,
                })
        sd_arr = np.concatenate(v1_seeds[key])
        r1 = simulate_5slot_v82(streams, oos_ts, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=1.0, record_trades=True)
        r28 = simulate_5slot_v82(streams, oos_ts, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=2.8, record_trades=False)
        # Monthly breakdown
        by_m = {}
        for tr in r1["trades"]:
            ym = oos_ts[tr[0]].strftime("%Y-%m")
            by_m.setdefault(ym, [0, 0, 0.0])
            by_m[ym][0] += 1
            by_m[ym][1] += tr[7]
            by_m[ym][2] += (5.0 * tr[8] if tr[7] else -5.0)
        m_str = " | ".join(f"{k}:{v[1]/v[0]*100:.1f}%({v[0]})" for k, v in sorted(by_m.items()))
        print(f"  {label:38s} | n={r1['n']:4d} ({r1['per_day']:4.1f}/d L{r1['long_pct']:4.1f}%) | 0bp:{r1['wr0']:5.2f}% | +1bp:{r1['wrs']:5.2f}% (ROI {r1['rois']:+6.2f}%, {r1['ev_day_s']:+5.1f}U/d) | +2.8bp:{r28['wrs']:5.2f}%", flush=True)
        print(f"     Monthly (+1bp): {m_str}", flush=True)
        return {
            "n": int(r1["n"]), "per_day": round(r1["per_day"], 2), "long_pct": round(r1["long_pct"], 2),
            "wr0": round(r1["wr0"], 2), "wr1": round(r1["wrs"], 2), "wr28": round(r28["wrs"], 2),
            "roi1": round(r1["rois"], 2), "ev_day1": round(r1["ev_day_s"], 2),
            "monthly": {k: {"n": v[0], "wr1": round(v[1]/v[0]*100.0, 2), "pnl1": round(v[2], 2)} for k, v in sorted(by_m.items())},
        }

    v1_v81 = _eval_v1("v81", (10, 30, 60), 0.595, 70, {60: 1, 30: 1}, "VAULT-1 CHAMPION V8.1 (10/30/60m)")
    v1_v82 = _eval_v1("v82", (10, 30),     0.585, 70, {30: 1},        "VAULT-1 CHALLENGER V8.2 (10/30m)")

    # --- GATE 5C: 1m VAULT-2 VIRGIN 17 DAYS (`2026-12-09..2026-12-25`, ZERO EXPOSURE!) ---
    print("\n================ GATE 5C: 1m VAULT-2 VIRGIN OPENING (17 DAYS: 2026-12-09..2026-12-25) ================", flush=True)
    # Concatenate tail of data/cache (>= 2026-11-24 for full 14d macro warmup!) + vault2_data (2026-12-09..2026-12-25)
    warm_cut = pd.Timestamp("2026-11-24 00:00:00", tz="UTC")
    v2_start = pd.Timestamp("2026-12-09 00:00:00", tz="UTC")
    v2_end   = pd.Timestamp("2026-12-25 23:59:00", tz="UTC")

    def _cat_pair(fname: str) -> pd.DataFrame:
        d1 = pd.read_parquet(CACHE_DIR / fname)
        d2 = pd.read_parquet(VAULT2_DIR / fname)
        tcol = "timestamp_utc" if "timestamp_utc" in d1.columns else ("funding_time_utc" if "funding_time_utc" in d1.columns else d1.columns[0])
        d1[tcol] = pd.to_datetime(d1[tcol], utc=True)
        d2[tcol] = pd.to_datetime(d2[tcol], utc=True)
        d1 = d1[d1[tcol] >= warm_cut]
        out = pd.concat([d1, d2], ignore_index=True).sort_values(tcol).drop_duplicates(subset=[tcol]).reset_index(drop=True)
        return out

    b2 = _cat_pair("BTCUSDT_1m.parquet")
    e2 = _cat_pair("ETHUSDT_1m.parquet")
    fb2 = _cat_pair("BTCUSDT_funding.parquet")
    fe2 = _cat_pair("ETHUSDT_funding.parquet")
    mp2 = _cat_pair("multipair_1m.parquet")
    ex2 = _cat_pair("external_spot_1m.parquet")
    s12 = _cat_pair("spot_1s_micro_1m.parquet")
    v72 = _cat_pair("v7_cross_venue_1m.parquet")
    ts2 = pd.DatetimeIndex(b2["timestamp_utc"])

    Xb2_l, mb2, _, _ = build_v8_linear_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe2_l, me2, _, _ = build_v8_linear_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Xb2_g = build_v8_gbdt_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe2_g = build_v8_gbdt_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Mb2_m = build_v8_forward_magnitude_features("BTCUSDT", b2, mb2["sig10"], v72)
    Me2_m = build_v8_forward_magnitude_features("ETHUSDT", e2, me2["sig10"], v72)
    sb2 = mb2["sig10"].values.astype(np.float64)
    se2 = me2["sig10"].values.astype(np.float64)
    ov2_b, ev2_b = build_v8_extra_features("BTCUSDT", b2, e2, pd.Series(sb2, index=b2.index), fb2, ex2, s12, v72)
    ov2_e, ev2_e = build_v8_extra_features("ETHUSDT", e2, b2, pd.Series(se2, index=e2.index), fe2, ex2, s12, v72)
    Xb2_g6 = build_v6_spoof_free_gbdt_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12)
    Xe2_g6 = build_v6_spoof_free_gbdt_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12)

    # Evaluate EXACT exported `live_v8_{10,30,60}m.pkl` (trained <= 2026-12-08!) across [2026-12-02 .. 2026-12-25]
    eval_start_w = pd.Timestamp("2026-12-02 00:00:00", tz="UTC")
    w_mask = ts2 >= eval_start_w
    idx_w = np.flatnonzero(w_mask)
    ts2_w = ts2[w_mask]
    v2_sub_mask = (ts2_w >= v2_start) & (ts2_w <= v2_end)
    seed_sub_mask = ts2_w < v2_start
    print(f"  Vault-2 scoring rows: {len(idx_w):,} (warmup seed: {int(seed_sub_mask.sum()):,}, VIRGIN Vault-2: {int(v2_sub_mask.sum()):,} = {v2_sub_mask.sum()/1440.0:.2f} days)", flush=True)

    # Predict head logits & calibrated probabilities using exact exported bundles!
    z_lin_w, z_nl_w, z_dual_w, std_h_w = {}, {}, {}, {}
    for h in (10, 30, 60):
        mdl = bundles[h]
        hb = mdl.predict_head_logits(Xb2_l[mdl.lin_feature_names].values[idx_w], Xb2_g[mdl.gbdt_feature_names].values[idx_w], "BTCUSDT")
        he = mdl.predict_head_logits(Xe2_l[mdl.lin_feature_names].values[idx_w], Xe2_g[mdl.gbdt_feature_names].values[idx_w], "ETHUSDT")
        zlb, znb, zdb, shb = mdl.combine_components(hb)
        zle, zne, zde, she = mdl.combine_components(he)
        z_lin_w[h] = {"B": zlb, "E": zle}
        z_nl_w[h]  = {"B": znb, "E": zne}
        z_dual_w[h] = {"B": zdb, "E": zde}
        std_h_w[h] = {"B": shb, "E": she}

    z_dual_nw = {h: {sk: z_dual_w[h][sk] / max(bundles[h].z_dual_std, 1e-6) for sk in ("B", "E")} for h in (10, 30, 60)}
    sp_b_w = Xb2_g["sym_spoof_abs10"].values[idx_w] if "sym_spoof_abs10" in Xb2_g.columns else np.zeros(len(idx_w))
    sp_e_w = Xe2_g["sym_spoof_abs10"].values[idx_w] if "sym_spoof_abs10" in Xe2_g.columns else np.zeros(len(idx_w))
    iv_b_w = Xb2_g["sym_v8_iv_rv_ratio"].values[idx_w] if "sym_v8_iv_rv_ratio" in Xb2_g.columns else np.zeros(len(idx_w))
    iv_e_w = Xe2_g["sym_v8_iv_rv_ratio"].values[idx_w] if "sym_v8_iv_rv_ratio" in Xe2_g.columns else np.zeros(len(idx_w))
    ls_b_w = Xb2_g["sym_log_sig10"].values[idx_w] if "sym_log_sig10" in Xb2_g.columns else np.full(len(idx_w), -6.0)
    ls_e_w = Xe2_g["sym_log_sig10"].values[idx_w] if "sym_log_sig10" in Xe2_g.columns else np.full(len(idx_w), -6.0)

    # Vectorized exact mirror-antisymmetric calibrated probs matching `V8SuperEnsemble.predict_calibrated_prob` bit-for-bit!
    v2_probs = {"v81": {}, "v82": {}}
    for h in (10, 30, 60):
        mdl = bundles[h]
        v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
        v2_probs["v81"][h] = {}
        v2_probs["v82"][h] = {}
        for sk, sym, sp_a, iv_a, ls_a, mag_m_x, sig_x in (
            ("B", "BTCUSDT", sp_b_w, iv_b_w, ls_b_w, Mb2_m[idx_w], sb2[idx_w]),
            ("E", "ETHUSDT", sp_e_w, iv_e_w, ls_e_w, Me2_m[idx_w], se2[idx_w]),
        ):
            osk = "E" if sk == "B" else "B"
            zf = z_dual_w[h][sk].copy()
            if h == 10:
                zf = zf + 0.14 * z_dual_w[30][sk] + 0.05 * z_dual_w[60][sk]
            elif h == 30:
                zf = zf + 0.15 * z_dual_w[10][sk] + 0.08 * z_dual_w[60][sk]
            elif h == 60:
                zf = zf + 0.15 * z_dual_w[30][sk]
            epi_m, epi_gap = mdl.epistemic_multiplier(z_lin_w[h][sk], z_nl_w[h][sk])
            vm = mdl.mag_model.vol_multiplier(mag_m_x, sig_x, sym, alpha=v_alpha) if (mdl.mag_model is not None and v_alpha != 0.0) else np.ones(len(idx_w))
            zu = (zf * epi_m * vm) / max(mdl.z_scale_std, 1e-6)
            sgn = np.where(zu > 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)
            fmat = np.column_stack([std_h_w[h][sk][k] for k in mdl.head_weights if k in std_h_w[h][sk]])
            fam_sd = np.std(fmat, axis=1)
            fam_ma = np.abs(np.mean(fmat, axis=1))
            fam_cv = np.clip(fam_sd / (fam_ma + 0.30), 0.0, 5.0)
            fam_ag = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
            pe_mat = np.column_stack([
                abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag,
                np.clip(epi_gap, 0.0, 5.0),
                np.clip(sgn * z_dual_nw[10][sk], -5.0, 5.0),
                np.clip(sgn * z_dual_nw[30][sk], -5.0, 5.0),
                np.clip(sgn * z_dual_nw[h][osk], -5.0, 5.0),
                np.clip(np.nan_to_num(sp_a, nan=0.0), 0.0, 4.0),
            ])
            c_mat = np.column_stack([
                pe_mat,
                np.clip(np.nan_to_num(iv_a, nan=0.0), -2.0, 2.0),
                np.clip(np.nan_to_num(ls_a, nan=-6.0), -10.0, -2.0),
            ])
            clf_pe, mu_pe, sd_pe = mdl.meta_pure_epi
            clf_s, mu_s, sd_s = mdl.meta_slip15
            pw_pe = np.clip(clf_pe.predict_proba(np.clip((pe_mat - mu_pe) / sd_pe, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pw_s  = np.clip(clf_s.predict_proba(np.clip((c_mat - mu_s) / sd_s, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pw_b  = 0.50 * pw_pe + 0.50 * pw_s
            v2_probs["v81"][h][sk] = np.where(np.abs(zu) < 1e-12, 0.5, np.where(zu > 0.0, pw_pe, 1.0 - pw_pe))
            v2_probs["v82"][h][sk] = np.where(np.abs(zu) < 1e-12, 0.5, np.where(zu > 0.0, pw_b, 1.0 - pw_b))

    sh2_v = {
        "B": (0.35 * ov2_b["v8_global4_lead_snr"].values + 0.25 * ov2_b["v8_global7_med_snr"].values + 0.25 * ov2_b["v8_ext_perp_mean_snr"].values + 0.15 * Xb2_g6["prem_gap15_snr"].values)[idx_w][v2_sub_mask],
        "E": (0.35 * ov2_e["v8_global4_lead_snr"].values + 0.25 * ov2_e["v8_global7_med_snr"].values + 0.25 * ov2_e["v8_ext_perp_mean_snr"].values + 0.15 * Xe2_g6["prem_gap15_snr"].values)[idx_w][v2_sub_mask],
    }
    ts2_v = ts2_w[v2_sub_mask]

    def _eval_v2(key: str, horizons, fl: float, td: int, hcap: dict, label: str):
        streams, seeds = [], []
        for h in horizons:
            ep_b, sp_b, vp_b, _, _, _ = make_targets(b2, mb2, h)
            ep_e, sp_e, vp_e, _, _, _ = make_targets(e2, me2, h)
            for sk, sym, ep, sp, vp in (("B", "BTCUSDT", ep_b, sp_b, vp_b), ("E", "ETHUSDT", ep_e, sp_e, vp_e)):
                p_all = v2_probs[key][h][sk]
                p_sd = p_all[seed_sub_mask]
                seeds.append(np.maximum(p_sd, 1.0 - p_sd))
                p_v = p_all[v2_sub_mask]
                sgn = np.where(p_v >= 0.5, 1.0, -1.0)
                streams.append({
                    "symbol": sym, "horizon": h, "payout": PAYOUT_BY_HORIZON[h],
                    "probs": p_v,
                    "entry_price": ep[idx_w][v2_sub_mask],
                    "settle_price": sp[idx_w][v2_sub_mask],
                    "valid_px": vp[idx_w][v2_sub_mask],
                    "allow_mask": (sgn * np.nan_to_num(sh2_v[sk], nan=0.0)) >= -0.15,
                })
        sd_arr = np.concatenate(seeds)
        r1 = simulate_5slot_v82(streams, ts2_v, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=1.0, record_trades=True)
        r28 = simulate_5slot_v82(streams, ts2_v, adaptive_seed_scores=sd_arr, adaptive_window_hours=48, adaptive_min_floor=fl, adaptive_target_daily=td, max_slots_by_horizon=hcap, cross_horizon_cd_min=10, slip_bps=2.8, record_trades=False)
        print(f"  {label:38s} | n={r1['n']:4d} ({r1['per_day']:4.1f}/d L{r1['long_pct']:4.1f}%) | 0bp:{r1['wr0']:5.2f}% | +1bp:{r1['wrs']:5.2f}% (ROI {r1['rois']:+6.2f}%, {r1['ev_day_s']:+5.1f}U/d) | +2.8bp:{r28['wrs']:5.2f}%", flush=True)
        return {
            "n": int(r1["n"]), "per_day": round(r1["per_day"], 2), "long_pct": round(r1["long_pct"], 2),
            "wr0": round(r1["wr0"], 2), "wr1": round(r1["wrs"], 2), "wr28": round(r28["wrs"], 2),
            "roi1": round(r1["rois"], 2), "ev_day1": round(r1["ev_day_s"], 2),
        }

    v2_v81 = _eval_v2("v81", (10, 30, 60), 0.595, 70, {60: 1, 30: 1}, "VAULT-2 CHAMPION V8.1 (10/30/60m)")
    v2_v82 = _eval_v2("v82", (10, 30),     0.585, 70, {30: 1},        "VAULT-2 CHALLENGER V8.2 (10/30m)")

    return {
        "gate_1m_future_diff": float(diff_1m_feat),
        "gate_1m_mirror": gate_1m_sym,
        "vault1_91d": {"v81": v1_v81, "v82": v1_v82},
        "vault2_17d_virgin": {"v81": v2_v81, "v82": v2_v82},
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    mf = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if mf.get("vault_1s_opened") or mf.get("vault_1m_opened"):
        raise RuntimeError("SAFETY LOCK: Blind vaults were already opened once! Refusing second opening.")

    res_1s = open_blind_vault_1s(mf)
    res_1m = open_blind_vaults_1m()

    # Permanently mark vaults opened in manifest (one-shot seal!)
    mf["vault_1s_opened"] = True
    mf["vault_1m_opened"] = True
    mf["opened_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_PATH.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    summary = {"opened_utc": mf["opened_utc"], "vault_1s": res_1s, "vault_1m": res_1m}
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ONE-SHOT DOUBLE-VAULT BLIND OPENING COMPLETE in {time.time()-t0:.1f}s (Saved {RESULTS_PATH}) ===", flush=True)


if __name__ == "__main__":
    main()
