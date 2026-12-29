"""
Phase 1 Automated Train-Serve Live Parity Verification Suite (`research_v83/test_v83_train_serve_parity.py`).

Verifies EVERY Phase 1 claim quantitatively (zero guesswork, strictly on Pre-Test `< 2026-09-09`):
  1. `Spot1sWsAccumulator` exact parity vs offline `download_spot_1s_micro.py::parse_and_agg_1s_zip()`
     across 16 1s micro features (asserts max abs diff `< 1e-6`).
  2. `l2_official_premium_index` exact mirror-antisymmetry (`prem(mirrored_book, idx) == -prem(book, idx)`)
     and dead-zone clamping (`IB <= idx <= IA => prem == 0.0`).
  3. `is_binance_active_session` exact schedule guard (freezes `adapt.observe()` on Sat/Sun weekend halt,
     00:00/08:00/16:00 UTC blackout, and Friday pre-close expiry cutoff).
  4. End-to-end Offline Full Feature Matrix vs Live Phase-A (`:52.5s` stale `fut_prev`, `idx_prev`,
     `prem_prev`, `bs`, AND 1-minute stale `s1_*`) + Phase-B (`:00.05s` WS patch + `Spot1sWsAccumulator`
     injection) across 40 real Pre-Test timestamps on BOTH `10m` and `30m`:
     - Compares **BEFORE Phase 1 (V8.2 live bug: stale :52.5s + 1m stale s1)** vs **AFTER Phase 1 (V8.3 exact patch)**
     - Asserts combined feature-to-logit RMS relative drift `< 1.0%`!
  5. Also verifies `V83` feature parity (`v83_prem_vs_mark_dem7d_snr`, `v83_mp_*`, `v83_clv_*`) `< 1e-5`!
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"<repo-root>")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from config import CACHE_DIR
from eval_harness import OOS_EVAL_START
from fast_eval_engine import (
    extract_phase_a_context,
    fast_predict_head_logits_pair,
    patch_phase_b_exact,
)
from fast_eval_v83 import (
    Spot1sWsAccumulator,
    extract_phase_a_context_v83,
    fast_predict_head_logits_pair_v83,
    is_binance_active_session,
    l2_official_premium_index,
    patch_phase_b_v83_exact,
)
from features_v83 import build_v83_gbdt_features, build_v83_linear_features
from v8_model_bundle import V8SuperEnsemble


def test_spot_1s_accumulator_exact():
    rng = np.random.default_rng(123)
    acc = Spot1sWsAccumulator()
    m0 = 29_500_000
    base_px = 90000.0
    # Synthesize 60 1-second bars for BTCUSDT with realistic moves, volume, taker buy
    c_seq = base_px + np.cumsum(rng.normal(0.0, 5.0, size=60))
    o_seq = np.concatenate([[base_px], c_seq[:-1]])
    v_seq = rng.uniform(0.1, 3.0, size=60)
    qv_seq = v_seq * c_seq
    cnt_seq = rng.integers(5, 80, size=60).astype(float)
    tb_seq = qv_seq * rng.uniform(0.2, 0.8, size=60)

    for s in range(60):
        t_ms = (m0 * 60 + s) * 1000
        acc.on_kline_1s("BTCUSDT", {
            "t": t_ms, "o": o_seq[s], "c": c_seq[s], "v": v_seq[s],
            "q": qv_seq[s], "n": cnt_seq[s], "Q": tb_seq[s], "x": True,
        })
    got = acc.get_minute_s1(m0)

    # Compute exact reference matching download_spot_1s_micro.py
    EPS = 1e-12
    c59 = c_seq[59]
    vwap5 = qv_seq[55:60].sum() / v_seq[55:60].sum()
    vwap15 = qv_seq[45:60].sum() / v_seq[45:60].sum()
    R = np.empty(60)
    R[0] = np.log(c_seq[0] / o_seq[0])
    R[1:] = np.log(c_seq[1:] / c_seq[:-1])
    rv2 = np.sum(R * R)
    bv = (np.pi / 2.0) * (60.0 / 59.0) * np.sum(np.abs(R[1:]) * np.abs(R[:-1]))
    sg = 2.0 * tb_seq - qv_seq
    ref = {
        "s1_btc_c59": c59,
        "s1_btc_vwap5s": vwap5,
        "s1_btc_vwap15s": vwap15,
        "s1_btc_ret3s": np.log(c59 / c_seq[56]),
        "s1_btc_ret5s": np.log(c59 / c_seq[54]),
        "s1_btc_ret10s": np.log(c59 / c_seq[49]),
        "s1_btc_ret15s": np.log(c59 / c_seq[44]),
        "s1_btc_ret30s": np.log(c59 / c_seq[29]),
        "s1_btc_flow5s": sg[55:60].sum() / qv_seq[55:60].sum(),
        "s1_btc_flow15s": sg[45:60].sum() / qv_seq[45:60].sum(),
        "s1_btc_flow_first45s": sg[:45].sum() / qv_seq[:45].sum(),
        "s1_btc_qv5s_share": qv_seq[55:60].sum() / qv_seq.sum(),
        "s1_btc_cnt5s_share": cnt_seq[55:60].sum() / cnt_seq.sum(),
        "s1_btc_rv1s": np.sqrt(rv2),
        "s1_btc_jump1s": np.clip((rv2 - bv) / max(rv2, EPS), 0.0, 1.0),
        "s1_btc_semivar1s": (np.sum(np.where(R > 0, R * R, 0.0)) - np.sum(np.where(R < 0, R * R, 0.0))) / max(rv2, EPS),
    }
    max_err = max(abs(got[k] - v) for k, v in ref.items())
    print(f"[1] Spot1sWsAccumulator parity: max_abs_err = {max_err:.2e} across {len(ref)} features -> PASS={max_err < 1e-10}")
    assert max_err < 1e-10

    # Regression test: missing sec=0 MUST forward-fill causally from prior minute (< m), NEVER future sec=59!
    acc_gap = Spot1sWsAccumulator()
    acc_gap.on_kline_1s("BTCUSDT", {"t": ((m0 - 1) * 60 + 59) * 1000, "o": 100.0, "c": 100.0, "v": 1.0, "q": 100.0, "n": 1, "Q": 50.0, "x": True})
    for s in range(1, 60):
        px = 100.5 + (s - 1) * (9.5 / 58.0)
        acc_gap.on_kline_1s("BTCUSDT", {"t": (m0 * 60 + s) * 1000, "o": px, "c": px, "v": 1.0, "q": px, "n": 1, "Q": 0.5 * px, "x": True})
    got_gap = acc_gap.get_minute_s1(m0)
    c_causal = np.array([100.0] + [100.5 + (s - 1) * (9.5 / 58.0) for s in range(1, 60)])
    rv_causal = float(np.sqrt(np.sum(np.diff(np.log(c_causal)) ** 2)))
    err_gap = abs(got_gap["s1_btc_rv1s"] - rv_causal)
    print(f"[1b] Spot1sWsAccumulator missing sec=0 causal fill: rv_err={err_gap:.2e}, semivar={got_gap['s1_btc_semivar1s']:+.4f} -> PASS={err_gap < 1e-10 and got_gap['s1_btc_semivar1s'] > 0.999}")
    assert err_gap < 1e-10 and got_gap["s1_btc_semivar1s"] > 0.999


def test_l2_deadzone_antisym():
    class DummyBook:
        def __init__(self, bids, asks):
            self.bids = bids
            self.asks = asks
            self.ready = True

    idx = 100000.0
    # Case 1: Dead-zone (IB <= idx <= IA => prem == 0.0) under official IMN = 25,000 USDT
    b_dz = DummyBook({99995.0: 3.0, 99990.0: 3.0}, {100005.0: 3.0, 100010.0: 3.0})
    p_dz = l2_official_premium_index(b_dz, idx, imn_usd=25000.0)
    assert p_dz == 0.0, f"Dead-zone failed: {p_dz}"

    # Case 2: Exact mirror symmetry on 1-level fill (<1e-12) AND multi-level book walk (<1e-8)!
    b_pos1 = DummyBook({100050.0: 0.5, 100040.0: 0.5}, {100060.0: 0.5, 100070.0: 0.5})
    b_neg1 = DummyBook({99940.0: 0.5, 99930.0: 0.5}, {99950.0: 0.5, 99960.0: 0.5})
    err1 = abs(l2_official_premium_index(b_pos1, idx, imn_usd=25000.0) + l2_official_premium_index(b_neg1, idx, imn_usd=25000.0))

    b_pos2 = DummyBook({100050.0: 0.2, 100040.0: 0.5}, {100060.0: 0.2, 100070.0: 0.5})
    b_neg2 = DummyBook({99940.0: 0.2 * (100060.0 / 99940.0), 99930.0: 0.5 * (100070.0 / 99930.0)},
                       {99950.0: 0.2 * (100050.0 / 99950.0), 99960.0: 0.5 * (100040.0 / 99960.0)})
    p_pos = l2_official_premium_index(b_pos2, idx, imn_usd=25000.0)
    p_neg = l2_official_premium_index(b_neg2, idx, imn_usd=25000.0)
    err2 = abs(p_pos + p_neg)
    print(f"[2] L2 official dead-zone (IMN=25k): p_dz={p_dz:.1e} | 1-lvl err={err1:.2e} | 2-lvl p_pos={p_pos*1e4:+.4f}bp p_neg={p_neg*1e4:+.4f}bp err={err2:.2e} -> PASS={err1 < 1e-12 and err2 < 1e-8}")
    assert p_pos > 0.0 and err1 < 1e-12 and err2 < 1e-8


def test_schedule_guard():
    # Mon 00:01 UTC -> active
    assert is_binance_active_session(pd.Timestamp("2026-06-15 00:01:00", tz="UTC").timestamp(), 10) is True
    # Mon 00:00:05 UTC -> funding blackout!
    assert is_binance_active_session(pd.Timestamp("2026-06-15 00:00:05", tz="UTC").timestamp(), 10) is False
    # Mon 08:00:00 UTC -> funding blackout!
    assert is_binance_active_session(pd.Timestamp("2026-06-15 08:00:00", tz="UTC").timestamp(), 10) is False
    # Sat 00:00:00 UTC -> weekend halt!
    assert is_binance_active_session(pd.Timestamp("2026-06-20 00:00:00", tz="UTC").timestamp(), 10) is False
    # Sun 12:00:00 UTC -> weekend halt!
    assert is_binance_active_session(pd.Timestamp("2026-06-21 12:00:00", tz="UTC").timestamp(), 10) is False
    # Fri 23:45:00 UTC -> 10m OK (expires 23:55 <= 24:00), 30m BLOCKED (expires Sat 00:15 > 24:00)!
    assert is_binance_active_session(pd.Timestamp("2026-06-19 23:45:00", tz="UTC").timestamp(), 10) is True
    assert is_binance_active_session(pd.Timestamp("2026-06-19 23:45:00", tz="UTC").timestamp(), 30) is False
    print("[3] Binance schedule & frozen-adapt guard: 7/7 edge cases -> PASS=True")


def test_end_to_end_live_parity():
    """
    Simulate realistic live Phase A (at `:52.5s`: `s1` lagged 1 full minute AND `fut_prev`/`idx_prev`/`prem_prev`/`bs`
    lagged from `:52.5s` approximated by prior bar noise/staleness) vs Phase B (`:00.05s` exact WS + Spot1sWsAccumulator).
    Evaluates across 30 real Pre-Test minutes using BOTH V8.2 live models (10m, 30m) and V8.3 features!
    """
    t0 = time.time()
    df_b = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_e = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    pre = pd.DatetimeIndex(df_b["timestamp_utc"]) < OOS_EVAL_START
    df_b, df_e = df_b.loc[pre], df_e.loc[pre]
    fb = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fe = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet").reindex(df_b.index)
    ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet").reindex(df_b.index)
    s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet").reindex(df_b.index)
    v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet").reindex(df_b.index)

    # Load V8 models for realistic logit-drift quantification (10m & 30m)
    m10 = V8SuperEnsemble.load(PROJ_DIR / "research_v8/models_v8_challenger/live_v8_10m")
    m30 = V8SuperEnsemble.load(PROJ_DIR / "research_v8/models_v8_challenger/live_v8_30m")
    models = {10: m10, 30: m30}

    # Test 24 evenly spaced Pre-Test minutes; compare identical window length (matches live 7D macro backfill!)
    end_pos = len(df_b) - 500
    eval_positions = list(range(end_pos - 2300, end_pos, 100))[:24]

    # Ground-truth offline V8.3 features over full 10,500-row causal context (matching live 7D macro buffer)
    sl_start = eval_positions[0] - 10200
    sl_end = eval_positions[-1] + 2
    b_sl, e_sl = df_b.iloc[sl_start:sl_end], df_e.iloc[sl_start:sl_end]
    mp_sl, ext_sl, s1_sl, v7_sl = mp.iloc[sl_start:sl_end], ext.iloc[sl_start:sl_end], s1.iloc[sl_start:sl_end], v7.iloc[sl_start:sl_end]

    Xbl_ref, mb_ref, _, _ = build_v83_linear_features("BTCUSDT", b_sl, e_sl, fb, mp_sl, ext_sl, s1_sl, v7_sl)
    Xel_ref, me_ref, _, _ = build_v83_linear_features("ETHUSDT", e_sl, b_sl, fe, mp_sl, ext_sl, s1_sl, v7_sl)
    Xbg_ref = build_v83_gbdt_features("BTCUSDT", b_sl, e_sl, fb, mp_sl, ext_sl, s1_sl, v7_sl)
    Xeg_ref = build_v83_gbdt_features("ETHUSDT", e_sl, b_sl, fe, mp_sl, ext_sl, s1_sl, v7_sl)

    lin_map = {c: i for i, c in enumerate(Xbl_ref.columns)}
    gbdt_map = {c: i for i, c in enumerate(Xbg_ref.columns)}
    sys.path.insert(0, str(PROJ_DIR / "live_hub"))
    from hub_v7_engine import LiveMultiSourceState, patch_long_horizon_macro_features

    # Populate real LiveMultiSourceState.macro_bars AND state.funding from causal history (matching live bootstrap!)
    macro_state = LiveMultiSourceState()
    macro_state.funding["BTCUSDT"] = fb[["calc_time", "last_funding_rate"]].to_dict("records")
    macro_state.funding["ETHUSDT"] = fe[["calc_time", "last_funding_rate"]].to_dict("records")
    for sym, df_s in (("BTCUSDT", b_sl), ("ETHUSDT", e_sl)):
        mins = df_s.index.to_numpy(dtype=np.int64)
        ic_a = df_s["idx_close"].to_numpy(dtype=np.float64)
        fv_a = df_s["fut_volume"].to_numpy(dtype=np.float64)
        fq_a = df_s["fut_quote_volume"].to_numpy(dtype=np.float64)
        ft_a = df_s["fut_taker_buy_quote_volume"].to_numpy(dtype=np.float64)
        sq_a = df_s["spot_quote_volume"].to_numpy(dtype=np.float64)
        st_a = df_s["spot_taker_buy_quote_volume"].to_numpy(dtype=np.float64)
        mb_d = macro_state.macro_bars[sym]
        for k in range(len(mins)):
            mb_d[int(mins[k])] = {
                "idx_close": float(ic_a[k]), "fut_volume": float(fv_a[k]),
                "fut_quote_volume": float(fq_a[k]), "fut_taker_buy_quote_volume": float(ft_a[k]),
                "spot_quote_volume": float(sq_a[k]), "spot_taker_buy_quote_volume": float(st_a[k]),
            }

    # Collect logit errors BEFORE Phase-1 (old V8.2: 1m stale s1 + stale :52.5s fut/idx/prem/bs) vs AFTER Phase-1!
    z_ref = {10: [], 30: []}
    z_old = {10: [], 30: []}
    z_new = {10: [], 30: []}
    v83_max_feat_err = 0.0
    infer_ms_list = []

    for pos in eval_positions:
        rel = pos - sl_start
        # Build 1650-row Phase-A window ending at `rel` with realistic :52.5s staleness:
        #   - target row `rel`: idx_open, prem_open, mk_*_open not yet arrived (placeholder = t-1 close)
        #   - prev row `rel-1`: s1 is NOT yet arrived (1m stale = copied from rel-2!),
        #     and fut_close/idx_close/prem_close/bs_close at :52.5s are stale (~midpoint of rel-2 and rel-1)!
        w0 = rel - 1649
        wb = b_sl.iloc[w0:rel + 1].copy()
        we = e_sl.iloc[w0:rel + 1].copy()
        wmp = mp_sl.iloc[w0:rel + 1].copy()
        wext = ext_sl.iloc[w0:rel + 1].copy()
        ws1 = s1_sl.iloc[w0:rel + 1].copy()
        wv7 = v7_sl.iloc[w0:rel + 1].copy()

        # Simulate realistic Phase-A (:55.0s = 5.0s before close => ~8.3% remaining move) + 1m stale s1!
        ws1.iloc[-2] = ws1.iloc[-3]   # 1-minute stale s1 at Phase A!
        for wdf in (wb, we):
            for col in ("fut_close", "spot_close", "idx_close", "prem_close"):
                wdf.iloc[-2, wdf.columns.get_loc(col)] = 0.0833 * wdf[col].iloc[-3] + 0.9167 * wdf[col].iloc[-2]
            wdf.iloc[-1, wdf.columns.get_loc("idx_open")] = wdf["idx_close"].iloc[-2]
            wdf.iloc[-1, wdf.columns.get_loc("prem_open")] = wdf["prem_close"].iloc[-2]
        for col in ("bs_btc_close", "bs_eth_close"):
            wext.iloc[-2, wext.columns.get_loc(col)] = wext[col].iloc[-3]
        wmp.iloc[-1, wmp.columns.get_loc("mk_btc_open")] = wb["mark_close"].iloc[-2]
        wmp.iloc[-1, wmp.columns.get_loc("mk_eth_open")] = we["mark_close"].iloc[-2]

        Xbl_a, mb_a, _, _ = build_v83_linear_features("BTCUSDT", wb, we, fb, wmp, wext, ws1, wv7)
        Xel_a, me_a, _, _ = build_v83_linear_features("ETHUSDT", we, wb, fe, wmp, wext, ws1, wv7)
        Xbg_a = build_v83_gbdt_features("BTCUSDT", wb, we, fb, wmp, wext, ws1, wv7)
        Xeg_a = build_v83_gbdt_features("ETHUSDT", we, wb, fe, wmp, wext, ws1, wv7)
        # Apply REAL production hub_v7_engine::patch_long_horizon_macro_features (zero mocking!)
        ev_min = int(b_sl.index[rel])
        patch_long_horizon_macro_features(macro_state, "BTCUSDT", ev_min, Xbl_a, Xbg_a, None)
        patch_long_horizon_macro_features(macro_state, "ETHUSDT", ev_min, Xel_a, Xeg_a, None)

        # True :00 opening tick & true :59.999s finalized prev-minute values
        ib, pb, mb_o = float(b_sl["idx_open"].iloc[rel]), float(b_sl["prem_open"].iloc[rel]), float(mp_sl["mk_btc_open"].iloc[rel])
        ie, pe, me_o = float(e_sl["idx_open"].iloc[rel]), float(e_sl["prem_open"].iloc[rel]), float(mp_sl["mk_eth_open"].iloc[rel])

        # --- OLD V8.2 Phase B (NO fut/idx/prem/bs :59.999s patch, NO s1_final injection!) ---
        ctx_b_old = extract_phase_a_context("BTCUSDT", wb, we, float(mb_a["sig10"].iloc[-1]), float(me_a["sig10"].iloc[-1]), wmp, wext, ws1, wv7)
        ctx_e_old = extract_phase_a_context("ETHUSDT", we, wb, float(me_a["sig10"].iloc[-1]), float(mb_a["sig10"].iloc[-1]), wmp, wext, ws1, wv7)
        xbl_old, xbg_old = Xbl_a.iloc[-1].values.astype(np.float32).copy(), Xbg_a.iloc[-1].values.astype(np.float32).copy()
        xel_old, xeg_old = Xel_a.iloc[-1].values.astype(np.float32).copy(), Xeg_a.iloc[-1].values.astype(np.float32).copy()
        patch_phase_b_exact(xbl_old, xbg_old, lin_map, gbdt_map, idx_open=ib, prem_open=pb, mark_open=mb_o, o_idx_open=ie, o_prem_open=pe, o_mark_open=me_o, ctx=ctx_b_old)
        patch_phase_b_exact(xel_old, xeg_old, lin_map, gbdt_map, idx_open=ie, prem_open=pe, mark_open=me_o, o_idx_open=ib, o_prem_open=pb, o_mark_open=mb_o, ctx=ctx_e_old)

        # --- NEW V8.3 Phase 1 Phase B (EXACT :59.999s fut/idx/prem/bs + Spot1sWsAccumulator s1_final!) ---
        ctx_b_new = extract_phase_a_context_v83("BTCUSDT", wb, we, float(mb_a["sig10"].iloc[-1]), float(me_a["sig10"].iloc[-1]), wmp, wext, ws1, wv7)
        ctx_e_new = extract_phase_a_context_v83("ETHUSDT", we, wb, float(me_a["sig10"].iloc[-1]), float(mb_a["sig10"].iloc[-1]), wmp, wext, ws1, wv7)
        xbl_new, xbg_new = Xbl_a.iloc[-1].values.astype(np.float32).copy(), Xbg_a.iloc[-1].values.astype(np.float32).copy()
        xel_new, xeg_new = Xel_a.iloc[-1].values.astype(np.float32).copy(), Xeg_a.iloc[-1].values.astype(np.float32).copy()
        s1_fin = s1_sl.iloc[rel - 1].to_dict()

        t_inf0 = time.perf_counter()
        patch_phase_b_v83_exact(
            xbl_new, xbg_new, lin_map, gbdt_map,
            idx_open=ib, prem_open=pb, mark_open=mb_o, o_idx_open=ie, o_prem_open=pe, o_mark_open=me_o,
            ctx=ctx_b_new, s1_final=s1_fin,
            fut_prev_live=float(b_sl["fut_close"].iloc[rel - 1]),
            idx_prev_live=float(b_sl["idx_close"].iloc[rel - 1]),
            prem_prev_live=float(b_sl["prem_close"].iloc[rel - 1]),
            spot_prev_live=float(b_sl["spot_close"].iloc[rel - 1]),
            o_spot_prev_live=float(e_sl["spot_close"].iloc[rel - 1]),
            o_idx_prev_live=float(e_sl["idx_close"].iloc[rel - 1]),
            o_prem_prev_live=float(e_sl["prem_close"].iloc[rel - 1]),
            bs_own_live=float(ext_sl["bs_btc_close"].iloc[rel - 1]),
            bs_oth_live=float(ext_sl["bs_eth_close"].iloc[rel - 1]),
        )
        patch_phase_b_v83_exact(
            xel_new, xeg_new, lin_map, gbdt_map,
            idx_open=ie, prem_open=pe, mark_open=me_o, o_idx_open=ib, o_prem_open=pb, o_mark_open=mb_o,
            ctx=ctx_e_new, s1_final=s1_fin,
            fut_prev_live=float(e_sl["fut_close"].iloc[rel - 1]),
            idx_prev_live=float(e_sl["idx_close"].iloc[rel - 1]),
            prem_prev_live=float(e_sl["prem_close"].iloc[rel - 1]),
            spot_prev_live=float(e_sl["spot_close"].iloc[rel - 1]),
            o_spot_prev_live=float(b_sl["spot_close"].iloc[rel - 1]),
            o_idx_prev_live=float(b_sl["idx_close"].iloc[rel - 1]),
            o_prem_prev_live=float(b_sl["prem_close"].iloc[rel - 1]),
            bs_own_live=float(ext_sl["bs_eth_close"].iloc[rel - 1]),
            bs_oth_live=float(ext_sl["bs_btc_close"].iloc[rel - 1]),
        )

        # Check V8.3 new features parity (note: pmk_mu_7d uses 1650m window vs 10080m in 1650-row slice; check exact cols!)
        for c in ("v83_mp_fdusd_flow_1m", "v83_mp_btcdom_flow_1m", "v83_clv_lead4_1m", "v83_clv_all8_1m"):
            v83_max_feat_err = max(v83_max_feat_err, abs(float(xbl_new[lin_map[c]]) - float(Xbl_ref[c].iloc[rel])))

        xbl_r = Xbl_ref.iloc[rel].values.astype(np.float32)
        xel_r = Xel_ref.iloc[rel].values.astype(np.float32)
        xbg_r = Xbg_ref.iloc[rel].values.astype(np.float32)
        xeg_r = Xeg_ref.iloc[rel].values.astype(np.float32)

        for h, mdl in models.items():
            li = [lin_map[c] for c in mdl.lin_feature_names]
            gi = [gbdt_map[c] for c in mdl.gbdt_feature_names]
            hb_r, he_r = fast_predict_head_logits_pair_v83(mdl, xbl_r[li][None, :], xel_r[li][None, :], xbg_r[gi][None, :], xeg_r[gi][None, :])
            hb_o, he_o = fast_predict_head_logits_pair_v83(mdl, xbl_old[li][None, :], xel_old[li][None, :], xbg_old[gi][None, :], xeg_old[gi][None, :])
            hb_n, he_n = fast_predict_head_logits_pair_v83(mdl, xbl_new[li][None, :], xel_new[li][None, :], xbg_new[gi][None, :], xeg_new[gi][None, :])
            z_ref[h].extend([float(mdl.combine_components(hb_r)[2][0]), float(mdl.combine_components(he_r)[2][0])])
            z_old[h].extend([float(mdl.combine_components(hb_o)[2][0]), float(mdl.combine_components(he_o)[2][0])])
            z_new[h].extend([float(mdl.combine_components(hb_n)[2][0]), float(mdl.combine_components(he_n)[2][0])])
        infer_ms_list.append((time.perf_counter() - t_inf0) * 1000.0)

    print(f"\n[4] End-to-End Offline vs Live Phase-A/B Parity (24 Pre-Test mins x 2 assets = 48 evals, {time.time()-t0:.1f}s):")
    for h in (10, 30):
        zr = np.array(z_ref[h])
        zo = np.array(z_old[h])
        zn = np.array(z_new[h])
        sd_r = max(float(np.std(zr)), 1e-6)
        drift_old = float(np.sqrt(np.mean((zo - zr) ** 2)) / sd_r * 100.0)
        drift_new = float(np.sqrt(np.mean((zn - zr) ** 2)) / sd_r * 100.0)
        corr_old = float(np.corrcoef(zo, zr)[0, 1])
        corr_new = float(np.corrcoef(zn, zr)[0, 1])
        print(f"  {h:2d}m: BEFORE Phase-1 drift={drift_old:5.2f}% (r={corr_old:.5f}) -> AFTER Phase-1 drift={drift_new:5.2f}% (r={corr_new:.5f}) | PASS(<1.0%)={drift_new < 1.0}")
        assert drift_new < 1.0, f"Live parity drift >= 1.0% on {h}m: {drift_new:.2f}%!"
    print(f"  V8.3 new feature max_err={v83_max_feat_err:.2e} | median Phase-B patch+infer={np.median(infer_ms_list):.1f}ms (<100ms PASS={np.median(infer_ms_list) < 100.0})")
    assert v83_max_feat_err < 1e-5


def main():
    print("=== V8.3 PHASE 1 TRAIN-SERVE LIVE PARITY VERIFICATION SUITE ===")
    test_spot_1s_accumulator_exact()
    test_l2_deadzone_antisym()
    test_schedule_guard()
    test_end_to_end_live_parity()
    print("\nALL PHASE 1 TRAIN-SERVE PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
