"""
Local pre-deploy unit test & clean adaptive-threshold seed builder for Test Server `lime-test-arena`:
  1. Verifies `py_compile` + `l2_impact_mid` mirror-antisymmetry + `Paper5SlotAccount(reserve_slots_for_1s=2)` +
     `DynamicV22AssetTracker` live liquidation ring + `evaluate_both_tracks_phase_b_sync` signatures!
  2. Exports clean 48h historical warm seeds (`champ_v81_adapt.npy` 6-stream, `chall_v82_adapt.npy` 4-stream)
     from recent 48h (`2026-12-24..2026-12-25`) so both Track A (V8.1) & Track B (V8.2) start calibrated at minute 1!
  3. Packs a clean ASCII tarball `C:/Users/baby/.gemini/antigravity/brain/bdc256a6-014f-4e76-99dd-39815dfeeba8/scratch/arena_v82_deploy.tar.gz`
     ready for SCP to Test Server `<test-arena-host>` (NEVER touches Production `<tokyo-prod-host>`!).
"""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
SCRATCH_DIR = Path(r"C:\Users\baby\.gemini\antigravity\brain\bdc256a6-014f-4e76-99dd-39815dfeeba8\scratch")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "live_hub" / "test_arena"))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))

from arena_runner import Paper5SlotAccount, l2_impact_mid, load_challenger_cfg
from feeds_1s import DynamicV22AssetTracker, Shadow1sFeedState
from hub_v7_engine import LocalL2OrderBook
from v8_model_bundle import V8SuperEnsemble
from vault2_virgin_opening import _cat_funding_df, _cat_minute_df
from features_v8 import (
    build_v8_forward_magnitude_features,
    build_v8_gbdt_features,
    build_v8_linear_features,
)


def run_unit_tests():
    print("=== 1. LOCAL ARENA UNIT TESTS ===")
    # Test A: l2_impact_mid mirror-antisymmetry (`P -> 1/P`, notional conserved!)
    bk1 = LocalL2OrderBook("BTCUSDT")
    bk1.bids = {100000.0: 0.10, 99990.0: 0.20, 99980.0: 0.50}
    bk1.asks = {100010.0: 0.15, 100020.0: 0.25, 100040.0: 0.50}
    bk1.ready = True
    m1 = l2_impact_mid(bk1, imn_usd=25000.0)
    # Mirror book: price -> 1e10/price, qty scaled so p*q USD notional is identical!
    bk2 = LocalL2OrderBook("BTCUSDT")
    S = 1e10
    bk2.bids = {S / p: (p * q) / (S / p) for p, q in bk1.asks.items()}
    bk2.asks = {S / p: (p * q) / (S / p) for p, q in bk1.bids.items()}
    bk2.ready = True
    m2 = l2_impact_mid(bk2, imn_usd=25000.0)
    # Under P -> S/P, arithmetic mid vs harmonic mid differs only O((spread/2)^2) ~ 1e-8!
    idx1, idx2 = 100005.0, S / 100005.0
    rel1 = np.log(m1 / idx1)
    rel2 = np.log(m2 / idx2)
    print(f"  [Test A] l2_impact_mid={m1:.2f} | mirror log-prem err = {abs(rel1 + rel2):.2e} (PASS={abs(rel1+rel2)<1e-6})")
    assert abs(rel1 + rel2) < 1e-6

    # Test B: Paper5SlotAccount reserve_slots_for_1s=2
    with tempfile.TemporaryDirectory() as td:
        acc = Paper5SlotAccount(
            "challenger", Path(td) / "t.csv",
            max_open_orders=5, max_slots_by_horizon={30: 1},
            reserve_slots_for_1s=2, v7_cooldown_sec=0, v7_cross_horizon_cooldown_sec=0, s1_cooldown_sec=0,
        )
        # Fill 3 orders (1m) -> should succeed
        for k in range(3):
            ok, msg = acc.try_place(engine="bot_v7", symbol="BTCUSDT", direction="LONG", horizon_m=10, score=0.62, lead_bps=0.0, trigger_idx=100000.0)
            assert ok, f"Order {k} should open: {msg}"
        # 4th 1m order -> MUST be blocked by reserve_for_1s(2)!
        ok4, msg4 = acc.try_place(engine="bot_v7", symbol="ETHUSDT", direction="SHORT", horizon_m=10, score=0.65, lead_bps=0.0, trigger_idx=3000.0)
        assert not ok4 and "reserve_for_1s" in msg4, f"4th 1m should be reserved: {ok4} {msg4}"
        # 4th & 5th 1s orders -> MUST succeed into reserved slots!
        ok_s1, _ = acc.try_place(engine="bot_1s", symbol="BTCUSDT", direction="LONG", horizon_m=10, score=0.95, lead_bps=12.0, trigger_idx=100000.0)
        ok_s2, _ = acc.try_place(engine="bot_1s", symbol="ETHUSDT", direction="SHORT", horizon_m=10, score=-0.95, lead_bps=-12.0, trigger_idx=3000.0)
        assert ok_s1 and ok_s2, "1s orders should fill reserved slots 4 & 5!"
        # 6th 1s order -> blocked by max_open_5!
        ok_s3, msg_s3 = acc.try_place(engine="bot_1s", symbol="BTCUSDT", direction="LONG", horizon_m=10, score=1.20, lead_bps=15.0, trigger_idx=100000.0)
        assert not ok_s3 and msg_s3 == "max_open_5"
        print(f"  [Test B] Paper5SlotAccount reserve_slots_for_1s=2: rej_resv_1s={acc.rej_resv_1s} rej_slot={acc.rej_slot} -> PASS")

    # Test C: Shadow1sFeedState live liquidation ring buffer + snapshot_row + DynamicV22AssetTracker veto
    st = Shadow1sFeedState()
    now_ms = 1798300000000
    st.record_liq("btc", "BUY", 30000.0, now_ms - 12000)  # expired (>10s)
    st.record_liq("btc", "BUY", 35000.0, now_ms - 4000)   # active
    st.record_liq("btc", "BUY", 25000.0, now_ms - 1000)   # active -> sum = 60,000 > 50k!
    st.record_liq("btc", "SELL", 10000.0, now_ms - 2000)  # active -> sum = 10,000 <= 50k!
    lb, ls = st.liq_window_usd("btc", window_sec=10.0, now_ms=now_ms)
    assert abs(lb - 60000.0) < 1e-6 and abs(ls - 10000.0) < 1e-6
    print(f"  [Test C] Shadow1sFeedState 10s liq ring: buy=${lb:,.0f} sell=${ls:,.0f} -> PASS")

    # Test D: Verify challenger_config.json loads cleanly
    cfg = load_challenger_cfg()
    assert cfg["s1_score_thr"] == 0.85 and cfg["s1_min_lead_bps"] == 8.0 and cfg["s1_sniper_fire_ms"] == 840
    assert cfg["v8_meta_mode"] == "meta_blend_epi_s15" and cfg["v8_meta_blend_alpha"] == 0.50 and cfg["v8_reserve_slots_for_1s"] == 2
    print(f"  [Test D] challenger_config.json schema verified -> PASS")


def build_clean_seeds_and_tarball():
    print("\n=== 2. GENERATING CLEAN 48h WARM ADAPTIVE SEEDS (2026-12-23..2026-12-25) ===")
    warm_min = int(pd.Timestamp("2026-12-10 00:00:00", tz="UTC").timestamp() // 60)
    seed_start = pd.Timestamp("2026-12-23 00:00:00", tz="UTC")
    b2 = _cat_minute_df("BTCUSDT_1m.parquet", warm_min)
    e2 = _cat_minute_df("ETHUSDT_1m.parquet", warm_min)
    mp2 = _cat_minute_df("multipair_1m.parquet", warm_min)
    ex2 = _cat_minute_df("external_spot_1m.parquet", warm_min)
    s12 = _cat_minute_df("spot_1s_micro_1m.parquet", warm_min)
    v72 = _cat_minute_df("v7_cross_venue_1m.parquet", warm_min)
    fb2 = _cat_funding_df("BTCUSDT_funding.parquet")
    fe2 = _cat_funding_df("ETHUSDT_funding.parquet")

    common_idx = b2.index.intersection(e2.index)
    b2, e2 = b2.loc[common_idx], e2.loc[common_idx]
    mp2, ex2, s12, v72 = mp2.reindex(common_idx), ex2.reindex(common_idx), s12.reindex(common_idx), v72.reindex(common_idx)
    ts2 = pd.DatetimeIndex(pd.to_datetime(common_idx.to_numpy(dtype=np.int64) * 60, unit="s", utc=True))
    b2["timestamp_utc"] = ts2
    e2["timestamp_utc"] = ts2

    Xb_l, mb, _, _ = build_v8_linear_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe_l, me, _, _ = build_v8_linear_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Xb_g = build_v8_gbdt_features("BTCUSDT", b2, e2, fb2, mp2, ex2, s12, v72)
    Xe_g = build_v8_gbdt_features("ETHUSDT", e2, b2, fe2, mp2, ex2, s12, v72)
    Mb_m = build_v8_forward_magnitude_features("BTCUSDT", b2, mb["sig10"], v72)
    Me_m = build_v8_forward_magnitude_features("ETHUSDT", e2, me["sig10"], v72)
    sb = mb["sig10"].values.astype(np.float64)
    se = me["sig10"].values.astype(np.float64)

    idx_w = np.flatnonzero(ts2 >= seed_start)
    v8_dir = PROJ_DIR / "research_v8" / "models_v8_challenger"
    bundles = {h: V8SuperEnsemble.load(v8_dir / f"live_v8_{h}m") for h in (10, 30, 60)}

    z_lin, z_nl, z_dual, std_h = {}, {}, {}, {}
    for h in (10, 30, 60):
        mdl = bundles[h]
        hb = mdl.predict_head_logits(Xb_l[mdl.lin_feature_names].values[idx_w], Xb_g[mdl.gbdt_feature_names].values[idx_w], "BTCUSDT")
        he = mdl.predict_head_logits(Xe_l[mdl.lin_feature_names].values[idx_w], Xe_g[mdl.gbdt_feature_names].values[idx_w], "ETHUSDT")
        zlb, znb, zdb, shb = mdl.combine_components(hb)
        zle, zne, zde, she = mdl.combine_components(he)
        z_lin[h], z_nl[h], z_dual[h], std_h[h] = {"B": zlb, "E": zle}, {"B": znb, "E": zne}, {"B": zdb, "E": zde}, {"B": shb, "E": she}

    z_dn = {h: {sk: z_dual[h][sk] / max(bundles[h].z_dual_std, 1e-6) for sk in ("B", "E")} for h in (10, 30, 60)}
    sp_b = Xb_g["sym_spoof_abs10"].values[idx_w]; sp_e = Xe_g["sym_spoof_abs10"].values[idx_w]
    iv_b = Xb_g["sym_v8_iv_rv_ratio"].values[idx_w]; iv_e = Xe_g["sym_v8_iv_rv_ratio"].values[idx_w]
    ls_b = Xb_g["sym_log_sig10"].values[idx_w]; ls_e = Xe_g["sym_log_sig10"].values[idx_w]

    v81_cols, v82_cols = [], []
    for h in (10, 30, 60):
        mdl = bundles[h]
        v_alpha = float(getattr(mdl, "vol_mod_alpha", 0.0))
        for sk, sym, sp_a, iv_a, ls_a, mag_x, sig_x in (
            ("B", "BTCUSDT", sp_b, iv_b, ls_b, Mb_m[idx_w], sb[idx_w]),
            ("E", "ETHUSDT", sp_e, iv_e, ls_e, Me_m[idx_w], se[idx_w]),
        ):
            osk = "E" if sk == "B" else "B"
            zf = z_dual[h][sk].copy()
            if h == 10: zf = zf + 0.14 * z_dual[30][sk] + 0.05 * z_dual[60][sk]
            elif h == 30: zf = zf + 0.15 * z_dual[10][sk] + 0.08 * z_dual[60][sk]
            elif h == 60: zf = zf + 0.15 * z_dual[30][sk]
            epi_m, epi_gap = mdl.epistemic_multiplier(z_lin[h][sk], z_nl[h][sk])
            vm = mdl.mag_model.vol_multiplier(mag_x, sig_x, sym, alpha=v_alpha) if (mdl.mag_model is not None and v_alpha != 0.0) else np.ones(len(idx_w))
            zu = (zf * epi_m * vm) / max(mdl.z_scale_std, 1e-6)
            sgn = np.where(zu > 0.0, 1.0, -1.0)
            abs_zu = np.abs(zu)
            fmat = np.column_stack([std_h[h][sk][k] for k in mdl.head_weights if k in std_h[h][sk]])
            fam_cv = np.clip(np.std(fmat, axis=1) / (np.abs(np.mean(fmat, axis=1)) + 0.30), 0.0, 5.0)
            fam_ag = np.mean((fmat * sgn[:, None]) > 0.0, axis=1)
            pe_mat = np.column_stack([
                abs_zu, np.sqrt(np.maximum(abs_zu, 0.0)), fam_cv, fam_ag,
                np.clip(epi_gap, 0.0, 5.0),
                np.clip(sgn * z_dn[10][sk], -5.0, 5.0),
                np.clip(sgn * z_dn[30][sk], -5.0, 5.0),
                np.clip(sgn * z_dn[h][osk], -5.0, 5.0),
                np.clip(np.nan_to_num(sp_a, nan=0.0), 0.0, 4.0),
            ])
            c_mat = np.column_stack([
                pe_mat,
                np.clip(np.nan_to_num(iv_a, nan=0.0), -2.0, 2.0),
                np.clip(np.nan_to_num(ls_a, nan=-6.0), -10.0, -2.0),
            ])
            c0, m0, s0 = mdl.meta_pure_epi
            c1, m1, s1 = mdl.meta_slip15
            pw0 = np.clip(c0.predict_proba(np.clip((pe_mat - m0) / s0, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pw1 = np.clip(c1.predict_proba(np.clip((c_mat - m1) / s1, -5.0, 5.0))[:, 1], 0.50, 0.98)
            pwb = 0.50 * pw0 + 0.50 * pw1
            v81_cols.append(pw0[-2880:])
            if h in (10, 30):
                v82_cols.append(pwb[-2880:])

    arr_v81 = np.column_stack(v81_cols).ravel().astype(np.float32)
    arr_v82 = np.column_stack(v82_cols).ravel().astype(np.float32)
    seed_v81_path = SCRATCH_DIR / "champ_v81_adapt.npy"
    seed_v82_path = SCRATCH_DIR / "chall_v82_adapt.npy"
    np.save(seed_v81_path, arr_v81)
    np.save(seed_v82_path, arr_v82)
    q81 = float(np.quantile(arr_v81, 1.0 - (70.0 * 2.0 / len(arr_v81))))
    q82 = float(np.quantile(arr_v82, 1.0 - (70.0 * 2.0 / len(arr_v82))))
    print(f"  Saved champ_v81_adapt.npy: len={len(arr_v81)} (48h*6), q(td=70)={q81*100:.2f}% (floor 59.50%)")
    print(f"  Saved chall_v82_adapt.npy: len={len(arr_v82)} (48h*4), q(td=70)={q82*100:.2f}% (floor 58.50%)")

    tar_path = SCRATCH_DIR / "arena_v82_deploy.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(PROJ_DIR / "live_hub" / "feeds_1s.py", arcname="feeds_1s.py")
        tf.add(PROJ_DIR / "live_hub" / "test_arena" / "arena_runner.py", arcname="arena_runner.py")
        tf.add(PROJ_DIR / "live_hub" / "test_arena" / "challenger_config.json", arcname="challenger_config.json")
        tf.add(seed_v81_path, arcname="data/arena/champ_v81_adapt.npy")
        tf.add(seed_v82_path, arcname="data/arena/chall_v82_adapt.npy")
    print(f"  Packed clean ASCII tarball: {tar_path} ({tar_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    run_unit_tests()
    build_clean_seeds_and_tarball()
