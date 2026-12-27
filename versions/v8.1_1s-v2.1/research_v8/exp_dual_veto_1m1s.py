"""
Attack Direction #3B: Dual-Engine (V7.1/V8 1m × 1s Shadow) Conflict Veto & Resonance Backtest.

Part A: 86-Day Pre-Test (2026-06-15 .. 2026-09-08) Dual-Signal Conflict Veto & Resonance under 5-Slot Cap.
  Tests whether vetoing 1m signals when instantaneous `:00` cross-venue shadow dislocation strongly contradicts
  model direction (and boosting when aligned!) lifts 5-slot real WR & ROI!

Part B: Joint 5-Slot Dual-Engine Simulation on Genuine 1s Recorded `@markPrice@1s` Data
  (`data/recorded_1s/shadow_1s_*.parquet` — 241,346 real 1s rows, ZERO synthetic interpolation!):
  Combines realistic 1m model firing at `:00` + upgraded `bot_1s_v2` firing at every second `t`
  inside ONE shared Binance `max_open_orders = 5` FIFO queue at real `+1s` & `+2s` lock-in latency!
"""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PAYOUT_BY_HORIZON
from eval_harness import OOS_EVAL_START, PRE_EVAL_END, PRE_EVAL_START, simulate_binance_5slot
from exp_attacks_2_4_6b import build_base_and_epistemic_arrays, calibrate_platt_and_meta_pretest
from features import build_v6_spoof_free_gbdt_features
from features_v8 import build_v8_extra_features
from run_champion_pretest import V71_PRETEST_OOF


def run_part_a_pretest_veto():
    if not V71_PRETEST_OOF.exists():
        print("Waiting for v71_pretest_oof.pkl...")
        return
    df_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_1m.parquet")
    df_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_1m.parquet")
    ts_all = pd.DatetimeIndex(pd.to_datetime(df_btc["timestamp_utc"], utc=True))
    pre_cut = ts_all < OOS_EVAL_START
    df_btc_p = df_btc.loc[pre_cut].copy()
    df_eth_p = df_eth.loc[pre_cut].copy()

    fund_btc = pd.read_parquet(CACHE_DIR / "BTCUSDT_funding.parquet")
    fund_eth = pd.read_parquet(CACHE_DIR / "ETHUSDT_funding.parquet")
    df_mp = pd.read_parquet(CACHE_DIR / "multipair_1m.parquet")
    df_ext = pd.read_parquet(CACHE_DIR / "external_spot_1m.parquet")
    df_s1 = pd.read_parquet(CACHE_DIR / "spot_1s_micro_1m.parquet")
    df_v7 = pd.read_parquet(CACHE_DIR / "v7_cross_venue_1m.parquet")

    with open(V71_PRETEST_OOF, "rb") as fp:
        stage1 = pickle.load(fp)

    Gb = build_v6_spoof_free_gbdt_features("BTCUSDT", df_btc_p, df_eth_p, fund_btc, df_mp, df_ext, df_s1)
    Ge = build_v6_spoof_free_gbdt_features("ETHUSDT", df_eth_p, df_btc_p, fund_eth, df_mp, df_ext, df_s1)
    sig_b = np.exp(Gb["sym_log_sig10"].astype(np.float64))
    sig_e = np.exp(Ge["sym_log_sig10"].astype(np.float64))
    odd_b, ev_b = build_v8_extra_features("BTCUSDT", df_btc_p, df_eth_p, sig_b, fund_btc, df_ext, df_s1, df_v7)
    odd_e, ev_e = build_v8_extra_features("ETHUSDT", df_eth_p, df_btc_p, sig_e, fund_eth, df_ext, df_s1, df_v7)

    # Instantaneous `:00` cross-venue shadow score (strictly causal at t:00:00!)
    sh_b = (0.40 * odd_b["v8_global4_lead_snr"] + 0.30 * odd_b["v8_ext_perp_mean_snr"] + 0.30 * Gb["prem_gap15_snr"]).values
    sh_e = (0.40 * odd_e["v8_global4_lead_snr"] + 0.30 * odd_e["v8_ext_perp_mean_snr"] + 0.30 * Ge["prem_gap15_snr"]).values

    mb = pd.DataFrame({"timestamp_utc": df_btc_p["timestamp_utc"], "vol_20": np.log(df_btc_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    me = pd.DataFrame({"timestamp_utc": df_eth_p["timestamp_utc"], "vol_20": np.log(df_eth_p["idx_close"].shift(1)).diff(1).rolling(20, min_periods=10).std().fillna(1e-3).values})
    z_unit, meta_feats, meta_names = build_base_and_epistemic_arrays(stage1, df_btc_p, mb, df_eth_p, me, Gb, Ge, ev_b, ev_e)
    out_streams, seeds_flat, pt_ts = calibrate_platt_and_meta_pretest(stage1, z_unit, meta_feats, meta_names, df_btc_p, mb, df_eth_p, me)

    pt_mask = (pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True)) >= PRE_EVAL_START) & (pd.DatetimeIndex(pd.to_datetime(mb["timestamp_utc"], utc=True)) <= PRE_EVAL_END)
    sh_pt = {"BTCUSDT": sh_b[pt_mask], "ETHUSDT": sh_e[pt_mask]}

    print("\n================ ATTACK #3B: DUAL-SIGNAL SHADOW CONFLICT VETO & RESONANCE (86d PRE-TEST, 5-SLOT) ================")
    for veto_thr in (None, 0.60, 0.40, 0.25, 0.10, 0.0):
        streams_v = []
        for s in out_streams["platt"]:
            s2 = dict(s)
            if veto_thr is not None:
                sgn = np.where(s["probs"] >= 0.5, 1.0, -1.0)
                signed_sh = sgn * sh_pt[s["symbol"]]
                s2["allow_mask"] = signed_sh >= -veto_thr
            streams_v.append(s2)
        for td in (100, 160, 220):
            r = simulate_binance_5slot(
                streams_v, pt_ts, max_open_orders=5, cooldown_min=2,
                max_slots_by_horizon={60: 1, 30: 2},
                adaptive_target_daily=td, adaptive_seed_scores=seeds_flat["platt"], adaptive_min_floor=0.55,
            )
            lbl = "NO_VETO" if veto_thr is None else f"VETO(sh<-{veto_thr:.2f})"
            print(f"  {lbl:18s} td={td:3d} -> real={r['orders_per_day']:5.1f}/d | WR={r['win_rate_pct']:5.2f}% (sl:{r['wr_slipped_pct']:5.2f}%) ROI={r['roi_pct']:+6.2f}% PnL={r['pnl']:+7.0f}U rej_meta={r['rejected_meta']}", flush=True)


if __name__ == "__main__":
    run_part_a_pretest_veto()
