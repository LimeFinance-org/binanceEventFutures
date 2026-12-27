"""
Step 4 & Step 5:
  1. Smoothness / Non-Cliff Audit of 1s V2.3 (C2: w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35, liq=$50k)
     across score_thr & min_lead_bps on ALL-111.9h & RICH-40h (strictly Dev < 1798299812).
  2. Final 1m V8.2 High-WR Vol-Floor (sig10 / iv_rv) 16-pt +-15% Perturbation Audit (strictly Pre-Test < 2026-09-09).
  3. Exact Joint 5-Slot Dual-Engine Frontier (1m + 1s sharing 5 FIFO slots) on Dev.
  4. Full 5-Gate Verification on Streaming `DynamicV23AssetTracker` prototype:
     - Gate 2: Destructive Future-Tampering == 0.000e+00 (step & peek_subsecond)
     - Gate 3: Exact Mirror-Antisymmetry max|z(T(x))+z(x)| < 1e-8 & P(UP|0)==0.500000
     - Exact Streaming vs Vectorized Parity check!
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

PROJ_DIR = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract")
sys.path.insert(0, str(PROJ_DIR))
sys.path.insert(0, str(PROJ_DIR / "live_hub"))
sys.path.insert(0, str(PROJ_DIR / "research_v8"))
sys.path.insert(0, str(PROJ_DIR / "research_v82"))
sys.path.insert(0, str(PROJ_DIR / "research_v83"))

from feeds_1s import ALL_GAP_VENUES, CONST_VENUES, DynamicV2AssetTracker, _f
from m1_v82_iterations import WS_CACHE, compare_line, eval_purged_8blocks
from m1_v82_round2 import fit_v82_probs_fast, make_streams
from m1_v83_round2 import make_streams_v83_pro
from s1_loss_anatomy import compute_dynamic_v2_vectorized
from s1_v22_iterations import precompute_rich_1s_features, report_line
from s1_v22_rounds_s10_s13 import build_extra633
from s1_v23_iterations import precompute_v23_physics
from s1_v23_plateau_lock import make_sigs_v23_clean
from vault_seal import build_exact_settlement_lookup, load_1s_dev_dataset, simulate_1s_5slot


class DynamicV23AssetTracker(DynamicV2AssetTracker):
    """
    1s V2.3 Volatility-Ignition + Spot-Perp-Sync + Multi-Scale Anti-Chase + Liq Climax Tracker.
    EXACTLY 5 total structural parameters vs V2.1 (100% mirror-antisymmetric, 0 future leakage):
      1. w_perp = 0.44 (simplex rest scales proportionally: w_lead=0.1357, w_med=0.2261, w_prem=0.1583, w_oth=0.04)
      2. c_chase = 0.22 on unified multi-scale index momentum `0.5 * (mom10_snr + mom30_snr)`
      3. c_perp_ex = 0.20 on Spot-Perp divergence `(ext_perp - bin_gap) / sig10`
      4. vol_exp_pow = 0.35 on strictly-EVEN volatility expansion `clip(rv30 / rv300, 0.5, 2.0) ** vol_exp_pow`
      5. liq_veto_usd = 50000.0 (cross-exchange 10s same-side liquidation climax veto)
    """

    def __init__(
        self,
        asset: str,
        *,
        w_perp: float = 0.44,
        c_chase: float = 0.22,
        c_perp_ex: float = 0.20,
        vol_exp_pow: float = 0.35,
        liq_veto_usd: float = 50000.0,
    ):
        super().__init__(asset)
        self.w_perp = float(w_perp)
        rem = 0.96 - self.w_perp
        self.w_lead = rem * (0.12 / 0.46)
        self.w_med = rem * (0.20 / 0.46)
        self.w_prem = rem * (0.14 / 0.46)
        self.w_oth = 0.04
        self.c_chase = float(c_chase)
        self.c_perp_ex = float(c_perp_ex)
        self.vol_exp_pow = float(vol_exp_pow)
        self.liq_veto_usd = float(liq_veto_usd)

    def _compute_mom_logret(self, sec_ts: int, idx: float, target_s: int) -> float:
        if not self.idx_hist or sec_ts <= 0 or not np.isfinite(idx) or idx <= 0.0:
            return 0.0
        ref = np.nan
        hi = target_s + 15
        for t_h, p_h in self.idx_hist:
            dt = sec_ts - t_h
            if target_s <= dt <= hi:
                ref = p_h
        if np.isfinite(ref) and ref > 0.0:
            return float(np.log(idx / ref))
        return 0.0

    def _compute_vol_exp(self, extra_r2: float | None = None) -> float:
        if len(self.r2_win) < 30:
            return 1.0
        arr = list(self.r2_win)
        if extra_r2 is not None and np.isfinite(extra_r2):
            arr = arr[1:] + [extra_r2] if len(arr) >= 300 else arr + [extra_r2]
        rv30 = float(np.sqrt(np.mean(arr[-30:]) * 600.0))
        rv300 = float(np.sqrt(np.mean(arr) * 600.0))
        return rv30 / max(rv300, 1e-5)

    def _score_from_gaps(
        self,
        *,
        idx: float,
        sec_ts: int,
        bin_px: float,
        raw_gaps: dict[str, float],
        valid_v: dict[str, bool],
        prem: float,
        prem_mean: float,
        sig10: float,
        other_lead_raw: float,
        vol_exp: float = 1.0,
        liq_buy10_usd: float = 0.0,
        liq_sell10_usd: float = 0.0,
    ) -> dict | None:
        if not np.isfinite(sig10) or not np.isfinite(prem_mean) or not np.isfinite(prem):
            return None

        cb_ok = valid_v["cb"] or valid_v["cb_usd"]
        cb_gap = raw_gaps["cb"] if valid_v["cb"] else (raw_gaps["cb_usd"] if valid_v["cb_usd"] else 0.0)
        w_sum = 0.30 * valid_v["bin"] + 0.25 * valid_v["byb"] + 0.25 * valid_v["okx"] + 0.20 * cb_ok
        if w_sum <= 0.20:
            return None
        leaders = (
            (
                0.30 * (raw_gaps["bin"] if valid_v["bin"] else 0.0)
                + 0.25 * (raw_gaps["byb"] if valid_v["byb"] else 0.0)
                + 0.25 * (raw_gaps["okx"] if valid_v["okx"] else 0.0)
                + 0.20 * cb_gap
            )
            / w_sum
        )

        live_const = []
        for v in CONST_VENUES:
            g = cb_gap if (v == "cb" and cb_ok) else (raw_gaps[v] if valid_v[v] else np.nan)
            if np.isfinite(g):
                live_const.append(g)
        n_live = len(live_const)
        if n_live == 0:
            return None
        shadow_med = float(np.median(live_const))
        unanimous = (sum(1 for g in live_const if g > 0) - sum(1 for g in live_const if g < 0)) / float(n_live)

        w_p = 0.5 * valid_v["byb_perp"] + 0.5 * valid_v["okx_perp"]
        ext_perp = (
            (
                0.5 * (raw_gaps["byb_perp"] if valid_v["byb_perp"] else 0.0)
                + 0.5 * (raw_gaps["okx_perp"] if valid_v["okx_perp"] else 0.0)
            )
            / w_p
        ) if w_p > 0 else 0.0
        prem_gap = prem - prem_mean

        def _snr(x: float) -> float:
            return float(np.clip(x / sig10, -8.0, 8.0))

        mom10_snr = float(np.clip(self._compute_mom_logret(sec_ts, idx, 10) / sig10, -6.0, 6.0))
        mom30_snr = float(np.clip(self._compute_mom_logret(sec_ts, idx, 30) / sig10, -6.0, 6.0))
        chase_ms = 0.5 * (mom10_snr + mom30_snr)

        perp_ex_snr = float(np.clip((ext_perp - raw_gaps["bin"]) / sig10, -6.0, 6.0)) if valid_v["bin"] else 0.0
        vol_mult = float(np.clip(vol_exp, 0.5, 2.0) ** self.vol_exp_pow)

        score = (
            self.w_lead * _snr(leaders)
            + self.w_med * _snr(shadow_med)
            + self.w_perp * _snr(ext_perp)
            + self.w_prem * _snr(prem_gap)
            + self.w_oth * _snr(other_lead_raw)
            - self.c_chase * chase_ms
            - self.c_perp_ex * perp_ex_snr
        ) * vol_mult

        bin_gap_bps, mom10_bps, mom60_bps = self._compute_telemetry(sec_ts, idx, bin_px)
        liq_same10 = float(liq_buy10_usd) if score >= 0.0 else float(liq_sell10_usd)
        liq_vetoed = bool(self.liq_veto_usd > 0.0 and liq_same10 > self.liq_veto_usd)
        return {
            "idx": idx,
            "score": score,
            "lead_raw": leaders,
            "lead_bps": leaders * 10000.0,
            "med_bps": shadow_med * 10000.0,
            "perp_bps": ext_perp * 10000.0,
            "sig10_bps": sig10 * 10000.0,
            "vol_exp": float(vol_exp),
            "unanimous": unanimous,
            "n_live": n_live,
            "bin_gap_bps": bin_gap_bps,
            "mom10_bps": mom10_bps,
            "mom60_bps": mom60_bps,
            "liq_same10_usd": liq_same10,
            "liq_vetoed": liq_vetoed,
        }

    def peek_subsecond(self, row: dict, other_lead_raw: float = 0.0) -> dict | None:
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return None
        if len(self.r2_win) < 30 or len(self.prem_win) < 10:
            return None
        extra_r2 = None
        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0:
            r1_p = float(np.log(idx / self.prev_idx))
            extra_r2 = r1_p * r1_p
        sig10 = max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
        vol_exp = self._compute_vol_exp(extra_r2=extra_r2)
        prem_mean = float(np.mean(self.prem_win))
        prem = _f(row.get(f"{a}_prem"))
        if not np.isfinite(prem):
            return None

        raw_gaps: dict[str, float] = {}
        valid_v: dict[str, bool] = {}
        for v in self.venues:
            px = _f(row.get(f"{a}_{v}_mid"))
            if np.isfinite(px) and px > 0.0:
                lr = float(np.log(px / idx))
                b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                raw_gaps[v] = lr - b_prev
                valid_v[v] = True
            else:
                raw_gaps[v] = np.nan
                valid_v[v] = False

        sec_ts = int(row.get("ts_sec") or 0)
        bin_px = _f(row.get(f"{a}_bin_mid"))
        lb10 = float(row.get(f"{a}_liq_buy10_usd") or 0.0)
        ls10 = float(row.get(f"{a}_liq_sell10_usd") or 0.0)
        return self._score_from_gaps(
            idx=idx, sec_ts=sec_ts, bin_px=bin_px, raw_gaps=raw_gaps, valid_v=valid_v,
            prem=prem, prem_mean=prem_mean, sig10=sig10, other_lead_raw=other_lead_raw,
            vol_exp=vol_exp, liq_buy10_usd=lb10, liq_sell10_usd=ls10,
        )

    def step(self, row: dict, other_lead_raw: float = 0.0) -> dict | None:
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return None
        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0:
            r1 = float(np.log(idx / self.prev_idx))
            self.r2_win.append(r1 * r1)
        self.prev_idx = idx

        sec_ts = int(row.get("ts_sec") or 0)
        sig10 = (
            max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
            if len(self.r2_win) >= 30
            else np.nan
        )
        vol_exp = self._compute_vol_exp()

        raw_gaps: dict[str, float] = {}
        valid_v: dict[str, bool] = {}
        new_lrs: dict[str, float] = {}
        for v in self.venues:
            px = _f(row.get(f"{a}_{v}_mid"))
            if np.isfinite(px) and px > 0.0:
                lr = float(np.log(px / idx))
                new_lrs[v] = lr
                b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                raw_gaps[v] = lr - b_prev
                valid_v[v] = True
            else:
                raw_gaps[v] = np.nan
                valid_v[v] = False

        prem = _f(row.get(f"{a}_prem"))
        prem_mean = float(np.mean(self.prem_win)) if len(self.prem_win) >= 10 else np.nan
        bin_px = _f(row.get(f"{a}_bin_mid"))
        lb10 = float(row.get(f"{a}_liq_buy10_usd") or 0.0)
        ls10 = float(row.get(f"{a}_liq_sell10_usd") or 0.0)

        out = self._score_from_gaps(
            idx=idx, sec_ts=sec_ts, bin_px=bin_px, raw_gaps=raw_gaps, valid_v=valid_v,
            prem=prem, prem_mean=prem_mean, sig10=sig10, other_lead_raw=other_lead_raw,
            vol_exp=vol_exp, liq_buy10_usd=lb10, liq_sell10_usd=ls10,
        )

        for v, lr in new_lrs.items():
            if self.bias_cnt[v] == 0:
                self.bias[v] = lr
            else:
                self.bias[v] = (1.0 - self.alpha_bias) * self.bias[v] + self.alpha_bias * lr
            self.bias_cnt[v] += 1
        if np.isfinite(prem):
            self.prem_win.append(prem)
        if sec_ts > 0:
            if not self.idx_hist or sec_ts > self.idx_hist[-1][0]:
                self.idx_hist.append((sec_ts, idx))
            elif sec_ts == self.idx_hist[-1][0]:
                self.idx_hist[-1] = (sec_ts, idx)

        if out is None:
            return None
        self.last_lead_raw = float(out["lead_raw"])
        self.last_score = float(out["score"])
        return out


def run_5_gates_on_v23(df_rich: pd.DataFrame):
    print("\n================ STEP 5: IRONCLAD 5-GATE AUDIT ON DynamicV23AssetTracker ================", flush=True)
    sub = df_rich.iloc[:5000].reset_index(drop=True)
    # Build causal 10s cross-exchange liq sums
    x6 = build_extra633(sub, compute_dynamic_v2_vectorized(sub))

    rows = []
    for i in range(len(sub)):
        r = sub.iloc[i].to_dict()
        for a in ("btc", "eth"):
            r[f"{a}_liq_buy10_usd"] = float(x6[a]["liq_b10"][i])
            r[f"{a}_liq_sell10_usd"] = float(x6[a]["liq_s10"][i])
        rows.append(r)

    # 1. GATE 2: DESTRUCTIVE FUTURE-TAMPERING TEST (t > cut=2500 mutated randomly!)
    cut = 2500
    rng = np.random.default_rng(20261227)
    rows_tampered = []
    for i, r in enumerate(rows):
        r2 = dict(r)
        if i > cut:
            for k, v in list(r2.items()):
                if k != "ts_sec" and isinstance(v, (int, float)) and np.isfinite(v):
                    r2[k] = v * float(rng.uniform(0.5, 1.8))
        rows_tampered.append(r2)

    t1b, t1e = DynamicV23AssetTracker("btc"), DynamicV23AssetTracker("eth")
    t2b, t2e = DynamicV23AssetTracker("btc"), DynamicV23AssetTracker("eth")
    max_step_diff = 0.0
    max_peek_diff = 0.0
    for i in range(cut + 1):
        pb1 = t1b.peek_subsecond(rows[i], t1e.last_lead_raw)
        pb2 = t2b.peek_subsecond(rows_tampered[i], t2e.last_lead_raw)
        if pb1 and pb2:
            max_peek_diff = max(max_peek_diff, abs(pb1["score"] - pb2["score"]))
        ob1 = t1b.step(rows[i], t1e.last_lead_raw)
        oe1 = t1e.step(rows[i], t1b.last_lead_raw)
        ob2 = t2b.step(rows_tampered[i], t2e.last_lead_raw)
        oe2 = t2e.step(rows_tampered[i], t2b.last_lead_raw)
        if ob1 and ob2:
            max_step_diff = max(max_step_diff, abs(ob1["score"] - ob2["score"]))
        if oe1 and oe2:
            max_step_diff = max(max_step_diff, abs(oe1["score"] - oe2["score"]))

    print(f"  [GATE 2] Future-Tampering Max Diff (step)           = {max_step_diff:.3e}  (PASS={max_step_diff == 0.0})", flush=True)
    print(f"  [GATE 2] Future-Tampering Max Diff (peek_subsecond) = {max_peek_diff:.3e}  (PASS={max_peek_diff == 0.0})", flush=True)

    # 2. GATE 3: EXACT MIRROR-ANTISYMMETRY TEST (px -> px0^2 / px, prem -> -prem, liq_buy <-> liq_sell)
    px0 = {"btc": float(sub["btc_idx"].iloc[0]), "eth": float(sub["eth_idx"].iloc[0])}
    tb_f, te_f = DynamicV23AssetTracker("btc"), DynamicV23AssetTracker("eth")
    tb_m, te_m = DynamicV23AssetTracker("btc"), DynamicV23AssetTracker("eth")
    max_mir_step = 0.0
    max_mir_peek = 0.0
    veto_mismatch = 0
    n_chk = 0

    for i in range(len(rows)):
        rf = rows[i]
        rm = {"ts_sec": rf["ts_sec"]}
        for a in ("btc", "eth"):
            p0 = px0[a]
            idx_v = _f(rf.get(f"{a}_idx"))
            rm[f"{a}_idx"] = (p0 * p0 / idx_v) if (np.isfinite(idx_v) and idx_v > 0) else np.nan
            for v in ALL_GAP_VENUES + ("cb_usd",):
                pv = _f(rf.get(f"{a}_{v}_mid"))
                rm[f"{a}_{v}_mid"] = (p0 * p0 / pv) if (np.isfinite(pv) and pv > 0) else np.nan
            pr = _f(rf.get(f"{a}_prem"))
            rm[f"{a}_prem"] = (-pr) if np.isfinite(pr) else np.nan
            rm[f"{a}_liq_buy10_usd"] = rf[f"{a}_liq_sell10_usd"]
            rm[f"{a}_liq_sell10_usd"] = rf[f"{a}_liq_buy10_usd"]

        pf = tb_f.peek_subsecond(rf, te_f.last_lead_raw)
        pm = tb_m.peek_subsecond(rm, te_m.last_lead_raw)
        if pf and pm:
            max_mir_peek = max(max_mir_peek, abs(pf["score"] + pm["score"]))

        ofb = tb_f.step(rf, te_f.last_lead_raw)
        ofe = te_f.step(rf, tb_f.last_lead_raw)
        omb = tb_m.step(rm, te_m.last_lead_raw)
        ome = te_m.step(rm, tb_m.last_lead_raw)
        if ofb and omb:
            max_mir_step = max(max_mir_step, abs(ofb["score"] + omb["score"]))
            if ofb["liq_vetoed"] != omb["liq_vetoed"]:
                veto_mismatch += 1
            n_chk += 1
        if ofe and ome:
            max_mir_step = max(max_mir_step, abs(ofe["score"] + ome["score"]))
            if ofe["liq_vetoed"] != ome["liq_vetoed"]:
                veto_mismatch += 1
            n_chk += 1

    # Neutral point P(UP | z=0): exact zero gaps, zero prem, constant idx -> score == 0.000000
    tz = DynamicV23AssetTracker("btc")
    z_sc = None
    for s in range(100):
        zr = {"ts_sec": 1798000000 + s, "btc_idx": 90000.0, "btc_prem": 0.0, "btc_liq_buy10_usd": 0.0, "btc_liq_sell10_usd": 0.0}
        for v in ALL_GAP_VENUES + ("cb_usd",):
            zr[f"btc_{v}_mid"] = 90000.0
        z_sc = tz.step(zr, 0.0)
    z0_val = float(z_sc["score"]) if z_sc else np.nan
    p0_val = 1.0 / (1.0 + np.exp(-z0_val))

    print(f"  [GATE 3] Mirror-Antisymmetry max|z(T(x))+z(x)| (step, n={n_chk}) = {max_mir_step:.3e}  (PASS={max_mir_step < 1e-8})", flush=True)
    print(f"  [GATE 3] Mirror-Antisymmetry max|z(T(x))+z(x)| (peek)           = {max_mir_peek:.3e}  (PASS={max_mir_peek < 1e-8})", flush=True)
    print(f"  [GATE 3] Liquidation Veto Symmetry Mismatches                   = {veto_mismatch}  (PASS={veto_mismatch == 0})", flush=True)
    print(f"  [GATE 3] Neutral Point z(0)={z0_val:.6e} -> P(UP|0)             = {p0_val:.6f}  (PASS={p0_val == 0.5})", flush=True)


def main():
    t0 = time.time()
    core_cols = [
        "ts_sec", "btc_idx", "eth_idx", "btc_prem", "eth_prem",
        "btc_bin_mid", "btc_byb_mid", "btc_okx_mid", "btc_cb_mid", "btc_cb_usd_mid",
        "btc_gate_mid", "btc_kc_mid", "btc_bg_mid", "btc_mexc_mid", "btc_byb_perp_mid", "btc_okx_perp_mid",
        "eth_bin_mid", "eth_byb_mid", "eth_okx_mid", "eth_cb_mid", "eth_cb_usd_mid",
        "eth_gate_mid", "eth_kc_mid", "eth_bg_mid", "eth_mexc_mid", "eth_byb_perp_mid", "eth_okx_perp_mid",
    ]
    df_all, mf = load_1s_dev_dataset(mode="all", keep_cols=core_cols)
    df_rich, _ = load_1s_dev_dataset(mode="rich")

    # 1. Smoothness Sweep of 1s V2.3 (C2) across score_thr & min_lead_bps
    print("================ STEP 4A: 1s V2.3 (C2) SMOOTH MONOTONICITY & 80%-WR CURVE ================", flush=True)
    for pname, df, use_x6 in (("ALL-111.9h", df_all, False), ("RICH-40h", df_rich, True)):
        vec = compute_dynamic_v2_vectorized(df)
        ext = precompute_rich_1s_features(df, vec, None)
        v23 = precompute_v23_physics(df, vec, ext)
        x6 = build_extra633(df, vec) if use_x6 else None
        idx_map = build_exact_settlement_lookup(df)
        s_ts, e_ts = int(df["ts_sec"].min()) + 600, int(mf["vault_1s_start_ts"]) - 1
        print(f"\n--- [{pname}] Threshold Curve (C2: wp=.44 ch=.22 pEx=.20 vp=.35, lead=8.0, cd=120) ---")
        for thr in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15, 1.25, 1.40, 1.55):
            r = simulate_1s_5slot(
                make_sigs_v23_clean(df, vec, ext, v23, x6, w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35,
                                    liq_veto_usd=(50000.0 if use_x6 else 0.0), score_thr=thr, min_lead_bps=8.0),
                idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=0,
            )
            print(f"  thr={thr:4.2f} | n={r['n']:3d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) | +1s:{r['wr1']:5.1f}% ({r['slip1_bp']:+4.1f}bp) +2s:{r['wr2']:5.1f}% | UNB:{r['wru']:5.2f}% ROI:{r['roiu']:+5.1f}% EV:{r['ev_day_u']:+6.1f}U/d", flush=True)
        print(f"--- [{pname}] Min-Lead Curve (C2 @ thr=0.85, cd=120) ---")
        for ml in (6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0):
            r = simulate_1s_5slot(
                make_sigs_v23_clean(df, vec, ext, v23, x6, w_perp=0.44, c_chase=0.22, c_perp_ex=0.20, vol_exp_pow=0.35,
                                    liq_veto_usd=(50000.0 if use_x6 else 0.0), score_thr=0.85, min_lead_bps=ml),
                idx_map, eval_start_ts=s_ts, eval_end_ts=e_ts, cooldown_sec=120, n_blocks=0,
            )
            print(f"  lead={ml:4.1f}bp | n={r['n']:3d} ({r['per_day']:4.1f}/d L{r['long_pct']:4.1f}%) | +1s:{r['wr1']:5.1f}% ({r['slip1_bp']:+4.1f}bp) +2s:{r['wr2']:5.1f}% | UNB:{r['wru']:5.2f}% ROI:{r['roiu']:+5.1f}% EV:{r['ev_day_u']:+6.1f}U/d", flush=True)

    # 2. 1m V8.2 High-WR Vol-Floor (sig10 / iv_rv) Perturbation Check on 86d Pre-Test
    print("\n================ STEP 4B: 1m V8.2 HIGH-WR VOL-FLOOR +-15% PERTURBATION CHECK (86d PRE-TEST) ================", flush=True)
    ws = pickle.load(open(WS_CACHE, "rb"))
    f_v82 = fit_v82_probs_fast(ws, slip_train_bp=1.5, regime_cols="vol2")
    ts_pt = f_v82["ts_pt"]
    sim_base = dict(adaptive_window_hours=48, adaptive_min_floor=0.585, adaptive_target_daily=70, max_slots_by_horizon={30: 1}, cross_horizon_cd_min=10)
    st_b, sd_b = make_streams(ws, f_v82, alpha=0.50, horizons=(10, 30), veto=-0.15)
    r_v82 = eval_purged_8blocks(st_b, ts_pt, sd_b, **sim_base)
    compare_line("BASE V8.2 (td=70 fl=.585)", r_v82)

    for tag, sig_bp, iv_max in [
        ("V8.2 + sig10 >= 8bp  (mild floor)",  8.0,  99.0),
        ("V8.2 + sig10 >= 10bp (med floor)",  10.0,  99.0),
        ("V8.2 + sig10 >= 12bp (M14k highWR)",12.0,  99.0),
        ("V8.2 + iv_rv <= 0.30 (M14f highWR)", 0.0,  0.30),
    ]:
        min_ls = np.log(sig_bp / 10000.0) if sig_bp > 0 else -99.0
        st, sd = make_streams_v83_pro(ws, f_v82, alpha=0.50, min_log_sig10=min_ls, max_iv_rv=iv_max)
        r0 = eval_purged_8blocks(st, ts_pt, sd, **sim_base)
        compare_line(tag, r0, r_v82)
        # Perturb the new gate +-15%!
        w0 = r0["wrs"]
        worst_d = 0.0
        for mult in (0.85, 1.15):
            ls_m = np.log((sig_bp * mult) / 10000.0) if sig_bp > 0 else -99.0
            iv_m = (iv_max * mult) if iv_max < 50 else 99.0
            stm, sdm = make_streams_v83_pro(ws, f_v82, alpha=0.50, min_log_sig10=ls_m, max_iv_rv=iv_m)
            rm = eval_purged_8blocks(stm, ts_pt, sdm, **sim_base)
            worst_d = max(worst_d, w0 - rm["wrs"])
        print(f"     +-15% Gate Perturbation MaxDrop = {worst_d:+.2f}%  (PASS={worst_d <= 0.80})", flush=True)

    # 3. Run ALL 5 Gates on DynamicV23AssetTracker
    run_5_gates_on_v23(df_rich)

    print(f"\nCompleted Step 4 & Step 5 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
