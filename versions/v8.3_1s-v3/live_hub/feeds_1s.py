"""
Lightweight zero-pandas 1-second 8-constituent + external-perp + Binance Futures IndexPrice
WebSocket feed and strictly causal 0-parameter physics signal tracker.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np

CONST_VENUES = ("bin", "byb", "okx", "cb", "gate", "kc", "bg", "mexc")
ALL_GAP_VENUES = CONST_VENUES + ("byb_perp", "okx_perp")


def utc_str(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Shadow1sFeedState:
    def __init__(self):
        self.fut_idx: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.fut_mark: dict[str, float] = {"btc": np.nan, "eth": np.nan}
        self.fut_idx_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.fut_idx_recv_ms: dict[str, int] = {"btc": 0, "eth": 0}
        self.fut_idx_event_sec: dict[str, int] = {"btc": 0, "eth": 0}
        self.mark_event: asyncio.Event | None = None
        self.venues = ALL_GAP_VENUES + ("cb_usd",)
        self.mid: dict[tuple[str, str], float] = {(v, a): np.nan for v in self.venues for a in ("btc", "eth")}
        self.upd_ms: dict[tuple[str, str], int] = {(v, a): 0 for v in self.venues for a in ("btc", "eth")}
        # Cross-exchange real-time liquidation ring buffers for 1s V2.2 climax exhaustion veto (100% causal & mirror-even)
        # liq_buy: forced BUY liquidations (shorts squeezed on UP spike) -> vetoes LONG climax
        # liq_sell: forced SELL liquidations (longs rekt on DOWN spike) -> vetoes SHORT climax
        self.liq_buy_events: dict[str, deque[tuple[int, float]]] = {"btc": deque(maxlen=2000), "eth": deque(maxlen=2000)}
        self.liq_sell_events: dict[str, deque[tuple[int, float]]] = {"btc": deque(maxlen=2000), "eth": deque(maxlen=2000)}
        self._last_outlier_log: dict[tuple[str, str], float] = {}

    def record_liq(self, asset: str, side: str, notl_usd: float, ts_ms: int | None = None) -> None:
        if asset not in ("btc", "eth") or not np.isfinite(notl_usd) or notl_usd <= 0.0:
            return
        # Always stamp with unified local receive-time ms clock so remote exchanges ahead of local NTP
        # are never silently dropped by `cut < t <= t_now` in `liq_window_usd`.
        t_ms = int(time.time() * 1000)
        su = str(side).upper()
        if su == "BUY":
            self.liq_buy_events[asset].append((t_ms, float(notl_usd)))
        elif su == "SELL":
            self.liq_sell_events[asset].append((t_ms, float(notl_usd)))

    def liq_window_usd(self, asset: str, window_sec: float = 10.0, now_ms: int | None = None) -> tuple[float, float]:
        """Return (liq_buy_usd, liq_sell_usd) strictly within (now_ms - window_sec*1000, now_ms]."""
        t_now = int(now_ms) if now_ms else int(time.time() * 1000)
        cut = t_now - int(window_sec * 1000.0)
        b_dq = self.liq_buy_events[asset]
        s_dq = self.liq_sell_events[asset]
        while b_dq and b_dq[0][0] < cut - 5000:
            b_dq.popleft()
        while s_dq and s_dq[0][0] < cut - 5000:
            s_dq.popleft()
        lb = sum(v for t, v in b_dq if cut < t <= t_now)
        ls = sum(v for t, v in s_dq if cut < t <= t_now)
        return float(lb), float(ls)

    def update_bbo(self, venue: str, asset: str, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if not (bid > 0.0 and ask > 0.0 and ask >= bid * 0.99 and ask <= bid * 1.02):
            return
        mid = 0.5 * (bid + ask)
        # P0-3: Strictly mirror-symmetric +-2% single-venue outlier rejection against live Binance index
        ref = self.fut_idx.get(asset, np.nan)
        if np.isfinite(ref) and ref > 0.0 and abs(float(np.log(mid / ref))) > 0.02:
            now_s = time.time()
            k_warn = (venue, asset)
            if (now_s - self._last_outlier_log.get(k_warn, 0.0)) >= 30.0:
                self._last_outlier_log[k_warn] = now_s
                print(
                    f"[{utc_str(now_s)}] [1s OUTLIER REJECT] {venue}/{asset} mid={mid:.2f} vs idx={ref:.2f} "
                    f"({(mid / ref - 1.0) * 100.0:+.2f}%)",
                    flush=True,
                )
            return
        self.mid[(venue, asset)] = mid
        # Always stamp unified local receive-time ms clock (prevents cross-exchange clock skew breaking bbo_age)
        self.upd_ms[(venue, asset)] = int(time.time() * 1000)

    def latest_const_upd_ms(self, asset: str) -> int:
        best = 0
        for v in CONST_VENUES + ("cb_usd",):
            u = int(self.upd_ms.get((v, asset), 0) or 0)
            if u > best:
                best = u
        return best

    def core_bbo_age_ms(self, asset: str, now_ms: int | None = None) -> int:
        """Return worst local-clock staleness (ms) across Binance Spot (`bin`) and fresher external perp (`byb_perp`/`okx_perp`)."""
        t_now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
        bin_u = int(self.upd_ms.get(("bin", asset), 0) or 0)
        perp_u = max(
            int(self.upd_ms.get(("byb_perp", asset), 0) or 0),
            int(self.upd_ms.get(("okx_perp", asset), 0) or 0),
        )
        if bin_u <= 0 or perp_u <= 0:
            return 10**9
        return max(0, max(t_now - bin_u, t_now - perp_u))

    def snapshot_row(self, sec_ts: int) -> dict:
        now_ms = int(time.time() * 1000)
        row: dict[str, float | int] = {"ts_sec": sec_ts}
        for a in ("btc", "eth"):
            idx_p = self.fut_idx[a]
            mk_p = self.fut_mark[a]
            row[f"{a}_idx"] = idx_p
            row[f"{a}_prem"] = (mk_p / idx_p - 1.0) if (np.isfinite(idx_p) and idx_p > 0 and np.isfinite(mk_p)) else np.nan
            live_cnt = 0
            for v in self.venues:
                m_px = self.mid[(v, a)]
                upd = self.upd_ms[(v, a)]
                max_stale = 180000 if v == "cb" else 30000
                if upd <= 0 or (now_ms - upd) > max_stale:
                    m_px = np.nan
                row[f"{a}_{v}_mid"] = m_px
                if v in CONST_VENUES and np.isfinite(m_px):
                    live_cnt += 1
            row[f"{a}_n_const_live"] = live_cnt
            lb10, ls10 = self.liq_window_usd(a, window_sec=10.0, now_ms=now_ms)
            row[f"{a}_liq_buy10_usd"] = lb10
            row[f"{a}_liq_sell10_usd"] = ls10
        return row


def _f(v) -> float:
    return np.nan if v is None else float(v)


class OnlineAssetTracker:
    """Strictly causal O(1)-per-second streaming EWMA bias (600s), 300s RV, and 120s prem mean."""

    def __init__(self, asset: str):
        self.asset = asset
        self.alpha_bias = 2.0 / (600.0 + 1.0)
        self.bias: dict[str, float] = {v: 0.0 for v in ALL_GAP_VENUES}
        self.bias_cnt: dict[str, int] = {v: 0 for v in ALL_GAP_VENUES}
        self.prev_idx: float = np.nan
        self.last_sec_ts: int = 0
        self.r2_win: deque[float] = deque(maxlen=300)
        self.prem_win: deque[float] = deque(maxlen=120)

    def step(self, row: dict) -> dict | None:
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return None

        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0:
            r1 = float(np.log(idx / self.prev_idx))
            self.r2_win.append(r1 * r1)
        self.prev_idx = idx

        sig10 = (
            max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
            if len(self.r2_win) >= 30
            else np.nan
        )

        raw_gaps: dict[str, float] = {}
        new_lrs: dict[str, float] = {}
        for v in ALL_GAP_VENUES:
            px = _f(row.get(f"{a}_{v}_mid"))
            if np.isfinite(px) and px > 0.0:
                lr = float(np.log(px / idx))
                new_lrs[v] = lr
                b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                raw_gaps[v] = lr - b_prev
            else:
                raw_gaps[v] = 0.0

        prem = _f(row.get(f"{a}_prem"))
        prem_mean = float(np.mean(self.prem_win)) if len(self.prem_win) >= 10 else np.nan

        for v, lr in new_lrs.items():
            if self.bias_cnt[v] == 0:
                self.bias[v] = lr
            else:
                self.bias[v] = (1.0 - self.alpha_bias) * self.bias[v] + self.alpha_bias * lr
            self.bias_cnt[v] += 1
        if np.isfinite(prem):
            self.prem_win.append(prem)

        if not np.isfinite(sig10) or not np.isfinite(prem_mean) or not np.isfinite(prem):
            return None

        leaders = 0.30 * raw_gaps["bin"] + 0.25 * raw_gaps["byb"] + 0.25 * raw_gaps["okx"] + 0.20 * raw_gaps["cb"]
        shadow_med = float(np.median([raw_gaps[v] for v in CONST_VENUES]))
        ext_perp = 0.5 * (raw_gaps["byb_perp"] + raw_gaps["okx_perp"])
        prem_gap = prem - prem_mean

        lead_snr = float(np.clip(leaders / sig10, -8.0, 8.0))
        med_snr = float(np.clip(shadow_med / sig10, -8.0, 8.0))
        perp_snr = float(np.clip(ext_perp / sig10, -8.0, 8.0))
        prem_snr = float(np.clip(prem_gap / sig10, -8.0, 8.0))
        score = 0.35 * lead_snr + 0.25 * med_snr + 0.25 * perp_snr + 0.15 * prem_snr

        return {
            "idx": idx,
            "score": score,
            "lead_bps": leaders * 10000.0,
            "med_bps": shadow_med * 10000.0,
            "perp_bps": ext_perp * 10000.0,
            "sig10_bps": sig10 * 10000.0,
            "n_live": int(row.get(f"{a}_n_const_live", 0)),
        }


class DynamicV2AssetTracker:
    """
    V2 Dynamic-Weight 1s Shadow-Index Physics Tracker (0-parameter exact mirror-antisymmetric):
      - EWMA 600s bias for ALL venues including `cb_usd` (100% live fallback when Coinbase USDT is stale!)
      - Dynamic active-venue leader weight renormalization (eliminates 20% shrinkage on venue dropouts)
      - True NaN-median across live constituent venues + 8-venue unanimity + dual external perp + cross-asset lead!
      - Read-only `peek_subsecond()` for zero-side-effect T.870s sub-second sniper evaluation (strictly causal).
    """

    def __init__(self, asset: str):
        self.asset = asset
        self.alpha_bias = 2.0 / (600.0 + 1.0)
        self.venues = ALL_GAP_VENUES + ("cb_usd",)
        self.bias: dict[str, float] = {v: 0.0 for v in self.venues}
        self.bias_cnt: dict[str, int] = {v: 0 for v in self.venues}
        self.prev_idx: float = np.nan
        self.last_sec_ts: int = 0
        self.r2_win: deque[float] = deque(maxlen=300)
        self.prem_win: deque[float] = deque(maxlen=120)
        self.idx_hist: deque[tuple[int, float]] = deque(maxlen=90)
        self.last_lead_raw: float = 0.0
        self.last_score: float = 0.0

    def _compute_telemetry(self, sec_ts: int, idx: float, bin_px: float) -> tuple[float, float, float]:
        """Strictly causal exact log-return telemetry (mirror-antisymmetric to ~1e-12): (bin_gap_bps, mom10_bps, mom60_bps)."""
        bin_gap_bps = (
            float(np.log(bin_px / idx) * 10000.0)
            if (np.isfinite(bin_px) and bin_px > 0.0 and np.isfinite(idx) and idx > 0.0)
            else 0.0
        )
        mom10_bps = 0.0
        mom60_bps = 0.0
        if self.idx_hist and sec_ts > 0 and np.isfinite(idx) and idx > 0.0:
            ref10 = np.nan
            ref60 = np.nan
            for t_h, p_h in self.idx_hist:
                dt = sec_ts - t_h
                if 10 <= dt <= 25:
                    ref10 = p_h
                if 60 <= dt <= 90:
                    ref60 = p_h
            if np.isfinite(ref10) and ref10 > 0.0:
                mom10_bps = float(np.log(idx / ref10) * 10000.0)
            if np.isfinite(ref60) and ref60 > 0.0:
                mom60_bps = float(np.log(idx / ref60) * 10000.0)
        return bin_gap_bps, mom10_bps, mom60_bps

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

        w_perp = 0.5 * valid_v["byb_perp"] + 0.5 * valid_v["okx_perp"]
        ext_perp = (
            (
                0.5 * (raw_gaps["byb_perp"] if valid_v["byb_perp"] else 0.0)
                + 0.5 * (raw_gaps["okx_perp"] if valid_v["okx_perp"] else 0.0)
            )
            / w_perp
        ) if w_perp > 0 else 0.0
        prem_gap = prem - prem_mean

        def _snr(x: float) -> float:
            return float(np.clip(x / sig10, -8.0, 8.0))

        score = (
            0.34 * _snr(leaders)
            + 0.24 * _snr(shadow_med)
            + 0.24 * _snr(ext_perp)
            + 0.14 * _snr(prem_gap)
            + 0.04 * _snr(other_lead_raw)
        )
        bin_gap_bps, mom10_bps, mom60_bps = self._compute_telemetry(sec_ts, idx, bin_px)
        return {
            "idx": idx,
            "score": score,
            "lead_raw": leaders,
            "lead_bps": leaders * 10000.0,
            "med_bps": shadow_med * 10000.0,
            "perp_bps": ext_perp * 10000.0,
            "sig10_bps": sig10 * 10000.0,
            "unanimous": unanimous,
            "n_live": n_live,
            "bin_gap_bps": bin_gap_bps,
            "mom10_bps": mom10_bps,
            "mom60_bps": mom60_bps,
        }

    def peek_lead_raw(self, row: dict) -> float:
        """Read-only instantaneous constituent leader raw gap for live cross-asset `.840s` evaluation."""
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return float("nan")
        gaps: dict[str, float] = {}
        ok: dict[str, bool] = {}
        for v in ("bin", "byb", "okx", "cb", "cb_usd"):
            px = _f(row.get(f"{a}_{v}_mid"))
            if np.isfinite(px) and px > 0.0:
                lr = float(np.log(px / idx))
                if abs(lr) <= 0.02:
                    b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                    gaps[v] = float(np.clip(lr - b_prev, -0.015, 0.015))
                    ok[v] = True
                    continue
            gaps[v] = 0.0
            ok[v] = False
        cb_ok = ok["cb"] or ok["cb_usd"]
        cb_gap = gaps["cb"] if ok["cb"] else (gaps["cb_usd"] if ok["cb_usd"] else 0.0)
        w_sum = 0.30 * ok["bin"] + 0.25 * ok["byb"] + 0.25 * ok["okx"] + 0.20 * cb_ok
        if w_sum <= 0.20:
            return float("nan")
        return float((0.30 * gaps["bin"] + 0.25 * gaps["byb"] + 0.25 * gaps["okx"] + 0.20 * cb_gap) / w_sum)

    def peek_subsecond(self, row: dict, other_lead_raw: float = 0.0) -> dict | None:
        """
        Pure read-only sub-second evaluation (ZERO state mutation).
        Reads ONLY already-arrived constituent BBO + latest official idx & already-warmed EWMA/RV/prem windows.
        Strictly causal and 100% mirror-antisymmetric.
        """
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return None
        if len(self.r2_win) < 30 or len(self.prem_win) < 10:
            return None
        sig10 = max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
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
        return self._score_from_gaps(
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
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

        out = self._score_from_gaps(
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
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


class DynamicV22AssetTracker(DynamicV2AssetTracker):
    """
    1s V2.2 Perp-Led NetEdge + Anti-Chase Momentum + Cross-Exchange Liquidation Climax Veto Tracker.

    Strictly 3 new physics-grounded parameters (<= 5 DOF, 100% mirror-antisymmetric, 0 future leakage):
      1. Perp-Led NetEdge weights (simplex sum = 1.00):
         `0.12*lead + 0.20*med + 0.50*ext_perp + 0.14*prem + 0.04*other`
         (Shifts weight away from Binance Spot lead eaten by T+1s lock slip toward Global Perps that
          persist after T+1s lock-in!)
      2. Anti-Chase 10s Index Momentum Decay (100% ODD): `-0.12 * clip(mom10_logret / sig10, -6.0, 6.0)`
      3. Cross-Exchange 10s Same-Side Liquidation Climax Veto (100% EVEN):
         LONG vetoed when `liq_buy10_usd > liq_veto_usd`; SHORT vetoed when `liq_sell10_usd > liq_veto_usd`
         (default `$50,000` across Binance USDT + Bybit Linear + OKX Swap).
    """

    def __init__(
        self,
        asset: str,
        *,
        w_lead: float = 0.12,
        w_med: float = 0.20,
        w_perp: float = 0.50,
        w_prem: float = 0.14,
        w_oth: float = 0.04,
        c_chase10: float = 0.12,
        liq_veto_usd: float = 50000.0,
    ):
        super().__init__(asset)
        self.w_lead = float(w_lead)
        self.w_med = float(w_med)
        self.w_perp = float(w_perp)
        self.w_prem = float(w_prem)
        self.w_oth = float(w_oth)
        self.c_chase10 = float(c_chase10)
        self.liq_veto_usd = float(liq_veto_usd)

    def _compute_mom10_logret(self, sec_ts: int, idx: float) -> float:
        """Strictly causal exact 10s log return of official index price (t - 10s -> t, 100% ODD)."""
        if not self.idx_hist or sec_ts <= 0 or not np.isfinite(idx) or idx <= 0.0:
            return 0.0
        ref10 = np.nan
        for t_h, p_h in self.idx_hist:
            dt = sec_ts - t_h
            if 10 <= dt <= 25:
                ref10 = p_h
        if np.isfinite(ref10) and ref10 > 0.0:
            return float(np.log(idx / ref10))
        return 0.0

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

        w_perp = 0.5 * valid_v["byb_perp"] + 0.5 * valid_v["okx_perp"]
        ext_perp = (
            (
                0.5 * (raw_gaps["byb_perp"] if valid_v["byb_perp"] else 0.0)
                + 0.5 * (raw_gaps["okx_perp"] if valid_v["okx_perp"] else 0.0)
            )
            / w_perp
        ) if w_perp > 0 else 0.0
        prem_gap = prem - prem_mean

        def _snr(x: float) -> float:
            return float(np.clip(x / sig10, -8.0, 8.0))

        mom10_lr = self._compute_mom10_logret(sec_ts, idx)
        mom10_snr = float(np.clip(mom10_lr / sig10, -6.0, 6.0))

        score = (
            self.w_lead * _snr(leaders)
            + self.w_med * _snr(shadow_med)
            + self.w_perp * _snr(ext_perp)
            + self.w_prem * _snr(prem_gap)
            + self.w_oth * _snr(other_lead_raw)
            - self.c_chase10 * mom10_snr
        )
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
        sig10 = max(float(np.sqrt(np.mean(self.r2_win)) * np.sqrt(600.0)), 1.5e-4)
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
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
            liq_buy10_usd=lb10,
            liq_sell10_usd=ls10,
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
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
            liq_buy10_usd=lb10,
            liq_sell10_usd=ls10,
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


class DynamicV23AssetTracker(DynamicV2AssetTracker):
    """
    1s V2.3 Volatility-Ignition + Spot-Perp-Sync + Multi-Scale Anti-Chase + Liq Climax Tracker.

    EXACTLY 5 structural parameters total vs V2.1 (<= 5 DOF, 100% mirror-antisymmetric to ~3e-13,
    0.000e+00 future leakage):
      1. w_perp = 0.44 (simplex rest scales proportionally from V2.2 ratios: w_lead=0.1357, w_med=0.2261, w_prem=0.1583, w_oth=0.04)
      2. c_chase = 0.22 on unified multi-scale index momentum `0.5 * (mom10_snr + mom30_snr)` (ODD)
      3. c_perp_ex = 0.20 on Spot-Perp divergence `(ext_perp - bin_gap) / sig10` (ODD; filters unbacked perp spikes!)
      4. vol_exp_pow = 0.35 on strictly-EVEN volatility ignition `clip(rv30 / rv300, 0.5, 2.0) ** vol_exp_pow`
      5. liq_veto_usd = 50000.0 (cross-exchange 10s same-side liquidation climax veto, EVEN)
    """

    def __init__(
        self,
        asset: str,
        *,
        w_perp: float = 0.50,
        c_chase: float = 0.22,
        c_perp_ex: float = 0.0,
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
        """Strictly causal exact log return of official index price over `target_s` seconds (100% ODD)."""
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
        """Strictly causal & strictly EVEN volatility expansion ratio `rv30 / rv300`."""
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

        # Pre-weight symmetric single-venue gap clip (+-150bp) prevents any single glitch from dominating linear sums
        def _cg(v_name: str) -> float:
            return float(np.clip(raw_gaps[v_name], -0.015, 0.015)) if valid_v[v_name] else 0.0

        cb_ok = valid_v["cb"] or valid_v["cb_usd"]
        cb_gap = _cg("cb") if valid_v["cb"] else (_cg("cb_usd") if valid_v["cb_usd"] else 0.0)
        w_sum = 0.30 * valid_v["bin"] + 0.25 * valid_v["byb"] + 0.25 * valid_v["okx"] + 0.20 * cb_ok
        if w_sum <= 0.20:
            return None
        leaders = (
            (
                0.30 * _cg("bin")
                + 0.25 * _cg("byb")
                + 0.25 * _cg("okx")
                + 0.20 * cb_gap
            )
            / w_sum
        )

        live_const = []
        for v in CONST_VENUES:
            g = cb_gap if (v == "cb" and cb_ok) else (_cg(v) if valid_v[v] else np.nan)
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
                0.5 * _cg("byb_perp")
                + 0.5 * _cg("okx_perp")
            )
            / w_p
        ) if w_p > 0 else 0.0
        prem_gap = prem - prem_mean

        def _snr(x: float) -> float:
            return float(np.clip(x / sig10, -8.0, 8.0))

        mom10_snr = float(np.clip(self._compute_mom_logret(sec_ts, idx, 10) / sig10, -6.0, 6.0))
        mom30_snr = float(np.clip(self._compute_mom_logret(sec_ts, idx, 30) / sig10, -6.0, 6.0))
        chase_ms = 0.5 * (mom10_snr + mom30_snr)

        perp_ex_snr = float(np.clip((ext_perp - _cg("bin")) / sig10, -6.0, 6.0)) if (valid_v["bin"] and w_p > 0 and self.c_perp_ex != 0.0) else 0.0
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
        # Only pass extra_r2 when idx actually updated beyond prev_idx (avoids synthetic 0.0 distorting vol_exp!)
        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0 and idx != self.prev_idx:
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
                if abs(lr) <= 0.02:
                    b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                    raw_gaps[v] = lr - b_prev
                    valid_v[v] = True
                    continue
            raw_gaps[v] = np.nan
            valid_v[v] = False

        sec_ts = int(row.get("ts_sec") or 0)
        bin_px = _f(row.get(f"{a}_bin_mid"))
        lb10 = float(row.get(f"{a}_liq_buy10_usd") or 0.0)
        ls10 = float(row.get(f"{a}_liq_sell10_usd") or 0.0)
        return self._score_from_gaps(
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
            vol_exp=vol_exp,
            liq_buy10_usd=lb10,
            liq_sell10_usd=ls10,
        )

    def step(self, row: dict, other_lead_raw: float = 0.0) -> dict | None:
        a = self.asset
        idx = _f(row.get(f"{a}_idx"))
        if not np.isfinite(idx) or idx <= 0.0:
            return None
        sec_ts = int(row.get("ts_sec") or 0)
        # Restart outage gap guard: if dt > 5s (e.g., warmup_1s.jsonl -> live gap), reset prev_idx without spiking r2_win/vol_exp!
        gap_ok = (self.last_sec_ts <= 0) or (sec_ts <= 0) or (0 < (sec_ts - self.last_sec_ts) <= 5)
        if np.isfinite(self.prev_idx) and self.prev_idx > 0.0 and gap_ok:
            r1 = float(np.log(idx / self.prev_idx))
            self.r2_win.append(r1 * r1)
        self.prev_idx = idx
        if sec_ts > 0:
            self.last_sec_ts = sec_ts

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
                if abs(lr) <= 0.02:
                    new_lrs[v] = lr
                    b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                    raw_gaps[v] = lr - b_prev
                    valid_v[v] = True
                    continue
            raw_gaps[v] = np.nan
            valid_v[v] = False

        prem = _f(row.get(f"{a}_prem"))
        prem_mean = float(np.mean(self.prem_win)) if len(self.prem_win) >= 10 else np.nan
        bin_px = _f(row.get(f"{a}_bin_mid"))
        lb10 = float(row.get(f"{a}_liq_buy10_usd") or 0.0)
        ls10 = float(row.get(f"{a}_liq_sell10_usd") or 0.0)

        out = self._score_from_gaps(
            idx=idx,
            sec_ts=sec_ts,
            bin_px=bin_px,
            raw_gaps=raw_gaps,
            valid_v=valid_v,
            prem=prem,
            prem_mean=prem_mean,
            sig10=sig10,
            other_lead_raw=other_lead_raw,
            vol_exp=vol_exp,
            liq_buy10_usd=lb10,
            liq_sell10_usd=ls10,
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


def load_warmup_jsonl(warmup_path: Path, trackers: dict[str, OnlineAssetTracker | DynamicV2AssetTracker]) -> int:
    if not warmup_path.exists():
        return 0
    cnt = 0
    try:
        with warmup_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if all(isinstance(tr, DynamicV2AssetTracker) for tr in trackers.values()) and "btc" in trackers and "eth" in trackers:
                    lb = trackers["btc"].last_lead_raw
                    le = trackers["eth"].last_lead_raw
                    trackers["btc"].step(row, other_lead_raw=le)
                    trackers["eth"].step(row, other_lead_raw=lb)
                else:
                    for tr in trackers.values():
                        tr.step(row)
                cnt += 1
    except Exception:
        pass
    return cnt


def save_warmup_jsonl(warmup_path: Path, ring: deque[dict]) -> None:
    if not ring:
        return
    try:
        tmp = warmup_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in ring:
                clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                f.write(json.dumps(clean) + "\n")
        tmp.replace(warmup_path)
    except Exception:
        pass


async def ws_binance_futures_mark(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = (
        "wss://fstream.binance.com/market/stream?streams="
        "btcusdt@markPrice@1s/ethusdt@markPrice@1s/btcusdt@forceOrder/ethusdt@forceOrder"
    )
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    data = json.loads(msg.data)
                    data = data.get("data", data)
                    ev = data.get("e")
                    if ev == "forceOrder":
                        o = data.get("o") or {}
                        sym = str(o.get("s", "")).upper()
                        a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                        if a:
                            px = float(o.get("ap") or 0.0) or float(o.get("p") or 0.0)
                            qty = float(o.get("z") or 0.0) or float(o.get("l") or 0.0) or float(o.get("q") or 0.0)
                            state.record_liq(a, str(o.get("S", "")), px * qty, int(data.get("E") or time.time() * 1000))
                        continue
                    if ev != "markPriceUpdate":
                        continue
                    sym = str(data.get("s", "")).upper()
                    a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                    if a:
                        now_ms = int(time.time() * 1000)
                        e_ms = int(data.get("E") or now_ms)
                        state.fut_idx[a] = float(data.get("i", "nan"))
                        state.fut_mark[a] = float(data.get("p", "nan"))
                        state.fut_idx_ms[a] = e_ms
                        state.fut_idx_recv_ms[a] = now_ms
                        state.fut_idx_event_sec[a] = e_ms // 1000
                        if state.mark_event is not None:
                            state.mark_event.set()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_fut] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_binance_spot(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = "wss://stream.binance.com:9443/stream?streams=btcusdt@bookTicker/ethusdt@bookTicker"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    d = json.loads(msg.data)
                    d = d.get("data", d)
                    sym = str(d.get("s", "")).upper()
                    a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                    if a:
                        state.update_bbo("bin", a, float(d["b"]), float(d["a"]))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS binance_spot] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bybit(session: aiohttp.ClientSession, state: Shadow1sFeedState, category: str) -> None:
    url = f"wss://stream.bybit.com/v5/public/{category}"
    venue = "byb" if category == "spot" else "byb_perp"
    args = (
        ["orderbook.1.BTCUSDT", "orderbook.1.ETHUSDT"]
        if category == "spot"
        else ["tickers.BTCUSDT", "tickers.ETHUSDT", "allLiquidation.BTCUSDT", "allLiquidation.ETHUSDT"]
    )
    attempt = 0
    while True:
        # Reset BBO cache on every reconnect so stale pre-disconnect bid/ask cannot cross with fresh updates
        cache: dict[str, dict[str, float]] = {"btc": {}, "eth": {}}
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({"op": "subscribe", "args": args})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    topic = str(js.get("topic", ""))
                    d = js.get("data")
                    if not d or not topic:
                        continue
                    a = "eth" if "ETHUSDT" in topic else ("btc" if "BTCUSDT" in topic else "")
                    if not a:
                        continue
                    ts_ms = int(js.get("ts") or int(time.time() * 1000))
                    if topic.startswith("allLiquidation."):
                        items = d if isinstance(d, list) else [d]
                        for liq in items:
                            if not isinstance(liq, dict):
                                continue
                            notl = float(liq.get("p") or 0.0) * float(liq.get("v") or 0.0)
                            # Bybit V5 `allLiquidation.S` is the liquidated position side:
                            #   'Buy'  = long position liquidated  -> forced SELL order
                            #   'Sell' = short position liquidated -> forced BUY order
                            # Invert case-insensitively to match Binance `@forceOrder` & OKX `liquidation-orders`.
                            s_raw = str(liq.get("S", "")).strip().upper()
                            order_side = "SELL" if s_raw == "BUY" else ("BUY" if s_raw == "SELL" else "")
                            if order_side:
                                state.record_liq(a, order_side, notl, int(liq.get("T") or ts_ms))
                        continue
                    if category == "spot":
                        bs = d.get("b") or []
                        asks = d.get("a") or []
                        if bs:
                            cache[a]["b"] = float(bs[0][0])
                        if asks:
                            cache[a]["a"] = float(asks[0][0])
                        if "b" in cache[a] and "a" in cache[a]:
                            state.update_bbo(venue, a, cache[a]["b"], cache[a]["a"], ts_ms)
                    else:
                        for k_src, k_dst in (("bid1Price", "b"), ("ask1Price", "a")):
                            if k_src in d and d[k_src]:
                                cache[a][k_dst] = float(d[k_src])
                        if "b" in cache[a] and "a" in cache[a]:
                            state.update_bbo(venue, a, cache[a]["b"], cache[a]["a"], ts_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bybit_{category}] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_okx(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = "wss://ws.okx.com:8443/ws/v5/public"
    sub = {
        "op": "subscribe",
        "args": [
            {"channel": "bbo-tbt", "instId": "BTC-USDT"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT"},
            {"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"},
            {"channel": "bbo-tbt", "instId": "ETH-USDT-SWAP"},
            {"channel": "liquidation-orders", "instType": "SWAP"},
        ],
    }
    okx_ctval = {"btc": 0.01, "eth": 0.1}
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    ch = str(arg.get("channel", ""))
                    rows = js.get("data") or []
                    if not rows:
                        continue
                    if ch == "liquidation-orders":
                        for row in rows:
                            inst_r = str(row.get("instId", "")).upper()
                            if inst_r not in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
                                continue
                            a_l = "eth" if inst_r.startswith("ETH") else "btc"
                            mult = okx_ctval[a_l]
                            details = row.get("details")
                            items = details if isinstance(details, list) else [row]
                            for det in items:
                                if not isinstance(det, dict):
                                    continue
                                px = float(det.get("bkPx") or det.get("px") or 0.0)
                                sz = float(det.get("sz") or 0.0)
                                if px > 0.0 and sz > 0.0:
                                    state.record_liq(a_l, str(det.get("side") or ""), px * sz * mult, int(det.get("ts") or time.time() * 1000))
                        continue
                    inst = str(arg.get("instId", ""))
                    if not inst:
                        continue
                    a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                    venue = "okx_perp" if inst.endswith("-SWAP") else "okx"
                    d0 = rows[0]
                    bs = d0.get("bids") or []
                    asks = d0.get("asks") or []
                    if a and bs and asks:
                        state.update_bbo(venue, a, float(bs[0][0]), float(asks[0][0]), int(d0.get("ts") or time.time() * 1000))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS okx] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_coinbase(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = "wss://ws-feed.exchange.coinbase.com"
    sub = {"type": "subscribe", "product_ids": ["BTC-USDT", "ETH-USDT", "BTC-USD", "ETH-USD"], "channels": ["ticker"]}
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=25.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("type") != "ticker":
                        continue
                    pid = str(js.get("product_id", ""))
                    a = "eth" if pid.startswith("ETH") else ("btc" if pid.startswith("BTC") else "")
                    venue = "cb" if pid.endswith("-USDT") else ("cb_usd" if pid.endswith("-USD") else "")
                    bb, ba = js.get("best_bid"), js.get("best_ask")
                    if a and venue and bb and ba:
                        state.update_bbo(venue, a, float(bb), float(ba))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS coinbase] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_gateio(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = "wss://api.gateio.ws/ws/v4/"
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({
                    "time": int(time.time()),
                    "channel": "spot.book_ticker",
                    "event": "subscribe",
                    "payload": ["BTC_USDT", "ETH_USDT"],
                })
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("event") != "update":
                        continue
                    res = js.get("result") or {}
                    pair = str(res.get("s", ""))
                    a = "eth" if pair.startswith("ETH") else ("btc" if pair.startswith("BTC") else "")
                    bb, ba = res.get("b"), res.get("a")
                    if a and bb and ba:
                        state.update_bbo("gate", a, float(bb), float(ba), int(res.get("t") or time.time() * 1000))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS gateio] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_kucoin(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    attempt = 0
    while True:
        try:
            async with session.post("https://api.kucoin.com/api/v1/bullet-public", timeout=aiohttp.ClientTimeout(total=10)) as r:
                tok_js = await r.json()
            data = tok_js["data"]
            token = data["token"]
            srv = data["instanceServers"][0]
            ws_url = f"{srv['endpoint']}?token={token}&connectId={int(time.time()*1000)}"
            ping_s = max(5.0, float(srv.get("pingInterval", 18000)) / 2000.0)
            async with session.ws_connect(ws_url, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json({"id": 1, "type": "subscribe", "topic": "/market/ticker:BTC-USDT,ETH-USDT", "response": True})
                last_ping = time.time()
                async for msg in ws:
                    if time.time() - last_ping >= ping_s:
                        await ws.send_json({"id": int(time.time()), "type": "ping"})
                        last_ping = time.time()
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("type") != "message":
                        continue
                    topic = str(js.get("topic", ""))
                    d = js.get("data") or {}
                    a = "eth" if "ETH-USDT" in topic else ("btc" if "BTC-USDT" in topic else "")
                    bb, ba = d.get("bestBid"), d.get("bestAsk")
                    if a and bb and ba:
                        state.update_bbo("kc", a, float(bb), float(ba), int(d.get("time") or time.time() * 1000))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS kucoin] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_bitget(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    url = "wss://ws.bitget.com/v2/ws/public"
    sub = {
        "op": "subscribe",
        "args": [
            {"instType": "SPOT", "channel": "ticker", "instId": "BTCUSDT"},
            {"instType": "SPOT", "channel": "ticker", "instId": "ETHUSDT"},
        ],
    }
    attempt = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                attempt = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    if msg.data == "pong":
                        continue
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    inst = str(arg.get("instId", ""))
                    rows = js.get("data") or []
                    if not inst or not rows:
                        continue
                    a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                    d0 = rows[0]
                    bb, ba = d0.get("bidPr"), d0.get("askPr")
                    if a and bb and ba:
                        state.update_bbo("bg", a, float(bb), float(ba), int(d0.get("ts") or time.time() * 1000))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, attempt))
            attempt += 1
            print(f"[{utc_str(time.time())}] [WS bitget] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def poll_mexc_bbo(session: aiohttp.ClientSession, state: Shadow1sFeedState) -> None:
    while True:
        try:
            async with session.get("https://api.mexc.com/api/v3/ticker/bookTicker?symbol=BTCUSDT", timeout=aiohttp.ClientTimeout(total=4)) as r1:
                if r1.status == 200:
                    d1 = await r1.json()
                    state.update_bbo("mexc", "btc", float(d1["bidPrice"]), float(d1["askPrice"]))
            async with session.get("https://api.mexc.com/api/v3/ticker/bookTicker?symbol=ETHUSDT", timeout=aiohttp.ClientTimeout(total=4)) as r2:
                if r2.status == 200:
                    d2 = await r2.json()
                    state.update_bbo("mexc", "eth", float(d2["bidPrice"]), float(d2["askPrice"]))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(1.0)


# ==============================================================================
# 1s V3 (`B14` QuietMicroV3Tracker) — Zero-DOF 6-Pillar Equal-Weight Engine
# ==============================================================================
# Locked spec (`research_1s_v3/cache/s1_v3_locked_spec.json`):
#   - 6 strictly orthogonal, exact mirror-antisymmetric pillars (weight = 1/sqrt(k_finite), k >= 3):
#       1. P_OPT1_SKEW_REV    : 3-ex (Binance/Bybit/Gate) opt1_rr25_skew demeaned 1800s, rms 7200s (<= t-60s)
#       2. P_PERP_FLOW_REV600 : 4-ex (Binance/Bybit/OKX/Gate) 600s VWAP perp taker flow rev, rms 3600s (shift 1)
#       3. P_L2_NEAR_REV      : Binance 0-10bp 60s avg + Bybit top200 30s avg L2 imb rev, rms 3600s (shift 1)
#       4. P_CROWD_LS_REV60m  : 3-ex (BinG/BinT/Byb/Gate) log L/S ratio demeaned 3600s, rms 7200s (<= t-60s)
#       5. P_LIQ_LOGEXH_600   : 3-ex (Bin/Byb/OKX) 600s log-compressed liq exhaustion, rms 3600s (shift 1)
#       6. P_MR_1800          : 1800s official index mean reversion (-r1800 / (sig10*sqrt(3))), rms 7200s (shift 1)
#   - Entry gate: |lead_bps| <= 5.0bp, n_live >= 5, |score| >= 2.00, horizon = 30m (85% payout), cd = 1800s
#   - Strictly zero future leakage: step(prev_row) consumes strictly <= (t-1).001s & l2 <= t-60s;
#     peek_subsecond() only reads already-computed V3 score + instantaneous sn840 |lead_bps|.


class _O1RollingMeanValid:
    """Exact O(1) rolling mean ignoring NaN with periodic exact re-sum to avoid float drift."""

    def __init__(self, window: int, min_periods: int):
        self.w = int(window)
        self.min_p = int(min_periods)
        self.buf: deque[float] = deque(maxlen=self.w)
        self.s = 0.0
        self.c = 0
        self._ops = 0

    def push(self, x: float) -> float:
        if len(self.buf) == self.w:
            old = self.buf[0]
            if np.isfinite(old):
                self.s -= old
                self.c -= 1
        val = float(x) if (x is not None and np.isfinite(x)) else np.nan
        self.buf.append(val)
        if np.isfinite(val):
            self.s += val
            self.c += 1
        self._ops += 1
        if (self._ops & 4095) == 0:
            self.s = 0.0
            self.c = 0
            for v in self.buf:
                if np.isfinite(v):
                    self.s += v
                    self.c += 1
        return (self.s / self.c) if self.c >= self.min_p else np.nan


class _O1RollingSumZero:
    """Exact O(1) rolling sum treating NaN as 0.0."""

    def __init__(self, window: int):
        self.w = int(window)
        self.buf: deque[float] = deque(maxlen=self.w)
        self.s = 0.0
        self._ops = 0

    def push(self, x: float) -> float:
        if len(self.buf) == self.w:
            self.s -= self.buf[0]
        val = float(x) if (x is not None and np.isfinite(x)) else 0.0
        self.buf.append(val)
        self.s += val
        self._ops += 1
        if (self._ops & 4095) == 0:
            self.s = float(sum(self.buf))
        return self.s


class _O1CausalDemean:
    """Matches offline `_demean_causal(arr, w, min_p)`: `arr[t] - mean(arr[t-w..t-1])` (strictly ODD)."""

    def __init__(self, window: int, min_periods: int):
        self.rm = _O1RollingMeanValid(window, min_periods)
        self.prev_mu = np.nan

    def step(self, x: float) -> float:
        xf = float(x) if (x is not None and np.isfinite(x)) else np.nan
        mu_prev = self.prev_mu
        self.prev_mu = self.rm.push(xf)
        if np.isfinite(xf) and np.isfinite(mu_prev):
            return xf - mu_prev
        return np.nan


class _O1CausalRMSScale:
    """Matches offline `_zscore_even_scale(arr, w, min_p)`: `clip(x / rms_prev, -6, 6)` (strictly ODD)."""

    def __init__(self, window: int, min_periods: int):
        self.rm_sq = _O1RollingMeanValid(window, min_periods)
        self.prev_rms = np.nan

    def step(self, x: float) -> float:
        xf = float(x) if (x is not None and np.isfinite(x)) else np.nan
        rms_prev = self.prev_rms
        sq = (xf * xf) if np.isfinite(xf) else np.nan
        m2 = self.rm_sq.push(sq)
        self.prev_rms = float(np.sqrt(max(m2, 1e-12))) if np.isfinite(m2) else np.nan
        if np.isfinite(xf) and np.isfinite(rms_prev) and rms_prev > 1e-9:
            v = xf / rms_prev
            return 6.0 if v > 6.0 else (-6.0 if v < -6.0 else v)
        return np.nan


def _zmean_vals(vals: list[float], min_k: int = 1) -> float:
    s = 0.0
    c = 0
    for v in vals:
        if np.isfinite(v):
            s += v
            c += 1
    return (s / float(np.sqrt(c))) if c >= min_k else np.nan


class QuietMicroV3Tracker:
    """
    1s V3 (`B14`) Quiet-Entry Microstructure + L2 Skew/Crowd Mean-Reversion Tracker.

    Exact offline-to-live parity (< 1e-9 vs `features_1s_v3.py` / `run_1s_v3_rd_final_rounds.py`),
    exact mirror-antisymmetry (`max|z(x) + z(T(x))| < 1e-10`, `P(UP|0) == 0.500000`),
    O(1) per-second CPU (< 0.1ms/tick), zero pandas dependency.
    """

    def __init__(
        self,
        asset: str,
        *,
        score_thr: float = 2.00,
        max_abs_lead_bps: float = 5.0,
        horizon_m: int = 30,
        min_pillars: int = 3,
    ):
        self.asset = str(asset).lower()
        self.score_thr = float(score_thr)
        self.max_abs_lead_bps = float(max_abs_lead_bps)
        self.horizon_m = int(horizon_m)
        self.min_pillars = int(min_pillars)

        # Shadow-index lead state (exact match to DynamicV2AssetTracker for quiet |lead| <= 5bp gate!)
        self.alpha_bias = 2.0 / (600.0 + 1.0)
        self.venues = ALL_GAP_VENUES + ("cb_usd",)
        self.bias: dict[str, float] = {v: 0.0 for v in self.venues}
        self.bias_cnt: dict[str, int] = {v: 0 for v in self.venues}
        self.last_lead_raw: float = 0.0

        # Shifted index return volatility & 1800s mean reversion history
        self.prev_idx: float = np.nan
        self.last_sec_ts: int = 0
        self.r2_rm = _O1RollingMeanValid(300, 30)
        self.idx_ring_1800: deque[tuple[int, float]] = deque(maxlen=2000)

        # Pillar 1: 3-ex Options RR25 skew demeaned 1800s, rms 7200s
        self.opt1_keys = ("opt1_rr25_skew", "byb_opt1_rr25_skew", "gate_opt1_rr25_skew")
        self.opt1_dm = {k: _O1CausalDemean(1800, 120) for k in self.opt1_keys}
        self.opt1_zs = {k: _O1CausalRMSScale(7200, 240) for k in self.opt1_keys}

        # Pillar 2: 4-ex 600s VWAP perp taker flow reversal, rms 3600s
        self.perp_fv = ("fut", "byb_perp", "okx_perp", "gate_perp")
        self.perp_num = {fv: _O1RollingSumZero(600) for fv in self.perp_fv}
        self.perp_den = {fv: _O1RollingSumZero(600) for fv in self.perp_fv}
        self.perp_zs = {fv: _O1CausalRMSScale(3600, 120) for fv in self.perp_fv}

        # Pillar 3: L2 near-book reversal (Binance 0-10bp 60s avg + Bybit top200 30s avg), rms 3600s
        self.bin010_rm = _O1RollingMeanValid(60, 15)
        self.bin010_zs = _O1CausalRMSScale(3600, 120)
        self.byb200_rm = _O1RollingMeanValid(30, 5)
        self.byb200_zs = _O1CausalRMSScale(3600, 120)

        # Pillar 4: Crowd log L/S ratio demeaned 3600s, rms 7200s
        self.ls_keys = ("met_global_ls", "met_top_acct_ls", "byb_acct_ls", "gate_lsr_acct")
        self.ls_dm = {k: _O1CausalDemean(3600, 240) for k in self.ls_keys}
        self.ls_zs = {k: _O1CausalRMSScale(7200, 240) for k in self.ls_keys}

        # Pillar 5: 3-ex 600s log-compressed liquidation exhaustion, rms 3600s
        self.liq_b_sum = _O1RollingSumZero(600)
        self.liq_s_sum = _O1RollingSumZero(600)
        self.liq_zs = _O1CausalRMSScale(3600, 120)

        # Pillar 6: 1800s index mean reversion, rms 7200s
        self.mr_zs = _O1CausalRMSScale(7200, 240)

        # Latest stepped causal state
        self.last_score: float = np.nan
        self.last_pillars: dict[str, float] = {}
        self.last_n_pillars: int = 0
        self.last_lead_bps: float = np.nan
        self.last_n_live: int = 0
        self.last_idx: float = np.nan

    def _compute_lead_and_update(self, row: dict, idx: float, update_bias: bool) -> tuple[float, int]:
        a = self.asset
        gaps: dict[str, float] = {}
        val: dict[str, bool] = {}
        new_lrs: dict[str, float] = {}
        for v in self.venues:
            px = _f(row.get(f"{a}_{v}_sn840_mid"))
            if not (np.isfinite(px) and px > 0.0):
                px = _f(row.get(f"{a}_{v}_mid"))
            if np.isfinite(px) and px > 0.0 and np.isfinite(idx) and idx > 0.0:
                lr = float(np.log(px / idx))
                if abs(lr) <= 0.02:
                    new_lrs[v] = lr
                    b_prev = self.bias[v] if self.bias_cnt[v] >= 20 else 0.0
                    g = lr - b_prev
                    gaps[v] = 0.015 if g > 0.015 else (-0.015 if g < -0.015 else g)
                    val[v] = True
                    continue
            gaps[v] = 0.0
            val[v] = False
        cb_ok = val["cb"] or val["cb_usd"]
        cb_g = gaps["cb"] if val["cb"] else (gaps["cb_usd"] if val["cb_usd"] else 0.0)
        w_sum = 0.30 * val["bin"] + 0.25 * val["byb"] + 0.25 * val["okx"] + 0.20 * cb_ok
        leaders = (
            (0.30 * gaps["bin"] + 0.25 * gaps["byb"] + 0.25 * gaps["okx"] + 0.20 * cb_g) / w_sum
            if w_sum > 0.20 else np.nan
        )
        n_live = int(val["bin"]) + int(val["byb"]) + int(val["okx"]) + int(cb_ok) + int(val["gate"]) + int(val["kc"]) + int(val["bg"]) + int(val["mexc"])
        if update_bias:
            for v, lr in new_lrs.items():
                if self.bias_cnt[v] == 0:
                    self.bias[v] = lr
                else:
                    self.bias[v] = (1.0 - self.alpha_bias) * self.bias[v] + self.alpha_bias * lr
                self.bias_cnt[v] += 1
        return leaders, n_live

    def step(self, row_causal: dict) -> dict | None:
        """
        Advance ALL rolling buffers by 1 strictly causal second (`row_causal` holds
        already-shifted `.001s` features `<= (t-1).001s`, `sn840_*` mids from `(t-1).840s`,
        and `l2_*` metrics strictly `<= t - 60s`).
        """
        a = self.asset
        sec_ts = int(row_causal.get("ts_sec") or 0)
        idx = _f(row_causal.get(f"{a}_dec_idx"))
        if not (np.isfinite(idx) and idx > 0.0):
            idx = _f(row_causal.get(f"{a}_idx"))
        ok_idx = bool(np.isfinite(idx) and idx > 0.0)

        gap_ok = (self.last_sec_ts <= 0) or (sec_ts <= 0) or (0 < (sec_ts - self.last_sec_ts) <= 5)
        r1 = 0.0
        if ok_idx and np.isfinite(self.prev_idx) and self.prev_idx > 0.0 and gap_ok:
            r1 = float(np.log(idx / self.prev_idx))
        m2_r = self.r2_rm.push(r1 * r1)
        sig10 = max(float(np.sqrt(max(m2_r, 0.0) * 600.0)), 1.5e-4) if np.isfinite(m2_r) else np.nan
        if ok_idx:
            self.prev_idx = idx
        if sec_ts > 0:
            self.last_sec_ts = sec_ts

        # Index 1800s history lookup (strictly matches offline `1800 <= dt <= 1860`)
        mr_raw = np.nan
        if ok_idx and sec_ts > 0 and np.isfinite(sig10) and sig10 > 0.0:
            ref_px = np.nan
            for t_h, p_h in reversed(self.idx_ring_1800):
                dt = sec_ts - t_h
                if 1800 <= dt <= 1860:
                    ref_px = p_h
                    break
                if dt > 1860:
                    break
            if np.isfinite(ref_px) and ref_px > 0.0:
                rk = float(np.log(idx / ref_px))
                mr_raw = -rk / (sig10 * float(np.sqrt(3.0)))
        if ok_idx and sec_ts > 0:
            if not self.idx_ring_1800 or sec_ts > self.idx_ring_1800[-1][0]:
                self.idx_ring_1800.append((sec_ts, idx))
            elif sec_ts == self.idx_ring_1800[-1][0]:
                self.idx_ring_1800[-1] = (sec_ts, idx)

        # Pillar 1: P_OPT1_SKEW_REV (<= t-60s)
        sk_vals = []
        for k in self.opt1_keys:
            v = _f(row_causal.get(f"l2_{a}_{k}"))
            dm = self.opt1_dm[k].step(v)
            sk_vals.append(self.opt1_zs[k].step(-dm if np.isfinite(dm) else np.nan))
        p_opt1 = _zmean_vals(sk_vals, 1)

        # Pillar 2: P_PERP_FLOW_REV600
        pf_vals = []
        for fv in self.perp_fv:
            fl = _f(row_causal.get(f"{a}_{fv}_flow1s"))
            qv = _f(row_causal.get(f"{a}_{fv}_qv1s"))
            ok_f = np.isfinite(fl) and np.isfinite(qv) and qv > 0.0
            num = self.perp_num[fv].push((fl * qv) if ok_f else 0.0)
            den = self.perp_den[fv].push(qv if ok_f else 0.0)
            vw = (num / den) if den >= 200.0 else 0.0
            pf_vals.append(self.perp_zs[fv].step(-vw))
        p_perp = _zmean_vals(pf_vals, 1)

        # Pillar 3: P_L2_NEAR_REV
        b010 = _f(row_causal.get(f"{a}_bid010"))
        a010 = _f(row_causal.get(f"{a}_ask010"))
        tot010 = b010 + a010
        imb010 = ((b010 - a010) / tot010) if (np.isfinite(b010) and np.isfinite(a010) and tot010 > 0.0) else np.nan
        m60_010 = self.bin010_rm.push(imb010)
        z_b010 = self.bin010_zs.step(-m60_010 if np.isfinite(m60_010) else np.nan)
        t200 = _f(row_causal.get(f"{a}_byb_top200_imb"))
        m30_200 = self.byb200_rm.push(t200)
        z_b200 = self.byb200_zs.step(-m30_200 if np.isfinite(m30_200) else np.nan)
        p_l2 = _zmean_vals([z_b010, z_b200], 1)

        # Pillar 4: P_CROWD_LS_REV60m (<= t-60s)
        ls_vals = []
        for k in self.ls_keys:
            raw_ls = _f(row_causal.get(f"l2_{a}_{k}"))
            lv = float(np.log(max(raw_ls, 1e-6))) if np.isfinite(raw_ls) else np.nan
            dm = self.ls_dm[k].step(lv)
            ls_vals.append(self.ls_zs[k].step(-dm if np.isfinite(dm) else np.nan))
        p_crowd = _zmean_vals(ls_vals, 1)

        # Pillar 5: P_LIQ_LOGEXH_600
        lb3 = (
            (max(_f(row_causal.get(f"{a}_liq_buy_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_liq_buy_qv1s"))) else 0.0)
            + (max(_f(row_causal.get(f"{a}_byb_liq_buy_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_byb_liq_buy_qv1s"))) else 0.0)
            + (max(_f(row_causal.get(f"{a}_okx_liq_buy_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_okx_liq_buy_qv1s"))) else 0.0)
        )
        ls3 = (
            (max(_f(row_causal.get(f"{a}_liq_sell_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_liq_sell_qv1s"))) else 0.0)
            + (max(_f(row_causal.get(f"{a}_byb_liq_sell_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_byb_liq_sell_qv1s"))) else 0.0)
            + (max(_f(row_causal.get(f"{a}_okx_liq_sell_qv1s")), 0.0) if np.isfinite(_f(row_causal.get(f"{a}_okx_liq_sell_qv1s"))) else 0.0)
        )
        sb = max(self.liq_b_sum.push(lb3), 0.0)
        ss = max(self.liq_s_sum.push(ls3), 0.0)
        p_liq = self.liq_zs.step(-(float(np.log1p(sb)) - float(np.log1p(ss))))

        # Pillar 6: P_MR_1800
        p_mr = self.mr_zs.step(mr_raw)

        pillars = {
            "P_OPT1_SKEW_REV": p_opt1,
            "P_PERP_FLOW_REV600": p_perp,
            "P_L2_NEAR_REV": p_l2,
            "P_CROWD_LS_REV60m": p_crowd,
            "P_LIQ_LOGEXH_600": p_liq,
            "P_MR_1800": p_mr,
        }
        p_list = [p_opt1, p_perp, p_l2, p_crowd, p_liq, p_mr]
        score = _zmean_vals(p_list, self.min_pillars)
        n_p = sum(1 for v in p_list if np.isfinite(v))

        leaders, n_live = self._compute_lead_and_update(row_causal, idx, update_bias=ok_idx)
        lead_bps = (leaders * 10000.0) if np.isfinite(leaders) else np.nan
        if np.isfinite(leaders):
            self.last_lead_raw = leaders

        self.last_score = score
        self.last_pillars = pillars
        self.last_n_pillars = n_p
        self.last_lead_bps = lead_bps
        self.last_n_live = n_live
        self.last_idx = idx

        if not ok_idx or not np.isfinite(score):
            return None
        return {
            "idx": idx,
            "score": score,
            "lead_bps": lead_bps if np.isfinite(lead_bps) else 0.0,
            "n_live": n_live,
            "n_pillars": n_p,
            "pillars": pillars,
            "horizon_m": self.horizon_m,
            "quiet_ok": bool(n_live >= 5 and np.isfinite(lead_bps) and abs(lead_bps) <= self.max_abs_lead_bps),
            "triggered": bool(
                n_live >= 5 and np.isfinite(lead_bps) and abs(lead_bps) <= self.max_abs_lead_bps and abs(score) >= self.score_thr
            ),
            "direction": ("LONG" if score >= 0.0 else "SHORT"),
        }

    def peek_subsecond(self, row_sn840: dict, max_stale_sec: int = 5) -> dict | None:
        """
        Read-only T.840s evaluation (zero state mutation).
        Checks instantaneous sn840 `|lead_bps| <= max_abs_lead_bps` paired with latest
        strictly-causal already-stepped B14 score!
        """
        a = self.asset
        sec_ts = int(row_sn840.get("ts_sec") or 0)
        if sec_ts > 0 and self.last_sec_ts > 0 and (sec_ts - self.last_sec_ts) > int(max_stale_sec):
            return None
        idx = _f(row_sn840.get(f"{a}_idx"))
        if not (np.isfinite(idx) and idx > 0.0) or not np.isfinite(self.last_score):
            return None
        leaders, n_live = self._compute_lead_and_update(row_sn840, idx, update_bias=False)
        lead_bps = (leaders * 10000.0) if np.isfinite(leaders) else np.nan
        quiet_ok = bool(n_live >= 5 and np.isfinite(lead_bps) and abs(lead_bps) <= self.max_abs_lead_bps)
        return {
            "idx": idx,
            "score": self.last_score,
            "lead_bps": lead_bps if np.isfinite(lead_bps) else 0.0,
            "n_live": n_live,
            "n_pillars": self.last_n_pillars,
            "pillars": dict(self.last_pillars),
            "horizon_m": self.horizon_m,
            "quiet_ok": quiet_ok,
            "triggered": bool(quiet_ok and abs(self.last_score) >= self.score_thr),
            "direction": ("LONG" if self.last_score >= 0.0 else "SHORT"),
        }


# --- Lightweight Live Sidecar Feed State & Public WS/REST Collectors for 1s V3 ---

_V3_GATE_QUANTO = {"btc": 0.0001, "eth": 0.01}


class _V3SimpleL2Book:
    """Compact L2 book for live `bid010/ask010` (Binance) and `top200_imb` (Bybit Spot)."""

    def __init__(self, max_levels: int = 200):
        self.max_levels = int(max_levels)
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.last_update_id: int = -1
        self.ready: bool = False
        self.resync_needed: bool = False

    def reset(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.last_update_id = -1
        self.ready = False
        self.resync_needed = False

    def _prune_near_mid(self, trigger: int = 2500, keep: int = 1500) -> None:
        if len(self.bids) > trigger:
            top = sorted(self.bids.keys(), reverse=True)[:keep]
            self.bids = {p: self.bids[p] for p in top}
        if len(self.asks) > trigger:
            top = sorted(self.asks.keys())[:keep]
            self.asks = {p: self.asks[p] for p in top}

    def load_bin_snapshot(self, book: dict, buffered_diffs: list[dict] | None = None) -> None:
        self.bids = {float(p): float(q) for p, q in book.get("bids", []) if float(q) > 0}
        self.asks = {float(p): float(q) for p, q in book.get("asks", []) if float(q) > 0}
        self.last_update_id = int(book.get("lastUpdateId", -1))
        self.ready = bool(self.bids and self.asks and self.last_update_id > 0)
        self.resync_needed = False
        if self.ready and buffered_diffs:
            first_applied = False
            for d in buffered_diffs:
                u_first, u_last = int(d.get("U", 0)), int(d.get("u", 0))
                if u_last < self.last_update_id:
                    continue
                if not first_applied:
                    if u_first <= self.last_update_id <= u_last:
                        self._apply_bin_levels(d, u_last)
                        first_applied = True
                    else:
                        self.ready = False
                        self.resync_needed = True
                        return
                elif not self.apply_bin_diff(d):
                    return

    def _apply_bin_levels(self, d: dict, u_last: int) -> None:
        for p_s, q_s in d.get("b", []):
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q
        for p_s, q_s in d.get("a", []):
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q
        self.last_update_id = u_last
        self._prune_near_mid()

    def apply_bin_diff(self, d: dict) -> bool:
        if not self.ready:
            return False
        u_first, u_last, pu = int(d.get("U", 0)), int(d.get("u", 0)), int(d.get("pu", -1))
        if u_last <= self.last_update_id:
            return True
        if not ((u_first <= self.last_update_id + 1 <= u_last) or pu == self.last_update_id):
            self.ready = False
            self.resync_needed = True
            return False
        self._apply_bin_levels(d, u_last)
        return True

    def apply_byb(self, msg_type: str, data: dict) -> None:
        is_snap = (msg_type == "snapshot") or (int(data.get("u") or 0) == 1)
        if is_snap:
            self.bids = {float(p): float(q) for p, q in (data.get("b") or []) if float(q) > 0}
            self.asks = {float(p): float(q) for p, q in (data.get("a") or []) if float(q) > 0}
            self.ready = bool(self.bids and self.asks)
            return
        if not self.ready:
            return
        for p_s, q_s in data.get("b") or []:
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q
        for p_s, q_s in data.get("a") or []:
            p, q = float(p_s), float(q_s)
            if q <= 0.0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q
        lim = self.max_levels + 80
        if len(self.bids) > lim:
            keep = sorted(self.bids.keys(), reverse=True)[: self.max_levels + 20]
            self.bids = {p: self.bids[p] for p in keep}
        if len(self.asks) > lim:
            keep = sorted(self.asks.keys())[: self.max_levels + 20]
            self.asks = {p: self.asks[p] for p in keep}

    def band010(self) -> tuple[float, float]:
        if not self.ready or not self.bids or not self.asks:
            return np.nan, np.nan
        bb, ba = max(self.bids.keys()), min(self.asks.keys())
        mid = 0.5 * (bb + ba)
        if mid <= 0.0:
            return np.nan, np.nan
        lo, hi = mid * 0.9990, mid * 1.0010
        bn = sum(p * q for p, q in self.bids.items() if p >= lo)
        an = sum(p * q for p, q in self.asks.items() if p <= hi)
        return float(bn), float(an)

    def top200_imb(self) -> float:
        if not self.ready or not self.bids or not self.asks:
            return np.nan
        sb = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[:200]
        sa = sorted(self.asks.items(), key=lambda x: x[0])[:200]
        bn = sum(p * q for p, q in sb)
        an = sum(p * q for p, q in sa)
        tot = bn + an
        return ((bn - an) / tot) if tot > 0.0 else 0.0


class V3MicroFeedState:
    """Sidecar live 1s trade/L2/liq/1m-regime state for `QuietMicroV3Tracker` (zero impact on V2/V2.3)."""

    def __init__(self):
        self.assets = ("btc", "eth")
        self.bin_books = {"btc": _V3SimpleL2Book(1000), "eth": _V3SimpleL2Book(1000)}
        self.byb_books = {"btc": _V3SimpleL2Book(200), "eth": _V3SimpleL2Book(200)}
        # [qv, tbqv] per second per venue
        self.tr_acc: dict[tuple[str, str], list[float]] = {
            (v, a): [0.0, 0.0] for v in ("fut", "byb_perp", "okx_perp", "gate_perp") for a in self.assets
        }
        # 1s liquidation accumulators (from Shadow1sFeedState diffing or direct callback)
        self.liq_sec: dict[tuple[str, str], list[float]] = {
            (v, a): [0.0, 0.0] for v in ("bin", "byb", "okx") for a in self.assets
        }
        # Timestamped 1m L2 regime ring: (ts_sec, dict_of_l2_keys) — strictly queried with ts_sec <= now - 60!
        self.l2_hist: deque[tuple[int, dict[str, float]]] = deque(maxlen=120)

    def add_trade(self, venue: str, asset: str, notl_usd: float, is_buy: bool) -> None:
        if asset not in self.assets or not np.isfinite(notl_usd) or notl_usd <= 0.0:
            return
        acc = self.tr_acc.get((venue, asset))
        if acc is None:
            return
        acc[0] += float(notl_usd)
        if is_buy:
            acc[1] += float(notl_usd)

    def add_liq(self, venue: str, asset: str, order_side: str, notl_usd: float) -> None:
        if asset not in self.assets or not np.isfinite(notl_usd) or notl_usd <= 0.0:
            return
        acc = self.liq_sec.get((venue, asset))
        if acc is None:
            return
        su = str(order_side).upper()
        if su == "BUY":
            acc[0] += float(notl_usd)
        elif su == "SELL":
            acc[1] += float(notl_usd)

    def latest_l2_delayed(self, sec_ts: int, delay_sec: int = 60, max_age_sec: int = 360) -> dict[str, float]:
        cut = int(sec_ts) - int(delay_sec)
        min_ts = int(sec_ts) - int(max_age_sec)
        for ts_m, d in reversed(self.l2_hist):
            if ts_m <= cut:
                return d if ts_m >= min_ts else {}
        return {}

    def consume_second_row(self, sec_ts: int, base_row: dict) -> dict:
        """Consume completed 1s accumulators & merge strictly delayed `<= t-60s` L2 regime keys."""
        row = dict(base_row)
        row["ts_sec"] = int(sec_ts)
        l2_d = self.latest_l2_delayed(sec_ts, delay_sec=60)
        row.update(l2_d)
        for a in self.assets:
            for v in ("fut", "byb_perp", "okx_perp", "gate_perp"):
                qv, tb = self.tr_acc[(v, a)]
                self.tr_acc[(v, a)] = [0.0, 0.0]
                row[f"{a}_{v}_qv1s"] = qv
                row[f"{a}_{v}_flow1s"] = ((2.0 * tb - qv) / qv) if qv > 0.0 else 0.0
            b010, a010 = self.bin_books[a].band010()
            row[f"{a}_bid010"] = b010
            row[f"{a}_ask010"] = a010
            row[f"{a}_byb_top200_imb"] = self.byb_books[a].top200_imb()
            # Consume 1s liq buckets
            for v_src, pref in (("bin", ""), ("byb", "byb_"), ("okx", "okx_")):
                lb, ls = self.liq_sec[(v_src, a)]
                self.liq_sec[(v_src, a)] = [0.0, 0.0]
                row[f"{a}_{pref}liq_buy_qv1s"] = lb
                row[f"{a}_{pref}liq_sell_qv1s"] = ls
        return row


async def ws_binance_v3_micro(session: aiohttp.ClientSession, v3: V3MicroFeedState) -> None:
    """Binance Futures @aggTrade + @depth@100ms + @forceOrder for V3 live micro state."""
    url_tr = "wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade/ethusdt@aggTrade/btcusdt@forceOrder/ethusdt@forceOrder"
    url_dp = "wss://fstream.binance.com/public/stream?streams=btcusdt@depth@100ms/ethusdt@depth@100ms"

    async def _run_tr():
        att = 0
        while True:
            try:
                async with session.ws_connect(url_tr, heartbeat=25.0, timeout=15.0) as ws:
                    att = 0
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            continue
                        d = json.loads(msg.data)
                        d = d.get("data", d)
                        ev = d.get("e")
                        if ev == "aggTrade":
                            sym = str(d.get("s", "")).upper()
                            a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                            if a:
                                notl = float(d.get("p") or 0.0) * float(d.get("q") or 0.0)
                                v3.add_trade("fut", a, notl, is_buy=(not bool(d.get("m", False))))
                        elif ev == "forceOrder":
                            o = d.get("o") or {}
                            sym = str(o.get("s", "")).upper()
                            a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                            if a:
                                px = float(o.get("ap") or 0.0) or float(o.get("p") or 0.0)
                                qty = float(o.get("z") or 0.0) or float(o.get("l") or 0.0) or float(o.get("q") or 0.0)
                                v3.add_liq("bin", a, str(o.get("S", "")), px * qty)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                delay = min(30, 1 << min(5, att)); att += 1
                print(f"[{utc_str(time.time())}] [WS bin_v3_tr] err: {e} (retry {delay}s)", flush=True)
                await asyncio.sleep(delay)

    async def _run_dp():
        syncing: dict[str, bool] = {"btc": False, "eth": False}
        diff_buf: dict[str, list[dict]] = {"btc": [], "eth": []}
        last_sync_ts: dict[str, float] = {"btc": 0.0, "eth": 0.0}

        async def _sync_with_buffer(sym: str, a: str, force: bool = False) -> None:
            now_s = time.monotonic()
            if syncing[a] or (not force and (now_s - last_sync_ts[a]) < 5.0):
                return
            syncing[a] = True
            last_sync_ts[a] = now_s
            diff_buf[a] = []
            try:
                async with session.get(
                    f"https://fapi.binance.com/fapi/v1/depth?symbol={sym}&limit=1000",
                    timeout=aiohttp.ClientTimeout(total=6),
                ) as r:
                    if r.status == 200:
                        snap = await r.json()
                        v3.bin_books[a].load_bin_snapshot(snap, diff_buf[a])
                    else:
                        v3.bin_books[a].ready = False
                        v3.bin_books[a].resync_needed = True
            except Exception:
                v3.bin_books[a].ready = False
                v3.bin_books[a].resync_needed = True
            finally:
                diff_buf[a] = []
                syncing[a] = False

        att = 0
        while True:
            try:
                async with session.ws_connect(url_dp, heartbeat=25.0, timeout=15.0) as ws:
                    att = 0
                    for a_r in ("btc", "eth"):
                        v3.bin_books[a_r].reset()
                        asyncio.create_task(_sync_with_buffer("ETHUSDT" if a_r == "eth" else "BTCUSDT", a_r, force=True))
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            continue
                        d = json.loads(msg.data)
                        d = d.get("data", d)
                        sym = str(d.get("s", "")).upper()
                        a = "eth" if sym.startswith("ETH") else ("btc" if sym.startswith("BTC") else "")
                        if not a:
                            continue
                        if syncing[a]:
                            if len(diff_buf[a]) < 200:
                                diff_buf[a].append(d)
                            continue
                        if not v3.bin_books[a].ready or v3.bin_books[a].resync_needed:
                            v3.bin_books[a].resync_needed = False
                            asyncio.create_task(_sync_with_buffer(sym, a))
                            continue
                        if not v3.bin_books[a].apply_bin_diff(d) and v3.bin_books[a].resync_needed:
                            v3.bin_books[a].resync_needed = False
                            asyncio.create_task(_sync_with_buffer(sym, a))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                delay = min(30, 1 << min(5, att)); att += 1
                print(f"[{utc_str(time.time())}] [WS bin_v3_dp] err: {e} (retry {delay}s)", flush=True)
                await asyncio.sleep(delay)

    await asyncio.gather(_run_tr(), _run_dp())


async def ws_bybit_v3_micro(session: aiohttp.ClientSession, v3: V3MicroFeedState) -> None:
    """Bybit Spot `orderbook.200` + Linear `publicTrade` (excludes BT==True block trades!) + `allLiquidation`."""
    async def _spot():
        att = 0
        while True:
            try:
                async with session.ws_connect("wss://stream.bybit.com/v5/public/spot", heartbeat=20.0, timeout=15.0) as ws:
                    att = 0
                    for a_r in ("btc", "eth"):
                        v3.byb_books[a_r].reset()
                    await ws.send_json({"op": "subscribe", "args": ["orderbook.200.BTCUSDT", "orderbook.200.ETHUSDT"]})
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            continue
                        js = json.loads(msg.data)
                        topic = str(js.get("topic", ""))
                        if not topic.startswith("orderbook.200."):
                            continue
                        a = "eth" if "ETHUSDT" in topic else ("btc" if "BTCUSDT" in topic else "")
                        if a and js.get("data"):
                            v3.byb_books[a].apply_byb(str(js.get("type", "")), js["data"])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                delay = min(30, 1 << min(5, att)); att += 1
                print(f"[{utc_str(time.time())}] [WS byb_v3_sp] err: {e} (retry {delay}s)", flush=True)
                await asyncio.sleep(delay)

    async def _lin():
        att = 0
        while True:
            try:
                async with session.ws_connect("wss://stream.bybit.com/v5/public/linear", heartbeat=20.0, timeout=15.0) as ws:
                    att = 0
                    await ws.send_json({"op": "subscribe", "args": [
                        "publicTrade.BTCUSDT", "publicTrade.ETHUSDT",
                        "allLiquidation.BTCUSDT", "allLiquidation.ETHUSDT",
                    ]})
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            continue
                        js = json.loads(msg.data)
                        topic = str(js.get("topic", ""))
                        d = js.get("data")
                        if not d:
                            continue
                        a = "eth" if "ETHUSDT" in topic else ("btc" if "BTCUSDT" in topic else "")
                        if not a:
                            continue
                        items = d if isinstance(d, list) else [d]
                        if topic.startswith("publicTrade."):
                            for tr in items:
                                # Exact match to record_1s_shadow_index.py: EXCLUDE block trades (BT == True)!
                                if not isinstance(tr, dict) or bool(tr.get("BT", False)):
                                    continue
                                notl = float(tr.get("p") or 0.0) * float(tr.get("v") or 0.0)
                                v3.add_trade("byb_perp", a, notl, is_buy=(str(tr.get("S", "")).upper() == "BUY"))
                        elif topic.startswith("allLiquidation."):
                            for liq in items:
                                if not isinstance(liq, dict):
                                    continue
                                notl = float(liq.get("p") or 0.0) * float(liq.get("v") or 0.0)
                                s_raw = str(liq.get("S", "")).strip().upper()
                                order_side = "SELL" if s_raw == "BUY" else ("BUY" if s_raw == "SELL" else "")
                                if order_side:
                                    v3.add_liq("byb", a, order_side, notl)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                delay = min(30, 1 << min(5, att)); att += 1
                print(f"[{utc_str(time.time())}] [WS byb_v3_lin] err: {e} (retry {delay}s)", flush=True)
                await asyncio.sleep(delay)

    await asyncio.gather(_spot(), _lin())


async def ws_okx_v3_perp_trades(session: aiohttp.ClientSession, v3: V3MicroFeedState) -> None:
    url = "wss://ws.okx.com:8443/ws/v5/public"
    sub = {"op": "subscribe", "args": [
        {"channel": "trades", "instId": "BTC-USDT-SWAP"},
        {"channel": "trades", "instId": "ETH-USDT-SWAP"},
        {"channel": "liquidation-orders", "instType": "SWAP"},
    ]}
    ctval = {"btc": 0.01, "eth": 0.1}
    att = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                att = 0
                await ws.send_json(sub)
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    ch = str(arg.get("channel", ""))
                    rows = js.get("data") or []
                    if ch == "trades":
                        inst = str(arg.get("instId", ""))
                        a = "eth" if inst.startswith("ETH") else ("btc" if inst.startswith("BTC") else "")
                        if not a:
                            continue
                        mult = ctval[a]
                        for tr in rows:
                            px = float(tr.get("px") or 0.0); sz = float(tr.get("sz") or 0.0)
                            if px > 0.0 and sz > 0.0:
                                v3.add_trade("okx_perp", a, px * sz * mult, is_buy=(str(tr.get("side", "")).lower() == "buy"))
                    elif ch == "liquidation-orders":
                        for row in rows:
                            ir = str(row.get("instId", "")).upper()
                            if ir not in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
                                continue
                            a_l = "eth" if ir.startswith("ETH") else "btc"
                            mult = ctval[a_l]
                            for det in (row.get("details") if isinstance(row.get("details"), list) else [row]):
                                if not isinstance(det, dict):
                                    continue
                                px = float(det.get("bkPx") or det.get("px") or 0.0); sz = float(det.get("sz") or 0.0)
                                if px > 0.0 and sz > 0.0:
                                    v3.add_liq("okx", a_l, str(det.get("side") or ""), px * sz * mult)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, att)); att += 1
            print(f"[{utc_str(time.time())}] [WS okx_v3_tr] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


async def ws_gate_v3_perp_trades(session: aiohttp.ClientSession, v3: V3MicroFeedState) -> None:
    url = "wss://fx-ws.gateio.ws/v4/ws/usdt"
    att = 0
    while True:
        try:
            async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                att = 0
                await ws.send_json({
                    "time": int(time.time()), "channel": "futures.trades",
                    "event": "subscribe", "payload": ["BTC_USDT", "ETH_USDT"],
                })
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                        continue
                    js = json.loads(msg.data)
                    if js.get("channel") != "futures.trades" or js.get("event") != "update":
                        continue
                    res = js.get("result") or []
                    for tr in (res if isinstance(res, list) else [res]):
                        if not isinstance(tr, dict):
                            continue
                        cn = str(tr.get("contract", "")).upper()
                        a = "eth" if cn == "ETH_USDT" else ("btc" if cn == "BTC_USDT" else "")
                        if not a:
                            continue
                        px = float(tr.get("price") or 0.0); sz = float(tr.get("size") or 0.0)
                        if px > 0.0 and sz != 0.0:
                            v3.add_trade("gate_perp", a, px * abs(sz) * _V3_GATE_QUANTO[a], is_buy=(sz > 0.0))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            delay = min(30, 1 << min(5, att)); att += 1
            print(f"[{utc_str(time.time())}] [WS gate_v3_tr] err: {e} (retry {delay}s)", flush=True)
            await asyncio.sleep(delay)


def _interp_rr25_from_pts(calls: list[tuple[float, float]], puts: list[tuple[float, float]]) -> float:
    def _at(pts: list[tuple[float, float]], target: float) -> float:
        if not pts:
            return np.nan
        pts = sorted(pts, key=lambda x: x[0])
        for i in range(len(pts) - 1):
            d0, iv0 = pts[i]; d1, iv1 = pts[i + 1]
            if d0 <= target <= d1:
                return (0.5 * (iv0 + iv1)) if abs(d1 - d0) < 1e-9 else (iv0 + (target - d0) / (d1 - d0) * (iv1 - iv0))
        bd, biv = min(pts, key=lambda x: abs(x[0] - target))
        return biv if abs(bd - target) <= 0.12 else np.nan
    c25 = _at(calls, 0.25)
    p25 = _at(puts, -0.25)
    return (c25 - p25) if (np.isfinite(c25) and np.isfinite(p25)) else np.nan


def _parse_yymmdd_ts(code: str) -> float | None:
    if not code or len(code) != 6 or not code.isdigit():
        return None
    try:
        return datetime(2000 + int(code[0:2]), int(code[2:4]), int(code[4:6]), 8, 0, 0, tzinfo=timezone.utc).timestamp()
    except Exception:
        return None


def _parse_bin_opt1_rr25(mark_rows: object, now_ts: float) -> dict[str, float]:
    """Match `record_l2_metrics.py` exactly: nearest expiry >= 4h with >=3 calls AND >=3 puts."""
    out: dict[str, float] = {}
    if not isinstance(mark_rows, list):
        return out
    by_a: dict[str, dict[str, dict[str, list[tuple[float, float]]]]] = {"btc": {}, "eth": {}}
    exp_ts_map: dict[str, float] = {}
    for r in mark_rows:
        if not isinstance(r, dict):
            continue
        parts = str(r.get("symbol", "")).upper().split("-")
        if len(parts) != 4 or parts[0] not in ("BTC", "ETH") or parts[3] not in ("C", "P"):
            continue
        ets = exp_ts_map.get(parts[1])
        if ets is None:
            ets = _parse_yymmdd_ts(parts[1])
            if ets is None:
                continue
            exp_ts_map[parts[1]] = ets
        if (ets - now_ts) < 4.0 * 3600.0:
            continue
        try:
            iv, dl = float(r.get("markIV") or 0.0), float(r["delta"])
        except Exception:
            continue
        if 0.05 <= iv <= 5.0 and np.isfinite(dl):
            by_a[parts[0].lower()].setdefault(parts[1], {"C": [], "P": []})[parts[3]].append((dl, iv))
    for a in ("btc", "eth"):
        exps = sorted(
            (exp_ts_map[e], e) for e, b in by_a[a].items() if len(b["C"]) >= 3 and len(b["P"]) >= 3
        )
        if exps:
            d0 = by_a[a][exps[0][1]]
            rr = _interp_rr25_from_pts(d0["C"], d0["P"])
            if np.isfinite(rr):
                out[f"l2_{a}_opt1_rr25_skew"] = rr
    return out


def _parse_byb_opt1_rr25(js: object, asset: str, now_ts: float) -> float:
    """Match `record_l2_metrics.py` exactly: nearest expiry >= 4h with >=3 calls AND >=3 puts."""
    if not isinstance(js, dict):
        return np.nan
    items = (js.get("result") or {}).get("list") or []
    by_e: dict[str, dict[str, list[tuple[float, float]]]] = {}
    exp_ts_map: dict[str, float] = {}
    for r in items:
        if not isinstance(r, dict):
            continue
        parts = str(r.get("symbol", "")).upper().split("-")
        if len(parts) < 4 or parts[3] not in ("C", "P"):
            continue
        ets = exp_ts_map.get(parts[1])
        if ets is None:
            try:
                ets = datetime.strptime(parts[1], "%d%b%y").replace(hour=8, tzinfo=timezone.utc).timestamp()
            except Exception:
                continue
            exp_ts_map[parts[1]] = ets
        if (ets - now_ts) < 4.0 * 3600.0:
            continue
        try:
            iv, dl = float(r.get("markIv") or 0.0), float(r["delta"])
        except Exception:
            continue
        if 0.05 <= iv <= 5.0 and np.isfinite(dl):
            by_e.setdefault(parts[1], {"C": [], "P": []})[parts[3]].append((dl, iv))
    exps = sorted(
        (exp_ts_map[e], e) for e, b in by_e.items() if len(b["C"]) >= 3 and len(b["P"]) >= 3
    )
    if not exps:
        return np.nan
    return _interp_rr25_from_pts(by_e[exps[0][1]]["C"], by_e[exps[0][1]]["P"])


def _parse_gate_opt1_rr25(rows: object, now_ts: float) -> float:
    """Match `record_l2_metrics.py` exactly: use `expiration_time`, `parts[-1]`, >=3 calls AND >=3 puts."""
    if not isinstance(rows, list):
        return np.nan
    by_e: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        parts = str(r.get("name", "")).upper().split("-")
        if len(parts) < 4 or parts[-1] not in ("C", "P"):
            continue
        try:
            ets = int(r.get("expiration_time") or 0)
            iv, dl = float(r.get("mark_iv") or 0.0), float(r["delta"])
        except Exception:
            continue
        if ets <= 0 or (ets - now_ts) < 4.0 * 3600.0 or not (0.05 <= iv <= 5.0 and np.isfinite(dl)):
            continue
        by_e.setdefault(ets, {"C": [], "P": []})[parts[-1]].append((dl, iv))
    exps = sorted(
        ets for ets, b in by_e.items() if len(b["C"]) >= 3 and len(b["P"]) >= 3
    )
    if not exps:
        return np.nan
    return _interp_rr25_from_pts(by_e[exps[0]]["C"], by_e[exps[0]]["P"])


async def poll_v3_l2_regime(session: aiohttp.ClientSession, v3: V3MicroFeedState, interval_sec: float = 60.0) -> None:
    """
    Lightweight 60s public zero-auth REST collector for B14's `opt1_rr25_skew` & `crowd L/S` pillars.
    Minute-aligned and stamped AFTER polling completes (matching `record_l2_metrics.py:1200`) so
    `latest_l2_delayed(sec_ts, 60)` strictly guarantees `ts_sec <= t - 60s`.
    """
    to = aiohttp.ClientTimeout(total=8)
    while True:
        snap: dict[str, float] = {}
        now_ts = time.time()
        try:
            async def _get(url: str):
                async with session.get(url, timeout=to) as r:
                    return (await r.json()) if r.status == 200 else None

            res = await asyncio.gather(
                _get("https://eapi.binance.com/eapi/v1/mark"),
                _get("https://api.bybit.com/v5/market/tickers?category=option&baseCoin=BTC"),
                _get("https://api.bybit.com/v5/market/tickers?category=option&baseCoin=ETH"),
                _get("https://api.gateio.ws/api/v4/options/tickers?underlying=BTC_USDT"),
                _get("https://api.gateio.ws/api/v4/options/tickers?underlying=ETH_USDT"),
                _get("https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=BTCUSDT&period=5m&limit=1"),
                _get("https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=ETHUSDT&period=5m&limit=1"),
                _get("https://fapi.binance.com/futures/data/topLongShortAccountRatio?symbol=BTCUSDT&period=5m&limit=1"),
                _get("https://fapi.binance.com/futures/data/topLongShortAccountRatio?symbol=ETHUSDT&period=5m&limit=1"),
                _get("https://api.bybit.com/v5/market/account-ratio?category=linear&symbol=BTCUSDT&period=5min&limit=1"),
                _get("https://api.bybit.com/v5/market/account-ratio?category=linear&symbol=ETHUSDT&period=5min&limit=1"),
                _get("https://api.gateio.ws/api/v4/futures/usdt/contract_stats?contract=BTC_USDT&interval=5m&limit=1"),
                _get("https://api.gateio.ws/api/v4/futures/usdt/contract_stats?contract=ETH_USDT&interval=5m&limit=1"),
                return_exceptions=True,
            )
            snap.update(_parse_bin_opt1_rr25(res[0], now_ts))
            for a, js in (("btc", res[1]), ("eth", res[2])):
                rr = _parse_byb_opt1_rr25(js, a, now_ts)
                if np.isfinite(rr):
                    snap[f"l2_{a}_byb_opt1_rr25_skew"] = rr
            for a, js in (("btc", res[3]), ("eth", res[4])):
                rr = _parse_gate_opt1_rr25(js, now_ts)
                if np.isfinite(rr):
                    snap[f"l2_{a}_gate_opt1_rr25_skew"] = rr
            # Crowd L/S Ratios
            for key, js in (
                ("l2_btc_met_global_ls", res[5]), ("l2_eth_met_global_ls", res[6]),
                ("l2_btc_met_top_acct_ls", res[7]), ("l2_eth_met_top_acct_ls", res[8]),
            ):
                if isinstance(js, list) and js:
                    try:
                        snap[key] = float(js[-1]["longShortRatio"])
                    except Exception:
                        pass
            for key, js in (("l2_btc_byb_acct_ls", res[9]), ("l2_eth_byb_acct_ls", res[10])):
                if isinstance(js, dict):
                    items = (js.get("result") or {}).get("list") or []
                    if items:
                        try:
                            br, sr = float(items[0]["buyRatio"]), float(items[0]["sellRatio"])
                            if sr > 0:
                                snap[key] = br / sr
                        except Exception:
                            pass
            for key, js in (("l2_btc_gate_lsr_acct", res[11]), ("l2_eth_gate_lsr_acct", res[12])):
                if isinstance(js, list) and js:
                    try:
                        v = float(js[-1].get("lsr_account") or 0.0)
                        if v > 0:
                            snap[key] = v
                    except Exception:
                        pass
            if snap:
                v3.l2_hist.append((int(time.time()), snap))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[{utc_str(time.time())}] [POLL v3_l2] err: {e}", flush=True)
        # Minute-aligned wake-up avoids cumulative drift past 60s
        step_s = max(10.0, float(interval_sec))
        now_done = time.time()
        next_wake = (int(now_done // step_s) + 1) * step_s + 0.45
        await asyncio.sleep(max(1.0, next_wake - now_done))


def _sanitize_json_row(row: dict) -> dict:
    out: dict = {}
    for k, v in row.items():
        if isinstance(v, (bool, int, str)) or v is None:
            out[k] = v
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if np.isfinite(fv):
                out[k] = round(fv, 8)
        elif isinstance(v, np.integer):
            out[k] = int(v)
    return out


def save_v3_warmup_jsonl(path: Path, rows: list[dict]) -> None:
    """Atomically persist up to 7200 causal 1s rows for QuietMicroV3Tracker warm restarts."""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) if path.suffix == ".gz" else (lambda p: p.open("w", encoding="utf-8"))
        with opener(tmp) as f:
            for r in rows:
                f.write(json.dumps(_sanitize_json_row(r), separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    except Exception:
        pass


def load_v3_warmup_jsonl(path: Path, trackers: dict[str, QuietMicroV3Tracker]) -> list[dict]:
    """Chronologically replay persisted V3 rows into `trackers` and return loaded row list (last 7200)."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if path.suffix == ".gz" else (lambda p: p.open("r", encoding="utf-8"))
        with opener(path) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rows.append(json.loads(s))
    except Exception:
        return []
    rows = sorted(rows, key=lambda x: int(x.get("ts_sec") or 0))[-7200:]
    for r in rows:
        for tr in trackers.values():
            tr.step(r)
    return rows
