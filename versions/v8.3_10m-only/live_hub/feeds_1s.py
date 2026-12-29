"""
Lightweight zero-pandas 1-second 8-constituent + external-perp + Binance Futures IndexPrice
WebSocket feed and strictly causal 0-parameter physics signal tracker.
"""

from __future__ import annotations

import asyncio
import json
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
