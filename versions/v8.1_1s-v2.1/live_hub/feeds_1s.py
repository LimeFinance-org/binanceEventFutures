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

    def update_bbo(self, venue: str, asset: str, bid: float, ask: float, ts_ms: int | None = None) -> None:
        if bid > 0.0 and ask > 0.0 and ask >= bid * 0.99:
            self.mid[(venue, asset)] = 0.5 * (bid + ask)
            self.upd_ms[(venue, asset)] = ts_ms if ts_ms else int(time.time() * 1000)

    def latest_const_upd_ms(self, asset: str) -> int:
        best = 0
        for v in CONST_VENUES + ("cb_usd",):
            u = int(self.upd_ms.get((v, asset), 0) or 0)
            if u > best:
                best = u
        return best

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
    url = "wss://fstream.binance.com/market/stream?streams=btcusdt@markPrice@1s/ethusdt@markPrice@1s"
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
                    if data.get("e") != "markPriceUpdate":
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
    args = ["orderbook.1.BTCUSDT", "orderbook.1.ETHUSDT"] if category == "spot" else ["tickers.BTCUSDT", "tickers.ETHUSDT"]
    cache: dict[str, dict[str, float]] = {"btc": {}, "eth": {}}
    attempt = 0
    while True:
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
                    js = json.loads(msg.data)
                    arg = js.get("arg") or {}
                    inst = str(arg.get("instId", ""))
                    rows = js.get("data") or []
                    if not inst or not rows:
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
