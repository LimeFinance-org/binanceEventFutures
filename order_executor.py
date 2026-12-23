"""
Pluggable Zero-Latency Order Executor Interface for Binance Event Contracts.

Architecture:
  - `EventContractOrderExecutor`: abstract async interface invoked immediately (<5ms) when a signal fires.
  - `PaperOnlyOrderExecutor`: safe default executor that performs no real API order calls (paper logging only).
  - `CustomApiOrderExecutor`: production template where you plug in your zero-latency execution API endpoint/SDK,
    equipped with built-in idempotency keys, max concurrent position guard, and daily loss circuit breaker.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import aiohttp


@dataclass
class OrderRequest:
    symbol: str                  # "BTCUSDT" | "ETHUSDT"
    horizon_m: int               # 10 | 30 | 60
    direction: str               # "LONG" | "SHORT"
    stake_usdt: float            # e.g. 5.0
    confidence: float            # calibrated win probability in (0.5, 1.0)
    prob_up: float               # calibrated P(UP) in (0.0, 1.0)
    entry_index_price: float     # live Binance Futures indexPrice at trigger moment
    trigger_ts: float            # epoch seconds (UTC)
    client_order_id: str = field(default_factory=lambda: uuid.uuid4().hex[:20])
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderAck:
    accepted: bool
    client_order_id: str
    exchange_order_id: str = ""
    latency_ms: float = 0.0
    reason: str = ""


class RiskGuard:
    """Hard pre-trade risk limits to protect automated zero-latency execution."""

    def __init__(
        self,
        max_open_positions: int = 8,
        max_open_per_symbol: int = 4,
        max_daily_loss_usdt: float = 150.0,
        min_stake_usdt: float = 5.0,
        max_stake_usdt: float = 250.0,
    ):
        self.max_open_positions = int(max_open_positions)
        self.max_open_per_symbol = int(max_open_per_symbol)
        self.max_daily_loss_usdt = float(max_daily_loss_usdt)
        self.min_stake_usdt = float(min_stake_usdt)
        self.max_stake_usdt = float(max_stake_usdt)
        self._daily_pnl: dict[str, float] = {}
        self._seen_keys: set[str] = set()

    def _day_key(self, ts: float) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(ts))

    def record_settled_pnl(self, pnl_usdt: float, settle_ts: float | None = None) -> None:
        dk = self._day_key(settle_ts or time.time())
        self._daily_pnl[dk] = self._daily_pnl.get(dk, 0.0) + float(pnl_usdt)

    def check(self, req: OrderRequest, open_trades: list[dict]) -> tuple[bool, str]:
        if req.client_order_id in self._seen_keys:
            return False, "duplicate_client_order_id"
        if not (self.min_stake_usdt <= req.stake_usdt <= self.max_stake_usdt):
            return False, f"stake_out_of_bounds({req.stake_usdt})"
        if len(open_trades) >= self.max_open_positions:
            return False, f"max_open_positions({len(open_trades)}>={self.max_open_positions})"
        sym_open = sum(1 for t in open_trades if t.get("symbol") == req.symbol)
        if sym_open >= self.max_open_per_symbol:
            return False, f"max_open_per_symbol({req.symbol}:{sym_open}>={self.max_open_per_symbol})"
        day_pnl = self._daily_pnl.get(self._day_key(req.trigger_ts), 0.0)
        if day_pnl <= -abs(self.max_daily_loss_usdt):
            return False, f"daily_loss_circuit_breaker({day_pnl:.2f}<=-{self.max_daily_loss_usdt:.2f})"
        self._seen_keys.add(req.client_order_id)
        if len(self._seen_keys) > 20000:
            self._seen_keys.clear()
        return True, "ok"


class EventContractOrderExecutor(ABC):
    """Abstract async zero-latency executor interface."""

    @abstractmethod
    async def submit_order(self, req: OrderRequest, open_trades: list[dict]) -> OrderAck:
        ...

    def on_settle(self, pnl_usdt: float, settle_ts: float) -> None:
        pass


class PaperOnlyOrderExecutor(EventContractOrderExecutor):
    """Default safe no-op paper executor (never sends real orders)."""

    def __init__(self, risk_guard: RiskGuard | None = None):
        self.risk_guard = risk_guard or RiskGuard(max_open_positions=999, max_open_per_symbol=999, max_daily_loss_usdt=1e9)

    async def submit_order(self, req: OrderRequest, open_trades: list[dict]) -> OrderAck:
        t0 = time.perf_counter()
        ok, reason = self.risk_guard.check(req, open_trades)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return OrderAck(
            accepted=ok,
            client_order_id=req.client_order_id,
            exchange_order_id=f"PAPER-{req.client_order_id[:10]}" if ok else "",
            latency_ms=dt_ms,
            reason=reason,
        )

    def on_settle(self, pnl_usdt: float, settle_ts: float) -> None:
        self.risk_guard.record_settled_pnl(pnl_usdt, settle_ts)


class CustomApiOrderExecutor(EventContractOrderExecutor):
    """
    Zero-latency HTTP/JSON webhook executor template for connecting your live Binance Event Contract API.
    Set `endpoint_url` and `auth_headers` (or override `_dispatch_request`) when going live.
    """

    def __init__(
        self,
        endpoint_url: str,
        auth_headers: dict[str, str] | None = None,
        risk_guard: RiskGuard | None = None,
        timeout_s: float = 2.0,
    ):
        self.endpoint_url = endpoint_url
        self.auth_headers = auth_headers or {}
        self.risk_guard = risk_guard or RiskGuard()
        self.timeout_s = float(timeout_s)
        self._session: aiohttp.ClientSession | None = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=16, keepalive_timeout=60, enable_cleanup_closed=True)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def submit_order(self, req: OrderRequest, open_trades: list[dict]) -> OrderAck:
        t0 = time.perf_counter()
        ok, reason = self.risk_guard.check(req, open_trades)
        if not ok:
            return OrderAck(accepted=False, client_order_id=req.client_order_id, reason=reason)

        payload = {
            "clientOrderId": req.client_order_id,
            "symbol": req.symbol,
            "horizonMinutes": req.horizon_m,
            "direction": req.direction,
            "amountUsdt": round(req.stake_usdt, 2),
            "confidence": round(req.confidence, 5),
            "entryIndexPrice": req.entry_index_price,
            "triggerTsMs": int(req.trigger_ts * 1000),
        }
        try:
            sess = await self._ensure_session()
            async with sess.post(
                self.endpoint_url,
                json=payload,
                headers=self.auth_headers,
                timeout=aiohttp.ClientTimeout(total=self.timeout_s),
            ) as resp:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                body = await resp.text()
                if 200 <= resp.status < 300:
                    return OrderAck(
                        accepted=True,
                        client_order_id=req.client_order_id,
                        exchange_order_id=body[:64],
                        latency_ms=dt_ms,
                        reason="api_ok",
                    )
                return OrderAck(
                    accepted=False,
                    client_order_id=req.client_order_id,
                    latency_ms=dt_ms,
                    reason=f"http_{resp.status}:{body[:120]}",
                )
        except Exception as e:
            return OrderAck(
                accepted=False,
                client_order_id=req.client_order_id,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason=f"exception:{e}",
            )

    def on_settle(self, pnl_usdt: float, settle_ts: float) -> None:
        self.risk_guard.record_settled_pnl(pnl_usdt, settle_ts)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
