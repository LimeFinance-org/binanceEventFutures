"""
Async Binance Event Contract API Client (Multi-Account In-Memory Credentials Edition).
- Accepts decrypted credentials dict directly in memory (hot-updatable without disk I/O).
- Shares a warm HTTP/1.1 keep-alive session to www.binance.com (~22ms RTT from Tokyo)
  so simultaneous multi-account order placement happens with ZERO handshake delay.
- Never logs or prints x-token, bnc-uuid, or cookie values.
"""

from __future__ import annotations

import json
from typing import Any

import aiohttp

BASE_URL = "https://www.binance.com"
AUTH_ERROR_CODES = {
    "100001001", "100001004", "100001005", "100001008",
    "100002001", "100002002", "100002003",
}
AUTH_ERROR_KEYWORDS = (
    "not logged in", "please log in", "login expired", "token expired",
    "invalid token", "unauthorized", "session expired", "auth failed",
    "未登录", "请登录", "请重新登录", "登录已过期", "登录失效", "凭证失效", "身份验证失败",
)


def _looks_like_auth_error(status: int, code: str, message: str) -> bool:
    if status == 401 or code in AUTH_ERROR_CODES:
        return True
    msg_l = (message or "").lower()
    if any(k in msg_l for k in AUTH_ERROR_KEYWORDS):
        return True
    if status == 403 and ("token" in msg_l or "login" in msg_l or "auth" in msg_l):
        return True
    return False


class AuthExpiredError(RuntimeError):
    """Raised when x-token is expired/invalid (HTTP 401 or Binance auth error code)."""


class BinanceApiError(RuntimeError):
    """Raised on non-000000 Binance API responses."""

    def __init__(self, code: str, message: str, raw: dict | None = None):
        super().__init__(f"Binance API error {code}: {message}")
        self.code = code
        self.message = message
        self.raw = raw or {}


def build_headers(creds: dict[str, Any]) -> dict[str, str]:
    x_token = str(creds.get("x_token") or creds.get("x-token") or "").strip()
    if not x_token:
        return {}
    headers = {
        "x-token": x_token,
        "clienttype": str(creds.get("clienttype") or "ios"),
        "versioncode": str(creds.get("versioncode") or "3.23.4"),
        "lang": str(creds.get("lang") or "zh-CN"),
        "bnc-currency": str(creds.get("bnc_currency") or "CNY"),
        "user-agent": str(creds.get("user_agent") or "BNCAlamofire/5.6.4"),
        "content-type": "application/json",
    }
    bnc_uuid = str(creds.get("bnc_uuid") or creds.get("bnc-uuid") or "").strip()
    if bnc_uuid:
        headers["bnc-uuid"] = bnc_uuid
    extra = creds.get("extra_headers")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if v:
                headers[str(k)] = str(v)
    return headers


class BinanceEventClient:
    def __init__(self, creds: dict[str, Any], session: aiohttp.ClientSession, timeout_sec: float = 12.0):
        self.session = session
        self.timeout = aiohttp.ClientTimeout(total=timeout_sec)
        self._headers: dict[str, str] = build_headers(creds)

    @property
    def has_credentials(self) -> bool:
        return bool(self._headers.get("x-token"))

    def update_credentials(self, creds: dict[str, Any]) -> None:
        self._headers = build_headers(creds)

    async def _req(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        params: dict | None = None,
    ) -> dict[str, Any]:
        if not self._headers.get("x-token"):
            raise AuthExpiredError("missing x-token")
        url = f"{BASE_URL}{path}"
        kwargs: dict[str, Any] = {"headers": self._headers, "timeout": self.timeout}
        if json_body is not None:
            kwargs["json"] = json_body
        if params is not None:
            kwargs["params"] = params

        async with self.session.request(method, url, **kwargs) as resp:
            status = resp.status
            text = await resp.text()
            if status == 401:
                raise AuthExpiredError(f"HTTP 401 on {path}")
            try:
                payload = json.loads(text) if text else {}
            except Exception as exc:
                raise RuntimeError(f"HTTP {status} non-JSON on {path}: {text[:160]}") from exc

            code = str(payload.get("code") or "")
            msg = str(payload.get("message") or payload.get("messageDetail") or "")
            if _looks_like_auth_error(status, code, msg):
                raise AuthExpiredError(f"HTTP {status} Auth code {code or '-'}: {msg or text[:160]}")
            if status >= 400:
                raise BinanceApiError(code or str(status), msg or text[:160], payload)
            if code != "000000" or not payload.get("success", False):
                raise BinanceApiError(code, msg or "unknown", payload)
            return payload

    async def get_futures_balance(self, asset: str = "USDT") -> dict[str, Any] | None:
        res = await self._req("POST", "/bapi/futures/v6/private/future/user-data/user-balance")
        rows = res.get("data") or []
        for row in rows:
            if str(row.get("asset", "")).upper() == asset.upper():
                return row
        return None

    async def get_user_setting(self) -> dict[str, Any]:
        res = await self._req("POST", "/bapi/futures/v1/private/future/event-contract/query-user-setting")
        return res.get("data") or {}

    async def get_user_profile(self) -> dict[str, Any]:
        res = await self._req(
            "POST",
            "/bapi/apex/v2/private/apex/user/current/profile/external/query",
            json_body={"bizCode": "com_app"},
        )
        return res.get("data") or {}

    async def get_available_symbols(self) -> list[dict[str, Any]]:
        res = await self._req("GET", "/bapi/futures/v1/private/future/event-contract/available-symbol")
        data = res.get("data")
        return data if isinstance(data, list) else []

    async def get_ongoing_orders(self, page: int = 1, rows: int = 20) -> dict[str, Any]:
        res = await self._req(
            "POST",
            "/bapi/futures/v2/private/future/event-contract/ongoing-order-list",
            json_body={"page": page, "rows": rows},
        )
        return res.get("data") or {}

    async def get_closed_orders(
        self,
        page: int = 1,
        rows: int = 50,
        start_time: int | None = None,
        end_time: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"page": page, "rows": rows}
        if start_time is not None:
            body["startTime"] = int(start_time)
        if end_time is not None:
            body["endTime"] = int(end_time)
        res = await self._req(
            "POST",
            "/bapi/futures/v1/private/future/event-contract/closed-order-list",
            json_body=body,
        )
        return res.get("data") or {}

    async def get_overall(self, start_time: int | None = None, end_time: int | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if start_time is not None:
            body["startTime"] = int(start_time)
        if end_time is not None:
            body["endTime"] = int(end_time)
        res = await self._req(
            "POST",
            "/bapi/futures/v1/private/future/event-contract/overall",
            json_body=body,
        )
        return res.get("data") or {}

    async def place_order(
        self,
        symbol_name: str,
        direction: str,
        order_amount: float,
        time_increments: str = "TEN_MINUTE",
        payout_ratio: float = 0.80,
        wallet_type: str = "UM",
    ) -> dict[str, Any]:
        body = {
            "payoutRatio": round(float(payout_ratio), 4),
            "walletType": wallet_type,
            "direction": direction.upper(),
            "orderAmount": int(order_amount) if float(order_amount).is_integer() else float(order_amount),
            "symbolName": symbol_name.upper(),
            "timeIncrements": time_increments,
        }
        return await self._req(
            "POST",
            "/bapi/futures/v2/private/future/event-contract/place-order",
            json_body=body,
        )
