"""
SQLite WAL Multi-Account Store for LimeEvent Live Hub (`event-live.limefinance.org`).
- Supports multiple independent Binance Event Contract accounts with AES-256-GCM encrypted credentials.
- Stores per-account orders, bot placements, signal logs, 1-minute equity history, and global engine state.
- Safe for concurrent access between hub_trader.py (writer), hub_web.py (reader/admin writer), and ctl.py.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

from hub_crypto import (
    decrypt_json,
    encrypt_json,
    load_or_create_storage_key,
    mask_credentials,
    normalize_credentials,
    slugify_name,
)

VALID_SIZING_MODES = ("fixed", "aggr_tiered_kelly", "custom_pct")


def normalize_sizing_mode(raw: Any) -> str:
    m = str(raw or "fixed").strip()
    if m == "safe_tiered_kelly":
        return "aggr_tiered_kelly"
    return m if m in VALID_SIZING_MODES else "fixed"


def compute_event_drawdown_from_pnls(pnls_chrono: list[float]) -> tuple[float, float, float]:
    """Return (event_dd, peak_cum_pnl, cur_cum_pnl) from chronological settled event-contract PnLs."""
    cum = 0.0
    peak = 0.0
    for p in pnls_chrono:
        cum += float(p or 0.0)
        if cum > peak:
            peak = cum
    return max(0.0, peak - cum), peak, cum


def default_symbol_bounds(symbol: str, sym_info: dict[str, Any] | None = None) -> tuple[float, float, float]:
    sym_u = str(symbol or "BTCUSDT").upper()
    fallback_max = 125.0 if sym_u == "ETHUSDT" else 250.0
    if sym_info:
        sym_min = float(sym_info.get("min") or 5.0)
        sym_max = float(sym_info.get("max") or fallback_max)
        sym_tick = float(sym_info.get("tick") or 1.0)
    else:
        sym_min, sym_max, sym_tick = 5.0, fallback_max, 1.0
    if sym_min <= 0.0:
        sym_min = 5.0
    if sym_max < sym_min:
        sym_max = max(sym_min, fallback_max)
    if sym_tick <= 0.0:
        sym_tick = 1.0
    return sym_min, sym_max, sym_tick


def _round_to_tick_nearest(val: float, tick: float) -> float:
    t = tick if tick > 0.0 else 1.0
    return round(math.floor(val / t + 0.5) * t, 6)


def _round_to_tick_floor(val: float, tick: float) -> float:
    t = tick if tick > 0.0 else 1.0
    return round(math.floor((val + 1e-9) / t) * t, 6)


def compute_event_sizing(
    *,
    acc: dict[str, Any],
    equity_base: float,
    event_dd: float,
    symbol: str = "BTCUSDT",
    sym_info: dict[str, Any] | None = None,
    engine: str | None = None,
    score: float | None = None,
    v7_cur_thr: float | None = None,
    avail_eff: float | None = None,
    concurrent_locked: float = 0.0,
    s1_aplus_thr: float = 1.45,
) -> dict[str, Any]:
    """
    Adaptive dynamic compounding position sizing for Binance Event Contracts:
      - `fixed`: configured order_amount
      - `aggr_tiered_kelly` (自动复利): tiered Kelly (7.5%/4.5%/3.2%) * signal strength (1.25x A+ / 0.95x std) * dd_brake
      - `custom_pct`: E * (order_pct / 100.0)
    Legacy `safe_tiered_kelly` values are automatically normalized to `aggr_tiered_kelly`.
    All modes are rounded to Binance tick, clamped to live [sym_min, sym_max] (e.g. ETHUSDT<=125U, BTCUSDT<=250U),
    and cash-downgraded to floor(avail_eff) when sym_min <= avail_eff < stake.
    """
    mode = normalize_sizing_mode(acc.get("sizing_mode"))
    E = max(0.0, float(equity_base or 0.0))
    # Discount 50% of currently open / in-flight concurrent exposure so 5-slot flash-crash bursts taper risk
    E_risk = max(0.0, E - 0.5 * max(0.0, float(concurrent_locked or 0.0)))
    ev_dd = max(0.0, float(event_dd or 0.0))
    dd = ev_dd / max(E + ev_dd, 50.0)
    if dd <= 0.18:
        dd_brake = 1.0
    else:
        dd_brake = max(0.45, min(1.0, 1.0 - 1.1 * (dd - 0.18)))

    conf_mult = 1.0
    if mode == "fixed":
        base_amt = float(acc.get("order_amount") or 5.0)
        raw_stake = base_amt
    elif mode == "aggr_tiered_kelly":
        base_amt = (
            min(E_risk, 250.0) * 0.075
            + min(max(E_risk - 250.0, 0.0), 750.0) * 0.045
            + max(E_risk - 1000.0, 0.0) * 0.032
        )
        if engine == "bot_v7" and score is not None:
            thr = float(v7_cur_thr) if (v7_cur_thr is not None and float(v7_cur_thr) > 0.0) else 0.625
            conf_mult = 1.25 if (float(score) - thr) >= 0.025 else 0.95
        elif engine == "bot_1s" and score is not None:
            # Reserve 1.25x A+ boost for top-tail signals (V2.3: 1.45; V3 B14 entry>=2.0: 2.60)
            conf_mult = 1.25 if abs(float(score)) >= float(s1_aplus_thr) else 0.95
        else:
            conf_mult = 1.0
        raw_stake = base_amt * conf_mult * dd_brake
    else:  # custom_pct
        pct_raw = acc.get("order_pct")
        pct = max(0.1, min(100.0, float(pct_raw if pct_raw is not None else 3.0)))
        base_amt = E_risk * (pct / 100.0)
        raw_stake = base_amt

    sym_min, sym_max, sym_tick = default_symbol_bounds(symbol, sym_info)
    clamped = max(sym_min, min(sym_max, _round_to_tick_nearest(raw_stake, sym_tick)))
    stake = clamped
    downgraded = False
    insufficient = False
    if avail_eff is not None:
        av = float(avail_eff)
        if av < sym_min:
            insufficient = True
        elif av < stake:
            stake = max(sym_min, min(sym_max, _round_to_tick_floor(av, sym_tick)))
            downgraded = True

    return {
        "mode": mode,
        "equity_base": round(E, 4),
        "event_dd": round(ev_dd, 4),
        "dd": round(dd, 6),
        "dd_brake": round(dd_brake, 4),
        "base_stake": round(base_amt, 4),
        "conf_mult": conf_mult,
        "raw_stake": round(raw_stake, 4),
        "sym_min": sym_min,
        "sym_max": sym_max,
        "sym_tick": sym_tick,
        "clamped_stake": clamped,
        "stake": stake,
        "downgraded": downgraded,
        "insufficient": insufficient,
    }

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL UNIQUE,
    sort_order INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    visible INTEGER NOT NULL DEFAULT 1,
    initial_balance REAL NOT NULL DEFAULT 0.0,
    order_amount REAL NOT NULL DEFAULT 5.0,
    sizing_mode TEXT DEFAULT 'fixed',
    order_pct REAL DEFAULT 3.0,
    v7_enabled INTEGER NOT NULL DEFAULT 1,
    v7_horizons TEXT NOT NULL DEFAULT '[10,30,60]',
    v7_cooldown_sec INTEGER NOT NULL DEFAULT 120,
    shadow_1s_enabled INTEGER NOT NULL DEFAULT 1,
    shadow_1s_unlock_balance REAL NOT NULL DEFAULT 0.0,
    shadow_1s_cooldown_sec INTEGER NOT NULL DEFAULT 180,
    symbols TEXT NOT NULL DEFAULT '["BTCUSDT","ETHUSDT"]',
    max_open_orders INTEGER NOT NULL DEFAULT 5,
    max_open_per_symbol INTEGER NOT NULL DEFAULT 5,
    max_daily_loss_usdt REAL NOT NULL DEFAULT 100.0,
    min_balance_usdt REAL NOT NULL DEFAULT 5.0,
    deployed_at_ts REAL NOT NULL DEFAULT 0,
    creds_enc TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_ts INTEGER NOT NULL,
    updated_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_accounts_sort ON accounts(sort_order ASC, id ASC);

CREATE TABLE IF NOT EXISTS real_orders (
    account_id INTEGER NOT NULL,
    order_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    horizon_m INTEGER NOT NULL,
    time_increments_ms INTEGER NOT NULL,
    order_amount REAL NOT NULL,
    payout_ratio REAL NOT NULL,
    open_ts REAL NOT NULL,
    expire_ts REAL NOT NULL,
    open_price REAL,
    close_price REAL,
    settlement_amount REAL,
    pnl REAL,
    result TEXT,
    status TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'account',
    signal_score REAL,
    lead_bps REAL,
    updated_ts INTEGER NOT NULL,
    PRIMARY KEY (account_id, order_id)
);
CREATE INDEX IF NOT EXISTS idx_real_orders_acc_status ON real_orders(account_id, status, open_ts DESC);
CREATE INDEX IF NOT EXISTS idx_real_orders_acc_open ON real_orders(account_id, open_ts DESC);

CREATE TABLE IF NOT EXISTS bot_placements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL,
    ts REAL NOT NULL,
    engine TEXT NOT NULL DEFAULT 'bot_v7',
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    horizon_m INTEGER NOT NULL,
    order_amount REAL NOT NULL,
    payout_ratio REAL NOT NULL,
    score REAL,
    lead_bps REAL,
    med_bps REAL,
    perp_bps REAL,
    n_live INTEGER,
    idx_price REAL,
    rtt_ms REAL,
    success INTEGER NOT NULL,
    code TEXT,
    message TEXT,
    matched_order_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_bot_placements_acc_ts ON bot_placements(account_id, ts DESC);

CREATE TABLE IF NOT EXISTS signal_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER,
    ts REAL NOT NULL,
    engine TEXT NOT NULL DEFAULT 'bot_v7',
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    horizon_m INTEGER NOT NULL DEFAULT 10,
    score REAL NOT NULL,
    lead_bps REAL,
    med_bps REAL,
    perp_bps REAL,
    n_live INTEGER,
    idx_price REAL,
    action TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_signal_log_ts ON signal_log(ts DESC);
CREATE INDEX IF NOT EXISTS idx_signal_log_acc_ts ON signal_log(account_id, ts DESC);

CREATE TABLE IF NOT EXISTS balance_history (
    account_id INTEGER NOT NULL,
    minute_ts INTEGER NOT NULL,
    wallet_usdt REAL NOT NULL,
    ongoing_usdt REAL NOT NULL,
    effective_equity REAL NOT NULL,
    settled_pnl REAL NOT NULL,
    PRIMARY KEY (account_id, minute_ts)
);
CREATE INDEX IF NOT EXISTS idx_bal_hist_acc ON balance_history(account_id, minute_ts ASC);

CREATE TABLE IF NOT EXISTS kv_state (
    key TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    updated_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS admin_rate_limit (
    key TEXT PRIMARY KEY,
    count INTEGER NOT NULL,
    expires_ts INTEGER NOT NULL
);
"""


def _parse_json_list(raw: Any, default: list) -> list:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            v = json.loads(raw)
            if isinstance(v, list):
                return v
        except Exception:
            pass
    return list(default)


class HubStore:
    def __init__(self, db_path: Path, storage_key_path: Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path = Path(storage_key_path) if storage_key_path else (self.db_path.parent.parent / "storage.key")
        self._aes_key: bytes = load_or_create_storage_key(self.key_path)

        self.conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=15000;")
        self.conn.executescript(SCHEMA_SQL)
        # Safe in-place schema migration for existing hub.db (NEVER recreate or clear tables!)
        acc_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(accounts)").fetchall()}
        if "sizing_mode" not in acc_cols:
            self.conn.execute("ALTER TABLE accounts ADD COLUMN sizing_mode TEXT DEFAULT 'fixed'")
        if "order_pct" not in acc_cols:
            self.conn.execute("ALTER TABLE accounts ADD COLUMN order_pct REAL DEFAULT 3.0")
        # Clear deprecated 1s capital unlock threshold on all existing accounts
        if "shadow_1s_unlock_balance" in acc_cols:
            self.conn.execute("UPDATE accounts SET shadow_1s_unlock_balance = 0.0 WHERE shadow_1s_unlock_balance != 0.0")
        self.conn.commit()
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    # ---- KV State ----

    def set_kv(self, key: str, value: Any) -> None:
        now = int(time.time())
        self.conn.execute(
            "INSERT INTO kv_state(key, payload, updated_ts) VALUES(?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET payload=excluded.payload, updated_ts=excluded.updated_ts",
            (key, json.dumps(value, ensure_ascii=False), now),
        )
        self.conn.commit()

    def get_kv(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT payload FROM kv_state WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["payload"])
        except Exception:
            return default

    # ---- Rate Limit (for Admin TOTP login) ----

    def increment_rate_limit(self, key: str, window_sec: int = 900) -> int:
        now = int(time.time())
        row = self.conn.execute("SELECT count, expires_ts FROM admin_rate_limit WHERE key=?", (key,)).fetchone()
        if not row or int(row["expires_ts"]) <= now:
            self.conn.execute(
                "INSERT INTO admin_rate_limit(key, count, expires_ts) VALUES(?, 1, ?) "
                "ON CONFLICT(key) DO UPDATE SET count=1, expires_ts=excluded.expires_ts",
                (key, now + window_sec),
            )
            self.conn.commit()
            return 1
        nxt = int(row["count"]) + 1
        self.conn.execute("UPDATE admin_rate_limit SET count=? WHERE key=?", (nxt, key))
        self.conn.commit()
        return nxt

    # ---- Accounts CRUD ----

    def _row_to_account(self, row: sqlite3.Row, include_creds: bool = False) -> dict[str, Any]:
        creds = decrypt_json(row["creds_enc"], self._aes_key)
        horizons = [int(h) for h in _parse_json_list(row["v7_horizons"], [10, 30, 60]) if int(h) in (10, 30, 60)]
        if not horizons:
            horizons = [10, 30, 60]
        symbols = [str(s).upper() for s in _parse_json_list(row["symbols"], ["BTCUSDT", "ETHUSDT"])]
        if not symbols:
            symbols = ["BTCUSDT", "ETHUSDT"]
        row_keys = set(row.keys())
        sizing_mode = normalize_sizing_mode(row["sizing_mode"] if "sizing_mode" in row_keys else "fixed")
        order_pct = float(row["order_pct"]) if ("order_pct" in row_keys and row["order_pct"] is not None) else 3.0
        d: dict[str, Any] = {
            "id": int(row["id"]),
            "slug": str(row["slug"]),
            "name": str(row["name"]),
            "sort_order": int(row["sort_order"]),
            "enabled": bool(row["enabled"]),
            "visible": bool(row["visible"]),
            "initial_balance": float(row["initial_balance"]),
            "order_amount": float(row["order_amount"]),
            "sizing_mode": sizing_mode,
            "order_pct": order_pct,
            "v7_enabled": bool(row["v7_enabled"]),
            "v7_horizons": horizons,
            "v7_cooldown_sec": int(row["v7_cooldown_sec"]),
            "shadow_1s_enabled": bool(row["shadow_1s_enabled"]),
            "shadow_1s_unlock_balance": 0.0,
            "shadow_1s_cooldown_sec": int(row["shadow_1s_cooldown_sec"]),
            "symbols": symbols,
            "max_open_orders": int(row["max_open_orders"]),
            "max_open_per_symbol": int(row["max_open_per_symbol"]),
            "max_daily_loss_usdt": float(row["max_daily_loss_usdt"]),
            "min_balance_usdt": float(row["min_balance_usdt"]),
            "deployed_at_ts": float(row["deployed_at_ts"]),
            "notes": str(row["notes"] or ""),
            "created_ts": int(row["created_ts"]),
            "updated_ts": int(row["updated_ts"]),
            "creds_summary": mask_credentials(creds),
        }
        if include_creds:
            d["creds"] = creds
        return d

    def list_accounts(self, *, include_creds: bool = False, only_visible: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM accounts"
        if only_visible:
            sql += " WHERE visible=1"
        sql += " ORDER BY sort_order ASC, id ASC"
        rows = self.conn.execute(sql).fetchall()
        return [self._row_to_account(r, include_creds=include_creds) for r in rows]

    def get_account(self, key: int | str, *, include_creds: bool = False) -> dict[str, Any] | None:
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            row = self.conn.execute("SELECT * FROM accounts WHERE id=?", (int(key),)).fetchone()
            if row:
                return self._row_to_account(row, include_creds=include_creds)
        row = self.conn.execute("SELECT * FROM accounts WHERE slug=? OR name=?", (str(key), str(key))).fetchone()
        return self._row_to_account(row, include_creds=include_creds) if row else None

    def upsert_account(self, data: dict[str, Any]) -> dict[str, Any]:
        now = int(time.time())
        acc_id = data.get("id")
        existing = self.get_account(int(acc_id), include_creds=True) if acc_id else None
        if not existing and data.get("orig_slug"):
            existing = self.get_account(str(data["orig_slug"]), include_creds=True)

        name = str(data.get("name") or (existing["name"] if existing else "")).strip()
        if not name:
            raise ValueError("账户名不能为空")

        raw_slug = str(data.get("slug") or (existing["slug"] if existing else "")).strip()
        slug = slugify_name(raw_slug or name)

        # Duplicate check
        dup = self.conn.execute("SELECT id FROM accounts WHERE (name=? OR slug=?)", (name, slug)).fetchone()
        if dup and (not existing or int(dup["id"]) != existing["id"]):
            raise ValueError(f"账户名或标识已存在：{name} / {slug}")

        # Merge credentials safely: keep old credentials if new creds omitted/empty during edit
        new_creds_raw = data.get("creds")
        if isinstance(new_creds_raw, (dict, str)):
            parsed_new = normalize_credentials(new_creds_raw)
        else:
            parsed_new = {}

        if existing:
            merged_creds = dict(existing.get("creds") or {})
            if parsed_new.get("x_token"):
                # Replace token & optional fields when supplied
                for k, v in parsed_new.items():
                    if k == "extra_headers" and isinstance(v, dict):
                        merged_creds.setdefault("extra_headers", {}).update(v)
                    elif v not in (None, ""):
                        merged_creds[k] = v
            else:
                # Allow updating auxiliary fields (bnc_uuid/cookie) without wiping existing x_token
                for k, v in parsed_new.items():
                    if k == "x_token":
                        continue
                    if k == "extra_headers" and isinstance(v, dict):
                        merged_creds.setdefault("extra_headers", {}).update(v)
                    elif v not in (None, ""):
                        merged_creds[k] = v
        else:
            merged_creds = parsed_new

        creds_enc = encrypt_json(merged_creds, self._aes_key) if merged_creds else ""

        horizons = [int(h) for h in _parse_json_list(data.get("v7_horizons"), existing["v7_horizons"] if existing else [10, 30, 60]) if int(h) in (10, 30, 60)]
        if not horizons:
            horizons = [10, 30, 60]
        symbols = [str(s).upper() for s in _parse_json_list(data.get("symbols"), existing["symbols"] if existing else ["BTCUSDT", "ETHUSDT"])]
        if not symbols:
            symbols = ["BTCUSDT", "ETHUSDT"]

        enabled = 1 if bool(data.get("enabled", existing["enabled"] if existing else True)) else 0
        visible = 1 if bool(data.get("visible", existing["visible"] if existing else True)) else 0
        initial_balance = float(data.get("initial_balance", existing["initial_balance"] if existing else 0.0))
        order_amount = max(5.0, float(data.get("order_amount", existing["order_amount"] if existing else 5.0)))
        sizing_mode = normalize_sizing_mode(data.get("sizing_mode", existing["sizing_mode"] if existing else "fixed"))
        order_pct_raw = data.get("order_pct", existing["order_pct"] if existing else 3.0)
        order_pct = max(0.1, min(100.0, float(order_pct_raw if order_pct_raw is not None else 3.0)))
        v7_enabled = 1 if bool(data.get("v7_enabled", existing["v7_enabled"] if existing else True)) else 0
        v7_cd = max(10, int(data.get("v7_cooldown_sec", existing["v7_cooldown_sec"] if existing else 120)))
        s1_enabled = 1 if bool(data.get("shadow_1s_enabled", existing["shadow_1s_enabled"] if existing else True)) else 0
        s1_unlock = 0.0
        s1_cd = max(10, int(data.get("shadow_1s_cooldown_sec", existing["shadow_1s_cooldown_sec"] if existing else 180)))
        max_open = max(1, min(10, int(data.get("max_open_orders", existing["max_open_orders"] if existing else 5))))
        max_sym = max(1, min(10, int(data.get("max_open_per_symbol", existing["max_open_per_symbol"] if existing else 5))))
        max_dl = max(5.0, float(data.get("max_daily_loss_usdt", existing["max_daily_loss_usdt"] if existing else 100.0)))
        min_bal = max(5.0, float(data.get("min_balance_usdt", existing["min_balance_usdt"] if existing else 5.0)))
        deployed_at = float(data.get("deployed_at_ts", existing["deployed_at_ts"] if existing else now))
        notes = str(data.get("notes", existing["notes"] if existing else "")).strip()

        if existing:
            self.conn.execute(
                """
                UPDATE accounts SET
                    slug=?, name=?, enabled=?, visible=?, initial_balance=?, order_amount=?,
                    sizing_mode=?, order_pct=?,
                    v7_enabled=?, v7_horizons=?, v7_cooldown_sec=?,
                    shadow_1s_enabled=?, shadow_1s_unlock_balance=?, shadow_1s_cooldown_sec=?,
                    symbols=?, max_open_orders=?, max_open_per_symbol=?, max_daily_loss_usdt=?,
                    min_balance_usdt=?, deployed_at_ts=?, creds_enc=?, notes=?, updated_ts=?
                WHERE id=?
                """,
                (
                    slug, name, enabled, visible, initial_balance, order_amount,
                    sizing_mode, order_pct,
                    v7_enabled, json.dumps(horizons), v7_cd,
                    s1_enabled, s1_unlock, s1_cd,
                    json.dumps(symbols), max_open, max_sym, max_dl,
                    min_bal, deployed_at, creds_enc, notes, now, existing["id"],
                ),
            )
            self.conn.commit()
            return self.get_account(existing["id"], include_creds=False)  # type: ignore

        max_sort = self.conn.execute("SELECT COALESCE(MAX(sort_order), -1) FROM accounts").fetchone()[0]
        cur = self.conn.execute(
            """
            INSERT INTO accounts(
                slug, name, sort_order, enabled, visible, initial_balance, order_amount,
                sizing_mode, order_pct,
                v7_enabled, v7_horizons, v7_cooldown_sec,
                shadow_1s_enabled, shadow_1s_unlock_balance, shadow_1s_cooldown_sec,
                symbols, max_open_orders, max_open_per_symbol, max_daily_loss_usdt,
                min_balance_usdt, deployed_at_ts, creds_enc, notes, created_ts, updated_ts
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                slug, name, int(max_sort) + 1, enabled, visible, initial_balance, order_amount,
                sizing_mode, order_pct,
                v7_enabled, json.dumps(horizons), v7_cd,
                s1_enabled, s1_unlock, s1_cd,
                json.dumps(symbols), max_open, max_sym, max_dl,
                min_bal, deployed_at, creds_enc, notes, now, now,
            ),
        )
        self.conn.commit()
        return self.get_account(int(cur.lastrowid), include_creds=False)  # type: ignore

    def toggle_account_field(self, key: int | str, field: str, value: bool | None = None) -> dict[str, Any]:
        allowed = {"enabled", "visible", "v7_enabled", "shadow_1s_enabled"}
        if field not in allowed:
            raise ValueError(f"Unsupported toggle field: {field}")
        acc = self.get_account(key, include_creds=False)
        if not acc:
            raise KeyError("账户不存在")
        nxt = (not bool(acc[field])) if value is None else bool(value)
        self.conn.execute(
            f"UPDATE accounts SET {field}=?, updated_ts=? WHERE id=?",
            (1 if nxt else 0, int(time.time()), acc["id"]),
        )
        self.conn.commit()
        return self.get_account(acc["id"], include_creds=False)  # type: ignore

    def reset_account_start(self, key: int | str, start_ts: float | None = None) -> dict[str, Any]:
        acc = self.get_account(key, include_creds=False)
        if not acc:
            raise KeyError("账户不存在")
        ts = float(start_ts if start_ts is not None else int(time.time()))
        self.conn.execute("UPDATE accounts SET deployed_at_ts=?, updated_ts=? WHERE id=?", (ts, int(time.time()), acc["id"]))
        self.conn.commit()
        return self.get_account(acc["id"], include_creds=False)  # type: ignore

    def reorder_accounts(self, from_idx: int, to_idx: int) -> None:
        accs = self.list_accounts(include_creds=False)
        if not (0 <= from_idx < len(accs) and 0 <= to_idx < len(accs)):
            raise ValueError("排序索引越界")
        item = accs.pop(from_idx)
        accs.insert(to_idx, item)
        for idx, a in enumerate(accs):
            self.conn.execute("UPDATE accounts SET sort_order=? WHERE id=?", (idx, a["id"]))
        self.conn.commit()

    def delete_account(self, key: int | str) -> bool:
        acc = self.get_account(key, include_creds=False)
        if not acc:
            return False
        self.conn.execute("DELETE FROM accounts WHERE id=?", (acc["id"],))
        self.conn.commit()
        return True

    # ---- Orders & Bot Placements (Per-Account) ----

    def log_placement(
        self,
        *,
        account_id: int,
        ts: float,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        order_amount: float,
        payout_ratio: float,
        score: float | None,
        lead_bps: float | None,
        med_bps: float | None,
        perp_bps: float | None,
        n_live: int | None,
        idx_price: float | None,
        rtt_ms: float | None,
        success: bool,
        code: str = "",
        message: str = "",
        matched_order_id: int | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO bot_placements(
                account_id, ts, engine, symbol, direction, horizon_m, order_amount, payout_ratio,
                score, lead_bps, med_bps, perp_bps, n_live, idx_price, rtt_ms,
                success, code, message, matched_order_id
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                int(account_id), ts, engine, symbol.upper(), direction.upper(), int(horizon_m),
                float(order_amount), float(payout_ratio),
                score, lead_bps, med_bps, perp_bps, n_live, idx_price, rtt_ms,
                1 if success else 0, code, message, matched_order_id,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_placement_order_id(self, placement_id: int, order_id: int) -> None:
        self.conn.execute("UPDATE bot_placements SET matched_order_id=? WHERE id=?", (int(order_id), int(placement_id)))
        self.conn.commit()

    def log_signal(
        self,
        *,
        account_id: int | None,
        ts: float,
        engine: str,
        symbol: str,
        direction: str,
        horizon_m: int,
        score: float,
        lead_bps: float = 0.0,
        med_bps: float = 0.0,
        perp_bps: float = 0.0,
        n_live: int = 8,
        idx_price: float = 0.0,
        action: str = "INFO",
        detail: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO signal_log(
                account_id, ts, engine, symbol, direction, horizon_m, score,
                lead_bps, med_bps, perp_bps, n_live, idx_price, action, detail
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                account_id, ts, engine, symbol.upper(), direction.upper(), int(horizon_m),
                float(score), lead_bps, med_bps, perp_bps, n_live, idx_price, action, detail[:240],
            ),
        )
        self.conn.commit()

    def _match_bot_placement(
        self, account_id: int, symbol: str, direction: str, open_ts: float, order_amount: float, horizon_m: int
    ) -> tuple[int, str, float | None, float | None] | None:
        row = self.conn.execute(
            """
            SELECT id, engine, score, lead_bps FROM bot_placements
            WHERE account_id=? AND success=1 AND matched_order_id IS NULL
              AND symbol=? AND direction=? AND horizon_m=?
              AND ABS(ts - ?) <= 45.0 AND ABS(order_amount - ?) <= 0.01
            ORDER BY ABS(ts - ?) ASC LIMIT 1
            """,
            (int(account_id), symbol.upper(), direction.upper(), int(horizon_m), open_ts, order_amount, open_ts),
        ).fetchone()
        if not row:
            return None
        return int(row["id"]), str(row["engine"] or "bot_v7"), row["score"], row["lead_bps"]

    def mark_order_as_bot(self, account_id: int, order_id: int, score: float | None, lead_bps: float | None, engine: str) -> None:
        self.conn.execute(
            "UPDATE real_orders SET source=?, signal_score=COALESCE(signal_score, ?), lead_bps=COALESCE(lead_bps, ?) "
            "WHERE account_id=? AND order_id=?",
            (engine, score, lead_bps, int(account_id), int(order_id)),
        )
        self.conn.commit()

    def upsert_closed_orders(self, account_id: int, rows: list[dict[str, Any]]) -> int:
        now = int(time.time())
        count = 0
        for o in rows:
            oid = int(o["id"])
            symbol = str(o.get("symbolName") or "").upper()
            direction = str(o.get("direction") or "").upper()
            inc_ms = int(o.get("timeIncrements") or 600000)
            horizon_m = max(1, int(round(inc_ms / 60000.0)))
            open_ts = float(o.get("openTime") or 0) / 1000.0
            expire_ts = float(o.get("expireTime") or (o.get("openTime") or 0) + inc_ms) / 1000.0
            amt = float(o.get("orderAmount") or 0.0)
            payout = float(o.get("payoutRatio") or 0.80)
            open_px = float(o["openPrice"]) if o.get("openPrice") is not None else None
            close_px = float(o["closePrice"]) if o.get("closePrice") is not None else None
            settle_amt = float(o.get("settlementAmount") or 0.0)
            pnl = round(settle_amt - amt, 4)
            raw_res = str(o.get("result") or "").upper()
            if not raw_res:
                raw_res = "ITM" if settle_amt > amt else ("TIE" if abs(settle_amt - amt) < 1e-6 else "OTM")

            existing = self.conn.execute(
                "SELECT source, signal_score, lead_bps FROM real_orders WHERE account_id=? AND order_id=?",
                (int(account_id), oid),
            ).fetchone()
            source = str(existing["source"]) if existing else "account"
            sig_score = existing["signal_score"] if existing else None
            lead_bps = existing["lead_bps"] if existing else None

            if source == "account":
                matched = self._match_bot_placement(account_id, symbol, direction, open_ts, amt, horizon_m)
                if matched:
                    pid, eng, sig_score, lead_bps = matched
                    source = eng
                    self.conn.execute("UPDATE bot_placements SET matched_order_id=? WHERE id=?", (oid, pid))

            self.conn.execute(
                """
                INSERT INTO real_orders(
                    account_id, order_id, symbol, direction, horizon_m, time_increments_ms,
                    order_amount, payout_ratio, open_ts, expire_ts, open_price, close_price,
                    settlement_amount, pnl, result, status, source, signal_score, lead_bps, updated_ts
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'SETTLED',?,?,?,?)
                ON CONFLICT(account_id, order_id) DO UPDATE SET
                    close_price=excluded.close_price,
                    settlement_amount=excluded.settlement_amount,
                    pnl=excluded.pnl,
                    result=excluded.result,
                    status='SETTLED',
                    source=CASE WHEN real_orders.source != 'account' THEN real_orders.source ELSE excluded.source END,
                    signal_score=COALESCE(real_orders.signal_score, excluded.signal_score),
                    lead_bps=COALESCE(real_orders.lead_bps, excluded.lead_bps),
                    updated_ts=excluded.updated_ts
                """,
                (
                    int(account_id), oid, symbol, direction, horizon_m, inc_ms,
                    amt, payout, open_ts, expire_ts, open_px, close_px,
                    settle_amt, pnl, raw_res, source, sig_score, lead_bps, now,
                ),
            )
            count += 1
        self.conn.commit()
        return count

    def sync_ongoing_orders(self, account_id: int, rows: list[dict[str, Any]]) -> list[int]:
        now = int(time.time())
        open_ids: list[int] = []
        for o in rows:
            oid = int(o["id"])
            open_ids.append(oid)
            symbol = str(o.get("symbolName") or "").upper()
            direction = str(o.get("direction") or "").upper()
            inc_ms = int(o.get("timeIncrements") or 600000)
            horizon_m = max(1, int(round(inc_ms / 60000.0)))
            open_ts = float(o.get("openTime") or 0) / 1000.0
            expire_ts = open_ts + inc_ms / 1000.0
            amt = float(o.get("orderAmount") or 0.0)
            payout = float(o.get("payoutRatio") or 0.80)
            open_px = float(o["openPrice"]) if o.get("openPrice") is not None else None
            status = str(o.get("status") or "OPEN").upper()

            existing = self.conn.execute(
                "SELECT source, signal_score, lead_bps FROM real_orders WHERE account_id=? AND order_id=?",
                (int(account_id), oid),
            ).fetchone()
            source = str(existing["source"]) if existing else "account"
            sig_score = existing["signal_score"] if existing else None
            lead_bps = existing["lead_bps"] if existing else None

            if source == "account":
                matched = self._match_bot_placement(account_id, symbol, direction, open_ts, amt, horizon_m)
                if matched:
                    pid, eng, sig_score, lead_bps = matched
                    source = eng
                    self.conn.execute("UPDATE bot_placements SET matched_order_id=? WHERE id=?", (oid, pid))

            self.conn.execute(
                """
                INSERT INTO real_orders(
                    account_id, order_id, symbol, direction, horizon_m, time_increments_ms,
                    order_amount, payout_ratio, open_ts, expire_ts, open_price, close_price,
                    settlement_amount, pnl, result, status, source, signal_score, lead_bps, updated_ts
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,'OPEN',?,?,?,?,?)
                ON CONFLICT(account_id, order_id) DO UPDATE SET
                    open_price=COALESCE(excluded.open_price, real_orders.open_price),
                    status=CASE WHEN real_orders.status='SETTLED' THEN 'SETTLED' ELSE excluded.status END,
                    source=CASE WHEN real_orders.source != 'account' THEN real_orders.source ELSE excluded.source END,
                    signal_score=COALESCE(real_orders.signal_score, excluded.signal_score),
                    lead_bps=COALESCE(real_orders.lead_bps, excluded.lead_bps),
                    updated_ts=excluded.updated_ts
                """,
                (
                    int(account_id), oid, symbol, direction, horizon_m, inc_ms,
                    amt, payout, open_ts, expire_ts, open_px, status, source, sig_score, lead_bps, now,
                ),
            )
        self.conn.commit()
        return open_ids

    def get_order_sources(self, account_id: int, order_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not order_ids:
            return {}
        marks = ",".join("?" for _ in order_ids)
        rows = self.conn.execute(
            f"SELECT order_id, source, signal_score, lead_bps FROM real_orders WHERE account_id=? AND order_id IN ({marks})",
            [int(account_id), *order_ids],
        ).fetchall()
        return {
            int(r["order_id"]): {"source": r["source"], "score": r["signal_score"], "lead_bps": r["lead_bps"]}
            for r in rows
        }

    def get_settled_orders(self, account_id: int, min_open_ts: float = 0.0, limit: int = 1000) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM real_orders
            WHERE account_id=? AND status='SETTLED' AND open_ts >= ?
            ORDER BY open_ts DESC LIMIT ?
            """,
            (int(account_id), float(min_open_ts), int(limit)),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_settled_signal_events(self, limit: int = 2000) -> list[dict[str, Any]]:
        """
        Return deduplicated settled bot signals across all accounts (newest first).
        Multi-account fills of the same (source, symbol, direction, horizon_m) within 15s
        are merged into one canonical signal event so win rate reflects pure signal accuracy.
        """
        rows = self.conn.execute(
            """
            SELECT r.source, r.symbol, r.direction, r.horizon_m, r.open_ts, r.expire_ts,
                   r.open_price, r.close_price, r.result
            FROM real_orders r
            INNER JOIN accounts a ON a.id = r.account_id
            WHERE r.status = 'SETTLED'
              AND r.source IN ('bot_v7', 'bot_1s')
              AND r.open_ts >= a.deployed_at_ts
            ORDER BY r.open_ts DESC, r.order_id ASC
            LIMIT ?
            """,
            (int(limit) * 4,),
        ).fetchall()
        clusters: list[dict[str, Any]] = []
        for r in rows:
            src = str(r["source"] or "")
            sym = str(r["symbol"] or "").upper()
            dir_ = str(r["direction"] or "").upper()
            hor = int(r["horizon_m"] or 10)
            ots = float(r["open_ts"] or 0.0)
            won = str(r["result"] or "").upper() == "ITM"
            matched = None
            for c in reversed(clusters):
                if c["open_ts"] - ots > 15.0:
                    break
                if c["source"] == src and c["symbol"] == sym and c["direction"] == dir_ and c["horizon_m"] == hor:
                    matched = c
                    break
            if matched is None:
                clusters.append({
                    "source": src,
                    "symbol": sym,
                    "direction": dir_,
                    "horizon_m": hor,
                    "open_ts": ots,
                    "expire_ts": float(r["expire_ts"] or 0.0),
                    "open_price": float(r["open_price"]) if r["open_price"] is not None else None,
                    "close_price": float(r["close_price"]) if r["close_price"] is not None else None,
                    "wins": 1 if won else 0,
                    "n": 1,
                })
                if len(clusters) >= limit:
                    break
            else:
                matched["n"] += 1
                if won:
                    matched["wins"] += 1
        out: list[dict[str, Any]] = []
        for c in clusters:
            won_final = c["wins"] * 2 >= c["n"]
            out.append({
                "source": c["source"],
                "symbol": c["symbol"],
                "direction": c["direction"],
                "horizon_m": c["horizon_m"],
                "open_ts": c["open_ts"],
                "expire_ts": c["expire_ts"],
                "open_price": c["open_price"],
                "close_price": c["close_price"],
                "won": won_final,
                "result": "ITM" if won_final else "OTM",
            })
        return out

    def get_event_drawdown(self, account_id: int, min_open_ts: float = 0.0) -> tuple[float, float, float]:
        """Compute pure bot Event Contract realized peak drawdown (excludes manual account orders)."""
        rows = self.conn.execute(
            """
            SELECT pnl FROM real_orders
            WHERE account_id=? AND status='SETTLED'
              AND source IN ('bot_v7', 'bot_1s', 'bot')
              AND open_ts >= ?
            ORDER BY COALESCE(expire_ts, open_ts) ASC, order_id ASC
            """,
            (int(account_id), float(min_open_ts)),
        ).fetchall()
        return compute_event_drawdown_from_pnls([float(r["pnl"] or 0.0) for r in rows])

    def record_balance_point(
        self, account_id: int, minute_ts: int, wallet_usdt: float, ongoing_usdt: float, effective_equity: float, settled_pnl: float
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO balance_history(account_id, minute_ts, wallet_usdt, ongoing_usdt, effective_equity, settled_pnl)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(account_id, minute_ts) DO UPDATE SET
                wallet_usdt=excluded.wallet_usdt,
                ongoing_usdt=excluded.ongoing_usdt,
                effective_equity=excluded.effective_equity,
                settled_pnl=excluded.settled_pnl
            """,
            (int(account_id), int(minute_ts), round(wallet_usdt, 4), round(ongoing_usdt, 4), round(effective_equity, 4), round(settled_pnl, 4)),
        )
        self.conn.commit()

    def get_balance_history(self, account_id: int, min_ts: int = 0, limit: int = 1440) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT minute_ts, wallet_usdt, ongoing_usdt, effective_equity, settled_pnl
            FROM balance_history
            WHERE account_id=? AND minute_ts >= ?
            ORDER BY minute_ts ASC
            """,
            (int(account_id), int(min_ts)),
        ).fetchall()
        out = [dict(r) for r in rows]
        if len(out) > limit > 2:
            # Uniform thinning keeping exact first and last points
            step = (len(out) - 1) / (limit - 1)
            out = [out[round(i * step)] for i in range(limit)]
        return out

    def get_recent_signals(self, account_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if account_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM signal_log WHERE account_id=? ORDER BY ts DESC LIMIT ?",
                (int(account_id), int(limit)),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM signal_log ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
