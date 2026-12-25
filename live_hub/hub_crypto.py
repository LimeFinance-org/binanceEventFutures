"""
Cryptographic & Authentication helpers for LimeEvent Multi-Account Hub.
- AES-256-GCM encryption for stored Binance credentials (`enc:v1:iv:tag:ct`).
- RFC 6238 Google Authenticator TOTP verification (SHA1, 6 digits, 30s step, ±1 window),
  compatible with LimeFinance Live (`/live/admin`) using the same ADMIN_TOTP_SECRET.
- Smart credential parser accepting JSON, raw HTTP headers, curl commands, or Markdown captures.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import struct
import time
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"


def load_or_create_storage_key(key_path: Path) -> bytes:
    """Return 32-byte AES-256 key from disk (0600), generating one on first run."""
    key_path = Path(key_path)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.exists():
        raw = key_path.read_text(encoding="utf-8").strip()
        hex_only = re.sub(r"[^0-9a-fA-F]", "", raw)
        if len(hex_only) == 64:
            return bytes.fromhex(hex_only)
    key = os.urandom(32)
    key_path.write_text(key.hex() + "\n", encoding="utf-8")
    try:
        os.chmod(key_path, 0o600)
    except Exception:
        pass
    return key


def encrypt_str(plain: str, key: bytes) -> str:
    if not plain:
        return ""
    iv = os.urandom(12)
    ct_and_tag = AESGCM(key).encrypt(iv, plain.encode("utf-8"), None)
    ct, tag = ct_and_tag[:-16], ct_and_tag[-16:]
    return (
        "enc:v1:"
        + base64.b64encode(iv).decode("ascii")
        + ":"
        + base64.b64encode(tag).decode("ascii")
        + ":"
        + base64.b64encode(ct).decode("ascii")
    )


def decrypt_str(stored: str, key: bytes) -> str:
    s = str(stored or "")
    if not s or not s.startswith("enc:v1:"):
        return s
    parts = s.split(":")
    if len(parts) != 5:
        return s
    iv = base64.b64decode(parts[2])
    tag = base64.b64decode(parts[3])
    ct = base64.b64decode(parts[4])
    plain = AESGCM(key).decrypt(iv, ct + tag, None)
    return plain.decode("utf-8")


def encrypt_json(obj: dict[str, Any], key: bytes) -> str:
    return encrypt_str(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), key)


def decrypt_json(stored: str, key: bytes) -> dict[str, Any]:
    if not stored:
        return {}
    raw = decrypt_str(stored, key)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ---- Google Authenticator TOTP (exact match with LimeSite Live /admin) ----

def base32_decode(secret: str) -> bytes:
    cleaned = re.sub(r"[^A-Z2-7]", "", str(secret or "").upper())
    bits = 0
    value = 0
    out = bytearray()
    for ch in cleaned:
        idx = BASE32_ALPHABET.find(ch)
        if idx < 0:
            continue
        value = (value << 5) | idx
        bits += 5
        if bits >= 8:
            out.append((value >> (bits - 8)) & 0xFF)
            bits -= 8
    return bytes(out)


def totp_verify(secret: str, code: str, window: int = 1) -> bool:
    code_clean = re.sub(r"\s+", "", str(code or ""))
    if not secret or len(code_clean) != 6 or not code_clean.isdigit():
        return False
    key = base32_decode(secret)
    if not key:
        return False
    now_step = int(time.time()) // 30
    for delta in range(-window, window + 1):
        counter = now_step + delta
        msg = struct.pack(">Q", counter)
        digest = hmac.new(key, msg, hashlib.sha1).digest()
        offset = digest[-1] & 0x0F
        binary = (
            ((digest[offset] & 0x7F) << 24)
            | (digest[offset + 1] << 16)
            | (digest[offset + 2] << 8)
            | digest[offset + 3]
        )
        otp = f"{binary % 1_000_000:06d}"
        if hmac.compare_digest(otp, code_clean):
            return True
    return False


def make_admin_token(secret: str) -> str:
    ts = str(int(time.time() * 1000))
    sig = hmac.new(secret.encode("utf-8"), f"admin:{ts}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{ts}:{sig}"


def verify_admin_token(secret: str, token: str, ttl_ms: int = 7 * 24 * 3600 * 1000) -> bool:
    if not secret or not token:
        return False
    parts = str(token).split(":")
    if len(parts) != 2 or not parts[0].isdigit():
        return False
    expected = hmac.new(secret.encode("utf-8"), f"admin:{parts[0]}".encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, parts[1]):
        return False
    age = int(time.time() * 1000) - int(parts[0])
    return -60_000 <= age < ttl_ms


def load_admin_totp_secret(env_path: Path) -> str:
    env_val = os.environ.get("ADMIN_TOTP_SECRET", "").strip()
    if env_val:
        return env_val
    p = Path(env_path)
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "ADMIN_TOTP_SECRET":
                return v.strip().strip('"').strip("'")
    return ""


# ---- Smart Binance Event Contract Credential Parser ----

KNOWN_HEADER_KEYS = {
    "x-token": "x_token",
    "bnc-uuid": "bnc_uuid",
    "clienttype": "clienttype",
    "versioncode": "versioncode",
    "versionname": "versionname",
    "lang": "lang",
    "bnc-currency": "bnc_currency",
    "user-agent": "user_agent",
    "cookie": "cookie",
    "device-info": "device_info",
    "fvideo-id": "fvideo_id",
    "fvideo-token": "fvideo_token",
    "x-ui-request-trace": "x_ui_request_trace",
    "bnc-level": "bnc_level",
}


def normalize_credentials(raw: dict[str, Any] | str) -> dict[str, Any]:
    """
    Normalize Binance iOS/App event-contract credentials from:
      - structured JSON dict
      - raw HTTP headers / curl `-H` lines / Markdown capture (binance_event_contract_api.md)
    Never logs credential contents.
    """
    if isinstance(raw, dict):
        src = dict(raw)
        # Support passing raw capture text inside dict under `raw_capture`
        if src.get("raw_capture") and isinstance(src["raw_capture"], str):
            parsed = normalize_credentials(src["raw_capture"])
            # Explicit individual fields override parsed capture if non-empty
            for k, v in src.items():
                if k == "raw_capture" or v in (None, ""):
                    continue
                if k == "extra_headers" and isinstance(v, dict):
                    parsed.setdefault("extra_headers", {}).update({str(ek): str(ev) for ek, ev in v.items() if ev})
                else:
                    parsed[k] = v
            return parsed
        out: dict[str, Any] = {}
        extra: dict[str, str] = {}
        if isinstance(src.get("extra_headers"), dict):
            extra.update({str(k): str(v).strip() for k, v in src["extra_headers"].items() if v})
        for k, v in src.items():
            if k == "extra_headers" or v in (None, ""):
                continue
            lk = str(k).strip().lower()
            sv = str(v).strip()
            if lk in ("x_token", "x-token"):
                out["x_token"] = sv
            elif lk in ("bnc_uuid", "bnc-uuid"):
                out["bnc_uuid"] = sv
            elif lk in ("bnc_currency", "bnc-currency"):
                out["bnc_currency"] = sv
            elif lk in ("user_agent", "user-agent"):
                out["user_agent"] = sv
            elif lk in ("clienttype", "versioncode", "lang"):
                out[lk] = sv
            elif lk in ("cookie", "device-info", "device_info", "fvideo-id", "fvideo_id", "fvideo-token", "fvideo_token", "versionname"):
                hdr_name = lk.replace("_", "-")
                extra[hdr_name] = sv
        if extra:
            out["extra_headers"] = extra
        return out

    text = str(raw or "").strip()
    if not text:
        return {}
    # Try JSON first
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return normalize_credentials(obj)
        except Exception:
            pass

    out = {}
    extra: dict[str, str] = {}

    # Extract from curl -H 'key: val' or raw Header: Value lines or markdown table | `x-token` | `...` |
    patterns = [
        re.compile(r"""-H\s+['"]([^:'"]+?)\s*:\s*([^'"]+)['"]""", re.IGNORECASE),
        re.compile(r"""^\s*([a-zA-Z0-9_-]{2,40})\s*:\s*(.+?)\s*$""", re.MULTILINE),
        re.compile(r"""\|\s*`?([a-zA-Z0-9_-]{2,40})`?\s*\|\s*`?([^|\r\n`]+)`?\s*\|"""),
    ]
    for pat in patterns:
        for m in pat.finditer(text):
            hk = m.group(1).strip().lower()
            hv = m.group(2).strip().strip("`").strip("'").strip('"')
            if not hv or hv.startswith("<") or "..." in hv[:12]:
                continue
            if hk == "x-token":
                out.setdefault("x_token", hv)
            elif hk == "bnc-uuid":
                out.setdefault("bnc_uuid", hv)
            elif hk == "clienttype":
                out.setdefault("clienttype", hv)
            elif hk == "versioncode":
                out.setdefault("versioncode", hv)
            elif hk == "lang":
                out.setdefault("lang", hv)
            elif hk == "bnc-currency":
                out.setdefault("bnc_currency", hv)
            elif hk == "user-agent":
                out.setdefault("user_agent", hv)
            elif hk in ("cookie", "device-info", "fvideo-id", "fvideo-token", "versionname"):
                extra.setdefault(hk, hv)

    if extra:
        out["extra_headers"] = extra
    return out


def mask_credentials(creds: dict[str, Any]) -> dict[str, Any]:
    """Return safe redacted credential summary for Admin UI (never exposes raw token)."""
    tok = str(creds.get("x_token") or "")
    uid = str(creds.get("bnc_uuid") or "")
    extra = creds.get("extra_headers") or {}
    return {
        "has_token": bool(tok),
        "token_mask": (tok[:6] + "…" + tok[-4:]) if len(tok) > 12 else ("已配置" if tok else "未配置"),
        "uuid_mask": (uid[:6] + "…" + uid[-4:]) if len(uid) > 12 else (uid or ""),
        "clienttype": str(creds.get("clienttype") or "ios"),
        "versioncode": str(creds.get("versioncode") or "3.23.4"),
        "has_cookie": bool(extra.get("cookie") or creds.get("cookie")),
    }


def slugify_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+", "-", str(name or "").strip()).strip("-").lower()
    if not s:
        return f"acc-{int(time.time()) % 100000}"
    # Prefer ASCII slug if possible; fallback to stable short hash for pure CJK
    ascii_part = re.sub(r"[^a-z0-9_-]+", "", s)
    if ascii_part:
        return ascii_part[:32]
    h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]
    return f"u-{h}"
