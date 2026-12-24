"""
CLI controller for LimeEvent Multi-Account Hub (`/opt/lime_event_hub/ctl.py`).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from hub_store import HubStore

BASE_DIR = Path(os.environ.get("LIME_HUB_DIR", Path(__file__).resolve().parent))
DB_PATH = BASE_DIR / "data" / "hub.db"
ENGINE_CFG = BASE_DIR / "engine_config.json"
GATEWAY_URL = f"http://127.0.0.1:{int(os.environ.get('LIME_HUB_GATEWAY_PORT', '8788'))}"


def _notify_reload() -> None:
    try:
        req = urllib.request.Request(f"{GATEWAY_URL}/internal/reload", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=3):
            pass
    except Exception:
        pass


def cmd_status() -> None:
    store = HubStore(DB_PATH)
    try:
        mkt = store.get_kv("market", {}) or {}
        v7 = store.get_kv("v7_runtime", {}) or {}
        accs = store.list_accounts(include_creds=False)
        print("=== LimeEvent Multi-Account Hub Status ===")
        print(f"  Market Feed : BTC={mkt.get('btc_idx')} ({mkt.get('btc_n_live', 0)}/8) | ETH={mkt.get('eth_idx')} ({mkt.get('eth_n_live', 0)}/8)")
        print(f"  V7 Engine   : ready={v7.get('ready')} | thr={v7.get('threshold_pct')}% | top={v7.get('top_conf_pct')}% | eval={v7.get('eval_ms')}ms")
        print(f"  Accounts    : {len(accs)}")
        for a in accs:
            aid = a["id"]
            rt = store.get_kv(f"acc_state:{aid}", {}) or {}
            ong = (store.get_kv(f"acc_ongoing:{aid}", {}) or {}).get("rows") or []
            print(
                f"    [{aid}] {a['name']} ({a['slug']}): enabled={a['enabled']} visible={a['visible']} "
                f"| auth={rt.get('auth_ok')} avail={rt.get('available_usdt', 0):.2f}U eff={rt.get('effective_balance_usdt', 0):.2f}U "
                f"| init={a['initial_balance']:.2f}U stake={a['order_amount']:.1f}U "
                f"| V7={a['v7_enabled']}({a['v7_horizons']}) 1s={a['shadow_1s_enabled']}(gate>{a['shadow_1s_unlock_balance']:.0f}U,unlocked={rt.get('shadow_1s_unlocked')}) "
                f"| open={len(ong)}"
            )
    finally:
        store.close()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] == "status":
        cmd_status()
        return
    cmd = sys.argv[1]
    store = HubStore(DB_PATH)
    try:
        if cmd == "toggle" and len(sys.argv) >= 4:
            acc = store.toggle_account_field(sys.argv[2], sys.argv[3])
            _notify_reload()
            print("Updated:", json.dumps({k: acc[k] for k in ("id", "slug", "enabled", "visible", "v7_enabled", "shadow_1s_enabled")}))
        else:
            print("Usage: ctl.py [status | toggle <slug> <enabled|visible|v7_enabled|shadow_1s_enabled>]")
    finally:
        store.close()


if __name__ == "__main__":
    main()
