import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KEY = os.environ.get("LIME_SSH_KEY", "~/.ssh/id_rsa")
HOST = os.environ.get("TEST_SERVER_HOST", "root@<test-arena-host>")
DEST = Path(r"C:\Users\baby\Desktop\事件合约\py_event_contract\data\test_server_sync")

cmd = [
    "ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10", HOST,
    'cd /opt/lime_event_test/data && find recorded_1s recorded_l2_metrics arena -maxdepth 1 -type f -printf "%p|%s\\n"',
]
out = subprocess.check_output(cmd, text=True).strip().splitlines()
todo = []
for line in out:
    rel, sz_s = line.split("|")
    sz = int(sz_s)
    lp = DEST / Path(rel)
    lp.parent.mkdir(parents=True, exist_ok=True)
    if lp.exists() and lp.stat().st_size == sz:
        continue
    todo.append((rel, sz, lp))

print(f"Remote files: {len(out)}, remaining to fetch: {len(todo)} ({sum(x[1] for x in todo)/1e6:.1f} MB)", flush=True)


def dl_one(item):
    rel, sz, lp = item
    for _ in range(3):
        try:
            r = subprocess.run(
                [
                    "scp", "-i", KEY, "-o", "StrictHostKeyChecking=no",
                    "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
                    f"{HOST}:/opt/lime_event_test/data/{rel}", str(lp),
                ],
                capture_output=True, text=True, timeout=90,
            )
            if r.returncode == 0 and lp.exists() and lp.stat().st_size > 0:
                return f"OK {rel} ({lp.stat().st_size/1e6:.2f}MB)"
        except Exception:
            pass
    return f"FAIL {rel}"


with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(dl_one, x) for x in todo]
    done = 0
    for f in as_completed(futs):
        done += 1
        res = f.result()
        if done % 5 == 0 or "FAIL" in res or done == len(todo):
            print(f"  [{done}/{len(todo)}] {res}", flush=True)

for sub in ("recorded_1s", "recorded_l2_metrics", "arena"):
    p = DEST / sub
    fs = [x for x in p.glob("*") if x.is_file()] if p.exists() else []
    print(f"LOCAL {sub:22s}: {len(fs):3d} files, {sum(f.stat().st_size for f in fs)/1e6:.1f} MB", flush=True)
