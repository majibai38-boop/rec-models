"""Test double for ssh: runs the execution helper locally under $FAKE_SSH_ROOT.

The client sends the helper on stdin and the base64 JSON payload as the first remote command
argument (BENCH_PAYLOAD=...), mirroring the real call.
"""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["FAKE_SSH_ROOT"])
root.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
if len(args) < 4 or not args[1].startswith("BENCH_PAYLOAD="):
    print('{"status":"error","error":"unexpected fake ssh arguments"}')
    sys.exit(2)
encoded = args[1].split("=", 1)[1]
payload = json.loads(base64.b64decode(encoded).decode("utf-8"))
value = payload.get("root", "")
if value.startswith("/"):
    payload["root"] = str(root) + value
encoded = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
source = sys.stdin.read()
result = subprocess.run([sys.executable, "-"], input=source, text=True, cwd=str(root),
                        env={**os.environ, "BENCH_PAYLOAD": encoded})
sys.exit(result.returncode)
