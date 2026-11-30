"""Test double for ssh: runs the stdin helper locally under $FAKE_SSH_ROOT.

Usage mirrors the real call: fake_ssh.py <host> <python> - <helper args...>. Every absolute
argument that looks like a remote path is rebased onto the fake remote root.
"""
import os
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["FAKE_SSH_ROOT"])
root.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
if len(args) < 3 or args[2] != "-":
    print('{"status":"error","error":"unexpected fake ssh arguments"}')
    sys.exit(2)


def rebase(value):
    return str(root) + value if value.startswith("/") else value


script_args = [rebase(value) for value in args[3:]]
result = subprocess.run([sys.executable, "-", *script_args], input=sys.stdin.read(), text=True,
                        cwd=str(root), env={**os.environ, "FAKE_REMOTE_ROOT": str(root)})
sys.exit(result.returncode)
