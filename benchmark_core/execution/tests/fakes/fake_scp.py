"""Test double for scp -r <host>:<remote path> <local dir> under $FAKE_SSH_ROOT."""
import os
import shutil
import sys
from pathlib import Path

root = Path(os.environ["FAKE_SSH_ROOT"])
root.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
if len(args) != 3 or args[0] != "-r" or ":" not in args[1]:
    print('{"status":"error","error":"unexpected fake scp arguments"}')
    sys.exit(2)
source = root / args[1].split(":", 1)[1].lstrip("/")
destination = Path(args[2])
if not source.is_dir():
    print("remote directory not found", file=sys.stderr)
    sys.exit(1)
destination.mkdir(parents=True, exist_ok=True)
target = destination / source.name
if target.exists():
    shutil.rmtree(target)
shutil.copytree(source, target)
sys.exit(0)

