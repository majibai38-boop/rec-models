"""Test double for scp -r <dir> <host>:<absolute path> under $FAKE_SSH_ROOT.

Set FAKE_SCP_TAMPER=1 to corrupt one uploaded file, which must make the remote helper reject
the upload instead of publishing it.
"""
import os
import shutil
import sys
from pathlib import Path

root = Path(os.environ["FAKE_SSH_ROOT"])
root.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:]
if len(args) != 3 or args[0] != "-r" or ":" not in args[2]:
    print('{"status":"error","error":"unexpected fake scp arguments"}')
    sys.exit(2)
source = Path(args[1])
destination = args[2].split(":", 1)[1]
target = root / destination.lstrip("/")
target.mkdir(parents=True, exist_ok=True)
copy = target / source.name
if copy.exists():
    shutil.rmtree(copy)
shutil.copytree(source, copy)
if os.environ.get("FAKE_SCP_TAMPER") == "1":
    files = sorted(path for path in copy.rglob("*") if path.is_file())
    if files:
        with files[0].open("ab") as handle:
            handle.write(b"tampered")
sys.exit(0)
