"""Test double for docker: inspect/exec against the fake host root.

Environment:
- FAKE_CONTAINER_SOURCE: host path of the mounted work root
- FAKE_CONTAINER_DEST:   container path of that same mount
- FAKE_DOCKER_MODE:      ok | not_running | no_mount
"""
import json
import os
import subprocess
import sys
from pathlib import Path

source = Path(os.environ["FAKE_CONTAINER_SOURCE"])
destination = os.environ["FAKE_CONTAINER_DEST"]
mode = os.environ.get("FAKE_DOCKER_MODE", "ok")
args = sys.argv[1:]
if not args:
    sys.exit(2)
if args[0] == "inspect":
    mounts = [] if mode == "no_mount" else [{"Source": str(source), "Destination": destination}]
    info = {"State": {"Running": mode != "not_running"},
            "Image": "sha256:" + "a" * 64,
            "Config": {"Image": "pytorch/pytorch:fake-cann"},
            "Mounts": mounts}
    print(json.dumps([info]))
    sys.exit(0)
if args[0] == "exec":
    rest = args[1:]
    if rest and rest[0] == "-w":
        container_dir = rest[1]
        name, command = rest[2], rest[3:]
        if container_dir.startswith(destination):
            host_dir = str(source) + container_dir[len(destination):]
        else:
            print("container cwd is outside the mount", file=sys.stderr)
            sys.exit(1)
        result = subprocess.run(command, cwd=host_dir, text=True)
        sys.exit(result.returncode)
    command = rest[1:]
    if command and command[0] in {"python3", "python"}:
        command = [sys.executable, *command[1:]]
    result = subprocess.run(command, text=True)
    sys.exit(result.returncode)
print("unsupported fake docker arguments", file=sys.stderr)
sys.exit(2)
