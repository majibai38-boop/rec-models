"""SSH execution transport: run steps on a host, optionally inside a long-running container.

The helper is self-contained and receives a base64 JSON payload through the SSH environment.
Steps are argv arrays (no shell). With a container, each step becomes
``docker exec -w <container work dir> <name> <argv>`` and the host work root must be mounted at
the container work root so logs and artifacts stay fetchable from the host.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from benchmark_core.archive.layout import attempt_staging
from benchmark_core.inventory.config import ConfigError
from benchmark_core.workflow.state import validate_id

SSH_ALIAS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
REMOTE_ROOT = re.compile(r"^/[A-Za-z0-9._/-]+$")
PYTHON = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
CONTAINER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
STEP_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
PAYLOAD_ENV = "BENCH_PAYLOAD"

HELPER = r'''#!/usr/bin/env python3
import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STEP_NAME_OK = "abcdefghijklmnopqrstuvwxyz0123456789_-"


def fail(message):
    print(json.dumps({"status": "error", "error": message}, ensure_ascii=False), flush=True)
    sys.exit(2)


def load_payload():
    raw = os.environ.get("BENCH_PAYLOAD", "")
    if not raw:
        fail("missing payload")
    try:
        return json.loads(base64.b64decode(raw).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        fail("invalid payload: %s" % exc)


def docker_command():
    raw = os.environ.get("BENCH_DOCKER_JSON", "")
    if not raw:
        return ["docker"]
    try:
        value = json.loads(raw)
    except ValueError:
        fail("BENCH_DOCKER_JSON must be a JSON array")
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        fail("BENCH_DOCKER_JSON must be a nonempty JSON array of strings")
    return value


def run_quiet(command, timeout=60):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        fail("could not run %r: %s" % (command, exc))


def inspect_container(container):
    docker = docker_command()
    result = run_quiet([*docker, "inspect", container["name"]])
    if result.returncode != 0:
        fail("docker inspect failed for %r: %s" % (container["name"], (result.stderr or "").strip()[-300:]))
    try:
        data = json.loads(result.stdout)
    except ValueError:
        fail("docker inspect returned invalid JSON")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        fail("docker inspect returned no container")
    info = data[0]
    if not (info.get("State") or {}).get("Running"):
        fail("container is not running: %r" % container["name"])
    mounts = info.get("Mounts") or []
    match = None
    for mount in mounts:
        if isinstance(mount, dict) and mount.get("Destination") == container["work_root"]:
            match = mount
            break
    if match is None:
        fail("container work root is not mounted: %r" % container["work_root"])
    if os.path.realpath(str(match.get("Source"))) != os.path.realpath(container["host_root"]):
        fail("container mount source does not match the host work root")
    info["_host_root"] = str(match.get("Source"))
    return info


def preflight(root, container):
    root.mkdir(parents=True, exist_ok=True)
    probe = root / (".probe-%d" % os.getpid())
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    usage = shutil.disk_usage(root)
    result = {"status": "ok", "python": "%d.%d" % sys.version_info[:2], "free_bytes": usage.free}
    if container:
        info = inspect_container({**container, "host_root": str(root)})
        docker = docker_command()
        version = run_quiet([*docker, "exec", container["name"], container.get("python", "python3"), "-V"])
        if version.returncode != 0:
            fail("container python is not runnable: %s" % (version.stderr or "").strip()[-300:])
        result["container"] = {"name": container["name"],
                               "image": str(info.get("Image") or ""),
                               "image_name": str((info.get("Config") or {}).get("Image") or ""),
                               "work_root": container["work_root"],
                               "version": (version.stdout or version.stderr or "").strip()}
    return result


def inside(root, relative):
    target = (root / relative).resolve()
    if os.path.commonpath([str(root.resolve()), str(target)]) != str(root.resolve()):
        fail("step cwd escapes the attempt directory: %r" % (relative,))
    return target


def run_steps(root, payload):
    run_id = payload.get("run_id", "")
    attempt_id = payload.get("attempt_id", "")
    for value in (run_id, attempt_id):
        if not value or any(ch not in STEP_NAME_OK + "." for ch in value):
            fail("invalid run or attempt id")
    container = payload.get("container")
    work = root / run_id / attempt_id
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    docker = docker_command() if container else []
    if container:
        inspect_container({**container, "host_root": str(root)})
    results = []
    status = "passed"
    steps = payload.get("steps") or []
    if not isinstance(steps, list) or not 1 <= len(steps) <= 20:
        fail("steps must contain 1..20 entries")
    for step in steps:
        name = step.get("name", "")
        command = step.get("command")
        if not isinstance(name, str) or not name or any(ch not in STEP_NAME_OK for ch in name):
            fail("invalid step name: %r" % (name,))
        if not isinstance(command, list) or not command or len(command) > 100:
            fail("invalid command for step %r" % (name,))
        if any(not isinstance(item, str) or not item or "\x00" in item for item in command):
            fail("invalid command argument for step %r" % (name,))
        timeout = step.get("timeout_seconds", 600)
        if type(timeout) is not int or not 1 <= timeout <= 86400:
            fail("invalid timeout for step %r" % (name,))
        cwd = inside(work, step.get("cwd") or ".")
        if container:
            container_cwd = "%s/%s/%s" % (container["work_root"], run_id, attempt_id)
            if (step.get("cwd") or ".") != ".":
                container_cwd = container_cwd + "/" + step["cwd"]
            argv = [*docker, "exec", "-w", container_cwd, container["name"], *command]
            cwd = work
        else:
            argv = command
        started = time.time()
        timed_out = False
        try:
            result = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
            exit_code = result.returncode
            output = (result.stdout or "") + (result.stderr or "")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            output = "%s\n[timeout after %ss]" % ((exc.stdout or "") + (exc.stderr or ""), timeout)
        except OSError as exc:
            timed_out = False
            exit_code = None
            output = "could not start command: %s" % exc
        (logs / ("%s.log" % name)).write_text(output, encoding="utf-8")
        results.append({"name": name, "exit_code": exit_code,
                        "duration_seconds": round(time.time() - started, 3), "timed_out": timed_out})
        if exit_code != 0:
            status = "failed"
            break
    (work / "steps.json").write_text(json.dumps({"status": status, "steps": results},
                                                ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": status, "work_dir": str(work), "run_id": run_id, "attempt_id": attempt_id,
            "steps": results}


def main():
    payload = load_payload()
    root_value = payload.get("root", "")
    if not root_value or not os.path.isabs(root_value):
        fail("root must be an absolute path")
    root = Path(root_value)
    action = payload.get("action")
    if action == "preflight":
        return preflight(root, payload.get("container"))
    if action == "run":
        return run_steps(root, payload)
    fail("unknown action: %r" % (action,))


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False), flush=True)
'''


def _command(value, where):
    if not isinstance(value, (list, tuple)) or not value or len(value) > 32:
        raise ConfigError(f"{where}: expected a command list")
    for item in value:
        if not isinstance(item, str) or not item or "\x00" in item:
            raise ConfigError(f"{where}: invalid command argument")
    return list(value)


def _container(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigError("execution.container: expected an object")
    unknown = set(value) - {"name", "work_root", "python"}
    if unknown:
        raise ConfigError(f"execution.container: unknown fields {sorted(unknown)}")
    name = value.get("name")
    if not isinstance(name, str) or not CONTAINER.fullmatch(name):
        raise ConfigError("execution.container.name: expected a docker container name")
    work_root = value.get("work_root")
    if (not isinstance(work_root, str) or not REMOTE_ROOT.fullmatch(work_root)
            or work_root.endswith("/") or any(part in {"", ".", ".."} for part in work_root.split("/")[1:])):
        raise ConfigError("execution.container.work_root: expected an absolute POSIX path without a trailing slash")
    python = value.get("python", "python3")
    if not isinstance(python, str) or not PYTHON.fullmatch(python) or python.endswith("/") or ".." in python.split("/"):
        raise ConfigError("execution.container.python: expected a command name or absolute path")
    return {"name": name, "work_root": work_root, "python": python}


def validate_settings(*, host, work_root, python="python3", container=None,
                      ssh_command=("ssh",), scp_command=("scp",)):
    if not isinstance(host, str) or not SSH_ALIAS.fullmatch(host):
        raise ConfigError("execution.ssh_host: expected an existing SSH config alias")
    if not isinstance(work_root, str) or not REMOTE_ROOT.fullmatch(work_root) or work_root.endswith("/"):
        raise ConfigError("execution.work_root: expected an absolute POSIX path without a trailing slash")
    if any(part in {"", ".", ".."} for part in work_root.split("/")[1:]):
        raise ConfigError("execution.work_root: empty, '.' or '..' segments are not allowed")
    if (not isinstance(python, str) or not PYTHON.fullmatch(python) or python.endswith("/")
            or ".." in python.split("/")):
        raise ConfigError("execution.remote_python: expected a command name or absolute path")
    return {"host": host, "work_root": work_root, "python": python, "container": _container(container),
            "ssh_command": _command(ssh_command, "ssh_command"),
            "scp_command": _command(scp_command, "scp_command")}


def validate_steps(steps):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 20:
        raise ConfigError("steps: expected 1..20 entries")
    seen = set()
    cleaned = []
    for step in steps:
        if not isinstance(step, dict):
            raise ConfigError("step: expected an object")
        unknown = set(step) - {"name", "command", "cwd", "timeout_seconds"}
        if unknown:
            raise ConfigError(f"step: unknown fields {sorted(unknown)}")
        name = step.get("name")
        if not isinstance(name, str) or not STEP_NAME.fullmatch(name):
            raise ConfigError("step.name: use a lowercase identifier, max 40 characters")
        if name in seen:
            raise ConfigError(f"duplicate step name: {name}")
        seen.add(name)
        command = _command(step.get("command"), f"step {name}.command")
        cwd = step.get("cwd", ".")
        if (not isinstance(cwd, str) or not cwd or "\\" in cwd or cwd.startswith("/") or cwd.startswith("\\")
                or ":" in cwd or (cwd != "." and any(part in {"", ".", ".."} for part in cwd.split("/")))):
            raise ConfigError(f"step {name}.cwd: expected a relative directory inside the attempt")
        timeout = step.get("timeout_seconds", 600)
        if type(timeout) is not int or not 1 <= timeout <= 86400:
            raise ConfigError(f"step {name}.timeout_seconds: expected 1..86400")
        cleaned.append({"name": name, "command": command, "cwd": cwd, "timeout_seconds": timeout})
    return cleaned


def _run_helper(settings, payload, *, timeout):
    encoded = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
    command = [*settings["ssh_command"], settings["host"], f"{PAYLOAD_ENV}={encoded}",
               settings["python"], "-"]
    try:
        result = subprocess.run(command, input=HELPER, text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConfigError(f"ssh execution helper failed to run: {exc}") from exc
    payload_result = None
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload_result = json.loads(line)
            except ValueError:
                payload_result = None
            if payload_result is not None:
                break
    if payload_result is None:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        raise ConfigError(f"ssh execution helper returned no result (exit {result.returncode}): {' | '.join(tail)}")
    if payload_result.get("status") == "error":
        raise ConfigError(f"remote execution error: {payload_result.get('error')}")
    return payload_result


def _payload(settings, extra):
    return {"root": settings["work_root"], "container": settings.get("container"), **extra}


def preflight(settings, *, timeout=120):
    return _run_helper(settings, _payload(settings, {"action": "preflight"}), timeout=timeout)


def run_steps(settings, run_id, attempt_id, steps, *, timeout=3600):
    """Run the steps on the execution host; a non-zero step returns status=failed, not an error."""
    validate_id(run_id, "run_id")
    validate_id(attempt_id, "attempt_id")
    cleaned = validate_steps(steps)
    payload = _payload(settings, {"action": "run", "run_id": run_id, "attempt_id": attempt_id,
                                  "steps": cleaned})
    result = _run_helper(settings, payload, timeout=timeout)
    result["remote"] = {"host": settings["host"], "work_root": settings["work_root"]}
    if settings.get("container"):
        result["remote"]["container"] = settings["container"]["name"]
    return result


def fetch(settings, run_id, attempt_id, archive_root, *, timeout=900):
    """Copy the remote attempt directory into the local staging area for publishing."""
    validate_id(run_id, "run_id")
    validate_id(attempt_id, "attempt_id")
    remote = f"{settings['work_root']}/{run_id}/{attempt_id}"
    staging = attempt_staging(archive_root, run_id, attempt_id)
    if staging.is_dir() and any(staging.iterdir()):
        raise ConfigError(f"staging attempt already has files: {staging}")
    staging.mkdir(parents=True, exist_ok=True)
    parent = Path(archive_root).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(parent)) as temporary:
        command = [*settings["scp_command"], "-r", f"{settings['host']}:{remote}", temporary]
        try:
            result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ConfigError(f"scp fetch failed: {exc}") from exc
        if result.returncode != 0:
            tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
            raise ConfigError(f"scp fetch failed (exit {result.returncode}): {' | '.join(tail)}")
        downloaded = Path(temporary) / Path(remote).name
        if not downloaded.is_dir():
            raise ConfigError(f"remote attempt directory not found: {remote}")
        shutil.copytree(downloaded, staging, dirs_exist_ok=True)
    files = [path for path in staging.rglob("*") if path.is_file()]
    return {"staging": str(staging), "files": len(files),
            "remote": {"host": settings["host"], "work_root": settings["work_root"]}}
