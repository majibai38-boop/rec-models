"""SSH archive transport: upload a staged attempt, verify and publish it on the target.

The remote side runs a short self-contained helper (stdin, stdlib only); it trusts nothing
from the upload and re-checks every size and SHA256 before writing COMPLETE and renaming the
attempt into runs/.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from benchmark_core.archive.layout import STAGING, attempt_staging
from benchmark_core.archive.publish import COMPLETE, INDEX
from benchmark_core.inventory.config import ConfigError
from benchmark_core.workflow.manifest import artifacts_index, write_json

SSH_ALIAS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
REMOTE_ROOT = re.compile(r"^/[A-Za-z0-9._/-]+$")
_HELPER_VERSION = "recbench-archive-helper/v1"

# Frozen on purpose: the remote helper must not import this package or the business code.
HELPER = r'''#!/usr/bin/env python3
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

INDEX = "artifacts.json"
COMPLETE = "COMPLETE"
ARTIFACTS = "recbench.artifacts/v1"
COMPLETE_SCHEMA = "recbench.archive-complete/v1"
HELPER_VERSION = "recbench-archive-helper/v1"


def fail(message):
    print(json.dumps({"status": "error", "error": message}, ensure_ascii=False), flush=True)
    sys.exit(2)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_index(staging):
    path = staging / INDEX
    if not path.is_file():
        fail("missing artifacts.json")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fail("invalid artifacts.json: %s" % exc)
    if document.get("schema_version") != ARTIFACTS:
        fail("unsupported artifacts schema")
    files = document.get("files")
    if not isinstance(files, list) or len(files) > 10000:
        fail("invalid files list")
    total = 0
    for entry in files:
        if not isinstance(entry, dict):
            fail("invalid artifact entry")
        name = entry.get("path")
        if (not isinstance(name, str) or not name or name.startswith("/") or "\\" in name
                or ":" in name or "\x00" in name):
            fail("invalid artifact path: %r" % (name,))
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            fail("invalid artifact path: %r" % (name,))
        size = entry.get("size_bytes")
        sha = entry.get("sha256")
        if type(size) is not int or size < 0 or not isinstance(sha, str) or len(sha) != 64:
            fail("invalid artifact metadata: %r" % (name,))
        try:
            int(sha, 16)
        except ValueError:
            fail("invalid artifact sha256: %r" % (name,))
        if name in (INDEX, COMPLETE):
            fail("reserved artifact name: %r" % (name,))
        total += size
    if document.get("total_bytes") != total:
        fail("total_bytes does not match the file list")
    return document


def inside(staging, relative):
    path = (staging / relative).resolve()
    root = staging.resolve()
    if os.path.commonpath([str(root), str(path)]) != str(root):
        fail("artifact path escapes the staging directory: %r" % (relative,))
    return path


def verify_files(staging, document):
    listed = set()
    for entry in document["files"]:
        path = inside(staging, entry["path"])
        listed.add(entry["path"])
        if not path.is_file():
            fail("missing file: %s" % entry["path"])
        if path.stat().st_size != entry["size_bytes"]:
            fail("size mismatch: %s" % entry["path"])
        if sha256_file(path) != entry["sha256"]:
            fail("sha256 mismatch: %s" % entry["path"])
    allowed = listed | {INDEX, COMPLETE}
    for path in staging.rglob("*"):
        if path.is_file():
            relative = path.relative_to(staging).as_posix()
            if relative not in allowed:
                fail("unlisted file: %s" % relative)


def prepare(root, run_id):
    root.mkdir(parents=True, exist_ok=True)
    (root / "staging").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    if run_id:
        (root / "staging" / run_id).mkdir(exist_ok=True)
    probe = root / (".probe-%s" % __import__("uuid").uuid4().hex)
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    usage = shutil.disk_usage(root)
    return {"status": "ok", "helper": HELPER_VERSION, "python": "%d.%d" % sys.version_info[:2],
            "free_bytes": usage.free}


def publish(root, run_id, attempt_id, published_at):
    staging = root / "staging" / run_id / attempt_id
    final = root / "runs" / run_id / attempt_id
    if not staging.is_dir():
        fail("staging attempt not found: %s" % staging)
    document = load_index(staging)
    verify_files(staging, document)
    if final.exists():
        existing = final / INDEX
        try:
            existing_document = json.loads(existing.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fail("published attempt has an invalid artifacts.json")
        if existing_document == document:
            return {"status": "existing", "path": str(final), "files": len(document["files"]),
                    "total_bytes": document["total_bytes"]}
        fail("conflict: attempt already published with different content")
    index_sha = sha256_file(staging / INDEX)
    marker = {"schema_version": COMPLETE_SCHEMA, "run_id": run_id, "attempt_id": attempt_id,
              "artifacts_sha256": index_sha, "published_at": published_at}
    (staging / COMPLETE).write_text(json.dumps(marker, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(staging, final)
    except OSError as exc:
        fail("could not publish attempt: %s" % exc)
    return {"status": "published", "path": str(final), "files": len(document["files"]),
            "total_bytes": document["total_bytes"], "artifacts_sha256": index_sha}


def main(argv):
    if not argv:
        fail("missing action")
    action, rest = argv[0], argv[1:]
    options = {}
    key = None
    for value in rest:
        if value.startswith("--"):
            key = value[2:]
            options[key] = ""
        elif key is not None:
            options[key] = value
    root_value = options.get("root", "")
    if not root_value or not os.path.isabs(root_value):
        fail("--root must be an absolute path")
    root = Path(root_value)
    if action == "preflight":
        return prepare(root, options.get("run-id", ""))
    if action == "publish":
        run_id = options.get("run-id", "")
        attempt_id = options.get("attempt-id", "")
        if not run_id or not attempt_id:
            fail("publish requires --run-id and --attempt-id")
        published_at = options.get("published-at") or dt.datetime.now(dt.timezone.utc).isoformat()
        return publish(root, run_id, attempt_id, published_at)
    fail("unknown action: %r" % (action,))


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), ensure_ascii=False), flush=True)
'''


def _command(value, where):
    if not isinstance(value, (list, tuple)) or not value or len(value) > 32:
        raise ConfigError(f"{where}: expected a command list")
    for item in value:
        if not isinstance(item, str) or not item or "\x00" in item:
            raise ConfigError(f"{where}: invalid command argument")
    return list(value)


def validate_settings(*, host, remote_root, python="python3", ssh_command=("ssh",), scp_command=("scp",)):
    if not isinstance(host, str) or not SSH_ALIAS.fullmatch(host):
        raise ConfigError("archive.ssh_host: expected an existing SSH config alias")
    if not isinstance(remote_root, str) or not REMOTE_ROOT.fullmatch(remote_root) or remote_root.endswith("/"):
        raise ConfigError("archive.remote_root: expected an absolute POSIX path without a trailing slash")
    if any(part in {"", ".", ".."} for part in remote_root.split("/")[1:]):
        raise ConfigError("archive.remote_root: empty, '.' or '..' segments are not allowed")
    if (not isinstance(python, str) or not re.fullmatch(r"[A-Za-z0-9._/-]{1,200}", python)
            or python.endswith("/") or ".." in python.split("/")):
        raise ConfigError("archive.remote_python: expected a command name or absolute path inside the host")
    return {"host": host, "remote_root": remote_root, "python": python,
            "ssh_command": _command(ssh_command, "ssh_command"),
            "scp_command": _command(scp_command, "scp_command")}


def _run_helper(settings, action, *arguments, timeout=300):
    command = [*settings["ssh_command"], settings["host"], settings["python"], "-", action, *arguments]
    try:
        result = subprocess.run(command, input=HELPER, text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConfigError(f"ssh helper failed to run: {exc}") from exc
    payload = None
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except ValueError:
                payload = None
            if payload is not None:
                break
    if payload is None:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        raise ConfigError(f"ssh helper returned no result (exit {result.returncode}): {' | '.join(tail)}")
    if payload.get("status") == "error":
        raise ConfigError(f"remote archive error: {payload.get('error')}")
    return payload


def preflight(settings, *, run_id=None, timeout=120):
    arguments = ["--root", settings["remote_root"]]
    if run_id:
        arguments += ["--run-id", run_id]
    return _run_helper(settings, "preflight", *arguments, timeout=timeout)


def _upload(settings, local, remote_directory, *, timeout=900):
    destination = f"{settings['host']}:{remote_directory}"
    command = [*settings["scp_command"], "-r", str(local), destination]
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConfigError(f"scp upload failed: {exc}") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        raise ConfigError(f"scp upload failed (exit {result.returncode}): {' | '.join(tail)}")


def publish_ssh(archive_root, run_id, attempt_id, settings, *, published_at=None, timeout=900):
    """Upload the staged attempt and publish it on the remote host; the local copy stays."""
    staged = attempt_staging(archive_root, run_id, attempt_id)
    if not staged.is_dir():
        raise ConfigError(f"staging attempt not found: {staged}")
    index = artifacts_index(staged)
    write_json(staged / INDEX, index)
    preflight(settings, run_id=run_id, timeout=min(120, timeout))
    run_directory = f"{settings['remote_root']}/{STAGING}/{run_id}"
    _upload(settings, staged, run_directory, timeout=timeout)
    arguments = ["--root", settings["remote_root"], "--run-id", run_id, "--attempt-id", attempt_id]
    if published_at:
        arguments += ["--published-at", published_at]
    try:
        result = _run_helper(settings, "publish", *arguments, timeout=timeout)
    except ConfigError as exc:
        raise ConfigError(f"{exc} (staged copy kept at {staged})") from exc
    return {**result, "transport": "ssh", "host": settings["host"],
            "remote_root": settings["remote_root"], "local_staging": str(staged)}


def default_settings(host, remote_root, **options):
    return validate_settings(host=host, remote_root=remote_root, **options)
