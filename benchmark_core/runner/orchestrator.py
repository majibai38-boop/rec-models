"""One-command run orchestration: resolve, preflight, execute steps, fetch, manifest and publish."""
from __future__ import annotations

import datetime as dt
import socket
import subprocess
import time
from pathlib import Path

from benchmark_core.archive.layout import create_staging, existing_attempts, next_attempt_id
from benchmark_core.archive.publish import publish
from benchmark_core.execution.remote import fetch, preflight, run_steps, validate_settings, validate_steps
from benchmark_core.inventory.config import ConfigError, load_json
from benchmark_core.workflow.contracts import resolve_workflow
from benchmark_core.workflow.manifest import new_manifest, set_result, transition, write_json
from benchmark_core.workflow.state import validate_id


def _local_steps(root, run_id, attempt_id, steps, *, timeout):
    directory, attempt_id = create_staging(root, run_id, attempt_id)
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results = []
    status = "passed"
    for step in steps:
        cwd = directory if step["cwd"] == "." else directory / step["cwd"]
        started = time.time()
        timed_out = False
        try:
            result = subprocess.run(step["command"], cwd=str(cwd), capture_output=True, text=True,
                                    timeout=step["timeout_seconds"])
            exit_code = result.returncode
            output = (result.stdout or "") + (result.stderr or "")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            output = "%s\n[timeout after %ss]" % ((exc.stdout or "") + (exc.stderr or ""),
                                                  step["timeout_seconds"])
        except OSError as exc:
            timed_out = False
            exit_code = None
            output = "could not start command: %s" % exc
        (logs / ("%s.log" % step["name"])).write_text(output, encoding="utf-8")
        results.append({"name": step["name"], "exit_code": exit_code,
                        "duration_seconds": round(time.time() - started, 3), "timed_out": timed_out})
        if exit_code != 0:
            status = "failed"
            break
    write_json(directory / "steps.json", {"status": status, "steps": results})
    return directory, {"status": status, "steps": results, "run_id": run_id, "attempt_id": attempt_id}


def _manifest_for(resolved, run_id, attempt_id, *, run_result, prepared, now):
    execution = resolved["execution"]
    target = resolved["target"]
    archive = resolved["archive"]
    manifest_execution = {"transport": execution["transport"], "backend": target["backend"],
                          "node": target["node"], "device_id": target["device_id"]}
    if execution["transport"] == "ssh":
        manifest_execution["host"] = execution["host"]
    source = {"workflow_sha256": resolved["workflow_sha256"], "spec_sha256": resolved["spec_sha256"],
              "resolved_spec_sha256": resolved["resolved_spec_sha256"],
              "workflow_path": resolved["workflow_path"], "entry_workspace": resolved["entry_workspace"],
              "hostname": socket.gethostname()}
    archive_fields = {"transport": archive["transport"], "host": archive["host"],
                      "root": archive["root"], "web_base_url": archive["web_base_url"]}
    manifest = new_manifest(run_id, attempt_id, source=source, execution=manifest_execution,
                            archive=archive_fields, created_at=now)
    if prepared:
        transition(manifest, "prepare", "running", at=now)
        transition(manifest, "prepare", "succeeded", at=now, log="logs/preflight.json",
                   detail="remote preflight passed")
    else:
        transition(manifest, "prepare", "skipped", at=now)
    transition(manifest, "run", "running", at=now)
    if run_result["status"] == "passed":
        transition(manifest, "run", "succeeded", at=now, log="steps.json")
    else:
        failed = next((step for step in run_result["steps"] if step["exit_code"] != 0), {})
        transition(manifest, "run", "failed", at=now, log="steps.json", exit_code=1,
                   detail=f"step {failed.get('name')} exited {failed.get('exit_code')}")
    transition(manifest, "measure", "skipped", at=now)
    transition(manifest, "profile", "skipped", at=now)
    if run_result["status"] == "passed":
        set_result(manifest, "not_measured", reason="measurement steps are not declared yet", at=now)
    else:
        set_result(manifest, "invalid", reason="run steps failed", at=now)
    return manifest


def run(workflow_path, steps, run_id, attempt_id=None, *, ssh_command=None, scp_command=None,
        timeout=3600, now=None):
    """Execute one attempt from a workflow document and publish it locally."""
    workflow_path = Path(workflow_path).resolve()
    workflow = load_json(workflow_path)
    resolved_run = resolve_workflow(workflow, workflow_path=workflow_path)
    resolved = resolved_run["resolved"]
    execution = resolved["execution"]
    archive = resolved["archive"]
    archive_root = Path(archive["root"])
    validate_id(run_id, "run_id")
    attempt_id = attempt_id or next_attempt_id(existing_attempts(archive_root, run_id))
    validate_id(attempt_id, "attempt_id")
    steps = validate_steps(steps)
    now = now or dt.datetime.now(dt.timezone.utc)
    prepared = False
    if execution["transport"] == "ssh":
        settings = validate_settings(host=execution["host"], work_root=execution["work_root"],
                                     python=execution["python"], container=execution.get("container"),
                                     ssh_command=ssh_command or ("ssh",),
                                     scp_command=scp_command or ("scp",))
        preflight_result = preflight(settings)
        run_result = run_steps(settings, run_id, attempt_id, steps, timeout=timeout)
        fetched = fetch(settings, run_id, attempt_id, archive_root)
        staging = Path(fetched["staging"])
        write_json(staging / "logs" / "preflight.json", preflight_result)
        prepared = True
    else:
        staging, run_result = _local_steps(archive_root, run_id, attempt_id, steps, timeout=timeout)
    manifest = _manifest_for(resolved, run_id, attempt_id, run_result=run_result, prepared=prepared, now=now)
    write_json(staging / "manifest.json", manifest)
    published = publish(archive_root, run_id, attempt_id)
    return {"status": run_result["status"], "run_id": run_id, "attempt_id": attempt_id,
            "execution": {"transport": execution["transport"],
                          **({"host": execution["host"]} if execution["transport"] == "ssh" else {}),
                          **({"container": execution["container"]["name"]}
                             if execution.get("container") else {})},
            "archive": {"transport": archive["transport"], "root": archive["root"]},
            "published": published, "steps": run_result["steps"],
            "admission": resolved_run["admission"]["status"]}

