"""Index published attempts by reading the archive layout; the files stay the source of truth."""
from __future__ import annotations

import json
from pathlib import Path

from benchmark_core.archive.layout import published_root
from benchmark_core.archive.publish import COMPLETE, INDEX, verify
from benchmark_core.inventory.config import ConfigError, load_json
from benchmark_core.workflow.state import validate_id

TEXT_TYPES = {"application/json", "application/x-ndjson", "text/plain", "text/markdown", "text/csv"}
MAX_PREVIEW_BYTES = 2_000_000


class NotFound(ConfigError):
    """The requested run, attempt or file is not part of the published archive."""


def _load_optional(path):
    try:
        return load_json(path) if path.is_file() else None
    except ConfigError:
        return None


def _manifest_summary(manifest):
    if not isinstance(manifest, dict):
        return {"backend": None, "device": None, "node": None, "benchmark": "unknown", "phases": {}}
    execution = manifest.get("execution") if isinstance(manifest.get("execution"), dict) else {}
    result = manifest.get("result") if isinstance(manifest.get("result"), dict) else {}
    phases = manifest.get("phases") if isinstance(manifest.get("phases"), dict) else {}
    return {"backend": execution.get("backend"), "device": execution.get("device_id"),
            "node": execution.get("node"), "benchmark": result.get("benchmark", "unknown"),
            "phases": {name: (value.get("state") if isinstance(value, dict) else None)
                       for name, value in phases.items()}}


def _metric_rows(metrics):
    if not isinstance(metrics, dict) or not isinstance(metrics.get("metrics"), list):
        return []
    rows = []
    for metric in metrics["metrics"]:
        if not isinstance(metric, dict):
            continue
        rows.append({"name": metric.get("name"), "value": metric.get("value"),
                     "unit": metric.get("unit"), "scope": metric.get("scope"),
                     "aggregation": metric.get("aggregation"),
                     "sample_count": metric.get("sample_count"),
                     "validity": metric.get("validity"), "reason": metric.get("reason")})
    return rows


def _timestamp(complete):
    if isinstance(complete, dict) and isinstance(complete.get("published_at"), str):
        return complete["published_at"]
    return None


def _artifact_files(index):
    if not isinstance(index, dict) or not isinstance(index.get("files"), list):
        return []
    return [entry for entry in index["files"] if isinstance(entry, dict) and isinstance(entry.get("path"), str)]


def summarise(attempt):
    """One published attempt as a display record; validity comes from recomputing hashes."""
    attempt = Path(attempt)
    report = verify(attempt)
    complete = _load_optional(attempt / COMPLETE)
    index = _load_optional(attempt / INDEX)
    manifest = _load_optional(attempt / "manifest.json")
    resolved = _load_optional(attempt / "resolved_workflow.json")
    target = resolved.get("target") if isinstance(resolved, dict) and isinstance(resolved.get("target"), dict) else {}
    recipe = resolved.get("recipe") if isinstance(resolved, dict) and isinstance(resolved.get("recipe"), dict) else {}
    return {"run_id": attempt.parent.name, "attempt_id": attempt.name,
            "status": "published" if report["ok"] else "invalid",
            "problems": report["problems"], "published_at": _timestamp(complete),
            "files": report["files"], "total_bytes": report["total_bytes"],
            "artifacts_sha256": report["artifacts_sha256"],
            "target": target.get("id"), "recipe": recipe.get("id"), "backend": recipe.get("backend"),
            **_manifest_summary(manifest),
            "metrics": _metric_rows(_load_optional(attempt / "metrics.json")),
            "artifacts": _artifact_files(index),
            "manifest": manifest if isinstance(manifest, dict) else None}


class ArchiveIndex:
    """Scan `<root>/runs/<run_id>/<attempt_id>/` and expose read-only lookups."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def attempts(self, *, query=None, status=None):
        root = published_root(self.root)
        if not root.is_dir():
            return []
        needle = (query or "").strip().casefold()
        entries = []
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir():
                continue
            for attempt in sorted(run_dir.iterdir()):
                if not attempt.is_dir():
                    continue
                entry = summarise(attempt)
                if status and entry["status"] != status:
                    continue
                if needle and needle not in f"{entry['run_id']} {entry['attempt_id']} " \
                        f"{entry['target'] or ''} {entry['recipe'] or ''} {entry['backend'] or ''}".casefold():
                    continue
                entries.append(entry)
        return entries

    def entry(self, run_id, attempt_id):
        validate_id(run_id, "run_id")
        validate_id(attempt_id, "attempt_id")
        attempt = published_root(self.root) / run_id / attempt_id
        if not attempt.is_dir():
            raise NotFound(f"unknown attempt: {run_id}/{attempt_id}")
        return summarise(attempt)

    def attempt_path(self, run_id, attempt_id):
        return published_root(self.root) / run_id / attempt_id

    def listed_files(self, entry):
        files = [dict(item, generated=False) for item in entry["artifacts"]]
        for name in (INDEX, COMPLETE):
            path = self.attempt_path(entry["run_id"], entry["attempt_id"]) / name
            if path.is_file():
                files.append({"path": name, "size_bytes": path.stat().st_size, "generated": True,
                              "media_type": "application/json" if name == INDEX else "text/plain"})
        return files

    def resolve_file(self, entry, relative, *, max_bytes=None):
        """Only files listed in artifacts.json (plus the index and COMPLETE) are readable."""
        allowed = {item["path"] for item in self.listed_files(entry)}
        if relative not in allowed:
            raise NotFound(f"file is not listed in artifacts.json: {relative}")
        root = self.attempt_path(entry["run_id"], entry["attempt_id"]).resolve()
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise NotFound(f"file escapes the attempt directory: {relative}") from exc
        if not path.is_file():
            raise NotFound(f"file is missing: {relative}")
        if max_bytes is not None and path.stat().st_size > max_bytes:
            raise NotFound(f"file is too large to preview: {relative}")
        return path

    def read_text(self, entry, relative, *, max_bytes=MAX_PREVIEW_BYTES):
        path = self.resolve_file(entry, relative, max_bytes=max_bytes)
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise NotFound(f"file is not UTF-8 text: {relative}") from exc

    def read_bytes(self, entry, relative, *, max_bytes=MAX_PREVIEW_BYTES):
        path = self.resolve_file(entry, relative, max_bytes=max_bytes)
        return path.read_bytes()
