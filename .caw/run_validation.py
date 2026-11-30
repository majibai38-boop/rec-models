#!/usr/bin/env python3
"""Run the repository's offline validation suite and emit CAW metrics/artifacts.

This is the command declared by .caw/validation.toml. It only runs the already-shipped
offline tools; it never executes a benchmark, container or GPU/NPU workload.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.environ.get("CAW_ARTIFACT_DIR", ROOT / "benchmark-results" / "validation"))
RAN = re.compile(r"Ran (\d+) tests?")

CHECKS = (
    ("benchmark-core-tests", ["-m", "unittest", "discover", "-s", "benchmark_core"]),
    ("benchmark-web-tests", ["-m", "unittest", "discover", "-s", "benchmark_web"]),
    ("workflow-check", ["-m", "benchmark_core.workflow", "check",
                        "benchmark_catalog/workflows/dlrm-small-local.json"]),
    ("planning-check-spec", ["-m", "benchmark_core.planning", "check", "spec",
                             "benchmark_catalog/experiments/dlrm-small-pair.json"]),
    ("planning-check-recipe-cuda", ["-m", "benchmark_core.planning", "check", "recipe",
                                    "benchmark_catalog/environments/cuda.template.json"]),
    ("planning-check-recipe-ascend", ["-m", "benchmark_core.planning", "check", "recipe",
                                      "benchmark_catalog/environments/ascend.template.json"]),
)


def run(name, arguments):
    result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True)
    output = f"{result.stdout}\n{result.stderr}"
    counts = RAN.findall(output)
    return {"name": name, "command": [sys.executable, *arguments], "exit_code": result.returncode,
            "passed": result.returncode == 0, "tests": int(counts[-1]) if counts else None,
            "output_tail": output[-4000:]}


def main():
    results = [run(name, arguments) for name, arguments in CHECKS]
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['name']} exit={result['exit_code']}", flush=True)
        if not result["passed"]:
            print(result["output_tail"], flush=True)
    total = sum(result["tests"] or 0 for result in results)
    summary = {"schema": "recbench.validation-summary/v1",
               "checks": [{key: result[key] for key in
                           ("name", "command", "exit_code", "passed", "tests", "output_tail")}
                          for result in results],
               "tests": total}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "validation-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not all(result["passed"] for result in results):
        failed = ", ".join(result["name"] for result in results if not result["passed"])
        print(f"validation failed: {failed}", file=sys.stderr, flush=True)
        return 1
    # The only metric the frozen manifest checks; a finite value proves the suite ran.
    print(f"CAW_METRIC tests={total}", flush=True)
    print(f"validation passed: {total} tests across {len(results)} checks", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
