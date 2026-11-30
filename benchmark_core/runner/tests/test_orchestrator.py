"""Orchestration tests with local ssh/scp doubles; no real host is contacted."""
import datetime as dt
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmark_core.archive.publish import verify
from benchmark_core.inventory.config import ConfigError, load_json
from benchmark_core.runner.__main__ import main
from benchmark_core.runner.orchestrator import run
from benchmark_core.workflow.manifest import validate_manifest

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "benchmark_catalog"
FAKES = Path(__file__).resolve().parents[2] / "execution" / "tests" / "fakes"
PYTHON = sys.executable
NOW = dt.datetime(2026, 11, 30, tzinfo=dt.timezone.utc)


class OrchestratorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.archive_root = self.dir / "archive"
        self.exec_root = self.dir / "exec-host"
        self.exec_root.mkdir()
        self.previous = os.environ.get("FAKE_SSH_ROOT")
        os.environ["FAKE_SSH_ROOT"] = str(self.exec_root)
        self.addCleanup(self._restore)
        self.steps = [{"name": "probe", "command": [
            PYTHON, "-c", "import pathlib;pathlib.Path('probe.txt').write_text('ok')"]}]

    def _restore(self):
        if self.previous is None:
            os.environ.pop("FAKE_SSH_ROOT", None)
        else:
            os.environ["FAKE_SSH_ROOT"] = self.previous

    def workflow(self, execution):
        document = {
            "schema_version": "recbench.workflow/v1",
            "benchmark_spec": str(CATALOG / "experiments" / "dlrm-small-pair.json"),
            "inventory_config": str(CATALOG / "inventory" / "nodes.example.json"),
            "environment_recipe": str(CATALOG / "environments" / "cuda.template.json"),
            "target_id": "gpu",
            "execution": execution,
            "archive": {"transport": "local", "host": "localhost", "root": "archive",
                        "web_base_url": None},
            "profile": {"enabled": False},
        }
        path = self.dir / "workflow.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def ssh_workflow(self):
        return self.workflow({"transport": "ssh", "host": "bench-exec", "work_root": "/runs"})

    def run_ssh(self, path, steps=None, run_id="run-1", attempt_id=None):
        return run(path, steps or self.steps, run_id, attempt_id, ssh_command=[PYTHON, str(FAKES / "fake_ssh.py")],
                   scp_command=[PYTHON, str(FAKES / "fake_scp.py")], timeout=120, now=NOW)

    def published(self, run_id="run-1", attempt_id="attempt-1"):
        return self.archive_root / "runs" / run_id / attempt_id

    def test_ssh_run_publishes_attempt_with_manifest(self):
        result = self.run_ssh(self.ssh_workflow())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["execution"]["transport"], "ssh")
        self.assertEqual(result["execution"]["host"], "bench-exec")
        final = self.published()
        self.assertEqual(Path(result["published"]["path"]), final)
        self.assertEqual(verify(final)["ok"], True)
        manifest = load_json(final / "manifest.json")
        validate_manifest(manifest)
        self.assertEqual(manifest["execution"]["transport"], "ssh")
        self.assertEqual(manifest["execution"]["host"], "bench-exec")
        self.assertEqual(manifest["phases"]["prepare"]["state"], "succeeded")
        self.assertEqual(manifest["phases"]["run"]["state"], "succeeded")
        self.assertEqual(manifest["phases"]["measure"]["state"], "skipped")
        self.assertEqual(manifest["result"]["benchmark"], "not_measured")
        self.assertTrue((final / "logs" / "preflight.json").is_file())
        self.assertTrue((final / "steps.json").is_file())
        self.assertTrue((final / "logs" / "probe.log").is_file())
        self.assertTrue((final / "probe.txt").is_file())

    def test_failed_step_is_archived_with_failed_phase(self):
        steps = [{"name": "probe", "command": [PYTHON, "-c", "raise SystemExit(3)"]}]
        result = self.run_ssh(self.ssh_workflow(), steps=steps)
        self.assertEqual(result["status"], "failed")
        final = self.published()
        self.assertEqual(verify(final)["ok"], True)
        manifest = load_json(final / "manifest.json")
        self.assertEqual(manifest["phases"]["run"]["state"], "failed")
        self.assertEqual(manifest["phases"]["run"]["exit_code"], 1)
        self.assertIn("step probe exited 3", manifest["phases"]["run"]["detail"])
        self.assertEqual(manifest["result"]["benchmark"], "invalid")

    def test_local_transport_runs_steps_on_this_machine(self):
        path = self.workflow({"transport": "local"})
        result = run(path, self.steps, "local-1", None, timeout=120, now=NOW)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["execution"]["transport"], "local")
        final = self.archive_root / "runs" / "local-1" / "attempt-1"
        self.assertEqual(Path(result["published"]["path"]), final)
        manifest = load_json(final / "manifest.json")
        self.assertEqual(manifest["phases"]["prepare"]["state"], "skipped")
        self.assertEqual(manifest["phases"]["run"]["state"], "succeeded")
        self.assertFalse((final / "logs" / "preflight.json").exists())
        self.assertTrue((final / "probe.txt").is_file())
        self.assertEqual(verify(final)["ok"], True)

    def test_new_attempt_is_allocated_after_publish(self):
        path = self.ssh_workflow()
        first = self.run_ssh(path)
        self.assertEqual(first["attempt_id"], "attempt-1")
        second = self.run_ssh(path)
        self.assertEqual(second["attempt_id"], "attempt-2")
        self.assertTrue((self.archive_root / "runs" / "run-1" / "attempt-2").is_dir())

    def test_cli_run_reports_published_attempt(self):
        path = self.ssh_workflow()
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["run", "--workflow", str(path), "--run-id", "cli-1",
                         "--steps", json.dumps(self.steps), "--timeout", "120",
                         "--ssh-command", json.dumps([PYTHON, str(FAKES / "fake_ssh.py")]),
                         "--scp-command", json.dumps([PYTHON, str(FAKES / "fake_scp.py")])])
        self.assertEqual(code, 0)
        result = json.loads(buffer.getvalue())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["attempt_id"], "attempt-1")
        self.assertTrue((self.archive_root / "runs" / "cli-1" / "attempt-1").is_dir())

    def test_invalid_steps_are_rejected_before_execution(self):
        with self.assertRaises(ConfigError):
            run(self.ssh_workflow(), [], "run-1", None, ssh_command=[PYTHON, str(FAKES / "fake_ssh.py")],
                scp_command=[PYTHON, str(FAKES / "fake_scp.py")], now=NOW)
        with self.assertRaises(ConfigError):
            run(self.ssh_workflow(), [{"name": "Bad Name", "command": ["true"]}], "run-1", None,
                ssh_command=[PYTHON, str(FAKES / "fake_ssh.py")],
                scp_command=[PYTHON, str(FAKES / "fake_scp.py")], now=NOW)


if __name__ == "__main__":
    unittest.main()
