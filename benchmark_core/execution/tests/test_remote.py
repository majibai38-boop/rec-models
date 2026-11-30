"""Remote-execution tests against local ssh/scp doubles; no real host is contacted."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmark_core.archive.layout import attempt_staging
from benchmark_core.archive.publish import publish, verify
from benchmark_core.execution.__main__ import main
from benchmark_core.execution.remote import fetch, preflight, run_steps, validate_settings
from benchmark_core.inventory.config import ConfigError

FAKES = Path(__file__).resolve().parent / "fakes"
PYTHON = sys.executable


class RemoteExecutionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.remote_root = Path(self.temp.name) / "exec-host"
        self.remote_root.mkdir()
        self.archive_root = Path(self.temp.name) / "local-archive"
        self.previous = os.environ.get("FAKE_SSH_ROOT")
        os.environ["FAKE_SSH_ROOT"] = str(self.remote_root)
        self.addCleanup(self._restore)
        self.previous_docker = {key: os.environ.get(key) for key in
                                ("BENCH_DOCKER_JSON", "FAKE_CONTAINER_SOURCE", "FAKE_CONTAINER_DEST",
                                 "FAKE_DOCKER_MODE")}
        os.environ["BENCH_DOCKER_JSON"] = json.dumps([PYTHON, str(FAKES / "fake_docker.py")])
        os.environ["FAKE_CONTAINER_SOURCE"] = str(self.remote_root / "runs")
        os.environ["FAKE_CONTAINER_DEST"] = "/workspace/runs"
        os.environ.pop("FAKE_DOCKER_MODE", None)
        self.addCleanup(self._restore_docker)

    def _restore(self):
        if self.previous is None:
            os.environ.pop("FAKE_SSH_ROOT", None)
        else:
            os.environ["FAKE_SSH_ROOT"] = self.previous

    def _restore_docker(self):
        for key, value in self.previous_docker.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def settings(self, root="/runs", container=None):
        return validate_settings(host="bench-exec", work_root=root, python="python",
                                 container=container,
                                 ssh_command=[PYTHON, str(FAKES / "fake_ssh.py")],
                                 scp_command=[PYTHON, str(FAKES / "fake_scp.py")])

    def container(self):
        return {"name": "torch-npu", "work_root": "/workspace/runs"}

    def steps(self, *, fail=False):
        return [
            {"name": "prepare", "command": [PYTHON, "-c", "print('prepared')"]},
            {"name": "measure", "command": [PYTHON, "-c",
                                            "import pathlib;pathlib.Path('metrics.json').write_text('{}')\n"
                                            + ("raise SystemExit(1)" if fail else "print('ok')")]},
            {"name": "unused", "command": [PYTHON, "-c", "print('should not run')"]},
        ]

    def remote_attempt(self, run_id="run-1", attempt_id="attempt-1"):
        return self.remote_root / "runs" / run_id / attempt_id

    def test_preflight_creates_work_root(self):
        result = preflight(self.settings())
        self.assertEqual(result["status"], "ok")
        self.assertTrue((self.remote_root / "runs").is_dir())
        self.assertIn("python", result)

    def test_run_steps_captures_logs_and_steps_file(self):
        result = run_steps(self.settings(), "run-1", "attempt-1", self.steps())
        self.assertEqual(result["status"], "passed")
        self.assertEqual([step["name"] for step in result["steps"]], ["prepare", "measure", "unused"])
        work = self.remote_attempt()
        self.assertEqual((work / "logs" / "prepare.log").read_text(encoding="utf-8").strip(), "prepared")
        self.assertTrue((work / "metrics.json").is_file())
        steps_file = json.loads((work / "steps.json").read_text(encoding="utf-8"))
        self.assertEqual(steps_file["status"], "passed")

    def test_container_preflight_checks_running_image_and_mount(self):
        result = preflight(self.settings(container=self.container()))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["container"]["name"], "torch-npu")
        self.assertEqual(result["container"]["work_root"], "/workspace/runs")
        self.assertIn("Python", result["container"]["version"])
        self.assertTrue(result["container"]["image"].startswith("sha256:"))

    def test_container_steps_run_through_docker_exec(self):
        steps = [{"name": "probe", "command": [PYTHON, "-c",
                                               "import pathlib;pathlib.Path('probe.txt').write_text('inside')"]}]
        result = run_steps(self.settings(container=self.container()), "run-1", "attempt-1", steps)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["remote"]["container"], "torch-npu")
        probe = self.remote_attempt() / "probe.txt"
        self.assertTrue(probe.is_file())
        self.assertEqual(probe.read_text(encoding="utf-8"), "inside")
        self.assertTrue((self.remote_attempt() / "logs" / "probe.log").is_file())

    def test_container_preflight_rejects_stopped_or_unmounted_containers(self):
        for mode, message in (("not_running", "not running"), ("no_mount", "not mounted")):
            os.environ["FAKE_DOCKER_MODE"] = mode
            with self.subTest(mode=mode), self.assertRaises(ConfigError) as caught:
                preflight(self.settings(container=self.container()))
            self.assertIn(message, str(caught.exception))
            os.environ.pop("FAKE_DOCKER_MODE", None)

    def test_container_run_then_fetch_and_publish(self):
        steps = [{"name": "probe", "command": [PYTHON, "-c", "print('container ok')"]}]
        run_steps(self.settings(container=self.container()), "run-1", "attempt-1", steps)
        fetched = fetch(self.settings(container=self.container()), "run-1", "attempt-1", self.archive_root)
        self.assertTrue((Path(fetched["staging"]) / "logs" / "probe.log").is_file())
        result = publish(self.archive_root, "run-1", "attempt-1")
        self.assertEqual(verify(Path(result["path"]))["ok"], True)

    def test_failed_step_stops_the_remaining_steps(self):
        result = run_steps(self.settings(), "run-1", "attempt-1", self.steps(fail=True))
        self.assertEqual(result["status"], "failed")
        self.assertEqual([step["name"] for step in result["steps"]], ["prepare", "measure"])
        self.assertEqual(result["steps"][1]["exit_code"], 1)
        self.assertFalse((self.remote_attempt() / "logs" / "unused.log").exists())

    def test_fetch_then_publish_produces_a_verified_local_archive(self):
        run_steps(self.settings(), "run-1", "attempt-1", self.steps())
        fetched = fetch(self.settings(), "run-1", "attempt-1", self.archive_root)
        staging = Path(fetched["staging"])
        self.assertEqual(staging, attempt_staging(self.archive_root, "run-1", "attempt-1"))
        self.assertTrue((staging / "logs" / "prepare.log").is_file())
        result = publish(self.archive_root, "run-1", "attempt-1")
        self.assertEqual(result["status"], "published")
        final = Path(result["path"])
        self.assertEqual(verify(final)["ok"], True)
        self.assertTrue((final / "steps.json").is_file())

    def test_fetch_missing_remote_attempt_is_reported(self):
        with self.assertRaises(ConfigError) as caught:
            fetch(self.settings(), "run-1", "attempt-9", self.archive_root)
        self.assertIn("scp fetch failed", str(caught.exception))

    def test_fetch_refuses_a_nonempty_local_staging(self):
        staging = attempt_staging(self.archive_root, "run-1", "attempt-1")
        staging.mkdir(parents=True)
        (staging / "stale.log").write_text("old\n", encoding="utf-8")
        with self.assertRaises(ConfigError) as caught:
            fetch(self.settings(), "run-1", "attempt-1", self.archive_root)
        self.assertIn("already has files", str(caught.exception))

    def test_settings_reject_unsafe_targets(self):
        for host, root in (("bad host", "/runs"), ("", "/runs"), ("bench-exec", "relative"),
                           ("bench-exec", "/runs/"), ("bench-exec", "/a/../b"), ("bench-exec", "/a\x00b")):
            with self.subTest(host=host, root=root), self.assertRaises(ConfigError):
                validate_settings(host=host, work_root=root)
        with self.assertRaises(ConfigError):
            validate_settings(host="bench-exec", work_root="/runs", python="../python")

    def test_step_contract_rejects_unsafe_values(self):
        settings = self.settings()
        for steps in ([], [{"name": "Bad Name", "command": ["true"]}],
                      [{"name": "a", "command": []}],
                      [{"name": "a", "command": ["true"], "cwd": "../escape"}],
                      [{"name": "a", "command": ["true"], "timeout_seconds": 0}],
                      [{"name": "a", "command": ["true"]}, {"name": "a", "command": ["true"]}],
                      [{"name": "a", "command": ["true"], "unknown": 1}]):
            with self.subTest(steps=steps), self.assertRaises(ConfigError):
                run_steps(settings, "run-1", "attempt-1", steps)

    def test_cli_run_and_fetch(self):
        steps = [{"name": "prepare", "command": [PYTHON, "-c", "print('cli')"]}]
        common = ["--ssh-host", "bench-exec", "--work-root", "/runs", "--remote-python", "python",
                  "--ssh-command", json.dumps([PYTHON, str(FAKES / "fake_ssh.py")]),
                  "--scp-command", json.dumps([PYTHON, str(FAKES / "fake_scp.py")])]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["run", *common, "--run-id", "run-2", "--attempt-id", "attempt-1",
                         "--steps", json.dumps(steps)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buffer.getvalue())["status"], "passed")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["fetch", *common, "--run-id", "run-2", "--attempt-id", "attempt-1",
                         "--root", str(self.archive_root)])
        self.assertEqual(code, 0)
        self.assertTrue(Path(json.loads(buffer.getvalue())["staging"]).is_dir())


if __name__ == "__main__":
    unittest.main()
