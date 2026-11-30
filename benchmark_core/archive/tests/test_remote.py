"""SSH archive tests against local command doubles; no real SSH host is contacted."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmark_core.archive.__main__ import main
from benchmark_core.archive.layout import create_staging
from benchmark_core.archive.publish import verify
from benchmark_core.archive.remote import default_settings, preflight, publish_ssh
from benchmark_core.inventory.config import ConfigError

FAKES = Path(__file__).resolve().parent / "fakes"
PYTHON = sys.executable
PUBLISHED_AT = "2026-11-30T00:00:00+00:00"


class RemoteArchiveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.local_root = Path(self.temp.name) / "local-archive"
        self.remote_root = Path(self.temp.name) / "remote-host"
        self.remote_root.mkdir()
        self.previous = os.environ.get("FAKE_SSH_ROOT")
        os.environ["FAKE_SSH_ROOT"] = str(self.remote_root)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        if self.previous is None:
            os.environ.pop("FAKE_SSH_ROOT", None)
        else:
            os.environ["FAKE_SSH_ROOT"] = self.previous

    def settings(self, **overrides):
        options = {"python": "python",
                   "ssh_command": [PYTHON, str(FAKES / "fake_ssh.py")],
                   "scp_command": [PYTHON, str(FAKES / "fake_scp.py")]}
        options.update(overrides)
        return default_settings("bench-archive", "/archive", **options)

    def stage(self, files=None, attempt_id=None):
        directory, attempt_id = create_staging(self.local_root, "run-1", attempt_id)
        for name, content in (files or {}).items():
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return directory, attempt_id

    def remote_attempt(self, attempt_id="attempt-1"):
        return self.remote_root / "archive" / "runs" / "run-1" / attempt_id

    def test_preflight_creates_remote_layout(self):
        result = preflight(self.settings(), run_id="run-1")
        self.assertEqual(result["status"], "ok")
        self.assertTrue((self.remote_root / "archive" / "runs").is_dir())
        self.assertTrue((self.remote_root / "archive" / "staging" / "run-1").is_dir())

    def test_publish_uploads_verifies_and_publishes(self):
        staged, attempt_id = self.stage({"metrics.json": "{}\n", "logs/run.log": "ok\n"})
        result = publish_ssh(self.local_root, "run-1", attempt_id, self.settings(),
                             published_at=PUBLISHED_AT)
        self.assertEqual(result["status"], "published")
        final = self.remote_attempt()
        self.assertEqual(final, Path(result["path"]))
        self.assertTrue((final / "artifacts.json").is_file())
        complete = json.loads((final / "COMPLETE").read_text(encoding="utf-8"))
        self.assertEqual(complete["run_id"], "run-1")
        self.assertEqual(complete["published_at"], PUBLISHED_AT)
        self.assertEqual(verify(final)["ok"], True)
        self.assertEqual(staged, Path(result["local_staging"]))
        self.assertTrue(staged.is_dir())
        self.assertFalse((self.remote_root / "archive" / "staging" / "run-1" / attempt_id).exists())

    def test_republish_identical_content_is_idempotent(self):
        _, attempt_id = self.stage({"metrics.json": "{}\n"})
        publish_ssh(self.local_root, "run-1", attempt_id, self.settings(), published_at=PUBLISHED_AT)
        result = publish_ssh(self.local_root, "run-1", attempt_id, self.settings(), published_at=PUBLISHED_AT)
        self.assertEqual(result["status"], "existing")
        self.assertEqual(verify(self.remote_attempt())["ok"], True)

    def test_republish_different_content_conflicts(self):
        staged, attempt_id = self.stage({"metrics.json": "{}\n"})
        publish_ssh(self.local_root, "run-1", attempt_id, self.settings(), published_at=PUBLISHED_AT)
        (staged / "metrics.json").write_text('{"changed": true}\n', encoding="utf-8")
        with self.assertRaises(ConfigError) as caught:
            publish_ssh(self.local_root, "run-1", attempt_id, self.settings(), published_at=PUBLISHED_AT)
        self.assertIn("conflict", str(caught.exception))

    def test_tampered_upload_is_rejected_without_publishing(self):
        _, attempt_id = self.stage({"metrics.json": "{}\n"})
        os.environ["FAKE_SCP_TAMPER"] = "1"
        self.addCleanup(os.environ.pop, "FAKE_SCP_TAMPER", None)
        with self.assertRaises(ConfigError) as caught:
            publish_ssh(self.local_root, "run-1", attempt_id, self.settings(), published_at=PUBLISHED_AT)
        self.assertIn("remote archive error", str(caught.exception))
        self.assertFalse(self.remote_attempt().exists())
        self.assertFalse((self.remote_root / "archive" / "staging" / "run-1" / attempt_id / "COMPLETE").exists())

    def test_missing_staging_is_reported(self):
        with self.assertRaises(ConfigError) as caught:
            publish_ssh(self.local_root, "run-1", "attempt-9", self.settings())
        self.assertIn("staging attempt not found", str(caught.exception))

    def test_settings_reject_unsafe_targets(self):
        for host, root in (("bad host", "/archive"), ("", "/archive"),
                           ("bench-archive", "relative/path"), ("bench-archive", "/archive/"),
                           ("bench-archive", "/srv/../escape"), ("bench-archive", "/srv\x00x")):
            with self.subTest(host=host, root=root), self.assertRaises(ConfigError):
                default_settings(host, root)
        with self.assertRaises(ConfigError):
            default_settings("bench-archive", "/archive", python="../python")

    def test_cli_publish_ssh_with_command_overrides(self):
        staged, attempt_id = self.stage({"metrics.json": "{}\n"})
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["publish", "--root", str(self.local_root), "--run-id", "run-1",
                         "--attempt-id", attempt_id, "--transport", "ssh",
                         "--ssh-host", "bench-archive", "--remote-root", "/archive",
                         "--remote-python", "python",
                         "--ssh-command", json.dumps([PYTHON, str(FAKES / "fake_ssh.py")]),
                         "--scp-command", json.dumps([PYTHON, str(FAKES / "fake_scp.py")])])
        self.assertEqual(code, 0)
        result = json.loads(buffer.getvalue())
        self.assertEqual(result["status"], "published")
        self.assertEqual(verify(self.remote_attempt())["ok"], True)
        self.assertTrue(staged.is_dir())

    def test_cli_requires_ssh_target(self):
        _, attempt_id = self.stage({"metrics.json": "{}\n"})
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["publish", "--root", str(self.local_root), "--run-id", "run-1",
                         "--attempt-id", attempt_id, "--transport", "ssh"])
        self.assertEqual(code, 2)
        self.assertIn("requires --ssh-host", json.loads(buffer.getvalue())["error"])


if __name__ == "__main__":
    unittest.main()

