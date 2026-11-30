"""Read-only Web tests over synthetic archives; nothing here proves a real benchmark."""
import io
import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from benchmark_core.archive.layout import create_staging, published_root
from benchmark_core.archive.publish import publish
from benchmark_core.workflow.manifest import new_manifest, set_result, write_json
from benchmark_web.__main__ import main
from benchmark_web.app import make_server


class WebTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "archive"
        self.publish_run("dlrm-small", backend="cuda", device="0", reason=None,
                         metrics=[{"name": "throughput", "unit": "samples_per_second",
                                   "scope": "end_to_end", "aggregation": "median", "value": 1234.5,
                                   "sample_count": 5, "validity": "valid", "reason": None,
                                   "source": "measurement"}])
        self.server = make_server(self.root, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        host, port = self.server.server_address[:2]
        self.base = f"http://{host}:{port}"

    def publish_run(self, run_id, *, backend="cuda", device="0", reason=None, metrics=None):
        staged, attempt_id = create_staging(self.root, run_id)
        manifest = new_manifest(run_id, attempt_id, source={
            "workflow_sha256": "a" * 64, "spec_sha256": "b" * 64,
            "resolved_spec_sha256": "c" * 64, "workflow_path": "workflow.json",
            "entry_workspace": ".", "hostname": "test-host"},
            execution={"transport": "local", "backend": backend, "node": "gpu-01", "device_id": device},
            archive={"transport": "local", "host": "localhost", "root": str(self.root),
                     "web_base_url": None})
        if reason:
            set_result(manifest, "invalid", reason=reason)
        write_json(staged / "manifest.json", manifest)
        write_json(staged / "resolved_workflow.json",
                   {"target": {"id": "gpu"}, "recipe": {"id": "cuda-portable", "backend": backend}})
        if metrics is not None:
            write_json(staged / "metrics.json", {"schema_version": "recbench.metrics/v1",
                                                 "metrics": metrics})
        (staged / "logs").mkdir()
        (staged / "logs" / "prepare.log").write_text("prepared\n<script>alert(1)</script>\n", encoding="utf-8")
        (staged / "profile").mkdir()
        (staged / "profile" / "trace.trace").write_bytes(b"\x00\x01binary")
        return publish(self.root, run_id, attempt_id), attempt_id

    def request(self, path, method="GET"):
        request = urllib.request.Request(self.base + path, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()

    def text(self, path, method="GET"):
        status, headers, body = self.request(path, method)
        return status, headers, body.decode("utf-8", "replace")

    def test_list_shows_only_published_attempts(self):
        create_staging(self.root, "unpublished-run")
        status, _, body = self.text("/")
        self.assertEqual(status, 200)
        self.assertIn("dlrm-small", body)
        self.assertIn("published", body)
        self.assertNotIn("unpublished-run", body)

    def test_invalid_archive_is_flagged_and_filterable(self):
        result, attempt_id = self.publish_run("broken-run")
        (published_root(self.root) / "broken-run" / "attempt-1" / "COMPLETE").unlink()
        status, _, body = self.text("/")
        self.assertEqual(status, 200)
        self.assertIn("invalid", body)
        _, _, published_only = self.text("/?status=published")
        self.assertNotIn("broken-run", published_only)
        _, _, only_broken = self.text("/?q=broken")
        self.assertIn("broken-run", only_broken)
        self.assertNotIn("dlrm-small", only_broken)

    def test_detail_shows_target_metrics_and_files(self):
        response, attempt_id = self.publish_run("detail-run", metrics=[
            {"name": "throughput", "unit": "samples_per_second", "scope": "end_to_end",
             "aggregation": "median", "value": 999.0, "sample_count": 5, "validity": "valid",
             "reason": None, "source": "measurement"}])
        path = f"/run/detail-run/{attempt_id}"
        status, _, body = self.text(path)
        self.assertEqual(status, 200)
        self.assertIn("cuda-portable", body)
        self.assertIn("throughput", body)
        self.assertIn("999", body)
        self.assertIn("logs/prepare.log", body)
        self.assertIn("artifacts.json", body)
        self.assertIn("<span class=\"badge ok\">published</span>", body)

    def test_detail_escapes_manifest_values(self):
        self.publish_run("xss-run", reason="<script>alert(1)</script>")
        status, _, body = self.text("/run/xss-run/attempt-1")
        self.assertEqual(status, 200)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", body)
        self.assertNotIn("<script>alert(1)</script>", body)

    def test_text_file_preview_is_plain_text(self):
        status, headers, body = self.text("/file/dlrm-small/attempt-1/logs/prepare.log")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/plain; charset=utf-8")
        self.assertIn("<script>alert(1)</script>", body)
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_binary_file_is_downloaded_not_previewed(self):
        status, headers, body = self.text("/file/dlrm-small/attempt-1/profile/trace.trace")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertIn("application/octet-stream", headers["Content-Type"])

    def test_download_flag_sets_attachment(self):
        status, headers, _ = self.request("/file/dlrm-small/attempt-1/logs/prepare.log?download=1")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])

    def test_generated_files_are_served_as_text(self):
        for name in ("artifacts.json", "COMPLETE"):
            status, headers, body = self.text(f"/file/dlrm-small/attempt-1/{name}")
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "text/plain; charset=utf-8")
            self.assertTrue(body.strip())

    def test_unlisted_untracked_and_missing_files_are_rejected(self):
        attempt = published_root(self.root) / "dlrm-small" / "attempt-1"
        (attempt / "secret.txt").write_text("unlisted\n", encoding="utf-8")
        for path in ("/file/dlrm-small/attempt-1/secret.txt",
                     "/file/dlrm-small/attempt-1/../attempt-1/secret.txt",
                     "/file/dlrm-small/attempt-1/%2e%2e/secret.txt",
                     "/file/dlrm-small/attempt-1/logs/missing.log",
                     "/run/dlrm-small/attempt-1/logs/prepare.log"):
            status, _, _ = self.request(path)
            self.assertEqual(status, 404, path)

    def test_unknown_run_and_invalid_ids_are_rejected(self):
        for path in ("/run/unknown/attempt-1", "/run/BadID/attempt-1", "/run/dlrm-small/.."):
            status, _, _ = self.request(path)
            self.assertEqual(status, 404, path)

    def test_head_and_wrong_method(self):
        status, _, body = self.request("/", method="HEAD")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        status, _, _ = self.request("/", method="POST")
        self.assertEqual(status, 405)

    def test_list_command_prints_json(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--root", str(self.root), "--list"])
        self.assertEqual(code, 0)
        value = json.loads(buffer.getvalue())
        self.assertTrue(value["root"].endswith("archive"))
        self.assertEqual([entry["run_id"] for entry in value["attempts"]], ["dlrm-small"])

    def test_security_headers_present(self):
        _, headers, _ = self.request("/")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])


if __name__ == "__main__":
    unittest.main()
