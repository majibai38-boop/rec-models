"""Stdlib-only read-only HTTP server; it serves pages and archived files, nothing else."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from benchmark_core.inventory.config import ConfigError
from benchmark_web.index import MAX_PREVIEW_BYTES, TEXT_TYPES, ArchiveIndex, NotFound
from benchmark_web.views import render_detail, render_error, render_list

CSP = "default-src 'none'; style-src 'unsafe-inline'"


class ArchiveHandler(BaseHTTPRequestHandler):
    index: ArchiveIndex
    server_version = "recbench-web/0.1"

    def do_GET(self):
        try:
            self._route()
        except (NotFound, ConfigError) as exc:
            self._html(404, render_error(404, str(exc)))
        except (ValueError, OSError) as exc:
            self._html(400, render_error(400, f"bad request: {exc}"))

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        self._send(405, b"method not allowed\n", "text/plain; charset=utf-8")

    def _route(self):
        parsed = urlsplit(self.path)
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        query = parse_qs(parsed.query)
        if not parts:
            entries = self.index.attempts(query=(query.get("q") or [""])[0],
                                          status=(query.get("status") or [""])[0])
            self._html(200, render_list(entries, query=(query.get("q") or [""])[0],
                                        status=(query.get("status") or [""])[0]))
            return
        if parts[0] == "run" and len(parts) == 3:
            entry = self.index.entry(parts[1], parts[2])
            self._html(200, render_detail(entry, self.index.listed_files(entry)))
            return
        if parts[0] == "file" and len(parts) >= 4:
            entry = self.index.entry(parts[1], parts[2])
            relative = "/".join(parts[3:])
            download = (query.get("download") or ["0"])[0] == "1"
            self._file(entry, relative, download=download)
            return
        raise NotFound(f"unknown route: {parsed.path}")

    def _file(self, entry, relative, *, download):
        path = self.index.resolve_file(entry, relative)
        size = path.stat().st_size
        media_type = next((item.get("media_type") for item in self.index.listed_files(entry)
                           if item["path"] == relative and item.get("media_type")),
                          "application/octet-stream")
        preview = (not download and media_type in TEXT_TYPES and size <= MAX_PREVIEW_BYTES)
        body = path.read_bytes()
        if preview:
            self._send(200, body, "text/plain; charset=utf-8")
        else:
            filename = relative.rsplit("/", 1)[-1]
            self._send(200, body, media_type, extra={
                "Content-Disposition": f'attachment; filename="{filename}"'})

    def _html(self, status, text):
        self._send(status, text.encode("utf-8"), "text/html; charset=utf-8")

    def _send(self, status, body, content_type, *, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def make_server(root, host="127.0.0.1", port=0, *, handler=ArchiveHandler):
    index = ArchiveIndex(root)
    bound = type("BoundArchiveHandler", (handler,), {"index": index})
    return ThreadingHTTPServer((host, port), bound)
