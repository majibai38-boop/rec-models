"""python -m benchmark_web --root <archive_root> [--host 127.0.0.1] [--port 8765]"""
import argparse
import json
import sys

from benchmark_web.app import make_server
from benchmark_web.index import ArchiveIndex
from benchmark_web.views import render_json


def _summary(entry):
    return {key: entry[key] for key in ("run_id", "attempt_id", "status", "published_at", "files",
                                        "total_bytes", "target", "recipe", "backend", "benchmark")}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only Web view over published benchmark archives; never writes")
    parser.add_argument("--root", required=True, help="Archive root containing runs/")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--list", action="store_true", help="Print the index as JSON and exit")
    args = parser.parse_args(argv)
    index = ArchiveIndex(args.root)
    if args.list:
        entries = [_summary(entry) for entry in index.attempts()]
        sys.stdout.write(render_json({"root": str(index.root), "attempts": entries}))
        return 0
    server = make_server(args.root, args.host, args.port)
    host, port = server.server_address[:2]
    print(json.dumps({"serving": f"http://{host}:{port}/", "root": str(index.root)}, ensure_ascii=False),
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
