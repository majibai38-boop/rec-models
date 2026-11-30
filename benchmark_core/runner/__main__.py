"""python -m benchmark_core.runner --help"""
import argparse
import json
import sys
from pathlib import Path

from benchmark_core.inventory.config import ConfigError
from benchmark_core.runner.orchestrator import run
from benchmark_core.workflow.state import EXIT_BLOCKED, EXIT_OK, EXIT_USAGE


def _command(value):
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise ConfigError("command options expect JSON arrays of strings") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ConfigError("command options expect JSON arrays of strings")
    return parsed


def _steps(args):
    if args.steps_file and args.steps:
        raise ConfigError("use either --steps or --steps-file, not both")
    try:
        if args.steps_file:
            return json.loads(Path(args.steps_file).read_text(encoding="utf-8"))
        return json.loads(args.steps or "[]")
    except ValueError as exc:
        raise ConfigError(f"invalid steps JSON: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Resolve a workflow, run its steps on the execution host and publish the attempt")
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="Run one attempt and publish it to the configured archive")
    run_cmd.add_argument("--workflow", required=True)
    run_cmd.add_argument("--run-id", required=True)
    run_cmd.add_argument("--attempt-id", default=None)
    run_cmd.add_argument("--steps", default=None, help="JSON array of {name, command, cwd?, timeout_seconds?}")
    run_cmd.add_argument("--steps-file", default=None)
    run_cmd.add_argument("--timeout", type=int, default=3600)
    run_cmd.add_argument("--ssh-command", default=None, help="JSON array override, default [\"ssh\"]")
    run_cmd.add_argument("--scp-command", default=None, help="JSON array override, default [\"scp\"]")
    args = parser.parse_args(argv)
    try:
        result = run(args.workflow, _steps(args), args.run_id, args.attempt_id,
                     ssh_command=_command(args.ssh_command), scp_command=_command(args.scp_command),
                     timeout=args.timeout)
        code = EXIT_OK if result["status"] == "passed" else EXIT_BLOCKED
    except (ConfigError, OSError, ValueError) as exc:
        result, code = {"status": "error", "error": str(exc)}, EXIT_USAGE
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
