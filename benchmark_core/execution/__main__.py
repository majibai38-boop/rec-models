"""python -m benchmark_core.execution --help"""
import argparse
import json
import sys
from pathlib import Path

from benchmark_core.execution.remote import fetch, preflight, run_steps, validate_settings
from benchmark_core.inventory.config import ConfigError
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
        description="Remote execution over SSH: run step argv on the execution host and fetch attempts")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ssh-host", required=True)
    common.add_argument("--work-root", required=True)
    common.add_argument("--remote-python", default="python3")
    common.add_argument("--ssh-command", default=None)
    common.add_argument("--scp-command", default=None)
    common.add_argument("--container-name", default=None, help="Run steps inside this docker container")
    common.add_argument("--container-work-root", default=None, help="Container path mounted at --work-root")
    common.add_argument("--container-python", default="python3")
    sub.add_parser("preflight", parents=[common], help="Check the execution host and work root")
    run_cmd = sub.add_parser("run", parents=[common], help="Run steps on the execution host")
    run_cmd.add_argument("--run-id", required=True)
    run_cmd.add_argument("--attempt-id", required=True)
    run_cmd.add_argument("--steps", default=None, help="JSON array of {name, command, cwd?, timeout_seconds?}")
    run_cmd.add_argument("--steps-file", default=None)
    run_cmd.add_argument("--timeout", type=int, default=3600)
    fetch_cmd = sub.add_parser("fetch", parents=[common], help="Copy a remote attempt into local staging")
    fetch_cmd.add_argument("--run-id", required=True)
    fetch_cmd.add_argument("--attempt-id", required=True)
    fetch_cmd.add_argument("--root", required=True, help="Local archive root receiving the staging copy")
    fetch_cmd.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)
    try:
        if bool(args.container_name) != bool(args.container_work_root):
            raise ConfigError("--container-name and --container-work-root must be provided together")
        container = None
        if args.container_name:
            container = {"name": args.container_name, "work_root": args.container_work_root,
                         "python": args.container_python}
        settings = validate_settings(host=args.ssh_host, work_root=args.work_root,
                                     python=args.remote_python, container=container,
                                     ssh_command=_command(args.ssh_command) or ("ssh",),
                                     scp_command=_command(args.scp_command) or ("scp",))
        if args.command == "preflight":
            result, code = preflight(settings), EXIT_OK
        elif args.command == "run":
            result = run_steps(settings, args.run_id, args.attempt_id, _steps(args), timeout=args.timeout)
            code = EXIT_OK if result.get("status") == "passed" else EXIT_BLOCKED
        else:
            result, code = fetch(settings, args.run_id, args.attempt_id, args.root,
                                 timeout=args.timeout), EXIT_OK
    except (ConfigError, OSError, ValueError) as exc:
        result, code = {"status": "error", "error": str(exc)}, EXIT_USAGE
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
