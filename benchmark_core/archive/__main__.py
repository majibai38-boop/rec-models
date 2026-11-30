"""python -m benchmark_core.archive --help"""
import argparse
import json
import sys

from benchmark_core.archive.layout import create_staging
from benchmark_core.archive.publish import publish, verify
from benchmark_core.archive.remote import default_settings, preflight, publish_ssh
from benchmark_core.inventory.config import ConfigError
from benchmark_core.workflow.state import EXIT_BLOCKED, EXIT_OK, EXIT_USAGE


def _command(value, where):
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise ConfigError(f"{where}: expected a JSON array, e.g. [\"ssh\",\"-o\",\"BatchMode=yes\"]") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ConfigError(f"{where}: expected a JSON array of strings")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage, verify and publish one benchmark attempt; never runs models")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("new", help="Create a new staging attempt directory")
    create.add_argument("--root", required=True, help="Archive root (contains staging/ and runs/)")
    create.add_argument("--run-id", required=True)
    create.add_argument("--attempt-id", default=None)
    publish_cmd = sub.add_parser("publish", help="Verify a staged attempt and publish it")
    publish_cmd.add_argument("--root", required=True)
    publish_cmd.add_argument("--run-id", required=True)
    publish_cmd.add_argument("--attempt-id", required=True)
    publish_cmd.add_argument("--transport", choices=["local", "ssh"], default="local")
    publish_cmd.add_argument("--ssh-host", default=None, help="Existing SSH config alias")
    publish_cmd.add_argument("--remote-root", default=None,
                             help="Absolute POSIX archive root on the remote host")
    publish_cmd.add_argument("--remote-python", default="python3")
    publish_cmd.add_argument("--ssh-command", default=None, help="JSON array, default [\"ssh\"]")
    publish_cmd.add_argument("--scp-command", default=None, help="JSON array, default [\"scp\"]")
    verify_cmd = sub.add_parser("verify", help="Recompute the published attempt's file list and hashes")
    verify_cmd.add_argument("path")
    preflight_cmd = sub.add_parser("preflight", help="Check the remote host and archive root")
    preflight_cmd.add_argument("--ssh-host", required=True)
    preflight_cmd.add_argument("--remote-root", required=True)
    preflight_cmd.add_argument("--run-id", default=None)
    preflight_cmd.add_argument("--remote-python", default="python3")
    preflight_cmd.add_argument("--ssh-command", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "new":
            directory, attempt_id = create_staging(args.root, args.run_id, args.attempt_id)
            result = {"status": "created", "attempt_id": attempt_id, "path": str(directory)}
            code = EXIT_OK
        elif args.command == "publish":
            if args.transport == "ssh":
                if not args.ssh_host or not args.remote_root:
                    raise ConfigError("transport=ssh requires --ssh-host and --remote-root")
                settings = default_settings(args.ssh_host, args.remote_root, python=args.remote_python,
                                            ssh_command=_command(args.ssh_command, "--ssh-command") or ("ssh",),
                                            scp_command=_command(args.scp_command, "--scp-command") or ("scp",))
                result = publish_ssh(args.root, args.run_id, args.attempt_id, settings)
            else:
                result = publish(args.root, args.run_id, args.attempt_id)
            code = EXIT_OK
        elif args.command == "verify":
            result = verify(args.path)
            code = EXIT_OK if result["ok"] else EXIT_BLOCKED
        else:
            settings = default_settings(args.ssh_host, args.remote_root, python=args.remote_python,
                                        ssh_command=_command(args.ssh_command, "--ssh-command") or ("ssh",))
            result = preflight(settings, run_id=args.run_id)
            code = EXIT_OK
    except (ConfigError, OSError, ValueError) as exc:
        result, code = {"status": "error", "error": str(exc)}, EXIT_USAGE
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
