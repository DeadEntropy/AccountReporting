"""Command line: `bkfeed <command> ...` (same as `python -m bkfeed <command> ...`).

Thin layer: parse arguments, call one function, print the result. Never prints a secret.
"""

from __future__ import annotations

import argparse
import sys

from bkfeed import config


def _describe_error(exc: Exception) -> str:
    try:
        from plaid.core.api_error import ApiError

        from bkfeed.fetch import plaid_error
    except ImportError:  # pragma: no cover
        ApiError = ()  # noqa: N806
    if ApiError and isinstance(exc, ApiError):
        err = plaid_error(exc)
        return (f"Plaid {err.get('error_type')}/{err.get('error_code')}: {err.get('error_message')} "
                f"(request {err.get('request_id')})")
    return f"{type(exc).__name__}: {exc}"


def _cmd_fetch(settings: config.Settings, labels: list[str]) -> int:
    from bkfeed import fetch

    if not labels and not settings.enabled_labels():
        print("No enabled connection in bkconfig.ini.", file=sys.stderr)
        return 2
    print(f"bkfeed fetch ({settings.environment}) -> {settings.plaid_path}")
    failed = 0
    for label, result in fetch.fetch_many(settings, labels):
        if isinstance(result, Exception):
            failed += 1
            print(f"  FAILED {label}: {_describe_error(result)}", file=sys.stderr)
            continue
        kind = "full sync" if result.first_sync else "incremental"
        print(
            f"  ok {label} ({kind}): +{result.added} ~{result.modified} -{result.removed}, "
            f"{result.accounts} accounts, status {result.update_status} -> {result.folder.name}"
        )
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bkfeed", description="Pull bank transactions from Plaid into raw files.")
    parser.add_argument(
        "--config", help=f"settings file (default: {config.DEFAULT_CONFIG}, relative to the working directory)"
    )
    parser.add_argument("--env", choices=config.ENVIRONMENTS, help="override [bkfeed] environment from the settings file")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p_fetch = sub.add_parser("fetch", help="pull new transactions and store the raw responses")
    p_fetch.add_argument("labels", nargs="*", help="connections to fetch (default: every enabled connection)")
    return parser


# Linking is deliberately not a command (see bkfeed/DESIGN.md, "Linking"): each link uses a Plaid Trial slot that is
# never freed, so it is done by hand from a notebook with bkfeed.link. These names get an explanation, not argparse's
# generic "invalid choice".
LINK_COMMANDS = ("link", "resume-link")
LINK_REFUSED = (
    "bkfeed: '{command}' is not a command, on purpose. Linking a bank uses one of the Plaid Trial's connection "
    "slots, and removing a connection never frees it, so it can't be started from the command line or a scheduled "
    "job.\nLink from the notebook instead, with bkfeed.link: start_link() gives the sign-in URL, then complete_link() "
    "saves the token (call it again to resume an interrupted link). See bkfeed/DESIGN.md, \"Linking\"."
)


def _requested_command(argv: list[str] | None) -> str | None:
    """The command word, read the way the real parser would (skipping --config/--env and their values)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    pre.add_argument("--env")
    pre.add_argument("command", nargs="?")
    pre.add_argument("rest", nargs=argparse.REMAINDER)
    known, _ = pre.parse_known_args(argv)
    return known.command


def main(argv: list[str] | None = None) -> int:
    command = _requested_command(argv)
    if command in LINK_COMMANDS:
        print(LINK_REFUSED.format(command=command), file=sys.stderr)
        return 2
    args = build_parser().parse_args(argv)
    try:
        settings = config.load(args.config, args.env)
    except config.ConfigError as exc:
        print(f"bkfeed: {exc}", file=sys.stderr)
        return 2

    if args.command == "fetch":
        try:
            return _cmd_fetch(settings, args.labels)
        except Exception as exc:  # noqa: BLE001 -- lock or setup failure: report cleanly, no traceback with locals
            print(f"bkfeed: {_describe_error(exc)}", file=sys.stderr)
            return 1
    return 2  # pragma: no cover -- argparse rejects unknown commands


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
