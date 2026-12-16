"""Command line: `bkfeed <command> ...` (same as `python -m bkfeed <command> ...`).

Thin layer: parse arguments, call one function, print the result. Never prints a secret.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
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


def _command_prefix(args: argparse.Namespace) -> str:
    """'bkfeed' plus the --config / --env given, so a suggested follow-up command runs in the same context."""
    parts = ["bkfeed"]
    if args.config:
        parts.append(f"--config {shlex.quote(args.config)}")
    if args.env:
        parts.append(f"--env {args.env}")
    return " ".join(parts)


def _short_time(value: str | None, now: dt.datetime) -> str:
    """'2026-12-15 20:39 UTC (5 h ago)' from an ISO time; '-' when missing."""
    if not value:
        return "-"
    when = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    age = now - when
    ago = f"{age.days} d" if age.days >= 1 else f"{int(age.total_seconds() // 3600)} h"
    return f"{when.astimezone(dt.timezone.utc):%Y-%m-%d %H:%M} UTC ({ago} ago)"


def _cmd_status(settings: config.Settings, as_json: bool, command: str) -> int:
    from bkfeed import status

    now = dt.datetime.now(dt.timezone.utc)
    results = status.status(settings, now, command)
    if as_json:
        print(json.dumps([r.to_dict() for r in results], indent=1))
    else:
        print(f"bkfeed status ({settings.environment}), from the files in {settings.plaid_path} (no Plaid call)")
        if not results:
            print("  No connection in bkconfig.ini.")
        width = max((len(r.label) for r in results), default=0)
        for r in results:
            print(f"  {r.label:<{width}}  {r.state}" + (f": {r.detail}" if r.detail else ""))
            if r.state != status.DISABLED:
                consent = r.consent_expires[:10] if r.consent_expires else "no expiry reported"
                print(f"  {'':<{width}}  last fetch {_short_time(r.last_success, now)}; "
                      f"bank data {_short_time(r.bank_data_updated, now)}; consent {consent}")
    return 0 if all(r.state in status.HEALTHY for r in results) else 1


def _cmd_reauth(settings: config.Settings, label: str, command: str) -> int:
    from bkfeed import reauth

    env = settings.environment
    session = reauth.start_reauth(settings.secrets_path, env, label)
    print(f"bkfeed reauth {env}/{label}: same connection, same token, no new slot.")
    print(f"Open this in a desktop browser within {session.expires_in_s // 60} min and sign in at the bank "
          "(don't share the link):")
    print(f"  {session.url}")
    print("Waiting for the sign-in (Ctrl+C to stop: nothing changes)...")
    try:
        result = reauth.complete_reauth(settings.secrets_path, env, label, session,
                                        log=lambda msg: print(f"  {msg}"))
    except KeyboardInterrupt:
        print("Stopped: nothing changed. Run reauth again for a fresh link.", file=sys.stderr)
        return 1
    consent = f"; consent now expires {result.consent_expires[:10]}" if result.consent_expires else ""
    if result.error_code:
        print(f"Signed in (link_session_id {result.link_session_id}), but Plaid still reports {result.error_code}"
              f"{consent}. Check again in a few minutes with a fetch.", file=sys.stderr)
        return 1
    print(f"Repaired: {label} reports no error{consent}. The next fetch catches up "
          f"(now: {command} fetch {label}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bkfeed", description="Pull bank transactions from Plaid into raw files.")
    parser.add_argument(
        "--config", help=f"settings file (default: {config.DEFAULT_CONFIG}, relative to the working directory)"
    )
    parser.add_argument("--env", choices=config.ENVIRONMENTS, help="override [bkfeed] environment from the settings file")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p_fetch = sub.add_parser("fetch", help="pull new transactions and store the raw responses")
    p_fetch.add_argument("labels", nargs="*", help="connections to fetch (default: every enabled connection)")

    p_status = sub.add_parser(
        "status", help="health of each connection, from the stored files (no Plaid call); exit 1 if any needs attention"
    )
    p_status.add_argument("--json", action="store_true", help="machine-readable output")

    p_reauth = sub.add_parser(
        "reauth", help="sign in again at the bank for an existing connection (update mode: same token, no new slot)"
    )
    p_reauth.add_argument("label", help="the connection to repair")
    return parser


# Linking is deliberately not a command (see bkfeed/DESIGN.md, "Linking"): each link uses a Plaid Trial slot that is
# never freed, so it is done by hand from a notebook with bkfeed.link. These names get an explanation, not argparse's
# generic "invalid choice".
LINK_COMMANDS = ("link", "resume-link")
LINK_REFUSED = (
    "bkfeed: '{command}' is not a command, on purpose. Linking a bank uses one of the Plaid Trial's connection "
    "slots, and removing a connection never frees it, so it can't be started from the command line or a scheduled "
    "job."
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
    if args.command == "status":
        return _cmd_status(settings, args.json, _command_prefix(args))
    if args.command == "reauth":
        try:
            return _cmd_reauth(settings, args.label, _command_prefix(args))
        except Exception as exc:  # noqa: BLE001 -- report cleanly, no traceback with locals
            print(f"bkfeed: {_describe_error(exc)}", file=sys.stderr)
            return 1
    return 2  # pragma: no cover -- argparse rejects unknown commands


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
