"""Command line: `bkfeed <command> ...` (same as `python -m bkfeed <command> ...`).

Thin layer: parse arguments, call one function, print the result. Never prints a secret.

Needs the `[feed]` extra (plaid-python): bkfeed always runs where it is installed (the pipeline image, the notebooks'
venv); only the dashboard image goes without it, and it never runs bkfeed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shlex
import signal
import sys
import time

from bkfeed import config
from bkfeed.plaid_utils import describe_error


def _print_fetches(results) -> int:
    """One line per connection (failures on stderr); 1 if any failed."""
    from bkfeed import refresh

    failed = 0
    for label, result in results:
        failed += isinstance(result, Exception)
        print(f"  {refresh.describe(label, result)}", file=sys.stderr if isinstance(result, Exception) else sys.stdout)
    return 1 if failed else 0


def _cmd_fetch(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import fetch

    labels = args.labels

    if not labels and not settings.enabled_labels():
        print("No enabled connection in bkconfig.ini.", file=sys.stderr)
        return 2
    print(f"bkfeed fetch ({settings.environment}) -> {settings.plaid_path}")
    return _print_fetches(fetch.fetch_many(settings, labels))


def _cmd_refresh(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import refresh

    if not settings.enabled_labels():
        print("No enabled connection in bkconfig.ini.", file=sys.stderr)
        return 2
    print(f"bkfeed refresh ({settings.environment}) -> {settings.plaid_path}"
          + ("" if settings.build else " (build off: [bkfeed] build)"))
    result = refresh.refresh(settings)
    status = _print_fetches(result.fetches)
    if result.build is not None:
        status = max(status, _print_build(result.build))
    return status


def _print_build(result) -> int:
    """The build's one line (a failure, also of the prices only, on stderr); 1 if anything failed."""
    from bkfeed import build

    failed = isinstance(result, Exception) or result.prices_failed
    print(f"  {build.describe(result)}", file=sys.stderr if failed else sys.stdout)
    return 1 if failed else 0


def _cmd_build(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import build

    print(f"bkfeed build ({settings.environment}) -> {settings.data_path}")
    try:
        result = build.build(settings)
    except Exception as exc:  # noqa: BLE001 -- one clean line, like the refresh
        result = exc
    return _print_build(result)


def _exit_on_sigterm(signum, frame) -> None:
    # `docker stop` sends SIGTERM to PID 1, which ignores it unless a handler is set. SystemExit unwinds normally:
    # a fetch folder still being written is removed (write_fetch_to_disk), the lock is released.
    raise SystemExit(0)


def _cmd_serve(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import scheduler

    setup_logging(timestamps=True)
    # `docker stop` sends SIGTERM to the container's main process (this one). Without a handler, PID 1 ignores it:
    # Docker would wait 10 s and then kill it, maybe while a fetch folder is being written. With it, serve exits at
    # once and cleanly (the unfinished folder is removed, the lock released).
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    try:
        scheduler.serve(lambda: config.load(args.config, args.env))  # read again every few minutes
    except config.ConfigError as exc:
        print(f"bkfeed: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0
    return 0  # pragma: no cover -- serve() never returns


def _command_prefix(args: argparse.Namespace) -> str:
    """'bkfeed' plus the --config / --env given, so a suggested follow-up command runs in the same context."""
    parts = ["bkfeed"]
    if args.config:
        parts.append(shlex.quote(f"--config={args.config}"))  # '=' keeps a path starting with '-' a value
    if args.env:
        parts.append(f"--env {args.env}")
    return " ".join(parts)


def _short_time(value: str | None, now: dt.datetime) -> str:
    """'2026-12-15 20:39 UTC (5 h ago)' from an ISO time; '-' when missing."""
    from bkfeed.status import parse_time

    when = parse_time(value)
    if when is None:
        return "-"
    age = now - when
    ago = f"{age.days} d" if age.days >= 1 else f"{int(age.total_seconds() // 3600)} h"
    return f"{when.astimezone(dt.timezone.utc):%Y-%m-%d %H:%M} UTC ({ago} ago)"


def _cmd_status(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import status

    now = dt.datetime.now(dt.timezone.utc)
    results = status.status(settings, now, command_prefix)
    if args.json:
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


def _cmd_reauth(settings: config.Settings, args: argparse.Namespace, command_prefix: str) -> int:
    from bkfeed import reauth

    env, label = settings.environment, args.label
    session = reauth.start_reauth(settings.secrets_path, env, label)
    print(f"bkfeed reauth {env}/{label}: same connection, same token, no new slot.")
    print(f"Open this in a desktop browser within {session.expires_in_s // 60} min and sign in at the bank "
          "(don't share the link):")
    print(f"  {session.url}")
    print("Waiting for the sign-in (Ctrl+C to stop: nothing changes)...")
    try:
        result = reauth.complete_reauth(settings.secrets_path, env, label, session)
    except KeyboardInterrupt:
        print("Stopped: nothing changed. Run reauth again for a fresh link.", file=sys.stderr)
        return 1
    consent = f"; consent now expires {result.consent_expires[:10]}" if result.consent_expires else ""
    if result.error_code:
        print(f"Signed in (link_session_id {result.link_session_id}), but Plaid still reports {result.error_code}"
              f"{consent}. Check again in a few minutes with a fetch.", file=sys.stderr)
        return 1
    print(f"Repaired: {label} reports no error{consent}. The next fetch catches up "
          f"(now: {command_prefix} fetch {label}).")
    return 0


COMMANDS = {"fetch": _cmd_fetch, "refresh": _cmd_refresh, "build": _cmd_build, "serve": _cmd_serve,
            "status": _cmd_status, "reauth": _cmd_reauth}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bkfeed", description="Pull bank transactions from Plaid into raw files.")
    parser.add_argument(
        "--config", help=f"settings file (default: {config.DEFAULT_CONFIG}, relative to the working directory)"
    )
    parser.add_argument("--env", choices=config.ENVIRONMENTS, help="override [bkfeed] environment from the settings file")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p_fetch = sub.add_parser("fetch", help="pull new transactions and store the raw responses")
    p_fetch.add_argument("labels", nargs="*", help="connections to fetch (default: every enabled connection)")

    sub.add_parser("refresh", help="bring the data up to date now: fetch every enabled connection, then build if "
                                   "[bkfeed] build = true")
    sub.add_parser("build", help="rebuild data_manager.csv from the statements and the raw Plaid files (no fetch)")
    sub.add_parser(
        "serve", help="refresh at the times in [schedule], forever (the container's main command)"
    )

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


def setup_logging(timestamps: bool = False) -> None:
    """Where bkfeed's diagnostics go (progress, retries, warnings from the library modules): stderr, from INFO; and
    bkanalysis' (the build), from WARNING. Command results are printed to stdout by the commands themselves.
    `timestamps` (serve, whose output is the container's log): each line starts with the UTC time and the level.
    Idempotent; a second call switches format."""
    if timestamps:
        formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        formatter.converter = time.gmtime
    else:
        formatter = logging.Formatter("  %(message)s")
    for name, level in (("bkfeed", logging.INFO), ("bkanalysis", logging.WARNING)):
        logger = logging.getLogger(name)
        handler = next((h for h in logger.handlers if getattr(h, "_bkfeed", False)), None)
        if handler is None:
            handler = logging.StreamHandler(sys.stderr)
            handler._bkfeed = True
            logger.addHandler(handler)
        handler.setFormatter(formatter)
        logger.setLevel(level)


def main(argv: list[str] | None = None) -> int:
    setup_logging()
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

    handler = COMMANDS[args.command]
    try:
        return handler(settings, args, _command_prefix(args))
    except Exception as exc:  # noqa: BLE001 -- lock, setup or file errors: one clean line, no traceback with locals
        print(f"bkfeed: {describe_error(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
