"""Command line: `bkamazon pull [account...] | status | serve | login <account>`. Prints counts, never an item."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import signal
import sys
import time

from bkamazon import config, pull, scheduler, store


def _cmd_pull(settings: config.Settings, args) -> int:
    failed = False
    for account in args.accounts or settings.accounts:
        try:
            result = pull.pull(settings, account)
        except Exception as exc:  # noqa: BLE001 -- one line per account
            result = exc
        bad = isinstance(result, Exception)
        failed |= bad
        print(f"  {scheduler.describe(account, result)}", file=sys.stderr if bad else sys.stdout)
    return int(failed)


def _cmd_status(settings: config.Settings, args) -> int:
    """Healthy: the last attempt worked, and is no older than the scheduled time before the latest one."""
    now = dt.datetime.now(dt.timezone.utc)
    healthy = True
    for account in settings.accounts:
        entries = store.read_log(settings.data_path / account)
        good = [e["time"] for e in entries if e.get("ok")]
        last_good = f"last complete pull {max(good):%Y-%m-%d %H:%M} UTC" if good else "never pulled"
        if entries and entries[-1].get("sign_in"):
            state = "needs sign-in"
        elif entries and not entries[-1].get("ok"):
            state = f"failing ({entries[-1].get('error')})"
        elif not good or max(good) < settings.schedule.previous(now):
            state = "stale"
        else:
            state = "ok"
        healthy &= state == "ok"
        print(f"  {account}: {state}; {last_good}")
    return 0 if healthy else 1


def _cmd_login(settings: config.Settings, args) -> int:
    from bkamazon import login

    login.login(settings.sessions_path / args.account)
    print(f"Signed in; the session of {args.account} is saved. Check it: bkamazon pull {args.account}")
    return 0


def _exit(signum, frame) -> None:
    raise SystemExit(0)  # `docker stop`: PID 1 ignores SIGTERM without a handler


def _cmd_serve(settings: config.Settings, args) -> int:
    signal.signal(signal.SIGTERM, _exit)
    scheduler.serve(lambda: config.load(args.config))
    return 0  # pragma: no cover


COMMANDS = {"pull": _cmd_pull, "status": _cmd_status, "serve": _cmd_serve, "login": _cmd_login}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bkamazon", description="Pull the purchase history of Amazon accounts into files.")
    parser.add_argument("--config", help=f"settings file (default: {config.DEFAULT_CONFIG})")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pull", help="pull now").add_argument("accounts", nargs="*", help="default: every account")
    sub.add_parser("status", help="health of each account, from its log; exit 1 if any needs attention")
    sub.add_parser("serve", help="pull at the times in [schedule], forever")
    sub.add_parser("login", help="sign in to Amazon in a browser (login image)").add_argument("account")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)sZ %(levelname)s %(message)s", stream=sys.stderr)
    logging.Formatter.converter = time.gmtime
    logging.getLogger("bkamazon").setLevel(logging.INFO)
    try:
        settings = config.load(args.config)
        named = args.accounts if args.command == "pull" else [args.account] if args.command == "login" else []
        unknown = sorted(set(named) - set(settings.accounts))
        if unknown:
            raise config.ConfigError(f"not in [bkamazon] accounts: {', '.join(unknown)}")
    except config.ConfigError as exc:
        print(f"bkamazon: {exc}", file=sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](settings, args)
    except KeyboardInterrupt:
        return 1
    except Exception as exc:  # noqa: BLE001 -- one clean line
        print(f"bkamazon: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
