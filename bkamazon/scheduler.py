"""`bkamazon serve`: pull every account at the times in `[schedule]`, forever (the container's main command).

An account is due when it has no attempt since the most recent scheduled time, from its `pull_log.jsonl`: a run missed
while the server was off is caught up once at start-up. An attempt that failed counts too, so an expired session isn't
tried again before the next scheduled time. One account's failure doesn't stop the others.
"""

from __future__ import annotations

import datetime as dt
import logging
import time as clock
from typing import Callable

from bkamazon import pull, store
from bkamazon.client import SignInNeededError
from bkamazon.config import ConfigError, Settings

MAX_SLEEP_S = 300

log = logging.getLogger(__name__)


def describe(account: str, result: pull.PullResult | Exception) -> str:
    """One line for one pull: counts only."""
    if isinstance(result, SignInNeededError):
        return f"FAILED {account}: sign in again ({result}): bkamazon login {account}"
    if isinstance(result, Exception):
        return f"FAILED {account}: {type(result).__name__}: {result}"
    line = f"ok {account}: {result.payments} payments, {result.new_payments} new; {result.orders_read} orders read"
    return line + (f", {result.orders_failed} not readable" if result.orders_failed else "")


def last_attempt(settings: Settings, account: str, now: dt.datetime) -> dt.datetime | None:
    times = [e["time"] for e in store.read_log(settings.data_path / account) if e["time"] <= now]
    return max(times, default=None)


def run_due(settings: Settings, now: dt.datetime, attempted: dict[str, dt.datetime],
            pull_one: Callable = pull.pull) -> None:
    """Pull the accounts that are due. `attempted` is this process's own memory of the attempts, for when the log can't
    be written: without it such an account would be pulled again at every check."""
    since = settings.schedule.latest(now)
    for account in settings.accounts:
        try:
            logged = last_attempt(settings, account, now)
        except OSError as exc:  # tried again at the next check; the other accounts go on
            log.error("%s", describe(account, exc))
            continue
        last = max(filter(None, (logged, attempted.get(account))), default=None)
        if last is not None and last >= since:
            continue
        attempted[account] = now
        try:
            result = pull_one(settings, account, now=now)
        except Exception as exc:  # noqa: BLE001 -- reported; the other accounts go on
            result = exc
        (log.error if isinstance(result, Exception) else log.info)("%s", describe(account, result))


def serve(load_settings: Callable[[], Settings], *, sleep: Callable[[float], None] = clock.sleep,
          now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc)) -> None:
    settings = load_settings()
    log.info("bkamazon serve: %s at %s", ", ".join(settings.accounts), settings.schedule.describe())
    attempted: dict[str, dt.datetime] = {}
    while True:
        try:
            settings = load_settings()  # an edit applies without a restart
            run_due(settings, now(), attempted)
        except (ConfigError, OSError) as exc:  # e.g. the share is unreachable
            log.error("Nothing pulled: %s", exc)
        left = (settings.schedule.next(now()) - now()).total_seconds()
        sleep(max(1, min(left, MAX_SLEEP_S)))
