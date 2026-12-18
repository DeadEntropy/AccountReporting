"""`bkfeed serve`: run the refresh at the times in `[schedule]`, forever (the pipeline container's main command).

A run always fetches **every** enabled connection. The only decision is **whether a run is due**, and it needs no
state of its own: it comes from what fetches already leave behind, the fetch log (every attempt, failures included)
and the raw folders (every success, also if the log couldn't be written).

- A run is **due** when some enabled connection has no attempt since the most recent scheduled time (schedule.py;
  local to `[schedule] timezone`, never the container's clock). That covers each scheduled time, and a run missed
  while the server was off: caught up once at start-up, not once per missed run.
- A connection whose fetch **failed** was attempted, so a failure doesn't trigger another run before the next
  scheduled time: a `needs sign-in` would just fail again, a temporary error is covered by the next run, and `status`
  reports both.
- A run that **could not start** (another fetch holds the lock, or the Plaid client can't be built, e.g. production's
  secret is left out on purpose) logs no attempt, so it stays due: it is retried after `[schedule] retry_after`.
- To fetch at any other time: `bkfeed fetch [label...]` or `bkfeed refresh`.

`bkconfig.ini` is read again every few minutes (MAX_SLEEP_S), so `enabled = false` pauses a connection and a new
`[schedule]` takes effect without restarting `serve` and without waiting for the old wake time. While the settings
file can't be read, nothing is fetched (not with the old settings).

The decisions (is a run due, when to wake) are separate from the loop, so they can be tested without sleeping.
Diagnostics go through logging (cli.setup_logging adds timestamps for `serve`).
"""

from __future__ import annotations

import datetime as dt
import logging
import time as clock
from typing import Callable

from bkfeed import build, fetch_log, raw_files_handler, refresh
from bkfeed.config import ConfigError, Settings
from bkfeed.plaid_utils import describe_error

MAX_SLEEP_S = 300  # sleep in short steps: settings edits apply within minutes; a clock change can't make serve oversleep
FOLDER_FORMAT = "%Y%m%dT%H%M%SZ"  # raw folder names (file_utils.utc_stamp)

log = logging.getLogger(__name__)


def _folder_time(name: str) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(name, FOLDER_FORMAT).replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def last_attempts(settings: Settings, now: dt.datetime) -> dict[str, dt.datetime | None]:
    """Per enabled connection, when a fetch was last attempted: the newest of its fetch log entries and of its raw
    folders (None if neither exists). Times after `now` are ignored: they can't be real attempts (a clock that moved
    back, or an edited log on the share), and trusting them would hold the runs back for good. A fetch log that can't
    be read is skipped with a warning: the raw folders still show every success."""
    from bkfeed.status import parse_time

    latest: dict[str, dt.datetime | None] = {label: None for label in settings.enabled_labels()}

    def seen(label, when) -> None:
        if label not in latest or when is None:
            return
        if when > now:
            log.warning("Ignoring an attempt of %s dated in the future (%s).", label, when.isoformat())
            return
        if latest[label] is None or when > latest[label]:
            latest[label] = when

    try:
        entries = fetch_log.read(settings.plaid_path, settings.environment)
    except OSError as exc:
        entries = []
        log.warning("Can't read the fetch log (%s): deciding from the raw folders only; failed attempts don't count.",
                    describe_error(exc))
    for entry in entries:
        seen(entry.get("label"), parse_time(entry.get("time")))
    for label in latest:
        conn_dir = raw_files_handler.connection_dir(settings.plaid_path, settings.environment, label)
        try:
            fetches = raw_files_handler.list_fetches(conn_dir)
        except OSError:  # can't list: the fetch will fail and log it; nothing to learn here
            continue
        if fetches:
            seen(label, _folder_time(fetches[-1].name))
    return latest


def run_is_due(settings: Settings, now: dt.datetime) -> bool:
    """Whether some enabled connection has no attempt since the most recent scheduled time."""
    since = settings.schedule.latest(now)
    return any(when is None or when < since for when in last_attempts(settings, now).values())


def refresh_if_due(settings: Settings, now: dt.datetime) -> dt.datetime:
    """Run the refresh (every enabled connection) if a run is due, log the outcome, and return when to check again:
    the next scheduled time, or sooner to retry a run that could not start."""
    schedule = settings.schedule
    if not settings.enabled_labels() or not run_is_due(settings, now):
        return schedule.next(now)
    log.info("Refresh (%s): %s", settings.environment, ", ".join(settings.enabled_labels()))
    try:
        result = refresh.refresh(settings)
    except Exception as exc:  # noqa: BLE001 -- nothing was attempted: stays due, retried soon
        retry = now + schedule.retry_after
        log.error("Refresh not started: %s. Retrying at %s.", describe_error(exc), _local(retry, settings))
        return min(schedule.next(now), retry)
    for label, outcome in result.fetches:
        (log.error if isinstance(outcome, Exception) else log.info)("%s", refresh.describe(label, outcome))
    if result.build is not None:  # a failed build isn't retried before the next scheduled run: inputs don't change
        (log.error if result.build_failed else log.info)("%s", build.describe(result.build))
    return schedule.next(now)


def _local(when: dt.datetime, settings: Settings) -> str:
    return f"{when.astimezone(settings.schedule.tz):%a %Y-%m-%d %H:%M %Z}"


def _describe_settings(settings: Settings) -> str:
    return (f"{settings.environment}; refresh at {settings.schedule.describe()}; connections: "
            f"{', '.join(settings.enabled_labels()) or 'none enabled'}; raw files in {settings.plaid_path}; "
            + (f"build on -> {settings.data_path}" if settings.build else "build off"))


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def serve(load_settings: Callable[[], Settings], *, now: Callable[[], dt.datetime] = _utc_now,
          sleep: Callable[[float], None] = clock.sleep) -> None:
    """Refresh when due, wait for the next check; forever.

    `load_settings` reads bkconfig.ini: at start (a ConfigError, e.g. a bad schedule, is raised) and again after every
    step of at most MAX_SLEEP_S, so an edit applies within minutes, not at the old wake time: changed settings trigger
    a check at once (a new schedule then gives the new wake time; a disabled connection is no longer fetched). A file
    that can't be read fetches nothing until it can. A failure inside a check is logged and the loop goes on."""
    settings = load_settings()
    log.info("bkfeed serve: %s", _describe_settings(settings))
    wake = now()  # first check at once (catches up a missed run)
    logged_wake = settings_error = None
    while True:
        current = now()
        try:
            new_settings = load_settings()
        except ConfigError as exc:  # don't fetch with settings the operator has since changed
            wake = max(wake, current + settings.schedule.retry_after)
            if str(exc) != settings_error:
                settings_error = str(exc)
                log.error("Settings can't be read, nothing fetched until they can: %s", exc)
            _sleep_step(wake, now, sleep)
            continue
        if settings_error is not None:
            settings_error = None
            log.info("Settings readable again.")
        if new_settings != settings:
            settings = new_settings
            log.info("Settings changed: %s", _describe_settings(settings))
            wake = current  # check now with the new settings
        if current >= wake:
            try:
                wake = refresh_if_due(settings, current)
            except Exception as exc:  # noqa: BLE001 -- e.g. the share is unreachable: never let the scheduler die
                wake = current + settings.schedule.retry_after
                log.error("Check failed: %s", describe_error(exc))
        if wake != logged_wake:
            logged_wake = wake
            log.info("Next check %s", _local(wake, settings))
        _sleep_step(wake, now, sleep)


def _sleep_step(wake: dt.datetime, now: Callable[[], dt.datetime], sleep: Callable[[float], None]) -> None:
    """Sleep towards `wake`, at most MAX_SLEEP_S, so the loop re-reads the settings (and the clock) regularly."""
    left = (wake - now()).total_seconds()
    if left > 0:
        sleep(min(left, MAX_SLEEP_S))
