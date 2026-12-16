"""`bkfeed serve`: run the daily job at the configured time, forever (the pipeline container's main command).

When a connection is due needs no state of its own: it comes from what fetches already leave behind, the fetch log
(every attempt, failures included) and the raw folders (every success, also if the log couldn't be written).

- A connection is **due** when nothing was attempted for it since the most recent scheduled time (`[schedule] time`
  in `[schedule] timezone`, never the container's clock). That covers the daily run, a run missed while the server
  was off (caught up once at start-up, not once per missed day), and a manual `fetch` earlier that day (not repeated).
- A connection whose fetch **failed** was attempted, so it is not retried the same day: a `needs sign-in` would just
  fail again, a temporary error is covered by the next day's run, and `status` reports both.
- A run that **could not start** (another fetch holds the lock, or the Plaid client can't be built, e.g. production's
  secret is left out on purpose) logs no attempt, so it stays due: it is retried every RETRY_AFTER.

`bkconfig.ini` is read again every few minutes (MAX_SLEEP_S), so `enabled = false` pauses a connection and a new
`[schedule]` takes effect without restarting `serve` and without waiting for the old wake time. While the settings
file can't be read, nothing is fetched (not with the old settings).

The pure functions (times, what is due, when to wake) are separate from the loop, so they can be tested without
sleeping. Diagnostics go through logging (cli.setup_logging adds timestamps for `serve`).
"""

from __future__ import annotations

import datetime as dt
import logging
import time as clock
from dataclasses import dataclass
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bkfeed import daily, fetch_log, raw_files_handler
from bkfeed.config import ConfigError, Settings
from bkfeed.plaid_utils import describe_error

RETRY_AFTER = dt.timedelta(minutes=15)  # wait after a run that could not start before trying again
MAX_SLEEP_S = 300  # sleep in short steps, so a clock change or a suspended host can't make serve oversleep
FOLDER_FORMAT = "%Y%m%dT%H%M%SZ"  # raw folder names (file_utils.utc_stamp)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Schedule:
    at: dt.time  # local time of day
    tz: ZoneInfo

    @classmethod
    def from_settings(cls, settings: Settings) -> Schedule:
        """The `[schedule]` settings, checked (ConfigError), so serve fails at start rather than at run time."""
        try:
            hours, minutes = settings.schedule_time.split(":")
            at = dt.time(int(hours), int(minutes))
        except ValueError:
            raise ConfigError(f"[schedule] time must look like HH:MM (e.g. 05:00), got {settings.schedule_time!r}") from None
        try:
            tz = ZoneInfo(settings.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ConfigError(f"[schedule] timezone is not a known time zone: {settings.timezone!r}") from None
        return cls(at, tz)

    def _on(self, day: dt.date) -> dt.datetime:
        return dt.datetime.combine(day, self.at, tzinfo=self.tz)

    def latest(self, now: dt.datetime) -> dt.datetime:
        """The most recent scheduled moment at or before `now` (yesterday's if today's hasn't come yet)."""
        today = self._on(now.astimezone(self.tz).date())
        return today if today <= now else self._on(today.date() - dt.timedelta(days=1))

    def next(self, now: dt.datetime) -> dt.datetime:
        """The first scheduled moment strictly after `now`."""
        today = self._on(now.astimezone(self.tz).date())
        return today if today > now else self._on(today.date() + dt.timedelta(days=1))


def _folder_time(name: str) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(name, FOLDER_FORMAT).replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def last_attempts(settings: Settings, now: dt.datetime) -> dict[str, dt.datetime | None]:
    """Per enabled connection, when a fetch was last attempted: the newest of its fetch log entries and of its raw
    folders (None if neither exists). Times after `now` are ignored: they can't be real attempts (a clock that moved
    back, or an edited log on the share), and trusting them would hold the connection back for good. A fetch log that
    can't be read is skipped with a warning: the raw folders still show every success."""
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


def due_labels(settings: Settings, schedule: Schedule, now: dt.datetime) -> list[str]:
    """Enabled connections with no attempt since the most recent scheduled time, in configured order."""
    since = schedule.latest(now)
    return [label for label, when in last_attempts(settings, now).items() if when is None or when < since]


def check(settings: Settings, schedule: Schedule, now: dt.datetime) -> dt.datetime:
    """Run the daily job for the connections that are due, log the outcome, and return when to check again."""
    labels = due_labels(settings, schedule, now)
    if not labels:
        return schedule.next(now)
    log.info("Daily run (%s): %s", settings.environment, ", ".join(labels))
    try:
        result = daily.run_daily(settings, labels)
    except Exception as exc:  # noqa: BLE001 -- nothing was attempted: stays due, retried soon
        retry = now + RETRY_AFTER
        log.error("Run not started: %s. Retrying at %s.", describe_error(exc), _local(retry, schedule))
        return min(schedule.next(now), retry)
    for label, outcome in result.fetches:
        (log.error if isinstance(outcome, Exception) else log.info)("%s", daily.describe(label, outcome))
    return schedule.next(now)


def _local(when: dt.datetime, schedule: Schedule) -> str:
    return f"{when.astimezone(schedule.tz):%a %Y-%m-%d %H:%M %Z}"


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _describe_settings(settings: Settings, schedule: Schedule) -> str:
    return (f"{settings.environment}; daily run at {schedule.at:%H:%M} {settings.timezone}; connections: "
            f"{', '.join(settings.enabled_labels()) or 'none enabled'}; raw files in {settings.plaid_path}")


def serve(load_settings: Callable[[], Settings], *, now: Callable[[], dt.datetime] = _utc_now,
          sleep: Callable[[float], None] = clock.sleep) -> None:
    """Check, run what is due, wait for the next check; forever.

    `load_settings` reads bkconfig.ini: at start (a ConfigError, e.g. a bad schedule, is raised) and again after every
    step of at most MAX_SLEEP_S, so an edit applies within minutes, not at the old wake time: changed settings trigger
    a check at once (a new schedule then gives the new wake time; a disabled connection is no longer fetched). A file
    that can't be read fetches nothing until it can. A failure inside a check is logged and the loop goes on."""
    settings = load_settings()
    schedule = Schedule.from_settings(settings)
    log.info("bkfeed serve: %s", _describe_settings(settings, schedule))
    wake = now()  # first check at once (catches up a missed run)
    logged_wake = settings_error = None
    while True:
        current = now()
        try:
            new_settings = load_settings()
            new_schedule = Schedule.from_settings(new_settings)
        except ConfigError as exc:  # don't fetch with settings the operator has since changed
            wake = max(wake, current + RETRY_AFTER)
            if str(exc) != settings_error:
                settings_error = str(exc)
                log.error("Settings can't be read, nothing fetched until they can: %s", exc)
            _sleep_step(wake, now, sleep)
            continue
        if settings_error is not None:
            settings_error = None
            log.info("Settings readable again.")
        if new_settings != settings or new_schedule != schedule:
            settings, schedule = new_settings, new_schedule
            log.info("Settings changed: %s", _describe_settings(settings, schedule))
            wake = current  # check now with the new settings
        if current >= wake:
            try:
                wake = check(settings, schedule, current)
            except Exception as exc:  # noqa: BLE001 -- e.g. the share is unreachable: never let the scheduler die
                wake = current + RETRY_AFTER
                log.error("Check failed: %s", describe_error(exc))
        if wake != logged_wake:
            logged_wake = wake
            log.info("Next check %s", _local(wake, schedule))
        _sleep_step(wake, now, sleep)


def _sleep_step(wake: dt.datetime, now: Callable[[], dt.datetime], sleep: Callable[[float], None]) -> None:
    """Sleep towards `wake`, at most MAX_SLEEP_S, so the loop re-reads the settings (and the clock) regularly."""
    left = (wake - now()).total_seconds()
    if left > 0:
        sleep(min(left, MAX_SLEEP_S))
