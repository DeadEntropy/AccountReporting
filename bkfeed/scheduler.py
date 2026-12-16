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


def last_attempts(settings: Settings) -> dict[str, dt.datetime | None]:
    """Per enabled connection, when a fetch was last attempted: the newest of its fetch log entries and of its raw
    folders (None if neither exists)."""
    from bkfeed.status import parse_time

    latest: dict[str, dt.datetime | None] = {label: None for label in settings.enabled_labels()}

    def seen(label, when) -> None:
        if label in latest and when is not None and (latest[label] is None or when > latest[label]):
            latest[label] = when

    for entry in fetch_log.read(settings.plaid_path, settings.environment):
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
    return [label for label, when in last_attempts(settings).items() if when is None or when < since]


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


def sleep_until(moment: dt.datetime, now: Callable[[], dt.datetime], sleep: Callable[[float], None]) -> None:
    """Sleep in steps of at most MAX_SLEEP_S, re-reading the clock each time."""
    while (left := (moment - now()).total_seconds()) > 0:
        sleep(min(left, MAX_SLEEP_S))


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def serve(settings: Settings, *, now: Callable[[], dt.datetime] = _utc_now,
          sleep: Callable[[float], None] = clock.sleep) -> None:
    """Check, run what is due, sleep until the next check; forever. Raises ConfigError at start on a bad schedule.
    A failure inside a check is logged and the loop goes on: the next check retries from the stored files."""
    schedule = Schedule.from_settings(settings)
    enabled = settings.enabled_labels()
    log.info("bkfeed serve (%s): daily run at %s %s; connections: %s; raw files in %s",
             settings.environment, schedule.at.strftime("%H:%M"), settings.timezone,
             ", ".join(enabled) or "none enabled", settings.plaid_path)
    while True:
        started = now()
        try:
            wake = check(settings, schedule, started)
        except Exception as exc:  # noqa: BLE001 -- e.g. the share is unreachable: never let the scheduler die
            wake = started + RETRY_AFTER
            log.error("Check failed: %s", describe_error(exc))
        log.info("Next check %s", _local(wake, schedule))
        sleep_until(wake, now, sleep)
