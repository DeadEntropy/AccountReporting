"""When the refresh runs: the `[schedule]` section of bkconfig.ini. Pure: no files, no clock, no sleeping.

    [schedule]
    times       = 05:00            ; one or more times of day, comma-separated: 05:00, 17:00 = twice a day
    days        = daily            ; or weekdays, comma-separated: mon, thu = twice a week
    timezone    = America/New_York ; the times are local to it (never the container's clock)
    retry_after = 15               ; minutes before retrying a run that could not start

Used by the scheduler (when to run, when to retry) and by `status` (a connection is stale when its last successful
fetch is older than the two most recent scheduled times: one missed run is tolerated, two are not).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")  # datetime.weekday() order
EVERY_DAY = "daily"
DEFAULTS = {"times": "05:00", "days": EVERY_DAY, "timezone": "America/New_York", "retry_after": "15"}
_TIME = re.compile(r"(\d{1,2}):(\d{2})")


def _split(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_times(text: str) -> tuple[dt.time, ...]:
    times = set()
    for part in _split(text):
        match = _TIME.fullmatch(part)
        try:
            times.add(dt.time(int(match[1]), int(match[2])))
        except (TypeError, ValueError):  # no match, or hour/minute out of range
            raise ValueError(f"times: {part!r} is not a time of day like 05:00") from None
    if not times:
        raise ValueError("times: at least one time of day is needed, e.g. 05:00")
    return tuple(sorted(times))


def _parse_days(text: str) -> frozenset[int] | None:
    if text.strip().lower() == EVERY_DAY:
        return None
    days = set()
    for part in _split(text.lower()):
        if part not in WEEKDAYS:
            raise ValueError(f"days: {part!r} is not '{EVERY_DAY}' or a weekday ({', '.join(WEEKDAYS)})")
        days.add(WEEKDAYS.index(part))
    if not days:
        raise ValueError(f"days: '{EVERY_DAY}' or one or more weekdays ({', '.join(WEEKDAYS)})")
    return None if len(days) == len(WEEKDAYS) else frozenset(days)


def _parse_timezone(text: str) -> ZoneInfo:
    try:
        return ZoneInfo(text.strip())
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"timezone: {text!r} is not a known time zone (e.g. America/New_York)") from None


def _parse_retry(text: str) -> dt.timedelta:
    try:
        minutes = int(text)
    except ValueError:
        minutes = 0
    if minutes < 1:
        raise ValueError(f"retry_after: {text!r} is not a whole number of minutes, 1 or more")
    return dt.timedelta(minutes=minutes)


@dataclass(frozen=True)
class Schedule:
    times: tuple[dt.time, ...]  # local times of day, sorted
    days: frozenset[int] | None  # weekdays (0 = Monday); None = every day
    tz: ZoneInfo
    retry_after: dt.timedelta

    @classmethod
    def parse(cls, times: str = DEFAULTS["times"], days: str = DEFAULTS["days"],
              timezone: str = DEFAULTS["timezone"], retry_after: str = DEFAULTS["retry_after"]) -> Schedule:
        """The schedule from its settings text; ValueError naming the setting if one is invalid."""
        return cls(_parse_times(times), _parse_days(days), _parse_timezone(timezone), _parse_retry(retry_after))

    def _moments_on(self, day: dt.date) -> list[dt.datetime]:
        """The scheduled moments of one local day, in real-time order. Sorted and deduplicated as instants, not as
        local times: on the day clocks spring forward a time in the skipped hour (02:30) falls after the next one
        (03:00), and two times can be the same instant (02:00 and 03:00)."""
        if self.days is not None and day.weekday() not in self.days:
            return []
        instants = {dt.datetime.combine(day, t, tzinfo=self.tz).astimezone(dt.timezone.utc) for t in self.times}
        return [m.astimezone(self.tz) for m in sorted(instants)]

    def latest(self, now: dt.datetime) -> dt.datetime:
        """The most recent scheduled moment at or before `now`."""
        today = now.astimezone(self.tz).date()
        for back in range(8):  # any allowed weekday comes back within a week
            past = [m for m in self._moments_on(today - dt.timedelta(days=back)) if m <= now]
            if past:
                return past[-1]
        raise AssertionError("a schedule always has a moment within a week")  # pragma: no cover

    def previous(self, now: dt.datetime) -> dt.datetime:
        """The scheduled moment before latest(now)."""
        return self.latest(self.latest(now) - dt.timedelta(microseconds=1))

    def next(self, now: dt.datetime) -> dt.datetime:
        """The first scheduled moment strictly after `now`."""
        today = now.astimezone(self.tz).date()
        for ahead in range(8):
            future = [m for m in self._moments_on(today + dt.timedelta(days=ahead)) if m > now]
            if future:
                return future[0]
        raise AssertionError("a schedule always has a moment within a week")  # pragma: no cover

    def describe(self) -> str:
        """e.g. '05:00, 17:00 daily (America/New_York)' or '05:00 on mon, thu (America/New_York)'."""
        times = ", ".join(f"{t:%H:%M}" for t in self.times)
        days = EVERY_DAY if self.days is None else "on " + ", ".join(WEEKDAYS[d] for d in sorted(self.days))
        return f"{times} {days} ({self.tz.key})"
