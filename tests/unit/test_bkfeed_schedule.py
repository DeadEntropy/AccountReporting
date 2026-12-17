"""bkfeed.schedule: the [schedule] settings and the scheduled moments they give (pure, no clock)."""

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from bkfeed.schedule import Schedule

NY = ZoneInfo("America/New_York")
UTC = dt.timezone.utc


def ny(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=NY)


def test_defaults():
    s = Schedule.parse()
    assert (s.times, s.days, s.tz.key, s.retry_after) == ((dt.time(5, 0),), None, "America/New_York",
                                                          dt.timedelta(minutes=15))
    assert s.describe() == "05:00 daily (America/New_York)"


def test_parse_normalises():
    s = Schedule.parse(" 17:00,5:00, 17:00 ", "Thu, mon", "Europe/London", "30")
    assert s.times == (dt.time(5, 0), dt.time(17, 0))  # sorted, duplicates dropped
    assert s.days == frozenset({0, 3})
    assert s.describe() == "05:00, 17:00 on mon, thu (Europe/London)"
    assert Schedule.parse(days="mon,tue,wed,thu,fri,sat,sun").days is None  # every weekday = daily


@pytest.mark.parametrize("kwargs, message", [
    ({"times": ""}, "at least one time"), ({"times": "25:00"}, "'25:00' is not a time of day"),
    ({"times": "05:00, noon"}, "'noon'"), ({"times": "5.30"}, "'5.30'"),
    ({"days": ""}, "one or more weekdays"), ({"days": "monday"}, "'monday'"),
    ({"timezone": "Nowhere/Land"}, "not a known time zone"), ({"timezone": ""}, "not a known time zone"),
    ({"retry_after": "-5"}, "retry_after"), ({"retry_after": "1.5"}, "retry_after"),
])
def test_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Schedule.parse(**kwargs)


def test_daily_latest_previous_next():
    s = Schedule.parse()
    before, at = ny(2026, 12, 16, 4, 59), ny(2026, 12, 16, 5, 0)
    assert (s.latest(before), s.next(before)) == (ny(2026, 12, 15, 5, 0), ny(2026, 12, 16, 5, 0))
    assert (s.latest(at), s.next(at)) == (ny(2026, 12, 16, 5, 0), ny(2026, 12, 17, 5, 0))  # at the time: it counts
    assert s.previous(at) == ny(2026, 12, 15, 5, 0)


def test_uses_its_time_zone_not_utc():
    now = dt.datetime(2026, 12, 16, 9, 59, tzinfo=UTC)  # 04:59 in New York
    assert Schedule.parse().latest(now) == dt.datetime(2026, 12, 15, 10, 0, tzinfo=UTC)


def test_twice_a_day():
    s = Schedule.parse("05:00, 17:00")
    noon = ny(2026, 12, 16, 12, 0)
    assert (s.latest(noon), s.previous(noon), s.next(noon)) == (
        ny(2026, 12, 16, 5, 0), ny(2026, 12, 15, 17, 0), ny(2026, 12, 16, 17, 0))


def test_weekdays_only():
    s = Schedule.parse("05:00", "mon, thu")
    wednesday = ny(2026, 12, 16, 12, 0)
    assert s.latest(wednesday) == ny(2026, 12, 14, 5, 0)  # Monday
    assert s.previous(wednesday) == ny(2026, 12, 10, 5, 0)  # the Thursday before
    assert s.next(wednesday) == ny(2026, 12, 17, 5, 0)  # Thursday
    assert s.next(ny(2026, 12, 17, 5, 0)) == ny(2026, 12, 21, 5, 0)  # strictly after: next Monday


def test_once_a_week_looks_back_a_full_week():
    s = Schedule.parse("05:00", "wed")
    assert s.latest(ny(2026, 12, 16, 4, 0)) == ny(2026, 12, 9, 5, 0)  # Wednesday before 05:00: last week's
    assert s.next(ny(2026, 12, 16, 6, 0)) == ny(2026, 12, 23, 5, 0)


@pytest.mark.parametrize("day, utc_hour", [((2026, 3, 7), 10), ((2026, 3, 8), 9),  # EST -> EDT
                                           ((2026, 10, 31), 9), ((2026, 11, 1), 10)])  # EDT -> EST
def test_follows_daylight_saving(day, utc_hour):
    assert Schedule.parse().next(ny(*day, 0, 0)).astimezone(UTC) == dt.datetime(*day, utc_hour, 0, tzinfo=UTC)


def test_times_in_the_skipped_spring_hour_keep_real_time_order():
    """2026-03-08, New York: 02:00 jumps to 03:00. 02:30 then means 07:30 UTC, after 03:00 (07:00 UTC)."""
    s = Schedule.parse("02:30, 03:00")
    utc = lambda *args: dt.datetime(2026, 3, 8, *args, tzinfo=UTC)  # noqa: E731
    assert s.next(utc(6, 59)) == utc(7, 0)  # the 03:00 run is not skipped
    assert s.next(utc(7, 0)) == utc(7, 30)
    assert s.latest(utc(7, 15)) == utc(7, 0)
    assert s.latest(utc(7, 45)) == utc(7, 30)


def test_times_that_are_the_same_instant_count_once():
    s = Schedule.parse("02:00, 03:00")  # the same instant on 2026-03-08 in New York
    day = dt.datetime(2026, 3, 8, 6, 0, tzinfo=UTC)
    assert s.next(day) == dt.datetime(2026, 3, 8, 7, 0, tzinfo=UTC)
    assert s.next(s.next(day)) == dt.datetime(2026, 3, 9, 6, 0, tzinfo=UTC)  # next day's 02:00 EDT
