"""The period the dashboard shows: a calendar year, one of defaults.PERIOD_PRESETS, all the history, or custom dates."""

from dataclasses import dataclass

import pandas as pd

from bkwebapp import defaults

ALL_HISTORY = "all"
CUSTOM = "custom"


@dataclass(frozen=True)
class Period:
    """Both days are included. year: the calendar year it is, None for any other range."""

    start: pd.Timestamp
    end: pd.Timestamp
    label: str
    year: int | None = None

    def earlier(self):
        """The same dates enough whole years earlier not to overlap: like for like, as the bonus and the big bills come
        at the same time every year."""
        years = 1
        while self.end - pd.DateOffset(years=years) >= self.start:
            years += 1
        return date_range(self.start - pd.DateOffset(years=years), self.end - pd.DateOffset(years=years))


def period_label(selected_year, last_date):
    """The year as shown: "2026 to date" while its data stops before 31-Dec, else "2026"."""
    in_progress = last_date is not None and last_date.year == selected_year and (last_date.month, last_date.day) != (12, 31)
    return f"{selected_year} to date" if in_progress else str(selected_year)


def calendar_year(year, last_date=None):
    return Period(pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31), period_label(year, last_date), year)


def date_range(start, end):
    return Period(start, end, f"{start:%d-%b-%y} to {end:%d-%b-%y}")


def resolve_period(selected, snapshot):
    """The Period of a selection: a year, a key of PERIOD_PRESETS, ALL_HISTORY, or [start, end] (ISO dates). The presets
    end with the data (its transactions or prices, whichever go further), so they follow each new build."""
    if isinstance(selected, int):
        return calendar_year(selected, snapshot.last_date)
    first = pd.Timestamp(snapshot.first_date)
    last = pd.Timestamp(max(d for d in (snapshot.last_date, snapshot.prices_last_date) if d is not None))
    if selected == ALL_HISTORY:
        start, end = first, last
    elif isinstance(selected, str):
        _, months = defaults.PERIOD_PRESETS[selected]
        start, end = max(first, last - pd.DateOffset(months=months) + pd.Timedelta(days=1)), last
    else:
        start, end = (pd.Timestamp(day) for day in selected)
    if start == pd.Timestamp(start.year, 1, 1) and end == pd.Timestamp(start.year, 12, 31):
        return calendar_year(start.year, snapshot.last_date)
    return date_range(min(start, last), min(end, last))  # not after the data: its last day at least
