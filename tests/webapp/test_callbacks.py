import unittest
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd

from bkwebapp.callbacks import (clicked_asset, get_flow_range, get_saving_rates, get_value_dates, period_label,
                                reconcile_category, resolve_row_index, saving_rate_years)
from bkwebapp import defaults
from bkwebapp.layouts.control_panel import period_options, year_options
from bkwebapp.period import ALL_HISTORY, CUSTOM, calendar_year, resolve_period


class TestCallbacks(unittest.TestCase):
    def test_date_helpers_are_importable_and_distinct(self):
        """The flow window must not reach back into the previous year's closing snapshot."""
        self.assertEqual(get_value_dates(calendar_year(2026)), [datetime(2025, 12, 31), datetime(2026, 12, 31)])
        self.assertEqual(get_flow_range(calendar_year(2026)), [datetime(2026, 1, 1), datetime(2026, 12, 31)])


class TestReconcileCategory(unittest.TestCase):
    """The category dropdown is clearable=False, so a value outside `options` is unrecoverable."""

    def test_keeps_current_category_when_still_available(self):
        categories = ["SubType: Grocery", "Type: Travel"]
        self.assertEqual(reconcile_category(categories, "Type: Travel"), "Type: Travel")

    def test_falls_back_to_default_when_current_dropped_by_threshold(self):
        categories = ["SubType: Grocery", "Type: Travel"]
        self.assertEqual(reconcile_category(categories, "SubType: Vanished"), defaults.DEFAULT_CATEGORY)

    def test_falls_back_to_first_option_when_default_absent(self):
        categories = ["Type: Travel", "MasterType: Housing"]
        self.assertEqual(reconcile_category(categories, "SubType: Vanished"), "Type: Travel")

    def test_returns_none_when_the_year_offers_nothing(self):
        self.assertIsNone(reconcile_category([], "SubType: Grocery"))


class TestResolveRowIndex(unittest.TestCase):
    """active_cell["row"] is a view position; derived_virtual_indices maps it to the table's data."""

    def test_maps_view_position_through_sorted_order(self):
        self.assertEqual(resolve_row_index(0, [3, 1, 2, 0]), 3)
        self.assertEqual(resolve_row_index(2, [3, 1, 2, 0]), 2)

    def test_falls_back_when_dash_supplies_no_indices(self):
        """Dash only populates derived_virtual_indices once sorting or filtering is enabled."""
        self.assertEqual(resolve_row_index(2, None), 2)
        self.assertEqual(resolve_row_index(2, []), 2)

    def test_falls_back_when_view_row_is_out_of_range(self):
        self.assertEqual(resolve_row_index(5, [3, 1, 2, 0]), 5)


class TestClickedAsset(unittest.TestCase):
    ROWS = [{"AssetMapped": "AAPL"}, {"AssetMapped": "MSFT"}, {"AssetMapped": "Total"}]

    def test_the_asset_of_the_row(self):
        self.assertEqual(clicked_asset(self.ROWS, 1), "MSFT")

    def test_none_without_a_row(self):
        self.assertIsNone(clicked_asset(self.ROWS, 3))
        self.assertIsNone(clicked_asset(self.ROWS, None))
        self.assertIsNone(clicked_asset(None, 0))


class TestDefaults(unittest.TestCase):
    def test_year_dropdown_always_offers_its_default_year(self):
        """The default is the year the page is built in, and the year dropdown is clearable=False: the options are
        built with it, so a server running over New Year still offers it."""
        self.assertEqual(year_options(2027)[-1], 2027)
        self.assertEqual(year_options(2027)[0], defaults.FIRST_YEAR)
        self.assertIn(datetime.today().year, year_options(datetime.today().year))


class TestPeriod(unittest.TestCase):
    def test_label(self):
        self.assertEqual(period_label(2026, date(2026, 12, 18)), "2026 to date")
        self.assertEqual(period_label(2026, date(2026, 12, 31)), "2026")
        self.assertEqual(period_label(2025, date(2026, 12, 18)), "2025")
        self.assertEqual(period_label(2025, None), "2025")

    def test_a_year_in_progress_is_compared_with_the_same_period(self):
        calls = []

        class Figures:
            def get_saving_ratio(self, year, include_bonus=False, until=None):
                calls.append((year, until))
                return 0.5

        self.assertEqual(get_saving_rates(Figures(), 2024, date(2024, 2, 29)), (50.0, 50.0))
        self.assertEqual(calls, [(2024, None), (2023, pd.Timestamp(2023, 2, 28))])
        calls.clear()
        get_saving_rates(Figures(), 2023, date(2024, 2, 29))
        self.assertEqual(calls, [(2023, None), (2022, None)])


class TestResolvePeriod(unittest.TestCase):
    SNAPSHOT = SimpleNamespace(first_date=date(2013, 11, 5), last_date=date(2026, 12, 18), prices_last_date=date(2026, 12, 20))

    def dates(self, selected):
        period = resolve_period(selected, self.SNAPSHOT)
        return str(period.start.date()), str(period.end.date()), period.year

    def test_every_option_resolves(self):
        self.assertEqual(self.dates(2014), ("2014-01-01", "2014-12-31", 2014))
        self.assertEqual(self.dates("6M"), ("2026-06-21", "2026-12-20", None))
        self.assertEqual(self.dates("2Y"), ("2024-12-21", "2026-12-20", None))
        self.assertEqual(self.dates(ALL_HISTORY), ("2013-11-05", "2026-12-20", None))
        for option in period_options(2026):
            if option["value"] != CUSTOM:
                self.dates(option["value"])

    def test_custom_dates(self):
        self.assertEqual(self.dates(["2020-03-15", "2021-02-10"]), ("2020-03-15", "2021-02-10", None))
        self.assertEqual(self.dates(["2026-10-01", "2026-12-31"]), ("2026-10-01", "2026-12-20", None))  # stops with the data
        self.assertEqual(self.dates(["2026-12-24", "2026-12-31"]), ("2026-12-20", "2026-12-20", None))  # after it: its last day
        self.assertEqual(self.dates(["2025-01-01", "2025-12-31"]), ("2025-01-01", "2025-12-31", 2025))

    def test_a_preset_that_is_a_calendar_year(self):
        """The last 12 months of data that stops on 31-Dec: the same figures as that year."""
        snapshot = SimpleNamespace(first_date=date(2013, 11, 5), last_date=date(2025, 12, 31), prices_last_date=date(2025, 12, 31))
        self.assertEqual(resolve_period("1Y", snapshot), resolve_period(2025, snapshot))

    def test_compared_with_the_same_dates_whole_years_earlier(self):
        def earlier(selected):
            period = resolve_period(selected, self.SNAPSHOT).earlier()
            return str(period.start.date()), str(period.end.date())

        self.assertEqual(earlier("6M"), ("2025-06-21", "2025-12-20"))
        self.assertEqual(earlier("1Y"), ("2024-12-21", "2025-12-20"))
        self.assertEqual(earlier("2Y"), ("2022-12-21", "2024-12-20"))

    def test_saving_rate_years(self):
        def years(selected):
            shown = saving_rate_years(resolve_period(selected, self.SNAPSHOT), self.SNAPSHOT.first_date)
            return shown[0], shown[-1]

        self.assertEqual(years(2026), (2019, 2026))
        self.assertEqual(years("6M"), (2019, 2026))
        self.assertEqual(years(2014), (2013, 2014))  # not before the data
        self.assertEqual(years(ALL_HISTORY), (2013, 2026))
