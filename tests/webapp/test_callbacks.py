import unittest
from datetime import date, datetime

import pandas as pd

from bkwebapp.callbacks import (clicked_asset, get_flow_range, get_saving_rates, get_value_dates, period_label,
                                previous_month, reconcile_category, resolve_row_index)
from bkwebapp import defaults
from bkwebapp.layouts.control_panel import year_options


class TestCallbacks(unittest.TestCase):
    def test_previous_month_wraps_to_previous_december(self):
        """January must wrap to December of the previous year (month 0 caused empty saving-rate data)."""
        self.assertEqual(previous_month(2026, 1), (2025, 12))
        self.assertEqual(previous_month(2026, 6), (2026, 5))

    def test_date_helpers_are_importable_and_distinct(self):
        """The flow window must not reach back into the previous year's closing snapshot."""
        self.assertEqual(get_value_dates(2026), [datetime(2025, 12, 31), datetime(2026, 12, 31)])
        self.assertEqual(get_flow_range(2026), [datetime(2026, 1, 1), datetime(2026, 12, 31)])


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
