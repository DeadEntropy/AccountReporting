"""Tests for the FigureManager class."""
import math
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go

from bkanalysis.managers import data_manager, market_manager, transformation_manager
from bkanalysis.managers.figure_manager import FigureManager


class _StubSalary:
    """Minimal salary override for the waterfall figure."""

    payrolls = ["ACME"]
    actual_salaries = {"ACME": 5000.0}
    total_received_salary_from_previous_year = 0.0


def _build_figure_manager_without_salary_flows(config):
    """FigureManager over transactions that contain no 'Salary' and no 'Others' FullType."""
    dm = data_manager.DataManager(config)
    dm.transactions = pd.DataFrame(
        {
            "Account": ["Account1"] * 4,
            "Asset": ["USD"] * 4,
            "Date": pd.date_range("2023-06-01", periods=4),
            "Quantity": [-3000.0, -150.0, -120.0, -80.0],
            "MemoMapped": ["RENT", "SHOP A", "SHOP B", "SHOP C"],
            "Type": ["R", "G", "G", "G"],
            "SubType": ["RNT", "GRO", "GRO", "GRO"],
            "FullType": ["Rent", "Grocery", "Grocery", "Grocery"],
            "FullSubType": ["Rent", "Grocery", "Grocery", "Grocery"],
            "FullMasterType": ["Living Costs"] * 4,
            "AccountType": ["current"] * 4,
        }
    )

    mm = market_manager.MarketManager(ref_currency="USD", config=config)
    mm.asset_map = {"USD": "USD"}
    mm.prices = pd.DataFrame(
        {
            "AssetMapped": ["USD"] * 4,
            "Date": pd.date_range("2023-06-01", periods=4),
            "AssetPriceInRefCurrency": [1.0] * 4,
            "AssetPriceChangeInRefCurrency": [0.0] * 4,
        }
    ).set_index(["AssetMapped", "Date"])

    tm = transformation_manager.TransformationManager(dm, mm)
    return FigureManager(tm)


class TestFigureManager:
    """Tests for FigureManager robustness."""

    def test_waterfall_without_salary_or_others_categories(self, config):
        """The waterfall must not raise when the period has no 'Salary' flow and no 'Others' bucket."""
        fm = _build_figure_manager_without_salary_flows(config)

        fig = fm.get_figure_waterfall(
            date_range=[datetime(2023, 1, 1), datetime(2023, 12, 31)],
            salary_override=_StubSalary(),
            include_capital_gain=False,
        )

        assert isinstance(fig, go.Figure)

    def test_get_saving_ratio_without_income_returns_nan(self):
        """A period with no income must return NaN instead of dividing by zero."""
        transactions = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2023-03-01", "2023-04-01"]),
                "Quantity": [-100.0, -200.0],
                "FullType": ["Grocery", "Rent"],
                "FullSubType": ["Grocery", "Rent"],
                "FullMasterType": ["Living Costs", "Living Costs"],
            }
        )
        fm = FigureManager(SimpleNamespace(data_manager=SimpleNamespace(transactions=transactions)))

        assert math.isnan(fm.get_saving_ratio(2023))


class TestGetTopCategories:
    def test_coverage_picks_categories_up_to_the_target(self):
        totals = pd.Series({"A": 50.0, "B": 30.0, "C": 15.0, "D": 5.0})
        assert list(FigureManager.get_top_categories(totals, None)) == ["A", "B"]

    def test_one_category_above_the_target_is_shown_alone(self):
        """A single category covering more than the target used to leave the coverage empty: IndexError."""
        totals = pd.Series({"A": 90.0, "B": 6.0, "C": 4.0})
        assert list(FigureManager.get_top_categories(totals, None)) == ["A"]

    def test_single_category(self):
        assert list(FigureManager.get_top_categories(pd.Series({"A": 12.0}), None)) == ["A"]

    def test_coverage_is_capped_at_max_count(self):
        totals = pd.Series({c: 1.0 for c in "ABCDEFGHIJKLMNOPQRST"})
        assert len(FigureManager.get_top_categories(totals, None, max_count=10)) == 10

    def test_show_count_takes_the_largest(self):
        totals = pd.Series({"A": 1.0, "B": 3.0, "C": 2.0})
        assert list(FigureManager.get_top_categories(totals, 2)) == ["B", "C"]


class TestCapitalGainBreakdown:
    @staticmethod
    def _figure_manager(gains):
        """FigureManager whose get_values_by_asset returns two days per asset, the gain on the second."""
        frames = []
        for asset, gain in gains.items():
            dates = pd.date_range("2026-01-01", periods=2)
            frames.append(
                pd.DataFrame(
                    {
                        "AssetMapped": asset,
                        "Date": dates,
                        "CapitalGain": [0.0, gain],
                        "AssetPriceInRefCurrency": [100.0, 110.0],
                        "Value": [1000.0, 1000.0 + gain],
                        "Quantity_cumsum": [10.0, 10.0],
                    }
                )
            )
        df = pd.concat(frames).set_index(["AssetMapped", "Date"])
        return FigureManager(SimpleNamespace(get_values_by_asset=lambda date_range: df))

    def test_assets_within_the_coverage_are_listed(self):
        """Gains 60 and 40 at 95% coverage: the first asset qualifies. The slice used to stop before it: no rows."""
        df_out, fig = self._figure_manager({"AAA": 60.0, "BBB": 40.0}).get_capital_gain_brkdn(None)
        assert list(df_out.index) == ["AAA", "Total"]
        assert fig is not None

    def test_a_single_asset_is_listed(self):
        """One asset is above any coverage target alone: the coverage was empty and index[-1] raised."""
        df_out, _ = self._figure_manager({"AAA": 60.0}).get_capital_gain_brkdn(None)
        assert list(df_out.index) == ["AAA", "Total"]
