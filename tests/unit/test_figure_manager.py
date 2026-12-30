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


def _build_figure_manager(config, rows):
    """FigureManager over (Date, Quantity, Asset, FullType, FullSubType, FullMasterType) rows; GBP is worth 1.5 USD."""
    df = pd.DataFrame(rows, columns=["Date", "Quantity", "Asset", "FullType", "FullSubType", "FullMasterType"])
    df["Date"] = pd.to_datetime(df["Date"])
    # one code per category, as in the mapping files; none for the unmapped rows
    df["Type"] = [f"{t}/{m}" if t else None for t, m in zip(df.FullType, df.FullMasterType)]
    df["SubType"] = df["FullSubType"]
    df["MemoMapped"] = "MEMO"
    df["Account"] = "Account1"
    df["AccountType"] = "current"
    dm = data_manager.DataManager(config)
    dm.transactions = df

    mm = market_manager.MarketManager(ref_currency="USD", config=config)
    mm.asset_map = {"USD": "USD", "GBP": "GBP"}
    mm.prices = pd.DataFrame(
        [(a, d, p, 0.0) for a, p in (("USD", 1.0), ("GBP", 1.5)) for d in pd.date_range("2022-01-01", "2023-12-31")],
        columns=["AssetMapped", "Date", "AssetPriceInRefCurrency", "AssetPriceChangeInRefCurrency"],
    ).set_index(["AssetMapped", "Date"])
    return FigureManager(transformation_manager.TransformationManager(dm, mm))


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

    def test_waterfall_goes_from_the_incomes_to_the_total(self, config):
        rows = [
            ("2023-03-10", 9000.0, "USD", "Salary", "Pay", "Income"),
            ("2023-03-11", -2500.0, "USD", "Food", "Grocery", "Living Costs"),
            ("2023-03-12", -4000.0, "USD", "Rent", "Rent", "Living Costs"),
            ("2023-03-13", 100.0, "USD", "Gifts", "Gifts", "Recreation"),  # small: in Others
        ]
        dates = [datetime(2023, 1, 1), datetime(2023, 12, 31)]
        bars = _build_figure_manager(config, rows).get_figure_waterfall(dates, include_capital_gain=False).data[0]
        assert list(bars.customdata) == ["<b>Income</b>", "Salary", "Others", "<b>Spending</b>", "Food", "Rent", "<b>Wealth change excl. market</b>"]
        assert list(bars.x) == [None, 9000.0, 100.0, None, -2500.0, -4000.0, 2600.0]
        assert bars.text[5] == "−$4,000" and bars.measure[-1] == "total"

        fig = _build_figure_manager(config, rows).get_figure_waterfall(dates, include_capital_gain=False, display_name=str.upper)
        assert [label.text for label in fig.layout.annotations] == list(fig.data[0].customdata)
        assert fig.data[0].customdata[1] == "SALARY"

        # two categories with the same display name keep a row each
        same = _build_figure_manager(config, rows).get_figure_waterfall(dates, include_capital_gain=False, display_name=lambda _: "Same")
        assert len(set(same.data[0].y)) == len(same.data[0].x) == 7

    def test_get_saving_ratio_without_income_returns_nan(self, config):
        """A period with no income must return NaN instead of dividing by zero."""
        rows = [("2023-03-01", -100.0, "USD", "Food", "Grocery", "Living Costs")]
        assert math.isnan(_build_figure_manager(config, rows).get_saving_ratio(2023))

    @staticmethod
    def _saving_rate_manager(config):
        return _build_figure_manager(
            config,
            [
                ("2023-03-10", 1000.0, "USD", "Salary", "Pay", "Income"),
                ("2023-03-11", 500.0, "USD", "Salary", "UBS Bonus", "Income"),
                ("2023-03-12", 70.0, "USD", "Capital Earnings", "Dividend", "Income"),
                ("2023-03-13", 90.0, "USD", "Tax", "Tax", "Tax"),
                ("2023-03-14", -400.0, "USD", "House", "Works", "Living Costs"),
                ("2023-03-15", 240.0, "USD", "House", "Value", "Living Costs"),  # a credit in another subtype
                ("2023-09-15", -200.0, "GBP", "Food", "Grocery", "Living Costs"),  # at 1.5: -300 USD
            ],
        )

    def test_get_saving_ratio_with_bonus_and_until(self, config):
        fm = self._saving_rate_manager(config)
        assert math.isclose(fm.get_saving_ratio(2023), 0.54)
        assert math.isclose(fm.get_saving_ratio(2023, include_bonus=True), 1040 / 1500)
        assert math.isclose(fm.get_saving_ratio(2023, until=datetime(2023, 6, 30)), 0.84)
        assert math.isclose(fm.get_saving_ratio(2023, month=3), 0.84)
        dates = [datetime(2023, 3, 1), datetime(2023, 9, 30)]
        assert math.isclose(fm.get_saving_ratio(date_range=dates), 0.54)
        assert math.isclose(fm.get_saving_ratio(date_range=dates, until=datetime(2023, 6, 30)), 0.84)

    def test_monthly_chart_uses_the_saving_rate_definition(self, config):
        """Salary only (no dividends), in the reference currency, and a credit lowers the spending."""
        fig = self._saving_rate_manager(config).get_income_vs_expenses([datetime(2023, 1, 1), datetime(2023, 12, 31)])
        assert list(fig.data[0].hovertext) == ["2023-03"]
        totals = {trace.name: sum(trace.y) for trace in fig.data}
        assert totals == {"Pay": 1000.0, "House": 160.0, "Food": 300.0}

    def test_salary_and_spending_line_starts_at_the_wealth_and_ignores_the_rest(self, config):
        fm = _build_figure_manager(
            config,
            [
                ("2022-12-30", 2000.0, "GBP", "Others", "Others", "Ex. Income"),  # opening wealth: 3000 USD
                ("2022-12-31", 800.0, "USD", "Salary", "Pay", "Income"),  # in the opening wealth, not counted again
                ("2023-03-10", 1000.0, "USD", "Salary", "Pay", "Income"),
                ("2023-03-11", 500.0, "USD", "Salary", "UBS Bonus", "Income"),
                ("2023-03-12", 70.0, "USD", "Capital Earnings", "Dividend", "Income"),
                ("2023-03-13", 90.0, "USD", "Tax", "Tax", "Tax"),
                ("2023-03-14", 50.0, "USD", "Transfer", "Transfer", "Intra-Account Transfers"),
                ("2023-03-15", -400.0, "USD", "House", "Works", "Living Costs"),
                ("2023-09-15", -200.0, "GBP", "Food", "Grocery", "Living Costs"),  # at 1.5: -300 USD
            ],
        )
        dates = [datetime(2022, 12, 31), datetime(2023, 12, 31)]
        wealth, line = fm.get_figure_timeseries(dates, salary_and_spending=True).data
        assert line.visible == "legendonly"  # shown by a click in the legend
        line = pd.Series(line.y, index=pd.DatetimeIndex(line.x))
        assert line.iloc[0] == wealth.y[0] == 3800.0
        assert line["2023-03-09"] == 3800.0
        assert line["2023-03-14"] == 5300.0
        assert line.iloc[-1] == 4600.0
        assert wealth.y[-1] == 4810.0  # with the dividend, the tax refund and the transfer
        assert len(fm.get_figure_timeseries(dates).data) == 1

    def test_the_history_and_the_change_add_up_to_the_saving_rate(self, config):
        fm = _build_figure_manager(
            config,
            [
                ("2022-03-10", 1000.0, "USD", "Salary", "Pay", "Income"),
                ("2022-03-11", 500.0, "USD", "Salary", "UBS Bonus", "Income"),
                ("2022-03-12", -300.0, "USD", "Rent", "Rent", "Living Costs"),
                ("2023-03-10", 2000.0, "USD", "Salary", "Pay", "Income"),
                ("2023-03-12", -400.0, "USD", "Rent", "Rent", "Living Costs"),
                ("2023-03-14", -600.0, "USD", "Rent", "Repairs", "Living Costs"),
                ("2023-03-13", -200.0, "GBP", "Gifts", "Gifts", "Recreation"),  # at 1.5: -300 USD
            ],
        )
        groups = {"Home": ["Rent"]}
        rates, shares = fm.get_figure_saving_rate_history([2021, 2022, 2023], groups).data
        assert math.isnan(rates.y[0])  # no salary
        assert list(rates.y[1:]) == [70.0, 35.0]
        assert list(shares.y) == ["Home", "Others"]
        assert [row[2] for row in shares.z] == [50.0, 15.0]

        change = fm.get_figure_saving_rate_change(2023, [2022], groups)
        rows = [(name.replace("<b>", "").replace("</b>", ""), round(x, 6)) for name, x in zip(change.data[0].customdata, change.data[0].x)]
        # Home is broken down: its details add up to it
        assert rows == [("Salary", 15.0), ("Others", -15.0), ("Home", -35.0), ("Repairs", -30.0), ("Rent", -5.0)]
        assert math.isclose(15.0 - 15.0 - 35.0, rates.y[2] - rates.y[1])
        assert change.data[0].text[-2:] == ("-30.0  ($0 → $0.6K)", "-5.0  ($0.3K → $0.4K)")
        assert "from 70.0% to 35.0%" in change.layout.title.text

    def test_no_salary_is_no_rate_even_without_any_spending(self, config):
        fm = _build_figure_manager(config, [("2023-03-10", 1000.0, "USD", "Salary", "Pay", "Income")])
        rates = fm.get_figure_saving_rate_history([2022, 2023], {"Food": ["Food"]}).data[0].y
        assert math.isnan(rates[0]) and rates[1] == 100.0

    def test_the_change_stops_every_year_at_the_same_date(self, config):
        rows = [(f"{y}-{d}", v, "USD", *t) for y in (2022, 2023) for d, v, t in (
            ("03-10", 1000.0, ("Salary", "Pay", "Income")),
            ("06-30", -100.0, ("Rent", "Rent", "Living Costs")),
        )]
        rows += [("2022-07-01", -500.0, "USD", "Rent", "Rent", "Living Costs")]
        fm = _build_figure_manager(config, rows)
        title = fm.get_figure_saving_rate_change(2023, [2022], {}, datetime(2023, 6, 30)).layout.title.text
        assert "from 90.0% to 90.0%" in title and "each up to 30-Jun" in title
        assert "from 40.0% to 90.0%" in fm.get_figure_saving_rate_change(2023, [2022], {}).layout.title.text

    def test_details_too_small_to_show_are_kept_in_other(self, config):
        rows = [(f"{y}-03-10", 1000.0, "USD", "Salary", "Pay", "Income") for y in (2022, 2023)]
        rows += [("2023-03-11", -2.0, "USD", "Food", f"Shop {i}", "Living Costs") for i in range(6)]
        bars = _build_figure_manager(config, rows).get_figure_saving_rate_change(2023, [2022], {"Food": ["Food"]}).data[0]
        points = dict(zip(bars.customdata, bars.x))
        assert math.isclose(points["<b>Food</b>"], -1.2) and math.isclose(points["Other"], -1.2)

    def test_categories_list_a_sub_type_with_a_single_memo(self, config):
        """A SubType whose payments all have the same memo used to be left out, whatever its size."""
        rows = [
            ("2023-03-01", -5000.0, "USD", "Shopping", "Marketplace", "Living Costs"),
            ("2023-03-02", -2000.0, "USD", "Shopping", "Clothes", "Living Costs"),
            ("2023-03-03", -3000.0, "USD", "Rent", "Rent", "Living Costs"),
            ("2023-03-04", -100.0, "USD", "Shopping", "Toys", "Living Costs"),  # below the threshold
            ("2023-03-05", -9000.0, "USD", "Transfer", "Transfer", "Intra-Account Transfers"),
        ]
        tm = _build_figure_manager(config, rows).transformation_manager
        assert set(tm.data_manager.transactions.MemoMapped) == {"MEMO"}
        # Rent has a single SubType: listed once, as a SubType
        expected = ["Type: Shopping", "SubType: Marketplace", "SubType: Rent", "SubType: Clothes"]
        dates = [datetime(2023, 1, 1), datetime(2023, 12, 31)]
        assert list(tm.get_all_categories(dates, 1000)) == expected
        assert list(tm.get_all_categories(dates, 10000)) == []

    def test_unmatched_transfers_are_those_that_make_the_imbalance(self, config):
        transfer = ("Transfer", "Transfer", "Intra-Account Transfers")
        fm = _build_figure_manager(
            config,
            [
                ("2023-03-01", -500.0, "USD", *transfer),  # paired by the build
                ("2023-03-02", 500.0, "USD", *transfer),
                ("2023-04-01", -1000.0, "USD", *transfer),  # offset 5 days later, less a fee
                ("2023-04-06", 995.0, "USD", *transfer),
                ("2023-05-01", -300.0, "USD", *transfer),  # too far from its offset
                ("2023-05-20", 300.0, "USD", *transfer),
                ("2023-06-01", 200.0, "GBP", *transfer),  # at 1.5: 300 USD
                ("2023-07-01", -50.0, "USD", *transfer),  # below the threshold
            ],
        )
        df = fm.transformation_manager.data_manager.transactions
        df["Type"], df["FacingAccount"] = "IAT", [*["Account2"] * 2, *[None] * 6]
        unmatched = fm.transformation_manager.get_unmatched_transfers(datetime(2023, 1, 1), datetime(2023, 12, 31))
        assert sorted(zip(unmatched.Date.dt.month, unmatched.Value)) == [(5, -300.0), (5, 300.0), (6, 300.0)]
        assert len(fm.transformation_manager.get_unmatched_transfers(datetime(2022, 1, 1), datetime(2022, 12, 31))) == 0

    def test_unmatched_transfers_keeps_same_day_transfers_apart_but_not_a_purchase_and_its_cash(self, config):
        transfer = ("Transfer", "Transfer", "Intra-Account Transfers")
        amounts = [("2023-03-01", -1000.0, "USD"), ("2023-03-01", -2000.0, "USD"), ("2023-03-01", 3000.0, "USD")]
        amounts += [("2023-03-03", 995.0, "USD"), ("2023-03-04", 1990.0, "USD"), ("2023-03-05", -2985.0, "USD")]
        amounts += [("2023-06-01", -5000.0, "USD"), ("2023-06-01", 3200.0, "GBP")]  # a purchase, at 1.5: 4800 USD
        fm = _build_figure_manager(config, [(*amount, *transfer) for amount in amounts])
        df = fm.transformation_manager.data_manager.transactions
        df["Type"], df["FacingAccount"] = "IAT", None
        unmatched = fm.transformation_manager.get_unmatched_transfers(datetime(2023, 1, 1), datetime(2023, 12, 31))
        assert list(zip(unmatched.Date.dt.month, unmatched.Value)) == [(6, -200.0)]

    def test_unmapped_rows_count_as_spending_in_the_history_and_the_rate(self, config):
        fm = _build_figure_manager(
            config,
            [
                ("2023-03-10", 1000.0, "USD", "Salary", "Pay", "Income"),
                ("2023-03-11", -100.0, "USD", None, None, None),
                ("2023-03-12", -50.0, "USD", "Food", None, "Living Costs"),
            ],
        )
        rates, shares = fm.get_figure_saving_rate_history([2023], {"Food": ["Food"]}).data
        assert {group: row[0] for group, row in zip(shares.y, shares.z)} == {"Others": 10.0, "Food": 5.0}
        assert list(rates.y) == [85.0]
        fig = fm.get_income_vs_expenses([datetime(2023, 1, 1), datetime(2023, 12, 31)])
        assert {trace.name: sum(trace.y) for trace in fig.data} == {"Pay": 1000.0, "Others": 100.0, "Food": 50.0}
        assert math.isclose(fm.get_saving_ratio(2023), 0.85)

    def test_spending_is_decided_by_row_not_by_full_type(self, config):
        """Two Types can share a FullType with different MasterTypes: only the spending one counts."""
        fm = _build_figure_manager(
            config,
            [
                ("2023-03-10", 1000.0, "USD", "Salary", "Pay", "Income"),
                ("2023-03-11", -100.0, "USD", "Shared", "A", "Tax"),
                ("2023-03-12", -50.0, "USD", "Shared", "B", "Living Costs"),
            ],
        )
        flows = fm.transformation_manager.get_flow_values()
        assert flows[FigureManager.is_spending(flows)].Value.sum() == -50.0
        assert math.isclose(fm.get_saving_ratio(2023), 0.95)
        fig = fm.get_figure_sunburst([datetime(2023, 1, 1), datetime(2023, 12, 31)], how="both", spending_only=True)
        assert "Total Spend: 50" in fig.layout.title.text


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
        assert list(df_out.index) == ["AAA", "Other assets", "All investments", "Total"]
        assert fig is not None

    def test_the_rows_add_up_to_the_total(self):
        """The total used to leave out the currencies, and the rows the assets below the coverage."""
        gains = {"AAA": 60.0, "BBB": 40.0, "GBPUSD=X": -7.0, "USDUSD=X": 0.0}
        df_out, _ = self._figure_manager(gains).get_capital_gain_brkdn(None)
        assert list(df_out.index) == ["AAA", "Other assets", "All investments", "Cash, property & loans", "Total"]
        assert df_out.CapitalGain.Total == 93.0
        for column in ("StartValue", "CapitalGain"):
            assert df_out[column].AAA + df_out[column]["Other assets"] == df_out[column]["All investments"]
            assert df_out[column]["All investments"] + df_out[column]["Cash, property & loans"] == df_out[column].Total

    def test_a_single_asset_is_listed(self):
        """One asset is above any coverage target alone: the coverage was empty and index[-1] raised."""
        df_out, _ = self._figure_manager({"AAA": 60.0}).get_capital_gain_brkdn(None)
        assert list(df_out.index) == ["AAA", "All investments", "Total"]
