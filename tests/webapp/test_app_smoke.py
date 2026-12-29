"""Smoke test: build the whole dashboard over a small synthetic data set and run every callback, as the browser does
on load and on each tab. Catches breakage from Dash, pandas or plotly upgrades without the real data."""

import configparser
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from dash import exceptions, no_update

from bkanalysis.managers import DataManager, FigureManager, MarketManager, TransformationManager
from bkwebapp import app as webapp
from bkwebapp import callbacks as webapp_callbacks
from bkwebapp import defaults, tabs
from bkwebapp.data_source import Snapshot
from bkwebapp.period import ALL_HISTORY, CUSTOM

YEAR = datetime.today().year
COLUMNS = ["Account", "Asset", "Quantity", "MemoMapped", "Type", "SubType", "FullType", "FullSubType", "MasterType",
           "FullMasterType", "AccountType", "FacingAccount", "Memo", "MemoSimple", "Subcategory", "SourceFile"]
PAYROLL, BASE_SALARY = "ACME PAYROLL", 10000.0
SALARY_SECTION = {"employers": f'{{"ACME": {{"base_salary": {BASE_SALARY}, "payrolls": ["{PAYROLL}"]}}}}'}


def _row(date, account, asset, quantity, memo, full_type, sub_type, master_type, account_type="current", type_code=None):
    # Type is a short code in the real data ("S" for salary, which is what bkanalysis.salary selects on)
    return {"Date": date, "Account": account, "Asset": asset, "Quantity": quantity, "MemoMapped": memo,
            "Type": type_code or full_type, "SubType": sub_type, "FullType": full_type, "FullSubType": sub_type,
            "MasterType": master_type, "FullMasterType": master_type, "AccountType": account_type, "FacingAccount": "",
            "Memo": memo, "MemoSimple": memo, "Subcategory": "", "SourceFile": "synthetic.csv"}


def _transactions():
    rows = [_row(pd.Timestamp(YEAR - 2, 12, 31), "Brokerage", "VTI", 10.0, "BUY VTI", "Equity Purchase", "Equity",
                 "Capital", "liquid")]
    for month in pd.date_range(f"{YEAR - 1}-01-01", f"{YEAR}-12-01", freq="MS"):
        payroll, base = PAYROLL, BASE_SALARY
        rows += [
            _row(month + pd.Timedelta(days=14), "Checking", "USD", base * 0.7, payroll, "Salary", "Salary", "Income",
                 type_code="S"),
            _row(month + pd.Timedelta(days=2), "Checking", "USD", -2000.0, "LANDLORD", "Rent", "Rent", "Living"),
            _row(month + pd.Timedelta(days=5), "Checking", "USD", -150.0, "COSTCO", "Food", "Grocery", "Living"),
            _row(month + pd.Timedelta(days=9), "Checking", "USD", -60.0, "PUBLIX", "Food", "Grocery", "Living"),
            _row(month + pd.Timedelta(days=12), "Credit", "USD", -45.0, "CINEMA", "Entertainment", "Cultural",
                 "Living", "credit"),
            _row(month + pd.Timedelta(days=20), "Checking", "USD", -300.0, "IRS", "Tax", "Tax", "Tax"),
        ]
    # more grocery merchants than the 10 rows of the Tab 2 table
    rows += [_row(pd.Timestamp(YEAR, 3, 1 + i), "Checking", "USD", -10.0 - i, f"SHOP {i:02d}", "Food", "Grocery",
                  "Living") for i in range(12)]
    return pd.DataFrame(rows)


def _prices(transactions):
    dates = pd.date_range(transactions.Date.min(), transactions.Date.max())
    vti = 300.0 + np.cumsum(np.full(len(dates), 0.05))
    df = pd.concat(
        [
            pd.DataFrame({"AssetMapped": "USD", "Date": dates, "AssetPriceInRefCurrency": 1.0}),
            pd.DataFrame({"AssetMapped": "VTI", "Date": dates, "AssetPriceInRefCurrency": vti}),
        ]
    )
    df["AssetPriceChangeInRefCurrency"] = df.groupby("AssetMapped").AssetPriceInRefCurrency.diff().fillna(0.0)
    return df.set_index(["AssetMapped", "Date"])


@pytest.fixture
def dashboard(config, monkeypatch):
    def read_config():
        app_config = configparser.ConfigParser()
        app_config.read_dict({"Salary": SALARY_SECTION})
        return app_config

    def initialize_managers(ref_currency, app_config=None):
        assert app_config is not None and app_config.has_section("Salary")  # create_app passes the config it read
        dm = DataManager(config)
        dm.transactions = _transactions()
        mm = MarketManager(ref_currency=ref_currency, config=config)
        mm.asset_map = {"USD": "USD", "VTI": "VTI"}
        mm.prices = _prices(dm.transactions)
        tm = TransformationManager(dm, mm)
        return dm, mm, tm, FigureManager(tm)

    monkeypatch.setattr(webapp, "read_config", read_config)
    monkeypatch.setattr(webapp, "initialize_managers", initialize_managers)
    return webapp.create_app()


def test_layout_has_every_callback_input(dashboard):
    app, _ = dashboard
    layout_ids = set()

    def collect(component):
        if getattr(component, "id", None):
            layout_ids.add(component.id)
        children = getattr(component, "children", None)
        for child in children if isinstance(children, list) else [children]:
            if child is not None and hasattr(child, "to_plotly_json"):
                collect(child)

    collect(app.layout())  # a function: built on each page load, from the current data
    assert {"year-dropdown", "period", "custom-dates", "custom-dates-panel", "category-dropdown", "tab1", "tab2", "tab3", "tab4",
            "data-version", "data-check", "data-status"} <= layout_ids


@pytest.mark.parametrize("year", [YEAR - 1, YEAR, "6M", "2Y", ALL_HISTORY, [f"{YEAR - 1}-03-10", f"{YEAR - 1}-09-20"]])
def test_every_callback_renders(dashboard, year):
    _, callbacks = dashboard
    assert callbacks["update_tab_1"](year) is not None
    closing = [callbacks["update_waterfall"](value, year).data[0].customdata[-1] for value in (None, [], ["include_capital_gain"])]
    assert closing == ["<b>Wealth change excl. market</b>"] * 2 + ["<b>Wealth change</b>"]
    options, category = callbacks["update_category_options"](year, defaults.DEFAULT_CATEGORY)
    assert options, "the category dropdown must not be empty"
    for option in options:
        value = option["value"]
        if option.get("disabled"):  # a heading
            continue
        assert ": " not in option["label"]
        assert callbacks["update_tab_2"](year, value) is not None
    assert callbacks["update_tab_3"](year) is not None
    assert callbacks["update_tab_4"](year) is not None
    assert callbacks["update_saving_rate_change"](None, year) is not None
    click = {"row": 0, "column": 0, "column_id": "Asset Code"}
    assert callbacks["update_capital"](click, None, [{"AssetMapped": "VTI"}], year) is not None
    _, styles = callbacks["update_capital"](click, None, [{"AssetMapped": "VTI"}], year)
    assert any(style["if"].get("filter_query") == '{AssetMapped} = "VTI"' for style in styles)
    # no click, or not on an asset of the data
    for cell, rows in ((None, None), (click, [{"AssetMapped": "Total"}]), (click, [{"AssetMapped": "SOLD SINCE"}])):
        with pytest.raises(exceptions.PreventUpdate):
            callbacks["update_capital"](cell, None, rows, year)


def test_the_tablet_page_is_served_next_to_the_dashboard(dashboard):
    client = dashboard[0].server.test_client()
    assert "/tablet/data" in client.get("/tablet").text  # not the page of Dash, which answers any other path
    assert "/tablet/data" not in client.get("/").text


def test_period_selection(dashboard):
    _, callbacks = dashboard
    update = callbacks["update_period"]
    assert update(YEAR - 1, None, None, YEAR) == (YEAR - 1, {"display": "none"}, f"{YEAR - 1}-01-01", f"{YEAR - 1}-12-31")
    assert update("2Y", None, None, YEAR)[0] == "2Y"
    dates = [f"{YEAR - 1}-03-10", f"{YEAR}-03-20"]
    assert update(CUSTOM, *dates, YEAR)[:2] == (dates, {})
    for unchanged in ((*dates, dates), (dates[0], None, YEAR), (dates[1], dates[0], YEAR)):
        assert update(CUSTOM, *unchanged)[0] is no_update


@pytest.mark.parametrize("selected", ["2Y", [f"{YEAR}-12-30", f"{YEAR}-12-31"], ALL_HISTORY, [f"{YEAR - 1}-03-10", f"{YEAR}-05-20"], [f"{YEAR - 1}-03-10", f"{YEAR - 1}-03-20"]])
def test_the_cards_of_a_range_add_up_to_the_wealth_change(dashboard, monkeypatch, selected):
    _, callbacks = dashboard
    seen = {}
    real = tabs.get_tab_1
    monkeypatch.setattr(tabs, "get_tab_1", lambda *args: seen.update(args=args) or real(*args))
    callbacks["update_tab_1"](selected)
    _, end, start, salary, spend, gains, _, imbalance, other = seen["args"][:9]
    # the shares bought on the first day of the data come from nowhere in this data set: part of `other` for ALL_HISTORY
    assert end - start == pytest.approx(salary.actual_salary + spend + gains + imbalance + other.sum(), abs=100)


def test_a_period_after_the_last_prices(dashboard, monkeypatch):
    """Transactions can go further than the prices: both columns hold the last prices, but keep a name each."""
    _, callbacks = dashboard
    monkeypatch.setattr(Snapshot, "prices_last_date", date(YEAR, 12, 18))
    monkeypatch.setattr(Snapshot, "last_date", date(YEAR, 12, 21))
    seen = {}
    real = tabs.get_tab_1
    monkeypatch.setattr(tabs, "get_tab_1", lambda *args: seen.update(table=args[0]) or real(*args))
    for start, names in ((19, ["18-Dec-%y", "20-Dec-%y"]), (10, ["09-Dec-%y", "18-Dec-%y"])):
        callbacks["update_tab_1"]([f"{YEAR}-12-{start}", f"{YEAR}-12-20"])
        assert list(seen["table"].columns[1:]) == [date(YEAR, 1, 1).strftime(name) for name in names]


def test_the_saving_rate_change_only_reads_the_years_offered(dashboard, monkeypatch):
    _, callbacks = dashboard
    seen = []
    monkeypatch.setattr(FigureManager, "get_figure_saving_rate_change", lambda self, *args: seen.append(args))
    callbacks["update_saving_rate_change"]([1900, YEAR - 2, YEAR - 1, YEAR + 50], YEAR)
    callbacks["update_saving_rate_change"]([1900], YEAR - 1)
    assert [args[1] for args in seen] == [[YEAR - 2, YEAR - 1], [YEAR - 2]]
    assert seen[0][3].year == YEAR and seen[1][3] is None  # only a year in progress is cut


def test_labels():
    assert [tabs.format_money(v) for v in (1234.4, -1234.6, -0.2)] == ["$1,234", "−$1,235", "$0"]
    assert [tabs.friendly_name(n) for n in ("ACME_CORP", "UBS", "Cloth & Decoration")] == ["Acme Corp", "UBS", "Shopping"]
    unmatched = pd.DataFrame([(pd.Timestamp(2026, 1, 2), "Checking", "TO SAVINGS", -900.0)] * 12, columns=["Date", "Account", "MemoMapped", "Value"])
    warning = str(tabs.get_iat_warning(-900.0, unmatched))
    assert "off by −$900" in warning and warning.count("02-Jan-2026, Checking: −$900 (TO SAVINGS)") == 10 and "and 2 smaller" in warning
    assert tabs.get_iat_warning(100.0, unmatched) is None


def test_account_tooltips_name_the_accounts_of_each_type():
    accounts = pd.DataFrame(
        [("saving", "Small", 0.0, 5.0), ("saving", "Big", 10.0, -900.0), ("saving", "Closed", 0.0, 0.0), ("auto", "Old", 0.0, 0.0)],
        columns=["AccountType", "Account", "Dec-25", "Dec-26"],
    )
    saving, auto = (row["AccountType"]["value"] for row in tabs.account_tooltips(accounts, ["saving", "auto"]))
    assert saving == "- Big: −$900\n- Small: $5"
    assert auto == "No account with a balance"


def test_account_tooltips_show_account_names_as_they_are():
    accounts = pd.DataFrame([("saving", "*Joint* [my_pot]", 0.0, 5.0)], columns=["AccountType", "Account", "Dec-25", "Dec-26"])
    assert tabs.account_tooltips(accounts, ["saving"])[0]["AccountType"]["value"] == r"- \*Joint\* \[my\_pot\]: $5"


def test_account_tooltips_get_the_small_balances(dashboard, monkeypatch):
    """The tables count an account under 100 as 0; its tooltip must still show the real balance."""
    _, callbacks = dashboard
    seen = {}
    real = tabs.get_tab_1

    def spy(*args):
        seen["accounts"] = args[-1]
        return real(*args)

    monkeypatch.setattr(tabs, "get_tab_1", spy)
    # one payment of 45 by card at the first date, two at the second
    dates = [pd.Timestamp(YEAR - 1, 1, 31), pd.Timestamp(YEAR - 1, 2, 28)]
    monkeypatch.setattr(webapp_callbacks, "get_value_dates", lambda year: dates)
    callbacks["update_tab_1"](YEAR - 1)
    assert seen["accounts"].set_index("Account").loc["Credit"].tolist()[1:] == [-45.0, -90.0]


def test_total_spending_is_the_spending_of_the_saving_rate(dashboard, monkeypatch):
    """Same rule for the cards and the rate: rent, food and entertainment here, not the tax."""
    _, callbacks = dashboard
    seen = {}
    real = tabs.get_tab_1

    def spy(*args):
        seen["args"] = args
        return real(*args)

    monkeypatch.setattr(tabs, "get_tab_1", spy)
    assert callbacks["update_tab_1"](YEAR - 1) is not None
    salary, total_spend, other_income, saving_rate = (seen["args"][i] for i in (3, 4, 8, 10))
    assert saving_rate == pytest.approx((salary.actual_salary + total_spend) / salary.actual_salary * 100)
    assert other_income["Tax"] == -300.0 * 12


def _tab_2_arguments(dashboard, monkeypatch, year, category):
    """The arguments update_tab_2 passes to tabs.get_tab_2."""
    _, callbacks = dashboard
    seen = {}
    real = tabs.get_tab_2

    def spy(*args):
        seen["args"] = args
        return real(*args)

    monkeypatch.setattr(tabs, "get_tab_2", spy)
    assert callbacks["update_tab_2"](year, category) is not None
    return seen["args"]


def test_category_card_counts_every_item_not_only_the_table(dashboard, monkeypatch):
    """The card used to sum the 10 table rows only, leaving out the smaller merchants."""
    _, category_spend, _, _, _, df_table = _tab_2_arguments(dashboard, monkeypatch, YEAR, "SubType: Grocery")
    year_grocery = _transactions().query("FullSubType == 'Grocery' and Date.dt.year == @YEAR").Quantity.sum()
    assert len(df_table) == 10
    assert category_spend == pytest.approx(year_grocery)
    assert abs(category_spend) > abs(df_table.iloc[:, 1].sum())


def test_tab_2_renders_without_a_category(dashboard, monkeypatch):
    """No category above THRESHOLD makes the dropdown value None: the tab must still render."""
    total_spend, category_spend, *_ = _tab_2_arguments(dashboard, monkeypatch, YEAR, None)
    assert total_spend < 0
    assert category_spend == 0.0


def test_data_status_line_renders(dashboard):
    _, callbacks = dashboard
    page = app_layout_token(dashboard)
    line = callbacks["update_data_status"](None, page)
    assert "Transactions to" in str(line) and "New data" not in str(line)
    assert "New data has been loaded" in str(callbacks["update_data_status"](3, "an-older-snapshot"))


def app_layout_token(dashboard):
    """The data token a freshly loaded page records."""
    app, _ = dashboard
    layout = app.layout().to_plotly_json()

    def find(node):
        if isinstance(node, dict):
            props = node.get("props", {})
            if props.get("id") == "data-version":
                return props["data"]
            node = props.get("children")
        if hasattr(node, "to_plotly_json"):
            return find(node.to_plotly_json())
        for child in node if isinstance(node, list) else []:
            found = find(child)
            if found is not None:
                return found
        return None

    return find(layout)


def test_payments_without_a_category_have_a_name():
    assert tabs.friendly_name(" ") == "Not categorised yet"
