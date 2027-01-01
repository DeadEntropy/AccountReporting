"""The tablet page: the month's budget (budget.py) and its two routes (tablet.py), over an invented plan."""

import copy
import datetime as dt
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from flask import Flask

from bkwebapp import budget
from bkwebapp.tablet import register_tablet

FILES = {
    "budget.json": {
        "year": 2031,
        "budget": {
            "Car": {
                "Insurance": {"yearly": 1200, "months": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]},
                "Fuel": {"yearly": 500},
                "": {"yearly": 100},
            },
            "Food": {"Grocery": {"yearly": 2400, "note": "Not used by the page"}},
            "Entertainment": {"Cultural": {"yearly": 1200}},
            "Travel": {"Flight": {"yearly": 2400}, "Hotel": {"yearly": 1200}},
            "Gifts": {"Other": {"yearly": 120}},
        },
    },
    "budget_dashboard.json": {
        "rates_to_usd": {"USD": 1, "GBP": 2},
        "lines": {
            "Insurance": {"group": "Committed", "match": ["Car|Insurance"]},
            "Car": {"group": "Essential", "match": ["Car|*"]},
            "Food": {"group": "Essential", "match": ["Food|Grocery"]},
            "Fun": {"group": "Discretionary", "match": ["Entertainment|Cultural"]},
            "Holidays": {"group": "Yearly pots", "match": ["Travel|*"]},
            "Rest": {"group": "Discretionary", "match": ["*"]},
        },
        "screen": {
            "bills": ["Insurance"],
            "month": [{"line": "Fun", "label": "Going out"}, {"line": "Food", "set_aside": True}],
            "year": [{"line": "Holidays"}],
        },
    },
    "income.json": {"year": 2031, "target": {"saving_rate": 0.2, "lowest_rate": 0.1}, "pay": []},
}


def _write(folder, files=FILES):
    for name, content in files.items():
        (folder / name).write_text(json.dumps(content), encoding="utf-8")
    return folder / "budget.json"


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    return budget.load_plan(_write(tmp_path_factory.mktemp("budget")))


@pytest.fixture
def _month(plan):
    def month(*rows, day=dt.date(2031, 5, 11)):
        return budget.get_month(_transactions(*rows), plan, day)
    return month


def _transactions(*rows):
    columns = ["Date", "Quantity", "FullType", "FullSubType", "MemoMapped", "Asset", "FullMasterType"]
    df = pd.DataFrame([(*row, "USD", "Living")[:7] if len(row) == 5 else row for row in rows], columns=columns)
    return df.assign(Date=pd.to_datetime(df.Date))


def test_the_amounts_add_up_by_line(plan):
    assert {name: sum(months) for name, months in plan["budgets"].items()} == pytest.approx(
        {"Insurance": 1200, "Car": 600, "Food": 2400, "Fun": 1200, "Holidays": 3600, "Rest": 120})
    assert plan["budgets"]["Insurance"] == [0, 0, 0, 0, 600, 0, 0, 0, 0, 0, 600, 0]


def test_the_most_precise_rule_wins(plan):
    spending = budget.get_spending(_transactions(
        ("2031-05-01", -10, "Car", "Insurance", "ACME"),
        ("2031-05-01", -20, "Car", "Repairs", "GARAGE"),
        ("2031-05-01", -30, "Unknown", None, None),
        ("2031-05-01", -40, "Food", "Grocery", "SHOP", "GBP", "Living"),
        ("2031-05-01", 99, "Salary", "Salary", "PAY", "USD", "Income"),
        ("2030-05-01", -50, "Food", "Grocery", "SHOP"),
    ), plan, dt.date(2031, 1, 1))
    assert list(zip(spending.Line, spending.Value)) == [("Insurance", 10), ("Car", 20), ("Rest", 30), ("Food", 80)]


def test_allowance_takes_off_what_went_over_and_not_what_was_saved():
    assert budget.allowance([100] * 12, [0] * 12, 3) == 100  # two cheap months: saved, not carried over
    assert budget.allowance([100] * 12, [210] + [0] * 11, 2) == pytest.approx(90)  # 110 over, on 11 months
    assert budget.allowance([100] * 12, [1300] + [0] * 11, 12) == 0


def test_allowance_of_a_seasonal_budget_stays_within_the_year():
    # 100 over in January: February has nothing to give, so March gives it all
    assert budget.allowance([100, 0, 1100] + [0] * 9, [200] + [0] * 11, 3) == pytest.approx(1000)
    # 110 over: 5 from February, which has no more, and the rest from the ten other months
    assert budget.allowance([100, 5] + [100] * 10, [210] + [0] * 11, 3) == pytest.approx(89.5)


def test_refund_goes_back_to_the_purchase(plan):
    def dates(*rows):
        spending = budget.get_spending(_transactions(*rows), plan, dt.date(2031, 1, 1))
        return budget.refunds_to_purchase(spending).Date.dt.strftime("%m-%d").tolist()

    bought = ("2031-03-10", -80, "Entertainment", "Cultural", "SHOP")
    assert dates(bought, ("2031-04-05", 80, "Entertainment", "Cultural", "SHOP")) == ["03-10", "03-10"]
    assert dates(bought, ("2031-04-05", 81, "Entertainment", "Cultural", "SHOP")) == ["03-10", "04-05"]  # too large
    assert dates(bought, ("2031-04-05", 80, "Entertainment", "Cultural", "OTHER")) == ["03-10", "04-05"]
    assert dates(bought, ("2031-09-05", 80, "Entertainment", "Cultural", "SHOP")) == ["03-10", "09-05"]  # too old
    # two refunds of 50: the purchase of 60 can only take one
    assert dates(bought, ("2031-04-10", -60, "Entertainment", "Cultural", "SHOP"),
                 ("2031-05-05", 50, "Entertainment", "Cultural", "SHOP"),
                 ("2031-05-06", 50, "Entertainment", "Cultural", "SHOP")) == ["03-10", "04-10", "04-10", "03-10"]
    # no shop's name: nothing says that it is the same shop
    assert dates(("2031-03-10", -80, "Unknown", None, None), ("2031-04-05", 80, "Unknown", None, None)) == ["03-10", "04-05"]


def test_transactions_after_today_do_not_count_yet(_month):
    bought = ("2031-05-05", -80, "Entertainment", "Cultural", "SHOP")
    month = _month(bought, ("2031-06-05", 80, "Entertainment", "Cultural", "SHOP"))
    assert month["spent"] == 80 and month["data_to"] == "5 May 2031"


def test_a_january_refund_of_a_december_purchase_stays_in_december(_month):
    month = _month(
        ("2030-12-20", -80, "Entertainment", "Cultural", "SHOP"),
        ("2031-01-10", 80, "Entertainment", "Cultural", "SHOP"),
        day=dt.date(2031, 1, 15),
    )
    assert month["spent"] == 0 and month["left"] == month["flexible"]


def test_month_without_spending_keeps_bills_and_food_aside(_month):
    month = _month(("2031-04-30", -1, "Food", "Grocery", "SHOP"))
    # Insurance 100 (1200 / 12, not the 600 due in May) + Food 200; Car 50 + Fun 100 + Holidays 300 + Rest 10
    assert month["to_come"] == pytest.approx(300)
    assert month["left"] == month["flexible"] == pytest.approx(460)
    assert month["budget"] == pytest.approx(760)
    assert (month["month"], month["days_left"], month["trial"]) == ("May", 20, False)


def test_the_three_parts_add_up_and_a_bill_counts_up_to_its_month(_month):
    month = _month(
        ("2031-05-02", -600, "Car", "Insurance", "ACME"),  # six months at once: one counts
        ("2031-05-03", -250, "Food", "Grocery", "SHOP"),  # 50 over
        ("2031-05-04", -30, "Entertainment", "Cultural", "CINEMA"),
        ("2031-05-05", -20, "Travel", "Hotel", "INN"),
    )
    assert month["bills"] == {"spent": pytest.approx(100), "budget": pytest.approx(100)}
    assert month["spent"] == pytest.approx(400)
    assert month["to_come"] == 0
    assert month["left"] == pytest.approx(460 - 50 - 30 - 20)
    assert month["spent"] + month["to_come"] + month["left"] == pytest.approx(month["budget"])
    assert [(line["label"], line["spent"], line["budget"]) for line in month["lines"]] == [
        ("Going out", 30, pytest.approx(100)), ("Food", 250, pytest.approx(200))]
    assert [(line["label"], line["spent"], line["budget"]) for line in month["year"]] == [("Holidays", 20, 3600)]


def test_overspending_lowers_the_later_months_of_a_line_but_not_below_zero(_month):
    rows = ("2031-01-02", -2000, "Entertainment", "Cultural", "SHOW"),
    fun = _month(*rows, day=dt.date(2031, 12, 1))["lines"][0]
    assert fun["budget"] == 0
    assert _month(*rows, day=dt.date(2032, 1, 1))["trial"]


def test_a_line_to_cut_back_has_a_goal(tmp_path):
    files = copy.deepcopy(FILES)
    files["budget_dashboard.json"]["screen"]["month"][0]["last_year"] = 1500  # the budget is 1200
    files["budget_dashboard.json"]["screen"]["year"][0]["last_year"] = 4800  # 3600
    month = budget.get_month(_transactions(("2031-05-01", -1, "Food", "Grocery", "SHOP")),
                             budget.load_plan(_write(tmp_path, files)), dt.date(2031, 5, 11))
    assert [line["goal"] for line in month["lines"]] == [pytest.approx(0.2), None]
    assert month["year"][0]["goal"] == pytest.approx(0.25)
    assert month["goal_year"] == 2030


@pytest.mark.parametrize("change, message", [
    (lambda files: files["budget_dashboard.json"]["screen"]["month"][0].update(last_year=1200), "last_year"),
    (lambda files: files["budget_dashboard.json"]["screen"]["bills"].append("Nothing"), "Nothing"),
    (lambda files: files["budget_dashboard.json"]["screen"]["bills"].append("Fun"), "listed twice"),
    (lambda files: files["budget_dashboard.json"]["lines"].pop("Rest"), "all the rest"),
    (lambda files: files["budget_dashboard.json"]["lines"]["Fun"]["match"].append("Car|*"), "used twice"),
    (lambda files: files["budget_dashboard.json"]["lines"]["Fun"]["match"].append("Car|Other|word"), "isn't Type"),
    (lambda files: files["budget.json"]["budget"]["Car"]["Fuel"].update(months=[1, 2]), "Car.Fuel"),
    (lambda files: files["income.json"].update(year=2030), "2030"),
])
def test_mistakes_in_the_plan_are_reported(tmp_path, change, message):
    files = copy.deepcopy(FILES)
    change(files)
    with pytest.raises(ValueError, match=message):
        budget.load_plan(_write(tmp_path, files))


def test_an_amount_written_twice_is_reported(tmp_path):
    path = _write(tmp_path)
    path.write_text('{"year": 2031, "budget": {"Car": {"Fuel": {"yearly": 1}, "Fuel": {"yearly": 2}}}}')
    with pytest.raises(ValueError, match="Fuel"):
        budget.load_plan(path)


@pytest.fixture
def client(tmp_path, monkeypatch):
    transactions = _transactions((dt.date.today().isoformat(), -1, "Food", "Grocery", "SHOP"))
    snapshot = SimpleNamespace(
        transformation_manager=SimpleNamespace(data_manager=SimpleNamespace(transactions=transactions)),
        figure_manager=SimpleNamespace(get_saving_ratio=lambda year, include_bonus: float("nan")),
    )
    monkeypatch.setenv("BUDGET_PATH", str(tmp_path / "budget.json"))
    server = Flask(__name__)
    register_tablet(server, SimpleNamespace(current=snapshot))
    return server.test_client()


def test_routes(client, tmp_path):
    page = client.get("/tablet")
    assert page.status_code == 200 and "/tablet/data" in page.text
    assert client.get("/tablet/data").status_code == 503  # no plan yet: the rest of the dashboard works
    _write(tmp_path)  # read without a restart
    answer = client.get("/tablet/data")
    assert answer.status_code == 200
    assert answer.json["saving_rate"] == {"value": None, "target": 0.2, "lowest": 0.1}  # nan isn't valid JSON
    (tmp_path / "income.json").unlink()
    missing = client.get("/tablet/data")
    assert missing.status_code == 503 and "income.json" in missing.text and str(tmp_path) not in missing.text
    (tmp_path / "budget.json").write_text("{")
    broken = client.get("/tablet/data")
    assert broken.status_code == 500 and "JSONDecodeError" not in broken.text
