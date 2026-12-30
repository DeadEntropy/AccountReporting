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

PLAN = {
    "year": 2031,
    "target": {"saving_rate": 0.2, "lowest_rate": 0.1},
    "rates_to_usd": {"USD": 1, "GBP": 2},
    "categories": [
        {"name": "Insurance", "yearly": 1200, "months": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0], "match": ["Car|Other|insur"]},
        {"name": "Car", "yearly": 600, "match": ["Car|*"]},
        {"name": "Food", "yearly": 2400, "match": ["Food|Grocery"]},
        {"name": "Fun", "yearly": 1200, "match": ["Entertainment|Cultural"]},
        {"name": "Holidays", "yearly": 3600, "match": ["Travel|*"]},
        {"name": "Rest", "yearly": 120, "match": ["*"]},
    ],
    "screen": {
        "bills": ["Insurance"],
        "month": [{"category": "Fun", "label": "Going out"}, {"category": "Food", "set_aside": True}],
        "year": [{"category": "Holidays"}],
    },
}


def _transactions(*rows):
    columns = ["Date", "Quantity", "FullType", "FullSubType", "MemoMapped", "Asset", "FullMasterType"]
    df = pd.DataFrame([(*row, "USD", "Living")[:7] if len(row) == 5 else row for row in rows], columns=columns)
    return df.assign(Date=pd.to_datetime(df.Date))


def _month(*rows, day=dt.date(2031, 5, 11), plan=PLAN):
    return budget.get_month(_transactions(*rows), plan, day)


def test_the_most_precise_rule_wins():
    spending = budget.get_spending(_transactions(
        ("2031-05-01", -10, "Car", "Other", "ACME INSURANCE"),
        ("2031-05-01", -20, "Car", "Other", "GARAGE"),
        ("2031-05-01", -30, "Unknown", None, None),
        ("2031-05-01", -40, "Food", "Grocery", "SHOP", "GBP", "Living"),
        ("2031-05-01", 99, "Salary", "Salary", "PAY", "USD", "Income"),
        ("2030-05-01", -50, "Food", "Grocery", "SHOP"),
    ), PLAN, dt.date(2031, 1, 1))
    assert list(zip(spending.Category, spending.Value)) == [("Insurance", 10), ("Car", 20), ("Rest", 30), ("Food", 80)]


def test_allowance_takes_off_what_went_over_and_not_what_was_saved():
    assert budget.allowance([100] * 12, [0] * 12, 3) == 100  # two cheap months: saved, not carried over
    assert budget.allowance([100] * 12, [210] + [0] * 11, 2) == pytest.approx(90)  # 110 over, on 11 months
    assert budget.allowance([100] * 12, [1300] + [0] * 11, 12) == 0


def test_allowance_of_a_seasonal_budget_stays_within_the_year():
    # 100 over in January: February has nothing to give, so March gives it all
    assert budget.allowance([100, 0, 1100] + [0] * 9, [200] + [0] * 11, 3) == pytest.approx(1000)
    # 110 over: 5 from February, which has no more, and the rest from the ten other months
    assert budget.allowance([100, 5] + [100] * 10, [210] + [0] * 11, 3) == pytest.approx(89.5)


def test_refund_goes_back_to_the_purchase():
    def dates(*rows):
        spending = budget.get_spending(_transactions(*rows), PLAN, dt.date(2031, 1, 1))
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


def test_transactions_after_today_do_not_count_yet():
    bought = ("2031-05-05", -80, "Entertainment", "Cultural", "SHOP")
    month = _month(bought, ("2031-06-05", 80, "Entertainment", "Cultural", "SHOP"))
    assert month["spent"] == 80 and month["data_to"] == "5 May 2031"


def test_a_january_refund_of_a_december_purchase_stays_in_december():
    month = _month(
        ("2030-12-20", -80, "Entertainment", "Cultural", "SHOP"),
        ("2031-01-10", 80, "Entertainment", "Cultural", "SHOP"),
        day=dt.date(2031, 1, 15),
    )
    assert month["spent"] == 0 and month["left"] == month["flexible"]


def test_month_without_spending_keeps_bills_and_food_aside():
    month = _month(("2031-04-30", -1, "Food", "Grocery", "SHOP"))
    # Insurance 100 (1200 / 12, not the 600 due in May) + Food 200; Car 50 + Fun 100 + Holidays 300 + Rest 10
    assert month["to_come"] == pytest.approx(300)
    assert month["left"] == month["flexible"] == pytest.approx(460)
    assert month["budget"] == pytest.approx(760)
    assert (month["month"], month["days_left"], month["trial"]) == ("May", 20, False)


def test_the_three_parts_add_up_and_a_bill_counts_up_to_its_month():
    month = _month(
        ("2031-05-02", -600, "Car", "Other", "ACME INSURANCE"),  # six months at once: one counts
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


def test_overspending_lowers_the_later_months_of_a_line_but_not_below_zero():
    rows = ("2031-01-02", -2000, "Entertainment", "Cultural", "SHOW"),
    fun = _month(*rows, day=dt.date(2031, 12, 1))["lines"][0]
    assert fun["budget"] == 0
    assert _month(*rows, day=dt.date(2032, 1, 1))["trial"]


@pytest.mark.parametrize("change, message", [
    (lambda plan: plan["screen"]["bills"].append("Nothing"), "Nothing"),
    (lambda plan: plan["screen"]["bills"].append("Fun"), "twice"),
    (lambda plan: plan["categories"].pop(), "all the rest"),
    (lambda plan: plan["categories"].append(plan["categories"][0]), "used twice"),
])
def test_mistakes_in_the_plan_are_reported(tmp_path, change, message):
    plan = copy.deepcopy(PLAN)
    change(plan)
    (tmp_path / "budget.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=message):
        budget.load_plan(tmp_path / "budget.json")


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
    (tmp_path / "budget.json").write_text(json.dumps(PLAN))  # read without a restart
    answer = client.get("/tablet/data")
    assert answer.status_code == 200
    assert answer.json["saving_rate"] == {"value": None, "target": 0.2, "lowest": 0.1}  # nan isn't valid JSON
    (tmp_path / "budget.json").write_text("{")
    broken = client.get("/tablet/data")
    assert broken.status_code == 500 and "JSONDecodeError" not in broken.text
