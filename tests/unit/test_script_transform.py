"""The entries of scripts.json: Monthly, Single and Amortized. Made-up data."""

import json
import logging
from datetime import datetime

import pandas as pd
import pytest

from bkanalysis.managers.data_manager import DataManager
from bkanalysis.process.iat_identification import IatIdentification
from bkanalysis.transforms.account_transforms import script_transform
from tests.unit import test_plaid_merge as merge_tests

lake_config = merge_tests.lake_config
plaid_folder = merge_tests.plaid_folder

BASE = {"account_name": "Prepaid - Bill", "subcategory": "Amortization", "account_type": "illiquid", "currency": "USD"}


@pytest.fixture(autouse=True)
def _no_data_root(monkeypatch):
    monkeypatch.delenv("BK_DATA_ROOT", raising=False)


@pytest.fixture
def today(monkeypatch):
    """freezes `datetime.now()` in the transform; call it with the day"""

    def freeze(year, month, day):
        class Frozen(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(year, month, day, 12)

        monkeypatch.setattr(script_transform, "datetime", Frozen)

    return freeze


def amortized(**changes):
    entry = {**BASE, "freq": "Amortized", "amount": 100.0, "months": 3, "payment_date": "15-Nov-2025", "memo": "BILL", **changes}
    return {key: value for key, value in entry.items() if value is not None}


def write(folder, **entries):
    path = folder / "scripts.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return str(path)


def load(folder, **entries):
    return script_transform.load(write(folder, **entries), None)


def dates(df):
    return [d.strftime("%Y-%m-%d") for d in df.Date]


class TestExistingEntries:
    def test_monthly_leaves_out_the_end_date(self, tmp_path):
        df = load(tmp_path, a={**BASE, "freq": "Monthly", "start_date": "01-Jan-2025", "end_date": "01-Mar-2025",
                               "amount": -5, "memo": "M"})
        assert dates(df) == ["2025-01-01", "2025-02-01"]
        assert list(df.Amount) == [-5, -5]
        assert set(df.Account) == {"Prepaid - Bill"} and set(df.AccountType) == {"illiquid"}

    def test_monthly_stops_today(self, tmp_path, today):
        today(2025, 2, 1)
        df = load(tmp_path, a={**BASE, "freq": "Monthly", "start_date": "01-Jan-2025", "end_date": "01-Jan-2026",
                               "amount": -5, "memo": "M"})
        assert dates(df) == ["2025-01-01", "2025-02-01"]

    def test_single(self, tmp_path):
        df = load(tmp_path, a={**BASE, "freq": "Single", "start_date": "26-Feb-2024", "amount": 15, "memo": "S"})
        assert dates(df) == ["2024-02-26"] and list(df.Amount) == [15]

    def test_unknown_freq(self, tmp_path):
        with pytest.raises(Exception, match="Amortized"):
            load(tmp_path, a={**BASE, "freq": "Weekly"})


class TestAmortized:
    def test_balance_then_costs_that_add_up_to_the_bill(self, tmp_path):
        df = load(tmp_path, a=amortized())
        assert sorted(zip(dates(df), df.Amount)) == [
            ("2025-11-15", -33.33), ("2025-11-15", 100.0), ("2025-12-15", -33.33), ("2026-01-15", -33.34)]
        assert round(df.Amount.sum(), 2) == 0
        assert set(df.Memo) == {"BILL"}

    @pytest.mark.parametrize("amount, months", [(100, 3), (1234.56, 12), (0.05, 12), (19.99, 7), (500, 1)])
    def test_always_adds_up(self, amount, months):
        df = script_transform.load_amortized("a", amortized(amount=amount, months=months))
        assert len(df) == months + 1
        assert round(df.Amount.sum(), 2) == 0

    def test_costs_may_start_before_the_payment(self, tmp_path, today):
        entry = amortized(start_date="01-Sep-2025")
        today(2025, 10, 20)
        assert dates(load(tmp_path, a=entry)) == ["2025-09-01", "2025-10-01"]
        today(2025, 11, 15)
        df = load(tmp_path, a=entry)
        assert dates(df) == ["2025-09-01", "2025-10-01", "2025-11-01", "2025-11-15"]
        assert round(df.Amount.sum(), 2) == 0

    def test_end_of_month_dates_come_back_to_the_31st(self):
        df = script_transform.load_amortized("a", amortized(start_date="31-Jan-2025", months=3))
        assert [d.strftime("%m-%d") for d in df.Date[1:]] == ["01-31", "02-28", "03-31"]

    def test_payment_memo_is_for_the_balance_only(self, tmp_path):
        df = load(tmp_path, a=amortized(payment_memo="BILL SETUP"))
        assert set(df[df.Amount > 0].Memo) == {"BILL SETUP"} and set(df[df.Amount < 0].Memo) == {"BILL"}

    def test_nothing_yet(self, tmp_path, today):
        today(2025, 1, 1)
        assert load(tmp_path, a=amortized()).empty
        single = {**BASE, "freq": "Single", "start_date": "26-Feb-2024", "amount": 15, "memo": "S"}
        assert len(load(tmp_path, a=amortized(), b=single)) == 1

    @pytest.mark.parametrize("changes, message", [
        ({"amount": None}, "missing amount"),
        ({"months": None}, "missing months"),
        ({"currency": None}, "missing currency"),
        ({"payment_date": "31-Feb-2025"}, "day"),
        ({"start_date": "2025-01-01"}, "does not match"),
        ({"amount": 0}, "other than 0"),
        ({"amount": "100"}, "other than 0"),
        ({"amount": float("nan")}, "other than 0"),
        ({"amount": float("-inf")}, "other than 0"),
        ({"months": 0}, "whole number"),
        ({"months": 1.5}, "whole number"),
    ])
    def test_invalid_entries_are_named(self, tmp_path, changes, message):
        with pytest.raises(ValueError, match=f"'my bill'.*{message}"):
            load(tmp_path, **{"my bill": amortized(**changes)})


class TestAmortizedIncome:
    """a negative amount: money received once, spread over the months it was earned in"""

    ENTRY = {"amount": -100.0, "start_date": "15-Jan-2025", "memo": "CONTRIBUTIONS", "payment_memo": "ROLLOVER"}

    def test_income_every_month_then_the_balance_leaves(self, tmp_path):
        df = load(tmp_path, a=amortized(**self.ENTRY))
        assert dates(df) == ["2025-01-15", "2025-02-15", "2025-03-15", "2025-11-15"]
        assert list(df.Memo) == ["CONTRIBUTIONS"] * 3 + ["ROLLOVER"]
        assert list(df.Amount) == [33.33, 33.33, 33.34, -100.0]
        assert df.Amount.sum() == pytest.approx(0)

    def test_rounding_never_turns_a_month_into_a_cost(self):
        df = script_transform.load_amortized("a", amortized(**{**self.ENTRY, "amount": -1.0, "months": 24}))
        assert (df.Amount.iloc[1:] > 0).all()
        assert df.Amount.sum() == pytest.approx(0)

    @pytest.mark.parametrize("received, problems", [(100.0, 0), (-100.0, 1)])
    def test_checked_against_the_money_received(self, tmp_path, received, problems):
        rows = [("Prepaid - Bill", -100.0, "scripts.json"), ("401k", received, "bank.csv")]
        df = pd.DataFrame(rows, columns=["Account", "Quantity", "SourceFile"])
        df = df.assign(Date=pd.Timestamp(2025, 11, 15), Asset="USD", Type="IAT", SubType="IAT")
        path = write(tmp_path, a=amortized(**self.ENTRY))
        assert len(script_transform.check_payments([path], df)) == problems


class TestCheckPayments:
    def dataset(self, *payments, balance=("2025-11-15", "TAX")):
        rows = [(balance[0], "Prepaid - Bill", "USD", 100.0, balance[1], "P", "scripts.json")]
        rows += [payment if len(payment) == 7 else (*payment, "bank.csv") for payment in payments]
        df = pd.DataFrame(rows, columns=["Date", "Account", "Asset", "Quantity", "Type", "SubType", "SourceFile"])
        return df.assign(Date=pd.to_datetime(df.Date))

    def check(self, folder, *payments, entries=None, **kwargs):
        path = write(folder, **(entries or {"bill": amortized()}))
        return script_transform.check_payments([path], self.dataset(*payments, **kwargs))

    def test_found_within_a_week(self, tmp_path):
        assert self.check(tmp_path, ("2025-11-18", "Bank", "USD", -100.0, "TAX", "P")) == []

    def test_a_balance_moved_to_the_payment_date_by_transfer_matching(self, tmp_path):
        payment = ("2025-11-18", "Bank", "USD", -100.0, "TAX", "P")
        assert self.check(tmp_path, payment, balance=("2025-11-18", "TAX")) == []

    def test_spaces_around_the_account_name(self, tmp_path):
        entries = {"bill": amortized(account_name="Prepaid - Bill ")}
        assert self.check(tmp_path, ("2025-11-15", "Bank", "USD", -100.0, "TAX", "P"), entries=entries) == []

    def test_a_generated_cost_is_not_a_payment(self, tmp_path):
        (problem,) = self.check(tmp_path, ("2025-11-15", "Prepaid - Other", "USD", -100.0, "TAX", "P", "scripts.json"))
        assert problem.startswith("'bill': no payment")

    def test_a_payment_backs_one_entry_only(self, tmp_path):
        entries = {"one": amortized(), "two": amortized()}
        payment = ("2025-11-15", "Bank", "USD", -100.0, "TAX", "P")
        (problem,) = self.check(tmp_path, payment, entries=entries)
        assert problem.startswith("'two': no payment")
        assert self.check(tmp_path, payment, payment, entries=entries) == []

    def test_an_unrelated_payment_of_another_category_is_passed_over(self, tmp_path):
        assert self.check(tmp_path, ("2025-11-15", "Bank", "USD", -100.0, "FOOD", "X"),
                          ("2025-11-17", "Bank", "USD", -100.0, "TAX", "P")) == []

    @pytest.mark.parametrize("payment", [
        ("2025-11-22", "Bank", "USD", -100.0, "TAX", "P"),  # a week later
        ("2025-11-15", "Bank", "USD", -100.01, "TAX", "P"),
        ("2025-11-15", "Bank", "GBP", -100.0, "TAX", "P"),
    ])
    def test_not_found(self, tmp_path, payment):
        (problem,) = self.check(tmp_path, payment)
        assert problem.startswith("'bill': no payment")

    def test_another_category(self, tmp_path):
        (problem,) = self.check(tmp_path, ("2025-11-15", "Bank", "USD", -100.0, "IAT", "IAT"))
        assert "another category" in problem

    def test_uncategorised_on_both_sides_is_the_same(self, tmp_path):
        assert self.check(tmp_path, ("2025-11-15", "Bank", "USD", -100.0, None, "P"), balance=("2025-11-15", None)) == []

    def test_a_payment_still_to_come_is_not_checked(self, tmp_path, today):
        today(2025, 11, 1)
        assert self.check(tmp_path) == []


class TestBuild:
    """Through DataManager, next to the statement holding MERCHANT2, -7.50 on 2026-10-15."""

    def build(self, config, tmp_path, caplog, **changes):
        entry = amortized(amount=7.5, months=3, start_date="01-Jan-2025", payment_date="15-Oct-2026", memo="MERCHANT2", **changes)
        write(tmp_path / "Lake", bill=entry)
        dm = DataManager(config, interactive=False)
        with caplog.at_level(logging.WARNING, logger="bkanalysis"):
            dm.load_data_from_disk()
        return dm.transactions, [r.getMessage() for r in caplog.records if "Amortized" in r.getMessage()]

    def test_a_mortgage_file_is_ignored(self, tmp_path):
        mortgage = {"account_name": "MTG", "currency": "USD", "start_date": "01-Jan-2026", "interest": 0.03, "term": 25,
                    "principal": 1000}
        path = tmp_path / "mortgage.json"
        path.write_text(json.dumps({"home": mortgage}))
        assert script_transform.check_payments([str(path)], TestCheckPayments().dataset()) == []

    @pytest.fixture(autouse=True)
    def _today(self, today):
        today(2026, 11, 5)

    def test_the_balance_cancels_the_payment(self, lake_config, tmp_path, caplog):
        df, warnings = self.build(lake_config, tmp_path, caplog)
        assert warnings == []
        paid = df[(df.MemoMapped == df[df.Memo == "MERCHANT2"].MemoMapped.iloc[0]) & (df.Date == "2026-10-15")]
        assert sorted(paid.Quantity) == [-7.5, 7.5]
        assert paid.Type.nunique() == 1
        assert df[df.Account == "Prepaid - Bill"].Quantity.sum() == pytest.approx(0)

    def test_a_wrong_amount_is_reported_without_it(self, lake_config, tmp_path, caplog):
        lake = tmp_path / "Lake" / "statement.csv"
        lake.write_text(lake.read_text().replace("-7.5", "-8.5"))
        _, warnings = self.build(lake_config, tmp_path, caplog)
        assert len(warnings) == 1 and "'bill': no payment" in warnings[0]
        assert "7.5" not in warnings[0] and "MERCHANT" not in warnings[0]

    def test_without_json_nothing_is_checked(self, lake_config, tmp_path, caplog):
        write(tmp_path / "Lake", bill=amortized())
        dm = DataManager(lake_config, interactive=False)
        dm.include_json = False
        dm.load_data_from_disk()
        assert not [r for r in caplog.records if "Amortized" in r.getMessage()]

    def test_a_transfer_paid_days_later_gives_no_warning(self, lake_config, tmp_path, caplog, monkeypatch):
        """through the real matching, which moves the balance to the payment's date"""
        monkeypatch.setattr(IatIdentification, "iat_full_types", ["FOOD"])
        write(tmp_path / "Lake", bill=amortized(amount=7.5, start_date="01-Jan-2025", payment_date="12-Oct-2026", memo="MERCHANT2"))
        dm = DataManager(lake_config, interactive=False)
        dm.load_data_from_disk()
        balance = dm.transactions[(dm.transactions.Account == "Prepaid - Bill") & (dm.transactions.Quantity > 0)]
        assert list(balance.Date.dt.strftime("%Y-%m-%d")) == ["2026-10-15"]
        assert not [r for r in caplog.records if "Amortized" in r.getMessage()]

    def test_a_script_the_interactive_load_skipped_does_not_stop_it(self, lake_config, tmp_path, caplog):
        (tmp_path / "Lake" / "broken.json").write_text("{not json")
        dm = DataManager(lake_config)
        dm.load_data_from_disk()
        assert len(dm.transactions) == 4
        assert not [r for r in caplog.records if "Amortized" in r.getMessage()]

    def test_a_failed_check_keeps_the_data(self, lake_config, tmp_path, caplog, monkeypatch):
        def replaced(*_args):
            raise ValueError("secret detail")

        monkeypatch.setattr(script_transform, "check_payments", replaced)
        df, warnings = self.build(lake_config, tmp_path, caplog)
        assert len(df) and warnings == ["Amortized entries not checked: ValueError"]
