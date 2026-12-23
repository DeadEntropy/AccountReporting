"""The mortgage rows computed from the loan's terms: the interest is charged on what is really owed."""

import json
from datetime import datetime

import pytest

from bkanalysis.transforms.account_transforms import mortgage_script_transform as mortgage

# 12% a year: 1% a month on what is owed. Monthly payment: 1,028.61
LOAN = {
    "account_name": "MTG",
    "start_date": "1-Jan-2020",
    "currency": "USD",
    "principal": 100000,
    "interest": 0.12,
    "term": 30,
}
PAYMENT = 1028.61


def interests(df):
    return [-x for x in df[df.Memo == "Mortgage Interest"].sort_values("Date").Amount]


def load(tmp_path, *entries):
    path = tmp_path / "mortgages.json"
    path.write_text(json.dumps({f"Loan{i}": {**LOAN, **entry} for i, entry in enumerate(entries)}))
    return mortgage.load(str(path), None)


def test_without_extra_payments_the_interest_follows_the_loan_schedule():
    df = mortgage.get_cashflows({**LOAN, "take_periods": 3})
    owed = [100000, 100000 - (PAYMENT - 1000)]
    owed.append(owed[1] * 1.01 - PAYMENT)
    assert interests(df) == pytest.approx([x * 0.01 for x in owed], abs=0.01)


def test_an_extra_payment_lowers_the_interest_from_the_next_month():
    df = mortgage.get_cashflows({**LOAN, "take_periods": 3, "extra_payments": {"20-Mar-2020": 10000}})
    plain = interests(mortgage.get_cashflows({**LOAN, "take_periods": 3}))
    assert interests(df)[:2] == plain[:2]  # February's and March's payments come before it
    assert interests(df)[2] == pytest.approx(plain[2] - 100, abs=0.01)
    extra = df[(df.Memo == "Loan Payment") & (df.Amount == 10000)]
    assert [f"{date:%Y-%m-%d}" for date in extra.Date] == ["2020-03-20"]


def test_an_entry_continues_from_what_the_previous_one_left_owed(tmp_path):
    split = load(tmp_path, {"take_periods": 2, "overpayment": 5000}, {"skip_periods": 2, "take_periods": 2, "overpayment": 5000})
    whole = load(tmp_path, {"take_periods": 4, "overpayment": 5000})
    assert interests(split) == interests(whole)
    assert interests(whole)[1] == pytest.approx(1000 - (PAYMENT - 1000 + 5000) * 0.01, abs=0.01)


def test_the_order_of_the_entries_in_the_file_does_not_matter(tmp_path):
    first, second = {"take_periods": 2, "overpayment": 5000}, {"skip_periods": 2, "take_periods": 2}
    assert interests(load(tmp_path, second, first)) == interests(load(tmp_path, first, second))


def test_an_extra_payment_at_the_end_of_a_month_is_counted():
    loan = {**LOAN, "start_date": "31-Jan-2020", "take_periods": 3}  # payments on 29-Feb, 31-Mar and 30-Apr
    plain = interests(mortgage.get_cashflows(loan))
    df = mortgage.get_cashflows({**loan, "extra_payments": {"30-Mar-2020": 10000}})
    assert interests(df)[1] == pytest.approx(plain[1] - 100, abs=0.01)


def test_a_loan_paid_off_stops():
    df = mortgage.get_cashflows({**LOAN, "take_periods": 12, "extra_payments": {"20-Mar-2020": 99000}})
    assert len(interests(df)) == 3  # April's payment is what is left
    assert df.Amount.sum() == pytest.approx(100000, abs=0.01)


def test_an_entry_after_the_loan_is_paid_off_has_no_rows(tmp_path):
    paid_off = {"take_periods": 3, "extra_payments": {"20-Mar-2020": 99000}}
    after = {"skip_periods": 3, "take_periods": 2, "include_balance": True}
    assert load(tmp_path, paid_off, after).Amount.sum() == pytest.approx(100000, abs=0.01)


def test_an_extra_payment_is_limited_to_what_is_owed():
    entry = {**LOAN, "take_periods": 5, "include_balance": True, "extra_payments": {"20-Mar-2020": 200000, "20-Apr-2020": 700}}
    df = mortgage.get_cashflows(entry)
    assert df.Amount.sum() == pytest.approx(0, abs=0.01)
    assert 700 not in list(df.Amount)


def test_a_loan_paid_off_stays_paid_off_after_a_gap(tmp_path):
    paid_off = {"take_periods": 3, "extra_payments": {"20-Mar-2020": 200000}}
    after = {"skip_periods": 4, "take_periods": 2, "extra_payments": {"20-Jun-2020": 700}}
    assert load(tmp_path, paid_off, after).Amount.sum() == pytest.approx(100000, abs=0.01)


@pytest.mark.parametrize("skip", [1, 3])
def test_entries_that_do_not_follow_each_other_are_refused(tmp_path, skip):
    with pytest.raises(ValueError, match="must follow each other"):
        load(tmp_path, {"take_periods": 2}, {"skip_periods": skip, "take_periods": 2})


def test_an_entry_not_started_yet_has_no_rows(tmp_path):
    now = {"take_periods": 2}
    assert len(load(tmp_path, now, {"skip_periods": 300, "take_periods": 2})) == len(load(tmp_path, now))


def test_an_entry_beyond_the_term_has_no_rows():
    assert mortgage.get_cashflows({**LOAN, "term": 1, "skip_periods": 24, "take_periods": 2}).empty


def test_two_loans_of_one_account_keep_their_own_balance(tmp_path):
    other = {"principal": 50000, "currency": "EUR"}
    both = load(tmp_path, {"take_periods": 2}, {**other, "take_periods": 2}, {"skip_periods": 2, "take_periods": 2})
    alone = load(tmp_path, {"take_periods": 4})
    assert interests(both[both.Currency == "USD"]) == interests(alone)


def test_the_amounts_are_in_cents():
    df = mortgage.get_cashflows({**LOAN, "take_periods": 3, "overpayment": 0.004, "extra_payments": {"20-Mar-2020": 100.004}})
    assert all(amount == round(amount, 2) for amount in df.Amount)


def test_the_opening_balance_is_what_is_owed_before_the_first_payment():
    first = mortgage.get_cashflows({**LOAN, "take_periods": 2})
    df = mortgage.get_cashflows({**LOAN, "skip_periods": 2, "take_periods": 1, "include_balance": True})
    opening = -df[df.Memo == "Loan Transfer"].Amount.iloc[0]
    assert opening == pytest.approx(100000 - first.Amount.sum(), abs=0.02)
    assert interests(df)[0] == pytest.approx(opening * 0.01, abs=0.01)


def test_the_rows_do_not_depend_on_the_number_of_payments_a_month():
    entry = {**LOAN, "take_periods": 3, "overpayment": 200, "extra_payments": {"20-Mar-2020": 10000}}
    twice = mortgage.get_cashflows({**entry, "payments_per_month": 2})
    assert twice.Amount.sum() == pytest.approx(mortgage.get_cashflows(entry).Amount.sum(), abs=0.01)


@pytest.mark.parametrize(
    ("extra", "message"),
    [({"20-Mar-2020": -1}, "cannot be negative"), ({"20-Mar-2021": 1}, "outside the periods"), ({"20-Jan-2020": 1}, "outside")],
)
def test_a_wrong_extra_payment_is_refused(extra, message):
    with pytest.raises(ValueError, match=message):
        mortgage.get_cashflows({**LOAN, "take_periods": 3, "extra_payments": extra})


def test_an_extra_payment_made_today_is_accepted_and_a_future_one_waits():
    today, later = datetime.now(), datetime(datetime.now().year + 1, 12, 31)
    extra = {f"{today:%d-%b-%Y}": 700, f"{later:%d-%b-%Y}": 900}
    amounts = list(mortgage.get_cashflows({**LOAN, "extra_payments": extra}).Amount)
    assert 700 in amounts and 900 not in amounts
