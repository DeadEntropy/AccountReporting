# coding=utf8

import pandas as pd
import os
import json
from contextlib import contextmanager
from datetime import datetime
from dateutil.relativedelta import relativedelta

from bkanalysis.transforms.account_transforms import static_data as sd

DATE_FORMAT = "%d-%b-%Y"


def can_handle(path_in, config, *args):
    if not path_in.lower().endswith("json"):
        return False
    return True


def _read(path_in: str) -> dict:
    if not os.path.exists(path_in):
        raise FileNotFoundError(f"JSON file not found: '{path_in}'.")
    try:
        with open(path_in, "r", encoding="utf-8") as json_file:
            return json.load(json_file)
    except ValueError as e:
        raise ValueError(f"Failed to deserialise JSON file '{path_in}'") from e


@contextmanager
def _entry(name: str):
    """an error in this entry says which one it is"""
    try:
        yield
    except KeyError as e:
        raise ValueError(f"Entry '{name}': missing {e}") from e
    except (ValueError, TypeError, AttributeError) as e:
        raise ValueError(f"Entry '{name}': {e}") from e


def _to_date(value: str) -> datetime:
    return datetime.strptime(value, DATE_FORMAT)


def amortized_rows(data: dict) -> list:
    """The (date, amount, memo) rows of an "Amortized" entry: a bill paid once, spread over several months.

    - on `payment_date`: +amount, the prepaid balance. With the memo of the real payment (`payment_memo`, default
      `memo`) it gets the same category, so the two cancel out;
    - every month from `start_date` (default `payment_date`): -amount / `months`, the cost. The last one takes the
      rounding difference, so the costs always add up to the bill.

    `start_date` may be before `payment_date`: the balance is then negative (owed) until the bill is paid.
    Every row is returned, future ones included; `load` leaves those out."""
    amount, months = data["amount"], data["months"]
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 < amount < float("inf"):
        raise ValueError("amount must be a positive number (the bill's total)")
    if isinstance(months, bool) or not isinstance(months, int) or months < 1:
        raise ValueError("months must be a whole number, 1 or more")

    payment_date = _to_date(data["payment_date"])
    start_date = _to_date(data["start_date"]) if "start_date" in data else payment_date
    cents = round(amount * 100)
    monthly = cents // months
    costs = [monthly] * (months - 1) + [cents - monthly * (months - 1)]

    rows = [(payment_date, cents / 100, data.get("payment_memo", data["memo"]))]
    # each date counted from the start, so that one starting on the 31st comes back to it after a shorter month
    rows += [(start_date + relativedelta(months=i), -cost / 100, data["memo"]) for i, cost in enumerate(costs)]
    return rows


def _rows(data: dict) -> list:
    """the (date, amount, memo) rows of one entry, up to today"""
    freq = data["freq"].upper()
    now = datetime.now()
    if freq == "MONTHLY":
        date, end_date = _to_date(data["start_date"]), _to_date(data["end_date"])
        rows = []
        while date < end_date and date < now:
            rows.append((date, data["amount"], data["memo"]))
            date += relativedelta(months=1)
        return rows
    if freq == "SINGLE":
        return [(_to_date(data["start_date"]), data["amount"], data["memo"])]
    if freq == "AMORTIZED":
        return [row for row in amortized_rows(data) if row[0] < now]
    raise ValueError("freq must be Monthly, Single or Amortized")


def load(path_in: str, config, *args):
    dfs = []
    for name, data in _read(path_in).items():
        with _entry(name):
            df_temp = pd.DataFrame(_rows(data), columns=["Date", "Amount", "Memo"])
            df_temp["Account"] = data["account_name"]
            df_temp["Currency"] = data["currency"]
            df_temp["Subcategory"] = data["subcategory"]
            df_temp["AccountType"] = data["account_type"]
        dfs.append(df_temp[sd.target_columns + ["AccountType"]])

    # an entry with no row yet would only blur the column types
    dfs = [df for df in dfs if not df.empty] or dfs[:1]
    return pd.concat(dfs).sort_values("Date")


def check_payments(paths, transactions: pd.DataFrame) -> list:
    """What is wrong with the real payments behind the "Amortized" entries of the script files `paths`: one message
    per entry whose payment isn't in `transactions` (the processed dataset), or is there under another category. In
    both cases the bill isn't cancelled by its prepaid balance. Messages name the entry only: no memo or amount.

    A payment is a row of the opposite amount, same currency, less than 7 days away (as for transfers), that doesn't
    come from a JSON file (those rows are generated). It backs one entry only: the closest one of the balance's
    category is taken, else the closest. A bill whose payment date is still to come isn't checked."""
    generated = transactions["SourceFile"].fillna("").str.lower().str.endswith(".json")
    problems, taken = [], set()
    for path in paths:
        for name, data in _read(path).items():
            if data["freq"].upper() != "AMORTIZED":
                continue
            with _entry(name):
                date, amount, _ = amortized_rows(data)[0]
                if date >= datetime.now():
                    continue
                days = (transactions["Date"] - date).abs()
                near = (transactions["Asset"] == data["currency"]) & (days < pd.Timedelta(days=7))
                # not looked up at its own date: matching a transfer moves both rows to the later of their dates
                balance = transactions[
                    near
                    & (transactions["SourceFile"] == os.path.basename(path))
                    & (transactions["Account"] == data["account_name"].strip())
                    & ((transactions["Quantity"] - amount).abs() < 0.005)
                ]
                payments = transactions[near & ~generated & ((transactions["Quantity"] + amount).abs() < 0.005)]
            payments = payments[~payments.index.isin(taken)]
            if payments.empty:
                problems.append(f"'{name}': no payment of that amount around its payment_date")
                continue
            expected = set(_categories(balance))
            same = [category in expected for category in _categories(payments)]
            candidates = payments[same] if any(same) else payments
            taken.add(days[candidates.index].idxmin())
            if not any(same):
                problems.append(f"'{name}': its payment has another category (set payment_memo to the payment's memo)")
    return problems


def _categories(df: pd.DataFrame) -> list:
    return list(zip(df["Type"].fillna(""), df["SubType"].fillna("")))
