# coding=utf8
import configparser

import pandas as pd
import glob
import os
import json
import math
from datetime import datetime
from dateutil.relativedelta import relativedelta

from bkanalysis.transforms.account_transforms import static_data as sd
from bkanalysis.config import config_helper as ch


def can_handle(path_in, config, *args):
    if not path_in.lower().endswith("json"):
        return False
    return True


def load(path_in: str, config, *args):
    if not os.path.exists(path_in):
        raise FileNotFoundError(f"JSON file not found: '{path_in}'.")
    try:
        with open(path_in, "r", encoding="utf-8") as json_file:
            json_obj = json.load(json_file)
    except ValueError as e:
        raise ValueError(f"Failed to deserialise JSON file '{path_in}'") from e

    dfs = []
    for name, data in json_obj.items():
        freq = data["freq"].upper()
        if freq == "MONTHLY":
            start_dt = datetime.strptime(data["start_date"], "%d-%b-%Y")
            end_dt = datetime.strptime(data["end_date"], "%d-%b-%Y")

            date_range = []
            delta = relativedelta(months=1)
            while start_dt < end_dt and start_dt < datetime.now():
                date_range.append(start_dt)
                start_dt += delta
        elif freq == "SINGLE":
            start_dt = datetime.strptime(data["start_date"], "%d-%b-%Y")
            date_range = [start_dt]
        elif freq == "AMORTIZED":
            df_amortized = load_amortized(name, data)
            dfs.append(df_amortized[df_amortized.Date < datetime.now()])
            continue
        else:
            raise Exception("Only Supports Monthly freq, Single payments & Amortized payments.")

        df_temp = pd.DataFrame(columns=sd.target_columns)
        df_temp.Date = date_range
        df_temp.Account = data["account_name"]
        df_temp.Currency = data["currency"]
        df_temp.Amount = data["amount"]
        df_temp.Subcategory = data["subcategory"]
        df_temp.Memo = data["memo"]
        df_temp["AccountType"] = data["account_type"]
        dfs.append(df_temp)

    return pd.concat(dfs).sort_values("Date")


def load_amortized(name: str, data: dict) -> pd.DataFrame:
    """The transactions of an "Amortized" entry (a bill paid once, spread over several months), future ones included.

    - on `payment_date`: +amount, the prepaid balance. With the memo of the real payment (`payment_memo`, default
      `memo`) it gets the same category, so the two cancel out;
    - every month from `start_date` (default `payment_date`): -amount / `months`, the cost. The last one takes the
      rounding difference, so the costs always add up to the bill.

    `start_date` may be before `payment_date`: the balance is then negative (owed) until the bill is paid.

    A negative `amount` spreads money received once (e.g. a pension rollover, earned over the years before): the signs
    are reversed, so the balance is paid out on `payment_date` and an income comes in every month."""
    required = ["account_name", "amount", "months", "payment_date", "memo", "subcategory", "currency", "account_type"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Amortized entry '{name}': missing {', '.join(missing)}")
    amount, months = data["amount"], data["months"]
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount == 0:
        raise ValueError(f"Amortized entry '{name}': amount must be a number other than 0 (the total: "
                         "positive for a bill, negative for money received)")
    if isinstance(months, bool) or not isinstance(months, int) or months < 1:
        raise ValueError(f"Amortized entry '{name}': months must be a whole number, 1 or more")
    try:
        payment_dt = datetime.strptime(data["payment_date"], "%d-%b-%Y")
        start_dt = datetime.strptime(data.get("start_date", data["payment_date"]), "%d-%b-%Y")
    except (TypeError, ValueError) as e:
        raise ValueError(f"Amortized entry '{name}': {e}") from e

    cents = round(amount * 100)
    monthly = abs(cents) // months * (1 if cents > 0 else -1)  # rounded towards 0: the last one keeps the sign
    costs = [monthly] * (months - 1) + [cents - monthly * (months - 1)]

    df = pd.DataFrame(
        {
            "Date": [payment_dt] + [start_dt + relativedelta(months=i) for i in range(months)],
            "Amount": [cents / 100] + [-cost / 100 for cost in costs],
            "Memo": [data.get("payment_memo", data["memo"])] + [data["memo"]] * months,
        }
    )
    df["Account"] = data["account_name"]
    df["Currency"] = data["currency"]
    df["Subcategory"] = data["subcategory"]
    df["AccountType"] = data["account_type"]
    return df[sd.target_columns + ["AccountType"]]


def check_payments(paths, transactions: pd.DataFrame) -> list:
    """What is wrong with the real payments behind the "Amortized" entries of the JSON files `paths`: one message per
    entry whose payment isn't in `transactions` (the processed dataset), or is there under another category. In both
    cases the bill isn't cancelled by its prepaid balance. Messages name the entry only: no memo or amount.

    A payment is a row of the opposite amount, same currency, less than 7 days away (as for transfers), that doesn't
    come from a JSON file (those rows are generated). It backs one entry only: the closest one of the balance's
    category is taken, else the closest. A bill whose payment date is still to come isn't checked."""
    generated = transactions["SourceFile"].fillna("").str.lower().str.endswith(".json")
    category = transactions["Type"].fillna("") + "/" + transactions["SubType"].fillna("")
    problems, taken = [], []
    for path in paths:
        with open(path, "r", encoding="utf-8") as json_file:
            entries = json.load(json_file)
        for name, data in entries.items():
            if data.get("freq", "").upper() != "AMORTIZED":  # a mortgage file's entries have no freq
                continue
            date, amount = load_amortized(name, data)[["Date", "Amount"]].iloc[0]
            if date >= datetime.now():
                continue
            days = (transactions["Date"] - date).abs()
            near = (transactions["Asset"] == data["currency"]) & (days < pd.Timedelta(days=7))
            # not looked up at its own date: matching a transfer moves both rows to the later of their dates
            balance = (
                near
                & (transactions["SourceFile"] == os.path.basename(path))
                & (transactions["Account"] == data["account_name"].strip())
                & ((transactions["Quantity"] - amount).abs() < 0.005)
            )
            payments = near & ~generated & ((transactions["Quantity"] + amount).abs() < 0.005)
            payments &= ~transactions.index.isin(taken)
            if not payments.any():
                problems.append(f"'{name}': no payment of that amount around its payment_date")
                continue
            same = payments & category.isin(category[balance])
            taken.append(days[same if same.any() else payments].idxmin())
            if not same.any():
                problems.append(f"'{name}': its payment has another category (set payment_memo to the payment's memo)")
    return problems
