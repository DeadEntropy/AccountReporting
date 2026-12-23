# coding=utf8
import configparser

import pandas as pd
import glob
import os
import json
from datetime import datetime
from dateutil.relativedelta import relativedelta

from mortgage import Loan

from bkanalysis.transforms.account_transforms import static_data as sd
from bkanalysis.config import config_helper as ch


def _read_json(path_in: str):
    if not os.path.exists(path_in):
        raise FileNotFoundError(f"JSON file not found: '{path_in}'.")
    with open(path_in, "r", encoding="utf-8") as json_file:
        return json.load(json_file)


def can_handle(path_in, config, *args):
    if not path_in.lower().endswith("json"):
        return False

    try:
        json_obj = _read_json(path_in)
    except (OSError, ValueError):
        return False

    if not isinstance(json_obj, dict) or not json_obj:
        return False
    first_entry = next(iter(json_obj.values()))
    return isinstance(first_entry, dict) and "interest" in first_entry


def load(path_in: str, config, *args):
    try:
        json_obj = _read_json(path_in)
    except ValueError as e:
        raise ValueError(f"Failed to deserialise JSON file '{path_in}'") from e

    dfs = []
    balances = {}
    # by period, whatever their order in the file: an entry starts from what the previous one left owed
    for data in sorted(json_obj.values(), key=lambda entry: entry.get("skip_periods", 0)):
        dfs.append(get_cashflows(data, balances))

    return pd.concat(dfs).sort_values("Date")


def get_cashflows(data, balances=None):
    """The rows of one entry. The interest is charged on what is really owed, after the overpayments and the
    `extra_payments` ({"20-Mar-2020": 10000}: one-off repayments of principal, on top of the monthly payments).
    `balances` carries the next period and what is owed from an entry to the one that continues the same loan."""
    balances = {} if balances is None else balances
    start_date = datetime.strptime(data["start_date"], "%d-%b-%Y")
    interest = data["interest"]
    term = data["term"]
    principal = data["principal"]
    escrow = data["escrow"] if "escrow" in data else 0
    if escrow < 0:
        raise ValueError(f"Mortgage escrow cannot be negative: {escrow}.")
    account_name = data["account_name"]
    currency = data["currency"]
    include_balance = data["include_balance"] if "include_balance" in data else False
    overpayment = data["overpayment"] if "overpayment" in data else 0
    if overpayment < 0:
        raise ValueError(f"Mortgage Overpayment cannot be negative: {overpayment}.")
    extra_payments = {datetime.strptime(date, "%d-%b-%Y"): amount for date, amount in data.get("extra_payments", {}).items()}
    if any(amount < 0 for amount in extra_payments.values()):
        raise ValueError(f"Mortgage extra payments cannot be negative: {data['extra_payments']}.")
    # in cents, like what is owed
    overpayment = round(overpayment, 2)
    extra_payments = {day: round(float(amount), 2) for day, amount in sorted(extra_payments.items())}
    payments_per_month = data["payments_per_month"] if "payments_per_month" in data else 1

    days_alive = (datetime.now() - start_date).days
    months_alive = int(days_alive / (365.25 / 12))

    skip_periods = data["skip_periods"] + 1 if "skip_periods" in data else 1
    take_periods = data["take_periods"] if "take_periods" in data else months_alive + 1
    last_period = min(months_alive + 1, skip_periods + take_periods)

    loan = Loan(principal=principal, interest=interest, term=term)

    # an entry without take_periods has no end: a payment made today may come before its month is counted in last_period
    first_day = start_date + relativedelta(months=skip_periods)
    end = start_date + relativedelta(months=skip_periods + take_periods) if "take_periods" in data else datetime.max
    outside = [date for date in extra_payments if not first_day <= date < end]
    if outside:
        raise ValueError(f"Mortgage extra payments outside the periods of their entry: {[f'{d:%d-%b-%Y}' for d in outside]}.")

    # what is owed before the first payment of this entry
    loan_key = (account_name, currency, start_date, principal)
    started = last_period > skip_periods
    if loan_key in balances:
        next_period, opening_balance = balances[loan_key]
        if started and opening_balance > 0 and next_period != skip_periods:
            raise ValueError(
                f"Mortgage entries of '{account_name}' must follow each other: one stops after {next_period - 1} periods, "
                f"the next one skips {skip_periods - 1}."
            )
    else:
        schedule = loan.schedule()
        opening_balance = float(schedule[skip_periods - 1].balance) if skip_periods <= len(schedule) else 0
    balance = opening_balance
    repayments = {}  # the extra payments, limited to what is owed

    def repay(owed, until):
        for day, amount in extra_payments.items():
            if day < until and day not in repayments:
                repayments[day] = min(amount, owed)
                owed = round(owed - repayments[day], 2)
        return owed

    dates, payments, interests = [], [], []
    for i in range(skip_periods, last_period):
        if balance <= 0:  # paid off
            break
        date = start_date + relativedelta(months=i)
        charged = round(balance * interest / 12, 2)
        paid = round(min(float(loan.monthly_payment) + overpayment, balance + charged), 2)
        balance = repay(round(balance + charged - paid, 2), start_date + relativedelta(months=i + 1))
        dates.append(date)
        payments.append(paid + escrow)
        interests.append(-charged)
    if started:
        balances[loan_key] = (last_period, balance)
    repay(balance, datetime.max)  # those of a month that is not counted yet
    repayments = {day: amount for day, amount in repayments.items() if amount > 0}

    if payments_per_month > 1:
        dates = [x for y in [[d, d + relativedelta(weeks=2)] for d in dates] for x in y]
        payments = [x for y in [[p / 2, p / 2] for p in payments] for x in y]
        interests = [x for y in [[i / 2, i / 2] for i in interests] for x in y]

    df_balance = pd.DataFrame(columns=["Date", "Account", "Currency", "Amount", "Subcategory", "Memo", "AccountType"])
    if include_balance and dates:  # no dates: not started yet, or already paid off
        df_balance.Date = [dates[0]]
        df_balance.Account = account_name
        df_balance.Currency = currency
        df_balance.Amount = -round(opening_balance, 2)
        df_balance.Subcategory = "Transfer"
        df_balance.Memo = "Loan Transfer"
        df_balance["AccountType"] = "mortgage"

    df_payment = pd.DataFrame(columns=["Date", "Account", "Currency", "Amount", "Subcategory", "Memo", "AccountType"])
    df_payment.Date = dates
    df_payment.Account = account_name
    df_payment.Currency = currency
    df_payment.Amount = payments
    df_payment.Subcategory = "Payments"
    df_payment.Memo = "Loan Payment"
    df_payment["AccountType"] = "mortgage"

    df_extra = pd.DataFrame(columns=["Date", "Account", "Currency", "Amount", "Subcategory", "Memo", "AccountType"])
    if repayments:
        df_extra.Date = list(repayments)
        df_extra.Account = account_name
        df_extra.Currency = currency
        df_extra.Amount = list(repayments.values())
        df_extra.Subcategory = "Payments"
        df_extra.Memo = "Loan Payment"
        df_extra["AccountType"] = "mortgage"

    df_interest = pd.DataFrame(columns=["Date", "Account", "Currency", "Amount", "Subcategory", "Memo", "AccountType"])
    df_interest.Date = dates
    df_interest.Account = account_name
    df_interest.Currency = currency
    df_interest.Amount = interests
    df_interest.Subcategory = "Interest"
    df_interest.Memo = "Mortgage Interest"
    df_interest["AccountType"] = "mortgage"

    df_escrow = pd.DataFrame(columns=["Date", "Account", "Currency", "Amount", "Subcategory", "Memo", "AccountType"])
    if escrow != 0:
        df_escrow.Date = dates
        df_escrow.Account = account_name
        df_escrow.Currency = currency
        df_escrow.Amount = -escrow / payments_per_month
        df_escrow.Subcategory = "Escrow"
        df_escrow.Memo = "Mortgage Escrow - Flood Insurance"
        df_escrow["AccountType"] = "mortgage"

    frames = [df for df in [df_balance, df_payment, df_extra, df_interest, df_escrow] if len(df) > 0]
    if not frames:
        return df_payment
    df_mtg = pd.concat(frames, axis=0)
    return df_mtg[df_mtg.Date <= datetime.now()]
