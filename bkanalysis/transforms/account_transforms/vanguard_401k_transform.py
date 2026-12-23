# coding=utf8
"""Vanguard 401(k): the "Participant Statement Report" CSV downloaded from the Vanguard website.

The file is a report, not a table: summary blocks (balances per source and per fund) come before the transactions, so
the transactions are read from the line that holds exactly the expected columns.

Each transaction gives three rows, so that the dollars are exact and the account holds fund units (valued with the
fund's market price):
- the cash movement, under its own type (contribution, fee, dividend...): the income or the cost;
- the cash and the units of the fund purchase or sale it was used for: the two legs of a transfer.
"""
import csv
import io
import logging

import pandas as pd

from bkanalysis.config.config_helper import parse_list
from bkanalysis.transforms.account_transforms import static_data as sd

log = logging.getLogger(__name__)

_BEGINNING, _ENDING = "Beginning Balance", "Ending Balance"
_UNITS_TOLERANCE = 0.0005  # the statement gives units with 3 decimals


def _find_table(lines, expected_columns):
    """the index of the line that holds exactly the expected columns, or None"""
    for i, line in enumerate(lines):
        if {c.strip() for c in next(csv.reader([line], skipinitialspace=True), [])} == set(expected_columns):
            return i
    return None


def _read_lines(path_in):
    with open(path_in, encoding="utf-8-sig", errors="replace") as f:
        return f.read().splitlines()


def _to_number(values):
    """numbers from the statement's text: "$1,000.00" is 1000.0 and "($10.00)" is -10.0"""
    text = values.str.replace(r"[$,\s]", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(text)


def _read_transactions(path_in, config):
    expected_columns = parse_list(config["expected_columns"])
    lines = _read_lines(path_in)
    start = _find_table(lines, expected_columns)
    assert start is not None, f'Was expecting a line with [{", ".join(expected_columns)}]. (Vanguard 401k)'

    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda column: column.str.strip())
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], format="%m/%d/%Y")
    for column in ("Dollars", "Shares Purchased/Sold", "Total Shares"):
        df[column] = _to_number(df[column])
        if df[column].isna().any():
            raise ValueError(f"{int(df[column].isna().sum())} row(s) without a value in {column}. (Vanguard 401k)")
    return df


def _check_units(df):
    """the units bought and sold must explain each fund's ending balance: otherwise rows are missing or misread"""
    for fund, rows in df.groupby("Fund Name"):
        opening = rows.loc[rows.Type == _BEGINNING, "Total Shares"].sum()
        if opening != 0:
            log.warning("Vanguard 401k: the statement starts with units already held; an earlier one is needed for them")
        ending = rows.loc[rows.Type == _ENDING, "Total Shares"]
        units = opening + rows["Shares Purchased/Sold"].sum()
        if len(ending) != 1 or abs(units - ending.iloc[0]) > _UNITS_TOLERANCE:
            raise ValueError(f"the transactions of {fund} do not add up to its ending balance. (Vanguard 401k)")


def can_handle(path_in, config, *args):
    # the loader passes None when the transform's config section is absent
    if config is None or not path_in.lower().endswith("csv"):
        return False
    return _find_table(_read_lines(path_in), parse_list(config["expected_columns"])) is not None


def load(path_in, config, *args):
    df = _read_transactions(path_in, config)
    _check_units(df)
    df = df[~df.Type.isin([_BEGINNING, _ENDING])]

    symbols = parse_list(config["fund_symbols"], False)
    unknown = sorted(set(df["Fund Name"]) - set(symbols))
    if unknown:
        raise ValueError(f'no symbol in fund_symbols for: {", ".join(unknown)}. (Vanguard 401k)')

    account = config["account_name"]
    trade = df["Shares Purchased/Sold"].map(lambda units: "Purchase" if units > 0 else "Sale")

    def rows(amount, currency, kind):
        return pd.DataFrame(
            {
                "Date": df["Transaction Date"],
                "Account": account,
                "Amount": amount,
                "Subcategory": kind,
                "Memo": account + " " + kind,
                "Currency": currency,
            },
            columns=sd.target_columns,
        )

    df_out = pd.concat(
        [
            rows(df.Dollars, config["currency"], df.Type),
            rows(-df.Dollars, config["currency"], "Fund " + trade),
            rows(df["Shares Purchased/Sold"], df["Fund Name"].map(symbols), "Fund " + trade),
        ]
    )
    df_out = df_out[df_out.Amount != 0].sort_values("Date", ascending=False, kind="stable").reset_index(drop=True)
    df_out["AccountType"] = config["account_type"]

    return df_out
