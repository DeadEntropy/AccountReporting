# coding=utf8
import ast
import configparser
import numpy as np
import pandas as pd
from bkanalysis.config import config_helper as ch


class IatIdentification:
    _use_old = True
    iat_types = ["SA", "IAT", "W_IN", "W_OUT", "SC", "R", "MC", "O", "FR", "TAX", "FPC", "FLC", "FLL", "FSC"]
    iat_full_types = [
        "Savings",
        "Intra-Account Transfert",
        "Wire In",
        "Wire Out",
        "Service Charge",
        "Rent/Mortgage",
        "Others",
        "Tax",
        "Flat Capital",
        "Flat Living Cost",
    ]
    iat_fx_types = ["FX"]
    relative_tolerance: float = 0.0

    def __init__(self, config=None):
        if config is None:
            self.config = configparser.ConfigParser()
            if len(self.config.read(ch.config_source())) != 1:
                raise OSError(f"no config found in {ch.config_source()}")
        else:
            self.config = config

    def map_iat(self, df, iat_value_col="Amount", adjust_dates: bool = False):
        # Ensure columns match the expected structure
        columns_req = ["Currency", "FullType", "Date", "Account"] + [iat_value_col]
        assert all(
            [col_req in df.columns for col_req in columns_req]
        ), f"columns do not match expectation. Expected: {columns_req} but received: {df.columns}"

        if not df.index.is_unique:  # matches are recorded by label (this used to fail midway, on the first shared label)
            raise ValueError("map_iat needs a DataFrame whose index labels are unique")

        # Ensure Date column is in datetime format
        df["Date"] = pd.to_datetime(df["Date"])

        # Create a new column for the offsetting account
        df["FacingAccount"] = None

        # Unmatched rows waiting for their offset, in the order they came: each row is matched with the first one whose
        # amount offsets it (within self.relative_tolerance; 0.0 means exactly) and that is less than 7 days away.
        # With an exact offset, only rows of the opposite amount can match, so the candidates are also kept per amount
        # and only those are scanned (same first match, without comparing every pair). Any other tolerance, or a
        # NaN/infinite amount (which compares differently), scans the whole list.
        df_mini = df[df.FullType.isin(self.iat_full_types)]
        try:
            by_amount = self.relative_tolerance == 0 and bool(np.isfinite(df_mini[iat_value_col].astype(float)).all())
        except (TypeError, ValueError):  # amounts that aren't numbers: the full scan, as before
            by_amount = False

        # A pending row is never matched, so its date and account are those it came with: they are kept with it, and
        # the matches are written once at the end instead of cell by cell.
        pending_by_key = {}
        facing, new_dates = {}, {}
        columns = (df_mini.index, df_mini[iat_value_col], df_mini["Currency"], df_mini["FullType"], df_mini["Date"],
                   df_mini["Account"])
        for i, amount, currency, full_type, date, account in zip(*columns):
            if amount == 0:
                continue
            group_key = (currency, full_type)
            pending = pending_by_key.get((group_key, -amount) if by_amount else group_key, [])
            for entry in pending:
                match_amount, j, match_date, match_account = entry
                if abs(amount + match_amount) > self.relative_tolerance * max(abs(amount), abs(match_amount)):
                    continue
                if abs((date - match_date).days) < 7:
                    facing[i], facing[j] = match_account, account
                    if adjust_dates:
                        new_dates[i] = new_dates[j] = max(match_date, date)
                    pending.remove(entry)
                    break
            else:
                pending_by_key.setdefault((group_key, amount) if by_amount else group_key, []).append(
                    (amount, i, date, account))

        if facing:
            df.loc[list(facing), "FacingAccount"] = list(facing.values())
        if new_dates:
            df.loc[list(new_dates), "Date"] = list(new_dates.values())
        return df

    def map_iat_fx(self, df):
        new_columns = [n.strip() for n in ast.literal_eval(self.config["Mapping"]["new_columns"])]
        assert set(list(df.columns)) == set(new_columns), "columns do not match expectation."

        df["IDX"] = df.index
        df_mini = df[df.Type.str.upper().isin(self.iat_fx_types)][["AccountType", "Currency", "Type", "IDX", "Date", "Account", "Amount"]]
        df_mini["dummy_key"] = 1
        ndf = pd.merge(left=df_mini, right=df_mini, how="inner", on="dummy_key").drop("dummy_key", axis=1)
        out = ndf[
            (abs(ndf.Date_x - ndf.Date_y) < pd.Timedelta(7, "D"))
            & (ndf.Account_x != ndf.Account_y)
            & (ndf.Currency_x != ndf.Currency_y)
            & (ndf.Amount_x != 0)
        ]
        iat_transfers = list(zip(list(out.IDX_x.values), list(out.IDX_y.values)))
        df.drop("IDX", axis=1, inplace=True)

        offsetting_rows = set()
        for dup in iat_transfers:
            offsetting_rows.update(dup)

        for dup in iat_transfers:
            df.at[dup[0], "FacingAccount"] = df.loc[dup[1], "Account"]
            df.at[dup[1], "FacingAccount"] = df.loc[dup[0], "Account"]

        return df
