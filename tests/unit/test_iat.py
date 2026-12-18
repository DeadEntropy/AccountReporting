"""Tests for inter-account transfer identification."""
import ast
import datetime

import pandas as pd
import pytest

from bkanalysis.process import iat_identification


class TestProcess:
    """Tests for transaction processing."""

    def test_map_iat(self, config, iat_identifier):
        """Verify inter-account transfers are correctly identified and matched."""
        # Create a test dataframe with required columns
        df = pd.DataFrame(columns=[n.strip() for n in ast.literal_eval(config["Mapping"]["new_columns"])])

        df["Account"] = ["account1", "account2", "account1"]
        df["Memo"] = ["memo"] * 3
        df["AccountType"] = ["account_type"] * 3
        df["Currency"] = ["CCY"] * 3
        df["Type"] = ["IAT"] * 3
        df["FullType"] = ["Intra-Account Transfert"] * 3
        df["Amount"] = [100, -100, 200]
        df["Date"] = datetime.datetime(2020, 10, 15)
        df.fillna("", inplace=True)

        # Process and verify matching
        df_out = iat_identifier.map_iat(df)
        assert df_out.FacingAccount[0] == "account2", "Intra-Account Transfer not correctly identified."
        assert df_out.FacingAccount[1] == "account1", "Intra-Account Transfer not correctly identified."


def _reference_map_iat(df, full_types, tolerance=0.0, adjust_dates=False):
    """map_iat as it was before candidates were kept per amount: every pending row is compared."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["FacingAccount"] = None
    pending = {}
    for i, row in df[df.FullType.isin(full_types)].iterrows():
        amount = row["Amount"]
        if amount == 0:
            continue
        key = (row["Currency"], row["FullType"])
        for entry in pending.get(key, []):
            match_amount, j = entry
            if abs(amount + match_amount) > tolerance * max(abs(amount), abs(match_amount)):
                continue
            if abs((row["Date"] - df.loc[j, "Date"]).days) < 7 and df.loc[j, "FacingAccount"] is None:
                df.loc[i, "FacingAccount"] = df.loc[j, "Account"]
                df.loc[j, "FacingAccount"] = row["Account"]
                if adjust_dates:
                    date = max(df.loc[j, "Date"], row["Date"])
                    df.loc[j, "Date"] = date
                    df.loc[i, "Date"] = date
                pending[key].remove(entry)
                break
        else:
            pending.setdefault(key, []).append((amount, i))
    return df


def _random_transfers(seed, n=600):
    """Made-up transfers with many repeated amounts, so rows compete for the same offset."""
    import numpy as np

    rng = np.random.default_rng(seed)
    amounts = rng.choice([25.0, 50.0, 100.0, 99.99, 1200.0, 0.0], n) * rng.choice([1, -1], n)
    return pd.DataFrame({
        "Account": rng.choice(["a", "b", "c", "d"], n),
        "Currency": rng.choice(["USD", "GBP"], n),
        "FullType": rng.choice(["Intra-Account Transfert", "Savings", "Groceries"], n),
        "Amount": amounts,
        "Date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D"),
    })


class TestMatchingByAmount:
    """Candidates kept per amount must pick exactly the matches the full comparison picked."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("adjust_dates", [False, True])
    def test_same_matches_as_comparing_every_pair(self, iat_identifier, seed, adjust_dates):
        df = _random_transfers(seed)
        expected = _reference_map_iat(df, iat_identifier.iat_full_types, adjust_dates=adjust_dates)
        result = iat_identifier.map_iat(df.copy(), adjust_dates=adjust_dates)
        assert result["FacingAccount"].notna().sum() > 50  # the data does exercise matching
        pd.testing.assert_frame_equal(result, expected)

    def test_a_nan_amount_keeps_the_full_comparison(self, iat_identifier):
        df = _random_transfers(3, n=200)
        df.loc[5, "Amount"] = float("nan")
        expected = _reference_map_iat(df, iat_identifier.iat_full_types)
        pd.testing.assert_frame_equal(iat_identifier.map_iat(df.copy()), expected)

    def test_a_tolerance_keeps_the_full_comparison(self, iat_identifier, monkeypatch):
        monkeypatch.setattr(iat_identifier, "relative_tolerance", 0.01)
        df = _random_transfers(4, n=300)
        df.loc[df.Amount == 99.99, "Amount"] = 100.5  # offsets 100.0 within 1%
        expected = _reference_map_iat(df, iat_identifier.iat_full_types, tolerance=0.01)
        pd.testing.assert_frame_equal(iat_identifier.map_iat(df.copy()), expected)

    def test_repeated_index_labels_are_refused(self, iat_identifier):
        df = _random_transfers(5, n=20)
        df.index = [k // 2 for k in range(len(df))]  # each label on two rows
        with pytest.raises(ValueError, match="unique"):
            iat_identifier.map_iat(df)
