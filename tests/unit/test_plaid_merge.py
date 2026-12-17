"""bkanalysis.transforms.plaid.merge_plaid: statements + Plaid source, Plaid only after each account's last statement
row; and DataManager loading both.

All data here is made up."""

import configparser
import logging

import pandas as pd
import pytest

from bkanalysis.managers.data_manager import DataManager
from bkanalysis.transforms.plaid import merge_plaid, raw_files, transform_plaid
from tests.unit.test_plaid_transform import txn, write_fetch

ACCOUNTS_CONFIG = ("{'bank-a:1234': ('Bank A Credit 1234', 'credit'),"
                   " 'bank-a:5678': ('Bank A Checking 5678', 'liquid'),"
                   " 'bank-b:4321': ('Bank B Credit 4321', 'credit')}")
BANK_B_ACCOUNTS = [{"account_id": "acc-b", "mask": "4321", "name": "Card B", "type": "credit"}]


def rows(*specs):
    """Standard rows from (date, account, amount, memo) tuples."""
    df = pd.DataFrame([{"Date": pd.Timestamp(d), "Account": a, "Amount": amt, "Subcategory": "", "Memo": m,
                        "Currency": "USD", "AccountType": "credit", "SourceFile": "statement.csv"}
                       for d, a, amt, m in specs])
    return df


def plaid_rows(*specs):
    df = rows(*specs)
    df["TransactionId"] = [f"t{i}" for i in range(len(df))]
    df["SourceFile"] = "plaid/bank-a/20261201T050000Z"
    return df


def memos(df):
    return sorted(df.Memo)


class TestMerge:
    def test_plaid_added_only_after_the_last_statement_row(self):
        statements = rows(("2026-10-20", "Card", -10.0, "S1"), ("2026-10-28", "Card", -20.0, "S2"))
        plaid = plaid_rows(("2026-10-20", "Card", -10.0, "P-old"),  # in the statements
                           ("2026-10-28", "Card", -20.0, "P-same-day"),  # on the last statement day: dropped
                           ("2026-10-29", "Card", -30.0, "P-new"),
                           ("2026-11-05", "Card", -40.0, "P-newer"))
        df = merge_plaid.merge(statements, plaid)
        assert memos(df) == ["P-new", "P-newer", "S1", "S2"]

    def test_each_account_has_its_own_cutoff(self):
        statements = rows(("2026-10-28", "Card", -1.0, "S-card"), ("2026-09-30", "Checking", -1.0, "S-chk"))
        plaid = plaid_rows(("2026-10-15", "Card", -2.0, "P-card-old"),
                           ("2026-10-15", "Checking", -2.0, "P-chk-new"),
                           ("2026-10-29", "Card", -2.0, "P-card-new"))
        df = merge_plaid.merge(statements, plaid)
        assert memos(df) == ["P-card-new", "P-chk-new", "S-card", "S-chk"]

    def test_statement_accounts_without_plaid_are_unchanged(self):
        statements = rows(("2026-10-28", "Card", -1.0, "S-card"), ("2020-01-01", "Old bank", -5.0, "S-old"))
        plaid = plaid_rows(("2026-10-29", "Card", -2.0, "P-card"))
        df = merge_plaid.merge(statements, plaid)
        assert memos(df) == ["P-card", "S-card", "S-old"]

    def test_account_without_statements_takes_every_plaid_row_with_a_warning(self, caplog):
        statements = rows(("2026-10-28", "Card", -1.0, "S-card"))
        plaid = plaid_rows(("2025-01-01", "New card", -2.0, "P1"), ("2026-11-01", "New card", -3.0, "P2"))
        with caplog.at_level(logging.WARNING, logger=merge_plaid.__name__):
            df = merge_plaid.merge(statements, plaid)
        assert memos(df) == ["P1", "P2", "S-card"]
        assert "New card: no statement rows, all 2 Plaid rows used" in caplog.text

    def test_no_statements_at_all(self):
        plaid = plaid_rows(("2026-11-01", "Card", -3.0, "P1"))
        assert memos(merge_plaid.merge(None, plaid)) == ["P1"]
        assert memos(merge_plaid.merge(rows(), plaid)) == ["P1"]

    def test_no_plaid_rows_returns_the_statements(self):
        statements = rows(("2026-10-28", "Card", -1.0, "S-card"))
        df = merge_plaid.merge(statements, merge_plaid._empty_plaid())
        pd.testing.assert_frame_equal(df, statements)

    def test_nothing_new_returns_the_statements(self):
        statements = rows(("2026-10-28", "Card", -1.0, "S-card"))
        df = merge_plaid.merge(statements, plaid_rows(("2026-10-01", "Card", -1.0, "P-old")))
        assert memos(df) == ["S-card"]

    def test_sorted_newest_first_with_plaid_columns_kept(self):
        statements = rows(("2026-10-01", "Card", -1.0, "S1"), ("2026-10-28", "Card", -1.0, "S2"))
        plaid = plaid_rows(("2026-11-02", "Card", -1.0, "P2"), ("2026-10-30", "Card", -1.0, "P1"))
        df = merge_plaid.merge(statements, plaid)
        assert list(df.Memo) == ["P2", "P1", "S2", "S1"]
        assert df.set_index("Memo").TransactionId.isna().to_dict() == {"P2": False, "P1": False, "S2": True,
                                                                       "S1": True}


@pytest.fixture
def plaid_folder(tmp_path):
    """<PLAID_PATH>/production with two connections (bank-a: card + checking, bank-b: card)."""
    folder = tmp_path / "plaid" / "production"
    write_fetch(raw_files.connection_dir(tmp_path / "plaid", "production", "bank-a"), "20261201T050000Z",
                [([txn("a1", 10.0, date="2026-11-02", name="MERCHANT1"), txn("a2", 20.0, date="2026-11-03", account_id="acc-chk", name="MERCHANT9")],
                  [], [])])
    write_fetch(raw_files.connection_dir(tmp_path / "plaid", "production", "bank-b"), "20261201T050000Z",
                [([txn("b1", 30.0, date="2026-11-04", account_id="acc-b", name="MERCHANT3")], [], [])], accounts=BANK_B_ACCOUNTS)
    return folder


def plaid_config(folder, **extra):
    parser = configparser.ConfigParser()
    parser["Plaid"] = {"folder": str(folder), "accounts": ACCOUNTS_CONFIG, **extra}
    return parser["Plaid"]


class TestLoadAll:
    def test_every_connection_of_the_folder(self, plaid_folder):
        df = merge_plaid.load_all(plaid_config(plaid_folder))
        assert sorted(df.TransactionId) == ["a1", "a2", "b1"]
        assert sorted(df.Account.unique()) == ["Bank A Checking 5678", "Bank A Credit 1234", "Bank B Credit 4321"]

    def test_skips_files_hidden_folders_and_connections_without_a_fetch(self, plaid_folder, caplog):
        (plaid_folder / "fetch_log.jsonl").write_text("{}\n", encoding="utf-8")
        (plaid_folder / ".bank-c.tmp").mkdir()
        (plaid_folder / "bank-d").mkdir()
        with caplog.at_level(logging.WARNING, logger=merge_plaid.__name__):
            df = merge_plaid.load_all(plaid_config(plaid_folder))
        assert sorted(df.TransactionId) == ["a1", "a2", "b1"]
        assert "bank-d: no complete fetch yet, skipped" in caplog.text
        assert "bank-c" not in caplog.text

    def test_folder_relative_to_folder_root(self, plaid_folder):
        config = plaid_config("production", folder_root=str(plaid_folder.parent))
        assert len(merge_plaid.load_all(config)) == 3

    def test_empty_folder_gives_no_rows(self, tmp_path):
        df = merge_plaid.load_all(plaid_config(tmp_path))
        assert df.empty
        assert "TransactionId" in df.columns

    def test_missing_folder_setting(self):
        parser = configparser.ConfigParser()
        parser["Plaid"] = {"accounts": ACCOUNTS_CONFIG}
        with pytest.raises(KeyError, match="folder"):
            merge_plaid.load_all(parser["Plaid"])

    def test_folder_that_does_not_exist(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="doesn't exist"):
            merge_plaid.load_all(plaid_config(tmp_path / "nowhere"))

    def test_incomplete_history_is_not_hidden(self, plaid_folder):
        conn_dir = plaid_folder / "bank-a"
        write_fetch(conn_dir, "20261210T050000Z", [([txn("a3", 5.0)], [], [])], cursor_before="lost-cursor")
        with pytest.raises(transform_plaid.IncompleteHistoryError):
            merge_plaid.load_all(plaid_config(plaid_folder))


STATEMENT_HEADER = "Number,Date,Account,Amount,Subcategory,Memo\n"  # Barclays format: first in the Loader's list


@pytest.fixture
def lake_config(config, tmp_path, plaid_folder):
    """Memos are ones the test mapping knows (processing asks for a mapping at the keyboard otherwise).

    The test config, reading statements from a temporary lake that holds one statement for 'Bank A Credit 1234'
    (up to 2026-11-02, the date of Plaid's a1), and the Plaid folder."""
    lake = tmp_path / "Lake"
    lake.mkdir()
    (lake / "statement.csv").write_text(
        STATEMENT_HEADER
        + " ,02/11/2026,Bank A Credit 1234,-10.0,Card,MERCHANT1\n"
        + " ,15/10/2026,Bank A Credit 1234,-7.5,Card,MERCHANT2\n",
        encoding="utf-8")
    parser = configparser.ConfigParser()
    parser.read_dict({section: dict(config.items(section, raw=True)) for section in config.sections()})
    parser["IO"]["folder_root"] = str(tmp_path)
    parser["IO"]["folder_lake"] = "Lake"
    parser["Barclays"]["account_currencies"] = "{'Bank A Credit 1234': 'USD'}"
    parser["Plaid"] = {"folder": str(plaid_folder), "accounts": ACCOUNTS_CONFIG}
    return parser


class TestDataManagerWithPlaid:
    def test_statements_then_plaid(self, lake_config):
        df = DataManager(lake_config)._load_raw_data_from_disk()
        card = df[df.Account == "Bank A Credit 1234"]
        # a1 is dated on the statement's last day: the statement row is kept, the Plaid one dropped.
        assert sorted(card.Memo) == ["MERCHANT1", "MERCHANT2"]
        assert card.TransactionId.isna().all()
        # The other accounts have no statements: every Plaid row.
        assert sorted(df[df.Account != "Bank A Credit 1234"].TransactionId) == ["a2", "b1"]

    def test_without_a_plaid_section_only_statements(self, lake_config):
        lake_config.remove_section("Plaid")
        df = DataManager(lake_config)._load_raw_data_from_disk()
        assert sorted(df.Memo) == ["MERCHANT1", "MERCHANT2"]
        assert "TransactionId" not in df.columns

    def test_full_build_with_plaid_rows(self, lake_config):
        """Through processing: the Plaid-only columns must not reach it (it takes exactly the standard columns)."""
        dm = DataManager(lake_config)
        dm.load_data_from_disk()
        assert sorted(dm.transactions.Account.unique()) == ["Bank A Checking 5678", "Bank A Credit 1234",
                                                            "Bank B Credit 4321"]
        assert len(dm.transactions) == 4
