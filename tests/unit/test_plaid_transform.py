"""bkanalysis.transforms.plaid.transform_plaid: raw Plaid files of one connection -> standard transaction rows.

All data here is made up: fetch folders are written by hand in the format `raw_files` defines."""

import configparser
import json
import logging

import pandas as pd
import pytest

from bkanalysis.transforms.account_transforms import static_data as sd
from bkanalysis.transforms.plaid import raw_files, transform_plaid

ACCOUNTS = [
    {"account_id": "acc-card", "mask": "1234", "name": "Card", "type": "credit"},
    {"account_id": "acc-chk", "mask": "5678", "name": "Checking", "type": "depository"},
    {"account_id": "acc-loan", "mask": "9999", "name": "Loan", "type": "loan"},
]


@pytest.fixture
def config():
    parser = configparser.ConfigParser()
    parser["Plaid"] = {
        "accounts": "{'bank-a:1234': ('Bank A Credit 1234', 'credit'),"
                    " 'bank-a:5678': ('Bank A Checking 5678', 'liquid')}"
    }
    return parser["Plaid"]


def txn(transaction_id, amount, date="2026-11-10", account_id="acc-card", **fields):
    """A /transactions/sync transaction with the fields the transform reads."""
    base = {
        "transaction_id": transaction_id,
        "account_id": account_id,
        "amount": amount,
        "date": date,
        "authorized_date": None,
        "name": f"MERCHANT {transaction_id}",
        "merchant_name": None,
        "merchant_category_code": None,
        "iso_currency_code": "USD",
        "unofficial_currency_code": None,
        "pending": False,
        "personal_finance_category": {"primary": "GENERAL_MERCHANDISE", "detailed": "GENERAL_MERCHANDISE_OTHER"},
    }
    return {**base, **fields}


def write_fetch(conn_dir, name, pages, cursor_before=None, cursor_after=None, accounts=ACCOUNTS):
    """One complete fetch folder, as bkfeed writes it. `pages`: list of (added, modified, removed)."""
    folder = conn_dir / name
    folder.mkdir(parents=True)
    sync = [{"added": a, "modified": m, "removed": [{"transaction_id": t} for t in r], "has_more": False}
            for a, m, r in pages]
    files = {
        raw_files.TRANSACTIONS_FILE: sync,
        raw_files.ACCOUNTS_FILE: {"accounts": accounts},
        raw_files.ITEM_FILE: {"item": {}},
        raw_files.MANIFEST: {"cursor_before": cursor_before, "cursor_after": cursor_after or f"after-{name}"},
    }
    for file_name, data in files.items():
        (folder / file_name).write_text(json.dumps(data), encoding="utf-8")
    return folder


@pytest.fixture
def conn_dir(tmp_path):
    return raw_files.connection_dir(tmp_path, "production", "bank-a")


def by_id(df):
    return df.set_index("TransactionId")


class TestCanHandle:
    def test_connection_with_a_fetch(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0)], [], [])])
        assert transform_plaid.can_handle(str(conn_dir), config) is True

    def test_missing_config_section(self, conn_dir):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0)], [], [])])
        assert transform_plaid.can_handle(str(conn_dir), None) is False

    def test_no_complete_fetch(self, conn_dir, config):
        (conn_dir / ".tmp-20261201T050000Z").mkdir(parents=True)  # a fetch still being written
        assert transform_plaid.can_handle(str(conn_dir), config) is False

    def test_missing_folder(self, tmp_path, config):
        assert transform_plaid.can_handle(str(tmp_path / "absent"), config) is False

    def test_statement_file(self, tmp_path, config):
        csv = tmp_path / "statement.csv"
        csv.write_text("Date,Amount\n")
        assert transform_plaid.can_handle(str(csv), config) is False


class TestLoad:
    def test_columns(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0)], [], [])])
        result = transform_plaid.load(str(conn_dir), config)
        assert list(result.columns) == sd.target_columns + transform_plaid.EXTRA_COLUMNS

    def test_fields(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([
            txn("t1", 12.5, date="2026-11-12", authorized_date="2026-11-10", name="LOWES #123",
                merchant_name="Lowe's", merchant_category_code="5200",
                personal_finance_category={"primary": "HOME_IMPROVEMENT", "detailed": "HOME_IMPROVEMENT_HARDWARE"}),
        ], [], [])])
        row = transform_plaid.load(str(conn_dir), config).iloc[0]
        assert row.Date == pd.Timestamp(2026, 11, 10)  # purchase date
        assert row.PostedDate == pd.Timestamp(2026, 11, 12)
        assert row.Account == "Bank A Credit 1234"
        assert row.AccountType == "credit"
        assert row.Amount == pytest.approx(-12.5)  # money out is negative
        assert row.Memo == "LOWES #123"
        assert row.Subcategory == "HOME_IMPROVEMENT_HARDWARE"
        assert row.Currency == "USD"
        assert row.TransactionId == "t1"
        assert row.MerchantName == "Lowe's"
        assert row.MCC == "5200"
        assert row.SourceFile == "plaid/bank-a/20261201T050000Z"

    def test_money_in_is_positive(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", -500.0, account_id="acc-chk")], [], [])])
        row = transform_plaid.load(str(conn_dir), config).iloc[0]
        assert row.Amount == pytest.approx(500.0)
        assert row.Account == "Bank A Checking 5678"
        assert row.AccountType == "liquid"

    def test_posted_date_when_no_purchase_date(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0, date="2026-11-12")], [], [])])
        assert transform_plaid.load(str(conn_dir), config).Date.iloc[0] == pd.Timestamp(2026, 11, 12)

    def test_missing_category_and_unofficial_currency(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([
            txn("t1", 5.0, personal_finance_category=None, iso_currency_code=None, unofficial_currency_code="BTC"),
        ], [], [])])
        row = transform_plaid.load(str(conn_dir), config).iloc[0]
        assert row.Subcategory == transform_plaid.EMPTY_CATEGORY
        assert row.Currency == "BTC"

    def test_pending_excluded(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0), txn("p1", 9.0, pending=True)], [], [])])
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1"]

    def test_unlisted_account_skipped_with_warning(self, conn_dir, config, caplog):
        loan = txn("l1", 2000.0, account_id="acc-loan")
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0), loan], [], [])])
        with caplog.at_level(logging.WARNING):
            result = transform_plaid.load(str(conn_dir), config)
        assert list(result.TransactionId) == ["t1"]
        assert "bank-a:9999" in caplog.text

    def test_configured_mask_shared_by_two_accounts(self, conn_dir, config):
        twin = {"account_id": "acc-twin", "mask": "1234", "name": "Other card", "type": "credit"}
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0)], [], [])], accounts=ACCOUNTS + [twin])
        with pytest.raises(ValueError, match="bank-a:1234"):
            transform_plaid.load(str(conn_dir), config)

    def test_unconfigured_mask_shared_is_fine(self, conn_dir, config):
        twin = {"account_id": "acc-loan-2", "mask": "9999", "name": "Loan 2", "type": "loan"}
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 5.0)], [], [])], accounts=ACCOUNTS + [twin])
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1"]

    def test_no_transactions(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([], [], [])])
        result = transform_plaid.load(str(conn_dir), config)
        assert result.empty
        assert list(result.columns) == sd.target_columns + transform_plaid.EXTRA_COLUMNS

    def test_sorted_newest_first(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0, date="2026-11-01"),
                                                     txn("t2", 2.0, date="2026-11-03"),
                                                     txn("t3", 3.0, date="2026-11-02")], [], [])])
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t2", "t3", "t1"]


class TestHistory:
    """Every fetch folder is read, oldest first, and its changes applied in order."""

    def test_fetches_and_pages_accumulate(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], []), ([txn("t2", 2.0)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t3", 3.0)], [], [])], cursor_before="after-20261201T050000Z")
        assert set(transform_plaid.load(str(conn_dir), config).TransactionId) == {"t1", "t2", "t3"}

    def test_modified_replaces(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 10.0, name="OLD")], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([], [txn("t1", 12.0, name="NEW")], [])],
                    cursor_before="after-20261201T050000Z")
        result = by_id(transform_plaid.load(str(conn_dir), config))
        assert len(result) == 1
        assert result.loc["t1", "Amount"] == pytest.approx(-12.0)
        assert result.loc["t1", "Memo"] == "NEW"
        assert result.loc["t1", "SourceFile"] == "plaid/bank-a/20261202T050000Z"

    def test_removed_deletes(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0), txn("t2", 2.0)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([], [], ["t1", "unknown"])], cursor_before="after-20261201T050000Z")
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t2"]

    def test_pending_then_posted(self, conn_dir, config):
        """Plaid posts a pending transaction as a new one and removes the pending one."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("p1", 20.0, pending=True)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t1", 23.0, pending_transaction_id="p1")], [], ["p1"])],
                    cursor_before="after-20261201T050000Z")
        result = transform_plaid.load(str(conn_dir), config)
        assert list(result.TransactionId) == ["t1"]
        assert result.Amount.iloc[0] == pytest.approx(-23.0)

    def test_order_follows_folder_names(self, conn_dir, config):
        """The newer fetch wins, whatever order the folders were created in."""
        write_fetch(conn_dir, "20261202T050000Z", [([], [txn("t1", 12.0)], [])], cursor_before="after-20261201T050000Z")
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 10.0)], [], [])])
        assert transform_plaid.load(str(conn_dir), config).Amount.iloc[0] == pytest.approx(-12.0)

    def test_incomplete_fetch_ignored(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], [])])
        write_fetch(conn_dir, ".tmp-20261202T050000Z", [([txn("t2", 2.0)], [], [])])
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1"]

    def test_full_resync_keeps_older_history(self, conn_dir, config, caplog):
        """A fetch that starts over (no cursor) re-sends only what the bank still serves: older rows are kept,
        re-sent ones are not counted twice, and it is a valid restart, not a gap."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("old", 1.0, date="2026-08-01"), txn("t1", 2.0)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t1", 2.0), txn("t2", 3.0)], [], [])], cursor_before=None)
        with caplog.at_level(logging.WARNING):
            result = transform_plaid.load(str(conn_dir), config)
        assert sorted(result.TransactionId) == ["old", "t1", "t2"]
        assert caplog.text == ""

    def test_missing_folder_in_the_middle(self, conn_dir, config):
        """The 2nd fetch is gone: the 3rd continues from a cursor no remaining folder ends with."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], [])])
        write_fetch(conn_dir, "20261203T050000Z", [([txn("t3", 3.0)], [], [])], cursor_before="after-20261202T050000Z")
        with pytest.raises(transform_plaid.IncompleteHistoryError, match="20261203T050000Z"):
            transform_plaid.load(str(conn_dir), config)

    def test_missing_first_folder(self, conn_dir, config):
        """The full sync that started the history is gone: the oldest remaining folder continues from a cursor."""
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t2", 2.0)], [], [])], cursor_before="after-20261201T050000Z")
        with pytest.raises(transform_plaid.IncompleteHistoryError, match="connection bank-a is missing"):
            transform_plaid.load(str(conn_dir), config)

    def test_error_says_how_to_repair(self, conn_dir, config):
        write_fetch(conn_dir, "20261202T050000Z", [([], [], [])], cursor_before="after-20261201T050000Z")
        with pytest.raises(transform_plaid.IncompleteHistoryError, match="bkfeed fetch --full bank-a"):
            transform_plaid.load(str(conn_dir), config)

    def test_missing_folder_is_a_value_error(self):
        assert issubclass(transform_plaid.IncompleteHistoryError, ValueError)

    def test_continuous_chain(self, conn_dir, config, caplog):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([], [], [])], cursor_before="after-20261201T050000Z")
        write_fetch(conn_dir, "20261203T050000Z", [([txn("t3", 3.0)], [], [])], cursor_before="after-20261202T050000Z")
        with caplog.at_level(logging.WARNING):
            assert sorted(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1", "t3"]
        assert caplog.text == ""

    def test_gap_then_incremental_still_fails(self, conn_dir, config):
        """Fetches after a gap don't repair it: only a full sync does."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], [])])
        write_fetch(conn_dir, "20261203T050000Z", [([], [], [])], cursor_before="after-20261202T050000Z")
        write_fetch(conn_dir, "20261204T050000Z", [([], [], [])], cursor_before="after-20261203T050000Z")
        with pytest.raises(transform_plaid.IncompleteHistoryError, match="20261203T050000Z"):
            transform_plaid.load(str(conn_dir), config)


class TestFullResync:
    """A full sync (no cursor_before) after the first fetch: `bkfeed fetch --full`, e.g. to repair a missing folder."""

    def test_repairs_a_missing_folder(self, conn_dir, config, caplog):
        """The lost 2nd fetch had added t2, changed t1 and removed t0: the full sync brings back what the bank
        serves (t1 as it is now, t2) and t0, in its window but not re-sent, is dropped."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t0", 5.0, date="2026-11-10"),
                                                     txn("t1", 1.0, date="2026-11-06")], [], [])])
        write_fetch(conn_dir, "20261203T050000Z", [([txn("t3", 3.0, date="2026-11-20")], [], [])],
                    cursor_before="after-20261202T050000Z")
        resent = [txn("t1", 1.5, date="2026-11-06"), txn("t2", 2.0, date="2026-11-15"),
                  txn("t3", 3.0, date="2026-11-20")]
        write_fetch(conn_dir, "20261204T050000Z", [(resent, [], [])], cursor_before=None)
        with caplog.at_level(logging.WARNING):
            result = by_id(transform_plaid.load(str(conn_dir), config))
        assert sorted(result.index) == ["t1", "t2", "t3"]
        assert result.loc["t1", "Amount"] == pytest.approx(-1.5)
        assert result.loc["t1", "SourceFile"] == "plaid/bank-a/20261204T050000Z"
        assert "repairs the history missing before 20261203T050000Z" in caplog.text

    def test_keeps_rows_older_than_its_window(self, conn_dir, config):
        """The bank serves only recent history (e.g. 90 days): older rows from earlier fetches stay."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("aug", 1.0, date="2026-08-01"),
                                                     txn("nov", 2.0, date="2026-11-01")], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("oct", 3.0, date="2026-10-01")], [], [])],
                    cursor_before=None)
        assert sorted(transform_plaid.load(str(conn_dir), config).TransactionId) == ["aug", "oct"]

    def test_window_is_per_account(self, conn_dir, config):
        """Each account's window starts at its own oldest re-sent date."""
        first = [txn("card-old", 1.0, date="2026-09-01"),
                 txn("chk-a", 2.0, date="2026-10-01", account_id="acc-chk"),
                 txn("chk-b", 2.0, date="2026-11-01", account_id="acc-chk")]
        resent = [txn("card-new", 1.0, date="2026-11-10"), txn("chk-c", 4.0, date="2026-08-01", account_id="acc-chk")]
        write_fetch(conn_dir, "20261201T050000Z", [(first, [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [(resent, [], [])], cursor_before=None)
        # card: window from 11-10, card-old (09-01) kept; checking: window from 08-01, chk-a and chk-b not re-sent
        assert sorted(transform_plaid.load(str(conn_dir), config).TransactionId) == ["card-new", "card-old", "chk-c"]

    def test_account_without_resent_rows_is_untouched(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("chk", 2.0, date="2026-11-01", account_id="acc-chk")], [],
                                                    [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("card", 1.0, date="2026-11-10")], [], [])], cursor_before=None)
        assert sorted(transform_plaid.load(str(conn_dir), config).TransactionId) == ["card", "chk"]

    def test_drops_stale_pending(self, conn_dir, config):
        """A pending transaction that vanished while a folder was missing is not re-sent: dropped."""
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0, date="2026-11-01"),
                                                     txn("p1", 9.0, date="2026-11-20", pending=True)], [], [])])
        write_fetch(conn_dir, "20261203T050000Z", [([txn("t1", 1.0, date="2026-11-01")], [], [])], cursor_before=None)
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1"]

    def test_full_sync_over_several_pages(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t0", 1.0, date="2026-11-01")], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t1", 1.0, date="2026-11-01")], [], []),
                                                   ([txn("t2", 2.0, date="2026-11-02")], [], [])], cursor_before=None)
        assert sorted(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t1", "t2"]

    def test_continues_normally_after(self, conn_dir, config):
        write_fetch(conn_dir, "20261201T050000Z", [([txn("t1", 1.0)], [], [])])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("t1", 1.0)], [], [])], cursor_before=None)
        write_fetch(conn_dir, "20261203T050000Z", [([txn("t2", 2.0)], [], ["t1"])],
                    cursor_before="after-20261202T050000Z")
        assert list(transform_plaid.load(str(conn_dir), config).TransactionId) == ["t2"]


class TestAccounts:
    def test_mask_from_newest_accounts(self, conn_dir, config):
        """Account masks come from accounts_get.json; an account only in a later fetch is still named."""
        write_fetch(conn_dir, "20261201T050000Z", [([], [], [])], accounts=ACCOUNTS[:1])
        write_fetch(conn_dir, "20261202T050000Z", [([txn("c1", 4.0, account_id="acc-chk")], [], [])],
                    cursor_before="after-20261201T050000Z")
        assert transform_plaid.load(str(conn_dir), config).Account.iloc[0] == "Bank A Checking 5678"
