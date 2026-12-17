# coding=utf8
"""Plaid transform: one connection's raw Plaid files (written by bkfeed) -> the standard transaction rows.

Like the statement transforms, `load` rebuilds the whole history from every stored file each time: the connection
folder holds one fetch folder per bkfeed run (see `raw_files`), each with the /transactions/sync pages of that run.
The pages are a log of changes (added / modified / removed), so they are read oldest first and applied in order,
keyed by Plaid's transaction ID; what is left at the end is the connection's current set of transactions.

Config section (`[Plaid]` in config.ini): which Plaid accounts to load and under which names. An account is named by
its connection label and its account mask: the last 4 digits of the account number, which Plaid calls `mask`
(transactions only carry an opaque `account_id`, mapped to its mask through accounts_get.json). Accounts not listed
are skipped:

    [Plaid]
    accounts = {'bank-a:1234': ('Bank A Credit 1234', 'credit'), 'bank-a:5678': ('Bank A Checking 5678', 'liquid')}
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path

import pandas as pd

from bkanalysis.transforms.account_transforms import static_data as sd
from bkanalysis.transforms.plaid import raw_files

logger = logging.getLogger(__name__)

# Columns kept on top of the standard ones: the Plaid ID (stable, for annotations and reconciliation), the posted date
# (Date is the purchase date when the bank gives one) and Plaid's merchant fields.
EXTRA_COLUMNS = ["AccountType", "TransactionId", "PostedDate", "MerchantName", "MCC", "SourceFile"]
EMPTY_CATEGORY = "Empty Category"


class IncompleteHistoryError(ValueError):
    """A connection's fetch folders don't form an unbroken chain: some changes are missing, so the rebuilt
    transactions could lack some rows or keep rows the bank has since removed."""


def can_handle(path_in, config, *args):
    """True if path_in is a connection folder with at least one complete fetch, and the [Plaid] section exists."""
    if config is None:
        return False
    return len(raw_files.list_fetches(Path(path_in))) > 0


def _account_map(config) -> dict[str, tuple[str, str]]:
    """'<label>:<account_mask>' -> (account name, account type), from the [Plaid] section."""
    return ast.literal_eval(config["accounts"])


def _read_pages(fetch_dir: Path) -> list[dict]:
    return json.loads((fetch_dir / raw_files.TRANSACTIONS_FILE).read_text(encoding="utf-8"))


def _read_accounts(fetch_dir: Path) -> list[dict]:
    return json.loads((fetch_dir / raw_files.ACCOUNTS_FILE).read_text(encoding="utf-8"))["accounts"]


def _apply_changes(transactions: dict[str, tuple[dict, str]], pages: list[dict], folder: str) -> None:
    """An incremental fetch: added and modified replace by transaction_id, removed deletes."""
    for page in pages:
        for txn in page.get("added", []) + page.get("modified", []):
            transactions[txn["transaction_id"]] = (txn, folder)
        for txn in page.get("removed", []):
            transactions.pop(txn["transaction_id"], None)


def _apply_full_sync(transactions: dict[str, tuple[dict, str]], pages: list[dict], folder: str) -> None:
    """A full sync (no cursor_before) sends every transaction the bank still serves, so for each account it is the
    truth from the oldest date it sends onwards: a transaction from an earlier fetch in that window that it doesn't
    send is gone (e.g. a removal held by a lost fetch folder) and is dropped. Older transactions, which the bank no
    longer serves, are kept. An account the full sync sends nothing for keeps its rows (no window to judge by)."""
    resent: dict[str, tuple[dict, str]] = {}
    _apply_changes(resent, pages, folder)  # a full sync only has `added`, over one or more pages
    sent = {tid: txn for tid, (txn, _) in resent.items()}

    window_start: dict[str, str] = {}  # account_id -> oldest posted date sent (ISO dates compare as strings)
    for txn in sent.values():
        account_id = txn["account_id"]
        if account_id not in window_start or txn["date"] < window_start[account_id]:
            window_start[account_id] = txn["date"]

    for tid, (txn, _) in list(transactions.items()):
        start = window_start.get(txn["account_id"])
        if start is not None and txn["date"] >= start and tid not in sent:
            del transactions[tid]
    for tid, txn in sent.items():
        transactions[tid] = (txn, folder)


def _current_transactions(fetches: list[Path]) -> tuple[dict[str, tuple[dict, str]], dict[str, str]]:
    """Applies every fetch, oldest first. Returns the current transactions
    ({transaction_id: (transaction, name of the fetch folder that last wrote it)}) and {account_id: account_mask}.

    Each fetch must start where the previous one stopped (its cursor_before = the previous cursor_after), or from
    scratch (no cursor_before: a full sync). Anything else, including an oldest folder that doesn't start from
    scratch, means a fetch folder is missing and the changes it held are lost: a gap. A later full sync repairs it
    (see _apply_full_sync); a gap still open at the end raises IncompleteHistoryError rather than return wrong data."""
    transactions: dict[str, tuple[dict, str]] = {}
    account_masks: dict[str, str] = {}
    previous_cursor = None
    gap: Path | None = None  # the first fetch after a missing folder, while no full sync has repaired it
    for fetch_dir in fetches:
        manifest = raw_files.read_manifest(fetch_dir)
        cursor_before = manifest.get("cursor_before")
        for account in _read_accounts(fetch_dir):
            account_masks[account["account_id"]] = account.get("mask")

        if cursor_before is None:
            if gap is not None:
                logger.warning(
                    "%s: full re-sync repairs the history missing before %s; what the missing folder changed in dates "
                    "older than the bank still serves can't be recovered", fetch_dir, gap.name)
                gap = None
            _apply_full_sync(transactions, _read_pages(fetch_dir), fetch_dir.name)
        else:
            if cursor_before != previous_cursor and gap is None:
                gap = fetch_dir
            _apply_changes(transactions, _read_pages(fetch_dir), fetch_dir.name)
        previous_cursor = manifest.get("cursor_after")

    if gap is not None:
        label = gap.parent.name
        raise IncompleteHistoryError(
            f"{gap}: doesn't continue from the fetch before it: a fetch folder of connection {label} is missing. "
            f"Restore it from the NAS snapshots, or repair the history with a full re-sync "
            f"(bkfeed fetch --full {label})"
        )
    return transactions, account_masks


def _check_account_masks_unique(label: str, account_masks: dict[str, str], accounts: dict) -> None:
    """A configured '<label>:<account_mask>' must name one account: two accounts with the same last digits would
    otherwise be merged under one name without a warning."""
    ids_by_key: dict[str, list[str]] = {}
    for account_id, account_mask in account_masks.items():
        ids_by_key.setdefault(f"{label}:{account_mask}", []).append(account_id)
    ambiguous = sorted(key for key, ids in ids_by_key.items() if key in accounts and len(ids) > 1)
    if ambiguous:
        raise ValueError(f"[Plaid] accounts {ambiguous} match more than one account of connection {label}")


def load(path_in, config, *args):
    """Posted transactions of the configured accounts of one connection (path_in = <PLAID_PATH>/<env>/<label>)."""
    conn_dir = Path(path_in)
    label = conn_dir.name
    fetches = raw_files.list_fetches(conn_dir)
    accounts = _account_map(config)
    transactions, account_masks = _current_transactions(fetches)
    _check_account_masks_unique(label, account_masks, accounts)

    rows = []
    skipped: dict[str, int] = {}
    for txn, folder in transactions.values():
        if txn.get("pending"):
            continue  # posted only: pending amounts change or vanish
        key = f"{label}:{account_masks.get(txn['account_id'])}"
        if key not in accounts:
            skipped[key] = skipped.get(key, 0) + 1
            continue
        account_name, account_type = accounts[key]
        category = txn.get("personal_finance_category") or {}
        rows.append({
            # The purchase date when the bank gives it (the statements' transaction date), else the posted date.
            "Date": txn.get("authorized_date") or txn["date"],
            "Account": account_name,
            # Plaid: positive = money out. Here: negative = money out.
            "Amount": -txn["amount"],
            "Subcategory": category.get("detailed") or EMPTY_CATEGORY,
            "Memo": txn["name"],
            "Currency": txn.get("iso_currency_code") or txn.get("unofficial_currency_code"),
            "AccountType": account_type,
            "TransactionId": txn["transaction_id"],
            "PostedDate": txn["date"],
            "MerchantName": txn.get("merchant_name"),
            "MCC": txn.get("merchant_category_code"),
            "SourceFile": f"plaid/{label}/{folder}",
        })

    for key, count in sorted(skipped.items()):
        logger.warning("%s: %d posted transactions of account %s skipped (not in [Plaid] accounts)", label, count, key)

    df_out = pd.DataFrame(rows, columns=sd.target_columns + EXTRA_COLUMNS)
    df_out.Date = pd.to_datetime(df_out.Date, format="%Y-%m-%d")
    df_out.PostedDate = pd.to_datetime(df_out.PostedDate, format="%Y-%m-%d")
    df_out.Amount = df_out.Amount.astype("float64")
    return df_out.sort_values(["Date", "TransactionId"], ascending=False).reset_index(drop=True)
