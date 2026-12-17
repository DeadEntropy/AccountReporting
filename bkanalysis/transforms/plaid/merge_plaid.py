# coding=utf8
"""Merge the Plaid source with the statements: the statements are the source of truth, Plaid only adds what came
after them.

For each account, the cutoff is the date of its **last statement row**: Plaid rows dated after it are added, every
other Plaid row is dropped. Nothing is configured: downloading a newer statement moves the cutoff forward on the next
build, and its rows replace the Plaid ones for that period.

Why this never counts a transaction twice: a Plaid row's `Date` is the purchase date (else the posted date), and a
statement row is never dated before the purchase, so a Plaid row dated after the last statement row can't be in the
statements. What it can miss, for a while: a transaction bought on or before that date but posted after the statement
was downloaded (a late refund, a hotel bill, a same-day charge). It is in the next statement download, which fills the
gap. Matching rows across the boundary is left to a reconciliation report.

An account with no statement rows at all takes every Plaid row (with a warning: a name in `[Plaid] accounts` that
doesn't match the statements' account name would otherwise silently duplicate its whole history).

Config: the `[Plaid]` section of config.ini, as for `transform_plaid`, plus the folder of the raw Plaid files of one
environment (`<PLAID_PATH>/<env>`, holding one folder per connection):

    [Plaid]
    folder = /plaid/production
    accounts = {...}
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bkanalysis.config import config_helper as ch
from bkanalysis.transforms.account_transforms import static_data as sd
from bkanalysis.transforms.plaid import transform_plaid

logger = logging.getLogger(__name__)

# Columns of the Plaid rows that the statements don't have (kept by `merge`, dropped before processing).
PLAID_ONLY_COLUMNS = ["TransactionId", "PostedDate", "MerchantName", "MCC"]


def load_all(config) -> pd.DataFrame:
    """Posted transactions of the configured accounts of every connection under `[Plaid] folder`, from its raw files.
    A connection folder without a complete fetch yet is skipped. Raises IncompleteHistoryError like
    `transform_plaid.load`, and FileNotFoundError if the folder doesn't exist (a wrong path must not look like an
    empty source)."""
    if "folder" not in config:
        raise KeyError("[Plaid] folder is missing: the folder of the raw Plaid files of one environment")
    folder = Path(ch.get_path(config, "folder"))
    if not folder.is_dir():
        raise FileNotFoundError(f"[Plaid] folder {folder} doesn't exist")

    frames = []
    for conn_dir in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if transform_plaid.can_handle(str(conn_dir), config):
            frames.append(transform_plaid.load(str(conn_dir), config))
        else:
            logger.warning("%s: no complete fetch yet, skipped", conn_dir.name)
    if not frames:
        return _empty_plaid()
    return pd.concat(frames, ignore_index=True)


def _empty_plaid() -> pd.DataFrame:
    return pd.DataFrame(columns=sd.target_columns + transform_plaid.EXTRA_COLUMNS)


def merge(statements: pd.DataFrame | None, plaid: pd.DataFrame) -> pd.DataFrame:
    """The statement rows, plus each account's Plaid rows dated after its last statement row (see the module doc).
    Sorted like the statement loader's output: newest first."""
    if statements is None:
        statements = pd.DataFrame(columns=sd.target_columns)
    if plaid.empty:
        return statements

    last_statement = statements.groupby("Account").Date.max() if not statements.empty else pd.Series(dtype=object)
    kept = []
    for account, rows in plaid.groupby("Account", sort=True):
        cutoff = last_statement.get(account)
        if cutoff is None or pd.isna(cutoff):
            logger.warning("%s: no statement rows, all %d Plaid rows used: check that its name in [Plaid] accounts "
                           "is the statements' account name", account, len(rows))
            new_rows = rows
        else:
            new_rows = rows[rows.Date > cutoff]
            logger.info("%s: statements up to %s, %d Plaid rows added after it", account,
                        pd.Timestamp(cutoff).date(), len(new_rows))
        kept.append(new_rows)

    frames = [f for f in [statements, *kept] if not f.empty]  # concat with an empty frame is deprecated in pandas
    if not frames:
        return statements
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["Date", "Account"], ascending=False).reset_index(drop=True)
