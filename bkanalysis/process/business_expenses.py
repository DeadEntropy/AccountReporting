"""Give the expenses claimed from an employer a type of their own, so that what was paid back isn't family spending.

The claims are a list kept by hand: one CSV or several in a folder, one line per charge. Columns read (others are for
the reader only):

- Charge date: YYYY-MM-DD. The bank's or the receipt's, they may differ by MAX_DAYS;
- Amount: what was claimed, positive (negative for a refund given back);
- Card: the account's name in the dataset. Empty: any account.

A charge with the same amount gets the type and subtype of the config; its memo, merchant and amount don't change, and
no row is added. The employer's payments get the same type from TypeMapping, like any other memo: the type then adds up
to 0 once everything claimed was paid back. A claim without a charge is returned to be listed (claims are private:
only their number is logged).

Amazon charges are left out, so a claim for one is listed too: amazon_split adds rows that cancel the charge in its own
category, which would be wrong once the charge had another type.

Config, all required; without the section nothing is looked for:

    [BusinessExpenses]
    folder = input/business_expenses
    type = BE
    subtype = BE
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bkanalysis.config import config_helper as ch
from bkanalysis.process import amazon_split

SECTION = "BusinessExpenses"
CURRENCY = "USD"
MAX_DAYS = 7  # between the claim's date and the bank's
DATE, AMOUNT, CARD = "Charge date", "Amount", "Card"

log = logging.getLogger(__name__)


def find_claimed(df: pd.DataFrame, config) -> tuple[np.ndarray, pd.DataFrame]:
    """Which rows of `df` were claimed (one boolean per row, in order), and the claims without a charge. Files missing
    or damaged are logged, and nothing is claimed: it must not stop a build."""
    nothing = np.zeros(len(df), dtype=bool)
    none_unmatched = pd.DataFrame(columns=[DATE, CARD, AMOUNT])
    if SECTION not in config:
        return nothing, none_unmatched
    try:
        section = config[SECTION]
        if not section["type"].strip() or not section["subtype"].strip():
            raise ValueError("no type or subtype")
        claims = load_claims(Path(ch.get_path(section, "folder")))
    except (OSError, ValueError, KeyError) as exc:
        log.warning("Business expenses not identified: %s", type(exc).__name__)
        return nothing, none_unmatched
    found = match(df, claims)
    claimed = nothing.copy()
    claimed[list(found.values())] = True
    unmatched = claims[~claims.index.isin(list(found))]
    if len(unmatched):
        log.warning("%d business expense(s) claimed without a matching charge", len(unmatched))
    return claimed, unmatched


def load_claims(folder: Path) -> pd.DataFrame:
    """The claims of every CSV of `folder`. A line that can't be read raises: skipped, it would go unnoticed."""
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no claims in {folder}")
    claims = pd.concat([pd.read_csv(path, dtype=str, encoding="utf-8-sig") for path in paths], ignore_index=True)
    claims = claims.dropna(how="all").reset_index(drop=True)
    claims[DATE] = pd.to_datetime(claims[DATE], format="%Y-%m-%d")
    claims[AMOUNT] = claims[AMOUNT].astype(float)
    if claims[DATE].isna().any() or not np.isfinite(claims[AMOUNT]).all():
        raise ValueError("a claim has no date or no amount")
    claims[CARD] = claims[CARD].fillna("").str.strip()
    return claims


def match(df: pd.DataFrame, claims: pd.DataFrame) -> dict[int, int]:
    """{label of a claim: position of its charge in `df`}: same amount and account, at most MAX_DAYS apart. The closest
    dates are paired first, and a charge backs one claim only."""
    real = (df["Currency"] == CURRENCY) & ~df["SourceFile"].fillna("").str.lower().str.endswith(".json")  # not scripted
    real &= df["MemoMapped"] != amazon_split.MEMO
    by_cents = {}
    rows = zip(np.flatnonzero(real), df.loc[real.values, "Amount"], pd.to_datetime(df.loc[real.values, "Date"]),
               df.loc[real.values, "Account"])
    for position, amount, date, account in rows:
        by_cents.setdefault(round(amount * 100), []).append((int(position), date, account))
    pairs = []
    for label, when, amount, card in zip(claims.index, claims[DATE], claims[AMOUNT], claims[CARD]):
        for position, date, account in by_cents.get(-round(amount * 100), []):
            days = abs((date.normalize() - when).days)
            if days <= MAX_DAYS and card in ("", account):
                pairs.append((days, label, position))
    found, used = {}, set()
    for _, label, position in sorted(pairs):
        if label not in found and position not in used:
            found[label] = position
            used.add(position)
    return found
