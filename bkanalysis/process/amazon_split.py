"""Replace each Amazon charge by what was bought, from the files `bkamazon` pulls (see bkamazon/store.py).

For a charge (or refund) whose order is known, rows are added; the charge itself is never changed. Like an "Amortized"
script entry (script_transform.load_amortized), they are in an account of their own:

- one of the opposite amount, mapped to AMAZON like the charge, so the two cancel out in that category;
- one per category bought, mapped to "AMAZON - <CATEGORY>", which TypeMapping gives a type like any other.

They have the charge's date and add up to 0, so no total changes, on any day. A charge without a known order gets no
row and stays in AMAZON. A product that isn't in the item mapping (columns Asin, AmazonCategory) goes to
AMAZON - OTHER, and is returned to be listed (its name is private: never in a log).

Config, all required; without the section nothing is split:

    [Amazon]
    folder = input/amazon
    path_map_item = input/mapping/AmazonItemMapping.csv
    account_name = Amazon
    account_type = current
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from bkanalysis.config import config_helper as ch

SECTION = "Amazon"
MEMO = "AMAZON"  # MemoMapped of the charges to split
OTHER = "OTHER"
SOURCE = "amazon"  # SourceFile of the rows added
CURRENCY = "USD"
MAX_DAYS = 7  # between the date Amazon gives and the bank's
MAX_TAX = 0.10  # what a charge may be above its items' prices
MAX_ITEMS = 3  # largest group of items looked for behind a part of an order

ITEM_COLUMNS = ["Asin", "Item", "AmazonCategory"]  # of the item mapping

log = logging.getLogger(__name__)


def add_rows(df: pd.DataFrame, config, skip=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`df` (rows with a MemoMapped, no type yet) plus the rows that split its Amazon charges; and the products bought
    that need a category, as rows for the item mapping. The files being missing or damaged is logged, and leaves the
    charges as they are: it must not stop a build. `skip` (a boolean per row): charges to leave whole."""
    unmapped = pd.DataFrame(columns=ITEM_COLUMNS)
    if SECTION not in config:
        return df, unmapped
    section = config[SECTION]
    try:
        payments, orders = load_purchases(Path(ch.get_path(section, "folder")))
        categories = load_categories(ch.get_path(section, "path_map_item"))
        rows, unknown = _split_rows(df, payments, orders, categories, set() if skip is None else set(df.index[skip]))
        account = {"Account": section["account_name"], "AccountType": section["account_type"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.warning("Amazon charges not split: %s", type(exc).__name__)
        return df, unmapped
    if unknown:
        log.warning("%d Amazon product(s) need a category in the item mapping", len(unknown))
        unmapped = pd.DataFrame([(*product, "") for product in sorted(unknown)], columns=ITEM_COLUMNS)
    if not rows:
        return df, unmapped
    added = pd.DataFrame(rows, columns=df.columns).astype(df.dtypes.to_dict())
    added = added.assign(**account, Subcategory="Amazon", SourceFile=SOURCE)
    return pd.concat([df, added], ignore_index=True), unmapped


def _split_rows(df: pd.DataFrame, payments: list[dict], orders: dict, categories: dict, skip: set) -> tuple[list[dict], set]:
    """The rows to add, and the (asin, title) of the products bought that have no category. The charges labelled `skip`
    are matched, so that their payment doesn't go to another charge, but not split."""
    charges = df[(df["MemoMapped"] == MEMO) & (df["Currency"] == CURRENCY)]
    rows, unknown = [], set()
    for label, payment in match(charges, payments).items():
        if label in skip:
            continue
        bought = [orders.get(number) or {} for number in payment["orders"]]
        if not bought or not all(order.get("items") for order in bought):  # what an order held is needed for all of them
            continue
        items = [item for order in bought for item in order["items"]]
        shipments = [shipment for order in bought for shipment in order.get("shipments", [])]
        unknown.update((item["asin"] or "", item["title"] or "") for item in items if item["asin"] not in categories)
        charge = charges.loc[label]
        cents = round(charge["Amount"] * 100)
        rows.append({**charge, "Amount": -cents / 100})
        totals = [order.get("total") for order in bought]
        whole = None not in totals and abs(cents) == round(sum(totals) * 100)
        for category, part in split(cents, items, shipments, categories, whole).items():
            name = f"{MEMO} - {category}"
            rows.append({**charge, "Amount": part / 100, "Memo": name, "MemoSimple": name, "MemoMapped": name})
    return rows, unknown


def load_purchases(folder: Path) -> tuple[list[dict], dict]:
    """The card payments and the orders of every account pulled into `folder`."""
    payments, orders = [], {}
    for path in sorted(folder.glob("*/payments.json")):
        payments += json.loads(path.read_text(encoding="utf-8"))["payments"]
        orders.update(json.loads((path.parent / "orders.json").read_text(encoding="utf-8"))["orders"])
    if not payments:
        raise FileNotFoundError(f"no purchase in {folder}")
    return [p for p in payments if p["last4"]], orders  # the others (gift card balance...) never reach the bank


def load_categories(path) -> dict[str, str]:
    table = pd.read_csv(path, dtype=str, encoding="utf-8-sig").dropna(subset=["Asin", "AmazonCategory"])
    return dict(zip(table["Asin"].str.strip(), table["AmazonCategory"].str.strip().str.upper()))


def match(charges: pd.DataFrame, payments: list[dict]) -> dict:
    """{label of a charge: its payment}: same amount, at most MAX_DAYS apart; the closest dates are paired first. The
    payment's card digits aren't compared with the account: a second or replaced card, with other digits, posts to the
    same account."""
    by_cents = {}
    for label, amount, date in zip(charges.index, charges["Amount"], pd.to_datetime(charges["Date"])):
        by_cents.setdefault(round(amount * 100), []).append((label, date))
    pairs = []
    for n, payment in enumerate(payments):
        when = pd.Timestamp(payment["date"])
        for label, date in by_cents.get(round(payment["amount"] * 100), []):
            days = abs((date.normalize() - when).days)
            if days <= MAX_DAYS:
                pairs.append((days, payment["date"], n, label))
    found, used = {}, set()
    for _, _, n, label in sorted(pairs):
        if n not in used and label not in found:
            found[label] = payments[n]
            used.add(n)
    return found


def split(cents: int, items: list[dict], shipments: list[list[str]], categories: dict, whole=False) -> dict[str, int]:
    """`cents` over the categories of `items`, by price: tax, delivery and discounts follow the prices. If it pays for a
    part of the order only (it doesn't when `whole`), over the items of that part when they can be told, else over the
    whole order."""
    prices = [round((item["price"] or 0) * 100) for item in items]  # of one
    counts = [item["quantity"] or 1 for item in items]
    kinds = [categories.get(item["asin"], OTHER) for item in items]
    everything = [i for i, count in enumerate(counts) for _ in range(count)]  # one entry per unit bought
    weights = Counter()
    for i in everything if whole else _paid_units(abs(cents), everything, items, prices, kinds, shipments):
        weights[kinds[i]] += prices[i]
    if not sum(weights.values()):  # free or unpriced items: evenly
        weights = Counter(kinds)
    return {kind: part for kind, part in zip(weights, _share(cents, list(weights.values()))) if part}


def _paid_units(cents: int, everything: list[int], items, prices, kinds, shipments) -> list[int]:
    def fits(group) -> bool:
        price = sum(prices[i] for i in group)
        return 0 < price <= cents + 1 and cents <= price * (1 + MAX_TAX) + 1

    if len(items) == 1 or cents >= sum(prices[i] for i in everything) * 0.98:
        return everything
    by_shipment = [[i for i in everything if items[i]["asin"] in shipment] for shipment in shipments]
    units = [i for n, i in enumerate(everything) if everything[max(0, n - MAX_ITEMS):n].count(i) < MAX_ITEMS]
    small_groups = {group for size in range(1, min(MAX_ITEMS, len(everything) - 1) + 1) for group in combinations(units, size)}
    for groups in (by_shipment, sorted(small_groups)):  # a shipment is usually charged on its own
        fitting = [group for group in groups if fits(group)]
        if fitting:
            one_kind = len({kinds[i] for group in fitting for i in group}) == 1
            # several answers with different categories: not told apart
            return list(fitting[0]) if one_kind or len(fitting) == 1 else everything
    return everything


def _share(cents: int, weights: list[int]) -> list[int]:
    """`cents` in proportion to `weights`, exact to the cent: the largest remainders get the cents left over."""
    total, size = sum(weights), abs(cents)
    parts = [size * w // total for w in weights]
    order = sorted(range(len(weights)), key=lambda i: -(size * weights[i] % total))
    for i in order[: size - sum(parts)]:
        parts[i] += 1
    return [part if cents > 0 else -part for part in parts]
