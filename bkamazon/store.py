"""The files of one Amazon account, in `<BKAMAZON_PATH>/<account>/`. Each is replaced in one step, never half-written.

    payments.json    {"format": 1, "pulled_at", "payments": [{date, amount, last4, method, orders, seller}]}
                     newest first; amount as on the card: negative = money out
    orders.json      {"format": 1, "orders": {order number: {placed, total, subtotal, tax, shipping,
                      free_shipping, refund_total, items, shipments}},
                      "unreadable": {order number: attempts}}
                     items: [{asin, title, price, quantity}]; price is for one, before tax; shipments: lists of asins
    pull_log.jsonl   one line per attempt: time, ok, counts or the kind of error; no item, amount or order number

A file that can't be read raises: it holds history that Amazon may not give again, so it is never started afresh.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from bkanalysis.file_io import write_text_atomic

FORMAT = 1
PAYMENTS_FILE = "payments.json"
ORDERS_FILE = "orders.json"
LOG_FILE = "pull_log.jsonl"


class StoreError(RuntimeError):
    pass


def _read(path: Path, empty: dict) -> dict:
    if not path.exists():
        return {"format": FORMAT, **empty}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise StoreError(f"{path} can't be read ({type(exc).__name__}): restore it before the next pull") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise StoreError(f"{path} isn't a format {FORMAT} file")
    for field, default in empty.items():  # a missing field must not pass for an empty history
        if field not in document or (default is not None and not isinstance(document[field], type(default))):
            raise StoreError(f"{path} has no valid '{field}': restore it before the next pull")
    return document


def read_payments(folder: Path) -> dict:
    return _read(folder / PAYMENTS_FILE, {"pulled_at": None, "payments": []})


def read_orders(folder: Path) -> dict:
    return _read(folder / ORDERS_FILE, {"orders": {}, "unreadable": {}})


def write(folder: Path, name: str, document: dict) -> None:
    write_text_atomic(json.dumps(document, indent=1, ensure_ascii=False) + "\n", folder / name)


def append_log(folder: Path, when: dt.datetime, **entry) -> bool:
    """Add one attempt; False if it couldn't be written (the pull itself isn't failed by its log)."""
    line = json.dumps({"time": when.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), **entry}).encode() + b"\n"
    try:
        with open(folder / LOG_FILE, "ab+") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # an earlier write was cut short: don't join its line
                    line = b"\n" + line
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        return False
    return True


def read_log(folder: Path) -> list[dict]:
    """Every attempt, oldest first; `time` as a datetime. A line cut short is skipped."""
    try:
        lines = (folder / LOG_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
            entries.append({**entry, "time": dt.datetime.fromisoformat(entry["time"])})
        except (ValueError, KeyError, TypeError):
            continue
    return entries
