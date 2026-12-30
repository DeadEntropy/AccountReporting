"""One pull of one account: its recent payments, then the orders behind them, merged into the account's files.

- **Window.** The first pull goes back to `history_from`; later ones to `window_days` before the last complete pull (so
  an outage of any length leaves no gap). Inside the window Amazon's list replaces the stored one (a pending charge may
  change or go); before it, what is stored is kept for good.
- **Orders** are read once each: those never read, and those with a payment not seen before (a new charge or refund).
  One that can't be read is tried again by the next pulls, MAX_ATTEMPTS times in all. Digital orders (`D01-...`: Prime,
  video) have no order page and are skipped.
- **Refused:** a list much shorter than the stored one (`PullError`): more likely a page read wrongly than payments
  gone, and nothing is overwritten.
- After several failures in a row, an order read before is read again: if that fails too, the trouble is Amazon's or the
  library's, not these orders', and the pull stops.
- A pull that stops midway (that, or the sign-in ended) keeps the orders it read, and leaves the payments as they were,
  so the next pull starts from the same place.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import logging
import random
import time as clock
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from bkamazon import store
from bkamazon.client import AmazonClient, AmazonError, SignInNeededError
from bkamazon.config import Settings

MAX_ATTEMPTS = 5
MAX_FAILURES_IN_A_ROW = 3
DIGITAL_PREFIX = "D"

log = logging.getLogger(__name__)


class PullError(RuntimeError):
    pass


@dataclass(frozen=True)
class PullResult:
    payments: int  # in the window
    new_payments: int
    orders_read: int
    orders_failed: int


def _pause() -> None:
    clock.sleep(1.5 + random.random())  # one page at a time, at a person's pace


@contextmanager
def _lock(folder: Path):
    """One pull per account at a time (on the server's disk: the share's locks aren't reliable)."""
    with open(folder / ".lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PullError("another pull of this account is running") from None
        yield


def window_start(settings: Settings, pulled_at: str | None, today: dt.date) -> dt.date:
    if pulled_at is None:
        return settings.history_from
    last = min(dt.datetime.fromisoformat(pulled_at).date(), today)
    return max(last - dt.timedelta(days=settings.window_days), settings.history_from)


def pull(settings: Settings, account: str, *, now: dt.datetime | None = None,
         connect: Callable[[Path], AmazonClient] = AmazonClient, pause: Callable[[], None] = _pause) -> PullResult:
    """Pull `account` and log the attempt. Raises SignInNeededError, AmazonError, PullError or StoreError."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if not settings.data_path.is_dir():  # a missing mount must not turn into a new, empty folder
        raise PullError(f"folder {settings.data_path} doesn't exist (BKAMAZON_PATH)")
    folder = settings.data_path / account
    folder.mkdir(exist_ok=True)
    try:
        session_folder = settings.sessions_path / account
        if not session_folder.is_dir():
            raise SignInNeededError("no saved session")
        with _lock(session_folder):
            result = _pull(settings, folder, now, connect(session_folder), pause)
    except Exception as exc:
        _log(folder, account, now, ok=False, sign_in=isinstance(exc, SignInNeededError), error=type(exc).__name__)
        raise
    _log(folder, account, now, ok=True, **vars(result))
    return result


def _log(folder: Path, account: str, now: dt.datetime, **entry) -> None:
    if not store.append_log(folder, now, **entry):
        log.warning("%s: %s couldn't be written", account, store.LOG_FILE)


def _pull(settings: Settings, folder: Path, now: dt.datetime, client: AmazonClient, pause) -> PullResult:
    today = now.astimezone(settings.schedule.tz).date()
    stored, orders = store.read_payments(folder), store.read_orders(folder)
    since = window_start(settings, stored["pulled_at"], today)

    recent = client.payments(since, today)
    before = [p for p in stored["payments"] if p["date"] < since.isoformat()]
    replaced = [p for p in stored["payments"] if p["date"] >= since.isoformat()]
    if len(recent) * 2 < len(replaced):
        raise PullError(f"Amazon listed {len(recent)} payments where {len(replaced)} are stored: not trusted")
    new = list((Counter(map(_key, recent)) - Counter(map(_key, replaced))).elements())

    failure, read, failed = _read_orders(client, _orders_to_read(recent, new, orders), orders, pause)
    store.write(folder, store.ORDERS_FILE, orders)  # what was read is kept, also when the sign-in ended midway
    if failure is not None:
        raise failure  # payments left as they were: the next pull sees the same ones as new
    stored["payments"] = sorted(recent + before, key=lambda p: (p["date"], str(_key(p))), reverse=True)
    stored["pulled_at"] = now.astimezone(dt.timezone.utc).isoformat(timespec="seconds")
    store.write(folder, store.PAYMENTS_FILE, stored)
    return PullResult(payments=len(recent), new_payments=len(new), orders_read=read, orders_failed=failed)


def _key(payment: dict) -> tuple:
    return payment["date"], payment["amount"], payment["last4"], tuple(payment["orders"])


def _orders_to_read(recent: list[dict], new: list[tuple], orders: dict) -> list[str]:
    """Those that failed before come last (however old they are), so they can't keep the others from being read."""
    changed = {number for key in new for number in key[3]}
    failed_before = orders["unreadable"]
    listed = dict.fromkeys(n for p in recent for n in p["orders"])
    wanted = [n for n in listed if n not in failed_before and (n in changed or n not in orders["orders"])]
    wanted += [n for n, attempts in failed_before.items() if attempts < MAX_ATTEMPTS]
    return [n for n in wanted if not n.startswith(DIGITAL_PREFIX)]


def _read_orders(client: AmazonClient, wanted: list[str], orders: dict, pause) -> tuple[Exception | None, int, int]:
    """Read `wanted` into `orders`. Returns what stopped it (None: nothing), how many were read, how many failed."""
    read, failures, in_a_row = 0, [], 0
    stopped = None
    for number in wanted:
        pause()
        try:
            orders["orders"][number] = client.order(number)
        except SignInNeededError as exc:
            stopped = exc
            break
        except AmazonError as exc:
            failures.append(number)
            in_a_row += 1
            if in_a_row < MAX_FAILURES_IN_A_ROW:
                continue
            stopped = _general_failure(client, orders, failures, exc, pause)
            if stopped is not None:  # not counted against these orders, but they go last next time
                orders["unreadable"].update({n: orders["unreadable"].get(n, 0) for n in failures[-in_a_row:]})
                failures = failures[:-in_a_row]
                break
            in_a_row = 0
            continue
        in_a_row = 0
        read += 1
        orders["unreadable"].pop(number, None)
    for number in failures:
        orders["unreadable"][number] = orders["unreadable"].get(number, 0) + 1
    return stopped, read, len(failures)


def _general_failure(client: AmazonClient, orders: dict, failures: list[str], last: Exception, pause) -> Exception | None:
    """After several failures in a row: is it Amazon (or the library), or only these orders? Tells by reading again an
    order that could be read before. Returns the error to stop with, None if only these orders fail."""
    known = [n for n in orders["orders"] if n not in failures and n not in orders["unreadable"]]
    if not known:
        return last
    pause()
    try:
        client.order(known[-1])
    except (AmazonError, SignInNeededError) as exc:
        return exc
    return None
