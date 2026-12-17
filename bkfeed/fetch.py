"""Fetch: pull new transactions for a connection from Plaid and store the raw responses (see raw_files_handler.py).

Read-only towards Plaid (`/transactions/sync`, `/accounts/get`, `/item/get`) and towards the secrets folder.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import plaid
from plaid.core.api_error import ApiError

from bkfeed import fetch_log, raw_files_handler, secret_store
from bkfeed.config import Settings
from bkfeed.plaid_utils import API_VERSION, plaid_error

PAGE_SIZE = 500
MAX_PAGINATION_RESTARTS = 10
MUTATION_DURING_PAGINATION = "TRANSACTIONS_SYNC_MUTATION_DURING_PAGINATION"

log = logging.getLogger(__name__)


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchResult:
    label: str
    folder: Path
    added: int
    modified: int
    removed: int
    accounts: int
    update_status: str | None
    first_sync: bool


def _to_json(model) -> dict:
    """SDK model -> plain JSON-able dict, exactly as Plaid sent it."""
    return json.loads(model.json())


def error_details(exc: Exception) -> dict:
    """What the fetch log records about a failure: Plaid's error fields, or the exception's type and message."""
    if isinstance(exc, ApiError):
        return plaid_error(exc)
    return {"error_type": type(exc).__name__, "error_message": str(exc)}


def _run_and_log_attempt(settings: Settings, label: str, attempt, now: dt.datetime | None = None) -> FetchResult:
    """Run one connection's fetch attempt and record its outcome in the fetch log (see fetch_log.py), then return or
    re-raise. Only per-connection outcomes are logged: a problem that stops every connection (the lock is taken, the
    Plaid client can't be built, e.g. production's secret is left out on purpose) stops the run before any attempt,
    so `status` doesn't blame each connection for it."""
    when = now or dt.datetime.now(dt.timezone.utc)

    def record(**outcome) -> None:
        if not fetch_log.append(settings.plaid_path, settings.environment, label, when, **outcome):
            log.warning("Could not write the fetch log (%s): `bkfeed status` won't know about this attempt.",
                        fetch_log.log_path(settings.plaid_path, settings.environment))

    try:
        result = attempt()
    except Exception as exc:
        record(error=error_details(exc))
        raise
    record(folder=result.folder)
    return result


def _sync_pages(client, token: str, cursor: str | None) -> tuple[list[dict], str]:
    """All /transactions/sync pages from `cursor` (None = full history). Restarts from `cursor` if Plaid reports
    that the data changed during pagination, so a run never stores a partial or inconsistent sync."""
    for _ in range(MAX_PAGINATION_RESTARTS):
        pages, next_cursor = [], cursor
        try:
            while True:
                kwargs = {"access_token": token, "count": PAGE_SIZE}
                if next_cursor:
                    kwargs["cursor"] = next_cursor
                page = client.transactions.sync(**kwargs)
                pages.append(_to_json(page))
                next_cursor = page.next_cursor
                if not page.has_more:
                    return pages, next_cursor
        except ApiError as exc:
            if plaid_error(exc).get("error_code") != MUTATION_DURING_PAGINATION:
                raise
    raise FetchError(f"Transactions kept changing during pagination ({MAX_PAGINATION_RESTARTS} attempts); try later.")


def fetch(settings: Settings, label: str, *, client=None, now: dt.datetime | None = None,
          full: bool = False) -> FetchResult:
    """Pull everything new for one connection since its last run and write one raw folder (under the run lock).

    `full`: start from no cursor instead, so Plaid sends again every transaction the bank still serves (a full
    re-sync). It repairs a history with a missing fetch folder, see the Plaid transform in bkanalysis. Read-only
    like any fetch: no new connection, no Trial slot."""
    with raw_files_handler.fetch_lock(settings.plaid_path):
        client = client or secret_store.make_client(settings.secrets_path, settings.environment)
        return _run_and_log_attempt(
            settings, label, lambda: _fetch_unlocked(settings, label, client, now=now, full=full), now)


def _fetch_unlocked(settings: Settings, label: str, client, *, now: dt.datetime | None = None,
                    full: bool = False) -> FetchResult:
    """fetch() without taking the lock or logging: the caller does both."""
    conn = settings.connections.get(label)
    if conn is None:
        raise FetchError(f"Unknown connection {label!r}: add a [connection:{label}] section to bkconfig.ini.")
    if not conn.enabled:
        raise FetchError(f"Connection {label!r} is disabled in bkconfig.ini (enabled = false).")

    env = settings.environment
    # Where the last fetch stopped: the newest stored folder's cursor (None = first fetch, full history). A full
    # re-sync starts from None on purpose.
    conn_dir = raw_files_handler.connection_dir(settings.plaid_path, env, label)
    cursor_before = None if full else raw_files_handler.latest_cursor(conn_dir)
    started = now or dt.datetime.now(dt.timezone.utc)

    token = secret_store.access_token(settings.secrets_path, env, label)
    # Three read-only calls: what changed since the cursor, current balances, connection status (errors, consent).
    pages, cursor_after = _sync_pages(client, token, cursor_before)
    accounts = _to_json(client.accounts.get(access_token=token))
    item = _to_json(client.item.get(access_token=token))

    counts = {k: sum(len(p[k]) for p in pages) for k in ("added", "modified", "removed")}
    # Metadata saved with the fetch: enough to audit it and to continue from cursor_after next time.
    manifest = {
        "format": 1,
        "fetched_at": started.isoformat(timespec="seconds"),
        "env": env,
        "label": label,
        "item_id": item["item"]["item_id"],
        "institution_id": item["item"].get("institution_id"),
        "cursor_before": cursor_before,
        "cursor_after": cursor_after,
        "pages": len(pages),
        "counts": counts,
        "transactions_update_status": pages[-1].get("transactions_update_status") if pages else None,
        "accounts": [
            {k: a.get(k) for k in ("account_id", "name", "mask", "type", "subtype")} for a in accounts["accounts"]
        ],
        "request_ids": [p.get("request_id") for p in pages] + [accounts.get("request_id"), item.get("request_id")],
        "plaid_python": getattr(plaid, "__version__", None),
        "api_version": API_VERSION,
    }
    # Written even when nothing changed: the balances are new, and the folder proves the fetch happened.
    folder = raw_files_handler.write_fetch_to_disk(
        conn_dir,
        started,
        {raw_files_handler.TRANSACTIONS_FILE: pages, raw_files_handler.ACCOUNTS_FILE: accounts,
         raw_files_handler.ITEM_FILE: item},
        manifest,
    )
    return FetchResult(
        label=label,
        folder=folder,
        accounts=len(accounts["accounts"]),
        update_status=manifest["transactions_update_status"],
        first_sync=cursor_before is None,
        **counts,
    )


def fetch_many(settings: Settings, labels: list[str] | None = None,
               full: bool = False) -> list[tuple[str, FetchResult | Exception]]:
    """Fetch several connections (default: every enabled one; a label given twice is fetched once) under the run
    lock. One connection's failure doesn't stop the others; a failure to build the Plaid client stops the run.
    `full`: a full re-sync of each (see fetch)."""
    labels = list(dict.fromkeys(labels or settings.enabled_labels()))
    results: list[tuple[str, FetchResult | Exception]] = []
    with raw_files_handler.fetch_lock(settings.plaid_path):
        client = secret_store.make_client(settings.secrets_path, settings.environment)
        for label in labels:
            try:
                attempt = lambda label=label: _fetch_unlocked(settings, label, client, full=full)  # noqa: E731
                results.append((label, _run_and_log_attempt(settings, label, attempt)))
            except Exception as exc:  # noqa: BLE001 -- reported per connection by the caller (and in the fetch log)
                results.append((label, exc))
    return results
