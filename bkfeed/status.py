"""Status: is each connection healthy, and if not, what to do about it.

Offline: reads only what fetches already wrote (the raw folders and the fetch log). No Plaid call, no secret, no
lock, so it is safe to run at any time, also while a fetch is running.

Per connection it combines:
- the newest raw folder: time of the last successful fetch, and its `item_get.json` (Plaid's view of the connection:
  error, consent expiry, when Plaid last got data from the bank);
- the fetch log (fetch_log.py): failed attempts, which write no folder.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

from bkfeed import fetch_log, raw_files_handler
from bkfeed.config import Settings

# States, from the most to the least urgent. Only "ok" and "disabled" need nothing from you.
NEEDS_SIGN_IN = "needs sign-in"  # the bank ended the access: re-authenticate (update mode, same connection, no slot)
FAILING = "failing"  # the last fetch failed for another reason (often temporary: the next run retries)
CONSENT_SOON = "consent expires soon"  # still working; re-authenticate before the date to avoid a gap
STALE = "stale"  # no successful fetch for too long, though no failure was logged (the job isn't running?)
NEVER_FETCHED = "never fetched"
DISABLED = "disabled"
OK = "ok"
HEALTHY = (OK, DISABLED)

# Plaid error codes that only a new sign-in at the bank fixes.
SIGN_IN_CODES = frozenset({"ITEM_LOGIN_REQUIRED"})
CONSENT_WARNING = dt.timedelta(days=30)
STALE_AFTER = dt.timedelta(days=2)  # daily fetches: one missed run is tolerated, two are not


@dataclass(frozen=True)
class ConnectionStatus:
    label: str
    state: str
    detail: str
    last_success: str | None  # ISO time of the newest raw folder
    last_attempt: str | None  # ISO time of the newest logged attempt, successful or not
    error: dict | None  # the error behind NEEDS_SIGN_IN / FAILING
    consent_expires: str | None
    bank_data_updated: str | None  # when Plaid last got transactions from the bank (item status)
    accounts: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_time(value: str | None) -> dt.datetime | None:
    """An ISO time as Plaid and bkfeed write it ('Z' or an offset; UTC when none), or None if missing or invalid."""
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _is(value, kind) -> bool:
    """`value` is missing (None) or of type `kind`."""
    return value is None or isinstance(value, kind)


def _well_formed(manifest, item_response) -> bool:
    """The fields status reads have the types fetch writes (valid JSON can still be the wrong shape, e.g. null)."""
    if not isinstance(manifest, dict) or not isinstance(item_response, dict):
        return False
    item, plaid_status = item_response.get("item"), item_response.get("status")
    return (_is(manifest.get("accounts"), list) and _is(item, dict) and _is(plaid_status, dict)
            and _is((item or {}).get("error"), dict) and _is((plaid_status or {}).get("transactions"), dict))


def _damaged(name: str, why: str) -> dict:
    return {"error_type": "UnreadableFetch", "error_message": f"fetch folder {name} {why}; move it aside"}


def _read_latest(latest, last_logged_folder: str | None) -> tuple[dict, dict, dict | None]:
    """(manifest, /item/get response, None) of the newest fetch folder, or ({}, {}, an error) if it is damaged: its
    files can't be read or have the wrong shape, or the newest folder the fetch log reports as written is gone or
    lost its manifest (list_fetches skips it, so the previous folder would otherwise look current). A damaged folder
    makes the connection `failing`; it never stops `status`."""
    if last_logged_folder and (latest is None or last_logged_folder > latest.name):
        return {}, {}, _damaged(last_logged_folder, "was written but is missing or has no manifest")
    if latest is None:
        return {}, {}, None
    try:
        manifest, item_response = raw_files_handler.read_manifest(latest), raw_files_handler.read_item(latest)
    except (OSError, ValueError) as exc:
        return {}, {}, _damaged(latest.name, f"can't be read ({type(exc).__name__})")
    if not _well_formed(manifest, item_response):
        return {}, {}, _damaged(latest.name, "has files of the wrong shape")
    return manifest, item_response, None


def connection_status(settings: Settings, label: str, log: list[dict], now: dt.datetime,
                      command_prefix: str = "bkfeed") -> ConnectionStatus:
    """Status of one connection from its raw folders and its fetch log entries. `command_prefix` starts the
    suggested fix (e.g. 'bkfeed --env production'), so it runs against the same environment and settings."""
    env = settings.environment
    conn_dir = raw_files_handler.connection_dir(settings.plaid_path, env, label)
    try:
        fetches, unlisted = raw_files_handler.list_fetches(conn_dir), None
    except OSError as exc:  # e.g. a folder that can't be opened: this connection is failing, the others still report
        fetches, unlisted = [], {"error_type": "UnreadableFetch",
                                 "error_message": f"can't list the fetch folders in {conn_dir} ({type(exc).__name__}); "
                                                  "check their permissions"}
    latest = fetches[-1] if fetches else None
    attempts = [e for e in log if e.get("label") == label]
    last_attempt = attempts[-1] if attempts else None
    logged_folders = [e.get("folder") for e in attempts if e.get("ok") and isinstance(e.get("folder"), str)]
    manifest, item_response, unreadable = _read_latest(latest, logged_folders[-1] if logged_folders else None)
    if unlisted:
        manifest, item_response, unreadable = {}, {}, unlisted
    item = item_response.get("item") or {}

    last_success = parse_time(manifest.get("fetched_at"))
    consent = parse_time(item.get("consent_expiration_time"))
    bank_updated = ((item_response.get("status") or {}).get("transactions") or {}).get("last_successful_update")

    # The error that matters: a failed attempt newer than the last success, else an error Plaid reported on the item.
    error = None
    if last_attempt and not last_attempt.get("ok"):
        failed_at = parse_time(last_attempt.get("time"))
        if last_success is None or (failed_at and failed_at >= last_success):
            error = last_attempt.get("error") or {}
            if not isinstance(error, dict):
                error = {"error_message": str(error)}
    if error is None and item.get("error"):
        error = item["error"]
    if error is None and unreadable:
        error = unreadable

    def described(err: dict) -> str:
        code = err.get("error_code") or err.get("error_type") or "error"
        message = err.get("error_message")
        return f"{code}: {message}" if message else code

    if not settings.connections[label].enabled:
        state, detail = DISABLED, "enabled = false in bkconfig.ini"
    elif error is not None and error.get("error_code") in SIGN_IN_CODES:
        state, detail = NEEDS_SIGN_IN, f"{error['error_code']} -> {command_prefix} reauth {label}"
    elif error is not None:
        state, detail = FAILING, described(error)
    elif consent is not None and consent <= now:
        state, detail = NEEDS_SIGN_IN, f"consent expired {consent:%Y-%m-%d} -> {command_prefix} reauth {label}"
    elif latest is None:
        state, detail = NEVER_FETCHED, "no successful fetch yet"
    elif consent is not None and consent - now <= CONSENT_WARNING:
        state, detail = CONSENT_SOON, f"consent expires {consent:%Y-%m-%d} -> {command_prefix} reauth {label} before then"
    elif last_success is None or now - last_success > STALE_AFTER:
        state, detail = STALE, f"no fetch for more than {STALE_AFTER.days} days; is the daily job running?"
    else:
        state, detail = OK, ""

    return ConnectionStatus(
        label=label,
        state=state,
        detail=detail,
        last_success=last_success.isoformat(timespec="seconds") if last_success else None,
        last_attempt=last_attempt.get("time") if last_attempt else None,
        error=error,
        consent_expires=consent.isoformat(timespec="seconds") if consent else None,
        bank_data_updated=bank_updated,
        accounts=len(manifest.get("accounts") or []) if latest else None,
    )


def status(settings: Settings, now: dt.datetime | None = None,
           command_prefix: str = "bkfeed") -> list[ConnectionStatus]:
    """Status of every connection in bkconfig.ini, in the order they are configured."""
    now = now or dt.datetime.now(dt.timezone.utc)
    log = fetch_log.read(settings.plaid_path, settings.environment)
    return [connection_status(settings, label, log, now, command_prefix) for label in settings.connections]
