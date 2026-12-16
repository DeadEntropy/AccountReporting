"""Linking a bank login (a Plaid Item) through Plaid Hosted Link, and storing its access token safely.

Deliberately **not exposed in the command line**: on the Plaid Trial plan every link uses one of a few connection
slots, and removing a connection does not free its slot. Linking is rare and done by hand, from a notebook, so a
mistyped command or a scheduled job can never create a connection. The steps are:

    client = secret_store.make_client(secrets_path, env)
    info = check_institution(client, "ins_56")                     # read-only: status, OAuth, transactions support
    session = start_link(secrets_path, env, label, "ins_56", client=client)
    # open session.url in a desktop browser, pick the bank, sign in, tick every account
    result = complete_link(secrets_path, env, label, "ins_56", client=client)

Guards, all in code:
- Products are hard-coded to `transactions`: the connection cannot move money or read account numbers.
- `start_link` refuses a label that already has a token anywhere (items.json, a backup, a recovery file), and refuses
  to replace a pending Link session that already holds a completed sign-in.
- The Link session is saved on disk **before** sign-in, so `complete_link` still works after a crash or a kernel
  restart (within the 30-minute life of the public token).
- `complete_link` checks the bank actually signed in to **before** the exchange (the exchange is what uses a slot):
  a wrong pick is discarded without using a slot.
- The exchange is retried on timeouts and 5xx: Plaid returns the same access token for a repeated exchange of the
  same public token (checked in sandbox 2026-12-15: same access token, same Item), so a retry after a lost reply
  recovers the token and never creates a second Item.
- The token is saved at once (atomic write, read back, write-once backup, emergency recovery file on failure), then
  proved to work with /item/get using the copy read back from disk.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
from plaid.core.api_error import ApiError

from bkfeed import secret_store
from bkfeed.config import ENVIRONMENTS, LABEL_PATTERN
from bkfeed.fetch import plaid_error

PRODUCTS = ["transactions"]  # never auth / identity / transfer: the connection stays read-only
DAYS_REQUESTED = 730  # Plaid's maximum; some banks give less (Capital One: 90 days)
URL_LIFETIME_S = 1800
CLIENT_NAME = "Homelab Finance"
CLIENT_USER_ID = "homelab-finance-poc"  # opaque, no personal data; kept so existing Link sessions stay consistent
COUNTRY_CODES = ["US"]
SANDBOX_TEST_INSTITUTION = "ins_109508"  # First Platypus Bank


class LinkError(RuntimeError):
    pass


class WrongInstitutionError(LinkError):
    """The sign-in was to another bank than expected. It was not exchanged: no slot used."""


@dataclass(frozen=True)
class InstitutionInfo:
    institution_id: str
    name: str
    oauth: bool
    supports_transactions: bool
    status: object  # Plaid's status model (login / transactions health), for display


@dataclass(frozen=True)
class LinkSession:
    env: str
    label: str
    institution_id: str
    url: str  # Hosted Link sign-in page: anyone holding it could link THEIR bank to this app. Don't share or log it
    expires_in_s: int


@dataclass(frozen=True)
class SignIn:
    public_token: str
    institution_id: str | None
    institution_name: str | None
    link_session_id: str


@dataclass(frozen=True)
class LinkResult:
    env: str
    label: str
    item_id: str
    institution_name: str | None
    saved_in: Path  # items.json, or a RECOVERY file if items.json could not be written
    verified: bool  # /item/get accepted the token read back from disk


def describe_error(exc: BaseException) -> str:
    """One line for any error, Plaid's included (type, code, message, request ID). Never contains a secret."""
    if isinstance(exc, ApiError):
        err = plaid_error(exc)
        return (f"HTTP {exc.status_code} {err.get('error_type')}/{err.get('error_code')}: {err.get('error_message')} "
                f"(request {err.get('request_id')})")
    return f"{type(exc).__name__}: {exc}"


def _check_target(env: str, label: str) -> None:
    if env not in ENVIRONMENTS:
        raise ValueError(f"env must be one of {ENVIRONMENTS}, got {env!r}")
    if not LABEL_PATTERN.match(label):
        raise ValueError(f"Invalid label {label!r}: lowercase letters, digits and '-' only")


def _refuse_if_stored(secrets_path: Path, env: str, label: str) -> None:
    found = secret_store.stored_anywhere(secrets_path, env, label)
    if found:
        raise LinkError(
            f"A token for {env}/{label} is already stored ({', '.join(found)}): not creating another connection "
            "(Trial slots are never freed). Use secret_store.restore_from_backup, or update mode for a "
            "re-authentication."
        )


def check_institution(client, institution_id: str) -> InstitutionInfo:
    """Read-only check before spending a slot: name, OAuth, transactions support and current health."""
    inst = client.institutions.get_by_id(
        institution_id=institution_id, country_codes=COUNTRY_CODES, options={"include_status": True}
    ).institution
    return InstitutionInfo(
        institution_id=inst.institution_id,
        name=inst.name,
        oauth=bool(inst.oauth),
        supports_transactions="transactions" in (inst.products or []),
        status=inst.status,
    )


def find_sign_in(client, link_token: str) -> tuple[SignIn | None, list[str]]:
    """Look through EVERY session of a Link token, so a failed first attempt cannot hide a later success.
    Returns (the completed sign-in, None if none yet; IDs of the sessions that ended without linking)."""
    response = client.link.get_token(link_token=link_token)
    exited = []
    for s in response.link_sessions or []:
        results = s.results.item_add_results if s.results and s.results.item_add_results else []
        for res in results:
            if res.public_token:
                inst = res.institution
                return SignIn(res.public_token, getattr(inst, "institution_id", None), getattr(inst, "name", None),
                              s.link_session_id), exited
        if s.on_success and s.on_success.public_token:
            inst = s.on_success.metadata.institution if s.on_success.metadata else None
            return SignIn(s.on_success.public_token, getattr(inst, "institution_id", None),
                          getattr(inst, "name", None), s.link_session_id), exited
        if s.exit or s.on_exit:
            exited.append(s.link_session_id)
    return None, exited


# Only an error that says the link token itself is no longer valid proves there is nothing left to collect.
# (INVALID_FIELD is a general validation error, so it keeps the session.)
EXPIRED_LINK_ERRORS = {"INVALID_LINK_TOKEN"}


def _refuse_if_collectable(secrets_path: Path, pending: dict, client) -> None:
    """Refuse to replace a pending session that holds (or may hold) a completed sign-in. Only a session Plaid
    confirms has no completed sign-in, or no longer accepts, may be replaced; a transient error keeps it."""
    where = f"{pending['env']}/{pending['label']}"
    try:
        client = client or secret_store.make_client(secrets_path, pending["env"])
        done, _ = find_sign_in(client, pending["link_token"])
    except ApiError as exc:
        if plaid_error(exc).get("error_code") in EXPIRED_LINK_ERRORS:
            return  # expired: nothing left to collect
        raise LinkError(f"Could not check the pending Link session ({where}): {describe_error(exc)}. Try again; "
                        "if it was abandoned, secret_store.clear_pending_link(secrets_path) removes it.") from exc
    except (httpx.TransportError, secret_store.MissingSecretError) as exc:
        raise LinkError(f"Could not check the pending Link session ({where}): {describe_error(exc)}. Try again; "
                        "if it was abandoned, secret_store.clear_pending_link(secrets_path) removes it.") from exc
    if done:
        raise LinkError(f"The pending Link session ({where}) already has a completed sign-in: collect it with "
                        "complete_link first.")


def start_link(secrets_path: Path, env: str, label: str, institution_id: str, *, client=None,
               days_requested: int = DAYS_REQUESTED) -> LinkSession:
    """Create a Hosted Link session for a new connection and save it on disk before returning its sign-in URL.

    Refuses if the label already has a token, or if an earlier Link session already holds a completed sign-in
    (collect that one with complete_link instead)."""
    _check_target(env, label)
    _refuse_if_stored(secrets_path, env, label)
    client = client or secret_store.make_client(secrets_path, env)

    pending = secret_store.pending_link(secrets_path)
    if pending and not secret_store.has_item(secrets_path, pending["env"], pending["label"]):
        _refuse_if_collectable(secrets_path, pending, client if pending["env"] == env else None)

    response = client.link.create_token(
        client_name=CLIENT_NAME,
        language="en",
        country_codes=COUNTRY_CODES,
        user={"client_user_id": CLIENT_USER_ID},
        products=PRODUCTS,
        transactions={"days_requested": days_requested},
        hosted_link={"url_lifetime_seconds": URL_LIFETIME_S},
    )
    secret_store.save_pending_link(secrets_path, env, label, response.link_token)  # BEFORE anyone signs in
    return LinkSession(env, label, institution_id, response.hosted_link_url, URL_LIFETIME_S)


def wait_for_sign_in(client, link_token: str, *, timeout_s: float = URL_LIFETIME_S, every_s: float = 5,
                     log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
                     clock: Callable[[], float] = time.monotonic) -> SignIn:
    """Poll the Link session until a sign-in completes. Transient errors and abandoned attempts keep it waiting."""
    deadline, reported = clock() + timeout_s, set()
    while clock() < deadline:
        try:
            sign_in, exited = find_sign_in(client, link_token)
        except (ApiError, httpx.TransportError) as exc:
            log(f"status check failed ({describe_error(exc)}); retrying...")
            sleep(every_s)
            continue
        if sign_in:
            return sign_in
        for sid in [s for s in exited if s not in reported]:
            log(f"A sign-in attempt ended without linking (link_session_id {sid}); still waiting...")
            reported.add(sid)
        sleep(every_s)
    raise TimeoutError("No completed sign-in yet. Call complete_link again to keep waiting.")


def exchange_with_retry(client, public_token: str, *, attempts: int = 5, log: Callable[[str], None] = print,
                        sleep: Callable[[float], None] = time.sleep):
    """Exchange the public token. Retrying is safe: re-exchanging the same public token (within its 30 minutes)
    returns the SAME access token and never creates a second Item. Client errors (4xx) are not retried."""
    for i in range(1, attempts + 1):
        try:
            return client.item.exchange_public_token(public_token=public_token)
        except httpx.TransportError as exc:  # timeouts, dropped connections: the reply may have been lost
            err = type(exc).__name__
        except ApiError as exc:
            body = plaid_error(exc)
            if (exc.status_code or 500) < 500 and body.get("error_type") != "RATE_LIMIT_EXCEEDED":
                raise
            err = describe_error(exc)
        if i < attempts:
            wait = min(2 ** i, 30)
            log(f"exchange attempt {i} failed ({err}); retrying in {wait} s...")
            sleep(wait)
    raise LinkError("Exchange failed repeatedly. Call complete_link again within 30 min of signing in: "
                    "retrying is safe.")


def complete_link(secrets_path: Path, env: str, label: str, institution_id: str, *, client=None,
                  accept_unknown_institution: bool = False, timeout_s: float = URL_LIFETIME_S,
                  log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep) -> LinkResult:
    """Wait for the sign-in of the pending session, check the bank, exchange, save the token, verify it.

    Safe to call again after any error or interruption, within 30 minutes of signing in: the session is read from
    disk, and a repeated exchange returns the same token."""
    _check_target(env, label)
    pending = secret_store.pending_link(secrets_path)
    if not pending:
        raise LinkError("No pending Link session: call start_link first.")
    if (pending["env"], pending["label"]) != (env, label):
        raise LinkError(f"The pending Link session is for {pending['env']}/{pending['label']}, not {env}/{label}.")
    client = client or secret_store.make_client(secrets_path, env)
    if secret_store.has_item(secrets_path, env, label):
        # An earlier call saved the token but stopped before the end: finish it, without exchanging again.
        log("Token already saved for this connection: verifying it and finishing.")
        try:
            if secret_store.ensure_backup(secrets_path, env, label):
                log("Its write-once backup was missing: written now.")
        except Exception as exc:  # noqa: BLE001 -- keep the session: the save is not complete without its backup
            raise LinkError(f"The token is in items.json but its backup could not be written ({describe_error(exc)}). "
                            "Fix the cause and call complete_link again (no new exchange).") from exc
        return _finish(secrets_path, env, label, client, secrets_path / secret_store.ITEMS_FILE,
                       secret_store.item_summary(secrets_path, env, label), log)
    if secret_store.has_recovery(secrets_path, env, label) and not secret_store.has_backup(secrets_path, env, label):
        # The token was saved only to a RECOVERY file: put it into items.json, without exchanging again.
        log("Token found in a recovery file: saving it to items.json and finishing.")
        meta = secret_store.save_from_recovery(secrets_path, env, label)
        return _finish(secrets_path, env, label, client, secrets_path / secret_store.ITEMS_FILE, meta, log)
    _refuse_if_stored(secrets_path, env, label)

    sign_in = wait_for_sign_in(client, pending["link_token"], timeout_s=timeout_s, log=log, sleep=sleep)
    log(f"Sign-in completed (link_session_id {sign_in.link_session_id}) at {sign_in.institution_name or '?'} "
        f"({sign_in.institution_id or 'unknown'})")

    # Check the bank BEFORE exchanging: the exchange is what uses a Trial slot.
    if sign_in.institution_id is None and not accept_unknown_institution:
        raise LinkError(
            "Plaid did not report which bank was linked, so it was not exchanged. Check the Link logs on the Plaid "
            "dashboard; if it is the right bank, call again with accept_unknown_institution=True within 30 min of "
            "signing in."
        )
    if sign_in.institution_id is not None and sign_in.institution_id != institution_id:
        secret_store.clear_pending_link(secrets_path)  # abandon this sign-in: start_link can create a fresh URL
        raise WrongInstitutionError(
            f"Signed in to {sign_in.institution_name or '?'} ({sign_in.institution_id}), not {institution_id}. "
            "NOT exchanged: no slot used. Call start_link again and pick the right bank."
        )
    log("Bank matches; exchanging...")

    exchange = exchange_with_retry(client, sign_in.public_token, log=log, sleep=sleep)
    saved_in = secret_store.save_item_safely(secrets_path, env, label, access_token=exchange.access_token,
                                      item_id=exchange.item_id, institution=sign_in.institution_name)
    exchange_item_id = exchange.item_id

    del exchange
    return _finish(secrets_path, env, label, client, saved_in,
                   {"item_id": exchange_item_id, "institution": sign_in.institution_name}, log)


def _finish(secrets_path: Path, env: str, label: str, client, saved_in: Path, meta: dict,
            log: Callable[[str], None]) -> LinkResult:
    """Prove the token works with /item/get, using the copy read back from the file that holds it (never the one in
    memory), then clear the pending session once the token is in items.json."""
    try:
        token = secret_store.access_token_from(saved_in, env, label)
        verified = client.item.get(access_token=token).item.item_id == meta["item_id"]
        del token
    except (ApiError, httpx.TransportError, OSError, KeyError, ValueError, RuntimeError) as exc:
        log(f"Token saved in {saved_in.name}, but verifying it failed ({describe_error(exc)}); check it later.")
        verified = False
    if saved_in == secrets_path / secret_store.ITEMS_FILE:
        secret_store.clear_pending_link(secrets_path)
    return LinkResult(env, label, meta["item_id"], meta.get("institution"), saved_in, verified)


def link_sandbox(secrets_path: Path, label: str, *, institution_id: str = SANDBOX_TEST_INSTITUTION,
                 client=None) -> LinkResult | None:
    """Sandbox only: create a fake connection without any sign-in (/sandbox/public_token/create). Builds its own
    sandbox client (pass one only in tests). Returns None if the label is already linked (nothing to do)."""
    _check_target("sandbox", label)
    if secret_store.stored_anywhere(secrets_path, "sandbox", label):
        return None
    client = client or secret_store.make_client(secrets_path, "sandbox")
    public = client.sandbox.create_public_token(institution_id=institution_id, initial_products=PRODUCTS)
    exchange = client.item.exchange_public_token(public_token=public.public_token)
    name = check_institution(client, institution_id).name
    saved_in = secret_store.save_item_safely(secrets_path, "sandbox", label, access_token=exchange.access_token,
                                      item_id=exchange.item_id, institution=name)
    return LinkResult("sandbox", label, exchange.item_id, name, saved_in, verified=False)
