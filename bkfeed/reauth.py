"""Re-authenticating a connection (Plaid "update mode"), when the bank asks for a new sign-in.

Banks end a connection's access now and then: a password change, a new consent request, an expired consent. The
fetch then fails with ITEM_LOGIN_REQUIRED (`bkfeed status` shows "needs sign-in"); the other connections keep
updating. Update mode repairs the connection **on Plaid's side**:

    session = start_reauth(secrets_path, env, label)     # a Hosted Link URL for THIS connection
    # open session.url in a desktop browser and sign in at the bank
    result = complete_reauth(secrets_path, env, label, session)

What it never does, unlike linking (link.py):
- **No new connection and no Trial slot**: the session is created with the existing access token.
- **No new token**: the access token and item ID stay the same, and nothing is exchanged. Plaid's guidance: in update
  mode the sign-in yields no public token to exchange, and the existing access token keeps working.
- **No write to the secrets folder**: items.json and the backups are only read. Nothing is saved before sign-in
  either, since an interrupted re-authentication loses nothing: run it again for a fresh URL.

That is why, unlike linking, this is a command (`bkfeed reauth <label>`). It also works on a healthy connection, to
renew a consent before it expires. The next fetch continues from the stored cursor and catches up on everything
missed while the connection was broken, as far back as the bank serves history (Capital One: ~90 days).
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
from bkfeed.link import CLIENT_NAME, CLIENT_USER_ID, COUNTRY_CODES, URL_LIFETIME_S, describe_error


class ReauthError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReauthSession:
    env: str
    label: str
    url: str  # Hosted Link sign-in page for this connection. Don't share or log it
    link_token: str  # needed to check the session; held in memory only
    expires_in_s: int


@dataclass(frozen=True)
class ReauthResult:
    env: str
    label: str
    item_id: str
    link_session_id: str
    error_code: str | None  # the item's error after the sign-in, from /item/get: None when repaired
    consent_expires: str | None


def _token(secrets_path: Path, env: str, label: str) -> str:
    if env not in ENVIRONMENTS:
        raise ValueError(f"env must be one of {ENVIRONMENTS}, got {env!r}")
    if not LABEL_PATTERN.match(label):
        raise ValueError(f"Invalid label {label!r}: lowercase letters, digits and '-' only")
    if not secret_store.has_item(secrets_path, env, label):
        raise ReauthError(f"No connection {env}/{label} in items.json: re-authentication only repairs an existing "
                          "connection, it never creates one.")
    return secret_store.access_token(secrets_path, env, label)


def start_reauth(secrets_path: Path, env: str, label: str, *, client=None) -> ReauthSession:
    """Create an update-mode Hosted Link session for an existing connection. Writes nothing."""
    token = _token(secrets_path, env, label)
    client = client or secret_store.make_client(secrets_path, env)
    try:
        # Update mode: the existing access token and NO products (the connection keeps what it was linked with).
        response = client.link.create_token(
            client_name=CLIENT_NAME,
            language="en",
            country_codes=COUNTRY_CODES,
            user={"client_user_id": CLIENT_USER_ID},
            access_token=token,
            hosted_link={"url_lifetime_seconds": URL_LIFETIME_S},
        )
    finally:
        del token
    return ReauthSession(env, label, response.hosted_link_url, response.link_token, URL_LIFETIME_S)


def find_completion(client, link_token: str) -> tuple[str | None, list[str]]:
    """(link_session_id of a completed sign-in or None; IDs of sessions that ended without one). Every session is
    checked, so an abandoned first attempt cannot hide a later success. Update mode has no public token to look for:
    a session counts as completed when Plaid recorded a success for it."""
    response = client.link.get_token(link_token=link_token)
    exited = []
    for s in response.link_sessions or []:
        results = s.results.item_add_results if s.results and s.results.item_add_results else []
        if s.on_success is not None or results:
            return s.link_session_id, exited
        if s.exit or s.on_exit:
            exited.append(s.link_session_id)
    return None, exited


def complete_reauth(secrets_path: Path, env: str, label: str, session: ReauthSession, *, client=None,
                    timeout_s: float = URL_LIFETIME_S, every_s: float = 5, log: Callable[[str], None] = print,
                    sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic) -> ReauthResult:
    """Wait for the sign-in, then read the connection's state with /item/get to show whether it is repaired."""
    if (session.env, session.label) != (env, label):
        raise ReauthError(f"This session is for {session.env}/{session.label}, not {env}/{label}.")
    client = client or secret_store.make_client(secrets_path, env)
    deadline, reported, done = clock() + timeout_s, set(), None
    while clock() < deadline:
        try:
            done, exited = find_completion(client, session.link_token)
        except (ApiError, httpx.TransportError) as exc:
            log(f"status check failed ({describe_error(exc)}); retrying...")
            sleep(every_s)
            continue
        if done:
            break
        for sid in [s for s in exited if s not in reported]:
            log(f"A sign-in attempt ended without completing (link_session_id {sid}); still waiting...")
            reported.add(sid)
        sleep(every_s)
    if not done:
        raise TimeoutError("No completed sign-in before the URL expired. Nothing changed: run reauth again.")

    token = _token(secrets_path, env, label)
    try:
        item = client.item.get(access_token=token).item
    finally:
        del token
    error = getattr(item, "error", None)
    consent = getattr(item, "consent_expiration_time", None)
    return ReauthResult(env, label, item.item_id, done, getattr(error, "error_code", None) if error else None,
                        consent.isoformat() if hasattr(consent, "isoformat") else consent)


def reset_login_sandbox(secrets_path: Path, label: str, *, client=None) -> None:
    """Sandbox only: force a connection into ITEM_LOGIN_REQUIRED (/sandbox/item/reset_login), to rehearse reauth."""
    token = _token(secrets_path, "sandbox", label)
    client = client or secret_store.make_client(secrets_path, "sandbox")
    try:
        client.sandbox.reset_item_login(access_token=token)
    finally:
        del token
