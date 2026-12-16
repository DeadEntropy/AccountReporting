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

from bkfeed import plaid_utils, secret_store
from bkfeed.config import validate_env_label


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


def _existing_access_token(secrets_path: Path, env: str, label: str) -> str:
    """The token of a connection that must already exist: reauth repairs connections, it never creates one."""
    validate_env_label(env, label)
    if not secret_store.has_item(secrets_path, env, label):
        raise ReauthError(f"No connection {env}/{label} in items.json: re-authentication only repairs an existing "
                          "connection, it never creates one.")
    return secret_store.access_token(secrets_path, env, label)


def start_reauth(secrets_path: Path, env: str, label: str, *, client=None) -> ReauthSession:
    """Create an update-mode Hosted Link session for an existing connection. Writes nothing."""
    token = _existing_access_token(secrets_path, env, label)
    client = client or secret_store.make_client(secrets_path, env)
    # Update mode: the existing access token and NO products (the connection keeps what it was linked with).
    response = plaid_utils.create_hosted_link_token(client, access_token=token)
    return ReauthSession(env, label, response.hosted_link_url, response.link_token, plaid_utils.URL_LIFETIME_S)


def complete_reauth(secrets_path: Path, env: str, label: str, session: ReauthSession, *, client=None,
                    timeout_s: float = plaid_utils.URL_LIFETIME_S, every_s: float = 5,
                    log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic) -> ReauthResult:
    """Wait for the sign-in, then read the connection's state with /item/get to show whether it is repaired."""
    if (session.env, session.label) != (env, label):
        raise ReauthError(f"This session is for {session.env}/{session.label}, not {env}/{label}.")
    client = client or secret_store.make_client(secrets_path, env)
    # Update mode yields no public token: any recorded success completes the session.
    done = plaid_utils.wait_for_completed_session(
        client, session.link_token, require_public_token=False, timeout_s=timeout_s, every_s=every_s, log=log,
        sleep=sleep, clock=clock,
        timeout_message="No completed sign-in before the URL expired. Nothing changed: run reauth again.",
    )
    token = _existing_access_token(secrets_path, env, label)
    item = client.item.get(access_token=token).item
    error = getattr(item, "error", None)
    consent = getattr(item, "consent_expiration_time", None)
    return ReauthResult(env, label, item.item_id, done.link_session_id,
                        getattr(error, "error_code", None) if error else None,
                        consent.isoformat() if hasattr(consent, "isoformat") else consent)


def reset_login_sandbox(secrets_path: Path, label: str, *, client=None) -> None:
    """Sandbox only: force a connection into ITEM_LOGIN_REQUIRED (/sandbox/item/reset_login), to rehearse reauth."""
    token = _existing_access_token(secrets_path, "sandbox", label)
    client = client or secret_store.make_client(secrets_path, "sandbox")
    client.sandbox.reset_item_login(access_token=token)
