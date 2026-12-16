"""Plaid API pieces shared by fetch, link and reauth: API version, environments, errors and Hosted Link sessions.

Holds no secret and makes no decision: the client is built by `secret_store.make_client`, and what to do with a
completed sign-in belongs to `link` (exchange a new connection's token) or `reauth` (nothing to exchange).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import httpx
from plaid import PlaidEnvironment
from plaid.core.api_error import ApiError

from bkfeed.config import ENVIRONMENTS

API_VERSION = "2020-09-14"  # pinned, as in Plaid's quickstart
PLAID_ENVIRONMENTS = {"sandbox": PlaidEnvironment.SANDBOX, "production": PlaidEnvironment.PRODUCTION}
if set(PLAID_ENVIRONMENTS) != set(ENVIRONMENTS):  # pragma: no cover -- config.ENVIRONMENTS is the one list
    raise RuntimeError("PLAID_ENVIRONMENTS must cover exactly config.ENVIRONMENTS")

# Hosted Link sessions (Plaid hosts the sign-in page: no web server, no redirect URI, no webhook).
CLIENT_NAME = "Homelab Finance"
CLIENT_USER_ID = "homelab-finance-poc"  # opaque, no personal data; kept so existing Link sessions stay consistent
COUNTRY_CODES = ["US"]
URL_LIFETIME_S = 1800

log = logging.getLogger(__name__)


def plaid_error(exc: ApiError) -> dict:
    """error_type / error_code / error_message / request_id of a Plaid API error (the body is a model in SDK v48)."""
    body = exc.body
    if hasattr(body, "dict"):
        body = body.dict()
    if not isinstance(body, dict):
        return {}
    return {k: body.get(k) for k in ("error_type", "error_code", "error_message", "request_id")}


def describe_error(exc: BaseException) -> str:
    """One line for any error, Plaid's included (HTTP status, type, code, message, request ID). Never a secret."""
    if isinstance(exc, ApiError):
        err = plaid_error(exc)
        return (f"HTTP {exc.status_code} {err.get('error_type')}/{err.get('error_code')}: {err.get('error_message')} "
                f"(request {err.get('request_id')})")
    return f"{type(exc).__name__}: {exc}"


def create_hosted_link_token(client, **request):
    """/link/token/create for a Hosted Link session with this app's fixed settings, plus `request` (the products of
    a new connection, or the access token of an existing one for update mode). Returns Plaid's response."""
    return client.link.create_token(
        client_name=CLIENT_NAME,
        language="en",
        country_codes=COUNTRY_CODES,
        user={"client_user_id": CLIENT_USER_ID},
        hosted_link={"url_lifetime_seconds": URL_LIFETIME_S},
        **request,
    )


@dataclass(frozen=True)
class CompletedSession:
    """A Link session in which the person finished signing in."""

    link_session_id: str
    public_token: str | None  # a new connection's one-time token; None in update mode (nothing to exchange)
    institution_id: str | None
    institution_name: str | None


def find_completed_session(client, link_token: str, *,
                           require_public_token: bool) -> tuple[CompletedSession | None, list[str]]:
    """Look through EVERY session of a Link token, so a failed first attempt cannot hide a later success.

    Returns (the completed session, or None if there is none yet; IDs of the sessions that ended without completing).
    A new connection (`require_public_token`) is complete only with a public token to exchange; update mode yields
    none, so any recorded success counts."""
    response = client.link.get_token(link_token=link_token)
    exited = []
    for s in response.link_sessions or []:
        results = s.results.item_add_results if s.results and s.results.item_add_results else []
        for res in results:
            if res.public_token or not require_public_token:
                inst = res.institution
                return CompletedSession(s.link_session_id, res.public_token, getattr(inst, "institution_id", None),
                                        getattr(inst, "name", None)), exited
        success = s.on_success
        if success is not None and (success.public_token or not require_public_token):
            inst = success.metadata.institution if success.metadata else None
            return CompletedSession(s.link_session_id, success.public_token, getattr(inst, "institution_id", None),
                                    getattr(inst, "name", None)), exited
        if s.exit or s.on_exit:
            exited.append(s.link_session_id)
    return None, exited


def wait_for_completed_session(client, link_token: str, *, require_public_token: bool,
                               timeout_s: float = URL_LIFETIME_S, every_s: float = 5,
                               sleep: Callable[[float], None] = time.sleep,
                               clock: Callable[[], float] = time.monotonic,
                               timeout_message: str = "No completed sign-in yet.") -> CompletedSession:
    """Poll the Link session until a sign-in completes. Transient errors and abandoned attempts keep it waiting
    (each abandoned attempt is reported once); raises TimeoutError(timeout_message) at the deadline."""
    deadline, reported = clock() + timeout_s, set()
    while clock() < deadline:
        try:
            done, exited = find_completed_session(client, link_token, require_public_token=require_public_token)
        except (ApiError, httpx.TransportError) as exc:
            log.warning("status check failed (%s); retrying...", describe_error(exc))
            sleep(every_s)
            continue
        if done:
            return done
        for sid in [s for s in exited if s not in reported]:
            log.info("A sign-in attempt ended without completing (link_session_id %s); still waiting...", sid)
            reported.add(sid)
        sleep(every_s)
    raise TimeoutError(timeout_message)
