"""bkfeed.reauth (update mode) and `bkfeed reauth`, against a fake Plaid client (no network, fake secrets)."""

import datetime as dt
from types import SimpleNamespace as NS

import httpx
import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from bkfeed import cli, plaid_utils, reauth, secret_store  # noqa: E402
from bkfeed.config import Connection, Settings  # noqa: E402

TOKEN = "access-sandbox-existing"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "_fs_type", lambda path: "ext4")
    folder = tmp_path / "secrets"
    folder.mkdir(mode=0o700)
    secret_store.save_item(folder, "sandbox", "bank-a", access_token=TOKEN, item_id="item-1", institution="Bank A")
    return folder


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def success(sid="s-ok"):
    return NS(link_session_id=sid, on_success=NS(public_token=None, metadata=None), results=None, exit=None,
              on_exit=None)


def exited(sid="s-exit"):
    return NS(link_session_id=sid, on_success=None, results=None, exit=NS(), on_exit=None)


def pending(sid="s-open"):
    return NS(link_session_id=sid, on_success=None, results=None, exit=None, on_exit=None)


class FakeClient:
    def __init__(self, polls=(), error=None, consent=None):
        self.polls = list(polls)  # one list of sessions (or an exception) per get_token call
        self.created, self.item_gets, self.resets = [], [], []
        self.error, self.consent = error, consent
        self.link = NS(create_token=self._create, get_token=self._get_token)
        self.item = NS(get=self._item_get, exchange_public_token=self._no_exchange)
        self.sandbox = NS(reset_item_login=lambda access_token: self.resets.append(access_token))

    def _create(self, **kwargs):
        self.created.append(kwargs)
        return NS(link_token="link-sandbox-upd", hosted_link_url="https://hosted.plaid.com/link/upd")

    def _get_token(self, link_token):
        assert link_token == "link-sandbox-upd"
        result = self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]
        if isinstance(result, Exception):
            raise result
        return NS(link_sessions=result)

    def _item_get(self, access_token):
        self.item_gets.append(access_token)
        return NS(item=NS(item_id="item-1", error=self.error, consent_expiration_time=self.consent))

    def _no_exchange(self, **kwargs):  # update mode must never exchange
        raise AssertionError("update mode must not exchange a public token")


def _run(secrets, client, **kwargs):
    session = reauth.start_reauth(secrets, "sandbox", "bank-a", client=client)
    clock = iter(range(0, 10_000, 5))
    return session, reauth.complete_reauth(secrets, "sandbox", "bank-a", session, client=client,
                                           sleep=lambda s: None, clock=lambda: next(clock), **kwargs)


def test_update_mode_session_uses_existing_token_and_no_products(secrets):
    client = FakeClient()
    session = reauth.start_reauth(secrets, "sandbox", "bank-a", client=client)
    [request] = client.created
    assert request["access_token"] == TOKEN
    assert "products" not in request and "transactions" not in request
    assert request["hosted_link"] == {"url_lifetime_seconds": plaid_utils.URL_LIFETIME_S}
    assert (session.url, session.link_token) == ("https://hosted.plaid.com/link/upd", "link-sandbox-upd")


def test_repaired_connection_writes_nothing_and_never_exchanges(secrets):
    before = _snapshot(secrets)
    client = FakeClient(polls=[[pending()], [exited(), success()]],
                        consent=dt.datetime(2027, 12, 20, tzinfo=dt.timezone.utc))
    _, result = _run(secrets, client)
    assert (result.item_id, result.link_session_id, result.error_code) == ("item-1", "s-ok", None)
    assert result.consent_expires.startswith("2027-12-20")
    assert client.item_gets == [TOKEN]
    assert _snapshot(secrets) == before  # items.json, backups: untouched, nothing added


def test_error_still_reported_after_sign_in(secrets):
    client = FakeClient(polls=[[success()]], error=NS(error_code="ITEM_LOGIN_REQUIRED"))
    _, result = _run(secrets, client)
    assert result.error_code == "ITEM_LOGIN_REQUIRED"


def test_transient_errors_keep_waiting(secrets):
    client = FakeClient(polls=[httpx.ReadTimeout("slow"), [success()]])
    _, result = _run(secrets, client)
    assert result.error_code is None


def test_times_out_without_sign_in(secrets):
    client = FakeClient(polls=[[exited()]])
    with pytest.raises(TimeoutError, match="Nothing changed"):
        _run(secrets, client, timeout_s=30)


def test_refuses_unknown_connection(secrets):
    client = FakeClient()
    with pytest.raises(reauth.ReauthError, match="never creates one"):
        reauth.start_reauth(secrets, "sandbox", "bank-b", client=client)
    assert client.created == []


def test_refuses_session_for_another_connection(secrets):
    client = FakeClient()
    session = reauth.start_reauth(secrets, "sandbox", "bank-a", client=client)
    with pytest.raises(reauth.ReauthError, match="not sandbox/bank-z"):
        reauth.complete_reauth(secrets, "sandbox", "bank-z", session, client=client)


def test_reset_login_sandbox(secrets):
    client = FakeClient()
    reauth.reset_login_sandbox(secrets, "bank-a", client=client)
    assert client.resets == [TOKEN]


def _settings(secrets):
    return Settings(environment="sandbox", connections={"bank-a": Connection("bank-a", None, True)},
                    plaid_path=secrets.parent / "plaid", secrets_path=secrets, data_path=secrets.parent / "data",
                    schedule_time="05:00", timezone="America/New_York")


def test_cli_reauth(secrets, monkeypatch, capsys):
    client = FakeClient(polls=[[success()]])
    monkeypatch.setattr(cli.config, "load", lambda path, env: _settings(secrets))
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    monkeypatch.setattr(reauth.time, "sleep", lambda s: None)
    assert cli.main(["reauth", "bank-a"]) == 0
    out = capsys.readouterr().out
    assert "https://hosted.plaid.com/link/upd" in out and "Repaired" in out and TOKEN not in out


def test_cli_reauth_unknown_label(secrets, monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "load", lambda path, env: _settings(secrets))
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: FakeClient())
    assert cli.main(["reauth", "nope"]) == 1
    assert "never creates one" in capsys.readouterr().err


def test_cli_sends_library_progress_to_stderr_once():
    import logging

    cli.setup_logging()
    cli.setup_logging()  # idempotent: one handler, however often main() runs
    logger = logging.getLogger("bkfeed")
    ours = [h for h in logger.handlers if getattr(h, "_bkfeed", False)]
    assert len(ours) == 1 and logger.level == logging.INFO
    assert logging.getLogger("bkfeed.plaid_utils").getEffectiveLevel() == logging.INFO
