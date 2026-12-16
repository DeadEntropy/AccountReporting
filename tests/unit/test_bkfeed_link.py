"""bkfeed.link: Hosted Link flow and its guards, against a fake Plaid client (no network, fake secrets)."""

import json
from types import SimpleNamespace as NS

import httpx
import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from plaid.core.api_error import ApiError  # noqa: E402

from bkfeed import link, plaid_utils, secret_store  # noqa: E402

WANTED = "ins_56"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "_fs_type", lambda path: "ext4")
    folder = tmp_path / "secrets"
    folder.mkdir(mode=0o700)
    return folder


def session(sid, *, public_token=None, institution=None, exited=False):
    inst = NS(institution_id=institution[0], name=institution[1]) if institution else None
    results = NS(item_add_results=[NS(public_token=public_token, institution=inst)]) if public_token else None
    return NS(link_session_id=sid, results=results, on_success=None, exit=NS() if exited else None, on_exit=None)


class FakeLink:
    def __init__(self, sessions=None):
        self.sessions = sessions or []
        self.created = []

    def create_token(self, **kwargs):
        self.created.append(kwargs)
        return NS(link_token="link-sandbox-1", hosted_link_url="https://hosted.plaid.com/link/x")

    def get_token(self, link_token):
        sessions = self.sessions.pop(0) if self.sessions and isinstance(self.sessions[0], list) else self.sessions
        return NS(link_sessions=sessions)


class FakeItem:
    def __init__(self, failures=()):
        self.failures = list(failures)
        self.exchanges = 0
        self.got = []

    def exchange_public_token(self, public_token):
        self.exchanges += 1
        if self.failures:
            raise self.failures.pop(0)
        return NS(access_token="access-sandbox-new", item_id="item-new")

    def get(self, access_token):
        self.got.append(access_token)
        return NS(item=NS(item_id="item-new"))


def fake_client(sessions=None, failures=()):
    return NS(link=FakeLink(sessions), item=FakeItem(failures))


def quiet(_msg):
    pass


def no_sleep(_s):
    pass


def api_error(status, error_type="API_ERROR", code="INTERNAL_SERVER_ERROR"):
    return ApiError(status_code=status, body={"error_type": error_type, "error_code": code,
                                              "error_message": "m", "request_id": "r"})


# --- start_link -----------------------------------------------------------------------------------------------------


def test_start_link_saves_session_before_returning_url(secrets):
    client = fake_client()
    s = link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert s.url.startswith("https://")
    assert secret_store.pending_link(secrets)["link_token"] == "link-sandbox-1"
    assert (secrets / secret_store.PENDING_FILE).stat().st_mode & 0o777 == 0o600
    created = client.link.created[0]
    assert created["products"] == ["transactions"]
    assert created["transactions"] == {"days_requested": 730}


def private_file(path, data):
    path.write_text(json.dumps(data))
    path.chmod(0o600)


@pytest.mark.parametrize("where", ["items", "backup", "recovery"])
def test_start_link_refuses_label_already_stored(secrets, where):
    entry = {"env": "production", "label": "chase", "access_token": "access-production-x", "item_id": "i1"}
    if where == "items":
        private_file(secrets / secret_store.ITEMS_FILE, {"production": {"chase": entry}})
    elif where == "backup":
        (secrets / secret_store.BACKUP_DIR).mkdir(mode=0o700)
        private_file(secrets / secret_store.BACKUP_DIR / "production-chase-i1.json", entry)
    else:
        private_file(secrets / "RECOVERY-production-chase-20261215T000000Z-ab12.json", entry)
    client = fake_client()
    with pytest.raises(link.LinkError, match="already stored"):
        link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert client.link.created == []


def test_start_link_not_blocked_by_a_label_with_the_same_prefix(secrets):
    (secrets / secret_store.BACKUP_DIR).mkdir(mode=0o700)
    private_file(secrets / secret_store.BACKUP_DIR / "production-chase-2-i1.json",
                 {"env": "production", "label": "chase-2", "access_token": "a", "item_id": "i1"})
    private_file(secrets / "RECOVERY-production-chase-2-20261215T000000Z-ab12.json",
                 {"env": "production", "label": "chase-2", "access_token": "a", "item_id": "i1"})
    assert secret_store.token_locations(secrets, "production", "chase") == []
    link.start_link(secrets, "production", "chase", WANTED, client=fake_client())


def test_start_link_refuses_to_replace_completed_sign_in(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    with pytest.raises(link.LinkError, match="completed sign-in"):
        link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert secret_store.pending_link(secrets)["link_token"] == "link-old"


def test_start_link_replaces_abandoned_session(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    client = fake_client([session("s1", exited=True)])
    link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert secret_store.pending_link(secrets)["link_token"] == "link-sandbox-1"


@pytest.mark.parametrize("env, label", [("development", "chase"), ("production", "Chase"), ("production", "../x")])
def test_start_link_validates_target(secrets, env, label):
    with pytest.raises(ValueError):
        link.start_link(secrets, env, label, WANTED, client=fake_client())


# --- find_sign_in / wait --------------------------------------------------------------------------------------------


def test_find_sign_in_looks_past_failed_attempts():
    client = fake_client([session("s1", exited=True),
                          session("s2", public_token="public-x", institution=(WANTED, "Chase"))])
    sign_in, exited = plaid_utils.find_completed_session(client, "link", require_public_token=True)
    assert sign_in.public_token == "public-x" and sign_in.institution_id == WANTED
    assert exited == ["s1"]


def test_find_sign_in_reads_on_success():
    success = NS(public_token="public-y", metadata=NS(institution=NS(institution_id=WANTED, name="Chase")))
    s = NS(link_session_id="s1", results=None, on_success=success, exit=None, on_exit=None)
    sign_in, _ = plaid_utils.find_completed_session(fake_client([s]), "link", require_public_token=True)
    assert sign_in.public_token == "public-y"


def test_wait_for_sign_in_survives_transient_errors():
    calls = iter([httpx.ConnectTimeout("t"), ([session("s1", exited=True)], None),
                  ([session("s2", public_token="p", institution=(WANTED, "Chase"))], None)])

    class Flaky:
        def get_token(self, link_token):
            nxt = next(calls)
            if isinstance(nxt, Exception):
                raise nxt
            return NS(link_sessions=nxt[0])

    logs = []
    sign_in = plaid_utils.wait_for_completed_session(NS(link=Flaky()), "link", require_public_token=True, log=logs.append, sleep=no_sleep)
    assert sign_in.link_session_id == "s2"
    assert any("retrying" in m for m in logs) and any("s1" in m for m in logs)


def test_wait_for_sign_in_times_out():
    ticks = iter(range(100))
    with pytest.raises(TimeoutError):
        plaid_utils.wait_for_completed_session(fake_client([]), "link", require_public_token=True, timeout_s=3, log=quiet, sleep=no_sleep,
                              clock=lambda: next(ticks))


# --- exchange -------------------------------------------------------------------------------------------------------


def test_exchange_retries_timeouts_and_5xx():
    client = fake_client(failures=[httpx.ReadTimeout("t"), api_error(503)])
    assert link.exchange_with_retry(client, "p", log=quiet, sleep=no_sleep).access_token == "access-sandbox-new"
    assert client.item.exchanges == 3


def test_exchange_does_not_retry_client_errors():
    client = fake_client(failures=[api_error(400, "INVALID_INPUT", "INVALID_PUBLIC_TOKEN")])
    with pytest.raises(ApiError):
        link.exchange_with_retry(client, "p", log=quiet, sleep=no_sleep)
    assert client.item.exchanges == 1


def test_exchange_gives_up():
    client = fake_client(failures=[httpx.ReadTimeout("t")] * 3)
    with pytest.raises(link.LinkError, match="retrying is safe"):
        link.exchange_with_retry(client, "p", attempts=3, log=quiet, sleep=no_sleep)


# --- complete_link --------------------------------------------------------------------------------------------------


def test_complete_link_saves_verifies_and_clears(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert result.verified and result.item_id == "item-new" and result.institution_name == "Chase"
    assert result.saved_in == secrets / secret_store.ITEMS_FILE
    assert secret_store.access_token(secrets, "production", "chase") == "access-sandbox-new"
    assert client.item.got == ["access-sandbox-new"]
    assert secret_store.pending_link(secrets) is None
    backup = secrets / secret_store.BACKUP_DIR / "production-chase-item-new.json"
    assert backup.stat().st_mode & 0o777 == 0o400


def test_complete_link_wrong_bank_is_not_exchanged(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client([session("s1", public_token="public-x", institution=("ins_1", "Chase (Dopplebank)"))])
    with pytest.raises(link.WrongInstitutionError, match="no slot used"):
        link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert client.item.exchanges == 0
    assert secret_store.pending_link(secrets) is None
    assert not secret_store.has_item(secrets, "production", "chase")


def test_complete_link_unknown_bank_needs_explicit_ok(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client([session("s1", public_token="public-x", institution=(None, None))])
    with pytest.raises(link.LinkError, match="accept_unknown_institution"):
        link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert client.item.exchanges == 0
    assert secret_store.pending_link(secrets) is not None  # kept: can still be collected
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep,
                                accept_unknown_institution=True)
    assert result.verified


def test_complete_link_needs_matching_pending_session(secrets):
    with pytest.raises(link.LinkError, match="start_link first"):
        link.complete_link(secrets, "production", "chase", WANTED, client=fake_client(), log=quiet)
    secret_store.save_pending_link(secrets, "production", "wells-fargo", "link-1")
    with pytest.raises(link.LinkError, match="wells-fargo"):
        link.complete_link(secrets, "production", "chase", WANTED, client=fake_client(), log=quiet)


def test_complete_link_falls_back_to_recovery_file(secrets, monkeypatch):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")

    def broken_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(secret_store, "save_item", broken_save)
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert result.saved_in.name.startswith("RECOVERY-production-chase-")
    assert json.loads(result.saved_in.read_text())["access_token"] == "access-sandbox-new"
    assert secret_store.pending_link(secrets) is not None  # kept until the token is in items.json


# --- sandbox shortcut -----------------------------------------------------------------------------------------------


def test_link_sandbox_creates_once(secrets):
    client = fake_client()
    client.sandbox = NS(create_public_token=lambda **kw: NS(public_token="public-sandbox"))
    client.institutions = NS(get_by_id=lambda **kw: NS(institution=NS(
        institution_id=link.SANDBOX_TEST_INSTITUTION, name="First Platypus Bank", oauth=False,
        products=["transactions"], status=None)))
    result = link.link_sandbox(secrets, "platypus-test", client=client)
    assert result.institution_name == "First Platypus Bank"
    assert secret_store.has_item(secrets, "sandbox", "platypus-test")
    assert link.link_sandbox(secrets, "platypus-test", client=client) is None
    assert client.item.exchanges == 1


def test_describe_error():
    assert "INVALID_INPUT/INVALID_PUBLIC_TOKEN" in plaid_utils.describe_error(api_error(400, "INVALID_INPUT",
                                                                                 "INVALID_PUBLIC_TOKEN"))
    assert plaid_utils.describe_error(ValueError("x")) == "ValueError: x"


def test_cli_does_not_expose_linking():
    from bkfeed import cli

    commands = cli.build_parser()._subparsers._group_actions[0].choices
    assert not {"link", "resume-link"} & set(commands)


# --- review fixes: pending session kept on transient errors, resume, verification from disk -------------------------


class FailingLink(FakeLink):
    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def get_token(self, link_token):
        raise self.exc


def test_start_link_keeps_pending_session_on_transient_error(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    for exc in (api_error(500), httpx.ConnectTimeout("t")):
        client = NS(link=FailingLink(exc), item=FakeItem())
        with pytest.raises(link.LinkError, match="Could not check"):
            link.start_link(secrets, "production", "chase", WANTED, client=client)
        assert client.link.created == []
        assert secret_store.pending_link(secrets)["link_token"] == "link-old"


def test_start_link_replaces_expired_session(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    client = NS(link=FailingLink(api_error(400, "INVALID_INPUT", "INVALID_LINK_TOKEN")), item=FakeItem())
    link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert secret_store.pending_link(secrets)["link_token"] == "link-sandbox-1"


def test_start_link_checks_other_env_session_with_its_own_client(secrets, monkeypatch):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    other = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: other if env == "production" else None)
    with pytest.raises(link.LinkError, match="completed sign-in"):
        link.start_link(secrets, "sandbox", "rehearsal", "ins_127287", client=fake_client())


def test_start_link_ignores_pending_session_already_saved(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-production-x", item_id="i1")
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    link.start_link(secrets, "production", "wells-fargo", "ins_127991", client=client)
    assert secret_store.pending_link(secrets)["label"] == "wells-fargo"


def test_complete_link_resumes_after_save_without_exchanging(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-sandbox-new", item_id="item-new",
                    institution="Chase")
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert result.verified and result.institution_name == "Chase"
    assert client.item.exchanges == 0
    assert secret_store.pending_link(secrets) is None


def test_complete_link_verifies_recovery_copy_from_disk(secrets, monkeypatch):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    monkeypatch.setattr(secret_store, "save_item", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    real_read = secret_store.access_token_from
    read = []
    monkeypatch.setattr(secret_store, "access_token_from",
                        lambda path, env, label: read.append(path) or real_read(path, env, label))
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert read == [result.saved_in] and result.saved_in.name.startswith("RECOVERY-")
    assert result.verified


def test_complete_link_reports_unverified_when_disk_copy_unreadable(secrets, monkeypatch):
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    monkeypatch.setattr(secret_store, "access_token_from", lambda *a: (_ for _ in ()).throw(OSError("gone")))
    client = fake_client([session("s1", public_token="public-x", institution=(WANTED, "Chase"))])
    logs = []
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=logs.append,
                                sleep=no_sleep)
    assert not result.verified and client.item.got == []
    assert any("verifying it failed" in m for m in logs)


def test_complete_link_resumes_from_recovery_file_without_exchanging(secrets):
    private_file(secrets / "RECOVERY-production-chase-20261215T000000Z-ab12.json",
                 {"env": "production", "label": "chase", "access_token": "access-sandbox-new", "item_id": "item-new",
                  "institution": "Chase"})
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client()
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert result.verified and result.saved_in == secrets / secret_store.ITEMS_FILE
    assert client.item.exchanges == 0
    assert secret_store.access_token(secrets, "production", "chase") == "access-sandbox-new"
    assert secret_store.has_backup(secrets, "production", "chase")
    assert secret_store.pending_link(secrets) is None


def test_start_link_keeps_pending_session_on_invalid_field(secrets):
    secret_store.save_pending_link(secrets, "production", "chase", "link-old")
    client = NS(link=FailingLink(api_error(400, "INVALID_REQUEST", "INVALID_FIELD")), item=FakeItem())
    with pytest.raises(link.LinkError, match="Could not check"):
        link.start_link(secrets, "production", "chase", WANTED, client=client)
    assert secret_store.pending_link(secrets)["link_token"] == "link-old"


def _drop_backups(secrets):
    for p in (secrets / secret_store.BACKUP_DIR).iterdir():
        p.chmod(0o600)
        p.unlink()


def test_complete_link_resume_writes_missing_backup(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-sandbox-new", item_id="item-new")
    _drop_backups(secrets)  # the save stopped between items.json and the backup
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    client = fake_client()
    result = link.complete_link(secrets, "production", "chase", WANTED, client=client, log=quiet, sleep=no_sleep)
    assert result.verified and client.item.exchanges == 0
    assert secret_store.has_backup(secrets, "production", "chase")
    assert secret_store.pending_link(secrets) is None


def test_complete_link_resume_keeps_session_if_backup_still_fails(secrets, monkeypatch):
    secret_store.save_item(secrets, "production", "chase", access_token="access-sandbox-new", item_id="item-new")
    _drop_backups(secrets)
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    monkeypatch.setattr(secret_store, "_write_backup", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(link.LinkError, match="backup is missing or not valid"):
        link.complete_link(secrets, "production", "chase", WANTED, client=fake_client(), log=quiet, sleep=no_sleep)
    assert secret_store.pending_link(secrets) is not None


def test_complete_link_resume_keeps_session_if_backup_does_not_match(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-sandbox-new", item_id="item-new")
    backup = secrets / secret_store.BACKUP_DIR / "production-chase-item-new.json"
    backup.chmod(0o600)
    backup.write_text('{"env": "prod')  # damaged
    backup.chmod(0o400)
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    with pytest.raises(link.LinkError, match="backup is missing or not valid"):
        link.complete_link(secrets, "production", "chase", WANTED, client=fake_client(), log=quiet, sleep=no_sleep)
    assert secret_store.pending_link(secrets) is not None
