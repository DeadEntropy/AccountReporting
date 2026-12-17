"""bkfeed.status, bkfeed.fetch_log and the fetch log written by bkfeed.fetch (offline, no real secrets)."""

import datetime as dt
import json

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from plaid import PlaidError  # noqa: E402
from plaid.core.api_error import ApiError  # noqa: E402

from bkfeed import cli, fetch, fetch_log, raw_files_handler, secret_store, status  # noqa: E402
from bkfeed.schedule import Schedule  # noqa: E402
from bkfeed.config import Connection, Settings  # noqa: E402

NOW = dt.datetime(2026, 12, 16, 12, 0, 0, tzinfo=dt.timezone.utc)
ENV = "production"


@pytest.fixture
def settings(tmp_path):
    return Settings(
        environment=ENV,
        connections={"bank-a": Connection("bank-a", "ins_1", True), "off": Connection("off", None, False)},
        plaid_path=tmp_path / "plaid", secrets_path=tmp_path / "secrets", data_path=tmp_path / "data",
    )


def _fetched(settings, when, item=None, label="bank-a"):
    """A stored fetch folder as fetch.py writes it, with the given /item/get `item` fields."""
    item_get = {"item": {"item_id": "item-1", "error": None, "consent_expiration_time": None, **(item or {})},
                "status": {"transactions": {"last_successful_update": "2026-12-16T03:00:00Z"}}}
    conn_dir = raw_files_handler.connection_dir(settings.plaid_path, ENV, label)
    return raw_files_handler.write_fetch_to_disk(
        conn_dir, when, {"item_get.json": item_get},
        {"fetched_at": when.isoformat(), "cursor_after": "c", "accounts": [{"account_id": "a1"}, {"account_id": "a2"}]},
    )


def _failed(settings, when, code="ITEM_LOGIN_REQUIRED", label="bank-a"):
    fetch_log.append(settings.plaid_path, ENV, label, when,
                   error={"error_type": "ITEM_ERROR", "error_code": code, "error_message": "msg", "request_id": "r"})


def _state(settings, label="bank-a"):
    return {s.label: s for s in status.status(settings, NOW)}[label]


def test_never_fetched(settings):
    s = _state(settings)
    assert (s.state, s.last_success, s.accounts) == (status.NEVER_FETCHED, None, None)


def test_disabled_needs_nothing(settings):
    _failed(settings, NOW, label="off")
    assert _state(settings, "off").state == status.DISABLED


def test_recent_fetch_is_ok(settings):
    _fetched(settings, NOW - dt.timedelta(hours=7))
    s = _state(settings)
    assert (s.state, s.accounts, s.bank_data_updated) == (status.OK, 2, "2026-12-16T03:00:00Z")
    assert s.last_success == "2026-12-16T05:00:00+00:00"


def test_old_fetch_is_stale(settings):
    _fetched(settings, NOW - dt.timedelta(days=3))
    assert _state(settings).state == status.STALE


@pytest.mark.parametrize("fetched_utc, state", [
    ((2026, 12, 15, 10, 0, 5), status.OK),  # yesterday's 05:00 run (New York); only today's was missed
    ((2026, 12, 15, 9, 59), status.STALE),  # before yesterday's run: two missed
])
def test_one_missed_run_is_tolerated_two_are_not(settings, fetched_utc, state):
    _fetched(settings, dt.datetime(*fetched_utc, tzinfo=dt.timezone.utc))  # NOW is 07:00 in New York
    assert _state(settings).state == state


def test_stale_follows_the_schedule(settings):
    weekly = Settings(**{**settings.__dict__, "schedule": Schedule.parse("05:00", "mon")})  # NOW is a Wednesday
    _fetched(weekly, NOW - dt.timedelta(days=2, hours=1))  # Monday's run
    assert _state(weekly).state == status.OK  # 2 days old, but no run was missed


def test_login_required_after_last_success_needs_sign_in(settings):
    _fetched(settings, NOW - dt.timedelta(days=1))
    _failed(settings, NOW - dt.timedelta(hours=7))
    s = _state(settings)
    assert s.state == status.NEEDS_SIGN_IN
    assert "ITEM_LOGIN_REQUIRED" in s.detail and s.error["error_code"] == "ITEM_LOGIN_REQUIRED"


def test_other_error_is_failing(settings):
    _failed(settings, NOW - dt.timedelta(hours=7), code="INTERNAL_SERVER_ERROR")
    assert _state(settings).state == status.FAILING


def test_failure_older_than_last_success_is_ignored(settings):
    _failed(settings, NOW - dt.timedelta(days=1))
    _fetched(settings, NOW - dt.timedelta(hours=7))
    assert _state(settings).state == status.OK


def test_error_reported_on_the_item(settings):
    _fetched(settings, NOW - dt.timedelta(hours=7), item={"error": {"error_code": "ITEM_LOGIN_REQUIRED"}})
    assert _state(settings).state == status.NEEDS_SIGN_IN


def test_consent_expiring_soon_then_expired(settings):
    _fetched(settings, NOW - dt.timedelta(hours=7), item={"consent_expiration_time": "2027-01-05T00:00:00Z"})
    s = _state(settings)
    assert s.state == status.CONSENT_SOON and "2027-01-05" in s.detail
    _fetched(settings, NOW - dt.timedelta(hours=6), item={"consent_expiration_time": "2026-12-01T00:00:00Z"})
    assert _state(settings).state == status.NEEDS_SIGN_IN


def test_consent_far_away_is_ok(settings):
    _fetched(settings, NOW - dt.timedelta(hours=7), item={"consent_expiration_time": "2027-12-13T00:00:00Z"})
    s = _state(settings)
    assert (s.state, s.consent_expires) == (status.OK, "2027-12-13T00:00:00+00:00")


def test_run_log_skips_broken_lines_and_never_keeps_a_token(settings):
    fetch_log.append(settings.plaid_path, ENV, "bank-a", NOW, error={"error_message": "bad access-production-123"})
    with open(fetch_log.log_path(settings.plaid_path, ENV), "a") as f:
        f.write('{"cut short\n')
    entries = fetch_log.read(settings.plaid_path, ENV)
    assert len(entries) == 1
    assert "access-production-" not in fetch_log.log_path(settings.plaid_path, ENV).read_text()
    assert entries[0]["ok"] is False


def _api_error(code):
    return ApiError(status_code=400, body=PlaidError.model_construct(
        error_type="ITEM_ERROR", error_code=code, error_message="login required", request_id="req-err"))


def test_fetch_many_logs_successes_and_failures(settings, monkeypatch):
    def fake_fetch(settings_, label, client=None, now=None, full=False):
        if label == "bank-b":
            raise _api_error("ITEM_LOGIN_REQUIRED")
        return fetch.FetchResult(label, settings_.plaid_path / "20261216T050000Z", 1, 0, 0, 1, None, False)

    monkeypatch.setattr(fetch, "_fetch_unlocked", fake_fetch)
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: object())
    fetch.fetch_many(settings, ["bank-a", "bank-b"])
    entries = fetch_log.read(settings.plaid_path, ENV)
    assert [(e["label"], e["ok"]) for e in entries] == [("bank-a", True), ("bank-b", False)]
    assert entries[0]["folder"] == "20261216T050000Z"
    assert entries[1]["error"]["error_code"] == "ITEM_LOGIN_REQUIRED"


def test_failed_client_setup_is_not_logged(settings, monkeypatch):
    def no_secret(path, env):
        raise secret_store.MissingSecretError("PLAID_SECRET_PRODUCTION is missing")

    monkeypatch.setattr(secret_store, "make_client", no_secret)
    with pytest.raises(secret_store.MissingSecretError):
        fetch.fetch_many(settings, ["bank-a"])
    with pytest.raises(secret_store.MissingSecretError):
        fetch.fetch(settings, "bank-a")
    assert fetch_log.read(settings.plaid_path, ENV) == []  # a setup problem: no connection is marked failing
    assert _state(settings).state == status.NEVER_FETCHED


def test_single_fetch_logs_failure_and_reraises(settings):
    with pytest.raises(fetch.FetchError):
        fetch.fetch(settings, "off", client=object(), now=NOW)
    [entry] = fetch_log.read(settings.plaid_path, ENV)
    assert (entry["label"], entry["ok"], entry["time"]) == ("off", False, "2026-12-16T12:00:00+00:00")


def _run_cli(settings, monkeypatch, capsys, *args):
    monkeypatch.setattr(cli.config, "load", lambda path, env: settings)
    code = cli.main(["status", *args])
    return code, capsys.readouterr().out


def test_cli_status_text_and_exit_code(settings, monkeypatch, capsys):
    _fetched(settings, dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1))
    code, out = _run_cli(settings, monkeypatch, capsys)
    assert code == 0
    assert "bank-a  ok" in out and "off     disabled" in out and "no Plaid call" in out
    _failed(settings, dt.datetime.now(dt.timezone.utc))
    code, out = _run_cli(settings, monkeypatch, capsys)
    assert code == 1 and "needs sign-in" in out


def test_cli_status_json(settings, monkeypatch, capsys):
    code, out = _run_cli(settings, monkeypatch, capsys, "--json")
    data = json.loads(out)
    assert code == 1  # bank-a was never fetched
    assert [(d["label"], d["state"]) for d in data] == [("bank-a", status.NEVER_FETCHED), ("off", status.DISABLED)]


def test_run_log_record_after_a_cut_short_line_is_kept(settings):
    path = fetch_log.log_path(settings.plaid_path, ENV)
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"time": "2026-12-16T05:00:00+00:00", "label": "bank-a", "ok": true}\n{"time": "x", "err\xc3')
    assert fetch_log.append(settings.plaid_path, ENV, "bank-a", NOW, error={"error_code": "ITEM_LOGIN_REQUIRED"})
    entries = fetch_log.read(settings.plaid_path, ENV)  # the broken UTF-8 fragment doesn't stop the reading
    assert [e["ok"] for e in entries] == [True, False]
    assert entries[1]["error"]["error_code"] == "ITEM_LOGIN_REQUIRED"


def test_run_log_write_failure_is_reported_and_warned(settings, monkeypatch, caplog):
    settings.plaid_path.mkdir()
    (settings.plaid_path / ENV).write_text("not a folder")  # the log can't be created under it
    assert fetch_log.append(settings.plaid_path, ENV, "bank-a", NOW, error={}) is False
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: object())
    monkeypatch.setattr(fetch, "_fetch_unlocked", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with caplog.at_level("WARNING", logger="bkfeed"), pytest.raises(RuntimeError, match="boom"):
        fetch._run_and_log_attempt(settings, "bank-a", lambda: fetch._fetch_unlocked())
    assert "Could not write the fetch log" in caplog.text


def test_cli_status_suggests_commands_in_the_same_context(settings, monkeypatch, capsys):
    _failed(settings, dt.datetime.now(dt.timezone.utc))
    code, out = _run_cli(settings, monkeypatch, capsys)
    assert "-> bkfeed reauth bank-a" in out
    monkeypatch.setattr(cli.config, "load", lambda path, env: settings)
    cli.main(["--config", "my dir/bk.ini", "--env", "production", "status"])
    assert "-> bkfeed '--config=my dir/bk.ini' --env production reauth bank-a" in capsys.readouterr().out


def test_damaged_fetch_folder_is_failing_not_a_crash(settings, monkeypatch, capsys):
    folder = _fetched(settings, NOW - dt.timedelta(hours=7))
    (folder / raw_files_handler.MANIFEST).chmod(0o600)
    (folder / raw_files_handler.MANIFEST).write_text('{"fetched_at": "2026-12')  # damaged
    s = _state(settings)
    assert s.state == status.FAILING and "can't be read" in s.detail
    code, out = _run_cli(settings, monkeypatch, capsys)
    assert code == 1 and "bank-a  failing" in out


def test_suggested_config_path_starting_with_a_dash_stays_a_value(settings, monkeypatch, capsys):
    _failed(settings, dt.datetime.now(dt.timezone.utc))
    monkeypatch.setattr(cli.config, "load", lambda path, env: settings)
    cli.main(["--config=-bank.ini", "status"])
    assert "-> bkfeed --config=-bank.ini reauth bank-a" in capsys.readouterr().out


@pytest.mark.parametrize("manifest, item", [("null", None), (None, '{"item": [], "status": null}'),
                                            ('{"fetched_at": "2026-12-16T05:00:00+00:00", "accounts": 3}', None)])
def test_wrong_shape_fetch_files_are_failing_not_a_crash(settings, manifest, item):
    folder = _fetched(settings, NOW - dt.timedelta(hours=7))
    for name, text in ((raw_files_handler.MANIFEST, manifest), (raw_files_handler.ITEM_FILE, item)):
        if text is not None:
            (folder / name).chmod(0o600)
            (folder / name).write_text(text)
    s = _state(settings)
    assert s.state == status.FAILING and "wrong shape" in s.detail


def test_newest_logged_folder_without_manifest_is_failing(settings):
    _fetched(settings, NOW - dt.timedelta(days=1))
    newest = _fetched(settings, NOW - dt.timedelta(hours=7))
    fetch_log.append(settings.plaid_path, ENV, "bank-a", NOW - dt.timedelta(hours=7), folder=newest)
    (newest / raw_files_handler.MANIFEST).unlink()  # the previous folder would otherwise look current
    s = _state(settings)
    assert s.state == status.FAILING and newest.name in s.detail and "no manifest" in s.detail


def test_fetch_log_refuses_a_symlink(settings, tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    path = fetch_log.log_path(settings.plaid_path, ENV)
    path.parent.mkdir(parents=True)
    path.symlink_to(target)
    assert fetch_log.append(settings.plaid_path, ENV, "bank-a", NOW, error={}) is False
    assert target.read_text() == "{}"


def test_unlistable_fetch_folders_fail_only_that_connection(settings, monkeypatch):
    real = raw_files_handler.list_fetches

    def denied(conn_dir):
        if conn_dir.name == "bank-a":
            raise PermissionError(13, "Permission denied")
        return real(conn_dir)

    monkeypatch.setattr(raw_files_handler, "list_fetches", denied)
    states = {s.label: s for s in status.status(settings, NOW)}
    assert states["bank-a"].state == status.FAILING and "can't list the fetch folders" in states["bank-a"].detail
    assert states["off"].state == status.DISABLED  # the other connections still report
