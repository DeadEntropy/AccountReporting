"""bkfeed.fetch and bkfeed.cli against a fake Plaid client (no network, no real secrets)."""

import datetime as dt
import json
from pathlib import Path

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from plaid import PlaidError  # noqa: E402
from plaid.core.api_error import ApiError  # noqa: E402

from bkfeed import cli, config, fetch, fetch_log, plaid_utils, raw_files_handler, secret_store  # noqa: E402
from bkfeed.config import Connection, Settings  # noqa: E402

FAKE_TOKEN = "access-sandbox-00000000-test"
T0 = dt.datetime(2026, 12, 14, 5, 0, 0, tzinfo=dt.timezone.utc)


class Resp:
    """Stands in for an SDK response model: attributes + .json()."""

    def __init__(self, **data):
        self._data = data
        self.__dict__.update(data)

    def json(self):
        return json.dumps(self._data)


def page(added=(), modified=(), removed=(), next_cursor="c", has_more=False, status="HISTORICAL_UPDATE_COMPLETE"):
    return Resp(added=list(added), modified=list(modified), removed=list(removed), next_cursor=next_cursor,
                has_more=has_more, transactions_update_status=status, request_id="req-sync")


def txn(tid, amount=1.0):
    return {"transaction_id": tid, "account_id": "acc-1", "amount": amount, "date": "2026-12-01"}


def api_error(code):
    return ApiError(status_code=400, body=PlaidError.model_construct(
        error_type="TRANSACTIONS_ERROR", error_code=code, error_message="boom", request_id="req-err"))


class FakeClient:
    """`script` maps an incoming cursor to the page (or exception) to return; each call is recorded."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []
        self.transactions = Resp(sync=self._sync)
        self.accounts = Resp(get=lambda access_token: Resp(
            accounts=[{"account_id": "acc-1", "name": "Card", "mask": "0000", "type": "credit", "subtype": "credit card",
                       "balances": {"current": 10}}], request_id="req-acc"))
        self.item = Resp(get=lambda access_token: Resp(
            item={"item_id": "item-1", "institution_id": "ins_1"}, request_id="req-item"))

    def _sync(self, access_token, count, cursor=None):
        assert access_token == FAKE_TOKEN
        self.calls.append(cursor)
        result = self.script[cursor].pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    return Settings(
        environment="sandbox",
        connections={"bank-a": Connection("bank-a", "ins_1", True), "bank-b": Connection("bank-b", None, True),
                     "off": Connection("off", None, False)},
        plaid_path=tmp_path / "plaid", secrets_path=tmp_path / "secrets", data_path=tmp_path / "data",
    )


def _files_text(folder: Path) -> str:
    return "".join(p.read_text() for p in folder.iterdir())


def test_first_fetch_is_full_sync_over_pages(settings):
    client = FakeClient({
        None: [page(added=[txn("t1")], next_cursor="p1", has_more=True)],
        "p1": [page(added=[txn("t2")], next_cursor="end")],
    })
    result = fetch.fetch(settings, "bank-a", client=client, now=T0)
    assert client.calls == [None, "p1"]
    assert (result.added, result.modified, result.removed, result.accounts) == (2, 0, 0, 1)
    assert result.first_sync and result.update_status == "HISTORICAL_UPDATE_COMPLETE"
    assert result.folder == settings.plaid_path / "sandbox" / "bank-a" / "20261214T050000Z"
    manifest = raw_files_handler.read_manifest(result.folder)
    assert manifest["cursor_before"] is None and manifest["cursor_after"] == "end"
    assert manifest["counts"] == {"added": 2, "modified": 0, "removed": 0}
    assert manifest["item_id"] == "item-1" and manifest["pages"] == 2
    assert len(json.loads((result.folder / "transactions_sync.json").read_text())) == 2
    assert FAKE_TOKEN not in _files_text(result.folder)


def test_next_fetch_continues_from_stored_cursor(settings):
    fetch.fetch(settings, "bank-a", client=FakeClient({None: [page(added=[txn("t1")], next_cursor="c1")]}), now=T0)
    client = FakeClient({"c1": [page(modified=[txn("t1", 2.0)], removed=[{"transaction_id": "t0"}], next_cursor="c2")]})
    result = fetch.fetch(settings, "bank-a", client=client, now=T0 + dt.timedelta(days=1))
    assert client.calls == ["c1"]
    assert not result.first_sync and (result.added, result.modified, result.removed) == (0, 1, 1)
    assert raw_files_handler.latest_cursor(result.folder.parent) == "c2"


def test_full_resync_starts_from_no_cursor(settings):
    """--full ignores the stored cursor: Plaid sends the whole history again, into a new folder starting from None."""
    fetch.fetch(settings, "bank-a", client=FakeClient({None: [page(added=[txn("t1")], next_cursor="c1")]}), now=T0)
    client = FakeClient({None: [page(added=[txn("t1"), txn("t2")], next_cursor="c9")]})
    result = fetch.fetch(settings, "bank-a", client=client, now=T0 + dt.timedelta(days=1), full=True)
    assert client.calls == [None]
    assert result.first_sync and result.added == 2
    manifest = raw_files_handler.read_manifest(result.folder)
    assert manifest["cursor_before"] is None and manifest["cursor_after"] == "c9"
    assert raw_files_handler.latest_cursor(result.folder.parent) == "c9"  # the next fetch continues from it
    assert len(raw_files_handler.list_fetches(result.folder.parent)) == 2  # the earlier folder is kept


def test_fetch_many_full_resync(settings, monkeypatch):
    fetch.fetch(settings, "bank-a", client=FakeClient({None: [page(added=[txn("t1")], next_cursor="c1")]}), now=T0)
    client = FakeClient({None: [page(added=[txn("t1")], next_cursor="c2")]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    [(label, result)] = fetch.fetch_many(settings, ["bank-a"], full=True)
    assert label == "bank-a" and client.calls == [None] and result.first_sync


def test_mutation_during_pagination_restarts_from_start_cursor(settings):
    client = FakeClient({
        None: [page(added=[txn("t1")], next_cursor="p1", has_more=True),
               page(added=[txn("t1"), txn("t2")], next_cursor="p1b", has_more=True)],
        "p1": [api_error(fetch.MUTATION_DURING_PAGINATION)],
        "p1b": [page(added=[txn("t3")], next_cursor="end")],
    })
    result = fetch.fetch(settings, "bank-a", client=client, now=T0)
    assert client.calls == [None, "p1", None, "p1b"]
    assert result.added == 3  # only the pages of the successful attempt are stored
    assert raw_files_handler.read_manifest(result.folder)["pages"] == 2


def test_gives_up_after_repeated_mutations(settings, monkeypatch):
    monkeypatch.setattr(fetch, "MAX_PAGINATION_RESTARTS", 2)
    client = FakeClient({None: [api_error(fetch.MUTATION_DURING_PAGINATION)] * 2})
    with pytest.raises(fetch.FetchError, match="kept changing"):
        fetch.fetch(settings, "bank-a", client=client, now=T0)
    assert not (settings.plaid_path / "sandbox" / "bank-a").exists()


def test_other_plaid_error_writes_nothing(settings):
    client = FakeClient({None: [api_error("ITEM_LOGIN_REQUIRED")]})
    with pytest.raises(ApiError):
        fetch.fetch(settings, "bank-a", client=client, now=T0)
    assert not (settings.plaid_path / "sandbox" / "bank-a").exists()


def test_plaid_error_fields():
    err = plaid_utils.plaid_error(api_error("ITEM_LOGIN_REQUIRED"))
    assert err["error_code"] == "ITEM_LOGIN_REQUIRED" and err["request_id"] == "req-err"


def test_unknown_and_disabled_connections(settings):
    with pytest.raises(fetch.FetchError, match="Unknown connection"):
        fetch.fetch(settings, "nope", client=FakeClient({}))
    with pytest.raises(fetch.FetchError, match="disabled"):
        fetch.fetch(settings, "off", client=FakeClient({}))


def test_fetch_many_continues_after_a_failure(settings, monkeypatch):
    client = FakeClient({None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t1")])]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    results = dict(fetch.fetch_many(settings))  # default: enabled connections only
    assert set(results) == {"bank-a", "bank-b"}
    assert isinstance(results["bank-a"], ApiError)
    assert isinstance(results["bank-b"], fetch.FetchResult)


def test_fetch_many_stops_once_when_the_client_cannot_be_built(settings, monkeypatch):
    def refuse(path, env):
        raise secret_store.MissingSecretError("secret left out on purpose")

    monkeypatch.setattr(secret_store, "make_client", refuse)
    with pytest.raises(secret_store.MissingSecretError):
        fetch.fetch_many(settings, ["bank-a", "bank-b"])
    assert fetch_log.read(settings.plaid_path, settings.environment) == []  # no connection blamed for it


def test_fetch_many_fetches_a_repeated_label_once(settings, monkeypatch):
    client = FakeClient({None: [page(added=[txn("t1")])]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    results = fetch.fetch_many(settings, ["bank-a", "bank-a"])
    assert [label for label, _ in results] == ["bank-a"] and client.calls == [None]


def test_fetch_alone_respects_lock(settings):
    with raw_files_handler.fetch_lock(settings.plaid_path):
        with pytest.raises(raw_files_handler.FetchLockedError):
            fetch.fetch(settings, "bank-a", client=FakeClient({None: [page()]}), now=T0)


def test_fetch_many_respects_lock(settings):
    with raw_files_handler.fetch_lock(settings.plaid_path):
        with pytest.raises(raw_files_handler.FetchLockedError):
            fetch.fetch_many(settings, ["bank-a"])


# --- CLI -----------------------------------------------------------------------------------------------------------

@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """Path to a minimal bkconfig.ini (sandbox, one connection bank-a); raw files go to a temporary folder."""
    monkeypatch.setenv("PLAID_PATH", str(tmp_path / "plaid"))
    path = tmp_path / "bkconfig.ini"
    path.write_text("[bkfeed]\nenvironment = sandbox\n[connection:bank-a]\n")
    return path


def test_cli_fetch_success(config_file, monkeypatch, capsys):
    client = FakeClient({None: [page(added=[txn("t1")])]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    assert cli.main(["--config", str(config_file), "fetch"]) == 0
    out = capsys.readouterr()
    assert "ok bank-a (full sync): +1 ~0 -0" in out.out
    assert FAKE_TOKEN not in out.out + out.err


def test_cli_fetch_failure_exit_code(config_file, monkeypatch, capsys):
    client = FakeClient({None: [api_error("ITEM_LOGIN_REQUIRED")]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    assert cli.main(["--config", str(config_file), "fetch", "bank-a"]) == 1
    assert "FAILED bank-a: HTTP 400 TRANSACTIONS_ERROR/ITEM_LOGIN_REQUIRED" in capsys.readouterr().err


def test_cli_fetch_full(config_file, monkeypatch, capsys):
    settings = config.load(config_file)
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    first = FakeClient({None: [page(added=[txn("t1")], next_cursor="c1")]})
    fetch.fetch(settings, "bank-a", client=first, now=T0)  # an earlier fetch: its cursor is stored
    client = FakeClient({None: [page(added=[txn("t1")], next_cursor="c2")]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    assert cli.main(["--config", str(config_file), "fetch", "--full", "bank-a"]) == 0
    assert client.calls == [None]
    assert "ok bank-a (full sync)" in capsys.readouterr().out


def test_cli_fetch_full_needs_labels(config_file, capsys):
    assert cli.main(["--config", str(config_file), "fetch", "--full"]) == 2
    assert "fetch --full needs the connections" in capsys.readouterr().err


def test_cli_config_error(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "absent.ini"), "fetch"]) == 2
    assert "No config file" in capsys.readouterr().err


def test_cli_malformed_config(tmp_path, capsys):
    path = tmp_path / "bkconfig.ini"
    path.write_text("[connection:x]\nenabled = maybe\n")
    assert cli.main(["--config", str(path), "fetch"]) == 2
    assert "enabled must be true or false" in capsys.readouterr().err


def test_cli_no_enabled_connection(tmp_path, capsys):
    path = tmp_path / "bkconfig.ini"
    path.write_text("[connection:x]\nenabled = false\n")
    assert cli.main(["--config", str(path), "fetch"]) == 2
    assert "No enabled connection" in capsys.readouterr().err


def test_cli_lock_held(config_file, tmp_path, capsys):
    with raw_files_handler.fetch_lock(tmp_path / "plaid"):
        assert cli.main(["--config", str(config_file), "fetch"]) == 1
    assert "FetchLockedError" in capsys.readouterr().err
