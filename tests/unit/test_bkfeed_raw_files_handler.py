"""bkfeed.raw_files_handler: append-only fetch folders, cursor lookup, fetch lock."""

import datetime as dt
import json

import pytest

from bkfeed import raw_files_handler

T0 = dt.datetime(2026, 12, 14, 5, 0, 0, tzinfo=dt.timezone.utc)


def _write(conn_dir, when=T0, cursor_after="c1", files=None):
    return raw_files_handler.write_fetch_to_disk(
        conn_dir, when, files or {"transactions_sync.json": [{"added": []}]}, {"cursor_after": cursor_after}
    )


def test_write_run_creates_complete_folder(tmp_path):
    conn = raw_files_handler.connection_dir(tmp_path, "sandbox", "bank-a")
    folder = _write(conn)
    assert folder == tmp_path / "sandbox" / "bank-a" / "20261214T050000Z"
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "transactions_sync.json"]
    assert json.loads((folder / "manifest.json").read_text()) == {"cursor_after": "c1"}
    assert [p.name for p in conn.iterdir()] == [folder.name]  # no temporary folder left behind


def test_folder_name_is_utc(tmp_path):
    local = T0.astimezone(dt.timezone(dt.timedelta(hours=-5)))
    assert _write(tmp_path, when=local).name == "20261214T050000Z"


def test_never_overwrites(tmp_path):
    _write(tmp_path)
    with pytest.raises(FileExistsError):
        _write(tmp_path)


def test_refuses_access_token_and_leaves_nothing(tmp_path):
    with pytest.raises(RuntimeError, match="access token"):
        _write(tmp_path, files={"accounts_get.json": {"leak": "access-production-abc"}})
    assert list(tmp_path.iterdir()) == []


def test_failed_write_leaves_no_folder(tmp_path):
    with pytest.raises(TypeError):
        _write(tmp_path, files={"bad.json": {"not": object()}})  # not JSON-serialisable
    assert list(tmp_path.iterdir()) == []


def test_list_runs_and_latest_cursor(tmp_path):
    assert raw_files_handler.list_fetches(tmp_path / "absent") == []
    assert raw_files_handler.latest_cursor(tmp_path) is None
    _write(tmp_path, when=T0, cursor_after="first")
    _write(tmp_path, when=T0 + dt.timedelta(days=1), cursor_after="second")
    (tmp_path / ".tmp-20261216T050000Z-1").mkdir()  # an interrupted write
    (tmp_path / "20261217T050000Z").mkdir()  # no manifest: incomplete
    fetches = raw_files_handler.list_fetches(tmp_path)
    assert [r.name for r in fetches] == ["20261214T050000Z", "20261215T050000Z"]
    assert raw_files_handler.latest_cursor(tmp_path) == "second"


def test_empty_cursor_means_start_over(tmp_path):
    _write(tmp_path, cursor_after="")  # Plaid had no data yet
    assert raw_files_handler.latest_cursor(tmp_path) is None


def test_run_lock_is_exclusive(tmp_path):
    with raw_files_handler.fetch_lock(tmp_path):
        with pytest.raises(raw_files_handler.FetchLockedError):
            with raw_files_handler.fetch_lock(tmp_path):
                pass
    with raw_files_handler.fetch_lock(tmp_path):  # released afterwards
        pass


def test_refuses_run_older_than_latest(tmp_path):
    _write(tmp_path, when=T0)
    with pytest.raises(RuntimeError, match="clock moved backwards"):
        _write(tmp_path, when=T0 - dt.timedelta(minutes=1))
    assert [r.name for r in raw_files_handler.list_fetches(tmp_path)] == ["20261214T050000Z"]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".tmp")]


def test_parent_sync_failure_after_publish_is_not_a_failure(tmp_path, monkeypatch):
    real = raw_files_handler.fsync_dir

    def flaky(path):
        if path == tmp_path:  # the parent sync, after the rename
            raise OSError("fsync failed")
        real(path)

    monkeypatch.setattr(raw_files_handler, "fsync_dir", flaky)
    folder = _write(tmp_path)
    assert raw_files_handler.list_fetches(tmp_path) == [folder]


def test_fetch_lock_refuses_a_symlink(tmp_path):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    plaid = tmp_path / "plaid"
    plaid.mkdir()
    (plaid / ".lock").symlink_to(secrets / "pending_link.json")
    with pytest.raises(OSError):
        with raw_files_handler.fetch_lock(plaid):
            pass
    assert not (secrets / "pending_link.json").exists()  # nothing created through the link


def test_fetch_lock_is_released(tmp_path):
    with raw_files_handler.fetch_lock(tmp_path):
        pass
    with raw_files_handler.fetch_lock(tmp_path):  # a second run can take it
        pass
