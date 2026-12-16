"""bkanalysis.transforms.plaid.raw_files: reading the raw Plaid folders that bkfeed writes."""

import datetime as dt
import json
import subprocess
import sys

from bkanalysis.transforms.plaid import raw_files


def _folder(conn_dir, name, files):
    """A fetch folder written by hand (no bkfeed), as `name` with the given {file name: JSON data}."""
    folder = conn_dir / name
    folder.mkdir(parents=True)
    for file_name, data in files.items():
        (folder / file_name).write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_connection_dir(tmp_path):
    assert raw_files.connection_dir(tmp_path, "production", "bank-a") == tmp_path / "production" / "bank-a"


def test_list_fetches_missing_folder(tmp_path):
    assert raw_files.list_fetches(tmp_path / "absent") == []


def test_list_fetches_oldest_first_and_complete_only(tmp_path):
    manifest = {raw_files.MANIFEST: {}}
    _folder(tmp_path, "20261215T050000Z", manifest)
    _folder(tmp_path, "20261214T050000Z", manifest)
    _folder(tmp_path, ".tmp-20261216T050000Z-1", manifest)  # being written, or left by a crash
    _folder(tmp_path, "20261217T050000Z", {raw_files.TRANSACTIONS_FILE: []})  # no manifest: incomplete
    (tmp_path / "20261218T050000Z").write_text("not a folder")
    assert [p.name for p in raw_files.list_fetches(tmp_path)] == ["20261214T050000Z", "20261215T050000Z"]


def test_read_manifest_and_item(tmp_path):
    folder = _folder(
        tmp_path, "20261214T050000Z",
        {raw_files.MANIFEST: {"cursor_after": "c1"}, raw_files.ITEM_FILE: {"item": {"error": None}}},
    )
    assert raw_files.read_manifest(folder) == {"cursor_after": "c1"}
    assert raw_files.read_item(folder) == {"item": {"error": None}}


def test_reads_what_bkfeed_writes(tmp_path):
    """The format has one definition, used by both sides: a folder written by bkfeed is read back here."""
    from bkfeed import raw_files_handler

    when = dt.datetime(2026, 12, 14, 5, 0, 0, tzinfo=dt.timezone.utc)
    conn = raw_files.connection_dir(tmp_path, "sandbox", "bank-a")
    pages = [{"added": [{"transaction_id": "t1"}], "modified": [], "removed": []}]
    files = {raw_files.TRANSACTIONS_FILE: pages, raw_files.ACCOUNTS_FILE: {"accounts": []},
             raw_files.ITEM_FILE: {"item": {"item_id": "i1"}}}
    written = raw_files_handler.write_fetch_to_disk(conn, when, files, {"cursor_after": "c1"})

    assert raw_files.list_fetches(conn) == [written]
    assert raw_files.read_manifest(written) == {"cursor_after": "c1"}
    assert raw_files.read_item(written) == {"item": {"item_id": "i1"}}
    assert json.loads((written / raw_files.TRANSACTIONS_FILE).read_text(encoding="utf-8")) == pages


def test_bkfeed_reexports_the_format():
    """bkfeed's modules and the notebooks keep using raw_files_handler.<name>: same objects, not copies."""
    from bkfeed import raw_files_handler

    for name in ("TRANSACTIONS_FILE", "ACCOUNTS_FILE", "ITEM_FILE", "MANIFEST",
                 "connection_dir", "list_fetches", "read_manifest", "read_item"):
        assert getattr(raw_files_handler, name) is getattr(raw_files, name)


def test_does_not_import_bkfeed():
    """bkanalysis never imports bkfeed (it must work where bkfeed and plaid-python are not installed)."""
    code = ("import sys, bkanalysis.transforms.plaid.raw_files; "
            "sys.exit(any(m == 'bkfeed' or m.startswith('bkfeed.') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
