"""Raw Plaid files: how fetched data lands on disk, and how it is found and read back.

This module is the file format shared by `bkfeed` (which writes it, through `fetch.py`) and, later, the `bkanalysis`
Plaid source (which only reads it). It never talks to Plaid and never touches secrets.

One folder per connection per fetch, append-only:

    $PLAID_PATH/<env>/<label>/<YYYYMMDDTHHMMSSZ>/
        transactions_sync.json   every /transactions/sync page of the fetch, verbatim, in order
        accounts_get.json        /accounts/get
        item_get.json            /item/get
        manifest.json            fetch metadata, including cursor_before / cursor_after (written last)

A folder is built under a hidden temporary name and renamed when complete, so a folder without a dot prefix is
always complete. Folders are never edited or deleted. The next sync cursor is the newest folder's `cursor_after`.

Why keep the responses verbatim and forever: replaying every folder in order rebuilds the current transactions at any
time, so a lost output or a changed transform never needs Plaid again, and history a bank no longer serves (Capital
One keeps only ~90 days) is not lost.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import shutil
from pathlib import Path

from bkfeed.file_utils import create_file, fsync_dir, utc_stamp

# The files of one fetch folder: this is the format bkanalysis reads.
TRANSACTIONS_FILE = "transactions_sync.json"  # every /transactions/sync page of the fetch, verbatim, in order
ACCOUNTS_FILE = "accounts_get.json"  # /accounts/get
ITEM_FILE = "item_get.json"  # /item/get
MANIFEST = "manifest.json"  # written last: a folder with a manifest is complete
TOKEN_MARKERS = ("access-sandbox-", "access-development-", "access-production-")  # how Plaid access tokens start


def contains_access_token(text: str) -> bool:
    """Whether `text` holds something that looks like a Plaid access token (checked before anything is written)."""
    return any(marker in text for marker in TOKEN_MARKERS)


class FetchLockedError(RuntimeError):
    """Another fetch is running on the same data folder."""


def connection_dir(plaid_path: Path, env: str, label: str) -> Path:
    """Folder holding every fetch of one connection: <plaid_path>/<env>/<label>."""
    return plaid_path / env / label


def list_fetches(conn_dir: Path) -> list[Path]:
    """Complete fetch folders of a connection, oldest first (the order to replay them in).

    Skipped: hidden folders (a fetch still being written, or one left by a crash) and folders without a manifest."""
    if not conn_dir.is_dir():
        return []
    return sorted(p for p in conn_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / MANIFEST).exists())


def read_manifest(fetch_dir: Path) -> dict:
    """The fetch's metadata: time, cursors before/after, counts, accounts, request IDs, SDK and API versions."""
    return json.loads((fetch_dir / MANIFEST).read_text(encoding="utf-8"))


def read_item(fetch_dir: Path) -> dict:
    """The fetch's /item/get response: the connection's error, consent expiry and Plaid's update status."""
    return json.loads((fetch_dir / ITEM_FILE).read_text(encoding="utf-8"))


def latest_cursor(conn_dir: Path) -> str | None:
    """Cursor to continue from: the newest fetch's cursor_after, or None for a first (full) sync."""
    fetches = list_fetches(conn_dir)
    if not fetches:
        return None
    return read_manifest(fetches[-1]).get("cursor_after") or None


def _dumps(name: str, data) -> str:
    """JSON text of one file, refused if it contains anything that looks like an access token."""
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if contains_access_token(text):  # belt and braces: Plaid responses never hold the token
        raise RuntimeError(f"Refusing to write {name}: it contains an access token.")
    return text


def write_fetch_to_disk(conn_dir: Path, when: dt.datetime, files: dict[str, object], manifest: dict) -> Path:
    """Save one fetch as a new folder, complete or not at all, and return its path.

    `files` maps file names to JSON data (the Plaid responses); `manifest` is the fetch's metadata. Steps:
    1. name the folder after `when` in UTC, and refuse if it exists (fetches are never overwritten) or would sort
       before the latest fetch (the order of names is the replay order and gives the next cursor);
    2. write every file, manifest last, into a hidden temporary folder, each forced to disk, refusing any token;
    3. rename the temporary folder to its final name in one step, so readers see all of it or nothing;
    4. on any failure before the rename (Ctrl+C included), delete the temporary folder and re-raise.
    """
    conn_dir.mkdir(parents=True, exist_ok=True)
    final = conn_dir / utc_stamp(when)
    if final.exists():
        raise FileExistsError(f"{final} already exists; fetches are never overwritten.")
    # Folder names are the replay order and pick the next cursor, so they must keep increasing. Refuse a fetch that
    # would sort before an existing one (clock moved backwards) rather than store it out of order.
    fetches = list_fetches(conn_dir)
    if fetches and final.name <= fetches[-1].name:
        raise RuntimeError(
            f"Fetch time {final.name} is not after the latest fetch {fetches[-1].name} (clock moved backwards?); not written."
        )
    # Hidden name (leading dot): list_fetches() ignores it until it is renamed. The PID keeps it unique per process.
    tmp = conn_dir / f".tmp-{final.name}-{os.getpid()}"
    tmp.mkdir()
    try:
        texts = {name: _dumps(name, data) for name, data in files.items()}
        texts[MANIFEST] = _dumps(MANIFEST, manifest)  # manifest last: its presence marks a complete folder
        for name, text in texts.items():
            create_file(tmp / name, text)
        fsync_dir(tmp)
        os.rename(tmp, final)  # atomic on the same filesystem: the folder appears complete, all at once
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    # Published: the folder is complete and in place. Syncing the parent only makes the rename durable sooner, so
    # a failure here must not report the fetch as failed (it would be stored but counted as "wrote nothing").
    with contextlib.suppress(OSError):
        fsync_dir(conn_dir)
    return final


@contextlib.contextmanager
def fetch_lock(plaid_path: Path):
    """One fetch at a time per data folder: the scheduled job and a manual `bkfeed fetch` share it.

    Does not wait: if another fetch holds the lock, raises FetchLockedError at once. The lock is released when the
    block ends, also on errors, and by the system if the process dies. The `.lock` file itself is left in place."""
    plaid_path.mkdir(parents=True, exist_ok=True)
    # O_NOFOLLOW: a symlink planted at this path (the share is writable by others) can't make the fetch create or
    # open a file elsewhere, such as in the secrets folder.
    fd = os.open(plaid_path / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FetchLockedError(f"Another bkfeed fetch holds {plaid_path / '.lock'}; try again later.") from exc
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
