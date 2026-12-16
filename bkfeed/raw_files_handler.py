"""Raw Plaid files: one folder per connection per fetch, append-only.

    $PLAID_PATH/<env>/<label>/<YYYYMMDDTHHMMSSZ>/
        transactions_sync.json   every /transactions/sync page of the run, verbatim, in order
        accounts_get.json        /accounts/get
        item_get.json            /item/get
        manifest.json            run metadata, including cursor_before / cursor_after (written last)

A folder is built under a hidden temporary name and renamed when complete, so a folder without a dot prefix is
always complete. Folders are never edited or deleted. The next sync cursor is the newest folder's `cursor_after`.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import shutil
from pathlib import Path

FOLDER_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
MANIFEST = "manifest.json"
TOKEN_MARKERS = ("access-sandbox-", "access-development-", "access-production-")


class RunLockedError(RuntimeError):
    pass


def connection_dir(plaid_path: Path, env: str, label: str) -> Path:
    return plaid_path / env / label


def list_runs(conn_dir: Path) -> list[Path]:
    """Complete run folders of a connection, oldest first."""
    if not conn_dir.is_dir():
        return []
    return sorted(p for p in conn_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / MANIFEST).exists())


def read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))


def latest_cursor(conn_dir: Path) -> str | None:
    """Cursor to continue from: the newest run's cursor_after, or None for a first (full) sync."""
    runs = list_runs(conn_dir)
    if not runs:
        return None
    return read_manifest(runs[-1]).get("cursor_after") or None


def _dumps(name: str, data) -> str:
    text = json.dumps(data, indent=1, ensure_ascii=False)
    if any(marker in text for marker in TOKEN_MARKERS):  # belt and braces: Plaid responses never hold the token
        raise RuntimeError(f"Refusing to write {name}: it contains an access token.")
    return text


def _write_file(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_run(conn_dir: Path, when: dt.datetime, files: dict[str, object], manifest: dict) -> Path:
    """Write one complete run folder atomically and return its path. `files` maps file names to JSON data."""
    conn_dir.mkdir(parents=True, exist_ok=True)
    final = conn_dir / when.astimezone(dt.timezone.utc).strftime(FOLDER_TIME_FORMAT)
    if final.exists():
        raise FileExistsError(f"{final} already exists; runs are never overwritten.")
    # Folder names are the replay order and pick the next cursor, so they must keep increasing. Refuse a run that
    # would sort before an existing one (clock moved backwards) rather than store it out of order.
    runs = list_runs(conn_dir)
    if runs and final.name <= runs[-1].name:
        raise RuntimeError(
            f"Run time {final.name} is not after the latest run {runs[-1].name} (clock moved backwards?); not written."
        )
    tmp = conn_dir / f".tmp-{final.name}-{os.getpid()}"
    tmp.mkdir()
    try:
        texts = {name: _dumps(name, data) for name, data in files.items()}
        texts[MANIFEST] = _dumps(MANIFEST, manifest)  # manifest last: its presence marks a complete folder
        for name, text in texts.items():
            _write_file(tmp / name, text)
        _fsync_dir(tmp)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    # Published: the folder is complete and in place. Syncing the parent only makes the rename durable sooner, so
    # a failure here must not report the run as failed (it would be stored but counted as "wrote nothing").
    with contextlib.suppress(OSError):
        _fsync_dir(conn_dir)
    return final


@contextlib.contextmanager
def run_lock(plaid_path: Path):
    """One fetch at a time per data folder (scheduled and manual runs share it)."""
    plaid_path.mkdir(parents=True, exist_ok=True)
    with open(plaid_path / ".lock", "a", encoding="utf-8") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunLockedError(f"Another bkfeed run holds {plaid_path / '.lock'}; try again later.") from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
