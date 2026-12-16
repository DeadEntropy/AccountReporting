"""Fetch log: one line per connection per fetch attempt, successful or not.

A failed fetch writes no raw folder (see raw_files_handler.py), so without this log a broken connection would only
show up as data quietly going stale. `bkfeed status` reads it to say what went wrong and when.

    $PLAID_PATH/<env>/fetch_log.jsonl    append-only, one JSON object per line, oldest first

Each line: `time`, `label`, `ok`, then `folder` (success) or `error` (failure: error_type, error_code, error_message,
request_id as Plaid sent them, or the exception's type and message). Never a token. Only bkfeed reads this file;
it is not part of the raw file format that bkanalysis reads.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from bkfeed.raw_files_handler import contains_access_token

LOG_FILE = "fetch_log.jsonl"


def log_path(plaid_path: Path, env: str) -> Path:
    return plaid_path / env / LOG_FILE


def append(plaid_path: Path, env: str, label: str, when: dt.datetime, *, folder: Path | None = None,
           error: dict | None = None) -> bool:
    """Add one attempt to the log; returns False if it could not be written. A log that can't be written never
    fails the fetch itself (the data is safe; only `status` loses detail): the caller warns instead."""
    entry = {"time": when.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), "label": label, "ok": error is None}
    if folder is not None:
        entry["folder"] = folder.name
    if error is not None:
        entry["error"] = error
    line = json.dumps(entry, ensure_ascii=False)
    if contains_access_token(line):  # an error message should never carry a token; if it does, drop it
        entry["error"] = {k: v for k, v in (error or {}).items() if k != "error_message"}
        entry["error"]["error_message"] = "<removed: contained an access token>"
        line = json.dumps(entry, ensure_ascii=False)
    data = (line + "\n").encode("utf-8")
    path = log_path(plaid_path, env)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # O_NOFOLLOW: a symlink planted at this path (the share is writable by others) can't redirect the append
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            # A write cut short earlier may have left a line without its newline: start on a fresh line, so this
            # record is never glued to (and discarded with) that fragment.
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                data = b"\n" + data
            while data:  # os.write may write only part of the buffer
                data = data[os.write(fd, data):]
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        return False
    return True


def read(plaid_path: Path, env: str) -> list[dict]:
    """Every logged attempt, oldest first. Lines that can't be read (a write cut short, even in the middle of a
    character) are skipped; the records before and after them are kept."""
    path = log_path(plaid_path, env)
    if not path.exists():
        return []
    entries = []
    for raw in path.read_bytes().split(b"\n"):
        try:
            entry = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(entry, dict) and "label" in entry and "time" in entry:
            entries.append(entry)
    return entries
