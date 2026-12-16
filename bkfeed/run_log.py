"""Fetch log: one line per connection per fetch attempt, successful or not.

A failed fetch writes no raw folder (see raw_files_handler.py), so without this log a broken connection would only
show up as data quietly going stale. `bkfeed status` reads it to say what went wrong and when.

    $PLAID_PATH/<env>/fetch_log.jsonl    append-only, one JSON object per line, oldest first

Each line: `time`, `label`, `ok`, then `folder` (success) or `error` (failure: error_type, error_code, error_message,
request_id as Plaid sent them, or the exception's type and message). Never a token. Only bkfeed reads this file;
it is not part of the raw file format that bkanalysis reads.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
from pathlib import Path

from bkfeed.raw_files_handler import TOKEN_MARKERS

LOG_FILE = "fetch_log.jsonl"


def log_path(plaid_path: Path, env: str) -> Path:
    return plaid_path / env / LOG_FILE


def append(plaid_path: Path, env: str, label: str, when: dt.datetime, *, folder: Path | None = None,
           error: dict | None = None) -> None:
    """Add one attempt to the log. A log that can't be written never fails the fetch itself (the data is safe;
    only `status` loses detail), so OS errors are swallowed."""
    entry = {"time": when.astimezone(dt.timezone.utc).isoformat(timespec="seconds"), "label": label, "ok": error is None}
    if folder is not None:
        entry["folder"] = folder.name
    if error is not None:
        entry["error"] = error
    line = json.dumps(entry, ensure_ascii=False)
    if any(marker in line for marker in TOKEN_MARKERS):  # an error message should never carry a token; if it does, drop it
        entry["error"] = {k: v for k, v in (error or {}).items() if k != "error_message"}
        entry["error"]["error_message"] = "<removed: contained an access token>"
        line = json.dumps(entry, ensure_ascii=False)
    path = log_path(plaid_path, env)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)


def read(plaid_path: Path, env: str) -> list[dict]:
    """Every logged attempt, oldest first. Unreadable lines (a write cut short) are skipped."""
    path = log_path(plaid_path, env)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            entry = json.loads(line)
            if isinstance(entry, dict) and "label" in entry and "time" in entry:
                entries.append(entry)
    return entries
