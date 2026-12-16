"""File helpers shared by the raw files and the secrets folder: new files and renames that survive a power cut."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"  # UTC; sorts in time order as plain text (fetch folders, recovery files)


def utc_stamp(when: dt.datetime) -> str:
    """`when` in UTC as TIMESTAMP_FORMAT."""
    return when.astimezone(dt.timezone.utc).strftime(TIMESTAMP_FORMAT)


def fsync_dir(path: Path) -> None:
    """Force a folder's entries (files created or renamed in it) to disk, so they survive a power cut."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def create_file(path: Path, text: str, mode: int = 0o644) -> None:
    """Create a new file with `mode` from the start (fails if it exists or is a symlink) and force its content to
    disk before returning. The caller syncs the folder (fsync_dir) once all its files are written."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
