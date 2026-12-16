"""File helpers shared by the raw files and the secrets folder: new files and renames that survive a power cut."""

from __future__ import annotations

import datetime as dt
import os
import secrets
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


def publish_new_file(path: Path, text: str, mode: int) -> None:
    """Create `path` complete or not at all, and never replace an existing file: written under a hidden temporary
    name in the same folder, then published with a hard link (which, unlike a rename, fails if `path` exists). A
    crash or Ctrl+C can leave only a hidden temporary file, never a half-written `path`."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        create_file(tmp, text, mode)
        os.link(tmp, path)  # FileExistsError if path exists: never replaced
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(path.parent)


def create_file(path: Path, text: str, mode: int = 0o644) -> None:
    """Create a new file with `mode` from the start (fails if it exists or is a symlink) and force its content to
    disk before returning. The caller syncs the folder (fsync_dir) once all its files are written."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
