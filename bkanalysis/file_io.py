"""Writing the dataset's files safely: complete or not at all.

The outputs (data_manager.csv, data_market.csv...) and the mapping files are read by other processes (the dashboard,
the next build) and may be written by more than one (a scheduled build, a manual run). A plain `to_csv` truncates the
file first: a reader can see it half-written, and a crash leaves it truncated. `write_csv_atomic` writes a hidden
temporary file next to the target, then renames it over the target in one step.
"""

from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path

TMP_MARKER = ".tmp."  # in every temporary file's name: `.<random>.tmp.<target name>`


def write_csv_atomic(data, path, **to_csv_kwargs) -> None:
    """Write `data` (a DataFrame or Series) to the CSV file `path`, replacing it in one step.

    - A reader sees the old file or the new one, never a mix; if writing fails, the old file is left as it was and the
      temporary file is removed.
    - The file is written exactly as `data.to_csv(path, **to_csv_kwargs)` would: the temporary file's name ends with
      the target's name, so pandas infers the same compression (`.gz`, `.zip`...) from it.
    - The new file keeps the old one's permissions and group where the system allows it (a new file gets the usual
      ones), so a process that could read the old file can read the new one, and one that couldn't never can, not
      even while it is being written.
    - A symlink is followed: its target is replaced, as a plain `to_csv` would write through it.
    """
    target = Path(os.path.realpath(path))
    folder = target.parent
    tmp = folder / f".{secrets.token_hex(6)}{TMP_MARKER}{target.name}"
    try:
        existing = target.stat()
    except FileNotFoundError:
        existing = None
    try:
        if existing is not None:
            # Replacing a file: the temporary one is created empty, owner-only and with the target's group BEFORE any
            # data is written (pandas then writes into it, keeping those), so a file others can't read is never
            # readable by them, even briefly. Its permissions are copied once the data is on disk.
            _create_owner_only(tmp)
            _set_group(tmp, existing.st_gid)
        data.to_csv(tmp, **to_csv_kwargs)
        with open(tmp, "rb+") as f:  # to_csv has closed it: force its content to disk before it replaces the target
            os.fsync(f.fileno())
        if existing is not None:
            os.chmod(tmp, stat.S_IMODE(existing.st_mode))
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(folder)


def _create_owner_only(tmp: Path) -> None:
    """Create the empty file `tmp`, readable and writable by its owner only (never an existing file or a symlink)."""
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.close(fd)


def _set_group(tmp: Path, gid: int) -> None:
    """Give `tmp` the group `gid` where the system allows it: only a group the writer belongs to; otherwise the file
    keeps the writer's group, as any new file would."""
    if not hasattr(os, "chown") or tmp.stat().st_gid == gid:
        return
    try:
        os.chown(tmp, -1, gid)
    except OSError:
        pass


def _fsync_dir(folder: Path) -> None:
    """Make the rename itself durable where the system allows it (Linux, macOS). Not possible on Windows, and some
    network filesystems refuse it: the rename has happened either way, so a failure here is ignored."""
    if os.name != "posix":
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
