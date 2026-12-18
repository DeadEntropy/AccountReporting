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


def write_csv_atomic(data, path, **to_csv_kwargs) -> None:
    """Write `data` (a DataFrame or Series) to the CSV file `path`, replacing it in one step.

    - A reader sees the old file or the new one, never a mix; if writing fails, the old file is left as it was and the
      temporary file is removed.
    - The new file keeps the old one's permissions (a new file gets the usual ones), so a process that could read the
      old file can read the new one.
    - A symlink is followed: its target is replaced, as a plain `to_csv` would write through it.

    `to_csv_kwargs` are passed to `to_csv` (`index=False`...). The text is UTF-8, as `to_csv` writes to a path.
    """
    target = Path(os.path.realpath(path))
    folder = target.parent
    tmp = folder / f".{target.name}.{secrets.token_hex(6)}.tmp"
    try:
        # "x": a new file (never an existing one), with the permissions the system gives any new file.
        # newline="": to_csv writes its own line endings (pandas' advice when it is given an open file).
        with open(tmp, "x", encoding="utf-8", newline="") as f:
            data.to_csv(f, **to_csv_kwargs)
            f.flush()
            os.fsync(f.fileno())
        _copy_permissions(target, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(folder)


def _copy_permissions(target: Path, tmp: Path) -> None:
    """Give the replacement the permissions of the file it replaces. A new target keeps the usual permissions the
    temporary file was created with."""
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        return
    os.chmod(tmp, mode)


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
