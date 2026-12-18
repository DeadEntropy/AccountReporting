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
      ones), so a process that could read the old file can read the new one.
    - A symlink is followed: its target is replaced, as a plain `to_csv` would write through it.
    """
    target = Path(os.path.realpath(path))
    folder = target.parent
    tmp = folder / f".{secrets.token_hex(6)}{TMP_MARKER}{target.name}"
    try:
        data.to_csv(tmp, **to_csv_kwargs)
        with open(tmp, "rb+") as f:  # to_csv has closed it: force its content to disk before it replaces the target
            os.fsync(f.fileno())
        _copy_owner_group_and_permissions(target, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(folder)


def _copy_owner_group_and_permissions(target: Path, tmp: Path) -> None:
    """Give the replacement the group and permissions of the file it replaces (a new target keeps the usual ones the
    temporary file was created with). The group can only be set to one the writer belongs to; otherwise it stays the
    writer's, as it would for any new file."""
    try:
        st = target.stat()
    except FileNotFoundError:
        return
    if hasattr(os, "chown") and st.st_gid != tmp.stat().st_gid:
        try:
            os.chown(tmp, -1, st.st_gid)
        except OSError:
            pass
    os.chmod(tmp, stat.S_IMODE(st.st_mode))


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
