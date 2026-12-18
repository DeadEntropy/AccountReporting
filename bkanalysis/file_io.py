"""Writing the dataset's files safely: complete or not at all.

The outputs (data_manager.csv, data_market.csv...) and the mapping files are read by other processes (the dashboard,
the next build) and may be written by more than one (a scheduled build, a manual run). A plain `to_csv` truncates the
file first: a reader can see it half-written, and a crash leaves it truncated. `write_csv_atomic` writes a hidden
temporary file next to the target, then renames it over the target in one step.
"""

from __future__ import annotations

import os
import tempfile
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
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=f".{target.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        # newline="": to_csv writes its own line endings (pandas' advice when it is given an open file).
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            data.to_csv(f, **to_csv_kwargs)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, _mode_for(target))
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(folder)


def _mode_for(target: Path) -> int:
    """The permissions to give the replacement: the existing file's, else those of a new file (0o666 minus umask).
    mkstemp creates the temporary file readable by its owner only, which the replacement must not keep."""
    try:
        return target.stat().st_mode & 0o7777
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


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
