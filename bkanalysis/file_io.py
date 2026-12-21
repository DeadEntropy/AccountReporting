"""Writing the dataset's files safely: complete or not at all.

The outputs (data_manager.csv, data_market.csv...) and the mapping files are read by other processes (the dashboard,
the next build) and may be written by more than one (a scheduled build, a manual run). A plain `to_csv` truncates the
file first: a reader can see it half-written, and a crash leaves it truncated. `write_csv_atomic` writes a hidden
temporary file next to the target, then renames it over the target in one step; `write_text_atomic` does the
same for a text file (the build's status.json).
"""

from __future__ import annotations

import errno
import os
import secrets
import stat
from pathlib import Path

from pandas.io.common import infer_compression

TMP_MARKER = ".tmp."  # in every temporary file's name: `.<random>.tmp.<target name>`
_ACL = "system.posix_acl_access"  # Linux: a file's access ACL, as an extended attribute
_UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL}  # the system or filesystem can't do it at all


def write_csv_atomic(data, path, **to_csv_kwargs) -> None:
    """Write `data` (a DataFrame or Series) to the CSV file `path`, replacing it in one step.

    - A reader sees the old file or the new one, never a mix; if writing fails, the old file is left as it was and the
      temporary file is removed.
    - The file holds what `data.to_csv(path, **to_csv_kwargs)` would write; compression (`.gz`, `.zip`...) is inferred
      from `path` as pandas does. (A compressed file's internal name, if any, is the temporary one.) Only the default
      `mode="w"` is accepted: appending can't be done by replacing the file.
    - The new file keeps the old one's permissions, Linux access ACL and group where the system allows it (a new file
      gets the usual ones), so a process that could read the old file can read the new one, and one that couldn't
      never can, not even while it is being written.
    - Like a plain `to_csv`, it refuses to replace a file the writer may not write (`PermissionError`), even where
      the folder would allow the rename.
    - A symlink is followed: its target is replaced, as a plain `to_csv` would write through it. `~` is expanded.
    """
    if to_csv_kwargs.get("mode", "w") != "w":
        raise ValueError(f"write_csv_atomic replaces the file: mode={to_csv_kwargs['mode']!r} isn't supported")
    requested = os.path.expanduser(os.fspath(path))
    if "compression" not in to_csv_kwargs:  # from the name asked for, as pandas would (a symlink's target may differ)
        to_csv_kwargs["compression"] = infer_compression(requested, "infer")
    _replace_atomically(requested, lambda tmp: data.to_csv(tmp, **to_csv_kwargs))


def write_text_atomic(text: str, path, encoding: str = "utf-8") -> None:
    """Write the string `text` to the file `path`, replacing it in one step, like `write_csv_atomic` (same guarantees:
    old or new file, never a mix; permissions, ACL and group kept; symlink followed; `~` expanded)."""

    def write(tmp: Path) -> None:
        with open(tmp, "w", encoding=encoding, newline="") as f:
            f.write(text)

    _replace_atomically(os.path.expanduser(os.fspath(path)), write)


def _replace_atomically(requested: str, write) -> None:
    """Replace the file `requested` with what `write(tmp)` writes into a hidden temporary file in the same folder."""
    target = Path(os.path.realpath(requested))
    folder = target.parent
    tmp = folder / f".{secrets.token_hex(6)}{TMP_MARKER}{target.name}"
    try:
        existing = target.stat()
    except FileNotFoundError:
        existing = None
    if existing is not None and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "Permission denied: the file can't be written", str(target))
    try:
        if existing is not None:
            # Replacing a file: the temporary one is created empty, owner-only and with the target's group BEFORE any
            # data is written (`write` then writes into it, keeping those), so a file others can't read is never
            # readable by them, even briefly. Its permissions are copied once the data is on disk.
            _create_owner_only(tmp)
            _set_group(tmp, existing.st_gid)
        write(tmp)
        _fsync_file(tmp)  # `write` has closed it: force its content to disk before it replaces the target
        if existing is not None:
            _copy_acl(target, tmp)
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
    os.chmod(tmp, 0o600)  # a umask may have removed the owner's write permission: pandas must still write into it


def _fsync_file(tmp: Path) -> None:
    """Force `tmp`'s content to disk. Opened read-only on POSIX (the file may be read-only under a strict umask);
    Windows needs a write handle."""
    fd = os.open(tmp, os.O_RDONLY if os.name == "posix" else os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy_acl(target: Path, tmp: Path) -> None:
    """Linux: give `tmp` exactly `target`'s access ACL, or none if it has none. Otherwise an ACL `tmp` inherited from
    the folder's default ACL could, once the target's mode is copied, grant read access the old file didn't."""
    if not hasattr(os, "getxattr"):
        return
    try:
        acl = os.getxattr(target, _ACL)
    except OSError as exc:
        if exc.errno != errno.ENODATA and exc.errno not in _UNSUPPORTED:
            raise
        acl = None
    try:
        if acl is None:
            os.removexattr(tmp, _ACL)
        else:
            os.setxattr(tmp, _ACL, acl)
    except OSError as exc:
        if exc.errno != errno.ENODATA and exc.errno not in _UNSUPPORTED:
            raise


def _set_group(tmp: Path, gid: int) -> None:
    """Give `tmp` the group `gid` where the system allows it: only a group the writer belongs to; otherwise the file
    keeps the writer's group, as any new file would."""
    if not hasattr(os, "chown") or tmp.stat().st_gid == gid:
        return
    try:
        os.chown(tmp, -1, gid)
    except OSError:
        pass


class ReplacedNotSyncedError(OSError):
    """The file was replaced (readers see the new one), but its folder couldn't be synced to disk afterwards."""


def _fsync_dir(folder: Path) -> None:
    """Make the rename itself durable where the system allows it (Linux, macOS). Not possible on Windows, and some
    filesystems don't support it: that is ignored. A real storage error is raised, saying the file was replaced."""
    if os.name != "posix":
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise ReplacedNotSyncedError(
                exc.errno, f"the file was replaced, but its folder couldn't be synced to disk: {exc.strerror}", str(folder)
            ) from exc
    finally:
        os.close(fd)
