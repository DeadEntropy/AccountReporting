"""Make a DEV copy of a data root: `python -m bkanalysis.clone <source root> <dev folder> [--replace]`.

A data root holds `input/` (statements, Plaid raw files, mappings), `config/` (config.ini, bkconfig.ini) and `output/`
(data_manager.csv...). The clone gets a copy of those three folders, nothing else, so a build can run against it
(`BK_DATA_ROOT=<dev folder>`, see bkanalysis.config.config_helper) without touching the source.

- The source is only read.
- The clone is built under a temporary name next to the target and renamed when complete: never a half clone.
- Refused: a target inside the source or the source inside the target; a target that exists and isn't empty, unless
  `--replace` is given **and** the target is itself a clone (it has the CLONE.json note this tool leaves), so a wrong
  path can't wipe a folder that isn't a clone (the source, for one).
- Files get the usual permissions of new files (not the source's: a read-only source would give a read-only clone)
  and keep their modification times. Hidden temporary files left by an interrupted write (`.*.tmp`, or
  `.<random>.tmp.<name>` from bkanalysis.file_io) are skipped.

Standard library only: runs on Windows, Linux and in the containers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

FOLDERS = ("input", "config", "output")  # what a clone contains
REQUIRED = ("input", "config")  # a data root has at least these
NOTE = "CLONE.json"


class CloneError(Exception):
    """The clone was refused or failed; the message says why. Nothing was changed at the target."""


@dataclass(frozen=True)
class CloneResult:
    target: Path
    files: int
    bytes: int
    replaced: bool


def clone(source, target, replace: bool = False) -> CloneResult:
    """Copy `input/`, `config/` and `output/` of the data root `source` into a new folder `target` (see the module
    docstring for the rules). Returns what was copied; raises CloneError when refused."""
    src = Path(os.path.realpath(source))
    dst = Path(os.path.realpath(target))
    _check(src, dst, replace)

    tmp = dst.parent / f".{dst.name}.partial-{uuid.uuid4().hex[:8]}"
    try:
        tmp.mkdir()
        files = size = 0
        for name in FOLDERS:
            if (src / name).is_dir():
                n, b = _copy_tree(src / name, tmp / name)
                files, size = files + n, size + b
        note = {"source": str(src), "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "folders": [name for name in FOLDERS if (src / name).is_dir()], "by": "bkanalysis.clone"}
        (tmp / NOTE).write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        replaced = _publish(tmp, src, dst, replace)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return CloneResult(target=dst, files=files, bytes=size, replaced=replaced)


def _publish(tmp: Path, src: Path, dst: Path, replace: bool) -> bool:
    """Put the complete copy `tmp` in place at `dst`; True if it replaced an earlier clone.

    The target is checked again here, not only before copying: if it changed meanwhile (filled by someone else, its
    clone note removed), the rules still hold. An earlier clone is moved aside, not deleted, until the new copy is in
    place, and moved back if that fails, so a failed replacement keeps the earlier clone."""
    _check(src, dst, replace)
    if not dst.exists():
        tmp.rename(dst)
        return False
    if not any(dst.iterdir()):
        dst.rmdir()  # an empty folder: just take its place
        tmp.rename(dst)
        return False
    # Only an earlier clone gets here (_check: --replace given and the target has its CLONE.json).
    old = dst.parent / f".{dst.name}.old-{uuid.uuid4().hex[:8]}"
    # The paths are the user's command-line arguments by design (SonarCloud flags them as path traversal): the
    # protection is that only a folder just checked to be a clone is ever moved aside and deleted.
    dst.rename(old)
    try:
        tmp.rename(dst)
    except BaseException:
        old.rename(dst)
        raise
    shutil.rmtree(old, ignore_errors=True)  # the earlier clone this function moved aside
    return True


def _check(src: Path, dst: Path, replace: bool) -> None:
    missing = [name for name in REQUIRED if not (src / name).is_dir()]
    if missing:
        raise CloneError(f"{src} is not a data root: no {' or '.join(name + '/' for name in missing)} folder")
    if src == dst or src in dst.parents or dst in src.parents:
        raise CloneError(f"the target {dst} and the source {src} overlap: the clone must be a separate folder")
    if not dst.parent.is_dir():
        raise CloneError(f"the target's folder {dst.parent} doesn't exist")
    if dst.exists():
        if not dst.is_dir():
            raise CloneError(f"the target {dst} exists and is not a folder")
        if any(dst.iterdir()):
            if not replace:
                raise CloneError(f"the target {dst} isn't empty: pass --replace to replace an earlier clone")
            if not (dst / NOTE).is_file():
                raise CloneError(f"the target {dst} isn't a clone (no {NOTE}): refusing to replace it")


def _copy_tree(src: Path, dst: Path) -> tuple[int, int]:
    """Copy the folder `src` to the new folder `dst`: contents and modification times, not permissions. Symlinks are
    copied as the files they point to. Returns (files, bytes)."""
    files = size = 0
    dst.mkdir()
    for entry in sorted(src.iterdir()):
        if _is_temporary(entry.name):
            continue
        if entry.is_dir():
            n, b = _copy_tree(entry, dst / entry.name)
            files, size = files + n, size + b
        elif entry.is_file():
            shutil.copyfile(entry, dst / entry.name)
            st = entry.stat()
            os.utime(dst / entry.name, ns=(st.st_atime_ns, st.st_mtime_ns))
            files, size = files + 1, size + st.st_size
    return files, size


def _is_temporary(name: str) -> bool:
    """A hidden temporary file left by an interrupted write: `.<name>.tmp` style, or bkanalysis.file_io's
    `.<random>.tmp.<name>`."""
    return name.startswith(".") and (name.endswith(".tmp") or ".tmp." in name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bkanalysis.clone", description=(
        "Copy input/, config/ and output/ of a data root into a new DEV folder. The source is only read."))
    parser.add_argument("source", help="the data root to copy (e.g. the PROD share)")
    parser.add_argument("target", help="the new DEV folder (must not exist, or be empty)")
    parser.add_argument("--replace", action="store_true", help="replace the target if it is an earlier clone")
    args = parser.parse_args(argv)
    try:
        result = clone(args.source, args.target, replace=args.replace)
    except CloneError as exc:
        print(f"clone: {exc}", file=sys.stderr)
        return 1
    verb = "replaced" if result.replaced else "created"
    print(f"{verb} {result.target}: {result.files} files, {result.bytes / 1e6:.1f} MB")
    print(f"use it with BK_DATA_ROOT={result.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
