"""Make a DEV copy of a data root: `python -m bkanalysis.clone <source root> <dev folder> [--replace]`.

A data root holds `input/` (statements, Plaid raw files, mappings), `config/` (config.ini, bkconfig.ini) and `output/`
(data_manager.csv...). The clone gets a copy of those three folders, nothing else, so a build can run against it
(`BK_DATA_ROOT=<dev folder>`, see bkanalysis.config.config_helper) without touching the source.

- The source is only read.
- The clone is built under a temporary name next to the target and renamed when complete: never a half clone.
- Refused: a target inside the source or the source inside the target; a target that exists and isn't empty, unless
  `--replace` is given **and** the target is itself a clone (it has the CLONE.json note this tool leaves), so a wrong
  path can't wipe a folder that isn't a clone (the source, for one). The decision is tied to the folder actually
  replaced: it is moved aside first and checked again there, then moved back if it isn't a clone.
- Links inside the source are followed only when they point inside the source (nothing from elsewhere is copied into
  DEV, and a link can't reach the target); a link that points outside it, or a folder link that loops, is refused.
- Files get the usual permissions of new files (not the source's: a read-only source would give a read-only clone)
  and keep their modification times. Hidden temporary files left by an interrupted write (`.*.tmp`, or
  `.<random>.tmp.<name>` from bkanalysis.file_io) are skipped.
- The clone's config.ini is checked for paths that could reach outside the clone (absolute, or with `..`): they are
  reported, since a build in DEV would follow them.

Standard library only: runs on Windows, Linux and in the containers.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import datetime as dt
import json
import os
import re
import shutil
import sys
import uuid
from dataclasses import dataclass, field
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
    leftover: Path | None = None  # the earlier clone, if it couldn't be deleted after the replacement
    warnings: list[str] = field(default_factory=list)


def clone(source, target, replace: bool = False) -> CloneResult:
    """Copy `input/`, `config/` and `output/` of the data root `source` into a new folder `target` (see the module
    docstring for the rules). Returns what was copied; raises CloneError when refused."""
    src = Path(os.path.realpath(source))
    dst = Path(os.path.realpath(target))
    _check(src, dst, replace)
    warnings = _leftovers(dst)

    tmp = dst.parent / f".{dst.name}.partial-{uuid.uuid4().hex[:8]}"
    try:
        tmp.mkdir()
        files = size = 0
        for name in FOLDERS:
            if (src / name).is_dir():
                real = os.path.realpath(src / name)
                if not _inside(real, src):
                    raise CloneError(f"{src / name} is a link to {real}, outside the source: refusing to copy data from there")
                n, b = _copy_tree(src / name, tmp / name, src, {real})
                files, size = files + n, size + b
        note = {"source": str(src), "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "folders": [name for name in FOLDERS if (src / name).is_dir()], "by": "bkanalysis.clone"}
        (tmp / NOTE).write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        warnings += _config_warnings(tmp / "config" / "config.ini")
        replaced, leftover = _publish(tmp, src, dst, replace)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return CloneResult(target=dst, files=files, bytes=size, replaced=replaced, leftover=leftover, warnings=warnings)


def _publish(tmp: Path, src: Path, dst: Path, replace: bool) -> tuple[bool, Path | None]:
    """Put the complete copy `tmp` in place at `dst`. Returns (replaced an earlier clone, earlier clone left behind).

    The rules are checked again here (the target may have changed during the copy), and every step that could remove
    data is tied to the folder it acts on, not to an earlier look at the path:
    - without --replace, an existing target is removed with rmdir, which the system refuses if it isn't empty;
    - with --replace, the target is moved aside and its CLONE.json checked **in the moved folder**: if it isn't a
      clone after all, it is moved back and the clone is refused. The earlier clone is deleted only once the new copy
      is in place, and moved back if putting the new copy in place fails."""
    _check(src, dst, replace)
    if not dst.exists():
        tmp.rename(dst)
        return False, None
    if not replace or not any(dst.iterdir()):
        try:
            dst.rmdir()  # only an empty folder: the system refuses a non-empty one
        except OSError as exc:
            raise CloneError(f"the target {dst} isn't empty: pass --replace to replace an earlier clone") from exc
        tmp.rename(dst)
        return False, None
    # The paths are the user's command-line arguments by design (SonarCloud flags them as path traversal): the
    # protection is that only a folder verified to be a clone, after it was moved aside, is ever deleted.
    old = dst.parent / f".{dst.name}.old-{uuid.uuid4().hex[:8]}"
    dst.rename(old)
    if not (old / NOTE).is_file():
        old.rename(dst)
        raise CloneError(f"the target {dst} isn't a clone (no {NOTE}): refusing to replace it")
    try:
        tmp.rename(dst)
    except BaseException:
        old.rename(dst)
        raise
    shutil.rmtree(old, ignore_errors=True)  # the earlier clone this function moved aside and checked
    return True, (old if old.exists() else None)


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


def _copy_tree(src: Path, dst: Path, root: Path, active: set[str]) -> tuple[int, int]:
    """Copy the folder `src` to the new folder `dst`: contents and modification times, not permissions. Returns
    (files, bytes). Links are followed only to something inside the source root `root`; `active` holds the real
    paths of the folders being copied above this one, so a folder link back to one of them (a loop) is refused."""
    files = size = 0
    dst.mkdir()
    for entry in sorted(src.iterdir()):
        if _is_temporary(entry.name):
            continue
        real = os.path.realpath(entry)
        if entry.is_symlink() and not _inside(real, root):
            raise CloneError(f"{entry} is a link to {real}, outside the source: refusing to copy data from there")
        if entry.is_dir():
            if real in active:
                raise CloneError(f"{entry} links back to a folder being copied ({real}): refusing to loop")
            n, b = _copy_tree(entry, dst / entry.name, root, active | {real})
            files, size = files + n, size + b
        elif entry.is_file():
            shutil.copyfile(entry, dst / entry.name)
            st = entry.stat()
            os.utime(dst / entry.name, ns=(st.st_atime_ns, st.st_mtime_ns))
            files, size = files + 1, size + st.st_size
    return files, size


def _inside(path: str, root: Path) -> bool:
    return Path(path) == root or root in Path(path).parents


def _is_temporary(name: str) -> bool:
    """A hidden temporary file left by an interrupted write: `.<name>.tmp` style, or bkanalysis.file_io's
    `.<random>.tmp.<name>`."""
    return name.startswith(".") and (name.endswith(".tmp") or ".tmp." in name)


def _leftovers(dst: Path) -> list[str]:
    """Hidden folders an interrupted earlier run left next to the target (`.<name>.old-*`: an earlier clone moved aside;
    `.<name>.partial-*`: an unfinished copy). Reported, not touched: an `.old-` folder may hold the only copy of an
    earlier clone's data."""
    if not dst.parent.is_dir():
        return []
    pattern = re.compile(rf"^\.{re.escape(dst.name)}\.(old|partial)-[0-9a-f]{{8}}$")
    return [f"left by an interrupted earlier run, not touched: {p}" for p in sorted(dst.parent.iterdir())
            if pattern.match(p.name)]


def _config_warnings(config_file: Path) -> list[str]:
    """Paths in the clone's config.ini that a build in the clone would follow outside it: absolute, or with `..`."""
    if not config_file.is_file():
        return []
    config = configparser.ConfigParser(interpolation=None)
    try:
        config.read(config_file)  # the default encoding, as the pipeline's own readers use
    except (configparser.Error, UnicodeDecodeError) as exc:
        return [f"config.ini could not be read to check its paths: {exc}"]
    found = []
    for section in config.sections():
        for key, value in config[section].items():
            if key.startswith(("path", "folder")) or key == "source_map":
                paths, problem = _paths_in(key, value)
                if problem:
                    found.append(f"[{section}] {key}: {problem}")
                for path in paths:
                    if os.path.isabs(path) or ".." in Path(path).parts:
                        found.append(f"[{section}] {key}: {path}")
    if not found:
        return []
    return ["config.ini has paths a build in the clone would follow outside it (absolute or with ..): "
            + "; ".join(found)]


def _paths_in(key: str, value: str) -> tuple[list[str], str | None]:
    """The paths in one config entry, and a problem if it couldn't be checked. `source_map` is parsed as MarketLoader
    parses it: a dict of instrument -> (source, ...), the source name in any case; FILE sources carry a path."""
    if key != "source_map":
        return [value.strip()], None
    try:
        sources = ast.literal_eval(value)
        return [str(v[1]) for v in sources.values()
                if isinstance(v, (tuple, list)) and len(v) >= 2 and str(v[0]).upper() == "FILE"], None
    except (ValueError, SyntaxError, TypeError, AttributeError) as exc:
        return [], f"couldn't be parsed to check its FILE paths ({exc})"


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
    for warning in result.warnings:
        print(f"clone: warning: {warning}", file=sys.stderr)
    if result.leftover:
        print(f"clone: warning: the earlier clone could not be fully deleted: {result.leftover}", file=sys.stderr)
    print(f"use it with BK_DATA_ROOT={result.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
