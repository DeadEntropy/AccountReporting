"""The dashboard's data, reloaded when the pipeline writes a new build: no restart needed.

The pipeline (`bkfeed build`) replaces data_manager.csv, then data_market.csv (+ its asset map), each atomically but
not together, and `status.json` last. The rules below are the reader's side of that contract (bkfeed/DESIGN.md);
they use the files' modification times only, one `stat` per file per check:

- Signal: when the files change and no output is newer than status.json, a build has finished: load it.
- Consistent load: the times are taken before and after loading; if any changed, a build wrote meanwhile: what was
  loaded is thrown away and the next check tries again.
- No signal: outputs newer than status.json (or no status.json: an older pipeline, a manual copy, a build that
  stopped before the end) are loaded once they haven't changed for SETTLE_SECONDS, marked unconfirmed.
- What is loaded is the set of files the check admitted: if they changed before the load began, nothing is loaded
  and the next check decides again (signalled, or settled).
- A load that fails (a broken file) keeps the current data and isn't retried until the files change again.

A load builds a new `Snapshot` (managers and their caches) to the side and then replaces `DataSource.current` in one
assignment: a callback takes `current` once and uses that snapshot to the end, so it never mixes two builds. Open
pages are not redrawn: their next interaction uses the new data, and the data-status line offers a page reload.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

STATUS_FILE = "status.json"  # bkfeed.build.STATUS_FILE (bkfeed isn't installed in the dashboard image)
STATUS_FORMAT = 1  # the status.json format this reader understands
OUTPUT_FILES = ("data_manager.csv", "data_market.csv", "data_market_asset_map.csv")  # what initialize_managers reads
SETTLE_SECONDS = 600  # no signal: how long the outputs must stay unchanged before they are loaded anyway
CHECK_SECONDS = 60  # default interval of the background check (DATA_CHECK_SECONDS)

Fingerprint = dict  # file name -> (mtime_ns, size), or None for a missing file


class FilesChangedError(RuntimeError):
    """The files changed while they were being loaded: what was loaded may mix two builds."""


def fingerprint(data_path: str) -> Fingerprint:
    """The modification time and size of status.json and of each output, None for a missing one."""
    result = {}
    for name in (STATUS_FILE, *OUTPUT_FILES):
        try:
            st = os.stat(os.path.join(data_path, name))
        except FileNotFoundError:
            result[name] = None
        else:
            result[name] = (st.st_mtime_ns, st.st_size)
    return result


def is_signalled(fp: Fingerprint) -> bool:
    """A finished build: status.json is there and no output is missing or newer than it."""
    status = fp.get(STATUS_FILE)
    if status is None:
        return False
    return all(fp.get(name) is not None and fp[name][0] <= status[0] for name in OUTPUT_FILES)


def read_status(data_path: str) -> dict | None:
    """status.json, or None if it is missing, unreadable or in a format this reader doesn't know (logged)."""
    path = os.path.join(data_path, STATUS_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            status = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("Ignoring %s: %s", path, exc)
        return None
    if not isinstance(status, dict) or status.get("format") != STATUS_FORMAT:
        log.warning("Ignoring %s: format %r, not %d", path, status.get("format") if isinstance(status, dict) else None,
                    STATUS_FORMAT)
        return None
    return status


@dataclass
class Snapshot:
    """One loaded build: the managers, the caches computed from them, and what is known about the build."""

    version: int  # 1 for the data loaded at startup, +1 at each reload (logs and tests)
    transformation_manager: object
    figure_manager: object
    fingerprint: Fingerprint
    status: dict | None  # status.json as read with the files (None: missing or unreadable)
    confirmed: bool  # loaded on the pipeline's signal (False: no status.json, or outputs newer than it)
    loaded_at: dt.datetime
    # unique per snapshot, across restarts (a restarted process numbers its first load 1 again): what a page records
    # to know whether the data changed since it was rendered
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    salary_cache: dict = field(default_factory=dict)  # per Period, filled by the callbacks
    category_cache: dict = field(default_factory=dict)  # per Period, filled by the callbacks

    @property
    def last_date(self) -> dt.date | None:
        """The last transaction date of the dataset."""
        dates = self.transformation_manager.data_manager.transactions["Date"]
        return dates.max().date() if len(dates) else None

    @property
    def first_date(self) -> dt.date | None:
        """The first transaction date of the dataset."""
        dates = self.transformation_manager.data_manager.transactions["Date"]
        return dates.min().date() if len(dates) else None

    @property
    def prices_last_date(self) -> dt.date | None:
        prices = self.transformation_manager.market_manager.prices
        if prices is None or prices.empty:
            return None
        return prices.index.get_level_values("Date").max().date()

    @property
    def prices_stale(self) -> bool:
        """The last build couldn't update the prices: data_market.csv is an earlier build's."""
        return bool(self.status) and not self.status.get("prices", {}).get("ok", True)


class DataSource:
    """The current `Snapshot`, and the checks that replace it when the pipeline writes a new build.

    `load()` returns (transformation_manager, figure_manager) from the files in `data_path`; `warm(snapshot)`, if
    given, fills a new snapshot's caches before it replaces the current one (so the first visitor doesn't wait)."""

    def __init__(self, load: Callable[[], tuple], data_path: str, warm: Callable[[Snapshot], None] | None = None,
                 settle_seconds: float = SETTLE_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._load = load
        self.data_path = data_path
        self._warm = warm
        self._settle_seconds = settle_seconds
        self._clock = clock
        self._check_lock = threading.Lock()  # one check (and load) at a time
        self._pending: tuple[Fingerprint, float] | None = None  # unsignalled files, and since when they are unchanged
        self._failed: Fingerprint | None = None  # the files of the last failed load: not retried until they change
        self.current: Snapshot | None = None
        self._stop = threading.Event()

    def load_initial(self, attempts: int = 3) -> Snapshot:
        """Load at startup, whatever is there (signalled or not). If a build is writing meanwhile, try again; after
        `attempts`, keep the last load (the next check replaces it once the build has finished). A failure raises:
        the dashboard can't start without data."""
        for attempt in range(1, attempts + 1):
            try:
                self.current = self._build_snapshot()
                break
            except FilesChangedError:
                if attempt == attempts:
                    self.current = self._build_snapshot(allow_changes=True)
        return self.current

    def check(self) -> bool:
        """Compare the files with the current snapshot's; load them if a build finished (or, without its signal,
        once they have settled). True if the current snapshot was replaced. Never raises: a failed load is logged
        and the current data kept."""
        with self._check_lock:
            fp = fingerprint(self.data_path)
            if self.current is not None and fp == self.current.fingerprint:
                self._pending = None
                return False
            if fp == self._failed:
                return False
            if not is_signalled(fp):
                now = self._clock()
                if self._pending is None or self._pending[0] != fp:
                    self._pending = (fp, now)  # changed (again): wait until it stays as it is
                    return False
                if now - self._pending[1] < self._settle_seconds:
                    return False
            return self._reload(fp)

    def _reload(self, admitted: Fingerprint) -> bool:
        try:
            snapshot = self._build_snapshot(admitted)
        except FilesChangedError:
            log.info("The data files changed while loading; trying again at the next check.")
            return False
        except Exception:  # noqa: BLE001 -- keep serving the current data; the cause goes to the log
            self._failed = admitted  # these files: newer ones, written meanwhile, stay eligible
            log.exception("Reloading the data failed; keeping the data loaded at %s", self._loaded_at())
            return False
        self._pending, self._failed = None, None
        self.current = snapshot
        log.info("Reloaded the data (version %d, %s): transactions to %s, prices to %s.", snapshot.version,
                 "signalled" if snapshot.confirmed else "UNCONFIRMED", snapshot.last_date, snapshot.prices_last_date)
        return True

    def _build_snapshot(self, admitted: Fingerprint | None = None, allow_changes: bool = False) -> Snapshot:
        """Load the files; `admitted`: the files `check` found ready, which must still be the ones there.
        FilesChangedError if they changed (before or during the load), unless `allow_changes` (the last startup
        attempt: then the snapshot is unconfirmed)."""
        before = fingerprint(self.data_path)
        if admitted is not None and before != admitted:
            raise FilesChangedError("the data files changed since they were checked")
        status = read_status(self.data_path)
        transformation_manager, figure_manager = self._load()
        after = fingerprint(self.data_path)
        if not allow_changes and after != before:
            raise FilesChangedError("the data files changed while loading")
        snapshot = Snapshot(
            version=self.current.version + 1 if self.current else 1,
            transformation_manager=transformation_manager,
            figure_manager=figure_manager,
            fingerprint=before,
            status=status,
            confirmed=after == before and is_signalled(before) and status is not None,
            loaded_at=dt.datetime.now(dt.timezone.utc),
        )
        if self._warm is not None:
            self._warm(snapshot)
        return snapshot

    def _loaded_at(self) -> str:
        return self.current.loaded_at.isoformat(timespec="seconds") if self.current else "never"

    def start_watching(self, interval: float = CHECK_SECONDS) -> threading.Thread:
        """Run `check()` every `interval` seconds in a background (daemon) thread, until `stop_watching()`. An
        unexpected error (the share unmounted: `stat` fails) is logged and the next check goes on."""

        def run():
            while not self._stop.wait(interval):
                try:
                    self.check()
                except Exception:  # noqa: BLE001 -- the watcher must outlive a bad check
                    log.exception("Checking for new data failed; trying again in %s s.", interval)

        thread = threading.Thread(target=run, name="data-watcher", daemon=True)
        thread.start()
        log.info("Checking %s for new data every %s s.", self.data_path, interval)
        return thread

    def stop_watching(self) -> None:
        self._stop.set()
