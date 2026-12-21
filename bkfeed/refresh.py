"""The refresh: bring the data up to date. Fetches every enabled connection, then, when `[bkfeed] build = true`,
rebuilds the dataset (build.py: statements + raw Plaid files -> data_manager.csv).

`bkfeed refresh` runs it once, now; `bkfeed serve` (scheduler.py) runs it at the times in `[schedule]`.
"""

from __future__ import annotations

from dataclasses import dataclass

from bkfeed import build, fetch
from bkfeed.config import Settings
from bkfeed.plaid_utils import describe_error


@dataclass(frozen=True)
class RefreshResult:
    fetches: list[tuple[str, fetch.FetchResult | Exception]]  # per connection, in order: the result or the error
    build: build.BuildResult | Exception | None = None  # None: the build is off ([bkfeed] build)

    @property
    def failed(self) -> list[str]:
        return [label for label, result in self.fetches if isinstance(result, Exception)]

    @property
    def build_failed(self) -> bool:
        """The build failed, or only a part of it did (its prices, data_market.csv, or status.json)."""
        return isinstance(self.build, Exception) or (self.build is not None and self.build.failed)


def refresh(settings: Settings) -> RefreshResult:
    """Fetch every enabled connection, then build if `[bkfeed] build = true`. One connection's failure doesn't stop
    the others and is returned in the result (and recorded in the fetch log). A problem that stops every connection
    (another fetch holds the lock, the Plaid client can't be built) raises before any attempt, like `fetch_many`, and
    nothing is built.

    The build runs even if some connections failed: their accounts are only as current as their last fetch. Its
    failure is returned in the result too (the previous output stays)."""
    fetches = fetch.fetch_many(settings)
    built = None
    if settings.build:
        try:
            built = build.build(settings)
        except Exception as exc:  # noqa: BLE001 -- reported with the fetches; the scheduler must go on
            built = exc
    return RefreshResult(fetches=fetches, build=built)


def describe(label: str, result: fetch.FetchResult | Exception) -> str:
    """One line for one connection's outcome, as `fetch`, `refresh` and `serve` print it."""
    if isinstance(result, Exception):
        return f"FAILED {label}: {describe_error(result)}"
    kind = "full sync" if result.first_sync else "incremental"
    return (f"ok {label} ({kind}): +{result.added} ~{result.modified} -{result.removed}, "
            f"{result.accounts} accounts, status {result.update_status} -> {result.folder.name}")
