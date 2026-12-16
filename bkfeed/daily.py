"""The daily job: fetch every enabled connection (then, once the bkanalysis Plaid source exists, rebuild the dataset).

`bkfeed run-daily` runs it once; `bkfeed serve` (scheduler.py) runs it every day at the configured time.
"""

from __future__ import annotations

from dataclasses import dataclass

from bkfeed import fetch
from bkfeed.config import Settings
from bkfeed.plaid_utils import describe_error


@dataclass(frozen=True)
class DailyResult:
    fetches: list[tuple[str, fetch.FetchResult | Exception]]  # per connection, in order: the result or the error

    @property
    def failed(self) -> list[str]:
        return [label for label, result in self.fetches if isinstance(result, Exception)]


def run_daily(settings: Settings, labels: list[str] | None = None) -> DailyResult:
    """Fetch `labels` (default: every enabled connection). One connection's failure doesn't stop the others and is
    returned in the result (and recorded in the fetch log). A problem that stops every connection (another fetch holds
    the lock, the Plaid client can't be built) raises before any attempt, like `fetch_many`.

    The bkanalysis build (Plaid source + statements -> data_manager.csv) joins here once the Plaid source exists."""
    return DailyResult(fetches=fetch.fetch_many(settings, labels))


def describe(label: str, result: fetch.FetchResult | Exception) -> str:
    """One line for one connection's outcome, as `fetch`, `run-daily` and `serve` print it."""
    if isinstance(result, Exception):
        return f"FAILED {label}: {describe_error(result)}"
    kind = "full sync" if result.first_sync else "incremental"
    return (f"ok {label} ({kind}): +{result.added} ~{result.modified} -{result.removed}, "
            f"{result.accounts} accounts, status {result.update_status} -> {result.folder.name}")
