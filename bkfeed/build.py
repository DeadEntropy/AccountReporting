"""The build: bank statements + raw Plaid files -> `data_manager.csv`, unattended.

Runs `bkanalysis` in its non-interactive mode: no keyboard prompt, no mapping file written, no Plaid call (it reads
the raw files `fetch` wrote), and a statement file that fails to load stops it (instead of being left out). With
`[Market] instr_to_preload` set, loading the statements queries Yahoo Finance first, so the build needs network
access then. `refresh` runs it after the fetch when `[bkfeed] build = true`; `bkfeed build`
runs it alone.

- bkanalysis reads its own config (`config.ini`, found like any bkanalysis run: `BK_DATA_ROOT/config/config.ini` when
  the data root is set). Its `[Plaid] folder` must be the folder `fetch` writes for this environment
  (`PLAID_PATH/<environment>`): otherwise the build refuses, so sandbox data can never become the real dataset and a
  wrong path fails loudly instead of building from another folder.
- The fetch lock is held from reading the raw files to the last write: a `fetch` can't add a folder halfway through,
  and an older build can't replace a newer one's output.
- Written to `DATA_PATH`, each atomically (a reader never sees half a file), but not together: `unmapped_memos.csv`
  first, the memos that still need mapping (rewritten every build, empty when there are none, so it is never stale),
  then `data_manager.csv`. A failure leaves `data_manager.csv` as it was, except one while syncing its folder to disk
  after it was replaced (`DatasetNotSyncedError`). The log gets counts only.
- `status.json` is written last, after the prices, once the dataset is complete: what a reader (the dashboard) watches
  to know a new build is in place and every file of it written: it is replaced on every build (a reader watches its
  modification time); it holds the build's summary (counts and dates only). Written even when only the prices
  failed (the dataset did change; its `prices.ok` is then false); never when the dataset failed, so it always
  describes the data_manager.csv in place.
"""

from __future__ import annotations

import configparser
import datetime as dt
import json
from dataclasses import dataclass, replace
from pathlib import Path

from bkfeed import raw_files_handler
from bkfeed.config import Settings

OUTPUT_FILE = "data_manager.csv"
UNMAPPED_FILE = "unmapped_memos.csv"
UNMAPPED_ITEMS_FILE = "unmapped_amazon_items.csv"
UNMATCHED_EXPENSES_FILE = "unmatched_expenses.csv"
PRICES_FILE = "data_market.csv"  # + its side-car data_market_asset_map.csv (MarketManager.to_disk)
STATUS_FILE = "status.json"  # replaced last: when it changes, a build's files are all in place
REF_CURRENCY = "USD"  # the prices' currency: the dashboard's reference currency (REF_CURRENCY in its app.py)
UNMAPPED_COLUMNS = ["MemoSimple", "MemoMapped", "Reason", "Currency", "Count", "Amount"]


class BuildError(RuntimeError):
    pass


class DatasetNotSyncedError(BuildError):
    """data_manager.csv was replaced (readers see the new one), but its folder couldn't be synced to disk after."""


class PricesNotSyncedError(BuildError):
    """data_market.csv was replaced (readers see the new one), but its folder couldn't be synced to disk after."""


@dataclass(frozen=True)
class PricesResult:
    assets: int
    last_date: dt.date | None
    output: Path


@dataclass(frozen=True)
class BuildResult:
    rows: int
    last_date: dt.date | None
    unmapped_transactions: int
    unmapped_memos: int
    output: Path
    unmapped_file: Path
    prices: PricesResult | Exception | None = None  # an Exception: the prices failed (data_market.csv is unchanged,
    # except PricesNotSyncedError)
    status: Path | Exception | None = None  # status.json, or why it couldn't be written (the dataset is in place)

    @property
    def prices_failed(self) -> bool:
        return isinstance(self.prices, Exception)

    @property
    def status_failed(self) -> bool:
        return isinstance(self.status, Exception)

    @property
    def failed(self) -> bool:
        """A part failed (the prices or status.json): the dataset is in place, but the build must be reported failed."""
        return self.prices_failed or self.status_failed


def load_bkanalysis_config(settings: Settings) -> configparser.ConfigParser:
    """bkanalysis' config.ini, where any bkanalysis run finds it, after checking its [Plaid] folder (BuildError)."""
    from bkanalysis.config import config_helper

    source = Path(config_helper.config_source())
    bk_config = configparser.ConfigParser()
    try:
        found = bk_config.read(source)
    except configparser.Error as exc:
        raise BuildError(f"Invalid bkanalysis config {source}: {exc}") from exc
    if not found:
        raise BuildError(f"No bkanalysis config at {source.resolve()} (set BK_DATA_ROOT to the data root)")
    check_plaid_folder(bk_config, settings)
    return bk_config


def check_plaid_folder(bk_config: configparser.ConfigParser, settings: Settings) -> None:
    """The build must read the raw files this bkfeed writes: config.ini's [Plaid] folder == PLAID_PATH/<environment>."""
    from bkanalysis.config import config_helper

    if "Plaid" not in bk_config or "folder" not in bk_config["Plaid"]:
        raise BuildError("config.ini has no [Plaid] folder: the build would leave out every Plaid transaction")
    folder = Path(config_helper.get_path(bk_config["Plaid"], "folder")).resolve()
    expected = (settings.plaid_path / settings.environment).resolve()
    if folder != expected:
        raise BuildError(f"config.ini [Plaid] folder is {folder}, but bkfeed ({settings.environment}) writes to "
                         f"{expected}: refusing to build from another folder")


def build(settings: Settings, bk_config: configparser.ConfigParser | None = None) -> BuildResult:
    """Rebuild data_manager.csv, unmapped_memos.csv and the prices (data_market.csv) in DATA_PATH. `bk_config`:
    bkanalysis' config, already loaded (default: `load_bkanalysis_config`); its [Plaid] folder is checked either way.
    Raises on any failure of the dataset; a failure of the prices is returned in `BuildResult.prices` instead.

    - The fetch lock is held from reading the raw files to the last write, so an older build can't replace the output
      of a newer one (a fetch arriving meanwhile is refused; the scheduler retries it).
    - With an [Amazon] section, unmapped_amazon_items.csv: the products to add to the item mapping.
    - With a [BusinessExpenses] section, unmatched_expenses.csv: the claims without a charge.
    - unmapped_memos.csv is written first and data_manager.csv last, each atomically: a failure at any point leaves
      data_manager.csv as it was (the list may then already be the new build's), except a failure to sync the folder
      after data_manager.csv was replaced: DatasetNotSyncedError.
    - The prices come after data_manager.csv: daily prices up to today (Yahoo Finance, so the network is needed) for
      the dataset's assets, in REF_CURRENCY. Without them the dashboard can't value anything after the last
      date of the previous data_market.csv. A failure there (the network, a provider) keeps the previous price files
      and doesn't undo the dataset, which is complete without them. The download caches are cleared first: in
      `serve` the process lives on between builds, and the caches never expire.
    - status.json last, still under the lock, even if the prices failed: a reader seeing it replaced finds every
      file of that build in place (the reader's rules: bkfeed/DESIGN.md). A failure to write it is returned in
      `BuildResult.status` (the dataset is in place; a reader just won't notice it until the next build)."""
    import pandas as pd

    from bkanalysis.file_io import ReplacedNotSyncedError, write_csv_atomic
    from bkanalysis.managers.data_manager import DataManager

    if bk_config is None:
        bk_config = load_bkanalysis_config(settings)
    else:
        check_plaid_folder(bk_config, settings)
    if not settings.data_path.is_dir():  # a missing mount must not turn into a new, empty folder
        raise BuildError(f"Output folder {settings.data_path} doesn't exist (DATA_PATH)")

    output = settings.data_path / OUTPUT_FILE
    unmapped_file = settings.data_path / UNMAPPED_FILE
    dm = DataManager(bk_config, interactive=False)
    with raw_files_handler.fetch_lock(settings.plaid_path):
        dm.load_data_from_disk()
        unmapped = dm.unmapped if dm.unmapped is not None else pd.DataFrame(columns=UNMAPPED_COLUMNS)
        write_csv_atomic(unmapped, str(unmapped_file), index=False)
        if "Amazon" in bk_config:
            write_csv_atomic(dm.unmapped_items, str(settings.data_path / UNMAPPED_ITEMS_FILE), index=False)
        if "BusinessExpenses" in bk_config:
            write_csv_atomic(dm.unmatched_expenses, str(settings.data_path / UNMATCHED_EXPENSES_FILE), index=False)
        try:
            dm.to_disk(str(output))
        except ReplacedNotSyncedError as exc:
            raise DatasetNotSyncedError(f"{OUTPUT_FILE} was replaced, but {exc}") from exc
        prices = _build_prices(settings, bk_config, dm)
        dates = dm.transactions["Date"]
        result = BuildResult(
            rows=len(dm.transactions),
            last_date=dates.max().date() if len(dates) else None,
            unmapped_transactions=int(unmapped["Count"].sum()) if len(unmapped) else 0,
            unmapped_memos=int(unmapped["MemoSimple"].nunique()) if len(unmapped) else 0,
            output=output,
            unmapped_file=unmapped_file,
            prices=prices,
        )
        return replace(result, status=_write_status(settings, result))


def status_document(result: BuildResult, built_at: dt.datetime) -> dict:
    """What status.json holds for `result`, built at `built_at` (UTC). Counts and dates only: no memo or amount."""
    built_at = built_at.astimezone(dt.timezone.utc)
    prices = result.prices if isinstance(result.prices, PricesResult) else None
    return {
        "format": 1,  # changed if a field changes meaning or goes away (adding one doesn't), as the fetch manifest
        "built_at": built_at.isoformat(timespec="seconds"),
        "dataset": {"file": OUTPUT_FILE, "rows": result.rows, "last_date": _iso(result.last_date)},
        "prices": {  # not ok: data_market.csv is the previous build's (or, if only its sync failed, maybe the new one)
            "file": PRICES_FILE,
            "ok": prices is not None,
            "assets": prices.assets if prices else None,
            "last_date": _iso(prices.last_date) if prices else None,
        },
        "unmapped": {"file": UNMAPPED_FILE, "transactions": result.unmapped_transactions,
                     "memos": result.unmapped_memos},
    }


def _write_status(settings: Settings, result: BuildResult) -> Path | Exception:
    """status.json for `result`, atomically; the exception instead if it fails."""
    from bkanalysis.file_io import ReplacedNotSyncedError, write_text_atomic

    path = settings.data_path / STATUS_FILE
    text = json.dumps(status_document(result, _now()), indent=2) + "\n"
    try:
        write_text_atomic(text, path)
    except ReplacedNotSyncedError:
        return path  # in place, which is what readers need; only its durability is in doubt, as of the files before
    except Exception as exc:  # noqa: BLE001 -- the dataset is complete without it; reported, not raised
        return exc
    return path


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(day: dt.date | None) -> str | None:
    return day.isoformat() if day else None


def _build_prices(settings: Settings, bk_config: configparser.ConfigParser, dm) -> PricesResult | Exception:
    """data_market.csv for the dataset just written; the exception instead if anything fails."""
    import pandas as pd

    from bkanalysis.file_io import ReplacedNotSyncedError, write_csv_atomic
    from bkanalysis.managers.market_manager import MarketManager
    from bkanalysis.market import market_prices

    output = settings.data_path / PRICES_FILE
    map_file = Path(MarketManager._asset_map_path(str(output)))
    previous_map = None
    try:
        market_prices.clear_caches()
        mm = MarketManager(REF_CURRENCY, bk_config)
        mm.load_prices(dm)
        if mm.prices is None or mm.prices.empty:
            raise BuildError("no prices loaded")
        if map_file.exists():  # to put back if the prices can't follow it (they must stay one pair)
            previous_map = pd.read_csv(map_file, index_col=0, dtype=str, keep_default_na=False)
        mm.to_disk(str(output))  # the asset map, then the prices
    except ReplacedNotSyncedError as exc:
        # the asset map is written first: this is either it (prices unchanged) or the prices (replaced); say the worst
        return PricesNotSyncedError(f"{PRICES_FILE} may have been replaced, but {exc}")
    except Exception as exc:  # noqa: BLE001 -- the prices are optional; reported, not raised
        if previous_map is not None:
            try:
                write_csv_atomic(previous_map, str(map_file), index=True)
            except Exception as restore_exc:  # noqa: BLE001
                return BuildError(f"{exc}; and restoring the previous {map_file.name} failed: {restore_exc}")
        return exc
    dates = mm.prices.index.get_level_values("Date")
    return PricesResult(
        assets=int(mm.prices.index.get_level_values("AssetMapped").nunique()),
        last_date=dates.max().date() if len(dates) else None,
        output=output,
    )


def describe(result: BuildResult | Exception) -> str:
    """One line for the build's outcome, as `build`, `refresh` and `serve` print it."""
    from bkfeed.plaid_utils import describe_error

    if isinstance(result, DatasetNotSyncedError):
        return f"FAILED build: {describe_error(result)} (the new {OUTPUT_FILE} is in place but may not be on disk yet)"
    if isinstance(result, Exception):
        return f"FAILED build: {describe_error(result)} ({OUTPUT_FILE} is unchanged)"
    line = f"ok build: {result.rows} rows to {result.last_date} -> {result.output}"
    if result.unmapped_transactions:
        line += (f"; {result.unmapped_transactions} transaction(s) on {result.unmapped_memos} memo(s) need mapping "
                 f"(listed in {result.unmapped_file.name})")
    if isinstance(result.prices, PricesNotSyncedError):
        line += (f"; prices FAILED: {describe_error(result.prices)} (the new {PRICES_FILE} may be in place but not "
                 f"on disk yet)")
    elif result.prices_failed:
        line += f"; prices FAILED: {describe_error(result.prices)} ({PRICES_FILE} is unchanged)"
    elif result.prices is not None:
        line += f"; prices for {result.prices.assets} asset(s) to {result.prices.last_date} -> {result.prices.output.name}"
    if result.status_failed:
        line += (f"; {STATUS_FILE} FAILED: {describe_error(result.status)} (readers won't see this build until the "
                 f"next one)")
    return line
