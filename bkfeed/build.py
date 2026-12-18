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
"""

from __future__ import annotations

import configparser
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

from bkfeed import raw_files_handler
from bkfeed.config import Settings

OUTPUT_FILE = "data_manager.csv"
UNMAPPED_FILE = "unmapped_memos.csv"
UNMAPPED_COLUMNS = ["MemoSimple", "MemoMapped", "Reason", "Currency", "Count", "Amount"]


class BuildError(RuntimeError):
    pass


class DatasetNotSyncedError(BuildError):
    """data_manager.csv was replaced (readers see the new one), but its folder couldn't be synced to disk after."""


@dataclass(frozen=True)
class BuildResult:
    rows: int
    last_date: dt.date | None
    unmapped_transactions: int
    unmapped_memos: int
    output: Path
    unmapped_file: Path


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
    """Rebuild data_manager.csv and unmapped_memos.csv in DATA_PATH. `bk_config`: bkanalysis' config, already loaded
    (default: `load_bkanalysis_config`); its [Plaid] folder is checked either way. Raises on any failure.

    - The fetch lock is held from reading the raw files to the last write, so an older build can't replace the output
      of a newer one (a fetch arriving meanwhile is refused; the scheduler retries it).
    - unmapped_memos.csv is written first and data_manager.csv last, each atomically: a failure at any point leaves
      data_manager.csv as it was (the list may then already be the new build's), except a failure to sync the folder
      after data_manager.csv was replaced: DatasetNotSyncedError."""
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
        try:
            dm.to_disk(str(output))
        except ReplacedNotSyncedError as exc:
            raise DatasetNotSyncedError(f"{OUTPUT_FILE} was replaced, but {exc}") from exc

    dates = dm.transactions["Date"]
    return BuildResult(
        rows=len(dm.transactions),
        last_date=dates.max().date() if len(dates) else None,
        unmapped_transactions=int(unmapped["Count"].sum()) if len(unmapped) else 0,
        unmapped_memos=int(unmapped["MemoSimple"].nunique()) if len(unmapped) else 0,
        output=output,
        unmapped_file=unmapped_file,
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
    return line
