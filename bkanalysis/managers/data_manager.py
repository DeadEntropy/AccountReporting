import configparser
import logging
import os

import pandas as pd

from bkanalysis.config import config_helper
from bkanalysis.file_io import write_csv_atomic
from bkanalysis.process import process
from bkanalysis.transforms import master_transform
from bkanalysis.transforms.account_transforms import script_transform
from bkanalysis.transforms.plaid import merge_plaid

from .manager_helper import normalize_date_column

log = logging.getLogger(__name__)


class DataManager:
    """Main Data Handling Class."""

    COLUMNS = [
        "Date",
        "Account",
        "Amount",
        "Subcategory",
        "Memo",
        "Currency",
        "MemoSimple",
        "MemoMapped",
        "Type",
        "FullType",
        "SubType",
        "FullSubType",
        "MasterType",
        "FullMasterType",
        "AccountType",
        "FacingAccount",
        "SourceFile",
    ]

    # Output order: identical inputs give an identical file. Then every other column, so the order is total.
    SORT_KEYS = ["Date", "Account", "Asset", "Quantity", "Memo", "SourceFile"]
    # Input order for processing. Transfer matching (IatIdentification.map_iat) pairs each row with the first eligible
    # offsetting row, so it needs a fixed order too: the statement loader's (newest date first, then account,
    # descending), with ties broken by every other column instead of by which file finished loading first.
    RAW_SORT_KEYS = ["Date", "Account", "Currency", "Amount", "Memo", "SourceFile"]
    RAW_DESCENDING = ("Date", "Account")

    def __init__(self, config=None, interactive=True):
        """interactive=False: an unattended build (no keyboard prompts, never writes a mapping file). The memos that
        still need mapping are counted in the log and listed in `self.unmapped` after `load_data_from_disk` (see
        `process.Process.unmapped_report`). See `process.Process`."""
        self._load_config(config)
        self.interactive = interactive
        self.include_xls = True
        self.include_json = True
        self.ignore_overrides = True
        self.remove_offsetting = True

        self.transactions = None
        self.unmapped = None  # unattended builds: the memos that still need mapping
        self.unmapped_items = None  # the Amazon products that still need a category (process.amazon_split)
        self.unmatched_expenses = None  # the expenses claimed without a charge (process.business_expenses)

    @property
    def accounts(self):
        """returns the list of all accounts"""
        return self.transactions.Account.unique()

    @property
    def assets(self) -> dict:
        """returns a series of asset and their first transaction date"""
        return self.transactions.groupby("Asset").Date.min().to_dict()

    def to_disk(self, path: str) -> None:
        """saves the transactions to disk (atomically: a reader never sees a half-written file)"""
        write_csv_atomic(self.transactions, path, index=False)

    def load_pregenerated_data(self, path) -> None:
        """loads the pregenerated data from disk"""
        self.transactions = pd.read_csv(path, parse_dates=["Date"])

    def _load_config(self, config=None):
        if config is None:
            self.config = configparser.ConfigParser()
            if len(self.config.read(config_helper.config_source())) != 1:
                raise OSError(f"no config found in {config_helper.config_source()}")
        else:
            self.config = config

    def load_data_from_disk(self) -> None:
        """loads the account data from disk. the location needs to be specified in the config file"""
        df_raw = self._load_raw_data_from_disk()
        # Processing takes exactly the standard columns: the Plaid-only ones (TransactionId, PostedDate...) aren't
        # part of the dataset yet.
        df_raw = df_raw.drop(columns=merge_plaid.PLAID_ONLY_COLUMNS, errors="ignore")
        df_raw = DataManager._sorted(df_raw, DataManager.RAW_SORT_KEYS, DataManager.RAW_DESCENDING)
        self.transactions: pd.DataFrame = self._enrich_raw_data(df_raw)[DataManager.COLUMNS].rename(
            {"Currency": "Asset", "Amount": "Quantity"}, axis=1
        )
        self.transactions["Date"] = normalize_date_column(self.transactions["Date"])
        self.transactions = DataManager._sorted(self.transactions, DataManager.SORT_KEYS)
        self._check_amortized_payments()

    def _check_amortized_payments(self) -> None:
        """logs a warning for each "Amortized" script entry whose real payment isn't cancelled by it. Only the files
        the loader accepted are read (an interactive load skips the ones that fail), and as this is only a check, a
        failure here is logged instead of losing the data just loaded."""
        if not self.include_json or "IO" not in self.config:
            return
        folder = config_helper.get_path(self.config["IO"], "folder_lake")
        source_files = self.transactions["SourceFile"].dropna().unique()
        paths = sorted(os.path.join(folder, name) for name in source_files if name.lower().endswith(".json"))
        try:
            problems = script_transform.check_payments(paths, self.transactions)
        except Exception as exc:  # noqa: BLE001 -- e.g. a file replaced since it was loaded
            log.warning("Amortized entries not checked: %s", type(exc).__name__)
            return
        for problem in problems:
            log.warning("Amortized entry %s", problem)

    @staticmethod
    def _sorted(df: pd.DataFrame, sort_keys, descending=()) -> pd.DataFrame:
        """the rows in a fixed order that doesn't depend on the order they were loaded in: by `sort_keys` (those in
        `descending` newest / largest first), then by every other column"""
        keys = [c for c in sort_keys if c in df.columns]
        keys += [c for c in df.columns if c not in keys]

        def as_sortable(col: pd.Series) -> pd.Series:
            # dates and numbers sort by value; the other columns as text, so mixed types (str / NaN / numbers) compare
            if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_numeric_dtype(col):
                return col
            return col.fillna("").astype(str)

        ascending = [c not in descending for c in keys]
        return df.sort_values(keys, ascending=ascending, key=as_sortable, kind="mergesort").reset_index(drop=True)

    def _load_raw_data_from_disk(self) -> pd.DataFrame:
        """returns the transaction data from file: the statements, plus the Plaid source when the config has a
        [Plaid] section (only what came after each account's last statement row, see merge_plaid)"""
        mt = master_transform.Loader(self.config, strict=not self.interactive)  # unattended: a failed file stops it
        statements = mt.load_all(self.include_xls, self.include_json)
        if "Plaid" not in self.config:
            return statements
        plaid = merge_plaid.load_all(self.config["Plaid"])
        return merge_plaid.merge(statements, plaid)

    def _enrich_raw_data(self, df_raw) -> pd.DataFrame:
        """return the transaction data enriched with the mapping"""
        pr = process.Process(self.config, interactive=self.interactive)
        df = pr.process(
            df_raw,
            ignore_overrides=self.ignore_overrides,
            remove_offsetting=self.remove_offsetting,
        )
        self.unmapped_items = pr.unmapped_items
        self.unmatched_expenses = pr.unmatched_expenses
        if not self.interactive:
            self.unmapped = pr.log_unmapped(df)
        return df

    @property
    def map_account_type(self):
        """returns a mapping between Account and AccountType"""
        return (
            self.transactions[["Account", "AccountType"]]
            .drop_duplicates()
            .sort_values("Account")
            .set_index("Account")
            .AccountType.fillna(" ")
        )

    @property
    def map_type(self):
        """returns a mapping between Type and FullType"""
        return {
            **self.transactions[["Type", "FullType"]].drop_duplicates().sort_values("Type").set_index("Type").FullType.fillna(" "),
            **{" ": " "},
        }

    @property
    def map_type_to_fullmastertype(self):
        """returns a mapping between Type and FullMasterType"""
        types = self.transactions[["Type", "FullMasterType"]].drop_duplicates().sort_values("Type").set_index("Type")
        return {**types.FullMasterType.fillna(" "), **{" ": " "}}

    @property
    def map_subtype(self):
        """returns a mapping between SubType and FullSubType"""
        return {
            **self.transactions[["SubType", "FullSubType"]]
            .drop_duplicates()
            .sort_values("SubType")
            .set_index("SubType")
            .FullSubType.fillna(" "),
            **{" ": " "},
        }

    @property
    def map_mastertype(self):
        """returns a mapping between MasterType and FullMasterType"""
        return (
            self.transactions[["MasterType", "FullMasterType"]]
            .drop_duplicates()
            .sort_values("MasterType")
            .set_index("MasterType")
            .FullMasterType.fillna(" ")
        )
