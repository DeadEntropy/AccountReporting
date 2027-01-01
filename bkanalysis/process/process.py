# coding=utf8
import ast
import configparser
import logging
import os
import re

import numpy as np
import pandas as pd
from bkanalysis.config import config_helper as ch
from bkanalysis.file_io import write_csv_atomic
from bkanalysis.process import amazon_split, business_expenses
from bkanalysis.process.iat_identification import IatIdentification

from bkanalysis.process.process_helper import (
    get_missing_map,
    get_missing_type,
    get_year_to_date,
    learn_key_mapping,
    memo_key,
)

MEMO_MAPPED = "Memo Mapped"
MEMO_SIMPLE = "Memo Simple"

# Memos the mappings deliberately leave empty: no prompt, no fallback.
_BLANK_MEMOS = ("", "000001")

log = logging.getLogger(__name__)


class Process:
    """Maps each transaction's memo to MemoMapped, Type and SubType using the mapping CSVs.

    MemoMapped: the memo's MemoMapping row if it has one, else the mapping shared by every memo with the same stable key
    (`process_helper.memo_key`: the memo without its per-transaction references), learned from the MemoMapping rows in
    memory and never saved.

    Two modes:
    - interactive (default): an unknown memo or type is asked at the keyboard, the answer is added to the mappings,
      and the mapping CSVs are saved when the object is destroyed. A missing mapping file is created empty.
    - non-interactive (`interactive=False`, for unattended builds): never asks and never writes a mapping file. An
      unknown memo maps to its cleaned memo (MemoSimple), an unknown type is left empty; both are listed in
      `unmapped_report()`. A missing mapping file raises.
    """

    _use_old = False

    @staticmethod
    def __initialise_map(config, path, root="folder_root", default_columns=None, create_missing=True):
        file_path = ch.get_path(config, path, root)
        try:
            return pd.read_csv(file_path)
        except FileNotFoundError:
            if not create_missing:
                raise
            print(f"Could not find mapping file in: {file_path}.")
            try:
                write_csv_atomic(pd.DataFrame(columns=default_columns), file_path, index=False)
            except Exception as e:
                raise Exception(f"Couldnt access {os.path.abspath(ch.get_path(config, path))}") from e
            return pd.DataFrame(columns=default_columns)

    @staticmethod
    def __save_to_csv(config, df, key, root="folder_root"):
        write_csv_atomic(df, ch.get_path(config, key, root), index=False)

    def __init__(self, config=None, interactive=True):
        self.interactive = interactive
        self._mappings_loaded = False
        self._answered = False  # a mapping question was answered: there is something to save
        # non-interactive mode: memos with no MemoMapping row, and mapped memos with no type
        self.unmapped_memos = set()
        self.untyped_memos = set()
        self.unmapped_items = None  # Amazon products without a category (see amazon_split), after `extend`
        self.unmatched_expenses = None  # claims without a charge (see business_expenses), after `extend`

        if config is None:
            self.config = configparser.ConfigParser()
            if len(self.config.read(ch.config_source())) != 1:
                raise OSError(f"no config found in {ch.config_source()}")
        else:
            self.config = config

        self.map_simple = Process.__initialise_map(
            self.config["Mapping"],
            "path_map",
            default_columns=[MEMO_SIMPLE, MEMO_MAPPED],
            create_missing=self.interactive,
        )
        self.map_main = Process.__initialise_map(
            self.config["Mapping"],
            "path_map_type",
            default_columns=[MEMO_MAPPED, "Type", "SubType"],
            create_missing=self.interactive,
        )
        self.map_full_type = Process.__initialise_map(
            self.config["Mapping"],
            "path_map_full_type",
            default_columns=["Type", "FullType", "MasterType"],
            create_missing=self.interactive,
        )
        self.map_full_subtype = Process.__initialise_map(
            self.config["Mapping"],
            "path_map_full_subtype",
            default_columns=["SubType", "FullSubType"],
            create_missing=self.interactive,
        )
        self.map_master = Process.__initialise_map(
            self.config["Mapping"],
            "path_map_full_master_type",
            default_columns=["MasterType", "FullMasterType"],
            create_missing=self.interactive,
        )
        self.mapping_override_df = Process.__initialise_map(
            self.config["Mapping"],
            "path_override",
            default_columns=[
                "Date",
                "Account",
                "MemoMapped",
                "OverridesType",
                "OverrideSubType",
            ],
            create_missing=self.interactive,
        )
        self._mappings_loaded = True

    def __del__(self):
        # Only an interactive run saves what was learned at the keyboard; an unattended run never writes a mapping.
        # Nothing to save either if the constructor failed before every mapping was loaded.
        # Nor if no question was answered: the files may have been replaced since they were read.
        if not (self.interactive and self._mappings_loaded and self._answered):
            return
        self.__save_to_csv(self.config["Mapping"], self.map_simple, "path_map")
        self.__save_to_csv(self.config["Mapping"], self.map_main, "path_map_type")
        self.__save_to_csv(self.config["Mapping"], self.map_full_type, "path_map_full_type")
        self.__save_to_csv(self.config["Mapping"], self.map_full_subtype, "path_map_full_subtype")
        self.__save_to_csv(self.config["Mapping"], self.map_master, "path_map_full_master_type")

    def map_memo(self, memo_series):
        self.map_simple[MEMO_MAPPED] = self.map_simple[MEMO_MAPPED].str.strip().str.upper()
        self.map_simple[MEMO_SIMPLE] = self.map_simple[MEMO_SIMPLE].str.strip().str.upper()

        mapping = pd.Series(self.map_simple[MEMO_MAPPED].values, index=self.map_simple[MEMO_SIMPLE]).to_dict()
        # Second lookup, by stable key (memo_key): learned from the rows themselves (before duplicate memos collapse
        # into the dict above, so that two rows that disagree make the key ambiguous), in memory, never saved.
        by_key, ambiguous_keys = learn_key_mapping(zip(self.map_simple[MEMO_SIMPLE], self.map_simple[MEMO_MAPPED]))

        def lookup(memo):
            if memo in mapping:
                return mapping[memo]
            if memo in self.unmapped_memos:  # skipped earlier in this run: a later answer for its key must not rename it
                return self._mapping_unattended(memo, mapping)
            key = memo_key(memo)
            if key in by_key:
                return by_key[key]
            if not self.interactive:
                return self._mapping_unattended(memo, mapping)
            value = get_missing_map(memo, mapping)
            if value == "":  # skipped: as in an unattended run
                return self._mapping_unattended(memo, mapping)
            self._answered = True
            if key and key not in ambiguous_keys:
                by_key[key] = value.strip().upper()  # the answer covers the same key later in this run
            return value

        memo_series_upper = memo_series.str.upper()
        memo_mapped = memo_series_upper.map(lookup)

        self.map_simple = pd.DataFrame(mapping.items(), columns=[MEMO_SIMPLE, MEMO_MAPPED])
        return memo_mapped

    def _mapping_unattended(self, memo, mapping):
        """an unknown memo maps to itself (the cleaned memo) and is recorded; the mapping is left unchanged"""
        if memo in mapping:
            return mapping[memo]
        if not isinstance(memo, str) or memo.strip() in _BLANK_MEMOS:
            return ""
        self.unmapped_memos.add(memo.strip())
        return memo.strip()

    @staticmethod
    def get_full_type(type_key, type_mapping):
        if type_key in type_mapping.keys():
            return type_mapping[type_key].strip()
        else:
            return ""

    @staticmethod
    def get_master_type(type_key, master_type_mapping, full_master_type_mapping):
        if type_key in master_type_mapping:
            try:
                master_type = master_type_mapping[type_key].strip()
                if master_type_mapping[type_key] in full_master_type_mapping.keys():
                    return (
                        master_type,
                        full_master_type_mapping[master_type_mapping[type_key]].strip(),
                    )
                else:
                    return master_type, "N/A"
            except AttributeError as e:
                raise AttributeError(f"failed on: {type} {master_type_mapping[type]}", e) from e
        else:
            return "N/A", "N/A"

    def map_type(self, memo_series):
        self.map_main[MEMO_MAPPED] = self.map_main[MEMO_MAPPED].fillna("").str.strip().str.upper()
        self.map_main["Type"] = self.map_main["Type"].fillna("").str.strip().str.upper()
        self.map_main["SubType"] = self.map_main["SubType"].fillna("").str.strip().str.upper()

        self.map_full_type["MasterType"] = self.map_full_type["MasterType"].fillna("").str.strip()

        mapping_a = pd.Series(self.map_main["Type"].values, index=self.map_main[MEMO_MAPPED]).to_dict()
        mapping_b = pd.Series(self.map_main["SubType"].values, index=self.map_main[MEMO_MAPPED]).to_dict()
        type_mapping = pd.Series(self.map_full_type["FullType"].values, index=self.map_full_type["Type"]).to_dict()
        master_type_mapping = pd.Series(self.map_full_type["MasterType"].values, index=self.map_full_type["Type"]).to_dict()
        subtype_mapping = pd.Series(
            self.map_full_subtype["FullSubType"].values,
            index=self.map_full_subtype["SubType"],
        ).to_dict()
        full_master_type_mapping = pd.Series(
            self.map_master["FullMasterType"].values,
            index=self.map_master["MasterType"],
        ).to_dict()

        type = []
        full_type = []
        subtype = []
        full_subtype = []
        master_type = []
        full_master_type = []
        for memo in memo_series.str.upper():
            if memo == "":
                type.append("")
                subtype.append("")
                full_type.append("")
                full_subtype.append("")
                master_type.append("")
                full_master_type.append("")
            elif memo in mapping_a.keys():
                try:
                    type.append(mapping_a[memo].strip())
                    subtype.append(mapping_b[memo].strip())

                    full_type.append(self.get_full_type(mapping_a[memo], type_mapping))
                    full_subtype.append(self.get_full_type(mapping_b[memo], subtype_mapping))
                except AttributeError as e:
                    raise AttributeError(f"failed on: {memo} {mapping_a[memo]} {mapping_b[memo]}", e) from e

                m, full_m = self.get_master_type(mapping_a[memo], master_type_mapping, full_master_type_mapping)
                master_type.append(m)
                full_master_type.append(full_m)
            else:
                t, st = "", ""
                skipped = memo in self.unmapped_memos or memo in self.untyped_memos
                if self.interactive and not skipped:
                    t, st = get_missing_type(memo, mapping_a, mapping_b)
                if t or st:
                    self._answered = True
                    new_row = pd.DataFrame([[memo, t, st]], columns=[MEMO_MAPPED, "Type", "SubType"])
                    self.map_main = pd.concat([self.map_main, new_row], ignore_index=True)
                else:
                    # left empty and reported; never added to the mapping
                    if isinstance(memo, str):
                        self.untyped_memos.add(memo)
                type.append(t)
                subtype.append(st)

                full_type.append(self.get_full_type(t, type_mapping))
                full_subtype.append(self.get_full_type(st, subtype_mapping))
                m, full_m = self.get_master_type(t, master_type_mapping, full_master_type_mapping)
                master_type.append(m)
                full_master_type.append(full_m)

        return type, full_type, subtype, full_subtype, master_type, full_master_type

    def apply_overrides(self, df):
        self.mapping_override_df["Date"] = self.mapping_override_df["Date"].apply(lambda x: x.strftime("%d-%b-%Y"))
        self.mapping_override_df["MemoMapped"] = self.mapping_override_df["MemoMapped"].fillna("").str.strip().str.upper()
        self.mapping_override_df["Account"] = self.mapping_override_df["Account"].fillna("").str.strip().str.upper()
        self.mapping_override_df["OverridesType"] = self.mapping_override_df["OverridesType"].fillna("").str.strip().str.upper()
        self.mapping_override_df["OverrideSubType"] = self.mapping_override_df["OverrideSubType"].fillna("").str.strip().str.upper()

        overrides_dict = {
            (row["Date"], row["Account"], row["MemoMapped"]): (
                row["OverridesType"],
                row["OverrideSubType"],
            )
            for _, row in self.mapping_override_df.iterrows()
        }

        type_mapping = pd.Series(self.map_full_type["FullType"].values, index=self.map_full_type["Type"]).to_dict()
        subtype_mapping = pd.Series(
            self.map_full_subtype["FullSubType"].values,
            index=self.map_full_subtype["SubType"],
        ).to_dict()
        master_type_mapping = pd.Series(self.map_full_type["MasterType"].values, index=self.map_full_type["Type"]).to_dict()
        full_master_type_mapping = pd.Series(
            self.map_master["FullMasterType"].values,
            index=self.map_master["MasterType"],
        ).to_dict()

        def apply_override(row):
            key = (
                row["Date"].strftime("%d-%b-%Y"),
                row["Account"].strip(),
                row["MemoMapped"].strip(),
            )
            if key in overrides_dict:
                overrides = overrides_dict[key]
                if overrides[0]:
                    row["Type"] = overrides[0]
                    row["FullType"] = self.get_full_type(overrides[0], type_mapping)
                    row["MasterType"], row["FullMasterType"] = self.get_master_type(
                        overrides[0], master_type_mapping, full_master_type_mapping
                    )
                if overrides[1]:
                    row["SubType"] = overrides[1]
                    row["FullSubType"] = self.get_full_type(overrides[1], subtype_mapping)
            return row

        df = df.apply(apply_override, axis=1)
        return df

    def remove_offsetting(self, df, iat_value_col=None, map_iat_fx=True, adjust_dates=False):
        iat = IatIdentification(self.config)
        df_out = iat.map_iat(df, iat_value_col, adjust_dates=adjust_dates) if iat_value_col is not None else df
        df_out = iat.map_iat_fx(df_out) if map_iat_fx else df_out

        return df_out

    @staticmethod
    def _clean_withdrawal_memo(s: str) -> str:
        """Chase books each cash withdrawal as "WITHDRAWAL MM/DD", so every one is a new memo
        string and would otherwise need its own MemoMapping row. Normalise to ATM, which already
        maps through to FullType ATM / FullMasterType Recreation.

        Anchored on purpose: "Withdrawal" and "WITHDRAWAL: FEDERAL FUNDS ..." are genuine
        intra-account transfers with a facing account, and must keep mapping to IAT."""
        if isinstance(s, str):
            if re.fullmatch(r"WITHDRAWAL \d{2}/\d{2}", s.strip().upper()):
                return "ATM"
        return s

    @staticmethod
    def __clean_memo(s):
        if isinstance(s, str):
            cleaned = re.sub(" +", " ", s.split(" ON ")[0]).replace("*", "").replace(",", "").strip()
            return Process._clean_withdrawal_memo(cleaned)
        return s

    def extend(self, df, ignore_overrides=True):
        expected_columns = [n.strip() for n in ast.literal_eval(self.config["Mapping"]["expected_columns"])]
        assert set(df.columns) == set(
            expected_columns
        ), f"Columns do not match expectation. Expected: [{expected_columns}] but received: [{list(df.columns)}]"

        new_columns = [n.strip() for n in ast.literal_eval(self.config["Mapping"]["new_columns"])]
        df_out = pd.DataFrame(columns=list(new_columns))

        df_out.Date = df.Date
        df_out.Account = df.Account.str.strip()
        df_out.AccountType = df.AccountType.str.strip()
        df_out.Amount = df.Amount
        df_out.Subcategory = df.Subcategory.str.strip()
        df_out.Memo = df.Memo.str.strip()
        df_out.Currency = df.Currency
        df_out.SourceFile = df.SourceFile

        df_out.MemoSimple = [self.__clean_memo(s) for s in df.Memo]

        memo_mapped = self.map_memo(df_out.MemoSimple)
        df_out.MemoMapped = memo_mapped
        claimed, self.unmatched_expenses = business_expenses.find_claimed(df_out, self.config)
        df_out, self.unmapped_items = amazon_split.add_rows(df_out, self.config, skip=claimed)

        df_out = self.extend_types(df_out, False, ignore_overrides)
        # the rows of the split come after the others, so the positions found before it still hold
        return self._set_claimed_type(df_out, np.flatnonzero(claimed))

    def _set_claimed_type(self, df, positions):
        """gives the rows at `positions` the type of the business expenses, whatever their memo's"""
        if not len(positions):
            return df
        section = self.config[business_expenses.SECTION]
        type_, subtype = section["type"].strip(), section["subtype"].strip()
        full_types = dict(zip(self.map_full_type["Type"], self.map_full_type["FullType"]))
        full_subtypes = dict(zip(self.map_full_subtype["SubType"], self.map_full_subtype["FullSubType"]))
        masters = dict(zip(self.map_full_type["Type"], self.map_full_type["MasterType"]))
        full_masters = dict(zip(self.map_master["MasterType"], self.map_master["FullMasterType"]))
        if type_ not in full_types or subtype not in full_subtypes or masters[type_] not in full_masters:
            log.warning("Business expenses keep their category: their type, subtype or master type isn't in the mapping files")
            return df
        master = masters[type_]
        values = {"Type": type_, "FullType": full_types[type_], "SubType": subtype,
                  "FullSubType": full_subtypes[subtype], "MasterType": master, "FullMasterType": full_masters[master]}
        for column, value in values.items():
            df.iloc[positions, df.columns.get_loc(column)] = value
        return df

    def extend_types(self, df_out, only_full=True, ignore_overrides=True):
        df_out["YearToDate"] = df_out["Date"].apply(get_year_to_date)

        type_, full_type, subtype, full_subtype, master_type, full_master_type = self.map_type(df_out["MemoMapped"])

        if not only_full:
            df_out["Type"] = type_
        df_out["FullType"] = full_type
        if not only_full:
            df_out["SubType"] = subtype
        df_out["FullSubType"] = full_subtype

        if not ignore_overrides:
            df_out = self.apply_overrides(df_out)

        if not only_full:
            df_out["MasterType"] = master_type
        df_out["FullMasterType"] = full_master_type

        df_out["FacingAccount"] = ""

        return df_out

    def process(self, df, ignore_overrides=True, remove_offsetting=False):
        df.Amount = df.Amount.astype(float)
        df_out = self.extend(df, ignore_overrides)
        if remove_offsetting:
            # The rows of the Amazon split aren't transfers: matched, they could move to another date than their charge.
            generated = df_out["SourceFile"] == amazon_split.SOURCE
            matched = self.remove_offsetting(df_out[~generated].copy(), iat_value_col="Amount", adjust_dates=True)
            df_out = pd.concat([matched, df_out[generated]]) if generated.any() else matched
        return df_out

    def unmapped_report(self, df):
        """non-interactive mode: one row per memo that still needs mapping, with how many transactions use it and
        their total per currency, most frequent first. `df` is the output of `process` / `extend`.

        Reason "memo": no MemoMapping row (MemoMapped fell back to the cleaned memo, and has no type either unless the
        cleaned memo happens to have one). Reason "type": the memo is mapped, its MemoMapped has no type."""
        columns = ["MemoSimple", "MemoMapped", "Reason", "Currency", "Count", "Amount"]
        if df is None or df.empty or not (self.unmapped_memos or self.untyped_memos):
            return pd.DataFrame(columns=columns)
        memo_simple = df["MemoSimple"].fillna("").astype(str).str.upper().str.strip()
        memo_mapped = df["MemoMapped"].fillna("").astype(str).str.upper()
        no_memo = memo_simple.isin(self.unmapped_memos)
        no_type = memo_mapped.isin(self.untyped_memos)
        rows = df[no_memo | no_type].assign(
            MemoSimple=memo_simple, MemoMapped=memo_mapped, Reason=no_memo.map({True: "memo", False: "type"})
        )
        if rows.empty:
            return pd.DataFrame(columns=columns)
        report = (
            rows.groupby(["MemoSimple", "MemoMapped", "Reason", "Currency"], dropna=False)
            .Amount.agg(Count="size", Amount="sum")
            .reset_index()
        )
        return report.sort_values(["Count", "MemoSimple"], ascending=[False, True], kind="mergesort").reset_index(drop=True)[
            columns
        ]

    def log_unmapped(self, df):
        """non-interactive mode: log one summary line (counts only: no memo text or amount reaches the log) and return
        the full list (see `unmapped_report`), for the caller to keep where it belongs"""
        report = self.unmapped_report(df)
        if not report.empty:
            log.warning(
                "%d transaction(s) on %d memo(s) need mapping (map them in an interactive run)",
                int(report.Count.sum()),
                report.MemoSimple.nunique(),
            )
        return report

    def save(self, df):
        df_copy = df.copy(True)
        df_copy.Date = df_copy.Date.apply(lambda x: x.strftime("%d-%b-%Y"))
        write_csv_atomic(df_copy, ch.resolve(self.config["IO"]["path_processed"]), index=False)

    def process_save(self):
        df_raw = pd.read_csv(ch.resolve(self.config["IO"]["path_aggregated"]), parse_dates=[0])
        print(f"Process {df_raw.shape[0]} line(s).")
        df = self.process(df_raw)
        self.save(df)
