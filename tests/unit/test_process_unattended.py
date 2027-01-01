"""Process in non-interactive mode (unattended builds) next to the interactive mode, on real mapping files in a
temporary folder: no prompt, no mapping write, unknown memos reported. Made-up data."""

import configparser
import logging

import pandas as pd
import pytest

from bkanalysis.managers.data_manager import DataManager
from bkanalysis.process import process as process_module
from bkanalysis.process.process import Process

MAPPING_FILES = {
    "MemoMapping.csv": "Memo Simple,Memo Mapped\nCOFFEE SHOP 12,COFFEE\nTESCO STORES,TESCO\nNEW SHOP,NEW SHOP\n",
    "TypeMapping.csv": "Memo Mapped,Type,SubType\nCOFFEE,FOOD,CAFE\nTESCO,FOOD,GROCERY\n",
    "FullTypeMapping.csv": "Type,FullType,MasterType\nFOOD,Food,SPEND\n",
    "FullSubTypeMapping.csv": "SubType,FullSubType\nCAFE,Cafe\nGROCERY,Grocery\n",
    "FullMasterTypeMapping.csv": "MasterType,FullMasterType\nSPEND,Spending\n",
    "TypeOverrides.csv": "Date,Account,MemoMapped,OverridesType,OverrideSubType\n",
}

EXPECTED_COLUMNS = "['Date', 'Account', 'Amount', 'Subcategory', 'Memo', 'Currency', 'AccountType', 'SourceFile']"
NEW_COLUMNS = (
    "['Date', 'Account', 'Amount', 'Subcategory', 'Memo', 'Currency', 'MemoSimple', 'MemoMapped', 'Type', "
    "'FullType', 'SubType', 'FullSubType', 'MasterType', 'FullMasterType', 'AccountType', 'FacingAccount', "
    "'SourceFile', 'YearToDate']"
)


@pytest.fixture(autouse=True)
def _no_data_root(monkeypatch):
    monkeypatch.delenv("BK_DATA_ROOT", raising=False)


@pytest.fixture
def mapping_dir(tmp_path):
    folder = tmp_path / "Mapping"
    folder.mkdir()
    for name, content in MAPPING_FILES.items():
        (folder / name).write_text(content)
    return folder


@pytest.fixture
def config(mapping_dir):
    cfg = configparser.ConfigParser()
    cfg["Mapping"] = {
        "folder_root": str(mapping_dir),
        "path_map": "MemoMapping.csv",
        "path_map_type": "TypeMapping.csv",
        "path_map_full_type": "FullTypeMapping.csv",
        "path_map_full_subtype": "FullSubTypeMapping.csv",
        "path_map_full_master_type": "FullMasterTypeMapping.csv",
        "path_override": "TypeOverrides.csv",
        "expected_columns": EXPECTED_COLUMNS,
        "new_columns": NEW_COLUMNS,
    }
    return cfg


@pytest.fixture
def no_keyboard(monkeypatch):
    """any prompt fails the test"""

    def refuse(*_args, **_kwargs):
        raise AssertionError("input() called in non-interactive mode")

    monkeypatch.setattr("builtins.input", refuse)


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def transactions(memos, amounts=None):
    amounts = amounts or [-10.0] * len(memos)
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-11-01"] * len(memos)),
            "Account": ["Card"] * len(memos),
            "Amount": amounts,
            "Subcategory": [""] * len(memos),
            "Memo": memos,
            "Currency": ["USD"] * len(memos),
            "AccountType": ["credit"] * len(memos),
            "SourceFile": ["card.csv"] * len(memos),
        }
    )


def run_unattended(config):
    pr = Process(config, interactive=False)
    df = pr.process(transactions(["Coffee Shop 12", "NEW SHOP", "Bath & Body Works", "Bath & Body Works", ""],
                                 [-4.0, -20.0, -15.0, -5.0, -1.0]))
    return pr, df


class TestUnattended:
    def test_known_memos_map_as_usual(self, config, no_keyboard):
        _, df = run_unattended(config)
        coffee = df.iloc[0]
        assert (coffee.MemoMapped, coffee.Type, coffee.SubType) == ("COFFEE", "FOOD", "CAFE")
        assert (coffee.FullType, coffee.FullSubType, coffee.FullMasterType) == ("Food", "Cafe", "Spending")

    def test_unknown_memo_falls_back_to_cleaned_memo_with_empty_type(self, config, no_keyboard):
        _, df = run_unattended(config)
        bath = df.iloc[2]
        assert bath.MemoSimple == "Bath & Body Works"  # MemoSimple keeps the case, MemoMapped is upper case
        assert bath.MemoMapped == "BATH & BODY WORKS"
        assert (bath.Type, bath.SubType, bath.FullType, bath.FullSubType) == ("", "", "", "")
        assert (bath.MasterType, bath.FullMasterType) == ("N/A", "N/A")

    def test_blank_memo_stays_blank_and_is_not_reported(self, config, no_keyboard):
        pr, df = run_unattended(config)
        assert df.iloc[4].MemoMapped == ""
        assert "" not in pr.unmapped_memos and "" not in pr.untyped_memos

    def test_never_writes_a_mapping_file(self, config, mapping_dir, no_keyboard):
        before = snapshot(mapping_dir)
        pr, _ = run_unattended(config)
        pr.__del__()
        del pr
        assert snapshot(mapping_dir) == before

    def test_mappings_in_memory_are_not_extended(self, config, no_keyboard):
        pr, _ = run_unattended(config)
        assert "BATH & BODY WORKS" not in set(pr.map_simple["Memo Simple"])
        assert "BATH & BODY WORKS" not in set(pr.map_main["Memo Mapped"])

    def test_missing_mapping_file_raises_and_creates_nothing(self, config, mapping_dir, no_keyboard):
        (mapping_dir / "TypeMapping.csv").unlink()
        with pytest.raises(FileNotFoundError):
            Process(config, interactive=False)
        assert not (mapping_dir / "TypeMapping.csv").exists()

    def test_report_lists_memos_to_map(self, config, no_keyboard):
        pr, df = run_unattended(config)
        report = pr.unmapped_report(df)
        assert list(report.columns) == ["MemoSimple", "MemoMapped", "Reason", "Currency", "Count", "Amount"]
        rows = {r.MemoSimple: r for r in report.itertuples(index=False)}
        assert set(rows) == {"BATH & BODY WORKS", "NEW SHOP"}
        bath = rows["BATH & BODY WORKS"]
        assert (bath.Reason, bath.Count, bath.Amount, bath.Currency) == ("memo", 2, -20.0, "USD")
        # mapped memo, but its MemoMapped has no type
        assert (rows["NEW SHOP"].Reason, rows["NEW SHOP"].Count) == ("type", 1)
        assert report.iloc[0].MemoSimple == "BATH & BODY WORKS"  # most frequent first

    def test_report_empty_when_everything_maps(self, config, no_keyboard):
        pr = Process(config, interactive=False)
        df = pr.process(transactions(["Coffee Shop 12", "TESCO STORES"]))
        assert pr.unmapped_report(df).empty

    def test_log_unmapped_logs_counts_only(self, config, no_keyboard, caplog):
        pr, df = run_unattended(config)
        with caplog.at_level(logging.WARNING, logger=process_module.__name__):
            report = pr.log_unmapped(df)
        assert "3 transaction(s) on 2 memo(s) need mapping" in caplog.text
        assert "BATH" not in caplog.text and "-20" not in caplog.text  # no memo text or amount in the log
        assert set(report.MemoSimple) == {"BATH & BODY WORKS", "NEW SHOP"}  # the list goes back to the caller

    def test_log_unmapped_silent_when_everything_maps(self, config, no_keyboard, caplog):
        pr = Process(config, interactive=False)
        df = pr.process(transactions(["Coffee Shop 12"]))
        with caplog.at_level(logging.WARNING, logger=process_module.__name__):
            assert pr.log_unmapped(df).empty
        assert caplog.text == ""


class TestInteractiveUnchanged:
    def test_prompts_and_saves_the_answers(self, config, mapping_dir, monkeypatch):
        answers = iter(["BATH AND BODY", "SHOPPING BEAUTY"])
        monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(answers))
        pr = Process(config)
        df = pr.process(transactions(["Bath & Body Works"]))
        assert (df.iloc[0].MemoMapped, df.iloc[0].Type, df.iloc[0].SubType) == ("BATH AND BODY", "SHOPPING", "BEAUTY")
        pr.__del__()
        memo_map = pd.read_csv(mapping_dir / "MemoMapping.csv")
        type_map = pd.read_csv(mapping_dir / "TypeMapping.csv")
        assert "BATH & BODY WORKS" in set(memo_map["Memo Simple"])
        assert ("BATH AND BODY", "SHOPPING", "BEAUTY") in set(type_map.itertuples(index=False, name=None))

    def test_an_empty_name_skips_the_memo_and_saves_nothing(self, config, mapping_dir, monkeypatch):
        """Esc in VS Code answers with an empty text. Asked once per run, also for its type, and again in the next run."""
        prompts = []
        monkeypatch.setattr("builtins.input", lambda text="": prompts.append(text) or "")
        before = {name: pd.read_csv(mapping_dir / name) for name in ("MemoMapping.csv", "TypeMapping.csv")}
        for _ in range(2):
            prompts.clear()
            pr = Process(config)
            df = pr.process(transactions(["Mystery Shop", "Mystery Shop", "Coffee Shop 12"]))
            assert len(prompts) == 1
            assert list(df.MemoMapped) == ["MYSTERY SHOP", "MYSTERY SHOP", "COFFEE"]
            assert list(df.Type) == ["", "", "FOOD"]
            pr.__del__()
            for name, rows in before.items():
                pd.testing.assert_frame_equal(pd.read_csv(mapping_dir / name), rows)

    def test_a_skipped_memo_keeps_its_name_when_its_key_is_learned_later(self, config, monkeypatch):
        answers = iter(["", "TESCO"])  # CORNER 1 skipped, CORNER 2 named
        monkeypatch.setattr("builtins.input", lambda *_a: next(answers))
        df = Process(config).process(transactions(["Corner 1", "Corner 2", "Corner 1", "Corner 3"]))
        assert list(df.MemoMapped) == ["CORNER 1", "TESCO", "CORNER 1", "TESCO"]

    def test_a_skipped_memo_keeps_the_type_of_its_own_name(self, config, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *_a: "")
        df = Process(config).process(transactions(["Tesco"]))
        assert (df.iloc[0].MemoMapped, df.iloc[0].Type, df.iloc[0].SubType) == ("TESCO", "FOOD", "GROCERY")

    def test_without_an_answer_the_files_are_not_rewritten(self, config, mapping_dir, monkeypatch):
        """They may have been replaced while the notebook was open."""
        monkeypatch.setattr("builtins.input", lambda *_a: "")
        pr = Process(config)
        pr.process(transactions(["Mystery Shop"]))
        newer = MAPPING_FILES["MemoMapping.csv"] + "MYSTERY SHOP,TESCO\n"
        (mapping_dir / "MemoMapping.csv").write_text(newer)
        pr.__del__()
        assert (mapping_dir / "MemoMapping.csv").read_text() == newer

    def test_a_chosen_suggestion_with_only_a_subtype_is_saved(self, config, mapping_dir, monkeypatch):
        with open(mapping_dir / "TypeMapping.csv", "a") as f:
            f.write("CORNER SHOP,,GROCERY\n")
        answers = iter(["CORNER SHOPS", "n", "1"])  # the name, not the similar one, then the first suggested type
        monkeypatch.setattr("builtins.input", lambda *_a: next(answers))
        with open(mapping_dir / "MemoMapping.csv", "a") as f:
            f.write("CORNER SHOP,CORNER SHOP\n")
        pr = Process(config)
        df = pr.process(transactions(["Grocer round the bend"]))
        assert (df.iloc[0].MemoMapped, df.iloc[0].Type, df.iloc[0].SubType) == ("CORNER SHOPS", "", "GROCERY")
        pr.__del__()
        saved = pd.read_csv(mapping_dir / "TypeMapping.csv").fillna("")
        assert ("CORNER SHOPS", "", "GROCERY") in set(saved.itertuples(index=False, name=None))

    def test_an_empty_type_keeps_the_name_and_saves_no_type(self, config, mapping_dir, monkeypatch):
        answers = iter(["BATH AND BODY", " "])  # one question each, for two payments
        monkeypatch.setattr("builtins.input", lambda *_a: next(answers))
        pr = Process(config)
        df = pr.process(transactions(["Bath & Body Works", "Bath & Body Works"]))
        assert list(df.MemoMapped) == ["BATH AND BODY"] * 2 and list(df.Type) == ["", ""]
        pr.__del__()
        assert "BATH AND BODY" in set(pd.read_csv(mapping_dir / "MemoMapping.csv")["Memo Mapped"])
        assert "BATH AND BODY" not in set(pd.read_csv(mapping_dir / "TypeMapping.csv")["Memo Mapped"])

    def test_missing_mapping_file_is_created(self, config, mapping_dir):
        (mapping_dir / "TypeOverrides.csv").unlink()
        Process(config)
        assert (mapping_dir / "TypeOverrides.csv").exists()

    def test_unreadable_mapping_file_raises_instead_of_being_emptied(self, config, mapping_dir):
        bad = mapping_dir / "MemoMapping.csv"
        bad.unlink()
        bad.mkdir()  # a folder where the file should be: read fails with something other than "not found"
        with pytest.raises(Exception):
            Process(config)
        assert bad.is_dir()

    def test_failed_constructor_saves_nothing(self, config, mapping_dir):
        # the last mapping can't be read: the object is half built, and destroying it must not save the others
        (mapping_dir / "TypeOverrides.csv").unlink()
        (mapping_dir / "TypeOverrides.csv").mkdir()
        before = snapshot(mapping_dir)
        pr = object.__new__(Process)
        with pytest.raises(Exception):
            pr.__init__(config)
        pr.__del__()
        assert snapshot(mapping_dir) == before


class TestDataManagerOrder:
    def test_sorted_is_independent_of_input_order(self):
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2026-11-02", "2026-11-01", "2026-11-01", "2026-11-01"]),
                "Account": ["B", "A", "A", "A"],
                "Asset": ["USD"] * 4,
                "Quantity": [1.0, 5.0, 5.0, 2.0],
                "Memo": ["x", "pension b", "pension a", "y"],
                "SourceFile": ["f"] * 4,
                "Type": ["", None, "T", ""],
            }
        )
        first = DataManager._sorted(df, DataManager.SORT_KEYS)
        second = DataManager._sorted(df.iloc[::-1], DataManager.SORT_KEYS)
        pd.testing.assert_frame_equal(first, second)
        assert list(first.Memo) == ["y", "pension a", "pension b", "x"]

    def test_interactive_flag_reaches_process(self, config, monkeypatch):
        seen = {}

        class FakeProcess:
            unmapped_items = unmatched_expenses = None

            def __init__(self, cfg, interactive=True):
                seen["interactive"] = interactive

            def process(self, df, **_kwargs):
                return df

            def log_unmapped(self, df):
                seen["logged"] = True

        monkeypatch.setattr(process_module, "Process", FakeProcess)
        dm = DataManager(config, interactive=False)
        dm._enrich_raw_data(pd.DataFrame())
        assert seen == {"interactive": False, "logged": True}

        seen.clear()
        DataManager(config)._enrich_raw_data(pd.DataFrame())
        assert seen == {"interactive": True}

    def test_transfer_matching_is_independent_of_load_order(self, config, mapping_dir, no_keyboard, monkeypatch):
        """one credit can offset either of two identical-amount debits: the build must pick the same one whatever
        order the files finished loading in (map_iat takes the first eligible row)"""
        with open(mapping_dir / "MemoMapping.csv", "a") as f:
            f.write("TRANSFER ONE,SAVE\nTRANSFER TWO,SAVE\nTRANSFER IN,SAVE\n")
        with open(mapping_dir / "TypeMapping.csv", "a") as f:
            f.write("SAVE,SA,\n")
        with open(mapping_dir / "FullTypeMapping.csv", "a") as f:
            f.write("SA,Savings,SAV\n")
        raw = transactions(["TRANSFER ONE", "TRANSFER TWO", "TRANSFER IN"], [-100.0, -100.0, 100.0])
        raw["Account"] = ["Z", "Z", "A"]
        raw["SourceFile"] = ["z1.csv", "z2.csv", "a.csv"]

        def build(rows):
            dm = DataManager(config, interactive=False)
            monkeypatch.setattr(dm, "_load_raw_data_from_disk", lambda: rows.copy())
            dm.load_data_from_disk()
            return dm.transactions

        first = build(raw)
        second = build(raw.iloc[[1, 0, 2]].reset_index(drop=True))
        pd.testing.assert_frame_equal(first, second)
        assert sorted(first.FacingAccount.fillna("")) == ["", "A", "Z"]
