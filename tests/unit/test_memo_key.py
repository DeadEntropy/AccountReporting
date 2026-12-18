"""The memo's stable key and the second lookup by key, in both modes. Made-up data."""

import pandas as pd
import pytest

from bkanalysis.process.process import Process
from bkanalysis.process.process_helper import learn_key_mapping, memo_key

from . import test_process_unattended as shared

# the mapping-file fixtures of the unattended tests (a temporary Mapping folder and its config)
_no_data_root = shared._no_data_root
config = shared.config
mapping_dir = shared.mapping_dir
no_keyboard = shared.no_keyboard
transactions = shared.transactions


@pytest.mark.parametrize(
    "memo, key",
    [
        ("Zelle payment to Piano Teacher JPM99d5vca72", "ZELLE PAYMENT TO PIANO TEACHER"),
        ("ZELLE PAYMENT TO PIANO TEACHER JPM99AIW3RWM", "ZELLE PAYMENT TO PIANO TEACHER"),
        ("Zelle payment from JOHN DOE 31938181695", "ZELLE PAYMENT FROM JOHN DOE"),
        ("ATM WITHDRAWAL                       001017  09/055500 S FL", "ATM WITHDRAWAL"),
        ("ATM WITHDRAWAL 002798 11/245500 S", "ATM WITHDRAWAL"),
        ("GYM CO GYM ST-T7P1U8P6L7E5 WEB ID: 1800948598", "GYM CO GYM"),
        ("PAYROLL CO PAYROLL PPD ID: 1133873456", "PAYROLL CO PAYROLL"),
        ("STORE ONLINE PMT 612162240262000 WEB ID: CITICTP", "STORE ONLINE PMT"),
        ("AIRLINE 2797668982018", "AIRLINE"),
        ("CARD E-PAYMENT 4807 WEB ID: 3510020270", "CARD E-PAYMENT"),  # numbers on their own go, card endings too
        ("THE HARDWARE STORE #6322", "THE HARDWARE STORE"),
        ("GROCER 1469 WESTON FL", "GROCER WESTON FL"),
        ("COFFEE STORE 09695", "COFFEE STORE"),
        ("RIDES 1 RIDE 09-29", "RIDES RIDE"),  # date and count
        ("INTEREST SWEEP PROGRAM AS OF 01/05/24 (MMPUPG)", "INTEREST SWEEP PROGRAM AS OF (MMPUPG)"),
        ("TAXI TRIP 866-576-1039 CA", "TAXI TRIP CA"),
        ("MARKET O 25-11728-88275 SAN JOSE CA", "MARKET O SAN JOSE CA"),
        ("SHOP 12-34-56789", "SHOP"),  # a dashed number that starts like a date goes whole
        ("BOOKS &AMP; MORE 2592", "BOOKS & MORE"),
        ("7-ELEVEN 34854", "7-ELEVEN"),  # a number inside a name stays
        ("A1 CLEANERS", "A1 CLEANERS"),
        ("WESTFIELD MALL", "WESTFIELD MALL"),  # "ST-" only at a word start
        ("AMAZON PRIMEMN09U", "AMAZON PRIME"),  # reference glued onto the name: the name stays
        ("AMAZON PRIME", "AMAZON PRIME"),
        ("AMAZON PRIMEMW8TM LUXEMBOURG", "AMAZON PRIME LUXEMBOURG"),
        ("AMAZON PRIME VIDEO", "AMAZON PRIME VIDEO"),
        ("AMAZON GROCEO98DD5MQ3", "AMAZON GROCE"),
        ("AMAZON TIPSDF0NY7FE3", "AMAZON TIPS"),
        ("000001", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_memo_key(memo, key):
    assert memo_key(memo) == key


def test_learn_key_mapping_keeps_only_agreeing_keys():
    mapping = {
        "ZELLE PAYMENT TO PIANO TEACHER JPM99AAAAAA1": "MUSIC",
        "ZELLE PAYMENT TO PIANO TEACHER JPM99AAAAAA2": "music ",
        "ZELLE PAYMENT TO SAM JPM99AAAAAA3": "BABYSITTER",
        "ZELLE PAYMENT TO SAM JPM99AAAAAA4": "TENNIS",
        "JPM99AAAAAA5": "NOTHING BUT A REFERENCE",
        "ODD ROW": float("nan"),
    }
    by_key, ambiguous = learn_key_mapping(mapping)
    assert by_key == {"ZELLE PAYMENT TO PIANO TEACHER": "MUSIC"}
    assert ambiguous == {"ZELLE PAYMENT TO SAM"}


def test_duplicate_rows_that_disagree_make_the_key_ambiguous(config, mapping_dir, no_keyboard):  # noqa: F811
    """the same memo twice with different values: the dict keeps one, the key must still count as ambiguous"""
    add_memo_rows(mapping_dir, [("SHOP 123456", "COFFEE"), ("SHOP 123456", "TESCO")])
    by_key, ambiguous = learn_key_mapping([("SHOP 123456", "COFFEE"), ("SHOP 123456", "TESCO")])
    assert (by_key, ambiguous) == ({}, {"SHOP"})
    pr = Process(config, interactive=False)
    df = pr.process(transactions(["SHOP 654321"]))
    assert (df.iloc[0].MemoMapped, df.iloc[0].Type) == ("SHOP 654321", "")


def add_memo_rows(mapping_dir, rows):
    with open(mapping_dir / "MemoMapping.csv", "a") as f:
        f.write("".join(f"{memo},{mapped}\n" for memo, mapped in rows))


@pytest.fixture
def zelle_rows(mapping_dir):
    add_memo_rows(
        mapping_dir,
        [
            ("ZELLE PAYMENT TO PIANO TEACHER JPM99AAAAAA1", "COFFEE"),
            ("ZELLE PAYMENT TO PIANO TEACHER JPM99AAAAAA2", "COFFEE"),
            ("ZELLE PAYMENT TO SAM JPM99AAAAAA3", "COFFEE"),
            ("ZELLE PAYMENT TO SAM JPM99AAAAAA4", "TESCO"),
            ("ZELLE PAYMENT TO EXACT JPM99AAAAAA5", "TESCO"),
            ("ZELLE PAYMENT TO EXACT JPM99AAAAAA6", "TESCO"),
            ("ZELLE PAYMENT TO EXACT JPM99NEWREF7", "COFFEE"),
        ],
    )


class TestUnattended:
    def test_new_reference_maps_by_key(self, config, zelle_rows, no_keyboard):
        pr = Process(config, interactive=False)
        df = pr.process(transactions(["Zelle payment to Piano Teacher JPM99newref9"]))
        assert (df.iloc[0].MemoMapped, df.iloc[0].Type) == ("COFFEE", "FOOD")
        assert pr.unmapped_report(df).empty

    def test_exact_row_wins_over_key(self, config, zelle_rows, no_keyboard):
        pr = Process(config, interactive=False)
        df = pr.process(transactions(["ZELLE PAYMENT TO EXACT JPM99NEWREF7"]))
        assert df.iloc[0].MemoMapped == "COFFEE"

    def test_ambiguous_key_is_not_used(self, config, zelle_rows, no_keyboard):
        pr = Process(config, interactive=False)
        df = pr.process(transactions(["ZELLE PAYMENT TO SAM JPM99NEWREF8"]))
        assert (df.iloc[0].MemoMapped, df.iloc[0].Type) == ("ZELLE PAYMENT TO SAM JPM99NEWREF8", "")
        assert list(pr.unmapped_report(df).MemoSimple) == ["ZELLE PAYMENT TO SAM JPM99NEWREF8"]

    def test_key_matches_are_not_written(self, config, mapping_dir, zelle_rows, no_keyboard):
        before = (mapping_dir / "MemoMapping.csv").read_bytes()
        pr = Process(config, interactive=False)
        pr.process(transactions(["Zelle payment to Piano Teacher JPM99newref9"]))
        pr.__del__()
        assert (mapping_dir / "MemoMapping.csv").read_bytes() == before


class TestInteractive:
    def test_key_match_needs_no_prompt_and_adds_no_row(self, config, mapping_dir, zelle_rows, no_keyboard):
        pr = Process(config)
        df = pr.process(transactions(["Zelle payment to Piano Teacher JPM99newref9"]))
        assert df.iloc[0].MemoMapped == "COFFEE"
        pr.__del__()
        memo_map = pd.read_csv(mapping_dir / "MemoMapping.csv")
        assert "ZELLE PAYMENT TO PIANO TEACHER JPM99NEWREF9" not in set(memo_map["Memo Simple"])

    def test_one_answer_covers_the_same_key_in_the_run(self, config, mapping_dir, monkeypatch):
        prompts = []

        def answer(question, *_a, **_k):
            prompts.append(question)
            return "TESCO"

        monkeypatch.setattr("builtins.input", answer)
        pr = Process(config)
        df = pr.process(transactions(["Zelle payment to New Payee JPM99aaaaaa1", "Zelle payment to New Payee JPM99bbbbbb2"]))
        assert list(df.MemoMapped) == ["TESCO", "TESCO"]
        assert len(prompts) == 1
        pr.__del__()
        # saved under the full memo, as before: the next run learns the key from it
        memo_map = pd.read_csv(mapping_dir / "MemoMapping.csv")
        assert "ZELLE PAYMENT TO NEW PAYEE JPM99AAAAAA1" in set(memo_map["Memo Simple"])

    def test_ambiguous_key_still_prompts(self, config, zelle_rows, monkeypatch):
        prompts = []

        def answer(question, *_a, **_k):
            prompts.append(question)
            return "TESCO"

        monkeypatch.setattr("builtins.input", answer)
        pr = Process(config)
        pr.process(transactions(["ZELLE PAYMENT TO SAM JPM99NEWREF8", "ZELLE PAYMENT TO SAM JPM99NEWREF9"]))
        assert len(prompts) >= 2  # never answered by key, not even after the first answer


def test_amazon_maps_by_key_and_prime_stays_apart(config, mapping_dir, no_keyboard):  # noqa: F811 -- fixtures
    """no hardcoded Amazon rule: new references map through the rows that already exist, Prime apart from purchases"""
    add_memo_rows(
        mapping_dir,
        [
            ("AMZN MKTP US2K3AB1CD0", "TESCO"),
            ("AMZN MKTP US7Q9ZZ8XY1", "TESCO"),
            ("AMAZON PRIMEMN09U", "COFFEE"),
            ("AMAZON PRIMEBB38I1E81", "COFFEE"),
        ],
    )
    pr = Process(config, interactive=False)
    df = pr.process(transactions(["AMZN Mktp US*4R5TT6YY7", "AMAZON PRIMEZZ12AB34C"]))
    assert list(df.MemoMapped) == ["TESCO", "COFFEE"]
