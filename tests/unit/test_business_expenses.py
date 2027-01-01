"""Charges claimed from an employer: made-up expenses."""

import numpy as np
import pandas as pd
import pytest

from bkanalysis.process import amazon_split, business_expenses as be
from bkanalysis.process.process import Process


def frame(*rows):
    return pd.DataFrame([{"Date": pd.Timestamp(date), "Account": account, "Amount": amount, "Currency": "USD",
                          "SourceFile": source} for date, account, amount, source in rows])


@pytest.fixture
def config(tmp_path):
    def write(text, name="claims.csv"):
        (tmp_path / name).write_text("Trip,Charge date,Card,Amount\n" + text, encoding="utf-8-sig")
        return {"BusinessExpenses": {"folder": str(tmp_path), "type": "BE", "subtype": "BE"}}
    return write


def test_finds_the_charge_of_the_card_and_lists_the_claims_without_one(config, caplog):
    df = frame(("2026-03-05", "Card B", -10.0, "b.csv"), ("2026-03-05", "Card A", -10.0, "a.csv"),
               ("2026-03-05", "Card A", 10.0, "a.csv"))
    claimed, unmatched = be.find_claimed(df, config("T,2026-03-03,Card A,10\nSECRET,2026-03-03,Card A,99\n"))
    assert claimed.tolist() == [False, True, False]
    assert unmatched["Trip"].tolist() == ["SECRET"]
    assert "1 business expense(s)" in caplog.text and "SECRET" not in caplog.text


def test_closest_dates_first_and_each_charge_once(config):
    df = frame(("2026-03-01", "Card A", -10.0, "a.csv"), ("2026-03-04", "Card A", -10.0, "a.csv"))
    settings = config("T,2026-03-04,,10\nT,2026-03-05,Card A,10\nT,2026-03-05,Card A,10\n")
    claimed, unmatched = be.find_claimed(df, settings)
    assert claimed.all() and len(unmatched) == 1


@pytest.mark.parametrize("row", [
    ("2026-03-20", "Card A", -10.0, "a.csv"),  # too far away
    ("2026-03-05", "Card A", -10.0, "scripts.json"),  # not a real charge
])
def test_other_charges_stay(config, row):
    claimed, unmatched = be.find_claimed(frame(row), config("T,2026-03-05,Card A,10\n"))
    assert not claimed.any() and len(unmatched) == 1


def test_reads_every_file(config):
    config("T,2026-03-05,Card A,10\n", "2025.csv")
    settings = config("T,2026-03-05,Card A,20\n", "2026.csv")
    df = frame(("2026-03-05", "Card A", -10.0, "a.csv"), ("2026-03-05", "Card A", -20.0, "a.csv"))
    assert be.find_claimed(df, settings)[0].all()


@pytest.mark.parametrize("text", ["T,05/03/2026,Card A,10\n", "T,2026-03-05,Card A,\n", "T,2026-03-05,Card A,ten\n"])
def test_a_damaged_file_or_none_claims_nothing(config, tmp_path, text, caplog):
    df = frame(("2026-03-05", "Card A", -10.0, "a.csv"))
    settings = config(text)
    assert not be.find_claimed(df, settings)[0].any() and "not identified" in caplog.text
    (tmp_path / "claims.csv").unlink()
    assert not be.find_claimed(df, settings)[0].any()
    assert not be.find_claimed(df, {})[0].any()


def test_a_config_without_a_type_claims_nothing(config, caplog):
    settings = config("T,2026-03-05,Card A,10\n")
    del settings["BusinessExpenses"]["type"]
    assert not be.find_claimed(frame(("2026-03-05", "Card A", -10.0, "a.csv")), settings)[0].any()
    assert "not identified" in caplog.text


def process(config, full_types):
    pr = Process.__new__(Process)
    pr.interactive, pr._mappings_loaded = False, False
    pr.config = config
    pr.map_full_type = pd.DataFrame(full_types, columns=["Type", "FullType", "MasterType"])
    pr.map_full_subtype = pd.DataFrame([["BE", "Business Expenses"]], columns=["SubType", "FullSubType"])
    pr.map_master = pd.DataFrame([["XI", "Ex. Income"]], columns=["MasterType", "FullMasterType"])
    return pr


def test_only_the_type_of_a_claimed_charge_changes(config, caplog):
    columns = ["MemoMapped", "Type", "FullType", "SubType", "FullSubType", "MasterType", "FullMasterType"]
    df = pd.DataFrame([["TAXI", "B", "Bills", "TU", "Uber", "L", "Living Costs"]] * 2, columns=columns)
    settings = config("")
    out = process(settings, [["BE", "Business Expenses", "XI"]])._set_claimed_type(df.copy(), np.array([1]))
    assert out.iloc[0].tolist() == df.iloc[0].tolist()
    assert out.iloc[1].tolist() == ["TAXI", "BE", "Business Expenses", "BE", "Business Expenses", "XI", "Ex. Income"]
    for full_types in ([], [["BE", "Business Expenses", "??"]]):  # the mapping files don't know the type, or its master
        pd.testing.assert_frame_equal(process(settings, full_types)._set_claimed_type(df.copy(), np.array([1])), df)
    assert "keep their category" in caplog.text


def test_a_claimed_amazon_charge_is_not_split(monkeypatch):
    seen = []
    monkeypatch.setattr(amazon_split, "load_purchases", lambda folder: ([], {}))
    monkeypatch.setattr(amazon_split, "load_categories", lambda path: {})
    monkeypatch.setattr(amazon_split, "_split_rows", lambda df, *_: (seen.append(len(df)), ([], set()))[1])
    settings = {"Amazon": {"folder": "x", "path_map_item": "x", "account_name": "Amazon", "account_type": "current"}}
    df = frame(("2026-03-05", "Card A", -10.0, "a.csv"), ("2026-03-05", "Card A", -20.0, "a.csv"))
    amazon_split.add_rows(df, settings, skip=np.array([True, False]))
    assert seen == [1]
