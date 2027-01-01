"""Splitting Amazon charges by what was bought: made-up purchases."""

import json

import numpy as np
import pandas as pd
import pytest

from bkanalysis.process import amazon_split as az

CATEGORIES = {"T1": "TOYS", "T2": "TOYS", "C1": "CLOTHES", "B1": "BOOKS"}


def item(asin, price, quantity=1):
    return {"asin": asin, "title": asin, "price": price, "quantity": quantity}


def frame(*charges):
    return pd.DataFrame([{"Date": pd.Timestamp(date), "Account": "Card", "Amount": amount, "Subcategory": "Shopping",
                          "Memo": memo, "Currency": "USD", "MemoSimple": memo, "MemoMapped": memo, "AccountType": "credit",
                          "SourceFile": "card.csv", "Type": None} for date, amount, memo in charges])


@pytest.fixture
def config(tmp_path):
    def write(payments, orders):
        folder = tmp_path / "amazon" / "alice"
        folder.mkdir(parents=True)
        listed = [{"date": d, "amount": a, "last4": last4, "orders": [n]} for d, a, last4, n in payments]
        (folder / "payments.json").write_text(json.dumps({"payments": listed}))
        (folder / "orders.json").write_text(json.dumps({"orders": orders}))
        pd.DataFrame(CATEGORIES.items(), columns=["Asin", "AmazonCategory"]).to_csv(tmp_path / "items.csv", index=False)
        return {"Amazon": {"folder": str(tmp_path / "amazon"), "path_map_item": str(tmp_path / "items.csv"),
                           "account_name": "Amazon", "account_type": "current"}}
    return write


def test_a_charge_is_reversed_and_replaced_on_its_own_date(config):
    df = frame(("2026-03-05", -30.01, "AMAZON"), ("2026-03-05", -9.0, "SHOP"))
    order = {"items": [item("T1", 20.0), item("C1", 8.0)], "shipments": []}
    out, _ = az.add_rows(df, config([("2026-03-04", -30.01, "0000", "1")], {"1": order}))
    pd.testing.assert_frame_equal(out.iloc[:2], df, check_dtype=False)
    added = out.iloc[2:]
    assert dict(zip(added["MemoMapped"], added["Amount"])) == {
        "AMAZON": 30.01, "AMAZON - TOYS": -21.44, "AMAZON - CLOTHES": -8.57}
    assert set(added["Date"]) == {pd.Timestamp("2026-03-05")} and set(added["Account"]) == {"Amazon"}
    assert round(added["Amount"].sum(), 2) == 0


def test_a_refund_is_split_with_its_sign(config):
    order = {"items": [item("T1", 20.0), item("C1", 8.0)], "shipments": []}
    out, _ = az.add_rows(frame(("2026-03-05", 8.5, "AMAZON")), config([("2026-03-05", 8.5, "0000", "1")], {"1": order}))
    assert dict(zip(out["MemoMapped"][1:], out["Amount"][1:])) == {"AMAZON": -8.5, "AMAZON - CLOTHES": 8.5}


@pytest.mark.parametrize("payment, orders", [
    (("2026-03-20", -10.0, "0000", "1"), {"1": {"items": [item("T1", 10.0)]}}),  # too far away
    (("2026-03-05", -10.0, None, "1"), {"1": {"items": [item("T1", 10.0)]}}),  # not paid by card
    (("2026-03-05", -10.0, "0000", "1"), {}),  # an order that couldn't be read
])
def test_a_charge_that_cannot_be_explained_stays(config, payment, orders):
    df = frame(("2026-03-05", -10.0, "AMAZON"))
    assert az.add_rows(df, config([payment], orders))[0] is df


def test_an_unknown_product_is_other(config, caplog):
    order = {"items": [item("NEW", 10.0)]}
    df = frame(("2026-03-05", -10.0, "AMAZON"))
    out, unmapped = az.add_rows(df, config([("2026-03-05", -10.0, "0000", "1")], {"1": order}))
    assert out["MemoMapped"].tolist()[-1] == "AMAZON - OTHER"
    assert unmapped.values.tolist() == [["NEW", "NEW", ""]]
    assert "1 Amazon product(s)" in caplog.text and "NEW" not in caplog.text


def test_products_without_a_number_are_all_listed(config):
    order = {"items": [item("NEW", 1.0), {**item(None, 2.0), "title": "b"}, {**item(None, 3.0), "title": "a"}]}
    df = frame(("2026-03-05", -6.0, "AMAZON"))
    _, unmapped = az.add_rows(df, config([("2026-03-05", -6.0, "0000", "1")], {"1": order}))
    assert unmapped.values.tolist() == [["", "a", ""], ["", "b", ""], ["NEW", "NEW", ""]]


def test_missing_or_damaged_files_leave_the_charges(config, tmp_path, caplog):
    df = frame(("2026-03-05", -10.0, "AMAZON"))
    settings = config([("2026-03-05", -10.0, "0000", "1")], {})
    (tmp_path / "amazon" / "alice" / "orders.json").write_text('{"ord')
    assert az.add_rows(df, settings)[0] is df and "not split" in caplog.text
    settings["Amazon"]["folder"] = str(tmp_path / "nowhere")
    assert az.add_rows(df, settings)[0] is df
    assert az.add_rows(df, {})[0] is df


def test_equal_amounts_go_to_the_closest_dates():
    charges = frame(("2026-03-08", -5.0, "AMAZON"), ("2026-03-03", -5.0, "AMAZON"))
    payments = [{"date": "2026-03-02", "amount": -5.0, "last4": "0000", "id": "a"},
                {"date": "2026-03-07", "amount": -5.0, "last4": "0000", "id": "b"}]
    assert {k: v["id"] for k, v in az.match(charges, payments).items()} == {0: "b", 1: "a"}


def test_a_second_card_on_the_same_account_matches():
    charges = frame(("2026-11-04", -30.0, "AMAZON"))
    charges["Account"] = "Card 1111"
    payments = [{"date": "2026-11-03", "amount": -30.0, "last4": "2222"},
                {"date": "2026-01-01", "amount": -1.0, "last4": "1111"}]
    assert az.match(charges, payments) == {0: payments[0]}


def test_a_payment_for_several_orders_needs_them_all(config, tmp_path):
    settings = config([("2026-03-05", -10.0, "0000", "1")], {"1": {"items": [item("T1", 10.0)]}})
    path = tmp_path / "amazon" / "alice" / "payments.json"
    path.write_text(path.read_text().replace('["1"]', '["1", "2"]'))
    df = frame(("2026-03-05", -10.0, "AMAZON"))
    assert az.add_rows(df, settings)[0] is df


@pytest.mark.parametrize("order", [{"items": 5}, {"items": [{"asin": "T1"}]}, {"items": ["x"]}])
def test_a_malformed_order_leaves_the_charges(config, order, caplog):
    df = frame(("2026-03-05", -10.0, "AMAZON"))
    out, _ = az.add_rows(df, config([("2026-03-05", -10.0, "0000", "1")], {"1": order}))
    assert out is df and "not split" in caplog.text


@pytest.mark.parametrize("cents, shipments, expected", [
    (-2100, [["T1"], ["C1", "B1"]], {"TOYS": -2100}),  # the first shipment, with tax
    (-1890, [["T1"], ["C1", "B1"]], {"CLOTHES": -840, "BOOKS": -1050}),
    (-850, [], {"CLOTHES": -850}),  # one item
    (-300, [], {"TOYS": -158, "CLOTHES": -63, "BOOKS": -79}),  # no item fits: the whole order
])
def test_part_of_an_order(cents, shipments, expected):
    items = [item("T1", 20.0), item("C1", 8.0), item("B1", 10.0)]
    assert az.split(cents, items, shipments, CATEGORIES) == expected


def test_a_part_that_two_categories_explain_is_spread():
    items = [item("T1", 10.0), item("C1", 10.0), item("B1", 20.0)]
    assert az.split(-1000, items, [], CATEGORIES) == {"TOYS": -250, "CLOTHES": -250, "BOOKS": -500}


def test_a_discounted_whole_order_is_not_taken_for_one_item(config):
    order = {"items": [item("T1", 20.0), item("C1", 10.0)], "shipments": [], "total": 20.0}
    out, _ = az.add_rows(frame(("2026-03-05", -20.0, "AMAZON")), config([("2026-03-05", -20.0, "0000", "1")], {"1": order}))
    assert out["Amount"].tolist()[1:] == [20.0, -13.33, -6.67]


@pytest.mark.parametrize("cents, expected", [
    (-1050, {"TOYS": -700, "CLOTHES": -350}),  # one toy or the clothes: can't be told
    (-2700, {"TOYS": -1800, "CLOTHES": -900}),  # nothing fits
])
def test_one_of_several_units(cents, expected):
    assert az.split(cents, [item("T1", 10.0, 2), item("C1", 10.0)], [], CATEGORIES) == expected


def test_some_units_of_one_product():
    assert az.split(-2100, [item("T1", 10.0, 4), item("C1", 33.0)], [], CATEGORIES) == {"TOYS": -2100}


@pytest.mark.parametrize("cents", [-1, 1, -100, 9999])
def test_every_cent_is_shared(cents):
    assert sum(az._share(cents, [1, 1, 1])) == cents


def test_a_skipped_charge_keeps_its_payment_and_is_not_split(config):
    df = frame(("2026-03-01", -10.0, "AMAZON"), ("2026-03-03", -10.0, "AMAZON"))
    settings = config([("2026-03-01", -10.0, "0000", "1")], {"1": {"items": [item("T1", 10.0)]}})
    assert len(az.add_rows(df, settings)[0]) == 4
    assert az.add_rows(df, settings, skip=np.array([True, False]))[0] is df
