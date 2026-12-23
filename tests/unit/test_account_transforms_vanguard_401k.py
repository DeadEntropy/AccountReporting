"""Tests for the Vanguard 401(k) account transform (made-up amounts)."""
import configparser

import pandas as pd
import pytest

from bkanalysis.transforms import master_transform
from bkanalysis.transforms.account_transforms import vanguard_401k_transform

FUND = "Example Target Fund"
COLUMNS = (
    "Fund Type  ,Fund Name                           ,Transaction Date   ,Type                 ,    Dollars,"
    "    Price,Shares Purchased/Sold,Total Shares,Market Price,Market Value"
)
PREAMBLE = """Participant Statement Report
Date:Thu Jan 01 2026 Time:0:00:00 AM

Beginning Balance as of 12/31/2024,Total Contributions,Total Withdrawals,Ending Balance as of 12/31/2026
                             $0.00,           $1000.00,            $0.00,                       $1100.00


Percent Vested               ,Beginning Balance as of 12/31/2024,Contributions,Withdrawals,      Other
EMPLOYEE 401(K) (100% Vested),                             $0.00,     $1000.00,      $0.00,   ($10.00)


"""


def row(date, kind, dollars, units, total):
    return f"Target Date,{FUND},{date}         ,{kind}  ,   {dollars},   $20.00,   {units},   {total},   $20.00,  $0.00"


ROWS = [
    row("12/31/2024", "Beginning Balance", "$0.00", "0.000", "0.000"),
    row("03/03/2025", "Contributions", "$1000.00", "50.000", "50.000"),
    row("06/02/2025", "Fees", "($10.00)", "-0.500", "49.500"),
    row("09/01/2025", "Dividend", "$30.00", "1.500", "51.000"),
    row("12/31/2026", "Ending Balance", "$0.00", "0.000", "51.000"),
]


@pytest.fixture
def config():
    parser = configparser.ConfigParser()
    parser["Vanguard401k"] = {
        "expected_columns": "['Fund Type', 'Fund Name', 'Transaction Date', 'Type', 'Dollars', 'Price', "
        "'Shares Purchased/Sold', 'Total Shares', 'Market Price', 'Market Value']",
        "account_name": "Vanguard 401k",
        "account_type": "pension",
        "currency": "USD",
        "fund_symbols": f"{{'{FUND}': 'EXMPL'}}",
    }
    return parser


@pytest.fixture
def section(config):
    return config["Vanguard401k"]


@pytest.fixture
def statement(tmp_path):
    """writes a statement with the given rows, laid out like Vanguard's (CRLF line ends)"""

    def write(rows, name="vanguard.csv"):
        path = tmp_path / name
        path.write_text(PREAMBLE + "\n".join([COLUMNS, *rows]), encoding="utf-8", newline="\r\n")
        return str(path)

    return write


class TestCanHandle:
    def test_statement(self, statement, section):
        assert vanguard_401k_transform.can_handle(statement(ROWS), section) is True

    def test_other_extension(self, statement, section):
        assert vanguard_401k_transform.can_handle(statement(ROWS, "vanguard.txt"), section) is False

    def test_other_csv(self, tmp_path, section):
        path = tmp_path / "other.csv"
        path.write_text("Date,Description,Amount\n11/15/2026,Test,500\n")
        assert vanguard_401k_transform.can_handle(str(path), section) is False

    def test_missing_config(self, statement):
        assert vanguard_401k_transform.can_handle(statement(ROWS), None) is False


class TestLoad:
    def test_contribution_is_income_then_a_purchase(self, statement, section):
        df = vanguard_401k_transform.load(statement(ROWS), section)
        df = df[df.Date == pd.Timestamp(2025, 3, 3)]
        assert list(zip(df.Memo, df.Currency, df.Amount)) == [
            ("Vanguard 401k Contributions", "USD", 1000.0),
            ("Vanguard 401k Fund Purchase", "USD", -1000.0),
            ("Vanguard 401k Fund Purchase", "EXMPL", 50.0),
        ]

    def test_fee_is_a_cost_paid_by_a_sale(self, statement, section):
        df = vanguard_401k_transform.load(statement(ROWS), section)
        df = df[df.Date == pd.Timestamp(2025, 6, 2)]
        assert list(zip(df.Memo, df.Currency, df.Amount)) == [
            ("Vanguard 401k Fees", "USD", -10.0),
            ("Vanguard 401k Fund Sale", "USD", 10.0),
            ("Vanguard 401k Fund Sale", "EXMPL", -0.5),
        ]

    def test_ends_with_the_statement_units_and_no_cash(self, statement, section):
        totals = vanguard_401k_transform.load(statement(ROWS), section).groupby("Currency").Amount.sum()
        assert totals["EXMPL"] == pytest.approx(51.0)
        assert totals["USD"] == pytest.approx(0.0)

    def test_account_columns(self, statement, section):
        df = vanguard_401k_transform.load(statement(ROWS), section)
        assert list(df.columns) == ["Date", "Account", "Amount", "Subcategory", "Memo", "Currency", "AccountType"]
        assert set(df.Account) == {"Vanguard 401k"}
        assert set(df.AccountType) == {"pension"}
        assert not df.isnull().any().any()

    def test_amounts_with_thousands_separators(self, statement, section):
        rows = [ROWS[0], row("03/03/2025", "Contributions", '"$1,000.00"', "50.000", "50.000"),
                row("12/31/2026", "Ending Balance", "$0.00", "0.000", "50.000")]
        assert vanguard_401k_transform.load(statement(rows), section).Amount.max() == 1000.0

    def test_missing_transaction_is_an_error(self, statement, section):
        path = statement([r for r in ROWS if "Dividend" not in r])
        with pytest.raises(ValueError, match="do not add up"):
            vanguard_401k_transform.load(path, section)

    def test_truncated_statement_is_an_error(self, statement, section):
        path = statement(ROWS[:-1])
        with pytest.raises(ValueError, match="do not add up"):
            vanguard_401k_transform.load(path, section)

    @pytest.mark.parametrize(
        "bad_row, column",
        [
            (row("03/03/2025", "Contributions", "", "50.000", "50.000"), "Dollars"),
            (row("03/03/2025", "Contributions", "$1000.00", "", "50.000"), "Shares Purchased/Sold"),
        ],
    )
    def test_missing_number_is_an_error(self, statement, section, bad_row, column):
        with pytest.raises(ValueError, match=f"without a value in {column}"):
            vanguard_401k_transform.load(statement([ROWS[0], bad_row, *ROWS[2:]]), section)

    def test_missing_ending_units_is_an_error(self, statement, section):
        path = statement([*ROWS[:-1], row("12/31/2026", "Ending Balance", "$0.00", "0.000", "")])
        with pytest.raises(ValueError, match="without a value in Total Shares"):
            vanguard_401k_transform.load(path, section)

    def test_unknown_fund_is_an_error(self, statement, section):
        section["fund_symbols"] = "{}"
        with pytest.raises(ValueError, match=FUND):
            vanguard_401k_transform.load(statement(ROWS), section)

    def test_units_already_held_are_reported(self, statement, section, caplog):
        rows = [row("12/31/2025", "Beginning Balance", "$0.00", "0.000", "51.000"),
                row("01/15/2026", "Contributions", "$20.00", "1.000", "52.000"),
                row("12/31/2026", "Ending Balance", "$0.00", "0.000", "52.000")]
        assert len(vanguard_401k_transform.load(statement(rows), section)) == 3
        assert "already held" in caplog.text


def test_loader_picks_the_transform(statement, config):
    """the transforms tried before this one must decline the file, not fail on its layout"""
    other = "['Some', 'Other', 'Columns']"
    for name in ("Barclays", "LloydsCurrent", "LloydsMortgage", "Nutmeg", "Revolut", "Revolut2", "Citi", "UbsPension",
                 "UbsUsPension", "Vault", "CoinbasePro", "Coinbase", "BnpStocks", "BnpCash", "Chase", "ChaseBusiness",
                 "Fidelity", "Discover", "Marcus", "DiscoverCredit", "CapitalOne", "CapitalOneCredit",
                 "WellsFargoCredit", "FirstRepublic", "FirstRepublicMortgage", "UbsWealthManagement"):
        config[name] = {"expected_columns": other}
    df = master_transform.Loader(config, include_market=False).load_internal(statement(ROWS))
    assert set(df.Account) == {"Vanguard 401k"}
