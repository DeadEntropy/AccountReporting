"""The [Salary] section of config.ini, and the Salary objects built from it, over the smoke test's synthetic data."""

import configparser

import pandas as pd
import pytest

from bkanalysis.managers import DataManager, MarketManager, TransformationManager
from bkanalysis.salary import Salary, SalaryLegacy
from bkwebapp import salary_settings
from bkwebapp.period import calendar_year, date_range
from bkwebapp.salary_settings import SalarySettings, build_salary
from tests.webapp.test_app_smoke import BASE_SALARY, PAYROLL, YEAR, _prices, _transactions


def _config(**section):
    config = configparser.ConfigParser()
    config.read_dict({"Salary": section})
    return config


def test_no_section_gives_empty_settings():
    assert salary_settings.from_config(configparser.ConfigParser()) == SalarySettings()


def test_reads_every_key():
    settings = salary_settings.from_config(
        _config(
            employers='{"A": {"base_salary": None, "payrolls": ["A PAY"]}, "B": {"base_salary": 5.0, "payrolls": []}}',
            exclude='["GIFT"]',
            legacy_employers='["B", "A"]',
            legacy_base_salary="{2024: 100}",
        )
    )
    assert settings.employers == {"A": {"base_salary": None, "payrolls": ["A PAY"]}, "B": {"base_salary": 5.0, "payrolls": []}}
    assert settings.exclude == ["GIFT"]
    assert settings.legacy_pair() == ["B", "A"]
    assert settings.legacy_base_salary == {2024: 100}


def test_legacy_pair_defaults_to_the_first_two_employers():
    settings = SalarySettings(employers={name: {"base_salary": None, "payrolls": []} for name in "XYZ"})
    assert settings.legacy_pair() == ["X", "Y"]


@pytest.mark.parametrize(
    "legacy_employers, employers",
    [([], {"X": {"base_salary": None, "payrolls": []}}), (["X", "MISSING"], {"X": {"base_salary": None, "payrolls": []}})],
)
def test_legacy_pair_needs_two_defined_employers(legacy_employers, employers):
    with pytest.raises(ValueError, match="two employers"):
        SalarySettings(employers=employers, legacy_employers=legacy_employers).legacy_pair()


@pytest.mark.parametrize(
    "section, message",
    [
        ({"employers": "{not python"}, "not a Python literal"),
        ({"employers": "[]"}, "must be a dict"),
        ({"exclude": "{}"}, "must be a list"),
        ({"employers": '{"A": {"payrolls": ["P"]}}'}, "needs a `payrolls` list and a `base_salary`"),
        ({"employers": '{"A": {"base_salary": None, "payrolls": "P"}}'}, "needs a `payrolls` list"),
    ],
)
def test_rejects_malformed_values(section, message):
    with pytest.raises(ValueError, match=message):
        salary_settings.from_config(_config(**section))


@pytest.fixture
def transformation_manager(config):
    dm = DataManager(config)
    dm.transactions = _transactions()
    mm = MarketManager(ref_currency="USD", config=config)
    mm.asset_map = {"USD": "USD", "VTI": "VTI"}
    mm.prices = _prices(dm.transactions)
    return TransformationManager(dm, mm)


def test_build_salary_groups_the_configured_payrolls(transformation_manager):
    settings = SalarySettings(employers={"ACME": {"base_salary": None, "payrolls": [PAYROLL]}})
    salary = build_salary(settings, transformation_manager, calendar_year(YEAR))
    assert isinstance(salary, Salary)
    # the synthetic payroll pays 70% of the base salary every month
    assert salary.total_received_salaries["ACME"] == pytest.approx(12 * 0.7 * BASE_SALARY)
    assert salary.total_received_salaries[Salary.OTHER_PAYROLLS] == pytest.approx(0.0)


def test_build_salary_of_a_range_counts_the_payrolls_between_its_dates(transformation_manager):
    """Paid on the 15th: 10 of them from 10-Mar to 20-Dec, and those of both years when the range crosses New Year."""
    settings = SalarySettings(employers={"ACME": {"base_salary": BASE_SALARY, "payrolls": [PAYROLL]}})
    for start, end, payrolls in ((f"{YEAR - 1}-03-10", f"{YEAR - 1}-12-20", 10), (f"{YEAR - 1}-11-16", f"{YEAR}-02-20", 3)):
        salary = build_salary(settings, transformation_manager, date_range(pd.Timestamp(start), pd.Timestamp(end)))
        assert salary.actual_salaries["ACME"] == pytest.approx(payrolls * BASE_SALARY * 0.7)
        assert salary.outstanding_salary == salary.total_received_salary_from_previous_year == 0


def test_build_salary_without_employers_counts_everything_as_other(transformation_manager):
    salary = build_salary(SalarySettings(), transformation_manager, calendar_year(YEAR))
    assert salary.total_received_salary == pytest.approx(12 * 0.7 * BASE_SALARY)
    assert salary.total_received_salaries[Salary.OTHER_PAYROLLS] == pytest.approx(salary.total_received_salary)


def test_build_legacy_salary_matches_the_new_class(transformation_manager):
    employers = {"ACME": {"base_salary": BASE_SALARY, "payrolls": [PAYROLL]}, "OTHER": {"base_salary": None, "payrolls": []}}
    settings = SalarySettings(employers=employers, legacy_base_salary={YEAR: BASE_SALARY})
    legacy = build_salary(settings, transformation_manager, calendar_year(YEAR), legacy=True)
    salary = build_salary(settings, transformation_manager, calendar_year(YEAR))
    assert isinstance(legacy, SalaryLegacy)
    assert legacy.total_received_salary == pytest.approx(salary.total_received_salary)
    assert legacy.outstanding_salary == pytest.approx(salary.outstanding_salary)
    assert legacy.actual_salary == pytest.approx(salary.actual_salary)
