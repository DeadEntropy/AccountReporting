"""Salary figures over the real data, with the real [Salary] section of config.ini (both are private, so these tests
are skipped without them). The checks are about consistency: the totals of the real data are not written down here."""

import unittest
from datetime import datetime

import pytest

from bkwebapp import app_initialisation, salary_settings
from bkwebapp.period import calendar_year
from bkwebapp.salary_settings import build_salary


@pytest.mark.integration  # reads the real data: see conftest.py
class TestSalary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        config = app_initialisation.read_config()
        cls.settings = salary_settings.from_config(config)
        if not cls.settings.employers:
            raise unittest.SkipTest("no [Salary] employers in the config")
        _, _, cls.transformation_manager, _ = app_initialisation.initialize_managers("USD", config)

    def _legacy_pair_or_skip(self):
        """The legacy class reports two employers; a valid config for the default class may define only one."""
        try:
            return self.settings.legacy_pair()
        except ValueError as exc:
            self.skipTest(f"legacy salary class not configured: {exc}")

    def test_salary_legacy(self):
        """The Legacy Salary class, as the app builds it."""
        self._legacy_pair_or_skip()
        self.assert_salary(2024, build_salary(self.settings, self.transformation_manager, calendar_year(2024), legacy=True))

    def test_salary_2024(self):
        self.assert_salary(2024, build_salary(self.settings, self.transformation_manager, calendar_year(2024)))

    def test_salary_2025(self):
        self.assert_salary(2025, build_salary(self.settings, self.transformation_manager, calendar_year(2025)))

    def test_salary_comparison(self):
        """The new Salary class agrees with the legacy one when given the same two employers and base salary."""
        first, second = self._legacy_pair_or_skip()
        employers = {
            first: {**self.settings.employers[first], "base_salary": self.settings.legacy_base_salary.get(2024)},
            second: {**self.settings.employers[second], "base_salary": None},
        }
        salary_legacy = build_salary(self.settings, self.transformation_manager, calendar_year(2024), legacy=True)
        salary = build_salary(salary_settings.SalarySettings(employers=employers, exclude=self.settings.exclude),
                              self.transformation_manager, calendar_year(2024))

        self.assertEqual(salary.anchor_date, salary_legacy.anchor_date, msg="anchor_date should be equal to the provided date.")
        self.assertAlmostEqual(salary.actual_salary, salary_legacy.actual_salary, delta=0.01, msg="actual_salary should be equal to the expected value.")
        self.assertAlmostEqual(salary.outstanding_salary, salary_legacy.outstanding_salary, delta=0.01, msg="outstanding_salary should be equal to the expected value.")
        self.assertAlmostEqual(salary.total_received_salary, salary_legacy.total_received_salary, delta=0.01, msg="total_received_salary should be equal to the expected value.")
        self.assertAlmostEqual(
            salary.total_received_salary_from_previous_year,
            salary_legacy.total_received_salary_from_previous_year,
            delta=0.01,
            msg="total_received_salary_from_previous_year should be equal to the expected value.",
        )

    def assert_salary(self, selected_year, salary):
        assert salary.actual_salaries is not None, "actual_salaries should be initialized."
        assert isinstance(salary.actual_salary, float), "actual_salary should be a float."
        self.assertAlmostEqual(salary.actual_salary, sum(salary.actual_salaries.values()), delta=0.01, msg="actual_salary should be equal to the sum of actual_salaries.")

        assert salary.monthly_salaries is not None, "monthly_salaries should be initialized."

        assert salary.outstanding_salaries is not None, "outstanding_salaries should be initialized."
        assert isinstance(salary.outstanding_salary, float), "outstanding_salary should be a float."
        self.assertAlmostEqual(
            salary.outstanding_salary, sum(salary.outstanding_salaries.values()), delta=0.01, msg="outstanding_salary should be equal to the sum of outstanding_salaries."
        )

        assert salary.total_received_salaries is not None, "total_received_salaries should be initialized."
        assert isinstance(salary.total_received_salary, float), "total_received_salary should be a float."
        self.assertAlmostEqual(
            salary.total_received_salary,
            sum(salary.total_received_salaries.values()),
            delta=0.01,
            msg="total_received_salary should be equal to the sum of total_received_salaries.",
        )

        assert salary.total_received_salaries_from_previous_year is not None, "total_received_salaries_from_previous_year should be initialized."
        assert isinstance(salary.total_received_salary_from_previous_year, float), "total_received_salary_from_previous_year should be a float."
        self.assertAlmostEqual(
            salary.total_received_salary_from_previous_year,
            sum(salary.total_received_salaries_from_previous_year.values()),
            delta=0.01,
            msg="total_received_salary_from_previous_year should be equal to the sum of total_received_salaries_from_previous_year.",
        )

        assert isinstance(salary.payrolls, list), "payrolls should be a list."

        self.assertEqual(salary.anchor_date, datetime(selected_year - 1, 1, 1), msg="anchor_date should be equal to the provided date.")
