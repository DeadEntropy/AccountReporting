"""Salary settings: which payroll labels belong to which employer.

They are personal, so they live in the private config file, never in the code: section [Salary] of config.ini, read
at startup. Values are Python literals, like the lists elsewhere in config.ini:

    [Salary]
    employers = {"EMPLOYER_A": {"base_salary": None, "payrolls": ["EMPLOYER A PAYROLL"]},
                 "EMPLOYER_B": {"base_salary": None, "payrolls": ["EMPLOYER B SALARY", "EMPLOYER B BONUS"]}}
    exclude = []
    # SalaryLegacy only (defaults.USE_LEGACY_SALARY_CLASS); both optional:
    legacy_employers = ["EMPLOYER_A", "EMPLOYER_B"]
    legacy_base_salary = {2024: 10000}

- employers: salary group -> its monthly base salary (None: no outstanding salary is tracked) and the payroll labels
  (MemoMapped) it sums. Payrolls in no group are counted under "Other Payrolls".
- exclude: payroll labels left out of every salary figure.
- legacy_employers: the two groups SalaryLegacy reports (default: the first two of `employers`).
- legacy_base_salary: monthly base salary of the first legacy group, by year.

Without the section the app still runs, with every payroll under "Other Payrolls".
"""

import ast
from dataclasses import dataclass, field
from datetime import datetime

from bkanalysis.salary import Salary, SalaryLegacy

SECTION = "Salary"


@dataclass(frozen=True)
class SalarySettings:
    employers: dict = field(default_factory=dict)
    exclude: list = field(default_factory=list)
    legacy_employers: list = field(default_factory=list)
    legacy_base_salary: dict = field(default_factory=dict)

    def legacy_pair(self):
        """The two salary groups SalaryLegacy reports."""
        pair = list(self.legacy_employers) or list(self.employers)[:2]
        if len(pair) != 2 or any(name not in self.employers for name in pair):
            raise ValueError(f"[{SECTION}] the legacy salary class needs two employers defined in `employers`, got {pair}")
        return pair


def _literal(section, key, default, kind):
    if key not in section:
        return default
    try:
        value = ast.literal_eval(section[key])
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"[{SECTION}] {key} is not a Python literal: {exc}") from exc
    if not isinstance(value, kind):
        raise ValueError(f"[{SECTION}] {key} must be a {kind.__name__}, got {type(value).__name__}")
    return value


def from_config(config):
    """The SalarySettings in the [Salary] section of `config` (a ConfigParser); empty settings without it."""
    if not config.has_section(SECTION):
        return SalarySettings()
    section = config[SECTION]
    employers = _literal(section, "employers", {}, dict)
    for name, info in employers.items():
        if not isinstance(info, dict) or not isinstance(info.get("payrolls"), list) or "base_salary" not in info:
            raise ValueError(f"[{SECTION}] employer {name!r} needs a `payrolls` list and a `base_salary` (None allowed)")
    return SalarySettings(
        employers=employers,
        exclude=_literal(section, "exclude", [], list),
        legacy_employers=_literal(section, "legacy_employers", [], list),
        legacy_base_salary=_literal(section, "legacy_base_salary", {}, dict),
    )


def build_salary(settings, transformation_manager, period, legacy=False):
    """The Salary (or SalaryLegacy) of a year, anchored on Jan 1 of the year before. For any other period, the Salary
    received between its dates: a monthly base salary can't be compared with part of a month, so none is outstanding."""
    if period.year is None:
        employers = {name: {**info, "base_salary": None} for name, info in settings.employers.items()}
        dates = [period.start, period.end]
        return Salary(transformation_manager, period.start.year, datetime(period.start.year - 1, 1, 1), employers, list(settings.exclude), dates)
    selected_year = period.year
    anchor_date = datetime(selected_year - 1, 1, 1)
    if legacy:
        first, second = settings.legacy_pair()
        return SalaryLegacy(
            transformation_manager,
            selected_year,
            anchor_date,
            settings.legacy_base_salary.get(selected_year),
            list(settings.employers[first]["payrolls"]),
            first,
            None,
            list(settings.employers[second]["payrolls"]),
            second,
            list(settings.exclude),
        )
    return Salary(transformation_manager, selected_year, anchor_date, settings.employers, list(settings.exclude))
