# Salary: the employers and payroll labels are personal, so they are read from the [Salary] section of
# config.ini (see salary_settings.py). Only the choice of class is set here.
USE_LEGACY_SALARY_CLASS = False

# Year Dropdown: from FIRST_YEAR to the year the page is built in (control_panel.py), which is also its default.
# Built with each page, not at import: a server running over New Year would otherwise leave the default outside.
FIRST_YEAR = 2016

# Category Dropdown
DEFAULT_CATEGORY = "SubType: Grocery"
CATEGORY_MAP = {"MasterType": "FullType", "Type": "FullSubType", "SubType": "MemoMapped"}
THRESHOLD = 1000

# Reporting Currency
REF_CURRENCY = "USD"

# Not spending: salary has its own card, the others are summed in the "Tax refunds & other" card. Keep in line with
# FigureManager.NOT_SPENDING_MASTER_TYPES (these are the types in those master types), so that "Total Spending" is the
# spending of the saving rate.
OTHER_INCOME_TYPES = ['Capital Earnings', 'Capital Gain', 'Exceptional Income', 'Tax', 'Cash-Back', 'Equity Purchase',
                      'Deposit', 'Initial Setup']
INCOME_TYPES = ['Salary'] + OTHER_INCOME_TYPES
