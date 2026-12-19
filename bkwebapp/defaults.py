from datetime import datetime

# Salary. Employer names, payroll labels and the base salary are placeholders: the real ones were redacted.
DEFAULT_PAYROLLS_1 = ["EMPLOYER A PAYROLL", "EMPLOYER A PAYROLL 2", "EMPLOYER A PAYROLL 3", "EMPLOYER A PAYROLL 4"]
BASE_PAYROLL_1 = "EMPLOYER_A"
DEFAULT_PAYROLLS_2 = ["EMPLOYER C SALARY", "EMPLOYER C BONUS"]
BASE_PAYROLL_2 = "EMPLOYER_C"
EXCLUDE_DEFAULT = []
BASE_SALARY_1 = 10000
USE_LEGACY_SALARY_CLASS = False

SALARY_CONFIG = {
    "EMPLOYER_A": {
        "base_salary": None,
        "payrolls": [
            "EMPLOYER A PAYROLL",
            "EMPLOYER A PAYROLL 2",
            "EMPLOYER A PAYROLL 3",
            "EMPLOYER A PAYROLL 4",
        ],
    },
    "EMPLOYER_B": {
        "base_salary": None,
        "payrolls": ["EMPLOYER B PAYROLL"],
    },
    "EMPLOYER_C": {
        "base_salary": None,
        "payrolls": ["EMPLOYER C SALARY", "EMPLOYER C BONUS"],
    },
}

# Year Dropdown. The upper bound follows the clock: app.py defaults the dropdown to the current
# year, and a hardcoded end would leave that default outside the options once the year rolled over.
YEARS = range(2016, datetime.today().year + 1)

# Category Dropdown
DEFAULT_CATEGORY = "SubType: Grocery"
CATEGORY_MAP = {"MasterType": "FullType", "Type": "FullSubType", "SubType": "MemoMapped"}
THRESHOLD = 1000

# Reporting Currency
REF_CURRENCY = "USD"

# Income Types
INCOME_TYPES = ['Capital Earnings', 'Capital Gain', 'Salary' ,'Exceptional Income' , 'Tax']
