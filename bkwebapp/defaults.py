from datetime import datetime

# Salary: the employers and payroll labels are personal, so they are read from the [Salary] section of
# config.ini (see salary_settings.py). Only the choice of class is set here.
USE_LEGACY_SALARY_CLASS = False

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
