# Salary: the employers and payroll labels are personal, so they are read from the [Salary] section of
# config.ini (see salary_settings.py). Only the choice of class is set here.
USE_LEGACY_SALARY_CLASS = False

# Period Dropdown: the presets {key: (label, months)}, all the history and custom dates, then the years from FIRST_YEAR to the year the page is built in (control_panel.py), which is also its default.
# Built with each page, not at import: a server running over New Year would otherwise leave the default outside.
FIRST_YEAR = 2014
PERIOD_PRESETS = {
    "6M": ("Last 6 months", 6),
    "1Y": ("Last 12 months", 12),
    "2Y": ("Last 2 years", 24),
    "5Y": ("Last 5 years", 60),
}

# Category Dropdown
DEFAULT_CATEGORY = "SubType: Grocery"
CATEGORY_MAP = {"MasterType": "FullType", "Type": "FullSubType", "SubType": "MemoMapped"}
THRESHOLD = 1000
# the levels of the category dropdown, in its order: {prefix of the category: heading}
CATEGORY_LEVELS = {"MasterType": "Groups", "Type": "Categories", "SubType": "Sub-categories"}

# How to show the FullTypes of the mappings (the others are shown as they are)
CATEGORY_NAMES = {
    " ": "Not categorised yet",  # payments whose memo is not mapped
    "ATM": "Cash withdrawals",
    "Capital Gain": "Dividends & realised gains",
    "Cloth & Decoration": "Shopping",
    "Equity Purchase": "Share purchases",
    "Exceptional Income": "One-off income",
    "Flat Capital": "Mortgage principal",
    "House Improvement Costs": "House works",
    "Others": "Everything else",
    "Rent/Mortgage": "Rent & mortgage interest",
    "Tax": "Tax & refunds",
    "Work Bill": "Work expenses",
}

# How to show the account types of the config
ACCOUNT_TYPE_NAMES = {
    "flat": "Property",
    "liquid": "Liquid investments",
    "illiquid": "Illiquid assets",
    "pension": "Pensions",
    "saving": "Savings accounts",
    "current": "Current accounts",
    "business": "Business accounts",
    "credit": "Credit cards & loans",
    "mortgage": "Mortgage",
    "auto": "Car",
}

# Reporting Currency
REF_CURRENCY = "USD"

# Saving Rate tab: how many years to show, and the spending groups that explain the rate ({name: FullTypes};
# the other FullTypes go to "Others"). "Flat Capital" is the mortgage principal: it offsets the mortgage payments.
SAVING_RATE_YEARS = 8
SAVING_RATE_GROUPS = {
    "Home": ["Rent/Mortgage", "Flat Capital", "Property Tax", "Service Charge", "Flat Living Cost"],
    "House works": ["House Improvement Costs"],
    "Bills": ["Bills"],
    "School": ["School"],
    "Food": ["Food"],
    "Shopping": ["Cloth & Decoration"],
    "Entertainment": ["Entertainment"],
    "Travel": ["Travel"],
    "Car": ["Car"],
    "Cash withdrawals": ["ATM"],
}
