from setuptools import setup, find_packages

# bkfeed (Plaid fetch) only. tzdata: the slim image has no time zones
FEED = ["plaid-python>=48.2,<49", "python-dotenv>=1.0", "tzdata"]
# bkwebapp (the Dash dashboard) only
WEBAPP = ["dash>=3.0,<5", "dash-bootstrap-components>=2.0,<3"]

setup(
    name="bkanalysis",
    version="0.3",
    description="A module to aggregate and analyse bank accounts",
    packages=find_packages(),
    package_data={"bkwebapp": ["tablet.html"]},
    url="https://github.com/DeadEntropy/AccountReporting",
    install_requires=[
        "pandas>=3.0",
        "numpy>=1.23.5",
        "matplotlib>=3.6.2",
        "plotly>=6.1.2",  # imported by bkanalysis.managers (FigureManager) and bkanalysis.ui
        "mortgage",
        "yfinance>=1.6.0",
        "requests>=2.31.0",
        "cachetools>=5.2.0",
    ],  # external packages as dependencies: the only list of them (no requirements.txt)
    extras_require={
        "feed": FEED,  # pip install .[feed]. The dashboard image doesn't need it.
        "webapp": WEBAPP,  # pip install .[webapp]. The pipeline image doesn't need it.
        "test": ["pytest>=7.0.0", "pytest-cov>=4.0.0"] + FEED + WEBAPP,  # the suite covers bkfeed and bkwebapp; CI installs .[test]
        "notebook": ["nbformat>=4.2.0"],  # plotly figures in Jupyter
    },
    entry_points={"console_scripts": ["bkfeed=bkfeed.cli:main", "bkwebapp=bkwebapp.app:main"]},
)
