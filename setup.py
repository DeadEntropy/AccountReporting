from setuptools import setup, find_packages

setup(
    name="bkanalysis",
    version="0.3",
    description="A module to aggregate and analyse bank accounts",
    packages=find_packages(),
    url="https://github.com/DeadEntropy/AccountReporting",
    install_requires=[
        "pandas>=3.0",
        "numpy",
        "matplotlib",
        "plotly>=6.1.2",  # imported by bkanalysis.managers (FigureManager) and bkanalysis.ui
        "mortgage",
        "yfinance>=1.6.0",
        "yahooquery>=2.4.1",
        "cachetools",
    ],  # external packages as dependencies
    # bkfeed (Plaid fetch) only: pip install .[feed]. The dashboard image doesn't need it.
    extras_require={
        "feed": ["plaid-python>=48.2,<49", "python-dotenv>=1.0", "tzdata"],  # tzdata: the slim image has no time zones
    },
    entry_points={"console_scripts": ["bkfeed=bkfeed.cli:main"]},
)
