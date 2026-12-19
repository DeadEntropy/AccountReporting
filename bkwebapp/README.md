# bkwebapp (dashboard)

A personal-finance dashboard built with [Dash](https://dash.plotly.com/). It aggregates bank, brokerage, pension and crypto account data (prepared by `bkanalysis`, in this repo) and presents an interactive year-by-year view of wealth, spending, capital gains and saving rate.

It was the separate repo [AccountReportingWebapp](https://github.com/DeadEntropy/AccountReportingWebapp), merged here with its full history: `git log --follow bkwebapp/<file>` reaches back past the merge, and its tag `v1.0.0` is `webapp-v1.0.0`.

The app is designed to run as a Docker container on a home server and to read **pregenerated** data files, so no bank files are parsed and no market data is downloaded at runtime.

## Features

The dashboard is organised in four tabs, driven by a year selector, a category selector and a "Capital Gain" toggle:

1. **Wealth Breakdown** — total wealth, year-on-year change, received/outstanding salary, capital gain and total spending cards; a wealth time series with notable-transaction annotations; a breakdown by account type; and an income/spending waterfall.
2. **Spending Details** — a sunburst of all spending by category, plus a monthly bar chart and a top-items table for the selected category.
3. **Capital PnL Breakdown** — capital gain per asset with start value and yearly return; clicking a row plots the asset's quantity, price and value evolution.
4. **Saving Rate** — annual and monthly saving-rate gauges and a monthly income-vs-expenses chart.

## How it works

```
bank/broker CSV exports ──> bkanalysis (AccountReporting) ──> data_manager.csv
yahoo finance / files   ──> bkanalysis MarketManager      ──> data_market.csv (+ _asset_map.csv)
                                                                  │
                                              DATA_PATH (default /data)
                                                                  │
                              bkwebapp.app (Dash) ── managers from bkanalysis
```

- `app.py` — `create_app()` initialises the managers, builds the layout and registers the callbacks; `main()` (the `bkwebapp` console script) serves it on `0.0.0.0:$PORT` (default 8050).
- `app_initialisation.py` — reads `config.ini` (at `config/config.ini`, under `BK_DATA_ROOT` when it's set), loads `data_manager.csv`, `data_market.csv` and `data_market_asset_map.csv` from `DATA_PATH` and builds the `DataManager`, `MarketManager`, `TransformationManager` and `FigureManager`.
- `callbacks.py` — Dash callbacks that update each tab when the year/category selection changes.
- `tabs.py` — layout of the content of each tab.
- `layouts/` — title, control panel and tab container layout.
- `defaults.py` — display settings: year range, income types, default category, which salary class to use.
- `salary_settings.py` — reads the salary settings (which payroll labels belong to which employer) from the `[Salary]` section of `config.ini`; they are personal, so they are never in the code.
- `config.ini` — the `bkanalysis` configuration (account formats, mappings, market sources) and the dashboard's `[Salary]` section: the data root's, mounted at runtime, never in the image.

### Generating the input data

The input CSVs are written daily by the pipeline (`bkfeed build`, see `bkfeed/DESIGN.md`), or by hand with `bkanalysis` (see `notebooks/run_data_manager.ipynb`):

```python
from bkanalysis.managers import DataManager, MarketManager

data_manager = DataManager()
data_manager.load_data_from_disk()       # parses the raw bank files
data_manager.to_disk("data_manager.csv")

market_manager = MarketManager("USD")
market_manager.load_prices(data_manager) # downloads market prices
market_manager.to_disk("data_market.csv")
```

Copy the resulting `data_manager.csv`, `data_market.csv` and `data_market_asset_map.csv` to the folder pointed to by `DATA_PATH`.

## Running locally

```bash
pip install -e .[webapp]            # from the repo root
export BK_DATA_ROOT=/path/to/root   # holds config/config.ini (or run where ./config/config.ini is)
export DATA_PATH=/path/to/output    # holds data_manager.csv and data_market.csv; default /data
bkwebapp                            # PORT=8051 bkwebapp to use another port
```

Then open http://localhost:8050.

## Running with Docker

The image `deadentropy/account_reporting_ui` is built from the repo root with `Dockerfile.webapp` (see `BUILD_HELP`). It holds code only: mount the config and the data, read-only.

```bash
docker build -f Dockerfile.webapp -t account_reporting_ui .
docker run -p 127.0.0.1:8050:8050 --read-only --tmpfs /tmp \
  -v /path/to/root/config:/finance/config:ro -v /path/to/root/output:/finance/output:ro account_reporting_ui
```

`BK_DATA_ROOT=/finance` and `DATA_PATH=/finance/output` are the image's defaults. The dashboard has no
authentication: publish the port on loopback as above, or behind an authenticating reverse proxy, never on all
interfaces.

## Tests

In `tests/webapp/` (see `TESTING.md`): `test_app_smoke.py` builds the app over synthetic data and runs every callback; `test_callbacks.py` covers the date and category helpers. `test_core.py` and `test_salary.py` are marked `integration`: they read the real data and are skipped without it (CI):

```bash
BK_DATA_ROOT=/path/to/root DATA_PATH=/path/to/root/output pytest tests/webapp
```

`python -m bkwebapp.performance_testing` profiles a tab callback with `cProfile` and dumps a `.prof` file for analysis.

## Configuration notes

- The reporting currency is set in `app.py` (`REF_CURRENCY = "USD"`).
- The salary groups live in the `[Salary]` section of `config.ini` and must be kept up to date when an employer or a
  payroll label changes; the year range follows the clock. Without the section every payroll is counted under
  "Other Payrolls". Values are Python literals (the format is documented in `salary_settings.py`):

  ```ini
  [Salary]
  employers = {"EMPLOYER_A": {"base_salary": None, "payrolls": ["EMPLOYER A PAYROLL"]}}
  exclude = []
  ```
- `USE_DARK_MODE=1` switches to the dark theme.
