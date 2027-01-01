# bkwebapp (dashboard)

A personal-finance dashboard built with [Dash](https://dash.plotly.com/). It aggregates bank, brokerage, pension and crypto account data (prepared by `bkanalysis`, in this repo) and presents an interactive view, by year or over any period, of wealth, spending, capital gains and saving rate.

It was the separate repo [AccountReportingWebapp](https://github.com/DeadEntropy/AccountReportingWebapp), merged here with its full history: `git log --follow bkwebapp/<file>` reaches back past the merge, and its tag `v1.0.0` is `webapp-v1.0.0`.

The app is designed to run as a Docker container on a home server and to read **pregenerated** data files, so no bank files are parsed and no market data is downloaded at runtime.

## Features

The dashboard is organised in four tabs, driven by a period selector: a year, the last months or years, all the history, or custom dates (`period.py`):

1. **Wealth** — cards for total wealth and its change, the saving rate with and without bonus, received salary, capital gain, total spending, and tax refunds & other; a wealth time series with notable-transaction annotations, and what it would be with the salary (bonus included) and the spending only, from the same opening balance (hidden until clicked in the legend); a breakdown by account type; and an income/spending waterfall, with or without the market gains. When the transfers between accounts don't net to zero, a warning lists those without their other side.
2. **Spending** — a sunburst of all spending by category, plus a monthly bar chart and a top-items table for the selected category.
3. **Investments** — capital gain per asset with start value and yearly return; clicking a row plots the asset's quantity, price and value evolution.
4. **Saving Rate** — the rate over the last years with the share of the salary each group of spending takes (groups in `defaults.py`), and what explains the change against the years picked, by category and sub-category. Below, the salary (without bonus) and the spending by category, month by month. Saving rate = (salary - spending) / salary, in the reporting currency; tax, dividends, one-off income and share purchases stay out of it. For a year in progress, the explanation (and the hover of the Saving Rate card) uses the same period of the other years; the history shows full past years. The rate is always by year: any other period shows its years, up to its last one; the monthly chart shows the period itself.

## How it works

```
bank/broker CSV exports ──> bkanalysis (AccountReporting) ──> data_manager.csv
yahoo finance / files   ──> bkanalysis MarketManager      ──> data_market.csv (+ _asset_map.csv)
                                                                  │
                                              DATA_PATH (default /data)
                                                                  │
                              bkwebapp.app (Dash) ── managers from bkanalysis
```

- `app.py` — `create_app()` loads the data, builds the layout (a function: rebuilt on each page load, from the data loaded then) and registers the callbacks; `main()` (the `bkwebapp` console script) serves it on `0.0.0.0:$PORT` (default 8050) and starts the data watcher.
- `data_source.py` — the loaded data (`Snapshot`: the managers and their caches) and its reload when the pipeline writes a new build (see "New data" below).
- `app_initialisation.py` — reads `config.ini` (at `config/config.ini`, under `BK_DATA_ROOT` when it's set), loads `data_manager.csv`, `data_market.csv` and `data_market_asset_map.csv` from `DATA_PATH` and builds the `DataManager`, `MarketManager`, `TransformationManager` and `FigureManager`.
- `callbacks.py` — Dash callbacks that update each tab when the period/category selection changes, and the data-status line.
- `period.py` — the period selected: its dates, its label, and the earlier period it is compared with.
- `tabs.py` — layout of the content of each tab.
- `layouts/` — title, data-status line, control panel and tab container layout.
- `budget.py`, `tablet.py`, `tablet.html` — the page for a wall tablet at `/tablet` (see "Tablet page" below).
- `defaults.py` — display settings: first year and presets of the period selector, default category, which salary class to use.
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

### New data

The dashboard picks up each new build of the pipeline without a restart. Every `DATA_CHECK_SECONDS` (default 60; `0`
turns it off) a background thread compares the modification times of `status.json` and the data files with those it
loaded, one `stat` per file. When the pipeline has finished a build (`status.json` written last, no data file newer
than it), the new files are loaded to the side, checked not to have changed while loading, and then replace the
current data in one step; a load that fails keeps the current data (logged) until the files change again. Without
`status.json` (a manual copy, an older pipeline, a build that stopped before the end) the files are loaded once they
have been unchanged for 10 minutes, marked *unconfirmed*. The contract with the pipeline: `bkfeed/DESIGN.md`, "For a
reader".

Open pages aren't redrawn under the user: their next selection already uses the new data. Under the title, a line
shows the last transaction date, the prices' last date and when the build ran (in the server's time zone, `TZ`); it
flags unconfirmed data and prices the last build couldn't update, and, when newer data was loaded since the page
was, offers to reload the page (checked every 2 minutes).

A reload costs a few seconds of CPU and, briefly, the memory of two copies of the data.

### Tablet page

`/tablet` is a light page for a wall tablet (made for 1280×800, either way up), without the dashboard's menus: what is
left of the month's budget, the saving rate (the dashboard's own), and a few categories. It asks for new figures every
5 minutes (`/tablet/data`, JSON) and keeps the last ones if the dashboard doesn't answer.

The budget is personal, so it is outside the repo: three JSON files in one folder, read at each request. `BUDGET_PATH`
(default `/budget/budget.json`) is the first one; the two others are next to it. Without them the page says so and the
dashboard works as usual.

`budget.json`: the amounts, by `FullType` and `FullSubType` (`""`: no sub-type). `months`: when it falls (12 weights; the
same every month without it).

```json
{
  "year": 2031,
  "budget": {
    "Car": {"Insurance": {"yearly": 1200, "months": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]}, "Fuel": {"yearly": 600}},
    "Food": {"Grocery": {"yearly": 2400}},
    "Entertainment": {"Cultural": {"yearly": 1200}},
    "Travel": {"Flight": {"yearly": 2400}, "Hotel": {"yearly": 1200}}
  }
}
```

`budget_dashboard.json`: the lines, each adding up the amounts and the spending of what it matches, and what the page shows.
`match`: `FullType|FullSubType`, `FullType|*` for the rest of a type, or `*` for all the rest (one line must have it).

```json
{
  "rates_to_usd": {"USD": 1},
  "lines": {
    "Insurance": {"match": ["Car|Insurance"]},
    "Groceries": {"match": ["Food|Grocery"]},
    "Fun": {"match": ["Entertainment|*"]},
    "Holidays": {"match": ["Travel|*"]},
    "Rest": {"match": ["*"]}
  },
  "screen": {
    "bills": ["Insurance"],
    "month": [{"line": "Fun", "label": "Going out"}, {"line": "Groceries", "set_aside": true}],
    "year": [{"line": "Holidays"}]
  }
}
```

`income.json`: the savings target, for the same year. The page uses nothing else from it.

```json
{"year": 2031, "target": {"saving_rate": 0.2, "lowest_rate": 0.1}}
```

- The month's budget covers every line, in three parts: already spent, guaranteed but still to come, and what is left.
- `screen.bills` are set aside at 1/12 of their year, whenever they are really paid. Lines with `set_aside` are too, but
  going over their budget lowers what is left.
- The other lines of `screen.month`: what goes over is taken off that line's later months; what isn't spent is saved.
- `last_year` (a line of `screen.month` or `screen.year`) marks a line to cut back: what it cost the year before, more than
  its budget. The page shows the goal ("20% less than 2030") under these lines. Those of the month are also large, with
  the month's other lines in one row below.
- A refund counts in the month of its purchase (same shop and line, up to 120 days before).

## Running with Docker

The image `deadentropy/account_reporting_ui` is built from the repo root with `Dockerfile.webapp` (see `BUILD_HELP`). It holds code only: mount the config and the data, read-only.

```bash
docker build -f Dockerfile.webapp -t account_reporting_ui .
docker run -p 127.0.0.1:8050:8050 --read-only --tmpfs /tmp \
  -v /path/to/root/config:/finance/config:ro -v /path/to/root/output:/finance/output:ro account_reporting_ui
```

For the tablet page, add `-v /path/to/budget/folder:/budget:ro`.

`BK_DATA_ROOT=/finance` and `DATA_PATH=/finance/output` are the image's defaults. Set `TZ` (e.g.
`-e TZ=America/New_York`) for the build time to show in local time. The dashboard has no
authentication: publish the port on loopback as above, or behind an authenticating reverse proxy, never on all
interfaces.

## Tests

In `tests/webapp/` (see `TESTING.md`): `test_app_smoke.py` builds the app over synthetic data and runs every callback; `test_callbacks.py` covers the date and category helpers; `test_data_source.py` the reload of new data and the data-status line; `test_tablet.py` the tablet page. `test_core.py` and `test_salary.py` are marked `integration`: they read the real data and are skipped without it (CI):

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
- `DATA_CHECK_SECONDS` (default 60, `0`: never): how often to check for a new build (see "New data").
- `config.ini` is read once, at startup: a change to it (e.g. `[Salary]`) needs a restart.
