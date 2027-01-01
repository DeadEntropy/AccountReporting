# AccountReporting (`bkanalysis`)

A Python package to aggregate personal bank, brokerage, pension and crypto account data from heterogeneous CSV exports, harmonize it into a single transaction format, enrich it with market prices, and produce statistics and interactive plots to monitor a personal financial situation.

It is the engine behind `bkwebapp`, the Dash dashboard in this repo (see [bkwebapp/README.md](bkwebapp/README.md)), and can also be used directly from notebooks (see `notebooks/`).

## Installation

```bash
pip install git+https://github.com/DeadEntropy/AccountReporting
```

Dependencies are listed once, in `setup.py`. Extras: `[feed]` for `bkfeed` (Plaid), `[amazon]` for `bkamazon` (Amazon purchase history, see [bkamazon/DESIGN.md](bkamazon/DESIGN.md)), `[webapp]` for `bkwebapp` (Dash), `[test]`
for the test suite (includes `[feed]`, `[amazon]` and `[webapp]`; `pip install -e .[test]`, as CI does), `[notebook]` for plotly figures in Jupyter.

## Configuration

The package is driven by a configuration file which specifies where to load the data from, the expected columns of each institution's export, the mapping files used to categorise transactions, and the market data sources. By default the package looks for the configuration in `config/config.ini` (relative to the working directory).

Key sections:

- `[IO]` — input folder (`folder_lake`) and output paths.
- `[Mapping]` — paths to the memo/type/subtype/master-type mapping CSVs used to categorise transactions.
- `[Market]` — instrument-to-source overrides (Yahoo Finance, file, hardcoded, Nutmeg) and instruments to preload.
- One section per institution (e.g. `[Barclays]`, `[Revolut]`, `[Citi]`, `[Fidelity]`...) describing the expected columns and account metadata. About 30 institution formats are supported (see `bkanalysis/transforms/account_transforms/`).

### Data root (`BK_DATA_ROOT`)

When the environment variable `BK_DATA_ROOT` is set, every **relative** path in the configuration is relative to it, and so is the default location of the configuration itself (`<root>/config/config.ini`). One `config.ini` written with relative paths then works on every machine and in every container, each process only setting where the data is:

```ini
[IO]
folder_lake = input/statements
[Mapping]
path_map = input/mapping/MemoMapping.csv
```

Absolute paths are used as written, and without `BK_DATA_ROOT` nothing changes (relative paths are relative to the working directory). This covers `[IO] folder_lake` and the `[Mapping]` paths (after joining their section's `folder_root`, if any), the other `[IO]` paths (`path_aggregated`, `path_processed`, `path_last_updated`, which don't use `folder_root`), `[Nutmeg] path_activity`, the `FILE` sources of `[Market] source_map` and `[Plaid] folder`.

A data root holds `input/`, `config/` and `output/`. To make a disposable copy for development or tests:

```bash
python -m bkanalysis.clone <data root> <new folder>      # then run with BK_DATA_ROOT=<new folder>
```

It copies those three folders and nothing else, only reads the source, and refuses a target that overlaps the source or isn't empty (`--replace` replaces an earlier clone, never another folder).

The copy is only isolated from the source if the cloned `config.ini` uses relative paths that stay inside the root (no absolute paths, no `..`): the tool warns about any that don't. It also refuses links inside the source that point outside it or loop back, and reports, without touching, folders left by an interrupted run (`.<name>.old-…`, `.<name>.partial-…`).

## How the pipeline works

1. **Load** — `transforms.master_transform.Loader` scans the data lake folder and dispatches each file to the institution-specific transform that recognises its columns; everything is normalised to a common schema (`Date, Account, Amount, Subcategory, Memo, Currency, AccountType, SourceFile`). When the config has a `[Plaid]` section, `DataManager` also loads the raw Plaid files (see below) and adds, per account, only the transactions dated after its last statement row: the statements stay the source of truth.
2. **Process** — `process.process.Process` cleans the memos, maps them to categories (Type / SubType / MasterType plus their "Full" display names), applies manual overrides, and pairs up offsetting intra-account transfers (`process.iat_identification`). With an `[Amazon]` section in the config, each Amazon charge is also reversed and replaced by what was bought, from the files `bkamazon` pulls, without changing any total or date (`process.amazon_split`: rules and settings). With a `[BusinessExpenses]` section, the charges listed as claimed from an employer get a type of their own (`process.business_expenses`: file format and settings). A memo with no row in the memo mapping is looked up by its *key*, the memo without its changing parts (references, dates, store numbers…), learned from the existing rows when they agree. By default (`interactive=True`, the notebooks) a memo still unknown is asked at the keyboard and the answers are saved to the mapping files; an empty answer (Enter, or Esc in VS Code) skips the question for this run and saves nothing. `DataManager(interactive=False)` is the unattended mode: no prompt, mapping files never written, unknown memos keep their cleaned text with an empty Type and are listed in `DataManager.unmapped`, and a statement file that fails to load stops the build instead of being left out.
3. **Price** — `managers.MarketManager` resolves each asset to a market symbol, loads price histories (Yahoo Finance via `yfinance`, files, or hardcoded values) and converts everything into a reference currency.
4. **Analyse** — `managers.TransformationManager` and `managers.FigureManager` compute values by asset, flows, category breakdowns, capital gains and saving rates, and build the Plotly figures used by the webapp.

### Scripted transactions (`scripts.json`)

A JSON file in the data lake can add transactions no bank statement has. Each named entry has `account_name`, `account_type`, `subcategory`, `memo`, `currency`, `amount` and a `freq`:

- **`Monthly`** — `amount` on every month from `start_date` up to, not including, `end_date`.
- **`Single`** — `amount` once, on `start_date`.
- **`Amortized`** — spreads a bill paid once over several months:

```json
{
  "HomeInsurance2025": {
    "freq": "Amortized",
    "account_name": "Prepaid - Insurance",
    "amount": 1200.00,
    "payment_date": "15-Mar-2025",
    "months": 12,
    "memo": "ACME INSURANCE",
    "subcategory": "Amortization",
    "account_type": "illiquid",
    "currency": "USD"
  }
}
```

`amount` is the bill's total, positive (negative for money received once, e.g. a pension rollover: every sign below is then reversed, and the months are income). The entry creates `+amount` in the virtual account on `payment_date`, which cancels the real payment (left as it is in the bank statement), then `months` monthly costs that add up exactly to the bill. Optional: `start_date`, the first cost (default `payment_date`; it may be earlier, the virtual account is then negative until the bill is paid), and `payment_memo`, the memo of the `+amount` row when the payment's category isn't the cost's (default `memo`). The payment and the `+amount` row need the same category to cancel out: the build logs a warning, naming the entry, when it finds no payment of that amount within a week of `payment_date`, or finds it in another category (`DataManager` only: the older `ui.load_transactions` doesn't check).

Dates are written `15-Mar-2025`. Monthly rows dated after today are left out until their day comes.

## High-level use (managers API)

```python
from datetime import datetime
from bkanalysis.managers import DataManager, MarketManager, TransformationManager, FigureManager

data_manager = DataManager()
data_manager.load_data_from_disk()          # parse the raw files from the data lake

market_manager = MarketManager("USD")
market_manager.load_prices(data_manager)    # download/load market prices

transformation_manager = TransformationManager(data_manager, market_manager)
figure_manager = FigureManager(transformation_manager)

fig = figure_manager.get_figure_timeseries(date_range=[datetime(2025, 1, 1), datetime(2025, 12, 31)])
fig.show()
```

Both `DataManager` and `MarketManager` support `to_disk()` / `load_pregenerated_data()`, so the expensive parsing and market-data steps can be done once (e.g. in `notebooks/run_data_manager.ipynb`) and the results served to the webapp as plain CSVs.

## Modules

| Module | Purpose |
|---|---|
| `transforms` | Per-institution CSV loaders and the master loader that dispatches files; `transforms/plaid/` reads the raw Plaid files and merges them with the statements. |
| `process` | Memo cleaning, category mapping, overrides, intra-account-transfer identification. |
| `managers` | Modern API: `DataManager`, `MarketManager`, `TransformationManager` (+ cache variant), `FigureManager`. |
| `market` | Market data loading (Yahoo Finance, files, hardcoded, Nutmeg) and FX conversion. |
| `salary` | Salary tracking across multiple payrolls, including outstanding/carried-over salary. |
| `projection` | Wealth projection with growth/volatility scenarios and uncertainty bands. |
| `tax` | Nutmeg-specific capital-gain helpers. |
| `ui` | Legacy plotting API kept for the notebooks (`ui.py`). New code should use `managers`. |

## Live bank feed (`bkfeed`)

`bkfeed/` is a separate top-level package that pulls transactions from Plaid (transactions product only, read-only) on a schedule and stores the raw responses as append-only files; it is the only part that holds Plaid credentials, and `bkanalysis` never imports it. Its commands (`fetch`, `status`, `reauth`, `refresh`, `build`, `serve`), configuration and container setup are described in [bkfeed/DESIGN.md](bkfeed/DESIGN.md). `bkfeed build` (and `refresh`, when `[bkfeed] build = true`) runs the unattended `DataManager` on the statements and the raw Plaid files and writes `data_manager.csv` plus `unmapped_memos.csv`, the memos still to map in the next interactive run, then the prices up to today (`data_market.csv`, through Yahoo Finance), which the dashboard needs to value anything after the previous price file's last date, and last `status.json`, replaced once all of them are in place (what the dashboard watches). Install with `pip install .[feed]`.

## Dashboard (`bkwebapp`)

`bkwebapp/` is the Dash dashboard over the files the pipeline writes (`data_manager.csv`, `data_market.csv`): wealth,
spending, capital gain and saving rate by year. It was the separate repo AccountReportingWebapp, merged here with its
history (`git log --follow bkwebapp/…`; its tag `v1.0.0` is `webapp-v1.0.0`). Run it with `bkwebapp` after
`pip install .[webapp]`; it's deployed as the `deadentropy/account_reporting_ui` image, built from `Dockerfile.webapp`.
See [bkwebapp/README.md](bkwebapp/README.md).

## Docker images

Two images are built from this repo, both from the repo root and both code-only (config, secrets and data are mounted):

| Image | Dockerfile | Contents |
|---|---|---|
| `deadentropy/account_reporting_pipeline` | `Dockerfile` (+ `.dockerignore`) | `bkfeed` + `bkanalysis` |
| `deadentropy/account_reporting_ui` | `Dockerfile.webapp` (+ `Dockerfile.webapp.dockerignore`) | `bkwebapp` + `bkanalysis` |

Commands in [BUILD_HELP](BUILD_HELP).

## Tests

```bash
pip install -e .[test]
pytest tests/
```

See [TESTING.md](TESTING.md) for running a subset, coverage, the test layout and fixtures. External market-data and Plaid calls are mocked in the test suite.
