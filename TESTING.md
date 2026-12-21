# Testing AccountReporting

Unit tests for `bkanalysis` and `bkfeed`, run with pytest on made-up data: no real statement, no network, no Plaid
call (external market-data and Plaid calls are mocked).

## Running the tests

Install the package with its test extra (it includes the `bkfeed` dependencies, `[feed]`):

```bash
pip install -e .[test]
```

```bash
# Everything (about 860 tests, ~10 s)
pytest tests/

# One file, one class, one test
pytest tests/unit/test_process.py
pytest tests/unit/test_process.py::TestProcessMemoMapping
pytest tests/unit/test_process.py::TestProcessMemoMapping::test_map_memo_simple_mapping
```

While working on one module, run its test files only; run the whole suite before each commit.

Useful options: `-x` (stop at the first failure), `--lf` (only the tests that failed last time), `-l` (show local
variables in failures), `-s` (show prints), `-q` (one line per file; `pyproject.toml` turns on `-v` by default).

## Coverage

```bash
pytest --cov=bkanalysis --cov=bkfeed --cov=bkwebapp --cov-report=term-missing tests/
pytest --cov=bkanalysis --cov-report=html tests/     # then open htmlcov/index.html
```

Settings are in `pyproject.toml` (`[tool.coverage.*]`). It sets `fail_under = 75`, above today's coverage (about 63%
for `bkanalysis`, 71% with `bkfeed`), so a `--cov` run currently ends with a coverage failure even when every test
passes. CI doesn't measure coverage.

## Layout

- Test files: `tests/unit/test_*.py` (`bkanalysis`, `bkfeed`) and `tests/webapp/test_*.py` (`bkwebapp`); classes
  `Test*`; functions `test_*`.
- `tests/webapp/test_app_smoke.py` builds the whole dashboard over a small synthetic data set and runs every callback.
  `tests/webapp/test_data_source.py` covers the reload of new builds (made-up files, modification times set by hand,
  a fake clock: no waiting) and the data-status line.
  Tests marked `integration` in `tests/webapp/` read the real data and are skipped without it (CI); to run them, set
  `BK_DATA_ROOT` (where `config/config.ini` is) and `DATA_PATH` (where `data_manager.csv` is), read-only. The
  salary tests also need the `[Salary]` section of that config; they check that the figures are consistent, not the
  totals of the real data, which stay out of the repo.
- Test data: `tests/test_data/` (`Lake/`: one small export per institution; `Mapping/`: the mapping CSVs), read
  through the test config `tests/unit/config.ini`.
- Fixtures shared by all tests, in `tests/conftest.py`:
  - `config_path`, `config`: the test config file and its `ConfigParser`;
  - `master_transform_loader`: a `master_transform.Loader` on the test config;
  - `iat_identifier`: an `IatIdentification` on the test config;
  - `test_data_path`: the `tests/test_data` folder.
- Some test modules define fixtures that others reuse by importing them (e.g. `lake_config` and `plaid_folder` in
  `test_plaid_merge.py`: a temporary lake with one statement plus a Plaid folder).

## Writing tests

1. Test one behaviour per test, with a name that says what it checks, and a docstring when the name isn't enough.
2. Use the fixtures above and `tmp_path` for files: tests never touch real data or the user's folders.
3. Mock as little as possible: only external services (Yahoo Finance via `yfinance`, Plaid). When patching, patch
   where the object is *used*, not where it is defined.
4. Keyboard prompts: an unattended code path must never call `input()`; tests patch `builtins.input` to fail.
5. Compare DataFrames with `pd.testing.assert_frame_equal` (it checks dtypes and order too).

## Common issues

- **Config not found:** tests read `tests/unit/config.ini` through the `config` fixture; a test that builds its own
  config must not depend on `BK_DATA_ROOT` (unset it with `monkeypatch.delenv`).
- **Column mismatches:** each transform and `Process` checks its expected columns; the error message lists them.
- **A test passes alone but fails in the suite:** look for module-level state (class attributes, caches) changed by
  another test, and restore it with `monkeypatch`.

## CI

Every push and pull request to `master` runs `.github/workflows/python-package.yml` (Python 3.11): flake8 for syntax
errors and undefined names (`--select=E9,F63,F7,F82`), then the whole suite. Packages are installed with `uv` from
`setup.py` (`.[test]`).
