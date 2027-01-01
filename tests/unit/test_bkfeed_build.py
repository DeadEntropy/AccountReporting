"""The build step of bkfeed (build.py) and how refresh, the CLI and the scheduler report it. Made-up data."""

import datetime as dt
import json
import logging

import pandas as pd
import pytest

from bkanalysis.config import config_helper
from bkanalysis.managers.market_manager import MarketManager
from bkfeed import build, cli, raw_files_handler, refresh, scheduler
from bkfeed import config as bkconfig
from bkfeed.config import Connection, Settings
from tests.unit import test_plaid_merge as merge_tests

# the merge tests' fixtures: a lake with one statement and a Plaid folder (<tmp>/plaid/production, two connections)
lake_config = merge_tests.lake_config
plaid_folder = merge_tests.plaid_folder
STATEMENT_HEADER = merge_tests.STATEMENT_HEADER


@pytest.fixture(autouse=True)
def _no_data_root(monkeypatch):
    monkeypatch.delenv("BK_DATA_ROOT", raising=False)


PRICE_CALLS = []


def fake_load_prices(self, data_manager):
    """MarketManager.load_prices without Yahoo Finance: price 1.0 for each of the dataset's assets, to 2026-11-05."""
    PRICE_CALLS.append((self.ref_currency, len(data_manager.transactions)))
    assets = sorted(data_manager.transactions["Asset"].unique())
    dates = pd.date_range("2026-11-01", "2026-11-05")
    index = pd.MultiIndex.from_product([assets, dates], names=["AssetMapped", "Date"])
    self.prices = pd.DataFrame({"AssetPriceInRefCurrency": 1.0, "AssetPriceChangeInRefCurrency": 0.0}, index=index)
    self.asset_map = {a: a for a in assets}


@pytest.fixture(autouse=True)
def _no_network_prices(monkeypatch):
    PRICE_CALLS.clear()
    monkeypatch.setattr(MarketManager, "load_prices", fake_load_prices)


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "data").mkdir()
    return Settings(environment="production", connections={"bank-a": Connection("bank-a", None, True)},
                    plaid_path=tmp_path / "plaid", secrets_path=tmp_path / "secrets", data_path=tmp_path / "data",
                    build=True)


def _with(settings, **changes):
    return Settings(**{**settings.__dict__, **changes})


def outputs(settings):
    return sorted(p.name for p in settings.data_path.iterdir())


class TestBuild:
    def test_writes_the_dataset_and_an_empty_unmapped_list(self, settings, lake_config):
        result = build.build(settings, lake_config)
        assert outputs(settings) == ["data_manager.csv", "data_market.csv", "data_market_asset_map.csv",
                                     "status.json", "unmapped_memos.csv"]
        df = pd.read_csv(settings.data_path / "data_manager.csv")
        assert len(df) == result.rows == 4
        assert result.last_date == dt.date(2026, 11, 4)
        unmapped = pd.read_csv(settings.data_path / "unmapped_memos.csv")
        assert unmapped.empty and list(unmapped.columns) == build.UNMAPPED_COLUMNS
        assert (result.unmapped_transactions, result.unmapped_memos) == (0, 0)

    def test_lists_unmapped_memos_and_rewrites_the_list_each_time(self, settings, lake_config, tmp_path, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *a, **k: pytest.fail("prompted in an unattended build"))
        extra = tmp_path / "Lake" / "older.csv"
        extra.write_text(STATEMENT_HEADER + " ,01/10/2026,Bank A Credit 1234,-3.0,Card,UNKNOWN SHOP\n", encoding="utf-8")
        result = build.build(settings, lake_config)
        unmapped = pd.read_csv(settings.data_path / "unmapped_memos.csv")
        assert list(unmapped.MemoSimple) == ["UNKNOWN SHOP"]
        assert (result.unmapped_transactions, result.unmapped_memos) == (1, 1)
        assert "1 transaction(s) on 1 memo(s) need mapping (listed in unmapped_memos.csv)" in build.describe(result)

        extra.unlink()  # mapped since: the next build's list is empty, not the stale one
        build.build(settings, lake_config)
        assert pd.read_csv(settings.data_path / "unmapped_memos.csv").empty

    def test_splits_amazon_charges_and_lists_the_products_without_a_category(self, settings, lake_config, tmp_path):
        (tmp_path / "Lake" / "amazon.csv").write_text(
            STATEMENT_HEADER + " ,01/10/2026,Bank A Credit 1234,-30.0,Card,AMAZON\n", encoding="utf-8")
        folder = tmp_path / "amazon" / "alice"
        folder.mkdir(parents=True)
        (folder / "payments.json").write_text(json.dumps(
            {"payments": [{"date": "2026-10-01", "amount": -30.0, "last4": "1234", "orders": ["1"]}]}))
        items = [{"asin": "A1", "title": "Thing", "price": 20.0, "quantity": 1},
                 {"asin": "A2", "title": "New thing", "price": 10.0, "quantity": 1}]
        (folder / "orders.json").write_text(json.dumps({"orders": {"1": {"items": items, "shipments": []}}}))
        (tmp_path / "items.csv").write_text("Asin,Item,AmazonCategory\nA1,Thing,Toys\n")
        lake_config["Amazon"] = {"folder": str(tmp_path / "amazon"), "path_map_item": str(tmp_path / "items.csv"),
                                 "account_name": "Amazon", "account_type": "current"}
        build.build(settings, lake_config)
        df = pd.read_csv(settings.data_path / "data_manager.csv")
        added = df[df.Account == "Amazon"]
        assert dict(zip(added.MemoMapped, added.Quantity)) == {"AMAZON": 30, "AMAZON - TOYS": -20, "AMAZON - OTHER": -10}
        listed = pd.read_csv(settings.data_path / build.UNMAPPED_ITEMS_FILE)
        assert list(listed.columns) == ["Asin", "Item", "AmazonCategory"] and list(listed.Asin) == ["A2"]

    def test_the_rows_of_the_amazon_split_never_change_date(self, settings, lake_config, tmp_path):
        """A purchase and its refund, in a category of a type looked at for transfers."""
        (tmp_path / "Lake" / "amazon.csv").write_text(
            STATEMENT_HEADER + " ,01/10/2026,Bank A Credit 1234,-10.0,Card,AMAZON\n"
            + " ,05/10/2026,Bank A Credit 1234,10.0,Card,AMAZON\n", encoding="utf-8")
        folder = tmp_path / "amazon" / "alice"
        folder.mkdir(parents=True)
        (folder / "payments.json").write_text(json.dumps({"payments": [
            {"date": date, "amount": amount, "last4": "1234", "orders": ["1"]}
            for date, amount in (("2026-10-01", -10.0), ("2026-10-05", 10.0))]}))
        item = {"asin": "A1", "title": "Thing", "price": 10.0, "quantity": 1}
        (folder / "orders.json").write_text(json.dumps({"orders": {"1": {"items": [item], "shipments": []}}}))
        (tmp_path / "items.csv").write_text("Asin,Item,AmazonCategory\nA1,Thing,Toys\n")
        for key, row in (("path_map_type", {"Memo Mapped": "AMAZON - TOYS", "Type": "O", "SubType": ""}),
                         ("path_map_full_type", {"Type": "O", "FullType": "Others", "MasterType": "X"})):
            table = pd.read_csv(config_helper.get_path(lake_config["Mapping"], key))
            pd.concat([table, pd.DataFrame([row])]).to_csv(tmp_path / f"{key}.csv", index=False)
            lake_config["Mapping"][key] = str(tmp_path / f"{key}.csv")
        lake_config["Amazon"] = {"folder": str(tmp_path / "amazon"), "path_map_item": str(tmp_path / "items.csv"),
                                 "account_name": "Amazon", "account_type": "current"}
        build.build(settings, lake_config)
        df = pd.read_csv(settings.data_path / "data_manager.csv")
        added = df[df.Account == "Amazon"]
        assert set(added.FullType.dropna()) >= {"Others"} and len(added) == 4
        assert added.groupby("Date").Quantity.sum().to_dict() == {"2026-10-01": 0, "2026-10-05": 0}

    def test_gives_the_claimed_expenses_their_type_and_lists_the_claims_without_a_charge(self, settings, lake_config, tmp_path):
        (tmp_path / "Lake" / "trip.csv").write_text(
            STATEMENT_HEADER + " ,01/10/2026,Bank A Credit 1234,-30.0,Card,TAXI RIDE\n", encoding="utf-8")
        (tmp_path / "claims").mkdir()
        (tmp_path / "claims" / "claims.csv").write_text(
            "Trip,Charge date,Card,Amount\nT,2026-09-30,Bank A Credit 1234,30\nT,2026-09-30,Bank A Credit 1234,7\n")
        for key, row in (("path_map_full_type", {"Type": "BE", "FullType": "Business Expenses", "MasterType": "XI"}),
                         ("path_map_full_subtype", {"SubType": "BE", "FullSubType": "Business Expenses"}),
                         ("path_map_full_master_type", {"MasterType": "XI", "FullMasterType": "Ex. Income"})):
            table = pd.read_csv(config_helper.get_path(lake_config["Mapping"], key))
            pd.concat([table, pd.DataFrame([row])]).to_csv(tmp_path / f"{key}.csv", index=False)
            lake_config["Mapping"][key] = str(tmp_path / f"{key}.csv")
        lake_config["BusinessExpenses"] = {"folder": str(tmp_path / "claims"), "type": "BE", "subtype": "BE"}
        build.build(settings, lake_config)
        df = pd.read_csv(settings.data_path / "data_manager.csv")
        assert df[df.Type == "BE"][["Quantity", "FullType", "FullSubType", "FullMasterType"]].values.tolist() == [
            [-30.0, "Business Expenses", "Business Expenses", "Ex. Income"]]
        assert pd.read_csv(settings.data_path / build.UNMATCHED_EXPENSES_FILE).Amount.tolist() == [7]

    def test_holds_the_fetch_lock_from_reading_to_the_last_write(self, settings, lake_config, monkeypatch):
        from bkanalysis.managers.data_manager import DataManager

        seen = []

        def locked(step, original):
            def run(*args, **kwargs):
                with pytest.raises(raw_files_handler.FetchLockedError):
                    with raw_files_handler.fetch_lock(settings.plaid_path):
                        pass
                seen.append(step)
                return original(*args, **kwargs)
            return run

        monkeypatch.setattr(DataManager, "load_data_from_disk", locked("read", DataManager.load_data_from_disk))
        monkeypatch.setattr(DataManager, "to_disk", locked("write", DataManager.to_disk))
        monkeypatch.setattr(MarketManager, "to_disk", locked("prices", MarketManager.to_disk))
        monkeypatch.setattr(build, "_write_status", locked("status", build._write_status))
        build.build(settings, lake_config)
        assert seen == ["read", "write", "prices", "status"]
        with raw_files_handler.fetch_lock(settings.plaid_path):  # released afterwards
            pass

    def test_a_failed_dataset_write_leaves_the_previous_dataset(self, settings, lake_config, monkeypatch):
        from bkanalysis.managers.data_manager import DataManager

        (settings.data_path / "data_manager.csv").write_text("previous\n")

        def disk_full(dm, path):
            raise OSError("No space left on device")

        monkeypatch.setattr(DataManager, "to_disk", disk_full)
        with pytest.raises(OSError) as failure:
            build.build(settings, lake_config)
        assert (settings.data_path / "data_manager.csv").read_text() == "previous\n"
        assert "(data_manager.csv is unchanged)" in build.describe(failure.value)
        assert "status.json" not in outputs(settings)

    def test_rebuilds_the_prices_for_the_dataset_in_usd(self, settings, lake_config):
        result = build.build(settings, lake_config)
        assert PRICE_CALLS == [("USD", 4)]
        assert (result.prices.assets, result.prices.last_date) == (1, dt.date(2026, 11, 5))
        mm = MarketManager("USD")
        mm.load_pregenerated_data(str(settings.data_path / "data_market.csv"))  # what the dashboard reads
        assert len(mm.prices) == 5 and mm.asset_map
        assert build.describe(result).endswith("; prices for 1 asset(s) to 2026-11-05 -> data_market.csv")

    def test_a_price_failure_keeps_the_previous_prices_and_the_new_dataset(self, settings, lake_config, monkeypatch, capsys):
        build.build(settings, lake_config)
        before = {f: (settings.data_path / f).read_bytes() for f in ("data_market.csv", "data_market_asset_map.csv")}

        def offline(self, data_manager):
            raise ConnectionError("Yahoo Finance unreachable")

        monkeypatch.setattr(MarketManager, "load_prices", offline)
        result = build.build(settings, lake_config)  # doesn't raise: the dataset is written
        assert result.prices_failed and result.rows == 4
        assert {f: (settings.data_path / f).read_bytes() for f in before} == before
        line = build.describe(result)
        assert line.startswith("ok build: 4 rows") and "prices FAILED: ConnectionError" in line
        assert "(data_market.csv is unchanged)" in line
        assert cli._print_build(result) == 1 and "prices FAILED" in capsys.readouterr().err
        assert refresh.RefreshResult(fetches=[], build=result).build_failed
        status = read_status(settings)  # the dataset changed: readers must still see the new build
        assert status["prices"] == {"file": "data_market.csv", "ok": False, "assets": None, "last_date": None}
        assert status["dataset"]["rows"] == 4

    def test_every_build_downloads_fresh_prices(self, settings, lake_config, monkeypatch):
        from bkanalysis.market import market_prices

        seen = []
        monkeypatch.setattr(MarketManager, "load_prices", lambda self, dm: (
            seen.append(dict(market_prices.mem_cache_history)), fake_load_prices(self, dm)))
        market_prices.mem_cache_history["VTI 10y"] = "yesterday's download"  # what serve's last build left
        build.build(settings, lake_config)
        assert seen == [{}]

    def test_a_failed_price_sync_says_the_new_prices_may_be_in_place(self, settings, lake_config, monkeypatch):
        from bkanalysis.file_io import ReplacedNotSyncedError

        def replaced_not_synced(self, path):
            raise ReplacedNotSyncedError("syncing the folder failed")

        monkeypatch.setattr(MarketManager, "to_disk", replaced_not_synced)
        result = build.build(settings, lake_config)
        assert isinstance(result.prices, build.PricesNotSyncedError) and result.prices_failed
        line = build.describe(result)
        assert "the new data_market.csv may be in place but not on disk yet" in line and "is unchanged" not in line

    def test_a_failed_prices_write_puts_the_previous_asset_map_back(self, settings, lake_config, monkeypatch):
        build.build(settings, lake_config)
        files = ("data_market.csv", "data_market_asset_map.csv")
        before = {f: (settings.data_path / f).read_bytes() for f in files}
        from bkanalysis.managers import market_manager

        real_write = market_manager.write_csv_atomic

        def prices_disk_full(data, path, **kwargs):
            if path.endswith("data_market.csv"):
                raise OSError("disk full")
            return real_write(data, path, **kwargs)

        monkeypatch.setattr(market_manager, "write_csv_atomic", prices_disk_full)
        monkeypatch.setattr(MarketManager, "load_prices", lambda self, dm: (
            fake_load_prices(self, dm), self.asset_map.update({"NEW": "NEW.X"})))  # a changed map
        result = build.build(settings, lake_config)
        assert result.prices_failed and "(data_market.csv is unchanged)" in build.describe(result)
        assert {f: (settings.data_path / f).read_bytes() for f in files} == before

    def test_no_prices_at_all_is_a_price_failure(self, settings, lake_config, monkeypatch):
        monkeypatch.setattr(MarketManager, "load_prices", lambda self, dm: None)
        result = build.build(settings, lake_config)
        assert result.prices_failed and "no prices loaded" in build.describe(result)
        assert "data_market.csv" not in outputs(settings)

    def test_refuses_another_environment_folder(self, settings, lake_config):
        with pytest.raises(build.BuildError, match="refusing to build from another folder"):
            build.build(_with(settings, environment="sandbox"), lake_config)
        assert outputs(settings) == []

    def test_refuses_a_config_without_plaid_folder(self, settings, lake_config):
        lake_config.remove_section("Plaid")
        with pytest.raises(build.BuildError, match="no \\[Plaid\\] folder"):
            build.build(settings, lake_config)

    def test_refuses_a_missing_output_folder_without_creating_it(self, settings, lake_config, tmp_path):
        missing = tmp_path / "not-mounted"
        with pytest.raises(build.BuildError, match="doesn't exist"):
            build.build(_with(settings, data_path=missing), lake_config)
        assert not missing.exists()

    def test_a_statement_that_fails_to_load_stops_the_build(self, settings, lake_config, tmp_path):
        """Left out, its history would silently disappear from the dataset: the previous dataset is kept instead."""
        (settings.data_path / "data_manager.csv").write_text("previous\n")
        (tmp_path / "Lake" / "broken.csv").write_text("not,a,statement\n1,2,3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="1 statement file\\(s\\) failed to load: broken.csv"):
            build.build(settings, lake_config)
        assert outputs(settings) == ["data_manager.csv"]
        assert (settings.data_path / "data_manager.csv").read_text() == "previous\n"

    def test_a_failed_folder_sync_after_replacing_the_dataset_says_so(self, settings, lake_config, monkeypatch):
        from bkanalysis.file_io import ReplacedNotSyncedError
        from bkanalysis.managers.data_manager import DataManager

        def replaced_not_synced(dm, path):
            raise ReplacedNotSyncedError(5, "the file was replaced, but its folder couldn't be synced to disk", "/data")

        monkeypatch.setattr(DataManager, "to_disk", replaced_not_synced)
        with pytest.raises(build.DatasetNotSyncedError) as failure:
            build.build(settings, lake_config)
        line = build.describe(failure.value)
        assert "may not be on disk yet" in line and "is unchanged" not in line


def read_status(settings):
    return json.loads((settings.data_path / "status.json").read_text(encoding="utf-8"))


class TestStatusFile:
    def test_describes_the_build(self, settings, lake_config):
        result = build.build(settings, lake_config)
        assert result.status == settings.data_path / "status.json" and not result.failed
        status = read_status(settings)
        built_at = dt.datetime.fromisoformat(status.pop("built_at"))
        assert abs(dt.datetime.now(dt.timezone.utc) - built_at) < dt.timedelta(minutes=1)
        assert status == {
            "format": 1,
            "dataset": {"file": "data_manager.csv", "rows": 4, "last_date": "2026-11-04"},
            "prices": {"file": "data_market.csv", "ok": True, "assets": 1, "last_date": "2026-11-05"},
            "unmapped": {"file": "unmapped_memos.csv", "transactions": 0, "memos": 0},
        }

    def test_a_new_built_at_every_build(self, settings, lake_config, monkeypatch):
        times = iter([dt.datetime(2026, 12, 21, 10, 0, 43, tzinfo=dt.timezone.utc),
                      dt.datetime(2026, 12, 22, 10, 0, 41, tzinfo=dt.timezone.utc)])
        monkeypatch.setattr(build, "_now", lambda: next(times))
        build.build(settings, lake_config)
        first = read_status(settings)["built_at"]
        build.build(settings, lake_config)
        assert (first, read_status(settings)["built_at"]) == ("2026-12-21T10:00:43+00:00", "2026-12-22T10:00:41+00:00")

    def test_written_after_every_other_file(self, settings, lake_config):
        build.build(settings, lake_config)
        files = {p.name: p.stat().st_mtime_ns for p in settings.data_path.iterdir()}
        assert files.pop("status.json") >= max(files.values())

    def test_built_at_is_in_utc(self):
        doc = build.status_document(OK, dt.datetime(2026, 12, 21, 5, 0, 43, tzinfo=dt.timezone(dt.timedelta(hours=-5))))
        assert doc["built_at"] == "2026-12-21T10:00:43+00:00"

    def test_a_write_failure_keeps_the_dataset_and_fails_the_build(self, settings, lake_config, monkeypatch, capsys):
        def disk_full(text, path, **kwargs):
            raise OSError("No space left on device")

        monkeypatch.setattr("bkanalysis.file_io.write_text_atomic", disk_full)
        result = build.build(settings, lake_config)
        assert result.status_failed and result.failed and not result.prices_failed
        assert "status.json" not in outputs(settings) and "data_manager.csv" in outputs(settings)
        line = build.describe(result)
        assert line.startswith("ok build: 4 rows") and "status.json FAILED: OSError" in line
        assert cli._print_build(result) == 1 and "status.json FAILED" in capsys.readouterr().err
        assert refresh.RefreshResult(fetches=[], build=result).build_failed

    def test_a_failed_sync_after_replacing_it_is_not_a_failure(self, settings, lake_config, monkeypatch):
        from bkanalysis.file_io import ReplacedNotSyncedError

        def replaced_not_synced(text, path, **kwargs):
            raise ReplacedNotSyncedError(5, "the file was replaced, but its folder couldn't be synced to disk", "/data")

        monkeypatch.setattr("bkanalysis.file_io.write_text_atomic", replaced_not_synced)
        assert not build.build(settings, lake_config).failed


class TestBkanalysisConfig:
    def write(self, root, folder):
        (root / "config").mkdir(parents=True, exist_ok=True)
        (root / "config" / "config.ini").write_text(f"[Plaid]\nfolder = {folder}\n", encoding="utf-8")

    def test_found_under_the_data_root(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BK_DATA_ROOT", str(tmp_path))
        self.write(tmp_path, "input/plaid/production")
        s = Settings(environment="production", connections={}, plaid_path=tmp_path / "input" / "plaid",
                     secrets_path=tmp_path, data_path=tmp_path)
        assert build.load_bkanalysis_config(s)["Plaid"]["folder"] == "input/plaid/production"
        with pytest.raises(build.BuildError, match="refusing"):
            build.load_bkanalysis_config(_with(s, environment="sandbox"))

    def test_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BK_DATA_ROOT", str(tmp_path))
        s = Settings(environment="production", connections={}, plaid_path=tmp_path, secrets_path=tmp_path,
                     data_path=tmp_path)
        with pytest.raises(build.BuildError, match="No bkanalysis config"):
            build.load_bkanalysis_config(s)


class TestSetting:
    def load(self, tmp_path, text):
        path = tmp_path / "bkconfig.ini"
        path.write_text(text)
        return bkconfig.load(path)

    def test_off_by_default(self, tmp_path):
        assert self.load(tmp_path, "[bkfeed]\nenvironment = sandbox\n").build is False

    def test_on(self, tmp_path):
        assert self.load(tmp_path, "[bkfeed]\nbuild = true\n").build is True

    def test_invalid(self, tmp_path):
        with pytest.raises(bkconfig.ConfigError, match="build must be true or false"):
            self.load(tmp_path, "[bkfeed]\nbuild = sometimes\n")


FETCHES = [("bank-a", RuntimeError("bank down"))]
OK = build.BuildResult(rows=4, last_date=dt.date(2026, 11, 4), unmapped_transactions=0, unmapped_memos=0,
                       output=build.Path("/data/data_manager.csv"), unmapped_file=build.Path("/data/unmapped_memos.csv"))


class TestRefresh:
    def test_builds_after_the_fetch_even_if_a_connection_failed(self, settings, monkeypatch):
        calls = []
        monkeypatch.setattr(refresh.fetch, "fetch_many", lambda s: calls.append("fetch") or FETCHES)
        monkeypatch.setattr(refresh.build, "build", lambda s: calls.append("build") or OK)
        result = refresh.refresh(settings)
        assert calls == ["fetch", "build"]
        assert result.failed == ["bank-a"] and result.build is OK and not result.build_failed

    def test_build_off(self, settings, monkeypatch):
        monkeypatch.setattr(refresh.fetch, "fetch_many", lambda s: [])
        monkeypatch.setattr(refresh.build, "build", lambda s: pytest.fail("built with [bkfeed] build off"))
        assert refresh.refresh(_with(settings, build=False)).build is None

    def test_a_build_failure_is_returned(self, settings, monkeypatch):
        monkeypatch.setattr(refresh.fetch, "fetch_many", lambda s: [])

        def broken(s):
            raise build.BuildError("no config")

        monkeypatch.setattr(refresh.build, "build", broken)
        result = refresh.refresh(settings)
        assert result.build_failed and "FAILED build: BuildError: no config" in build.describe(result.build)

    def test_nothing_built_when_the_fetch_cannot_start(self, settings, monkeypatch):
        def locked(s):
            raise raw_files_handler.FetchLockedError("busy")

        monkeypatch.setattr(refresh.fetch, "fetch_many", locked)
        monkeypatch.setattr(refresh.build, "build", lambda s: pytest.fail("built without a fetch"))
        with pytest.raises(raw_files_handler.FetchLockedError):
            refresh.refresh(settings)


def test_scheduler_logs_the_build(settings, monkeypatch, caplog):
    monkeypatch.setattr(scheduler, "run_is_due", lambda s, now: True)
    monkeypatch.setattr(scheduler.refresh, "refresh",
                        lambda s: refresh.RefreshResult(fetches=[], build=build.BuildError("no config")))
    with caplog.at_level(logging.INFO, logger="bkfeed"):
        scheduler.refresh_if_due(settings, dt.datetime(2026, 12, 18, 12, tzinfo=dt.timezone.utc))
    assert any(r.levelno == logging.ERROR and "FAILED build: BuildError: no config" in r.message
               for r in caplog.records)


class TestCli:
    @pytest.fixture
    def config_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PLAID_PATH", str(tmp_path / "plaid"))
        monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
        path = tmp_path / "bkconfig.ini"
        path.write_text("[bkfeed]\nenvironment = production\nbuild = true\n[connection:bank-a]\n")
        return path

    def test_build_command(self, config_file, monkeypatch, capsys):
        monkeypatch.setattr(build, "build", lambda s: OK)
        assert cli.main(["--config", str(config_file), "build"]) == 0
        assert "ok build: 4 rows to 2026-11-04 -> /data/data_manager.csv" in capsys.readouterr().out

    def test_build_command_failure(self, config_file, monkeypatch, capsys):
        def broken(s):
            raise build.BuildError("no config")

        monkeypatch.setattr(build, "build", broken)
        assert cli.main(["--config", str(config_file), "build"]) == 1
        assert "FAILED build: BuildError: no config" in capsys.readouterr().err

    def test_refresh_reports_the_build(self, config_file, monkeypatch, capsys):
        monkeypatch.setattr(refresh, "refresh", lambda s: refresh.RefreshResult(fetches=[], build=OK))
        assert cli.main(["--config", str(config_file), "refresh"]) == 0
        assert "ok build: 4 rows" in capsys.readouterr().out
