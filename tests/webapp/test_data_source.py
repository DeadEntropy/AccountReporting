"""bkwebapp.data_source: reloading the data when the pipeline writes a new build (the reader's rules in
bkfeed/DESIGN.md), and the data-status line. Made-up files; the managers are stand-ins."""

import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from bkwebapp import data_source
from bkwebapp.data_source import DataSource, fingerprint, is_signalled, read_status
from bkwebapp.layouts import data_status

OUTPUTS = data_source.OUTPUT_FILES
T0 = 1_766_300_000 * 10**9  # a modification time, in ns


def status_doc(prices_ok=True):
    return {"format": 1, "built_at": "2026-12-21T10:00:43+00:00",
            "dataset": {"file": "data_manager.csv", "rows": 2, "last_date": "2026-12-18"},
            "prices": {"file": "data_market.csv", "ok": prices_ok, "assets": 1, "last_date": "2026-12-21"},
            "unmapped": {"file": "unmapped_memos.csv", "transactions": 0, "memos": 0}}


class Folder:
    """The pipeline's output folder, with modification times set by hand (seconds after T0)."""

    def __init__(self, path):
        self.path = path
        self.content = 0

    def write(self, name, at, text=None):
        if text is None:
            self.content += 1
            text = f"content {self.content}\n"
        (self.path / name).write_text(text)
        os.utime(self.path / name, ns=(T0 + at * 10**9, T0 + at * 10**9))

    def build(self, at, prices_ok=True):
        """A finished build: the outputs, then status.json."""
        for name in OUTPUTS:
            self.write(name, at)
        self.write("status.json", at + 1, json.dumps(status_doc(prices_ok)))


@pytest.fixture
def folder(tmp_path):
    return Folder(tmp_path)


class Loader:
    """Stands in for initialize_managers: counts loads, can fail or run `during` (a build writing meanwhile)."""

    def __init__(self):
        self.loads = 0
        self.fail = None
        self.during = None

    def __call__(self):
        self.loads += 1
        if self.during:
            self.during()
        if self.fail:
            raise self.fail
        dates = pd.to_datetime(["2026-12-17", "2026-12-18"])
        prices = pd.DataFrame({"AssetPriceInRefCurrency": [1.0, 1.0]},
                              index=pd.MultiIndex.from_product([["USD"], pd.to_datetime(["2026-12-20", "2026-12-21"])],
                                                               names=["AssetMapped", "Date"]))
        tm = SimpleNamespace(data_manager=SimpleNamespace(transactions=pd.DataFrame({"Date": dates})),
                             market_manager=SimpleNamespace(prices=prices))
        return tm, SimpleNamespace(load=self.loads)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def loader():
    return Loader()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def source(folder, loader, clock):
    folder.build(at=0)
    src = DataSource(loader, str(folder.path), settle_seconds=600, clock=clock)
    src.load_initial()
    return src


class TestFingerprint:
    def test_a_finished_build_is_signalled(self, folder):
        folder.build(at=0)
        assert is_signalled(fingerprint(str(folder.path)))

    def test_an_output_newer_than_status_is_a_build_under_way(self, folder):
        folder.build(at=0)
        folder.write("data_manager.csv", at=5)
        assert not is_signalled(fingerprint(str(folder.path)))

    def test_no_status_file_is_no_signal(self, folder):
        for name in OUTPUTS:
            folder.write(name, at=0)
        assert not is_signalled(fingerprint(str(folder.path)))

    def test_a_missing_output_is_no_signal(self, folder):
        folder.build(at=0)
        (folder.path / "data_market.csv").unlink()
        fp = fingerprint(str(folder.path))
        assert fp["data_market.csv"] is None and not is_signalled(fp)


class TestReadStatus:
    def test_reads_it(self, folder):
        folder.build(at=0)
        assert read_status(str(folder.path)) == status_doc()

    @pytest.mark.parametrize("text", ["{not json", json.dumps({"format": 2}), json.dumps([1])])
    def test_ignores_what_it_cannot_read(self, folder, text):
        folder.write("status.json", at=0, text=text)
        assert read_status(str(folder.path)) is None

    def test_missing(self, folder):
        assert read_status(str(folder.path)) is None


class TestStartup:
    def test_loads_a_finished_build_as_confirmed(self, source, loader):
        snap = source.current
        assert (snap.version, snap.confirmed, loader.loads) == (1, True, 1)
        assert snap.status == status_doc()
        assert (str(snap.last_date), str(snap.prices_last_date)) == ("2026-12-18", "2026-12-21")

    def test_loads_unsignalled_files_as_they_are(self, folder, loader):
        for name in OUTPUTS:
            folder.write(name, at=0)
        snap = DataSource(loader, str(folder.path)).load_initial()
        assert snap.version == 1 and not snap.confirmed and snap.status is None

    def test_a_build_writing_meanwhile_is_retried_then_accepted(self, folder, loader):
        folder.build(at=0)
        loader.during = lambda: folder.write("data_manager.csv", at=10 + loader.loads)
        snap = DataSource(loader, str(folder.path)).load_initial(attempts=3)
        assert loader.loads == 4 and snap is not None  # 3 attempts, then one kept as it is
        assert not snap.confirmed

    def test_the_last_startup_attempt_is_unconfirmed_if_the_files_changed(self, folder, loader):
        """Loads 1-3 see a build writing (the 3rd ends with it finished); the last, accepted as it is, starts on that
        finished build but the next one writes during it: it must not be shown as confirmed."""
        folder.build(at=0)
        steps = {1: lambda: folder.write("data_manager.csv", at=10),
                 2: lambda: folder.write("data_manager.csv", at=20),
                 3: lambda: folder.build(at=100),
                 4: lambda: folder.write("data_manager.csv", at=300)}
        loader.during = lambda: steps[loader.loads]()
        snap = DataSource(loader, str(folder.path)).load_initial(attempts=3)
        assert loader.loads == 4 and not snap.confirmed

    def test_warms_the_new_snapshot(self, folder, loader):
        folder.build(at=0)
        snap = DataSource(loader, str(folder.path), warm=lambda s: s.category_cache.update({2026: ["x"]})).load_initial()
        assert snap.category_cache == {2026: ["x"]}

    def test_a_failure_raises(self, folder, loader):
        folder.build(at=0)
        loader.fail = OSError("no data")
        with pytest.raises(OSError):
            DataSource(loader, str(folder.path)).load_initial()


class TestCheck:
    def test_nothing_changed_nothing_loaded(self, source, loader):
        assert not source.check() and loader.loads == 1

    def test_a_finished_build_is_loaded_at_once_with_empty_caches(self, source, folder, loader):
        source.current.category_cache[2026] = ["old"]
        folder.build(at=100)
        assert source.check()
        assert (source.current.version, source.current.confirmed, loader.loads) == (2, True, 2)
        assert source.current.category_cache == {}

    def test_waits_while_a_build_is_writing_then_loads_on_its_status(self, source, folder, loader, clock):
        folder.write("data_manager.csv", at=100)  # the build's dataset, its prices still to come
        clock.now = 30
        assert not source.check()
        folder.write("data_market.csv", at=130)
        folder.write("data_market_asset_map.csv", at=129)
        clock.now = 60
        assert not source.check() and loader.loads == 1
        folder.write("status.json", at=131, text=json.dumps(status_doc()))
        assert source.check() and source.current.confirmed and loader.loads == 2

    def test_without_a_signal_loads_once_settled_as_unconfirmed(self, source, folder, loader, clock):
        folder.write("data_manager.csv", at=100)  # e.g. copied by hand, or a build that stopped before status.json
        clock.now = 0
        assert not source.check()
        clock.now = 599
        assert not source.check() and loader.loads == 1
        clock.now = 600
        assert source.check()
        assert source.current.version == 2 and not source.current.confirmed
        assert not source.check() and loader.loads == 2  # loaded: nothing more until the files change

    def test_a_change_while_settling_restarts_the_wait(self, source, folder, clock):
        folder.write("data_manager.csv", at=100)
        assert not source.check()
        clock.now = 500
        folder.write("data_manager.csv", at=200)
        assert not source.check()
        clock.now = 1000
        assert not source.check()
        clock.now = 1100
        assert source.check()

    def test_files_changing_during_the_load_are_discarded_then_reloaded(self, source, folder, loader):
        folder.build(at=100)
        loader.during = lambda: folder.build(at=200)  # the next build finished meanwhile
        assert not source.check()
        assert source.current.version == 1
        loader.during = None
        assert source.check() and source.current.version == 2
        assert source.current.fingerprint == fingerprint(str(folder.path))

    def test_a_failed_load_keeps_the_data_and_is_not_retried_until_the_files_change(self, source, folder, loader,
                                                                                    caplog):
        folder.build(at=100)
        loader.fail = ValueError("broken csv")
        assert not source.check()
        assert source.current.version == 1 and "Reloading the data failed" in caplog.text
        assert not source.check() and loader.loads == 2  # same files: not parsed again
        loader.fail = None
        folder.build(at=200)
        assert source.check() and source.current.version == 2

    def test_files_changed_after_the_check_wait_for_their_own(self, source, folder, loader, clock, monkeypatch):
        """The check admits a finished build; the next build starts writing before the load begins: its partial
        files must wait for their signal (or to settle), not be loaded as a new baseline."""
        folder.build(at=100)
        real = data_source.fingerprint
        calls = []

        def next_build_starts_after_the_check(path):
            calls.append(path)
            if len(calls) == 2:  # the load's own fingerprint, right after check's
                folder.write("data_manager.csv", at=200)
            return real(path)

        monkeypatch.setattr(data_source, "fingerprint", next_build_starts_after_the_check)
        assert not source.check() and loader.loads == 1 and source.current.version == 1
        monkeypatch.setattr(data_source, "fingerprint", real)
        clock.now = 10
        assert not source.check()  # unsignalled: settling
        clock.now = 700
        assert source.check() and not source.current.confirmed

    def test_a_failed_load_does_not_block_files_written_meanwhile(self, source, folder, loader):
        folder.build(at=100)

        def fails_while_the_next_build_lands():
            folder.build(at=200)
            raise ValueError("broken csv")

        loader.during = fails_while_the_next_build_lands
        assert not source.check()
        loader.during = None
        assert source.check() and source.current.version == 2 and source.current.confirmed

    def test_a_snapshot_in_use_is_never_changed_by_a_reload(self, source, folder):
        in_use = source.current
        folder.build(at=100)
        source.check()
        assert source.current is not in_use and in_use.version == 1  # a callback holding it finishes on it

    def test_watching_checks_in_a_daemon_thread_and_survives_a_failed_check(self, source, monkeypatch, caplog):
        calls = []

        def check():
            calls.append("check")
            if len(calls) == 1:
                raise OSError("Stale file handle")  # the share went away
            if len(calls) == 3:
                source.stop_watching()

        monkeypatch.setattr(source, "check", check)
        thread = source.start_watching(interval=0.01)
        thread.join(timeout=5)
        assert thread.daemon and not thread.is_alive() and calls == ["check"] * 3
        assert "Checking for new data failed" in caplog.text


def texts(children):
    """The text of rendered components, flattened."""
    if isinstance(children, str):
        return children
    if isinstance(children, list):
        return " ".join(texts(c) for c in children)
    return texts(getattr(children, "children", "") or "")


class TestDataStatusLine:
    def test_says_how_fresh_the_data_is(self, source, monkeypatch):
        monkeypatch.setenv("TZ", "UTC")
        text = texts(data_status.render(source.current, source.current.token))
        assert "Transactions to 2026-12-18" in text and "prices to 2026-12-21" in text
        assert "built 2026-12-21" in text
        assert "New data" not in text and "unconfirmed" not in text and "not updated" not in text

    def test_offers_a_reload_when_newer_data_was_loaded(self, source, folder):
        page = source.current.token
        folder.build(at=100)
        source.check()
        assert "New data has been loaded" in texts(data_status.render(source.current, page))
        assert "New data" not in texts(data_status.render(source.current, source.current.token))

    def test_offers_a_reload_after_a_restart(self, folder, loader):
        """A restarted process numbers its first snapshot 1 again: the page compares tokens, not versions."""
        folder.build(at=0)
        before_restart = DataSource(loader, str(folder.path)).load_initial()
        after_restart = DataSource(loader, str(folder.path)).load_initial()
        assert before_restart.version == after_restart.version == 1
        assert "New data has been loaded" in texts(data_status.render(after_restart, before_restart.token))

    def test_flags_unconfirmed_data_and_stale_prices(self, folder, loader):
        folder.build(at=0, prices_ok=False)
        folder.write("data_manager.csv", at=50)
        text = texts(data_status.render(DataSource(loader, str(folder.path)).load_initial(), 1))
        assert "unconfirmed" in text and "prices not updated by the last build" in text

    def test_no_data(self):
        assert data_status.render(None, None) == "No data loaded."
