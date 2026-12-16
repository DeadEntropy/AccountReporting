"""bkfeed.daily (run-daily) and bkfeed.scheduler (serve) against a fake Plaid client (no network, no real secrets)."""

import datetime as dt
import logging
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from bkfeed import cli, daily, fetch_log, raw_files_handler, scheduler, secret_store  # noqa: E402
from bkfeed.config import ConfigError, Connection, Settings  # noqa: E402
from tests.unit.test_bkfeed_fetch import FAKE_TOKEN, FakeClient, api_error, page, txn  # noqa: E402

NY = ZoneInfo("America/New_York")
UTC = dt.timezone.utc


def ny(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=NY)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    return Settings(
        environment="sandbox",
        connections={"bank-a": Connection("bank-a", "ins_1", True), "bank-b": Connection("bank-b", None, True),
                     "off": Connection("off", None, False)},
        plaid_path=tmp_path / "plaid", secrets_path=tmp_path / "secrets", data_path=tmp_path / "data",
        schedule_time="05:00", timezone="America/New_York",
    )


@pytest.fixture
def schedule(settings):
    return scheduler.Schedule.from_settings(settings)


def _client(monkeypatch, script=None):
    client = FakeClient(script or {None: [page(added=[txn("t1")]), page(added=[txn("t2")])]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    return client


def _attempt(settings, label, when, ok=True):
    """A fetch log line, as fetch writes it."""
    assert fetch_log.append(settings.plaid_path, settings.environment, label, when,
                            error=None if ok else {"error_code": "ITEM_LOGIN_REQUIRED"})


# --- Schedule ------------------------------------------------------------------------------------------------------

def test_latest_and_next_around_the_scheduled_time(schedule):
    before, after = ny(2026, 12, 16, 4, 59), ny(2026, 12, 16, 5, 0)
    assert schedule.latest(before) == ny(2026, 12, 15, 5, 0)
    assert schedule.next(before) == ny(2026, 12, 16, 5, 0)
    assert schedule.latest(after) == ny(2026, 12, 16, 5, 0)  # at the time itself: today's run is due
    assert schedule.next(after) == ny(2026, 12, 17, 5, 0)


def test_schedule_uses_its_time_zone_not_utc(schedule):
    now = dt.datetime(2026, 12, 16, 9, 59, tzinfo=UTC)  # 04:59 in New York
    assert schedule.latest(now) == dt.datetime(2026, 12, 15, 10, 0, tzinfo=UTC)


@pytest.mark.parametrize("day, utc_hour", [((2026, 3, 7), 10), ((2026, 3, 8), 9),  # EST -> EDT
                                           ((2026, 10, 31), 9), ((2026, 11, 1), 10)])  # EDT -> EST
def test_scheduled_time_follows_daylight_saving(schedule, day, utc_hour):
    moment = schedule.next(ny(*day, 0, 0))
    assert moment.astimezone(UTC) == dt.datetime(*day, utc_hour, 0, tzinfo=UTC)


@pytest.mark.parametrize("time, tz, message", [("5am", "America/New_York", "HH:MM"), ("25:00", "UTC", "HH:MM"),
                                               ("05:00", "Mars/Olympus", "time zone"), ("05:00", "", "time zone")])
def test_bad_schedule_is_a_config_error(settings, time, tz, message):
    bad = Settings(**{**settings.__dict__, "schedule_time": time, "timezone": tz})
    with pytest.raises(ConfigError, match=message):
        scheduler.Schedule.from_settings(bad)


# --- What is due ---------------------------------------------------------------------------------------------------

def test_everything_enabled_is_due_at_first_start(settings, schedule):
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == ["bank-a", "bank-b"]


def test_attempt_since_the_scheduled_time_is_not_due_even_if_it_failed(settings, schedule):
    _attempt(settings, "bank-a", ny(2026, 12, 16, 5, 0, 3))
    _attempt(settings, "bank-b", ny(2026, 12, 16, 5, 0, 5), ok=False)  # not retried the same day
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == []
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 17, 5, 0)) == ["bank-a", "bank-b"]


def test_attempt_before_the_scheduled_time_is_due(settings, schedule):
    _attempt(settings, "bank-a", ny(2026, 12, 15, 23, 0))  # e.g. a manual fetch last night
    _attempt(settings, "bank-b", ny(2026, 12, 16, 6, 0))  # a manual fetch after today's time
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 7, 0)) == ["bank-a"]


def test_missed_days_are_caught_up_once(settings, schedule):
    _attempt(settings, "bank-a", ny(2026, 12, 10, 5, 0))
    _attempt(settings, "bank-b", ny(2026, 12, 10, 5, 0))
    now = ny(2026, 12, 16, 8, 0)  # server off for days
    assert scheduler.due_labels(settings, schedule, now) == ["bank-a", "bank-b"]
    _attempt(settings, "bank-a", now)
    _attempt(settings, "bank-b", now)
    assert scheduler.due_labels(settings, schedule, now + dt.timedelta(minutes=1)) == []


def test_a_raw_folder_counts_when_the_log_was_not_written(settings, schedule):
    conn = raw_files_handler.connection_dir(settings.plaid_path, settings.environment, "bank-a")
    raw_files_handler.write_fetch_to_disk(conn, ny(2026, 12, 16, 5, 1), {}, {"cursor_after": "c"})
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == ["bank-b"]


def test_unlistable_folder_falls_back_to_the_log(settings, schedule, monkeypatch):
    def denied(conn_dir):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(raw_files_handler, "list_fetches", denied)
    _attempt(settings, "bank-a", ny(2026, 12, 16, 5, 0))
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == ["bank-b"]


def test_attempt_dated_in_the_future_is_ignored(settings, schedule, caplog):
    _attempt(settings, "bank-a", ny(2027, 1, 1, 5, 0))  # clock moved back, or an edited log on the share
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == ["bank-a", "bank-b"]
    assert "dated in the future" in caplog.text


def test_unreadable_fetch_log_falls_back_to_the_raw_folders(settings, schedule, monkeypatch, caplog):
    def unreadable(plaid_path, env):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(fetch_log, "read", unreadable)
    conn = raw_files_handler.connection_dir(settings.plaid_path, settings.environment, "bank-a")
    raw_files_handler.write_fetch_to_disk(conn, ny(2026, 12, 16, 5, 1), {}, {"cursor_after": "c"})
    assert scheduler.due_labels(settings, schedule, ny(2026, 12, 16, 12, 0)) == ["bank-b"]
    assert "Can't read the fetch log" in caplog.text


# --- check: one pass of the scheduler ------------------------------------------------------------------------------

def _now():
    return dt.datetime.now(UTC)  # fetch logs real times, so the checks use the real clock too


def test_check_runs_what_is_due_then_nothing_until_the_next_time(settings, schedule, monkeypatch, caplog):
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    now = _now()
    assert scheduler.check(settings, schedule, now) == schedule.next(now)
    assert client.calls == [None, None]  # bank-a and bank-b, full syncs; "off" is disabled
    assert "ok bank-a (full sync): +1" in caplog.text and "ok bank-b (full sync): +1" in caplog.text
    assert FAKE_TOKEN not in caplog.text

    assert scheduler.check(settings, schedule, _now()) == schedule.next(now)
    assert client.calls == [None, None]  # nothing due: no second run the same day


def test_check_logs_a_failed_connection_and_does_not_retry_it(settings, schedule, monkeypatch, caplog):
    client = _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    caplog.set_level(logging.INFO, logger="bkfeed")
    now = _now()
    assert scheduler.check(settings, schedule, now) == schedule.next(now)
    assert "FAILED bank-a: HTTP 400 TRANSACTIONS_ERROR/ITEM_LOGIN_REQUIRED" in caplog.text
    assert scheduler.due_labels(settings, schedule, _now()) == []
    assert len(client.calls) == 2


def test_run_that_cannot_start_is_retried_soon(settings, schedule, monkeypatch, caplog):
    def refuse(path, env):
        raise secret_store.MissingSecretError("secret left out on purpose")

    monkeypatch.setattr(secret_store, "make_client", refuse)
    now = _now()
    wake = scheduler.check(settings, schedule, now)
    assert wake == min(schedule.next(now), now + scheduler.RETRY_AFTER)
    assert "Run not started: MissingSecretError" in caplog.text
    assert scheduler.due_labels(settings, schedule, _now()) == ["bank-a", "bank-b"]  # still due


def test_run_blocked_by_the_lock_is_retried_soon(settings, schedule, monkeypatch, caplog):
    client = _client(monkeypatch)
    now = _now()
    with raw_files_handler.fetch_lock(settings.plaid_path):  # e.g. a manual fetch is running
        assert scheduler.check(settings, schedule, now) == min(schedule.next(now), now + scheduler.RETRY_AFTER)
    assert client.calls == [] and "FetchLockedError" in caplog.text


# --- serve: the loop -----------------------------------------------------------------------------------------------

class Stop(Exception):
    pass


class FakeClock:
    """A controlled `now` for serve, advanced by its fake `sleep`; `stop_after` sleeps end the loop."""

    def __init__(self, start, stop_after):
        self.t, self.slept, self.stop_after = start, [], stop_after

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += dt.timedelta(seconds=seconds)
        if len(self.slept) >= self.stop_after:
            raise Stop


def test_serve_runs_then_sleeps_until_the_next_time(settings, monkeypatch, caplog):
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    clock = FakeClock(_now() + dt.timedelta(days=1), stop_after=2)  # after the real attempts: nothing looks future
    clock.t = clock.t.astimezone(NY).replace(hour=12, minute=0)  # midday: the next run is 17 hours away
    with pytest.raises(Stop):
        scheduler.serve(lambda: settings, now=clock.now, sleep=clock.sleep)
    assert client.calls == [None, None]
    assert clock.slept == [scheduler.MAX_SLEEP_S] * 2  # short steps
    assert "daily run at 05:00 America/New_York; connections: bank-a, bank-b" in caplog.text
    assert "Next check" in caplog.text


def test_serve_reads_the_settings_again_before_each_check(settings, monkeypatch, caplog):
    """`enabled = false` pauses a running serve: the next check uses the edited settings."""
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    paused = Settings(**{**settings.__dict__, "connections": {
        "bank-a": Connection("bank-a", "ins_1", False), "bank-b": Connection("bank-b", None, True)}})
    loads = iter([settings] + [paused] * 5)
    clock = FakeClock(_now(), stop_after=1)
    with pytest.raises(Stop):
        scheduler.serve(lambda: next(loads), now=clock.now, sleep=clock.sleep)
    assert client.calls == [None]  # bank-b only
    assert "Settings changed" in caplog.text and "connections: bank-b;" in caplog.text


def test_serve_fetches_nothing_when_the_settings_cannot_be_read(settings, monkeypatch, caplog):
    client = _client(monkeypatch)
    calls = []

    def load():
        calls.append(1)
        if len(calls) > 1:
            raise ConfigError("Invalid config file: duplicate section")
        return settings

    clock = FakeClock(_now(), stop_after=3)
    with pytest.raises(Stop):
        scheduler.serve(load, now=clock.now, sleep=clock.sleep)
    assert client.calls == []
    assert caplog.text.count("Settings can't be read, nothing fetched until they can: Invalid config file") == 1
    assert sum(clock.slept) == scheduler.RETRY_AFTER.total_seconds()  # 5-minute steps, re-reading each time


def test_serve_applies_a_new_schedule_before_the_old_wake_time(settings, monkeypatch, caplog):
    """At noon the 05:00 run is done and the next wake is tomorrow 05:00; changing the time to 13:00 must give a run
    today at 13:00, not 16 hours late."""
    caplog.set_level(logging.INFO, logger="bkfeed")
    checks = []

    def fake_check(settings_, schedule, now):
        checks.append((schedule.at, now))
        return schedule.next(now)

    monkeypatch.setattr(scheduler, "check", fake_check)
    at_13 = Settings(**{**settings.__dict__, "schedule_time": "13:00"})
    loads = iter([settings, settings, at_13, at_13])
    clock = FakeClock(ny(2026, 12, 16, 12, 0), stop_after=2)
    with pytest.raises(Stop):
        scheduler.serve(lambda: next(loads), now=clock.now, sleep=clock.sleep)
    assert [at for at, _ in checks] == [dt.time(5, 0), dt.time(13, 0)]  # re-checked as soon as the edit was seen
    assert checks[1][1] == ny(2026, 12, 16, 12, 5)
    assert "Next check Wed 2026-12-16 13:00 EST" in caplog.text


def test_serve_logs_the_next_check_only_when_it_changes(settings, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="bkfeed")
    monkeypatch.setattr(scheduler, "check", lambda settings_, schedule, now: schedule.next(now))
    clock = FakeClock(ny(2026, 12, 16, 12, 0), stop_after=4)
    with pytest.raises(Stop):
        scheduler.serve(lambda: settings, now=clock.now, sleep=clock.sleep)
    assert clock.slept == [scheduler.MAX_SLEEP_S] * 4
    assert caplog.text.count("Next check") == 1


def test_serve_survives_a_failing_check(settings, monkeypatch, caplog):
    def broken(*args):
        raise OSError("share unreachable")

    monkeypatch.setattr(scheduler, "check", broken)

    def sleep(seconds):
        raise Stop

    start = _now()
    with pytest.raises(Stop):
        scheduler.serve(lambda: settings, now=lambda: start, sleep=sleep)
    assert "Check failed: OSError: share unreachable" in caplog.text


def test_serve_refuses_a_bad_schedule_at_start(settings):
    with pytest.raises(ConfigError):
        scheduler.serve(lambda: Settings(**{**settings.__dict__, "timezone": "Nowhere/Land"}), sleep=lambda s: None)


# --- run_daily and the CLI -----------------------------------------------------------------------------------------

def test_run_daily_fetches_every_enabled_connection(settings, monkeypatch):
    _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    result = daily.run_daily(settings)
    assert [label for label, _ in result.fetches] == ["bank-a", "bank-b"]
    assert result.failed == ["bank-a"]


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAID_PATH", str(tmp_path / "plaid"))
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    path = tmp_path / "bkconfig.ini"
    path.write_text("[bkfeed]\nenvironment = sandbox\n[connection:bank-a]\n[connection:bank-b]\n")
    return path


def test_cli_run_daily(config_file, monkeypatch, capsys):
    _client(monkeypatch)
    assert cli.main(["--config", str(config_file), "run-daily"]) == 0
    out = capsys.readouterr().out
    assert "ok bank-a (full sync)" in out and "ok bank-b (full sync)" in out


def test_cli_run_daily_failure_exit_code(config_file, monkeypatch, capsys):
    _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    assert cli.main(["--config", str(config_file), "run-daily"]) == 1
    out = capsys.readouterr()
    assert "FAILED bank-a" in out.err and "ok bank-b" in out.out


def test_cli_run_daily_no_enabled_connection(tmp_path, capsys):
    path = tmp_path / "bkconfig.ini"
    path.write_text("[connection:x]\nenabled = false\n")
    assert cli.main(["--config", str(path), "run-daily"]) == 2
    assert "No enabled connection" in capsys.readouterr().err


def test_cli_serve_bad_schedule(config_file, capsys, monkeypatch):
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)  # leave the test process's handlers alone
    config_file.write_text(config_file.read_text() + "[schedule]\ntime = noon\n")
    assert cli.main(["--config", str(config_file), "serve"]) == 2
    assert "[schedule] time must look like HH:MM" in capsys.readouterr().err
    cli.setup_logging()  # back to the plain format for the other tests


def test_cli_serve_installs_a_sigterm_handler(config_file, monkeypatch):
    installed = {}
    monkeypatch.setattr(cli.signal, "signal", lambda signum, handler: installed.update({signum: handler}))
    monkeypatch.setattr(scheduler, "serve", lambda load_settings: None)
    assert cli.main(["--config", str(config_file), "serve"]) == 0
    with pytest.raises(SystemExit) as exc:
        installed[cli.signal.SIGTERM](cli.signal.SIGTERM, None)
    assert exc.value.code == 0
    cli.setup_logging()
