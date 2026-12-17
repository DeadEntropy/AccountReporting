"""bkfeed.refresh (`refresh`) and bkfeed.scheduler (`serve`) against a fake Plaid client (no network, no real secrets)."""

import datetime as dt
import logging
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from bkfeed import cli, fetch_log, raw_files_handler, refresh, scheduler, secret_store  # noqa: E402
from bkfeed.config import ConfigError, Connection, Settings  # noqa: E402
from bkfeed.schedule import Schedule  # noqa: E402
from tests.unit.test_bkfeed_fetch import FAKE_TOKEN, FakeClient, api_error, page, txn  # noqa: E402

NY = ZoneInfo("America/New_York")
UTC = dt.timezone.utc


def ny(*args) -> dt.datetime:
    return dt.datetime(*args, tzinfo=NY)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    return Settings(  # default schedule: 05:00 daily, New York, retry after 15 minutes
        environment="sandbox",
        connections={"bank-a": Connection("bank-a", "ins_1", True), "bank-b": Connection("bank-b", None, True),
                     "off": Connection("off", None, False)},
        plaid_path=tmp_path / "plaid", secrets_path=tmp_path / "secrets", data_path=tmp_path / "data",
    )


def _with(settings, **changes):
    return Settings(**{**settings.__dict__, **changes})


def _client(monkeypatch, script=None):
    client = FakeClient(script or {None: [page(added=[txn("t1")]), page(added=[txn("t2")])]})
    monkeypatch.setattr(secret_store, "make_client", lambda path, env: client)
    return client


def _attempt(settings, label, when, ok=True):
    """A fetch log line, as fetch writes it."""
    assert fetch_log.append(settings.plaid_path, settings.environment, label, when,
                            error=None if ok else {"error_code": "ITEM_LOGIN_REQUIRED"})


# --- Is a run due --------------------------------------------------------------------------------------------------

def test_due_at_first_start(settings):
    assert scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))


def test_not_due_once_every_connection_was_attempted_even_if_one_failed(settings):
    _attempt(settings, "bank-a", ny(2026, 12, 16, 5, 0, 3))
    _attempt(settings, "bank-b", ny(2026, 12, 16, 5, 0, 5), ok=False)  # a failure doesn't trigger another run
    assert not scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))
    assert scheduler.run_is_due(settings, ny(2026, 12, 17, 5, 0))  # the next scheduled time


def test_due_while_one_connection_has_no_attempt_since_the_scheduled_time(settings):
    _attempt(settings, "bank-a", ny(2026, 12, 16, 6, 0))  # e.g. a manual fetch of bank-a only, after 05:00
    _attempt(settings, "bank-b", ny(2026, 12, 15, 5, 0))
    assert scheduler.run_is_due(settings, ny(2026, 12, 16, 7, 0))


def test_a_missed_run_is_caught_up_once(settings):
    for label in ("bank-a", "bank-b"):
        _attempt(settings, label, ny(2026, 12, 10, 5, 0))
    now = ny(2026, 12, 16, 8, 0)  # server off for days
    assert scheduler.run_is_due(settings, now)
    for label in ("bank-a", "bank-b"):
        _attempt(settings, label, now)
    assert not scheduler.run_is_due(settings, now + dt.timedelta(minutes=1))


def test_follows_the_configured_schedule(settings):
    weekly = _with(settings, schedule=Schedule.parse("05:00", "mon"))
    for label in ("bank-a", "bank-b"):
        _attempt(weekly, label, ny(2026, 12, 14, 5, 0, 3))  # Monday's run
    assert not scheduler.run_is_due(weekly, ny(2026, 12, 18, 12, 0))  # Friday: nothing since
    assert scheduler.run_is_due(weekly, ny(2026, 12, 21, 5, 0))  # next Monday


def test_a_raw_folder_counts_when_the_log_was_not_written(settings):
    for label in ("bank-a", "bank-b"):
        conn = raw_files_handler.connection_dir(settings.plaid_path, settings.environment, label)
        raw_files_handler.write_fetch_to_disk(conn, ny(2026, 12, 16, 5, 1), {}, {"cursor_after": "c"})
    assert not scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))


def test_unlistable_folder_falls_back_to_the_log(settings, monkeypatch):
    def denied(conn_dir):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(raw_files_handler, "list_fetches", denied)
    _attempt(settings, "bank-a", ny(2026, 12, 16, 5, 0))
    _attempt(settings, "bank-b", ny(2026, 12, 16, 5, 0))
    assert not scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))


def test_attempt_dated_in_the_future_is_ignored(settings, caplog):
    for label in ("bank-a", "bank-b"):
        _attempt(settings, label, ny(2027, 1, 1, 5, 0))  # clock moved back, or an edited log on the share
    assert scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))
    assert "dated in the future" in caplog.text


def test_unreadable_fetch_log_falls_back_to_the_raw_folders(settings, monkeypatch, caplog):
    def unreadable(plaid_path, env):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(fetch_log, "read", unreadable)
    for label in ("bank-a", "bank-b"):
        conn = raw_files_handler.connection_dir(settings.plaid_path, settings.environment, label)
        raw_files_handler.write_fetch_to_disk(conn, ny(2026, 12, 16, 5, 1), {}, {"cursor_after": "c"})
    assert not scheduler.run_is_due(settings, ny(2026, 12, 16, 12, 0))
    assert "Can't read the fetch log" in caplog.text


# --- refresh_if_due: one pass of the scheduler ---------------------------------------------------------------------

def _now():
    return dt.datetime.now(UTC)  # fetch logs real times, so these checks use the real clock too


def test_refreshes_every_enabled_connection_then_nothing_until_the_next_time(settings, monkeypatch, caplog):
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    now = _now()
    assert scheduler.refresh_if_due(settings, now) == settings.schedule.next(now)
    assert client.calls == [None, None]  # bank-a and bank-b, full syncs; "off" is disabled
    assert "ok bank-a (full sync): +1" in caplog.text and "ok bank-b (full sync): +1" in caplog.text
    assert FAKE_TOKEN not in caplog.text

    assert scheduler.refresh_if_due(settings, _now()) == settings.schedule.next(now)
    assert client.calls == [None, None]  # not due: no second run before the next scheduled time


def test_a_failed_connection_is_logged_and_does_not_trigger_another_run(settings, monkeypatch, caplog):
    client = _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    now = _now()
    assert scheduler.refresh_if_due(settings, now) == settings.schedule.next(now)
    assert "FAILED bank-a: HTTP 400 TRANSACTIONS_ERROR/ITEM_LOGIN_REQUIRED" in caplog.text
    assert not scheduler.run_is_due(settings, _now())
    assert len(client.calls) == 2


def test_a_run_that_cannot_start_is_retried_after_retry_after(settings, monkeypatch, caplog):
    def refuse(path, env):
        raise secret_store.MissingSecretError("secret left out on purpose")

    monkeypatch.setattr(secret_store, "make_client", refuse)
    settings = _with(settings, schedule=Schedule.parse(retry_after="7"))
    now = _now()
    assert scheduler.refresh_if_due(settings, now) == min(settings.schedule.next(now), now + dt.timedelta(minutes=7))
    assert "Refresh not started: MissingSecretError" in caplog.text
    assert scheduler.run_is_due(settings, _now())  # still due


def test_a_run_blocked_by_the_lock_is_retried(settings, monkeypatch, caplog):
    client = _client(monkeypatch)
    now = _now()
    with raw_files_handler.fetch_lock(settings.plaid_path):  # e.g. a manual fetch is running
        wake = scheduler.refresh_if_due(settings, now)
    assert wake == min(settings.schedule.next(now), now + settings.schedule.retry_after)
    assert client.calls == [] and "FetchLockedError" in caplog.text


def test_nothing_enabled_means_nothing_to_do(settings, monkeypatch):
    client = _client(monkeypatch)
    idle = _with(settings, connections={"off": Connection("off", None, False)})
    now = _now()
    assert scheduler.refresh_if_due(idle, now) == settings.schedule.next(now)
    assert client.calls == []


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


def test_serve_refreshes_then_sleeps_in_steps(settings, monkeypatch, caplog):
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    clock = FakeClock((_now() + dt.timedelta(days=1)).astimezone(NY).replace(hour=12, minute=0), stop_after=2)
    with pytest.raises(Stop):  # midday, after the real attempts: the next run is 17 hours away
        scheduler.serve(lambda: settings, now=clock.now, sleep=clock.sleep)
    assert client.calls == [None, None]
    assert clock.slept == [scheduler.MAX_SLEEP_S] * 2
    assert "refresh at 05:00 daily (America/New_York); connections: bank-a, bank-b" in caplog.text
    assert "Next check" in caplog.text


def test_serve_applies_edited_settings(settings, monkeypatch, caplog):
    """`enabled = false` pauses a running serve: the next check uses the edited settings."""
    client = _client(monkeypatch)
    caplog.set_level(logging.INFO, logger="bkfeed")
    paused = _with(settings, connections={"bank-a": Connection("bank-a", "ins_1", False),
                                          "bank-b": Connection("bank-b", None, True)})
    loads = iter([settings] + [paused] * 5)
    clock = FakeClock(_now(), stop_after=1)
    with pytest.raises(Stop):
        scheduler.serve(lambda: next(loads), now=clock.now, sleep=clock.sleep)
    assert client.calls == [None]  # bank-b only
    assert "Settings changed" in caplog.text and "connections: bank-b;" in caplog.text


def test_serve_applies_a_new_schedule_before_the_old_wake_time(settings, monkeypatch, caplog):
    """At noon the 05:00 run is done and the next wake is tomorrow 05:00; moving the time to 13:00 must give a run
    today at 13:00, not 16 hours late."""
    caplog.set_level(logging.INFO, logger="bkfeed")
    checks = []

    def fake_refresh_if_due(settings_, now):
        checks.append((settings_.schedule.times, now))
        return settings_.schedule.next(now)

    monkeypatch.setattr(scheduler, "refresh_if_due", fake_refresh_if_due)
    at_13 = _with(settings, schedule=Schedule.parse("13:00"))
    loads = iter([settings, settings, at_13, at_13])
    clock = FakeClock(ny(2026, 12, 16, 12, 0), stop_after=2)
    with pytest.raises(Stop):
        scheduler.serve(lambda: next(loads), now=clock.now, sleep=clock.sleep)
    assert [times for times, _ in checks] == [(dt.time(5, 0),), (dt.time(13, 0),)]  # re-checked when the edit was seen
    assert checks[1][1] == ny(2026, 12, 16, 12, 5)
    assert "Next check Wed 2026-12-16 13:00 EST" in caplog.text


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
    assert sum(clock.slept) == settings.schedule.retry_after.total_seconds()  # 5-minute steps, re-reading each time


def test_serve_logs_the_next_check_only_when_it_changes(settings, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="bkfeed")
    monkeypatch.setattr(scheduler, "refresh_if_due", lambda settings_, now: settings_.schedule.next(now))
    clock = FakeClock(ny(2026, 12, 16, 12, 0), stop_after=4)
    with pytest.raises(Stop):
        scheduler.serve(lambda: settings, now=clock.now, sleep=clock.sleep)
    assert clock.slept == [scheduler.MAX_SLEEP_S] * 4
    assert caplog.text.count("Next check") == 1


def test_serve_survives_a_failing_check(settings, monkeypatch, caplog):
    def broken(*args):
        raise OSError("share unreachable")

    monkeypatch.setattr(scheduler, "refresh_if_due", broken)
    clock = FakeClock(_now(), stop_after=1)
    with pytest.raises(Stop):
        scheduler.serve(lambda: settings, now=clock.now, sleep=clock.sleep)
    assert "Check failed: OSError: share unreachable" in caplog.text
    assert clock.slept == [scheduler.MAX_SLEEP_S]  # towards the retry, in a step


def test_serve_refuses_unreadable_settings_at_start():
    def load():
        raise ConfigError("[schedule] times: 'noon' is not a time of day like 05:00")

    with pytest.raises(ConfigError):
        scheduler.serve(load, sleep=lambda s: None)


# --- refresh and the CLI -------------------------------------------------------------------------------------------

def test_refresh_fetches_every_enabled_connection(settings, monkeypatch):
    _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    result = refresh.refresh(settings)
    assert [label for label, _ in result.fetches] == ["bank-a", "bank-b"]
    assert result.failed == ["bank-a"]


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAID_PATH", str(tmp_path / "plaid"))
    monkeypatch.setattr(secret_store, "access_token", lambda path, env, label: FAKE_TOKEN)
    path = tmp_path / "bkconfig.ini"
    path.write_text("[bkfeed]\nenvironment = sandbox\n[connection:bank-a]\n[connection:bank-b]\n")
    return path


def test_cli_refresh(config_file, monkeypatch, capsys):
    _client(monkeypatch)
    assert cli.main(["--config", str(config_file), "refresh"]) == 0
    out = capsys.readouterr().out
    assert "ok bank-a (full sync)" in out and "ok bank-b (full sync)" in out


def test_cli_refresh_failure_exit_code(config_file, monkeypatch, capsys):
    _client(monkeypatch, {None: [api_error("ITEM_LOGIN_REQUIRED"), page(added=[txn("t2")])]})
    assert cli.main(["--config", str(config_file), "refresh"]) == 1
    out = capsys.readouterr()
    assert "FAILED bank-a" in out.err and "ok bank-b" in out.out


def test_cli_refresh_no_enabled_connection(tmp_path, capsys):
    path = tmp_path / "bkconfig.ini"
    path.write_text("[connection:x]\nenabled = false\n")
    assert cli.main(["--config", str(path), "refresh"]) == 2
    assert "No enabled connection" in capsys.readouterr().err


def test_cli_bad_schedule_is_reported_by_every_command(config_file, capsys):
    config_file.write_text(config_file.read_text() + "[schedule]\ntimes = noon\n")
    for command in ("serve", "refresh", "status"):
        assert cli.main(["--config", str(config_file), command]) == 2
        err = capsys.readouterr().err
        assert "[schedule]" in err and "times: 'noon' is not a time of day" in err


def test_cli_serve_installs_a_sigterm_handler(config_file, monkeypatch):
    installed = {}
    monkeypatch.setattr(cli.signal, "signal", lambda signum, handler: installed.update({signum: handler}))
    monkeypatch.setattr(scheduler, "serve", lambda load_settings: None)
    assert cli.main(["--config", str(config_file), "serve"]) == 0
    with pytest.raises(SystemExit) as exc:
        installed[cli.signal.SIGTERM](cli.signal.SIGTERM, None)
    assert exc.value.code == 0
    cli.setup_logging()  # back to the plain format for the other tests
