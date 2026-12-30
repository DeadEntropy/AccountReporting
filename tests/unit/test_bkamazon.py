"""bkamazon against a fake Amazon client: made-up purchases, no network, no session."""

import datetime as dt
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bkamazon import cli, client, config, pull, scheduler, store
from bkamazon.client import AmazonError, SignInNeededError

NOW = dt.datetime(2026, 6, 30, 8, 30, tzinfo=dt.timezone.utc)
DAY = dt.timedelta(days=1)


def payment(date, amount, *orders, last4="0000"):
    return {"date": date, "amount": amount, "last4": last4, "method": "Card", "orders": list(orders), "seller": "Shop"}


def order(title="Thing"):
    return {"placed": "2026-06-01", "total": 10.0, "refund_total": None, "shipments": [["A1"]],
            "items": [{"asin": "A1", "title": title, "price": 10.0, "quantity": 1}]}


class FakeClient:
    """`orders`: number -> order, or an exception to raise; every order read is recorded."""

    def __init__(self, payments=(), orders=None):
        self.listed, self.orders, self.read, self.since = list(payments), orders or {}, [], None

    def payments(self, since, today):
        self.since = since
        return [p for p in self.listed if p["date"] >= since.isoformat()]

    def order(self, number):
        self.read.append(number)
        found = self.orders.get(number, order())
        if isinstance(found, Exception):
            raise found
        return found


@pytest.fixture
def settings(tmp_path):
    for name in ("data", "sessions/alice", "sessions/bob"):
        (tmp_path / name).mkdir(parents=True)
    return config.Settings(accounts=("alice", "bob"), history_from=dt.date(2026, 1, 1), window_days=30,
                           data_path=tmp_path / "data", sessions_path=tmp_path / "sessions")


def run(settings, fake, now=NOW, account="alice"):
    return pull.pull(settings, account, now=now, connect=lambda folder: fake, pause=lambda: None)


def stored(settings, account="alice"):
    folder = settings.data_path / account
    return store.read_payments(folder)["payments"], store.read_orders(folder)


class TestPull:
    def test_first_pull_goes_back_to_history_from(self, settings):
        fake = FakeClient([payment("2026-06-02", -10.0, "111-1"), payment("2026-02-01", -5.0, "111-2")])
        result = run(settings, fake)
        assert fake.since == dt.date(2026, 1, 1)
        assert (result.payments, result.new_payments, result.orders_read) == (2, 2, 2)
        payments, orders = stored(settings)
        assert [p["date"] for p in payments] == ["2026-06-02", "2026-02-01"]
        assert set(orders["orders"]) == {"111-1", "111-2"}

    def test_later_pull_reads_the_window_and_keeps_the_history(self, settings):
        old, recent = payment("2026-02-01", -5.0, "111-2"), payment("2026-06-02", -10.0, "111-1")
        run(settings, FakeClient([recent, old]))
        fake = FakeClient([payment("2026-06-30", -7.0, "111-3"), recent])
        result = run(settings, fake, now=NOW + DAY)
        assert fake.since == dt.date(2026, 5, 31)
        assert result.new_payments == 1 and fake.read == ["111-3"]  # orders already read aren't read again
        assert old in stored(settings)[0] and len(stored(settings)[0]) == 3

    def test_a_long_outage_leaves_no_gap(self, settings):
        run(settings, FakeClient([payment("2026-06-02", -10.0, "111-1")]))
        fake = FakeClient([payment("2026-06-02", -10.0, "111-1")])
        run(settings, fake, now=NOW + 100 * DAY)
        assert fake.since == dt.date(2026, 5, 31)

    def test_same_pull_twice_changes_nothing(self, settings):
        twice = payment("2026-06-02", -10.0, "111-1")  # two identical charges of one order are two payments
        run(settings, FakeClient([twice, twice]))
        before = stored(settings)
        assert run(settings, FakeClient([twice, twice])).new_payments == 0
        assert stored(settings) == before and len(before[0]) == 2

    def test_a_refund_reads_its_order_again(self, settings):
        charge = payment("2026-06-02", -10.0, "111-1")
        run(settings, FakeClient([charge]))
        fake = FakeClient([payment("2026-06-20", 10.0, "111-1"), charge], {"111-1": order("After the refund")})
        run(settings, fake)
        assert fake.read == ["111-1"]
        assert stored(settings)[1]["orders"]["111-1"]["items"][0]["title"] == "After the refund"

    def test_a_payment_that_goes_away_is_dropped(self, settings):
        kept = [payment(f"2026-06-0{d}", -1.0, f"111-{d}") for d in range(1, 5)]
        run(settings, FakeClient([*kept, payment("2026-06-28", -99.0, "111-9")]))
        run(settings, FakeClient(kept))
        assert all(p["amount"] != -99.0 for p in stored(settings)[0])

    def test_a_list_much_shorter_than_stored_is_refused(self, settings):
        run(settings, FakeClient([payment(f"2026-06-0{d}", -1.0, f"111-{d}") for d in range(1, 5)]))
        with pytest.raises(pull.PullError, match="not trusted"):
            run(settings, FakeClient([]))
        assert len(stored(settings)[0]) == 4

    def test_digital_orders_are_not_read(self, settings):
        fake = FakeClient([payment("2026-06-02", -9.0, "D01-1")])
        assert run(settings, fake).payments == 1 and fake.read == []

    def test_an_unreadable_order_is_retried_a_few_times(self, settings):
        listed = [payment("2026-06-02", -9.0, "111-1"), payment("2026-06-03", -9.0, "111-2")]
        for _ in range(pull.MAX_ATTEMPTS + 2):
            fake = FakeClient(listed, {"111-1": AmazonError("ValueError")})
            run(settings, fake)
        assert fake.read == []
        assert stored(settings)[1]["unreadable"] == {"111-1": pull.MAX_ATTEMPTS}

    def test_a_stored_order_whose_refresh_failed_is_read_again(self, settings):
        bought = payment("2026-06-02", -9.0, "111-1")
        run(settings, FakeClient([bought]))
        listed = [bought, payment("2026-06-05", 9.0, "111-1")]
        run(settings, FakeClient(listed, {"111-1": AmazonError("ValueError")}))
        fake = FakeClient(listed)
        run(settings, fake)
        assert fake.read == ["111-1"] and stored(settings)[1]["unreadable"] == {}

    def test_an_unreadable_order_older_than_the_window_is_retried(self, settings):
        listed = [payment("2026-06-02", -9.0, "111-1"), payment("2026-01-05", -9.0, "111-2")]
        run(settings, FakeClient(listed, {"111-2": AmazonError("ValueError")}))
        fake = FakeClient(listed)
        run(settings, fake, now=NOW + DAY)
        assert fake.since > dt.date(2026, 1, 5) and fake.read == ["111-2"]
        assert set(stored(settings)[1]["orders"]) == {"111-1", "111-2"}

    @pytest.mark.parametrize("error", [AmazonError("Timeout"), SignInNeededError("expired")])
    def test_an_outage_stops_the_pull_without_blaming_the_orders(self, settings, error):
        class Down(FakeClient):
            def order(self, number):
                if len(self.read) >= 4:  # one order read, then three failures, then the check
                    self.orders[number] = error
                return super().order(number)

        listed = [payment("2026-06-02", -9.0, f"111-{n}") for n in range(6)]
        fake = Down(listed, {f"111-{n}": AmazonError("Timeout") for n in range(1, 6)})
        with pytest.raises(type(error)):
            run(settings, fake)
        payments, orders = stored(settings)
        assert fake.read == ["111-0", "111-1", "111-2", "111-3", "111-0"]
        assert payments == [] and set(orders["orders"]) == {"111-0"}
        assert orders["unreadable"] == {"111-1": 0, "111-2": 0, "111-3": 0}

    def test_unreadable_orders_in_a_row_do_not_block_the_pull(self, settings):
        listed = [payment("2026-06-02", -9.0, f"111-{n}") for n in range(6)]
        broken = {f"111-{n}": AmazonError("ValueError") for n in range(1, 5)}
        assert run(settings, FakeClient(listed, broken)).orders_failed == 4
        payments, orders = stored(settings)
        assert len(payments) == 6 and set(orders["orders"]) == {"111-0", "111-5"}
        assert orders["unreadable"] == dict.fromkeys(broken, 1)

    def test_unreadable_orders_at_the_start_of_the_history_do_not_block_it(self, settings):
        listed = [payment("2026-06-02", -9.0, f"111-{n}") for n in range(5)]
        broken = {f"111-{n}": AmazonError("ValueError") for n in range(3)}
        with pytest.raises(AmazonError):  # nothing read yet to compare with
            run(settings, FakeClient(listed, broken))
        assert run(settings, FakeClient(listed, broken)).orders_read == 2
        assert stored(settings)[1]["unreadable"] == dict.fromkeys(broken, 1)

    def test_a_sign_in_that_ends_midway_is_resumed(self, settings):
        listed = [payment("2026-06-02", -9.0, "111-1"), payment("2026-06-03", -9.0, "111-2")]
        with pytest.raises(SignInNeededError):
            run(settings, FakeClient(listed, {"111-2": SignInNeededError("expired")}))
        payments, orders = stored(settings)
        assert payments == [] and set(orders["orders"]) == {"111-1"}
        assert run(settings, FakeClient(listed)).new_payments == 2

    @pytest.mark.parametrize("name, field", [("payments.json", "payments"), ("payments.json", "pulled_at"),
                                             ("orders.json", "orders"), ("orders.json", "unreadable")])
    def test_a_history_without_a_field_is_never_replaced(self, settings, name, field):
        run(settings, FakeClient([payment("2026-06-02", -10.0, "111-1")]))
        path = settings.data_path / "alice" / name
        document = json.loads(path.read_text())
        del document[field]
        path.write_text(json.dumps(document))
        with pytest.raises(store.StoreError):
            run(settings, FakeClient([payment("2026-06-02", -10.0, "111-1")]))
        assert json.loads(path.read_text()) == document

    def test_damaged_history_is_never_replaced(self, settings):
        run(settings, FakeClient([payment("2026-06-02", -10.0, "111-1")]))
        path = settings.data_path / "alice" / store.PAYMENTS_FILE
        path.write_text('{"format": 1, "paym')
        with pytest.raises(store.StoreError):
            run(settings, FakeClient([payment("2026-06-02", -10.0, "111-1")]))
        assert path.read_text() == '{"format": 1, "paym'

    def test_missing_data_folder_is_not_created(self, settings):
        settings.data_path.rmdir()
        with pytest.raises(pull.PullError, match="doesn't exist"):
            run(settings, FakeClient())
        assert not settings.data_path.exists()

    def test_no_session(self, settings):
        with pytest.raises(SignInNeededError):
            pull.pull(settings, "alice", now=NOW)  # the real client: stops before any request
        assert store.read_log(settings.data_path / "alice")[-1]["sign_in"] is True

    def test_one_pull_at_a_time(self, settings):
        with pull._lock(settings.sessions_path / "alice"), pytest.raises(pull.PullError, match="running"):
            run(settings, FakeClient())

    def test_the_log_holds_no_item_amount_or_order(self, settings):
        run(settings, FakeClient([payment("2026-06-02", -123.45, "111-777")], {"111-777": order("Secret present")}))
        text = (settings.data_path / "alice" / store.LOG_FILE).read_text()
        assert not any(private in text for private in ("Secret", "123.45", "111-777"))


class TestClient:
    def test_order_row_leaves_out_the_address(self):
        item = NS(asin="A1", title="Thing", price=2.5, quantity=None, link="x")
        found = client.order_row(NS(order_placed_date=dt.date(2026, 6, 1), grand_total=9.5, refund_total=None, items=[item],
                                    subtotal=2.5, estimated_tax=0.0, shipping_total=7.0, free_shipping=None,
                                    shipments=[NS(items=[item])], recipient="Somebody, Some Street"))
        assert found["items"] == [{"asin": "A1", "title": "Thing", "price": 2.5, "quantity": 1}]
        assert (found["shipping"], found["subtotal"], found["total"]) == (7.0, 2.5, 9.5)
        assert found["shipments"] == [["A1"]] and "Some" not in json.dumps(found)

    def test_an_order_without_items_is_an_error(self):
        with pytest.raises(ValueError):
            client.order_row(NS(items=[]))

    def test_library_errors(self):
        exceptions = pytest.importorskip("amazonauth.exception")

        def fail(exc):
            raise exc

        for kind in (exceptions.AmazonAuthRedirectError, exceptions.AmazonAuthChallengeUnsolvedError):
            with pytest.raises(SignInNeededError):
                client.AmazonClient._call(fail, kind("https://page"))
        with pytest.raises(AmazonError) as caught:
            client.AmazonClient._call(fail, exceptions.AmazonAuthError("order 111-777"))
        assert "111-777" not in str(caught.value)

    def test_a_question_is_refused(self):
        with pytest.raises(SignInNeededError):
            client._NoKeyboard().prompt("Password")

    def test_the_session_stays_in_its_folder(self, tmp_path):
        pytest.importorskip("amazonorders")
        session = client.library_session(tmp_path)
        assert session.config.cookie_jar_path == str(tmp_path / client.COOKIES_FILE)
        assert not session.username and not session.password


def test_the_library_is_pinned():
    """A new release must be read before it is used (DESIGN.md): no range, no missing pin."""
    text = (Path(__file__).parents[2] / "setup.py").read_text(encoding="utf-8")
    assert re.search(r'"amazon-orders==[\d.]+"', text) and re.search(r'"amazon-auth==[\d.]+"', text)


class TestScheduler:
    def test_each_account_once_per_scheduled_time(self, settings):
        done = []

        def pull_one(settings, account, now):
            done.append(account)
            (settings.data_path / account).mkdir(exist_ok=True)
            store.append_log(settings.data_path / account, now, ok=account == "alice")
            if account == "alice":
                return pull.PullResult(1, 1, 1, 0)
            raise SignInNeededError("expired")

        at = settings.schedule.latest(NOW)
        for now in (at, at + dt.timedelta(hours=1), at + DAY):
            scheduler.run_due(settings, now, {}, pull_one)
        assert done == ["alice", "bob", "alice", "bob"]

    def test_an_unwritable_log_does_not_repeat_the_pull(self, settings):
        done, attempted = [], {}
        for minutes in (0, 5):
            scheduler.run_due(settings, NOW + dt.timedelta(minutes=minutes), attempted,
                              lambda settings, account, now: done.append(account) or pull.PullResult(0, 0, 0, 0))
        assert done == ["alice", "bob"]

    def test_an_unreadable_log_does_not_stop_the_other_accounts(self, settings):
        (settings.data_path / "alice" / store.LOG_FILE).mkdir(parents=True)  # reading it raises an OSError
        done = []
        scheduler.run_due(settings, NOW, {}, lambda settings, account, now: done.append(account) or
                          pull.PullResult(0, 0, 0, 0))
        assert done == ["bob"]

    def test_a_log_line_cut_short_does_not_swallow_the_next(self, settings):
        folder = settings.data_path
        (folder / store.LOG_FILE).write_text('{"time": "2026-')
        assert store.append_log(folder, NOW, ok=True) and store.append_log(folder, NOW + DAY, ok=True)
        assert [e["time"] for e in store.read_log(folder)] == [NOW, NOW + DAY]

    def test_describe_says_how_to_repair(self):
        assert "bkamazon login alice" in scheduler.describe("alice", SignInNeededError("expired"))


INI = "[bkamazon]\naccounts = alice, bob\nhistory_from = 2026-01-01\n"


class TestConfigAndCli:
    def test_load(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BKAMAZON_PATH", "/somewhere")
        (tmp_path / "a.ini").write_text(INI + "window_days = 10 ; days\n[schedule]\ntimes = 03:15\n")
        settings = config.load(tmp_path / "a.ini")
        assert settings.accounts == ("alice", "bob") and settings.window_days == 10
        assert str(settings.data_path) == "/somewhere" and settings.schedule.times == (dt.time(3, 15),)

    @pytest.mark.parametrize("text", [
        "", "[bkamazon]\n", INI.replace("alice", "../alice"), INI.replace("bob", "alice"), INI.replace("2026-01-01", "soon"),
        INI + "window_days = 0\n", INI + "windows = 3\n",
        INI + "[schedule]\ntimes = 25:00\n", INI + "[schedule]\ntime = 1:00\n"])
    def test_bad_settings(self, tmp_path, text):
        (tmp_path / "a.ini").write_text(text)
        with pytest.raises(config.ConfigError):
            config.load(tmp_path / "a.ini")

    def test_status(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("BKAMAZON_PATH", str(tmp_path))
        (tmp_path / "a.ini").write_text(INI)
        now = dt.datetime.now(dt.timezone.utc)
        for name in ("alice", "bob"):
            (tmp_path / name).mkdir()
            store.append_log(tmp_path / name, now, ok=True)
        command = ["--config", str(tmp_path / "a.ini"), "status"]
        assert cli.main(command) == 0
        store.append_log(tmp_path / "bob", now, ok=False, sign_in=True, error="SignInNeededError")
        assert cli.main(command) == 1
        assert "bob: needs sign-in" in capsys.readouterr().out

    def test_unknown_account(self, tmp_path):
        (tmp_path / "a.ini").write_text(INI)
        assert cli.main(["--config", str(tmp_path / "a.ini"), "pull", "carol"]) == 2
