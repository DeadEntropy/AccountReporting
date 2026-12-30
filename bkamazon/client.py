"""The only module that talks to Amazon: a thin layer over the `amazon-orders` library, which reads the account's own
web pages (Amazon has no API for a personal account).

- It only reads. It never signs in: no password is stored, and a question the library would ask at the keyboard is
  refused, so an expired session is reported (`SignInNeededError`) and fixed by `bkamazon login`.
- The library's `login()` is called once, before any other request: it accepts the saved session. Called again after
  Amazon refused a page, it would sign the account out.
- Challenges (captcha) aren't worked around: they also end in `SignInNeededError`.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

COOKIES_FILE = "cookies.json"


class SignInNeededError(RuntimeError):
    """The saved session is missing, expired or refused: a person has to sign in again."""


class AmazonError(RuntimeError):
    """A page that couldn't be fetched or read; signing in again wouldn't help."""


class _NoKeyboard:
    """Stands in for the library's console: messages are dropped, a question is refused."""

    def echo(self, msg, **kwargs) -> None:
        pass

    def prompt(self, msg, **kwargs):
        raise SignInNeededError("Amazon asks for a sign-in step")


def library_session(folder: Path, io=None):
    """The library's session, with its files in `folder` (never in the user's home)."""
    from amazonorders.conf import AmazonOrdersConfig
    from amazonorders.session import AmazonSession

    config = AmazonOrdersConfig(config_path=str(folder / "config.yml"),
                                data={"cookie_jar_path": str(folder / COOKIES_FILE), "output_dir": str(folder)})
    return AmazonSession(config=config, io=io or _NoKeyboard())


class AmazonClient:
    """One account, with its saved session."""

    def __init__(self, session_folder: Path):
        if not (session_folder / COOKIES_FILE).is_file():
            raise SignInNeededError("no saved session")
        self._session = library_session(session_folder)
        self._call(self._session.login)

    @staticmethod
    def _call(function, *args, **kwargs):
        """Run a library call; its errors become the two of this module, by type only: messages may hold a page's
        address or an order number, which don't belong in a log."""
        from amazonauth.exception import AmazonAuthChallengeUnsolvedError, AmazonAuthSignInError

        try:
            return function(*args, **kwargs)
        except SignInNeededError:
            raise
        except (AmazonAuthSignInError, AmazonAuthChallengeUnsolvedError) as exc:
            raise SignInNeededError(type(exc).__name__) from exc
        except Exception as exc:  # noqa: BLE001 -- the library, its parser or the network
            raise AmazonError(type(exc).__name__) from exc

    def payments(self, since: dt.date, today: dt.date) -> list[dict]:
        """Every payment and refund from `since` on, newest first."""
        from amazonorders.transactions import AmazonTransactions

        # one day more: the library counts back from its own clock, which may have passed midnight
        found = self._call(AmazonTransactions(self._session).get_transactions, days=(today - since).days + 1)
        rows = [self._call(payment_row, t) for t in found]
        return [row for row in rows if row["date"] >= since.isoformat()]

    def order(self, number: str) -> dict:
        from amazonorders.orders import AmazonOrders

        return self._call(lambda: order_row(AmazonOrders(self._session).get_order(number)))


def payment_row(transaction) -> dict:
    return {
        "date": transaction.completed_date.isoformat(),
        "amount": round(float(transaction.grand_total), 2),
        "last4": transaction.payment_method_last_4,
        "method": transaction.payment_method,
        "orders": list(transaction.order_numbers),
        "seller": transaction.seller,
    }


def order_row(order) -> dict:
    """An order as stored. Left out on purpose: the recipient and address, links, images, payment details."""
    if not order.items:
        raise ValueError("an order without items")
    return {
        "placed": order.order_placed_date.isoformat() if order.order_placed_date else None,
        "total": order.grand_total,
        "subtotal": order.subtotal,
        "tax": order.estimated_tax,
        "shipping": order.shipping_total,  # before `free_shipping`, the part Amazon takes off again (negative)
        "free_shipping": order.free_shipping,
        "refund_total": order.refund_total,
        "items": [{"asin": i.asin, "title": i.title, "price": i.price, "quantity": i.quantity or 1} for i in order.items],
        "shipments": [[i.asin for i in shipment.items] for shipment in order.shipments],
    }
