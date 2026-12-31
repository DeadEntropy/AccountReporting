"""The page for the wall tablet, served by the dashboard's own server: /tablet, and its figures at /tablet/data."""

import datetime as dt
import logging
import math
import os
from importlib import resources

from flask import Response, jsonify

from bkwebapp import budget
from bkwebapp.data_source import DataSource

log = logging.getLogger(__name__)


def get_budget_path() -> str:
    """The amounts of the plan (BUDGET_PATH); its two other files are next to it, so mount the whole folder."""
    return os.getenv("BUDGET_PATH", "/budget/budget.json")


def get_figures(source: DataSource, today: dt.date) -> dict:
    """What the page shows. The plan is read each time: a change to it needs no restart."""
    plan = budget.load_plan(get_budget_path())
    snapshot = source.current
    figures = budget.get_month(snapshot.transformation_manager.data_manager.transactions, plan, today)
    rate = snapshot.figure_manager.get_saving_ratio(today.year, include_bonus=False)  # the dashboard's own
    target = plan["target"]
    figures["saving_rate"] = {
        "value": rate if math.isfinite(rate) else None,  # no salary yet this year
        "target": target["saving_rate"],
        "lowest": target["lowest_rate"],
    }
    return figures


def register_tablet(server, source: DataSource) -> None:
    """Add the page to the Flask server."""
    page = resources.files("bkwebapp").joinpath("tablet.html").read_text(encoding="utf-8")

    @server.get("/tablet")
    def tablet():
        return Response(page, mimetype="text/html")

    @server.get("/tablet/data")
    def tablet_data():
        try:
            figures = get_figures(source, dt.date.today())
        except FileNotFoundError as error:
            return jsonify(error=f"No budget file {os.path.basename(error.filename)} (BUDGET_PATH)."), 503
        except Exception:  # noqa: BLE001 -- a mistake in the plan must not reach the page as a stack trace
            log.exception("The budget page failed")
            return jsonify(error="The budget can't be read: see the server's log."), 500
        response = jsonify(figures)
        response.headers["Cache-Control"] = "no-store"
        return response
