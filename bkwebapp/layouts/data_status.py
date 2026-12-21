# data_status.py
"""The data-status line under the title: how fresh the data is, and whether newer data was loaded since the page."""

import datetime as dt

import dash_bootstrap_components as dbc
from dash import dcc, html

STATUS_CHECK_MS = 120_000  # how often an open page asks for the data status (one small callback)


def get_data_status(version):
    """The line's container, the page's data version (what the page was rendered with) and the timer."""
    return html.Div(
        [
            dcc.Store(id="data-version", data=version),
            dcc.Interval(id="data-check", interval=STATUS_CHECK_MS),
            html.Div(id="data-status", className="text-center small text-muted"),
        ]
    )


def _local(when_iso):
    """A status.json time, in the server's time zone (TZ), to the minute."""
    when = dt.datetime.fromisoformat(when_iso).astimezone()
    return f"{when:%Y-%m-%d %H:%M %Z}"


def render(snapshot, page_version):
    """The line's content for the current snapshot, seen from a page rendered with `page_version`."""
    if snapshot is None:
        return "No data loaded."
    facts = [f"Transactions to {snapshot.last_date}", f"prices to {snapshot.prices_last_date}"]
    built_at = (snapshot.status or {}).get("built_at")
    if built_at:
        facts.append(f"built {_local(built_at)}")
    children = [html.Span(" · ".join(facts))]

    warnings = []
    if not snapshot.confirmed:
        warnings.append("unconfirmed: the files changed without a finished pipeline build (no up-to-date status.json)")
    if snapshot.prices_stale:
        warnings.append(f"prices not updated by the last build: values after {snapshot.prices_last_date} are not current")
    for warning in warnings:
        children.append(dbc.Badge(warning, color="warning", text_color="dark", className="ms-2"))

    if page_version is not None and snapshot.version != page_version:
        children.append(
            dbc.Alert(
                ["New data has been loaded. ", html.A("Reload the page", href="", className="alert-link"),
                 " to update the selections and every chart."],
                color="info",
                className="py-1 px-2 mt-2 mb-0 d-inline-block",
            )
        )
    return children
