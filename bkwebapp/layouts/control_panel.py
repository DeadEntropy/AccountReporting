# control_panel.py
import dash_bootstrap_components as dbc
from dash import dcc, html
from bkwebapp import defaults
from bkwebapp.period import ALL_HISTORY, CUSTOM


def year_options(default_year):
    """The years offered: FIRST_YEAR to the default year (the page's current year), so the default is always one."""
    return list(range(defaults.FIRST_YEAR, default_year + 1))


def period_options(default_year):
    """The presets, all the history and the custom dates, then the years, the latest first."""
    presets = {key: label for key, (label, _) in defaults.PERIOD_PRESETS.items()}
    presets |= {ALL_HISTORY: "All history", CUSTOM: "Custom dates..."}
    years = {year: str(year) for year in reversed(year_options(default_year))}
    return [{"label": label, "value": value} for value, label in {**presets, **years}.items()]


def get_control_panel(default_year, first_date):
    """generates the control panel of the app"""
    return dbc.Row(
        dbc.Col(
            dbc.Card(
                dbc.CardBody(
                    html.Div(
                        [
                            # Period Dropdown, which sets the period the tabs show (update_period)
                            dcc.Store(id="period", data=default_year),
                            html.Div(
                                [
                                    html.Label("Period:", className="fw-bold me-2"),  # Label next to dropdown
                                    dcc.Dropdown(
                                        id="year-dropdown",
                                        options=period_options(default_year),
                                        value=default_year,
                                        clearable=False,
                                        maxHeight=560,  # the presets and the latest years without scrolling
                                        style={"width": "200px"},  # Adjusted width
                                    ),
                                ],
                                className="d-flex align-items-center",
                            ),
                            html.Div(
                                dcc.DatePickerRange(
                                    id="custom-dates",
                                    start_date=f"{default_year}-01-01",
                                    end_date=f"{default_year}-12-31",
                                    min_date_allowed=first_date,
                                    max_date_allowed=f"{default_year}-12-31",
                                    display_format="D MMM YYYY",
                                    updatemode="bothdates",
                                ),
                                id="custom-dates-panel",
                                className="ms-3",
                                style={"display": "none"},
                            ),
                        ],
                        className="d-flex justify-content-center align-items-center",  # Align items horizontally and center
                    )
                ),
                className="shadow-sm mb-3 bg-light rounded",  # Adjusted margin
            ),
            width=12,
        ),
    )
