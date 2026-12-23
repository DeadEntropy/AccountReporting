# control_panel.py
import dash_bootstrap_components as dbc
from dash import dcc, html
from bkwebapp import defaults


def year_options(default_year):
    """The years offered: FIRST_YEAR to the default year (the page's current year), so the default is always one."""
    return list(range(defaults.FIRST_YEAR, default_year + 1))


def get_control_panel(default_year):
    """generates the control panel of the app"""
    return dbc.Row(
        dbc.Col(
            dbc.Card(
                dbc.CardBody(
                    html.Div(
                        [
                            # Year Dropdown
                            html.Div(
                                [
                                    html.Label("Year:", className="fw-bold me-2"),  # Label next to dropdown
                                    dcc.Dropdown(
                                        id="year-dropdown",
                                        options=[{"label": str(year), "value": year} for year in year_options(default_year)],
                                        value=default_year,
                                        clearable=False,
                                        style={"width": "200px"},  # Adjusted width
                                    ),
                                ],
                                className="d-flex align-items-center",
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
