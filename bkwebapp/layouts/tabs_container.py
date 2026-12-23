# tabs.py
import dash_bootstrap_components as dbc
from dash import dcc, html

from bkwebapp import defaults
from bkwebapp.tabs import friendly_name

TAB_BORDER = "1px solid #d6d6d6"

tabs_styles = {"height": "44px", "alignItems": "center"}
tab_style = {
    "borderBottom": TAB_BORDER,
    "padding": "6px",
    "fontWeight": "bold",
    "borderRadius": "15px",
    "backgroundColor": "#F2F2F2",
    "boxShadow": "4px 4px 4px 4px lightgrey",
}

tab_selected_style = {
    "borderTop": TAB_BORDER,
    "borderBottom": TAB_BORDER,
    "backgroundColor": "#119DFF",
    "color": "white",
    "padding": "6px",
    "borderRadius": "15px",
}


def category_options(categories):
    """The options of the category dropdown: plain names, under a heading (not selectable) per level."""
    options = []
    for level, heading in defaults.CATEGORY_LEVELS.items():
        names = [category for category in categories if category.startswith(f"{level}: ")]
        if names:
            options.append({"label": html.Span(heading, className="fw-bold small text-muted"), "value": level, "disabled": True})
            options += [{"label": friendly_name(category.split(": ", 1)[1]), "value": category} for category in names]
    return options


def get_category_selector(categories, default_category):
    """The category shown on the right of the Spending tab. Part of the tab, not of its content: update_tab_2 replaces
    the content when the category changes."""
    return dbc.Row(
        dbc.Col(
            [
                html.Label("Category:", htmlFor="category-dropdown", className="fw-bold me-2"),
                dcc.Dropdown(
                    id="category-dropdown",
                    options=category_options(categories),
                    # Reconciled against `categories` by the caller: defaults.DEFAULT_CATEGORY is a fixed string while
                    # the options are thresholded per year, and clearable=False means an absent value is one the user
                    # cannot get back to.
                    value=default_category,
                    clearable=False,
                    style={"width": "300px"},  # Larger width for longer categories
                ),
            ],
            width={"size": 6, "offset": 6},
            className="d-flex align-items-center",
        ),
        className="mt-3",
    )


def get_tabs(categories, default_category):
    """generate the container for the apps' tabs"""
    return dbc.Row(
        dbc.Col(
            dcc.Tabs(
                [
                    dcc.Tab(label="Wealth", id="tab1", style=tab_style, selected_style=tab_selected_style),
                    dcc.Tab(
                        [get_category_selector(categories, default_category), html.Div(id="tab2")],
                        label="Spending",
                        style=tab_style,
                        selected_style=tab_selected_style,
                    ),
                    dcc.Tab(label="Investments", id="tab3", style=tab_style, selected_style=tab_selected_style),
                    dcc.Tab(label="Saving Rate", id="tab4", style=tab_style, selected_style=tab_selected_style),
                ],
                style=tabs_styles,  # Adjusted margin
            ),
            width=12,
        ),
    )
