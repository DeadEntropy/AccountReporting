# app.py
import os
from datetime import datetime

import dash_bootstrap_components as dbc
import plotly.io as pio
from dash import Dash, dcc, html

from bkwebapp.app_initialisation import initialize_managers, read_config
from bkwebapp.callbacks import get_categories_for_year, reconcile_category, register_callbacks
from bkwebapp.layouts.control_panel import get_control_panel
from bkwebapp.layouts.tabs_container import get_tabs
from bkwebapp.layouts.title import get_title
from bkwebapp import defaults, salary_settings

# Read at startup rather than hardcoded: a module-level False makes every branch below dead code,
# and flipping the theme should not need a source edit and a rebuild.
USE_DARK_MODE = os.getenv("USE_DARK_MODE", "").strip().lower() in ("1", "true", "yes", "on")

if USE_DARK_MODE:
    pio.templates.default = "plotly_dark"  # or your custom template

REF_CURRENCY = "USD"


def create_app():
    """Load the data, build the Dash app and register its callbacks. Returns (app, callbacks): callbacks are keyed by
    name (see register_callbacks), for profiling and tests."""
    default_year = datetime.today().year
    config = read_config()
    settings = salary_settings.from_config(config)
    if not settings.employers:
        print(f"No [{salary_settings.SECTION}] employers in the config: every payroll counts as Other Payrolls.")

    _, _, transformation_manager, figure_manager = initialize_managers(REF_CURRENCY, config)

    # Only the default year is computed here, to render the initial layout. update_category_options in
    # callbacks.py recomputes the list whenever the year changes, and reuses this one via its cache.
    categories = get_categories_for_year(transformation_manager, default_year)
    default_category = reconcile_category(categories, defaults.DEFAULT_CATEGORY)

    # suppress_callback_exceptions: capital_tbl and capital_fig are created by update_tab_3, so they aren't in the
    # initial layout; without it Dash reports "ID not found in layout" in the browser.
    app = Dash(
        __name__,
        external_stylesheets=[dbc.themes.CYBORG if USE_DARK_MODE else dbc.themes.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )

    app.layout = dbc.Container(
        [
            get_title(),
            html.Hr(style={"borderTop": "2px solid", "marginTop": "10px", "marginBottom": "10px"}),
            dcc.Loading(
                id="loading-indicator",
                type="circle",
                overlay_style={"visibility": "visible", "filter": "blur(2px)"},
                children=[
                    get_control_panel(default_year, categories, default_category),
                    get_tabs(),
                ],
            ),
        ],
        fluid=True,
        style={"padding": "10px", "position": "relative"},  # Added relative position
    )

    callbacks = register_callbacks(app, transformation_manager, figure_manager, settings, {default_year: categories})
    return app, callbacks


def main():
    """Entry point (console script `bkwebapp`): serve the dashboard on 0.0.0.0, port PORT (default 8050)."""
    app, _ = create_app()
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8050")), debug=False)


if __name__ == "__main__":
    main()
