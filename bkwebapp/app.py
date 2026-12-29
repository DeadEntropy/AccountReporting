# app.py
import logging
import os
from datetime import datetime

import dash_bootstrap_components as dbc
import plotly.io as pio
from dash import Dash, dcc, html

from bkwebapp.app_initialisation import get_data_path, initialize_managers, read_config
from bkwebapp.callbacks import prepare_categories, reconcile_category, register_callbacks
from bkwebapp.data_source import CHECK_SECONDS, DataSource
from bkwebapp.layouts.control_panel import get_control_panel
from bkwebapp.layouts.data_status import get_data_status
from bkwebapp.layouts.tabs_container import get_tabs
from bkwebapp.layouts.title import TITLE, get_title
from bkwebapp.period import resolve_period
from bkwebapp.tablet import register_tablet
from bkwebapp import defaults, salary_settings

# Read at startup rather than hardcoded: a module-level False makes every branch below dead code,
# and flipping the theme should not need a source edit and a rebuild.
USE_DARK_MODE = os.getenv("USE_DARK_MODE", "").strip().lower() in ("1", "true", "yes", "on")

if USE_DARK_MODE:
    pio.templates.default = "plotly_dark"  # or your custom template

REF_CURRENCY = "USD"


def create_app(watch: bool = False):
    """Load the data, build the Dash app and register its callbacks. Returns (app, callbacks): callbacks are keyed by
    name (see register_callbacks), for profiling and tests. With `watch`, a background thread reloads the data when
    the pipeline writes a new build (every DATA_CHECK_SECONDS, default 60; 0: never)."""
    config = read_config()
    settings = salary_settings.from_config(config)
    if not settings.employers:
        print(f"No [{salary_settings.SECTION}] employers in the config: every payroll counts as Other Payrolls.")

    def load():
        _, _, transformation_manager, figure_manager = initialize_managers(REF_CURRENCY, config)
        return transformation_manager, figure_manager

    def warm(snapshot):
        # The layout needs the default year's categories: computed with the data, not by the first visitor.
        # update_category_options in callbacks.py computes the other periods when they are picked.
        prepare_categories(snapshot, resolve_period(datetime.today().year, snapshot))

    source = DataSource(load, get_data_path(), warm=warm)
    source.load_initial()

    # suppress_callback_exceptions: capital_tbl and capital_fig are created by update_tab_3, so they aren't in the
    # initial layout; without it Dash reports "ID not found in layout" in the browser.
    app = Dash(
        __name__,
        title=TITLE,
        external_stylesheets=[dbc.themes.CYBORG if USE_DARK_MODE else dbc.themes.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )

    def serve_layout():
        """Built on each page load, from the data loaded at that moment: a reload brings the new data's years and
        categories, and records its token (the data-status line compares it with the current one's)."""
        snapshot = source.current
        default_year = datetime.today().year
        categories = prepare_categories(snapshot, resolve_period(default_year, snapshot))
        default_category = reconcile_category(categories, defaults.DEFAULT_CATEGORY)
        return dbc.Container(
            [
                get_title(),
                # outside dcc.Loading: its periodic update must not blur the page
                get_data_status(snapshot.token),
                html.Hr(style={"borderTop": "2px solid", "marginTop": "10px", "marginBottom": "10px"}),
                dcc.Loading(
                    id="loading-indicator",
                    type="circle",
                    overlay_style={"visibility": "visible", "filter": "blur(2px)"},
                    children=[
                        get_control_panel(default_year, snapshot.first_date),
                        get_tabs(categories, default_category),
                    ],
                ),
            ],
            fluid=True,
            style={"padding": "10px", "position": "relative"},  # Added relative position
        )

    app.layout = serve_layout

    callbacks = register_callbacks(app, source, settings)
    register_tablet(app.server, source)
    if watch:
        interval = float(os.getenv("DATA_CHECK_SECONDS", str(CHECK_SECONDS)))
        if interval > 0:
            source.start_watching(interval)
    return app, callbacks


def main():
    """Entry point (console script `bkwebapp`): serve the dashboard on 0.0.0.0, port PORT (default 8050), reloading
    the data when the pipeline writes a new build."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app, _ = create_app(watch=True)
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8050")), debug=False)


if __name__ == "__main__":
    main()
