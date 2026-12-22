import math

from dash import dcc, html, dash_table
from dash.dash_table.Format import Format, Scheme
import dash_bootstrap_components as dbc
from bkanalysis.salary import Salary

ACCOUNT_TYPE = "AccountType"
ASSET_MAPPED = "AssetMapped"
PANEL_CLASS = "border p-3"  # bordered wrapper around a figure


def section_separator():
    """The horizontal rule that divides a tab into sections.

    Returned fresh each call rather than shared as a module-level component, so the four call sites
    cannot alias one instance."""
    return html.Hr(style={"borderTop": "2px solid #dee2e6", "marginTop": "10px", "marginBottom": "10px"})


def get_color(v, threshold=500):
    """Returns the color to apply in a card based on a float value"""
    return "text-success" if v > threshold else "text-danger" if v < -threshold else "text-warning"


def format_rate(rate):
    """A saving rate in %, "n/a" when it is undefined (no salary in the period)."""
    return "n/a" if math.isnan(rate) else f"{rate:.1f}%"


def card_note(text):
    """The small line under a card's number: what the number includes."""
    return html.Small(text, className="text-muted")


def get_iat_warning(iat_imbalance, threshold=500):
    """Banner shown when intra-account-transfer legs fail to net to zero.

    They should always net to zero: an IAT moves value between two tracked accounts. A residual means
    a leg is missing, mis-tagged, or straddles the data cut-off, and since IAT legs are excluded from
    every flow-based figure while still moving the balances, that residual is exactly the amount by
    which the flow view cannot reconcile to the change in wealth. Surfaced rather than hidden."""
    if iat_imbalance is None or abs(iat_imbalance) <= threshold:
        return None

    return dbc.Alert(
        [
            html.Strong("Intra-account transfers do not net to zero: "),
            f"${iat_imbalance:,.0f}. ",
            "The wealth change and the flow-based figures (salary, spending, capital gain) "
            "cannot reconcile by this amount.",
        ],
        color="warning",
        className="mb-3 py-2",
    )


def get_tab_1(
    df_cash_account_type,
    total_value_end,
    total_value_start,
    salary: Salary,
    total_spend,
    capital_gain,
    fig_spend_waterfall,
    fig_wealth,
    iat_imbalance=None,
    other_income=None,
    period="",
    saving_rate=float("nan"),
    saving_rate_with_bonus=float("nan"),
):
    """Returns the layout of the first tab.

    other_income holds, by FullType, the flows excluded from both total_spend and the Received Salary card
    (FigureManager.NOT_SPENDING_MASTER_TYPES) plus salary.outstanding_salary; the card shows their sum, so that no flow is invisible across the tab's cards: Wealth
    Change reconciles to Received Salary + Market Gains + Total Spending + Tax refunds & other,
    up to the IAT imbalance."""
    assert df_cash_account_type.columns[0] == ACCOUNT_TYPE, f"Incorrect Columns, expected {ACCOUNT_TYPE} but got {df_cash_account_type.columns[0]}."
    assert len(df_cash_account_type.columns) == 3, f"Incorrect Columns count, expected 3 but got {len(df_cash_account_type.columns)}."

    parts = {} if other_income is None else dict(other_income)
    other_income = sum(parts.values())
    other_income_detail = "\n".join(
        f"{name}: ${value:,.0f}" for name, value in sorted(parts.items(), key=lambda part: -abs(part[1])) if abs(value) >= 1
    )

    first_month = df_cash_account_type.columns[1]
    last_month = df_cash_account_type.columns[2]

    capital_gain_color = get_color(capital_gain, threshold=500)
    yoy_wealth_change_color = get_color(total_value_end - total_value_start, threshold=500)
    other_income_color = get_color(other_income, threshold=500)
    iat_warning = get_iat_warning(iat_imbalance)

    return dbc.Container(
        [
            dbc.Row(
                [
                    # Separator
                    section_separator(),
                    *([iat_warning] if iat_warning is not None else []),
                    # Main content section — seven cards sharing one line (equal-width columns). The last
                    # card sums the flows excluded from both Total Spending and Received Salary
                    # (FigureManager.NOT_SPENDING_MASTER_TYPES) plus the Outstanding Salary, so no flow is hidden.
                    dbc.Row(
                        [
                            # Card displaying total value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Total Wealth", className="card-title"),
                                            html.H2(
                                                f"${total_value_end:,.0f}",
                                                className="card-text text-success fw-bold",
                                            ),
                                            card_note(f"at {last_month}"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying Year-on-Year change
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Wealth Change", className="card-title"),
                                            html.H2(
                                                f"${total_value_end - total_value_start:,.0f}",
                                                className=f"card-text {yoy_wealth_change_color} fw-bold",
                                            ),
                                            card_note(f"{period}, incl. market gains"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying the saving rate, with and without the bonus
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Saving Rate", className="card-title"),
                                            html.H2(format_rate(saving_rate), className="card-text fw-bold"),
                                            card_note(f"{format_rate(saving_rate_with_bonus)} with bonus"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying Salary Perceived during that year value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4(
                                                "Received Salary",
                                                className="card-title",
                                            ),
                                            html.H2(
                                                f"${salary.actual_salary:,.0f}",
                                                className="card-text text-success fw-bold",
                                            ),
                                            card_note("incl. bonus and pension"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying Capital Gain/Loss during that year value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Market Gains", className="card-title"),
                                            html.H2(
                                                f"${capital_gain:,.0f}",
                                                className=f"card-text {capital_gain_color} fw-bold",
                                            ),
                                            card_note("price changes only"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying Total Spending during that year value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Total Spending", className="card-title"),
                                            html.H2(
                                                f"${total_spend:,.0f}",
                                                className="card-text text-danger fw-bold",
                                            ),
                                            card_note("excl. tax and share purchases"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                            # Card displaying the Other Income total (see note above)
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Tax refunds & other", className="card-title"),
                                            html.H2(
                                                f"${other_income:,.0f}",
                                                className=f"card-text {other_income_color} fw-bold",
                                                title=other_income_detail,
                                            ),
                                            card_note("hover for the detail"),
                                        ]
                                    ),
                                    className="mb-3",
                                ),
                            ),
                        ]
                    ),
                    # Main content section
                    dbc.Row(
                        [
                            # Left column for summary
                            dbc.Col(
                                html.Div(
                                    [
                                        dcc.Graph(figure=fig_wealth),
                                        html.Div("Breakdown by Account Type"),
                                        dash_table.DataTable(
                                            columns=[
                                                {
                                                    "name": "Account Type",
                                                    "id": ACCOUNT_TYPE,
                                                    "type": "text",
                                                },
                                                {
                                                    "name": first_month,
                                                    "id": first_month,
                                                    "type": "numeric",
                                                    "format": Format(
                                                        precision=0,
                                                        scheme=Scheme.fixed,
                                                        group=True,
                                                    ),
                                                },
                                                {
                                                    "name": last_month,
                                                    "id": last_month,
                                                    "type": "numeric",
                                                    "format": Format(
                                                        precision=0,
                                                        scheme=Scheme.fixed,
                                                        group=True,
                                                    ),
                                                },
                                            ],
                                            data=df_cash_account_type.to_dict("records"),
                                            style_table={"overflowX": "auto"},  # Handle table overflow
                                            style_cell={
                                                "textAlign": "left",
                                                "padding": "5px",  # Reduced padding for smaller row height
                                                "lineHeight": "15px",  # Adjust line height for compactness
                                            },
                                            style_header={
                                                "backgroundColor": "lightgrey",
                                                "fontWeight": "bold",
                                            },
                                            style_data_conditional=[
                                                {
                                                    "if": {
                                                        "filter_query": f"{{{first_month}}} > 0",
                                                        "column_id": first_month,
                                                    },
                                                    "color": "green",
                                                    "fontWeight": "bold",
                                                },
                                                {
                                                    "if": {
                                                        "filter_query": f"{{{first_month}}} < 0",
                                                        "column_id": first_month,
                                                    },
                                                    "color": "red",
                                                    "fontWeight": "bold",
                                                },
                                                {
                                                    "if": {
                                                        "filter_query": f"{{{last_month}}} > 0",
                                                        "column_id": last_month,
                                                    },
                                                    "color": "green",
                                                    "fontWeight": "bold",
                                                },
                                                {
                                                    "if": {
                                                        "filter_query": f"{{{last_month}}} < 0",
                                                        "column_id": last_month,
                                                    },
                                                    "color": "red",
                                                    "fontWeight": "bold",
                                                },
                                            ],
                                            style_as_list_view=True,  # Render rows more compactly
                                        ),
                                    ],
                                    className=PANEL_CLASS,
                                ),
                                width=6,  # Adjust column width
                            ),
                            # Right column for detailed info
                            dbc.Col(
                                html.Div(
                                    [
                                        dcc.Graph(figure=fig_spend_waterfall),
                                    ],
                                    className=PANEL_CLASS,
                                ),
                                width=6,
                            ),
                        ],
                        className="mb-4",
                    ),
                ]
            )
        ],
        fluid=True,  # Allows full-width responsive layout
    )


def get_tab_2(total_spend, category_spend, category, fig_category_brkdn, fig_spend_brkdn, df_category_brkdn):
    """Returns the layout of the second tab. category_spend is the whole category's total: df_category_brkdn
    holds only its largest items."""

    # Spending arrives as a negative flow, so get_color already renders a large spend red. Its
    # threshold is the band around zero that counts as neutral, not a sign convention.
    category_spend_color = get_color(category_spend, threshold=50)

    return dbc.Row(
        [
            # Separator
            section_separator(),
            dbc.Col(
                [
                    dbc.Row(
                        [
                            # Card displaying Total Spending during that year value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4("Total Spending", className="card-title"),
                                            html.H2(
                                                f"${total_spend:,.0f}",
                                                className="card-text text-danger fw-bold",
                                            ),
                                        ]
                                    ),
                                    id="total-spending-card",
                                    className="mb-3",
                                )
                            ),
                            # Card displaying Category Spending during that year value
                            dbc.Col(
                                dbc.Card(
                                    dbc.CardBody(
                                        [
                                            html.H4(f"{category} Spending", className="card-title"),
                                            html.H2(
                                                f"${category_spend:,.0f}",
                                                className=f"card-text {category_spend_color} fw-bold",
                                            ),
                                        ]
                                    ),
                                    className="mb-3",
                                )
                            ),
                        ]
                    ),
                    dcc.Graph(id="fig_spend_brkdn", figure=fig_spend_brkdn, style={"height": "600px"}),
                ],  # Top-right
                width=6,
                style={"display": "flex", "flexDirection": "column", "height": "100%"},
            ),
            dbc.Col(
                [
                    dcc.Graph(id="fig_category_brkdn", figure=fig_category_brkdn),  # Bottom-left
                    dash_table.DataTable(
                        columns=[
                            {
                                "name": df_category_brkdn.columns[0],
                                "id": df_category_brkdn.columns[0],
                                "type": "text",
                            },
                            {
                                "name": df_category_brkdn.columns[1],
                                "id": df_category_brkdn.columns[1],
                                "type": "numeric",
                                "format": Format(precision=0, scheme=Scheme.fixed, group=True),
                            },
                        ],
                        data=df_category_brkdn.to_dict("records"),
                        style_table={"overflowX": "auto"},  # Handle table overflow
                        style_cell={
                            "textAlign": "left",
                            "padding": "5px",  # Reduced padding for smaller row height
                            "lineHeight": "15px",  # Adjust line height for compactness
                        },
                        style_header={
                            "fontWeight": "bold",
                        },
                        style_data_conditional=[],
                        style_as_list_view=True,  # Render rows more compactly
                    ),  # Bottom-right
                ],
                width=6,
                style={"display": "flex", "flexDirection": "column", "height": "100%"},
            ),
        ]
    )


def get_tab_3(capital_df, capital_fig):
    """Returns the layout of the 'Capital Breakdown' tab"""
    assert capital_df.columns[0] == ASSET_MAPPED, f"Incorrect Columns, expected {ASSET_MAPPED} but got {capital_df.columns[0]}."
    start_value = capital_df.columns[1]
    capital_gain = capital_df.columns[2]
    yoy_return = capital_df.columns[3]

    dash_tbl_capital = dash_table.DataTable(
        id="capital_tbl",
        columns=[
            {
                "name": "Asset Code",
                "id": "AssetMapped",
                "type": "text",
            },
            {
                "name": start_value,
                "id": start_value,
                "type": "numeric",
                "format": Format(
                    precision=0,
                    scheme=Scheme.fixed,
                    group=True,
                ),
            },
            {
                "name": capital_gain,
                "id": capital_gain,
                "type": "numeric",
                "format": Format(
                    precision=0,
                    scheme=Scheme.fixed,
                    group=True,
                ),
            },
            {
                "name": yoy_return,
                "id": yoy_return,
                "type": "numeric",
                "format": Format(
                    precision=1,
                    scheme=Scheme.percentage,
                    group=True,
                ),
            },
        ],
        data=capital_df.to_dict("records"),
        style_table={"overflowX": "auto"},  # Handle table overflow
        style_cell={
            "textAlign": "left",
            "padding": "5px",  # Reduced padding for smaller row height
            "lineHeight": "15px",  # Adjust line height for compactness
        },
        style_header={
            "backgroundColor": "lightgrey",
            "fontWeight": "bold",
        },
        style_data_conditional=[
            {
                "if": {
                    "filter_query": f"{{{capital_gain}}} > 0",
                    "column_id": capital_gain,
                },
                "color": "green",
                "fontWeight": "bold",
            },
            {
                "if": {
                    "filter_query": f"{{{capital_gain}}} < 0",
                    "column_id": capital_gain,
                },
                "color": "red",
                "fontWeight": "bold",
            },
            {
                "if": {
                    "filter_query": f"{{{yoy_return}}} > 0",
                    "column_id": yoy_return,
                },
                "color": "green",
                "fontWeight": "bold",
            },
            {
                "if": {
                    "filter_query": f"{{{yoy_return}}} < 0",
                    "column_id": yoy_return,
                },
                "color": "red",
                "fontWeight": "bold",
            },
        ],
        style_as_list_view=True,  # Render rows more compactly
        # row_selectable="single",  # enable click-to-select
        # selected_rows=[],  # start with none selected
    )

    return dbc.Row(
        [
            section_separator(),
            dbc.Col(
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(id="capital_fig", figure=capital_fig), width=6),
                        dbc.Col(dash_tbl_capital, width=6),
                    ],
                    className=PANEL_CLASS,
                ),
                width=12,
            ),
        ]
    )


def get_tab_4(income_vs_expenses, saving_ratio_annual, saving_ratio_monthly, saving_rate_history, compare_years):
    """Returns the layout of the 'Saving Rate' tab; compare_years: the years the selected one can be compared with"""

    return dbc.Row(
        [
            section_separator(),
            dbc.Col(
                children=[
                    dbc.Row(
                        [
                            dbc.Col(dcc.Graph(id="saving_rate_history_fig", figure=saving_rate_history), width=6),
                            dbc.Col(
                                [
                                    html.Label("Compare with (several years: their average)", htmlFor="saving-rate-compare"),
                                    dcc.Dropdown(
                                        id="saving-rate-compare",
                                        options=[{"label": str(year), "value": year} for year in reversed(compare_years)],
                                        value=compare_years[-1:],
                                        multi=True,
                                    ),
                                    dcc.Graph(id="saving_rate_change_fig"),
                                    html.Div(
                                        "Blue raises the saving rate, orange lowers it. Salary: the effect of earning more or "
                                        "less with the same spending. The bars add up to the change.",
                                        style={"fontSize": "0.85em", "color": "#666666"},
                                    ),
                                ],
                                width=6,
                            ),
                        ],
                        className=PANEL_CLASS,
                    ),
                    dbc.Row(
                        [
                            dbc.Col(dcc.Graph(id="saving_ratio_annual_fig", figure=saving_ratio_annual), width=6),
                            dbc.Col(dcc.Graph(id="saving_ratio_monthly_fig", figure=saving_ratio_monthly), width=6),
                        ],
                        className=PANEL_CLASS,
                    ),
                    dbc.Row(
                        [
                            dbc.Col(dcc.Graph(id="income_vs_expenses_fig", figure=income_vs_expenses), width=12),
                        ],
                        className=PANEL_CLASS,
                    ),
                ],
                width=12,
            ),
        ]
    )
