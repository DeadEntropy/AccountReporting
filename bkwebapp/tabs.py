import math

from dash import dcc, html, dash_table
from dash.dash_table.Format import Format, Scheme, Sign, Symbol
import dash_bootstrap_components as dbc
from bkanalysis.salary import Salary

from bkwebapp import defaults

ACCOUNT_TYPE = "AccountType"
ASSET_MAPPED = "AssetMapped"
PANEL_CLASS = "border p-3"  # bordered wrapper around a figure

# Tables: amounts in dollars, numbers aligned on the right, colour for changes only
MONEY = Format(precision=0, scheme=Scheme.fixed, group=True, symbol=Symbol.yes)
MONEY_CHANGE = Format(precision=0, scheme=Scheme.fixed, group=True, symbol=Symbol.yes, sign=Sign.positive)
PERCENT_CHANGE = Format(precision=1, scheme=Scheme.percentage, group=True, sign=Sign.positive)
NUMBERS_RIGHT = [{"if": {"column_type": "numeric"}, "textAlign": "right"}]


def format_money(value):
    """An amount in whole dollars, the sign first: −$1,234."""
    amount = f"${abs(value):,.0f}"
    return f"−{amount}" if value < 0 and amount != "$0" else amount


def friendly_name(name):
    """A category (defaults.CATEGORY_NAMES) or a code of the data as shown: ACME_CORP -> Acme Corp."""
    return defaults.CATEGORY_NAMES.get(name) or (name.replace("_", " ").title() if "_" in name else name)


def change_styles(*columns):
    """Table styles: the changes in green or red."""
    return [
        {"if": {"filter_query": f"{{{column}}} {sign} 0", "column_id": column}, "color": color}
        for column in columns
        for sign, color in ((">", "green"), ("<", "red"))
    ]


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


def get_iat_warning(iat_imbalance, unmatched=None, threshold=500):
    """Banner shown when intra-account-transfer legs fail to net to zero.

    They should always net to zero: an IAT moves value between two tracked accounts. A residual means
    a leg is missing, mis-tagged, or straddles the data cut-off, and since IAT legs are excluded from
    every flow-based figure while still moving the balances, that residual is exactly the amount by
    which the flow view cannot reconcile to the change in wealth. Surfaced rather than hidden, with the
    largest transfers whose other side is missing (`unmatched`, see get_unmatched_transfers) to look into."""
    if iat_imbalance is None or abs(iat_imbalance) <= threshold:
        return None

    details = None
    if unmatched is not None and len(unmatched) > 0:
        shown = unmatched.head(10)
        more = len(unmatched) - len(shown)
        details = html.Details(
            [
                html.Summary("Show the transfers to check"),
                html.Small("Found by comparing amounts and dates: a lead, which may not explain the whole difference."),
                html.Ul(
                    [html.Li(f"{t.Date:%d-%b-%Y}, {t.Account}: {format_money(t.Value)} ({t.MemoMapped})") for t in shown.itertuples()]
                    + ([html.Li(f"and {more} smaller")] if more else []),
                    className="mb-0",
                ),
            ]
        )

    return dbc.Alert(
        [
            html.Strong(f"Transfers between your accounts are off by {format_money(iat_imbalance)}: "),
            "the other side of some of them is missing, so the wealth change doesn't match the salary, spending and "
            "market gains by this amount.",
            *([details] if details is not None else []),
        ],
        color="warning",
        className="mb-3 py-2",
    )


def account_tooltips(accounts, account_types):
    """For each account type, the accounts it holds and their latest value, as the tooltips of a DataTable. accounts:
    AccountType, Account, then the values at the two dates; those empty at both are left out."""
    start, end = accounts.columns[2:]
    held = accounts[(accounts[start].abs() >= 1) | (accounts[end].abs() >= 1)]
    held = held.sort_values(end, key=abs, ascending=False)
    held = held.assign(Account=held.Account.str.replace(r"([\\`*_{}\[\]<>#|~])", r"\\\1", regex=True))  # shown as Markdown
    lines = {kind: "\n".join(f"- {row.iloc[1]}: {format_money(row.iloc[3])}" for _, row in rows.iterrows())
             for kind, rows in held.groupby(ACCOUNT_TYPE)}
    return [{ACCOUNT_TYPE: {"value": lines.get(kind, "No account with a balance"), "type": "markdown"}} for kind in account_types]


def get_tab_1(
    df_cash_account_type,
    total_value_end,
    total_value_start,
    salary: Salary,
    total_spend,
    capital_gain,
    fig_wealth,
    iat_imbalance=None,
    other_income=None,
    period="",
    saving_rate=float("nan"),
    saving_rate_with_bonus=float("nan"),
    saving_rate_detail="",
    unmatched_transfers=None,
    df_accounts=None,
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
        f"{friendly_name(name)}: {format_money(value)}" for name, value in sorted(parts.items(), key=lambda part: -abs(part[1])) if abs(value) >= 1
    )

    first_month = df_cash_account_type.columns[1]
    last_month = df_cash_account_type.columns[2]
    accounts = df_cash_account_type.assign(
        **{
            ACCOUNT_TYPE: [defaults.ACCOUNT_TYPE_NAMES.get(name, name) for name in df_cash_account_type[ACCOUNT_TYPE]],
            "Change": df_cash_account_type[last_month] - df_cash_account_type[first_month],
        }
    )

    capital_gain_color = get_color(capital_gain, threshold=500)
    yoy_wealth_change_color = get_color(total_value_end - total_value_start, threshold=500)
    iat_warning = get_iat_warning(iat_imbalance, unmatched_transfers)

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
                                                format_money(total_value_end),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                                format_money(total_value_end - total_value_start),
                                                className=f"card-text fs-3 text-nowrap {yoy_wealth_change_color} fw-bold",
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
                                            html.H2(format_rate(saving_rate), className="card-text fs-3 text-nowrap fw-bold", title=saving_rate_detail),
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
                                                format_money(salary.actual_salary),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                                format_money(capital_gain),
                                                className=f"card-text fs-3 text-nowrap {capital_gain_color} fw-bold",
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
                                                format_money(total_spend),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                                format_money(other_income),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                        html.Div(["By type of account ", card_note("(hover over a type to see its accounts)")]),
                                        dash_table.DataTable(
                                            columns=[
                                                {"name": "Account type", "id": ACCOUNT_TYPE, "type": "text"},
                                                {"name": first_month, "id": first_month, "type": "numeric", "format": MONEY},
                                                {"name": last_month, "id": last_month, "type": "numeric", "format": MONEY},
                                                {"name": "Change", "id": "Change", "type": "numeric", "format": MONEY_CHANGE},
                                            ],
                                            data=accounts.to_dict("records"),
                                            tooltip_data=[] if df_accounts is None
                                            else account_tooltips(df_accounts, df_cash_account_type[ACCOUNT_TYPE]),
                                            tooltip_delay=0,
                                            tooltip_duration=None,  # as long as the mouse is there
                                            css=[{"selector": ".dash-table-tooltip", "rule": "width: 360px; max-width: 360px;"}],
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
                                            style_cell_conditional=NUMBERS_RIGHT,
                                            style_data_conditional=change_styles("Change"),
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
                                        # persistence: the choice survives a change of year, which rebuilds the tab
                                        dcc.Checklist(
                                            id="capital-gain-checkbox",
                                            options=[{"label": " Include market gains", "value": "include_capital_gain"}],
                                            value=[],
                                            persistence=True,
                                            persistence_type="session",
                                        ),
                                        dcc.Graph(id="waterfall_fig"),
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
                                                format_money(total_spend),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                                format_money(category_spend),
                                                className="card-text fs-3 text-nowrap fw-bold",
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
                                "name": "Payee",
                                "id": df_category_brkdn.columns[0],
                                "type": "text",
                            },
                            {
                                "name": "Amount",
                                "id": df_category_brkdn.columns[1],
                                "type": "numeric",
                                "format": MONEY,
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
                        style_cell_conditional=NUMBERS_RIGHT,
                        style_as_list_view=True,  # Render rows more compactly
                    ),  # Bottom-right
                ],
                width=6,
                style={"display": "flex", "flexDirection": "column", "height": "100%"},
            ),
        ]
    )


def capital_row_styles(asset):
    """Styles of the investments table, with the row of the plotted asset marked."""
    quoted = str(asset).replace('"', '\\"')
    return [
        *change_styles("CapitalGain", "Return"),
        {"if": {"filter_query": '{AssetMapped} = "' + quoted + '"'}, "backgroundColor": "#e3effc", "fontWeight": "bold"},
        {"if": {"state": "active"}, "backgroundColor": "#e3effc", "border": "1px solid #d3d3d3"},  # the row is the selection
    ]


def get_tab_3(capital_df, capital_fig):
    """Returns the layout of the 'Investments' tab; capital_fig plots the first asset of the table"""
    assert capital_df.columns[0] == ASSET_MAPPED, f"Incorrect Columns, expected {ASSET_MAPPED} but got {capital_df.columns[0]}."
    start_value = capital_df.columns[1]
    capital_gain = capital_df.columns[2]
    yoy_return = capital_df.columns[3]

    dash_tbl_capital = dash_table.DataTable(
        id="capital_tbl",
        columns=[
            {"name": "Asset", "id": ASSET_MAPPED, "type": "text"},
            {"name": "Start value", "id": start_value, "type": "numeric", "format": MONEY},
            {"name": "Gain", "id": capital_gain, "type": "numeric", "format": MONEY_CHANGE},
            {"name": "Return", "id": yoy_return, "type": "numeric", "format": PERCENT_CHANGE},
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
        style_cell_conditional=NUMBERS_RIGHT,
        style_data_conditional=capital_row_styles(capital_df[ASSET_MAPPED].iloc[0]),
        css=[{"selector": "tr:hover td", "rule": "background-color: #f2f2f2 !important; cursor: pointer;"}],
        style_as_list_view=True,  # Render rows more compactly
    )

    return dbc.Row(
        [
            section_separator(),
            dbc.Col(
                dbc.Row(
                    [
                        dbc.Col(dcc.Graph(id="capital_fig", figure=capital_fig), width=6),
                        dbc.Col(
                            [html.Div("Click an asset to see its chart.", className="text-muted mb-2"), dash_tbl_capital],
                            width=6,
                        ),
                    ],
                    className=PANEL_CLASS,
                ),
                width=12,
            ),
        ]
    )


def get_tab_4(saving_rate_history, compare_years, income_vs_expenses):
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
                                        "less with the same spending. The dark bars add up to the change; the light ones break "
                                        "down the spending worth a point or more.",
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
                            dbc.Col(dcc.Graph(id="income_vs_expenses_fig", figure=income_vs_expenses), width=12),
                        ],
                        className=PANEL_CLASS,
                    ),
                ],
                width=12,
            ),
        ]
    )
