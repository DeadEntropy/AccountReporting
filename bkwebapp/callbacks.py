# callbacks.py
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, exceptions, no_update

from bkanalysis.managers import FigureManager, TransformationManager

from bkwebapp import defaults
from bkwebapp import tabs
from bkwebapp.data_source import DataSource, Snapshot
from bkwebapp.layouts import data_status
from bkwebapp.layouts.tabs_container import category_options
from bkwebapp.period import CUSTOM, Period, period_label, resolve_period
from bkwebapp.salary_settings import SalarySettings, build_salary


HOW = "both"  # default value for how to get the spending data


def get_value_dates(period: Period):
    """Snapshot dates used to measure wealth.

    The opening balance of a period is the close of the day *before* it (31-Dec of the previous year, for a
    year), so these are the two points a change is measured between."""
    return [period.start - pd.Timedelta(days=1), period.end]


def get_flow_range(period: Period):
    """Window used for anything flow- or capital-gain-based: the first to the last day of the period, inclusive.

    Deliberately distinct from get_value_dates(): the filters downstream are inclusive at both
    ends, so reusing the opening snapshot date here would count that day's transactions and price
    move in both the opening balance and the period."""
    return [period.start, period.end]


def get_saving_rates(figure_manager, selected_year, last_date, include_bonus=False):
    """The saving rate (%) of the year and of the year before, the latter over the same period when the year is in
    progress: a part-year compared with a full one would miss the bills of the missing months."""
    until = None
    if last_date is not None and last_date.year == selected_year:
        until = pd.Timestamp(last_date) - pd.DateOffset(years=1)
    return (
        figure_manager.get_saving_ratio(selected_year, include_bonus=include_bonus) * 100,
        figure_manager.get_saving_ratio(selected_year - 1, include_bonus=include_bonus, until=until) * 100,
    )


def get_range_saving_rates(figure_manager, period, first_date, include_bonus=False):
    """The saving rate (%) of a period that isn't a year, and of the same dates earlier (nan if the data starts after)."""
    earlier = period.earlier()
    ratios = [
        figure_manager.get_saving_ratio(date_range=get_flow_range(p), include_bonus=include_bonus)
        if p.start.date() >= first_date else float("nan")
        for p in (period, earlier)
    ]
    return ratios[0] * 100, ratios[1] * 100


def saving_rate_years(period, first_date):
    """The years of the 'Saving Rate' tab: SAVING_RATE_YEARS up to the period's last one, or all those it covers."""
    last = period.end.year
    first = min(last - defaults.SAVING_RATE_YEARS + 1, period.start.year)
    return list(range(min(max(first, first_date.year), last), last + 1))


def get_categories_for_period(transformation_manager: TransformationManager, period, threshold=None):
    """Category dropdown options for one period, as a plain list of strings.

    get_all_categories returns a Series whose index is meaningless here, and `x in series` tests the
    index rather than the values, so every caller wants a list."""
    threshold = defaults.THRESHOLD if threshold is None else threshold
    return list(transformation_manager.get_all_categories(get_flow_range(period), threshold))


def reconcile_category(categories, current_category):
    """Category to keep selected once the option list has been rebuilt for a new period.

    The dropdown is clearable=False, so a value outside `options` is one the user can never
    re-select. Keep the current choice when it survives the change, otherwise fall back to the
    configured default and finally to whatever the period does offer."""
    if current_category in categories:
        return current_category
    if defaults.DEFAULT_CATEGORY in categories:
        return defaults.DEFAULT_CATEGORY
    return categories[0] if categories else None


def resolve_row_index(view_row, derived_virtual_indices):
    """Map a DataTable view position back to the index of the underlying data row.

    derived_virtual_indices is the post-sort, post-filter ordering of the source rows. Dash only
    supplies it once sorting or filtering is enabled, so fall back to the view position."""
    if not derived_virtual_indices or view_row is None or view_row >= len(derived_virtual_indices):
        return view_row
    return derived_virtual_indices[view_row]


def prepare_categories(snapshot: Snapshot, period):
    """Category options for the period, cached in the snapshot: they are derived from its data, which never
    changes (new data comes as a new snapshot, with empty caches)."""
    if period not in snapshot.category_cache:
        snapshot.category_cache[period] = get_categories_for_period(snapshot.transformation_manager, period)
    return snapshot.category_cache[period]


def prepare_salary(snapshot: Snapshot, salary_settings: SalarySettings, period):
    """The salary object for the period, cached in the snapshot (building it is expensive)."""
    if period not in snapshot.salary_cache:
        snapshot.salary_cache[period] = build_salary(
            salary_settings, snapshot.transformation_manager, period, defaults.USE_LEGACY_SALARY_CLASS
        )
    return snapshot.salary_cache[period]


def clicked_asset(table_rows, row_idx):
    """The AssetMapped of the clicked row of the capital table, None if there is none (out of range, no data)."""
    if not table_rows or row_idx is None or not 0 <= row_idx < len(table_rows):
        return None
    return table_rows[row_idx].get("AssetMapped")


def register_callbacks(app, source: DataSource, salary_settings: SalarySettings):
    """registers the callbacks of the dash app, and returns them keyed by name for profiling/tests.

    Each callback takes `source.current` once and uses only that snapshot: a reload meanwhile replaces
    `source.current`, never the snapshot a callback is using, so one response never mixes two builds."""

    @app.callback(
        [
            Output("period", "data"),
            Output("custom-dates-panel", "style"),
            Output("custom-dates", "start_date"),
            Output("custom-dates", "end_date"),
        ],
        [Input("year-dropdown", "value"), Input("custom-dates", "start_date"), Input("custom-dates", "end_date")],
        State("period", "data"),
    )
    def update_period(choice, start_date, end_date, current):
        """The period every tab shows. The custom dates, hidden otherwise, start from the last period picked."""
        if choice != CUSTOM:
            period = resolve_period(choice, source.current)
            return choice, {"display": "none"}, f"{period.start:%Y-%m-%d}", f"{period.end:%Y-%m-%d}"
        # a date missing or being typed, or the same dates: the tabs stay as they are
        dates = [start_date, end_date] if start_date and end_date and start_date[:10] <= end_date[:10] else current
        return (no_update if dates == current else dates), {}, no_update, no_update

    @app.callback(
        Output("tab1", "children"),
        Input("period", "data"),
    )
    def update_tab_1(selected):
        """Callback to update the 'Wealth' tab."""
        snapshot = source.current
        transformation_manager, figure_manager = snapshot.transformation_manager, snapshot.figure_manager
        period = resolve_period(selected, snapshot)
        value_dates = get_value_dates(period)
        flow_range = get_flow_range(period)

        df_cash_account_type = transformation_manager.get_price_comparison_on_dates(value_dates[0], value_dates[1], True)

        df_accounts = transformation_manager.get_price_comparison_on_dates(value_dates[0], value_dates[1], False, threshold=0)
        account_types = snapshot.transformation_manager.data_manager.map_account_type
        df_accounts.insert(0, tabs.ACCOUNT_TYPE, [account_types.loc[account] for account in df_accounts.Account])

        total_value_start = df_cash_account_type.iloc[:, 1].sum()
        total_value_end = df_cash_account_type.iloc[:, 2].sum()
        df_total_flow = transformation_manager.get_flow_values(flow_range[0], flow_range[1], None, how=HOW, include_iat=False)
        is_spending = FigureManager.is_spending(df_total_flow)
        total_spend = df_total_flow[is_spending].Value.sum()

        salary = prepare_salary(snapshot, salary_settings, period)

        # These FullTypes are excluded from both total_spend and Received Salary above; sum them,
        # along with the Outstanding Salary, into a single card so no flow is invisible to the
        # reconciliation. The card shows the parts on hover.
        df_other = df_total_flow[~is_spending & (df_total_flow.FullType != "Salary")]
        other_income = df_other.groupby("FullType", observed=True).Value.sum()
        other_income.loc["Outstanding Salary"] = salary.outstanding_salary

        capital_pnl = transformation_manager.get_values_by_asset(flow_range, None).CapitalGain.sum()

        # IAT legs are excluded from every flow-based figure but still move the balances, so any
        # residual is precisely the amount by which the cards above cannot reconcile to each other.
        iat_imbalance, _ = transformation_manager.get_iat_imbalance(flow_range[0], flow_range[1])

        unmatched_transfers = transformation_manager.get_unmatched_transfers(flow_range[0], flow_range[1])

        # the closing column holds the latest prices while the period is in progress: name it by their date, unless
        # the opening one, named by its own, holds them too (a period after the last prices)
        prices_last_date = snapshot.prices_last_date
        if prices_last_date is not None and value_dates[0].date() < prices_last_date < value_dates[1].date():
            df_cash_account_type.columns = [*df_cash_account_type.columns[:2], f"{prices_last_date:%d-%b-%y}"]

        # the wealth chart is anchored on the opening balance so it lines up with the Wealth Change card
        fig_wealth = figure_manager.get_figure_timeseries(value_dates, salary_and_spending=True)

        if period.year is None:
            get_rates, until, compared_with = get_range_saving_rates, snapshot.first_date, period.earlier().label
        else:
            get_rates, until = get_saving_rates, snapshot.last_date
            compared_with = f"{period.year - 1}" + (", same period" if period.label != str(period.year) else "")
        rates_of = period.year or period
        saving_rate, previous_rate = get_rates(figure_manager, rates_of, until)
        saving_rate_with_bonus, previous_with_bonus = get_rates(figure_manager, rates_of, until, include_bonus=True)

        return tabs.get_tab_1(
            df_cash_account_type,
            total_value_end,
            total_value_start,
            salary,
            total_spend,
            capital_pnl,
            fig_wealth,
            iat_imbalance,
            other_income,
            period.label,
            saving_rate,
            saving_rate_with_bonus,
            # nothing to compare a range with before the data starts
            "" if period.year is None and period.earlier().start.date() < snapshot.first_date
            else f"{compared_with}: {tabs.format_rate(previous_rate)}, {tabs.format_rate(previous_with_bonus)} with bonus",
            unmatched_transfers,
            df_accounts,
        )

    @app.callback(
        Output("waterfall_fig", "figure"),
        Input("capital-gain-checkbox", "value"),
        State("period", "data"),  # a new period rebuilds the tab, checkbox included, which calls this
    )
    def update_waterfall(include_capital_gain, selected):
        """The income/spending chart of the 'Wealth' tab, with or without the market gains."""
        snapshot = source.current
        period = resolve_period(selected, snapshot)
        salary = prepare_salary(snapshot, salary_settings, period)
        fig = snapshot.figure_manager.get_figure_waterfall(
            get_flow_range(period),
            salary_override=salary,
            include_capital_gain="include_capital_gain" in (include_capital_gain or []),
            display_name=lambda name: ("Salary: " if name in salary.payrolls else "") + tabs.friendly_name(name),
        )
        fig.update_layout(title=f"Income and spending, {period.label}")
        return fig

    @app.callback(
        [Output("category-dropdown", "options"), Output("category-dropdown", "value")],
        Input("period", "data"),
        State("category-dropdown", "value"),
    )
    def update_category_options(selected, current_category):
        """Rebuild the category dropdown whenever the period changes.

        get_all_categories drops anything below THRESHOLD, so the material categories differ from
        period to period. Options built once for the default year would let the user pick a category
        with no data in the selected period (tab 2 renders empty) and hide ones that do have data."""
        snapshot = source.current
        categories = prepare_categories(snapshot, resolve_period(selected, snapshot))
        return category_options(categories), reconcile_category(categories, current_category)

    @app.callback(
        Output("tab2", "children"),
        [Input("period", "data"), Input("category-dropdown", "value")],
    )
    def update_tab_2(selected, category):
        """Callback to update the 'Spending' tab."""
        snapshot = source.current
        transformation_manager, figure_manager = snapshot.transformation_manager, snapshot.figure_manager
        flow_range = get_flow_range(resolve_period(selected, snapshot))

        fig_spend_brkdn = figure_manager.get_figure_sunburst(
            flow_range,
            None,
            include_iat=False,
            how=HOW,
            spending_only=True,
        )

        df_total_flow = transformation_manager.get_flow_values(flow_range[0], flow_range[1], None, how=HOW, include_iat=False)
        is_spending = FigureManager.is_spending(df_total_flow)
        total_spend = df_total_flow[is_spending].Value.sum()

        if not category:
            # No category of the period passes THRESHOLD (reconcile_category gave None): the spending overview still
            # renders, with an empty category section.
            empty = pd.DataFrame(columns=["MemoMapped", "Value"])
            return tabs.get_tab_2(total_spend, 0.0, "No category", go.Figure(), fig_spend_brkdn, empty)

        # Category names come from the data and may themselves contain ": ", so only the first
        # separator delimits the key.
        category_key, category_value = category.split(": ", 1)
        category_dict = {f"Full{category_key}": category_value}
        label = "MemoMapped"

        # The card shows the whole category; the table only its 10 largest items.
        df_category_all = figure_manager.get_category_breakdown(category_dict, label, None, flow_range, None, how=HOW)
        category_spend = df_category_all.iloc[:, 1].sum()
        df_category_brkdn = df_category_all.head(10)
        fig_category_brkdn = figure_manager.get_figure_bar(category_dict, label, None, flow_range, how=HOW)
        category_name = tabs.friendly_name(category_value)
        fig_category_brkdn.update_layout(title=f"{category_name} by month", legend_title_text="Payee", yaxis_title="Amount")

        return tabs.get_tab_2(total_spend, category_spend, category_name, fig_category_brkdn, fig_spend_brkdn, df_category_brkdn)

    @app.callback(
        Output("tab3", "children"),
        [Input("period", "data")],
    )
    def update_tab_3(selected):
        """Callback to update the 'Investments' tab"""
        snapshot = source.current
        flow_range = get_flow_range(resolve_period(selected, snapshot))

        df_capital, fig_capital_default = snapshot.figure_manager.get_capital_gain_brkdn(date_range=flow_range)

        return tabs.get_tab_3(df_capital.reset_index(), fig_capital_default)

    @app.callback(
        [Output("capital_fig", "figure"), Output("capital_tbl", "style_data_conditional")],
        Input("capital_tbl", "active_cell"),  # fires on click
        State("capital_tbl", "derived_virtual_indices"),
        State("capital_tbl", "data"),
        State("period", "data"),
    )
    def update_capital(active_cell, derived_virtual_indices, table_rows, selected):
        """Callback to plot the clicked asset of the 'Investments' tab, and mark its row."""
        if not active_cell:
            # no click yet -> do not change graph
            raise exceptions.PreventUpdate

        snapshot = source.current
        flow_range = get_flow_range(resolve_period(selected, snapshot))
        # active_cell["row"] is a position in the rendered rows; derived_virtual_indices maps it back to the
        # table's data (they differ once the table is sorted or filtered). The asset is then plotted by name: the
        # table may come from earlier data than the current snapshot, where the same position is another asset.
        row_idx = resolve_row_index(active_cell["row"], derived_virtual_indices)
        asset = clicked_asset(table_rows, row_idx)

        if asset not in set(snapshot.transformation_manager.get_values_by_asset(flow_range).reset_index().AssetMapped):
            raise exceptions.PreventUpdate  # a total, or an asset the current data no longer has

        fig = snapshot.figure_manager.get_capital_gain_brkdn(date_range=flow_range, asset_to_plot=asset)[1]
        return fig, tabs.capital_row_styles(asset)

    @app.callback(
        Output("tab4", "children"),
        [Input("period", "data")],
    )
    def update_tab_4(selected):
        """Callback to update the 'Saving Rate' tab: the rate by year, up to the last year of the period, and the months of the period."""
        snapshot = source.current
        figure_manager = snapshot.figure_manager

        period = resolve_period(selected, snapshot)
        years = saving_rate_years(period, snapshot.first_date)
        labels = {years[-1]: period_label(years[-1], snapshot.last_date)}
        history = figure_manager.get_figure_saving_rate_history(years, defaults.SAVING_RATE_GROUPS, labels)

        income_vs_expenses = figure_manager.get_income_vs_expenses(get_flow_range(period))
        for bar in income_vs_expenses.data:
            bar.name = tabs.friendly_name(bar.name)
            bar.hovertemplate = f"%{{hovertext}}, {bar.name}: $%{{y:,.0f}}<extra></extra>"
        income_vs_expenses.update_layout(title=f"Monthly salary (without bonus) and spending, {period.label}")

        return tabs.get_tab_4(history, years[:-1], income_vs_expenses)

    @app.callback(
        Output("saving_rate_change_fig", "figure"),
        [Input("saving-rate-compare", "value"), Input("period", "data")],
    )
    def update_saving_rate_change(compared_with, selected):
        """Why the saving rate of the period's last year differs from the years picked in the 'Saving Rate' tab."""
        snapshot = source.current
        *offered, selected_year = saving_rate_years(resolve_period(selected, snapshot), snapshot.first_date)
        compared_with = [year for year in offered if year in (compared_with or [])] or [selected_year - 1]
        in_progress = snapshot.last_date is not None and snapshot.last_date.year == selected_year
        return snapshot.figure_manager.get_figure_saving_rate_change(
            selected_year, compared_with, defaults.SAVING_RATE_GROUPS, pd.Timestamp(snapshot.last_date) if in_progress else None
        )

    @app.callback(
        Output("data-status", "children"),
        Input("data-check", "n_intervals"),
        State("data-version", "data"),
    )
    def update_data_status(_n_intervals, page_token):
        """How fresh the data is, and whether newer data was loaded since the page was (every STATUS_CHECK_MS)."""
        return data_status.render(source.current, page_token)

    return {
        "update_period": update_period,
        "update_data_status": update_data_status,
        "update_tab_1": update_tab_1,
        "update_waterfall": update_waterfall,
        "update_tab_2": update_tab_2,
        "update_tab_3": update_tab_3,
        "update_tab_4": update_tab_4,
        "update_saving_rate_change": update_saving_rate_change,
        "update_capital": update_capital,
        "update_category_options": update_category_options,
    }
