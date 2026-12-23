from datetime import datetime
import re

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

from bkanalysis.process.iat_identification import IatIdentification
from bkanalysis.salary import Salary

from bkanalysis.managers.transformation_manager import TransformationManager
from bkanalysis.managers.manager_helper import is_ccy

from plotly.colors import sample_colorscale
import numpy as np


class FigureManager:
    """Class to prepare the data for the UI"""

    __DATE_FORMAT = "%Y-%m-%d"

    # label for the mark-to-market capital gain bar; must not collide with the "Capital Gain"
    # FullType used for realised capital transactions
    MARKET_CAPITAL_GAIN_LABEL = "Market Gains"

    # everything else is spending, in every figure (see is_spending)
    NOT_SPENDING_MASTER_TYPES = ["Income", "Intra-Account Transfers", "Ex. Income", "Tax"]

    def __init__(self, transformation_manager: TransformationManager):
        self.transformation_manager = transformation_manager
        self._iat_types = IatIdentification.iat_types + ["C", "S"]

    @staticmethod
    def is_spending(flows: pd.DataFrame) -> pd.Series:
        """Which rows of get_flow_values are spending, by the mapping files (unmapped rows are)."""
        return ~flows.FullMasterType.isin(FigureManager.NOT_SPENDING_MASTER_TYPES)

    def __prepare_timeseries_label(self, labels, max_labels: int = 20, max_char: int = 20):
        """prepares the label for the hover"""
        total_amt = sum([l[1] for l in labels])
        total_label = f"<br><br>TOTAL: {total_amt:,.0f}" if total_amt != 0 else ""

        if len(labels) < max_labels:
            try:
                return "<br>".join([f"{v:>7,.0f}: {k[:max_char] if isinstance(k,str) else ''}" for (k, v, t, s) in labels]) + total_label
            except TypeError:
                return ""

        threshold = sorted([abs(v) for (k, v, t, s) in labels], reverse=True)[max_labels - 1]
        largest_labels = [(k, v) for (k, v, t, s) in labels if abs(v) > threshold]
        remainging_amount = sum([v for k, v, t, s in labels]) - sum([v for k, v in largest_labels])
        largest_labels = sorted(
            {**dict(largest_labels), **{"OTHER": remainging_amount}}.items(),
            key=lambda item: -abs(item[1]),
        )
        return "<br>".join([f"{v:>7,.0f}: {k[:25]}" for (k, v) in largest_labels]) + total_label

    def __get_timeseries_annotations(self, labels: pd.Series, annotation_count: int = 3) -> list:
        """returns the annotations for the figure"""
        result = [(index, *tup) for index, sublist in labels.items() for tup in sublist if tup[2] not in self._iat_types]
        df_annotations = (
            pd.DataFrame(result, columns=["Date", "MemoMapped", "TransactionValue", "Type", "SubType"])
            .sort_values(by="TransactionValue", ascending=True)
            .iloc[:annotation_count]
            .reset_index(drop=True)
        )

        df_annotations["Annotation"] = [
            f"{memo[:20]}: {tv:,.0f}" for memo, tv in zip(df_annotations["MemoMapped"], df_annotations["TransactionValue"])
        ]

        return df_annotations.groupby("Date").agg({"Annotation": lambda x: "<br>".join(x)})

    def get_figure_timeseries(
        self, date_range: list = None, account: str | list = None, annotation_count: int = 3, salary_and_spending: bool = False
    ) -> go.Figure:
        """plots the timeseries of the account value; salary_and_spending: with the line of get_salary_and_spending_line"""
        df_values_timeseries = self.transformation_manager.get_values_timeseries(date_range, account)
        df_annotations = self.__get_timeseries_annotations(df_values_timeseries["TransactionValue_list"], annotation_count=annotation_count)

        fig = go.Figure(
            data=go.Scatter(
                x=df_values_timeseries.index,
                y=df_values_timeseries["Value"],
                hovertext=df_values_timeseries["TransactionValue_list"].apply(self.__prepare_timeseries_label),
            ),
        )

        fig.update_layout(
            title="Total Wealth",
            xaxis_title="Date",
            yaxis_title="Currency",
            margin=dict(t=50),
        )

        if salary_and_spending and len(df_values_timeseries) > 0:
            line = self.get_salary_and_spending_line(df_values_timeseries["Value"], account)
            fig.data[0].name = "Total wealth"
            fig.add_trace(
                go.Scatter(
                    x=line.index,
                    y=line,
                    name="Salary and spending only",
                    line=dict(color="#2a9d5c"),
                    visible="legendonly",  # hidden until clicked in the legend
                    customdata=line - line.iloc[0],
                    hovertemplate="%{x|%d %b %Y}: %{y:,.0f}<br>Since the start: %{customdata:+,.0f}",
                )
            )
            fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"))

        i = 0
        for annotation_date in df_annotations.index:
            ann_text = df_annotations.loc[annotation_date]["Annotation"]
            fig.add_annotation(
                x=annotation_date,
                y=df_values_timeseries.loc[annotation_date]["Value"],
                xref="x",
                yref="y",
                text=ann_text,
                showarrow=True,
                font=dict(family="Courier New, monospace", size=12, color="#ffffff"),
                align="center",
                arrowhead=2,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor="#636363",
                ax=20,
                ay=(-100 if (i % 4) == 0 else 50 if (i % 3) == 0 else -50 if (i % 2) == 0 else 100),
                bordercolor="#c7c7c7",
                borderwidth=2,
                borderpad=4,
                bgcolor="#ff7f0e",
                opacity=0.65,
            )
            i = i + 1

        return fig

    def get_salary_and_spending_line(self, wealth: pd.Series, account: str | list = None) -> pd.Series:
        """What `wealth` (by date) would be if, after its first date, only the salary (with the bonus) and the spending
        had moved it: no market gains, tax, one-off income nor transfers. Same definitions as get_saving_ratio."""
        flows = self.transformation_manager.get_flow_values(wealth.index[0], wealth.index[-1], account)
        is_salary = (flows.FullType == "Salary") & (flows.FullMasterType == "Income")
        flows = flows[is_salary | self.is_spending(flows)].reset_index()
        flows = flows[flows.Date > wealth.index[0]]  # those of the first date are in its value already
        daily = flows.groupby("Date").Value.sum().astype(float)
        return float(wealth.iloc[0]) + daily.reindex(wealth.index, fill_value=0.0).cumsum()

    def get_total_wealth(self, date: datetime = None) -> float:
        """returns the total wealth at the given date"""
        df_values_timeseries = self.transformation_manager.get_values_timeseries()
        if date is None:
            return df_values_timeseries.iloc[-1]["Value"]
        return df_values_timeseries.loc[date]["Value"]

    @staticmethod
    def __get_title_sunburst(dates, total_spend):
        """returns the title of the sunburst chart"""
        if dates is not None:
            return (
                f"Spending Breakdown for {min(dates).strftime(FigureManager.__DATE_FORMAT)} to "
                f"{max(dates).strftime(FigureManager.__DATE_FORMAT)}"
                f" (Total Spend: {total_spend:,.0f})"
            )
        return f" (Total Spend: {total_spend:,.0f})"

    def get_figure_sunburst(
        self,
        date_range: list = None,
        account: str = None,
        include_iat=False,
        how="out",
        spending_only: bool = False,
    ) -> go.Figure:
        """plots a sunburst of the account transactions

        spending_only keeps the spending rows only (see is_spending); without it
        an income category whose net is negative would be rendered as if it were spending.

        The headline total is the *net* of every remaining category, so it reconciles with a
        total-spend figure computed as `flows[is_spending(flows)].Value.sum()`.
        The wedges themselves can only show the categories that net negative (i.e. positive once
        flipped), because a sunburst cannot render a negative slice; categories that net positive
        (refunds, cash-back) are therefore excluded from the geometry but still counted in the title.
        """
        df_expenses = self.transformation_manager.get_flow_values(
            date_range[0], date_range[1], account, how=how, include_iat=include_iat
        ).reset_index(drop=True)
        if spending_only:
            df_expenses = df_expenses[self.is_spending(df_expenses)]
        df_expenses["Value"] = (-1) * df_expenses["Value"].astype(float)

        path = ["FullType", "FullSubType", "MemoMapped"]
        df_expenses = pd.pivot_table(df_expenses, values="Value", index=path, aggfunc="sum").reset_index()
        total_spend = df_expenses["Value"].sum()
        df_expenses = df_expenses[df_expenses.Value > 0]
        df_expenses["formatted_value"] = df_expenses["Value"].apply(lambda x: f"${x:,.0f}" if x < 10000 else f"${x/1000:,.0f}K")

        title = self.__get_title_sunburst(date_range, total_spend)
        fig = px.sunburst(df_expenses, path=path, values="Value", title=title)

        # Add custom hovertemplate
        fig.update_traces(
            hovertemplate="<b>%{label}</b><br>Value: %{value:$,.0f}",
        )

        return fig

    def get_figure_bar(
        self,
        category,
        label,
        show_count: int = 5,
        date_range: list = None,
        account: str = None,
        how: str = "out",
        include_iat=False,
        return_bar: bool = True,
    ):
        """plots a bar chat showing the monthly spending by category"""
        df_expenses = self.transformation_manager.get_flow_values(date_range[0], date_range[1], account, how=how, include_iat=include_iat)
        df_expenses["Value"] = (-1) * df_expenses["Value"]
        key = next(iter(category))

        if key not in df_expenses.columns:
            return px.bar(
                pd.DataFrame(columns=["Month", label, "Value"]),
                x="Month",
                y="Value",
                color=label,
                text=label,
                title=f"{category[key]} Spending",
            )

        df_expenses = df_expenses[df_expenses[key] == category[key]].reset_index()[["Date", label, "Value"]]

        if len(df_expenses) == 0:
            return px.bar(
                pd.DataFrame(columns=["Month", label, "Value"]),
                x="Month",
                y="Value",
                color=label,
                text=label,
                title=f"{category[key]} Spending",
            )

        df_expenses["Date"] = pd.to_datetime(df_expenses["Date"])
        df_expenses = df_expenses.groupby([df_expenses["Date"].dt.to_period("M"), label])["Value"].sum().reset_index()
        df_expenses = df_expenses.rename(columns={"Date": "Month"})
        df_expenses["Month"] = df_expenses["Month"].astype(str)

        category_totals = df_expenses.groupby(label)["Value"].sum().astype(float)

        top_categories = self.get_top_categories(category_totals, show_count)

        df_expenses[label] = df_expenses[label].apply(lambda x: x if x in top_categories else "Others")
        df_expenses_aggregated = df_expenses.groupby(["Month", label], as_index=False)["Value"].sum()

        if return_bar:
            fig = px.bar(df_expenses_aggregated, x="Month", y="Value", color=label, text=label, title=f"{category[key]} Spending")

            # Add custom hovertemplate
            fig.update_traces(
                hovertemplate="<b>%{text}</b><br>Value: %{value:$,.0f}",
            )

            return fig
        else:
            # Aggregate expenses by Month and Category
            df_expenses_aggregated = df_expenses.groupby(["Month", label], as_index=False)["Value"].sum()

            # Compute total sum per category and sort columns by total value (descending)
            category_totals = df_expenses_aggregated.groupby(label)["Value"].sum()
            sorted_categories = category_totals.sort_values(ascending=False).index.tolist()

            # Compute stacked totals with sorted order
            stacked_totals = df_expenses_aggregated.pivot(index="Month", columns=label, values="Value").fillna(0)
            stacked_totals = stacked_totals[sorted_categories]  # Enforce largest-to-smallest order
            stacked_totals = stacked_totals.cumsum(axis=1)  # Compute cumulative stacked values

            # Reorder df_expenses_aggregated to match sorted order
            df_expenses_aggregated[label] = pd.Categorical(df_expenses_aggregated[label], categories=sorted_categories, ordered=True)

            # Create stacked line chart
            fig = px.line(
                df_expenses_aggregated,
                x="Month",
                y="Value",
                color=label,
                title=f"{category[key]} Spending",
                line_group="MemoMapped",
                category_orders={label: sorted_categories},  # Enforce order in the plot
                text=label,
            )

            # Enable stacking
            fig.update_traces(
                mode="lines+markers",
                stackgroup="one",
                hovertemplate="<b>%{text}: %{y:$,.0f}<extra></extra>",
            )

            # Adjust label positioning
            for memo in sorted_categories:  # Iterate in sorted order
                df_memo = df_expenses_aggregated[df_expenses_aggregated[label] == memo]

                # Find the month where this category has the maximum value
                max_idx = df_memo["Value"].idxmax()
                max_month = df_memo.loc[max_idx, "Month"]

                # Get the stacked value at that month
                stacked_value = stacked_totals.loc[max_month, memo]
                y_shift = -0.025 * stacked_value

                # Find the corresponding color from the figure traces
                trace_color = None
                for trace in fig.data:
                    if trace.name == memo:
                        trace_color = trace.line.color
                        break  # Stop searching once we find it

                fig.add_annotation(
                    x=max_month,  # Shift right
                    y=stacked_value + y_shift,  # Shift below
                    text=memo,
                    showarrow=False,
                    font=dict(size=12, color="black"),
                    xanchor="center",
                    yanchor="top",  # Ensures label is always below the point,
                    bgcolor="rgba(0,0,0,0)",  # Set background color to match line
                    bordercolor=trace_color,  # Set border color to match
                    borderwidth=2,
                    borderpad=1,  # Add some padding for rounded effect
                )

            return fig

    @staticmethod
    def get_top_categories(category_totals, show_count: int = 5, target_coverage: float = 0.8, max_count: int = 10):
        """get the top categories, if show_count is not None, returns the N to categories where N = show_count.
        otherwise, calcualte N such that the N categories represent cover target_coverage percent of the total"""
        if show_count is None:
            # Calculate total sum of all categories
            total_sum = category_totals.sum()

            # Calculate cumulative sum and find the index for top categories that represent more than 80% of the total
            category_totals_sorted = category_totals.sort_values(ascending=False)
            cumulative_sum = category_totals_sorted.cumsum()

            cum_coverage = cumulative_sum[cumulative_sum <= total_sum * target_coverage]
            if len(cum_coverage) > max_count:
                top_n = cum_coverage.index[max_count - 1]
            elif len(cum_coverage) > 0:
                top_n = cum_coverage.index[-1]
            else:
                # the largest category alone covers more than target_coverage: show it on its own
                top_n = category_totals_sorted.index[0]

            # Get the top categories
            top_categories = category_totals_sorted.loc[:top_n].index
        else:
            top_categories = category_totals.nlargest(show_count).index
        return top_categories

    def get_category_breakdown(
        self, category, label, row_limit: int = 5, date_range: list = None, account: str = None, how: str = "out", include_iat=False
    ):
        """Return the top categories based on the provided filter"""
        key = next(iter(category))
        df_expenses = self.transformation_manager.get_flow_values(date_range[0], date_range[1], account, how=how, include_iat=include_iat)

        if key not in df_expenses.columns:
            return pd.DataFrame(columns=["MemoMapped", "Value"])

        df_expenses = df_expenses[df_expenses[key] == category[key]].reset_index()[["Date", label, "Value"]]

        if len(df_expenses) == 0:
            return pd.DataFrame(columns=["MemoMapped", "Value"])

        return (
            pd.DataFrame(pd.pivot_table(df_expenses, index=label, values="Value", aggfunc="sum").to_records())
            .sort_values("Value")
            .reset_index(drop=True)[:row_limit]
        )

    def get_figure_waterfall(
        self,
        date_range: list = None,
        account: str = None,
        how: str = "both",
        include_iat=False,
        salary_override: Salary = None,
        include_capital_gain: bool = True,
        display_name=str,
    ):
        """plots a waterfall chat showing the spending/incomes by category; `display_name` turns a category into its label"""
        df_expenses = self.transformation_manager.get_flow_values(
            date_range[0], date_range[1], account, how=how, include_iat=include_iat, include_full_types=True
        )
        categorised_flows = df_expenses.reset_index(drop=True).groupby("FullType")["Value"].sum().sort_values(ascending=False)

        if salary_override is not None:
            categorised_flows = categorised_flows.drop("Salary", axis=0, errors="ignore")
            for p in salary_override.payrolls:
                categorised_flows.loc[p] = salary_override.actual_salaries[p]
            categorised_flows.loc["Salary Carried Over"] = salary_override.total_received_salary_from_previous_year

        threshold = 2000
        small_flows = (
            categorised_flows[
                (categorised_flows > -threshold) & (categorised_flows < threshold) & (categorised_flows.index != "Others")
            ].sum()
            + categorised_flows.get("Others", 0.0)
        )
        categorised_flows = categorised_flows[
            (categorised_flows < -threshold) | (categorised_flows > threshold) | (categorised_flows.index == "Others")
        ]
        categorised_flows.loc["Others"] = small_flows

        if include_capital_gain:
            # NB: a distinct label on purpose. "Capital Gain" already exists as a FullType (realised
            # capital transactions booked as flows); writing to that key would silently overwrite it
            # with the mark-to-market number and drop the realised amount from the waterfall.
            categorised_flows[FigureManager.MARKET_CAPITAL_GAIN_LABEL] = self.transformation_manager.get_values_by_asset(
                date_range=date_range, account=account
            )["CapitalGain"].sum()

        # a plateau: the incomes from the largest, then the spending from the smallest
        categorised_flows = categorised_flows.astype(float).sort_values(ascending=False)
        # not "savings": this sums every flow (tax, dividends, one-offs), the saving rate only salary and spending
        total_label = "Wealth change" if include_capital_gain else "Wealth change excl. market"
        total = categorised_flows.sum()
        # a heading (no value) above the incomes and one above the spending; bold, so never the name of a category
        rows = []
        for heading, flows in (
            ("<b>Income</b>", categorised_flows[categorised_flows >= 0]),
            ("<b>Spending</b>", categorised_flows[categorised_flows < 0]),
        ):
            if not flows.empty:
                rows += [(heading, None), *((display_name(name), value) for name, value in flows.items())]
        rows.append((f"<b>{display_name(total_label)}</b>", total))
        labels, values = [label for label, _ in rows], [value for _, value in rows]
        amounts = ["" if x is None else f"{'−' if x < 0 else '+'}${abs(x):,.0f}" for x in values]

        # The "total" measure is drawn by Plotly as the running sum of the preceding "relative" bars, whatever the value
        # supplied for it.
        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                measure=["relative"] * (len(rows) - 1) + ["total"],
                y=list(range(len(rows))),  # not the labels: two employers can share a display name, and equal positions would overlap
                customdata=labels,
                x=values,
                text=amounts,
                textposition="outside",
                cliponaxis=False,
                increasing_marker_color="#3D9970",
                decreasing_marker_color="#FF4136",
                totals_marker_color="#4499FF",
                connector_line={"color": "#999999", "width": 1},
                hovertemplate="%{customdata}: %{text}<extra></extra>",
            )
        )

        title = f"Income/Spending Summary {date_range[1].year}" if date_range is not None else "Income/Spending Summary"
        # rows shaded in turn, from the label to the bar; the labels are annotations, as Plotly can't left-align an axis' own
        label_width = 32 + 7 * max(len(re.sub("<.*?>", "", label)) for label in labels)
        for i, label in enumerate(labels):
            fig.add_annotation(
                xref="paper", x=0, xanchor="left", xshift=(8 if label.startswith("<b>") else 20) - label_width, y=i, yref="y", showarrow=False, text=label, font_size=13
            )
            fig.add_shape(
                type="rect", xref="paper", x0=-1, x1=1, y0=i - 0.5, y1=i + 0.5, layer="below",
                fillcolor="#b9cbe0" if values[i] is None else "#d9e4f1" if i % 2 == 0 else "#ffffff", line={"color": "#b8c4d2", "width": 1},
            )
        fig.add_hline(y=len(amounts) - 1.5, line_color="#999999", line_width=1)
        steps = categorised_flows.cumsum()
        room = (max(steps.max(), 0) - min(steps.min(), 0)) * 0.15  # for the amounts beside the bars
        fig.update_xaxes(range=[min(0, steps.min() - room), max(0, steps.max()) + room])
        fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=True, zerolinecolor="#cccccc")
        fig.update_yaxes(range=[len(amounts) - 0.5, -0.5], showgrid=False, showticklabels=False)
        fig.update_layout(showlegend=False, margin=dict(t=50, l=label_width, r=10, b=10), height=60 + 28 * len(amounts), title=title)
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")

        return fig

    def get_asset_plot(self, df, asset):
        """plot asset information: Quantity, Unit Price, Total Value"""

        # spacing 0.22: the price axis title (right of the first plot) and the value axis title (left of the second)
        # share the gap between the plots; at 0.15 they overlap
        fig = make_subplots(rows=1, cols=2, specs=[[{"secondary_y": True}, {"secondary_y": True}]], horizontal_spacing=0.22)

        if asset not in df.index:
            return fig

        fig.add_trace(go.Scatter(x=df.loc[asset].index, y=df.loc[asset].Quantity_cumsum, name="Asset Quantity"), row=1, col=1)

        fig.add_trace(
            go.Scatter(x=df.loc[asset].index, y=df.loc[asset].AssetPriceInRefCurrency, name="Asset Price"), secondary_y=True, row=1, col=1
        )

        fig.add_trace(go.Scatter(x=df.loc[asset].index, y=df.loc[asset].Value, name="Total Asset Value"), row=1, col=2)

        fig.update_layout(
            title=f"{asset} Investment Evolution",
            margin=dict(t=50, b=20, r=0, l=0, pad=4),
            yaxis=dict(
                title=dict(text="Asset Quantity"),
            ),
            yaxis2=dict(
                title=dict(text="Asset Unit Price (USD)"),
                tickmode="auto",  # plotly.js 4 syncs a secondary axis' ticks to the primary's by default: odd values
            ),
            yaxis3=dict(
                title=dict(text="Total Value (USD)"),
            ),
            showlegend=False
        )

        return fig

    def get_capital_gain_brkdn(self, date_range, target_coverage: float = 0.95, asset_to_plot: str = None):
        """Get a Breakdown of the Capital Gain: the table (the assets within target_coverage, the other assets, the
        investments' subtotal, the cash, property & loans, then the total) and the plot of `asset_to_plot` (an
        AssetMapped; default, or not an asset of the range: the largest one)."""
        df = self.transformation_manager.get_values_by_asset(date_range)
        df_capital_gain = df.groupby("AssetMapped").agg(
            {"CapitalGain": "sum", "AssetPriceInRefCurrency": ["first", "last"], "Value": "first"}
        )

        df_cap_excl_ccy = df_capital_gain[[not is_ccy(idx) for idx in df_capital_gain.index]]

        df_cap_excl_ccy.columns = [" ".join(col).strip() for col in df_cap_excl_ccy.columns.values]
        df_cap_excl_ccy = df_cap_excl_ccy.rename(
            columns={
                "CapitalGain sum": "CapitalGain",
                "AssetPriceInRefCurrency first": "StartPrice",
                "AssetPriceInRefCurrency last": "EndPrice",
                "Value first": "StartValue",
            }
        )

        df_cap_excl_ccy["AbsCapitalGain"] = df_cap_excl_ccy["CapitalGain"].abs()
        df_cap_excl_ccy = df_cap_excl_ccy.sort_values(by="AbsCapitalGain", ascending=False)
        df_cap_excl_ccy = df_cap_excl_ccy.reset_index()

        cumulative_sum = df_cap_excl_ccy["AbsCapitalGain"].cumsum()
        total_sum = df_cap_excl_ccy["AbsCapitalGain"].sum()
        cum_coverage = cumulative_sum[cumulative_sum <= total_sum * target_coverage]

        df_cap_excl_ccy["Return"] = (df_cap_excl_ccy["EndPrice"] - df_cap_excl_ccy["StartPrice"]) / df_cap_excl_ccy["StartPrice"]

        # the assets within target_coverage (positions 0..last, so last + 1 rows); empty coverage: the largest asset
        # alone is above target_coverage (e.g. a single asset), show it
        rows_shown = cum_coverage.index[-1] + 1 if len(cum_coverage) > 0 else 1
        df_out = df_cap_excl_ccy.iloc[:rows_shown].set_index("AssetMapped")[["StartValue", "CapitalGain", "Return"]]
        # the assets not listed as one row, then the investments' subtotal, and everything held in a currency (cash, but
        # also property and loans), so that the table adds up to the total wealth's capital gain
        others = df_cap_excl_ccy.iloc[rows_shown:]
        currencies = df_capital_gain[[is_ccy(idx) for idx in df_capital_gain.index]]
        summary = []
        if len(others) > 0:
            summary.append(["Other assets", others.StartValue.sum(), others.CapitalGain.sum()])
        summary.append(["All investments", df_cap_excl_ccy.StartValue.sum(), df_cap_excl_ccy.CapitalGain.sum()])
        if len(currencies) > 0:
            summary.append(["Cash, property & loans", currencies[("Value", "first")].sum(), currencies[("CapitalGain", "sum")].sum()])
        summary.append(["Total", df_capital_gain[("Value", "first")].sum(), df_capital_gain[("CapitalGain", "sum")].sum()])
        df_total = pd.DataFrame(columns=["AssetMapped", "StartValue", "CapitalGain"], data=summary).set_index("AssetMapped")
        df_total["Return"] = df_total["CapitalGain"] / df_total["StartValue"].where(df_total["StartValue"] != 0)

        if len(df_out.index) == 0:
            return df_total, None
        # by name, not by position: a table the user clicked may come from earlier data (ranked differently)
        if asset_to_plot is not None and asset_to_plot in set(df_cap_excl_ccy["AssetMapped"]):
            return pd.concat([df_out, df_total]), self.get_asset_plot(df, asset_to_plot)
        return pd.concat([df_out, df_total]), self.get_asset_plot(df, df_out.index[0])

    def get_saving_ratio(self, year=None, month=None, include_capital=False, include_bonus=False, until=None, date_range=None):
        """(salary - spending) / salary for a year or a month, in the reference currency; `until`: only the
        transactions up to that date. date_range: [start, end], instead of a year or a month."""
        if year is None:
            year = datetime.now().year
        start = pd.Timestamp(year, month or 1, 1)
        end = start + (pd.offsets.YearEnd() if month is None else pd.offsets.MonthEnd())
        if date_range is not None:
            start, end = date_range
        if until is not None:
            end = min(end, pd.Timestamp(until))
        flows = self.transformation_manager.get_flow_values(start, end)
        df_income = flows[flows.FullMasterType.isin(["Income"])]

        expenses = flows[self.is_spending(flows)].Value.sum()

        if not include_capital:
            df_income = df_income[(df_income.FullType == "Salary")]
        if not include_bonus:
            df_income = df_income[(df_income.FullSubType != "UBS Bonus")]

        income = df_income.Value.sum()
        if income == 0:
            # no income in the period: the saving ratio is undefined
            return float("nan")
        return (income + expenses) / income

    def get_saving_rate_breakdown(self, years: list, groups: dict, until: pd.Timestamp = None):
        """What makes the saving rate of each year, in the reference currency, by (group, detail) and year: the salary
        without bonus, and the spending. groups: {name: [FullTypes]}; the other FullTypes go to "Others". The detail is
        the FullSubType, or the FullType in a group of several FullTypes. until: stop every year at that day and month."""
        flows = self.transformation_manager.get_flow_values(pd.Timestamp(min(years), 1, 1), pd.Timestamp(max(years), 12, 31))
        flows = flows.reset_index()
        if until is not None:
            flows = flows[flows.Date.dt.month * 100 + flows.Date.dt.day <= until.month * 100 + until.day]
        flows["Year"] = flows.Date.dt.year
        flows["Value"] = flows.Value.astype(float)
        group_of = {full_type: group for group, full_types in groups.items() for full_type in full_types}
        flows["Group"] = flows.FullType.map(group_of).fillna("Others")
        by_subtype = flows.Group.isin([group for group, full_types in groups.items() if len(full_types) == 1])
        flows["Detail"] = flows.FullSubType.where(by_subtype | (flows.FullType == "Salary"), flows.FullType)
        flows["Detail"] = flows.Detail.replace(" ", "Unspecified")

        is_salary = (flows.FullType == "Salary") & (flows.FullMasterType == "Income") & (flows.FullSubType != "UBS Bonus")
        salary, spending = flows[is_salary].assign(Group="Salary"), flows[self.is_spending(flows)]
        return tuple(
            (sign * rows.groupby(["Group", "Detail", "Year"]).Value.sum()).unstack(fill_value=0.0).reindex(columns=years, fill_value=0.0)
            for rows, sign in ((salary, 1), (spending, -1))
        )

    def get_figure_saving_rate_history(self, years: list, groups: dict, labels: dict = None) -> go.Figure:
        """The saving rate of each year and, below, the share of the salary each group of spending takes: a column
        adds up to 100% with the rate. labels: how to show a year, e.g. {2026: "2026 to date"}."""
        salary, spending = self.get_saving_rate_breakdown(years, groups)
        salary, spending = salary.sum(), spending.groupby(level="Group").sum()
        salary = salary.where(salary > 0)  # no salary: no rate
        share = spending / salary * 100
        share = share.loc[share.iloc[:, -1].sort_values(ascending=False).index]
        rates = (100 - share.sum(skipna=False)).where(salary.notna())
        with_bonus = [self.get_saving_ratio(year, include_bonus=True) * 100 for year in years]
        x = [(labels or {}).get(year, str(year)) for year in years]

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.4, 0.6],
            vertical_spacing=0.09,
            subplot_titles=("Saving rate, without bonus", "Where the salary went: % of the salary without bonus"),
        )
        fig.add_trace(
            go.Bar(
                x=x,
                y=rates,
                marker_color="#257de0",
                width=0.55,
                text=["" if pd.isna(r) else f"<b>{r:.1f}%</b>" for r in rates],
                textposition="outside",
                cliponaxis=False,
                customdata=list(zip(salary, spending.sum(), with_bonus)),
                hovertemplate="%{x}: %{y:.1f}% (%{customdata[2]:.1f}% with bonus)<br>Salary: $%{customdata[0]:,.0f}"
                "<br>Spending: $%{customdata[1]:,.0f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Heatmap(
                x=x,
                y=share.index,
                z=share,
                text=(share.round() + 0).map(lambda v: "" if pd.isna(v) else f"{v:.0f}%"),  # + 0: no "-0%"
                texttemplate="%{text}",
                customdata=spending.loc[share.index],
                hovertemplate="%{y}, %{x}: $%{customdata:,.0f}<br>%{z:.1f}% of the salary<extra></extra>",
                colorscale=[[0, "#f4f8fd"], [1, "#6ea8ea"]],
                zmin=0,
                zmax=20,  # beyond it (a renovation), the colour would hide the other differences
                showscale=False,
                xgap=2,
                ygap=2,
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(ticksuffix="%", rangemode="tozero", row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=2, col=1)
        fig.update_xaxes(type="category", showticklabels=True)
        fig.update_layout(height=640, showlegend=False, margin=dict(t=40, b=30, l=10, r=10))
        return fig

    def get_figure_saving_rate_change(
        self, year: int, compared_with: list, groups: dict, until: pd.Timestamp = None
    ) -> go.Figure:
        """Why the saving rate of `year` differs from that of the `compared_with` years (their average amounts): the
        points each group of spending adds or takes, and those due to the salary, the spending being unchanged.

        The groups of spending that move the rate by a point or more are broken down below their bar.
        until: the last date of a year in progress, to compare it with the same period of the other years."""
        salary, spending = self.get_saving_rate_breakdown(sorted({*compared_with, year}), groups, until)
        salary_before, salary_after = salary[compared_with].mean(axis=1).sum(), salary[year].sum()
        if not (salary_before > 0 and salary_after > 0):
            return go.Figure(layout={"title": "No salary to compare"})
        spent_before, spent_after = spending[compared_with].mean(axis=1).sum(), spending[year].sum()

        detail = pd.concat([salary, spending])
        detail = pd.DataFrame({"before": detail[compared_with].mean(axis=1), "after": detail[year]})
        # points per dollar: they add up to rate_after - rate_before
        per_dollar = pd.Series(-100 / salary_after, index=detail.index)
        per_dollar["Salary"] = 100 * spent_before / (salary_before * salary_after)
        detail["points"] = (detail.after - detail.before) * per_dollar

        rows = []  # (label, before, after, points, is a detail)
        for group, total in detail.groupby(level="Group").sum().sort_values("points", ascending=False).iterrows():
            rows.append((f"<b>{group}</b>", *total, False))
            parts = detail.loc[group]
            # not the salary: a change of employer would be two huge opposite bars
            if group == "Salary" or abs(total.points) < 1 or len(parts) == 1:
                continue
            shown = parts[parts.points.abs() >= 0.3]
            shown = shown.loc[shown.points.abs().nlargest(6).index].sort_values("points", ascending=total.points < 0)
            rows += [(name, *part, True) for name, part in shown.iterrows()]
            rest = parts.drop(shown.index).sum()
            if abs(rest.points) >= 0.05:
                rows.append(("Other", *rest, True))

        def amount(value):
            if abs(value) < 50:
                return "$0"
            return f"{'-' if value < 0 else ''}${abs(value) / 1000:,.{0 if abs(value) >= 10000 else 1}f}K"

        rate_before, rate_after = (1 - spent_before / salary_before) * 100, (1 - spent_after / salary_after) * 100
        names = ", ".join(str(y) for y in sorted(compared_with))
        if len(compared_with) > 1:
            names = f"the average of {names}"
        if until is not None:
            names += f", each up to {until:%d-%b}"
        colors = {(True, False): "#257de0", (False, False): "#f47230", (True, True): "#a8cbf3", (False, True): "#fbc7ac"}
        fig = go.Figure(
            go.Bar(
                x=[row[3] for row in rows],
                y=list(range(len(rows))),
                orientation="h",
                marker_color=[colors[row[3] >= 0, row[4]] for row in rows],
                width=[0.5 if row[4] else 0.8 for row in rows],
                text=[f"{row[3]:+.1f}  ({amount(row[1])} → {amount(row[2])})" for row in rows],
                textfont_size=[10 if row[4] else 12 for row in rows],
                textposition="outside",
                cliponaxis=False,
                customdata=[row[0] for row in rows],
                hovertemplate="%{customdata}: %{x:+.1f} points<extra></extra>",
            )
        )
        reach = max(abs(row[3]) for row in rows)
        fig.update_xaxes(range=[-1.8 * reach, 1.8 * reach], title="points of saving rate")  # room for the labels
        fig.update_yaxes(
            tickvals=list(range(len(rows))),
            ticktext=[f"<span style='font-size:0.85em;color:#666666'>{row[0]}</span>" if row[4] else row[0] for row in rows],
            range=[len(rows) - 0.4, -0.6],
            showgrid=False,
        )
        fig.update_layout(
            title=f"Why the saving rate went from {rate_before:.1f}% to {rate_after:.1f}% ({rate_after - rate_before:+.1f} points)"
            f"<br><span style='font-size:0.8em'>{year} compared with {names}</span>",
            height=140 + 22 * len(rows),
            margin=dict(t=75, b=40, l=10, r=10),
        )
        return fig

    def get_income_vs_expenses(self, date_range: list = None, exclude_bonus: bool = True, exclude_iat: bool = True) -> go.Figure:
        """Generates a bar chart comparing salary vs spending, with the definitions of get_saving_ratio"""
        transactions = self.transformation_manager.get_flow_values(date_range[0], date_range[1], include_iat=not exclude_iat)
        transactions = transactions.reset_index().rename(columns={"Value": "Quantity"})
        transactions["Quantity"] = transactions["Quantity"].astype(float)

        if exclude_iat:
            transactions = transactions[~transactions.FullMasterType.isin(["Intra-Account Transfers"])]
        if exclude_bonus:
            transactions = transactions[~transactions.FullSubType.isin(["UBS Bonus"])]

        # transactions["Month"] = transactions["Date"].dt.to_period("M")
        df = transactions.copy()
        df["Month"] = df["Date"].dt.strftime("%Y-%m")
        df = df.sort_values("Month")

        # 1) Build a sorted list of your month labels
        months = sorted(df["Month"].unique())  # e.g. ["2024-01","2024-02",…]
        pos = {m: i for i, m in enumerate(months)}  # map each month to 0,1,2,…

        # 2) Aggregate incomes & expenses by FullType
        inc = df[df.FullType == "Salary"].groupby(["Month", "FullSubType"], observed=True, as_index=False).Quantity.sum()
        exp = (
            df[self.is_spending(df)]
            .groupby(["Month", "FullType", "FullSubType"], observed=True, as_index=False)
            .Quantity.sum()
            .assign(Quantity=lambda d: -d.Quantity)  # not abs(): a refund lowers the spending
        )

        inc_totals = inc.groupby("FullSubType")["Quantity"].sum().sort_values(ascending=False)
        inc_types = inc_totals.index.tolist()

        exp_rebucket_list = ["ATM", "Gifts", "Work Bill", " "]  # " ": unmapped
        exp_rebucket_map = {k: k if k not in exp_rebucket_list else "Others" for k in exp.FullType.unique()}
        exp["FullType"] = exp["FullType"].replace(exp_rebucket_map)

        exp_totals = exp.groupby("FullType")["Quantity"].sum().sort_values(ascending=False)
        exp_types = exp_totals.index.tolist()

        # 5) Generate wide-ranging palettes via interpolation
        n_inc, n_exp = len(inc_types), len(exp_types)
        x = np.linspace(0.2, 0.8, n_inc)
        cool_colors = sample_colorscale("PuBuGn", list(x))[::-1]
        x = np.linspace(0.0, 0.8, n_exp)
        warm_colors = sample_colorscale("YlOrRd", list(x))[::-1]

        # 3) Plot: shift incomes to the left, expenses to the right
        bar_width = 0.35
        group_spacing = 0.4

        fig = go.Figure()

        # stacked income bars (left of each month)
        for i, ftype in enumerate(inc_types):
            grp = pd.DataFrame(pd.pivot_table(inc[inc.FullSubType == ftype], index=['Month', 'FullSubType'], values='Quantity', aggfunc='sum').to_records())
            fig.add_trace(
                go.Bar(
                    x=[pos[m] - group_spacing / 2 for m in grp["Month"]],
                    y=grp["Quantity"],
                    name=ftype,
                    marker_color=cool_colors[i % len(cool_colors)],
                    width=bar_width,
                    hovertext=grp["Month"],  # not every month has its label on the axis
                    customdata=[f"{ft}: ${q:,.0f}" for (ft, q) in zip(grp.FullSubType, grp.Quantity)],
                    hovertemplate="%{hovertext}, %{customdata}<extra></extra>",
                )
            )

        # — stacked expense bars (warm colors, right) —
        for i, ftype in enumerate(exp_types):
            grp = pd.DataFrame(pd.pivot_table(exp[exp.FullType == ftype], index=['Month', 'FullType'], values='Quantity', aggfunc='sum').to_records())
            fig.add_trace(
                go.Bar(
                    x=[pos[m] + group_spacing / 2 for m in grp["Month"]],
                    y=grp["Quantity"],
                    name=ftype,
                    marker_color=warm_colors[i % len(warm_colors)],
                    width=bar_width,
                    hovertext=grp["Month"],  # not every month has its label on the axis
                    customdata=[f"{ft}: ${q:,.0f}" for (ft, q) in zip(grp.FullType, grp.Quantity)],
                    hovertemplate="%{hovertext}, %{customdata}<extra></extra>",
                )
            )

        step = len(months) // 36 + 1  # over 3 years or so, not every month has its label: they would overlap
        fig.update_layout(
            barmode="stack",
            title=f"Monthly Salary ({'excl.' if exclude_bonus else 'incl.'} bonus) versus Spending by Type",
            xaxis=dict(tickmode="array", tickvals=list(pos.values())[::step], ticktext=months[::step], title="Month"),
            yaxis=dict(title="Amount"),
            margin=dict(t=50, b=5, l=0, r=0),
        )

        return fig
