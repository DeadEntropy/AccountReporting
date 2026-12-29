"""The month's budget for the tablet page (tablet.py): what is spent, what is still to come, and what is left.

The plan is a JSON file outside the repo (BUDGET_PATH), because its amounts are personal. Format: see README.md."""

import calendar
import datetime as dt
import json

import pandas as pd

NOT_SPENDING = ["Income", "Intra-Account Transfers", "Ex. Income", "Tax"]  # as in FigureManager's saving rate
REFUND_DAYS = 120  # a refund goes back to a purchase at most this old


def load_plan(path: str) -> dict:
    """The plan. ValueError if its screen names a category that isn't in it, or if there is no catch-all category."""
    with open(path, encoding="utf-8") as file:
        plan = json.load(file)
    names = {c["name"] for c in plan["categories"]}
    if len(names) != len(plan["categories"]):
        raise ValueError("categories: a name is used twice")
    screen = plan["screen"]
    shown = [*screen["bills"], *(line["category"] for line in [*screen["month"], *screen["year"]])]
    if unknown := sorted(set(shown) - names):
        raise ValueError(f"screen: not in the categories: {', '.join(unknown)}")
    if len(shown) != len(set(shown)):
        raise ValueError("screen: a category is listed twice")
    if not any("*" in c["match"] for c in plan["categories"]):
        raise ValueError('categories: none matches "*" (all the rest)')
    return plan


def month_budgets(category: dict) -> list:
    """The category's budget for each month, January first."""
    weights = category.get("months") or [1] * 12
    return [category["yearly"] * weight / sum(weights) for weight in weights]


def _categorise(plan: dict):
    """A function (type, sub-type, memo) -> category, from the `match` rules: the most precise rule wins."""
    with_memo, exact, whole_type, rest = [], {}, {}, None
    for category in plan["categories"]:
        for rule in category["match"]:
            parts = rule.split("|")
            if rule == "*":
                rest = category["name"]
            elif parts[1] == "*":
                whole_type[parts[0]] = category["name"]
            elif len(parts) == 3:
                with_memo.append((*parts, category["name"]))
            else:
                exact[tuple(parts)] = category["name"]

    def find(full_type, sub_type, memo):
        for rule_type, rule_sub_type, word, name in with_memo:
            if (rule_type, rule_sub_type) == (full_type, sub_type) and word.upper() in memo.upper():
                return name
        return exact.get((full_type, sub_type)) or whole_type.get(full_type) or rest

    return find


def get_spending(transactions: pd.DataFrame, plan: dict, start: dt.date) -> pd.DataFrame:
    """The spending from `start` on: Date, Category, MemoMapped, Value (reporting currency, spending positive)."""
    rates = plan["rates_to_usd"]
    df = transactions[(transactions.Date >= pd.Timestamp(start)) & transactions.Asset.isin(rates)]
    df = df[~df.FullMasterType.fillna("").str.strip().isin(NOT_SPENDING)]
    find = _categorise(plan)
    text = {column: df[column].fillna("").astype(str).str.strip() for column in ("FullType", "FullSubType", "MemoMapped")}
    spending = pd.DataFrame({
        "Date": df.Date,
        "Category": [find(*row) for row in zip(*text.values())],
        "MemoMapped": text["MemoMapped"],
        "Value": -df.Quantity.fillna(0) * df.Asset.map(rates),
    })
    return spending.reset_index(drop=True)


def refunds_to_purchase(spending: pd.DataFrame) -> pd.DataFrame:
    """Date each refund like its purchase: the latest one at the same shop, in the same category, of which at least
    that much isn't refunded yet. Without one, or without a shop's name, the refund stays at its own date."""
    spending = spending.copy()
    dates = spending.Date.copy()
    refundable = spending.Value.copy()
    refunds = spending[(spending.Value < 0) & (spending.MemoMapped != "")].sort_values("Date", kind="stable")
    for index, refund in refunds.iterrows():
        purchases = spending[
            (spending.MemoMapped == refund.MemoMapped) & (spending.Category == refund.Category)
            & (spending.Value > 0) & (refundable >= -refund.Value - 0.01)
            & spending.Date.between(refund.Date - pd.Timedelta(days=REFUND_DAYS), refund.Date)
        ]
        if len(purchases):
            purchase = purchases.Date.idxmax()
            dates[index] = spending.Date[purchase]
            refundable[purchase] += refund.Value
    spending["Date"] = dates
    return spending


def allowance(budgets: list, spent: list, month: int) -> float:
    """What a category may spend in `month` (1 to 12): what went over in an earlier month is taken off the months
    after it, evenly; a month with less than its share gives all it has, and the others the rest. What wasn't spent
    is saved, not carried over. 0: the year's budget is already used up."""
    allowed = list(budgets)
    for i in range(month - 1):
        over = max(spent[i] - allowed[i], 0.0)
        later = sorted(range(i + 1, 12), key=lambda m: allowed[m])  # the smallest first: their shortfall is shared
        for position, m in enumerate(later):
            cut = min(over / (len(later) - position), allowed[m])
            allowed[m] -= cut
            over -= cut
    return allowed[month - 1]


def get_month(transactions: pd.DataFrame, plan: dict, today: dt.date) -> dict:
    """The month of `today`: the whole budget in three parts (spent, still to come, left), and the lines to show.

    - Bills (screen.bills) are set aside every month at 1/12 of their year, whenever they are really paid; what is
      paid counts up to that amount.
    - Lines with `set_aside` (groceries...) are set aside too, but what goes over their budget counts.
    - The other lines follow `allowance`. The remaining categories have the plan's budget of the month."""
    month, screen = today.month, plan["screen"]
    transactions = transactions[transactions.Date < pd.Timestamp(today) + pd.Timedelta(days=1)]  # none from the future
    # from before the year, so that a January refund finds its December purchase, and counts there
    start = dt.date(today.year, 1, 1) - dt.timedelta(days=REFUND_DAYS)
    spending = refunds_to_purchase(get_spending(transactions, plan, start))
    spending = spending[spending.Date.dt.year == today.year]
    by_month = spending.pivot_table(index="Category", columns=spending.Date.dt.month, values="Value", aggfunc="sum")
    by_month = by_month.reindex(columns=range(1, 13)).fillna(0.0)
    spent = {c["name"]: by_month.loc[c["name"]].tolist() if c["name"] in by_month.index else [0.0] * 12
             for c in plan["categories"]}
    budgets = {c["name"]: month_budgets(c) for c in plan["categories"]}
    this_month = {name: values[month - 1] for name, values in spent.items()}

    def line(entry, budget, value, **more):
        return {"label": entry.get("label", entry["category"]), "spent": value, "budget": budget, **more}

    def year_of(name):
        return {"year_spent": sum(spent[name]), "year_budget": sum(budgets[name])}

    bills = [(this_month[name], sum(budgets[name]) / 12) for name in screen["bills"]]
    bills_budget = sum(budget for _, budget in bills)
    bills_paid = sum(min(max(value, 0.0), budget) for value, budget in bills)

    total_spent, to_come, flexible = bills_paid, bills_budget - bills_paid, 0.0
    set_aside, lines = bills_budget, []
    for entry in screen["month"]:
        name = entry["category"]
        value = this_month[name]
        if entry.get("set_aside"):
            budget = budgets[name][month - 1]
            set_aside += budget
            to_come += max(budget - value, 0.0)
        else:
            budget = allowance(budgets[name], spent[name], month)
            flexible += budget
        total_spent += value
        lines.append(line(entry, budget, value, **year_of(name)))

    listed = {*screen["bills"], *(entry["category"] for entry in screen["month"])}
    for name in budgets.keys() - listed:
        flexible += budgets[name][month - 1]
        total_spent += this_month[name]

    budget = set_aside + flexible
    last = transactions.Date.max()
    return {
        "month": f"{today:%B}",
        "days_left": calendar.monthrange(today.year, month)[1] - today.day,
        "data_to": f"{last.day} {last:%B %Y}",
        "trial": today.year != plan["year"],  # a year measured against another year's budget
        "budget": budget,
        "spent": total_spent,
        "to_come": to_come,
        "left": budget - total_spent - to_come,
        "flexible": flexible,
        "bills": {"spent": bills_paid, "budget": bills_budget},
        "lines": lines,
        "year": [line(entry, sum(budgets[entry["category"]]), sum(spent[entry["category"]])) for entry in screen["year"]],
    }
