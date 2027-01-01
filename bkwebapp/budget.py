"""The month's budget for the tablet page (tablet.py): what is spent, what is still to come, and what is left.

The plan is three JSON files in one folder outside the repo (BUDGET_PATH is the first), because its amounts are personal:
budget.json (the amounts), budget_dashboard.json (how they are grouped and shown), income.json (the savings target).
Format: see README.md."""

import calendar
import datetime as dt
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DASHBOARD_FILE, INCOME_FILE = "budget_dashboard.json", "income.json"  # next to the file of BUDGET_PATH
NOT_SPENDING = ["Income", "Intra-Account Transfers", "Ex. Income", "Tax"]  # as in FigureManager's saving rate
REFUND_DAYS = 120  # a refund goes back to a purchase at most this old


def _read(path: Path) -> dict:
    """A JSON file. ValueError if a name is used twice: JSON would silently keep the last one only."""
    def unique(pairs):
        if twice := [name for name, count in Counter(name for name, _ in pairs).items() if count > 1]:
            raise ValueError(f"{path.name}: used twice: {', '.join(twice)}")
        return dict(pairs)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def load_plan(path: str) -> dict:
    """The plan: year, target, rates_to_usd, lines (name -> group, match), budgets (line -> 12 amounts), screen.
    ValueError for a mistake that would show wrong figures."""
    path = Path(path)
    budget, dashboard, income = (_read(p) for p in (path, path.with_name(DASHBOARD_FILE), path.with_name(INCOME_FILE)))
    if budget["year"] != income["year"]:
        raise ValueError(f"{path.name} is for {budget['year']}, {INCOME_FILE} for {income['year']}")

    lines, screen = dashboard["lines"], dashboard["screen"]
    rules = Counter(rule for line in lines.values() for rule in line["match"])
    if wrong := [rule for rule, count in rules.items() if count > 1 or (rule != "*" and rule.count("|") != 1)]:
        raise ValueError(f"lines: a rule is used twice, or isn't Type|SubType: {', '.join(wrong)}")
    if "*" not in rules:
        raise ValueError('lines: none matches "*" (all the rest)')
    shown = [*screen["bills"], *(entry["line"] for entry in [*screen["month"], *screen["year"]])]
    if unknown := sorted(set(shown) - set(lines)):
        raise ValueError(f"screen: not in the lines: {', '.join(unknown)}")
    if len(shown) != len(set(shown)):
        raise ValueError("screen: a line is listed twice")

    find = _line_finder(lines)
    budgets = {name: [0.0] * 12 for name in lines}
    for full_type, sub_types in budget["budget"].items():
        for sub_type, entry in sub_types.items():
            weights = entry.get("months", [1] * 12)
            if len(weights) != 12 or sum(weights) <= 0:
                raise ValueError(f"{full_type}|{sub_type}: months must be 12 weights")
            name = find(full_type, sub_type)
            budgets[name] = [total + value for total, value in zip(budgets[name], month_budgets(entry))]
    for entry in [*screen["month"], *screen["year"]]:
        if "last_year" in entry and entry["last_year"] <= sum(budgets[entry["line"]]):
            raise ValueError(f"screen: {entry['line']}: last_year must be more than the year's budget")
    return {"year": budget["year"], "target": income["target"], "rates_to_usd": dashboard["rates_to_usd"],
            "lines": lines, "budgets": budgets, "screen": screen}


def month_budgets(entry: dict) -> list:
    """The amount of each month, January first."""
    weights = entry.get("months") or [1] * 12
    return [entry["yearly"] * weight / sum(weights) for weight in weights]


def _line_finder(lines: dict):
    """A function (type, sub-type) -> line, from the `match` rules: the most precise rule wins."""
    rules = {rule: name for name, line in lines.items() for rule in line["match"]}

    def find(full_type, sub_type):
        return rules.get(f"{full_type}|{sub_type}", rules.get(f"{full_type}|*", rules["*"]))

    return find


def get_spending(transactions: pd.DataFrame, plan: dict, start: dt.date) -> pd.DataFrame:
    """The spending from `start` on: Date, Line, MemoMapped, Value (reporting currency, spending positive)."""
    rates = plan["rates_to_usd"]
    df = transactions[(transactions.Date >= pd.Timestamp(start)) & transactions.Asset.isin(rates)]
    df = df[~df.FullMasterType.fillna("").str.strip().isin(NOT_SPENDING)]
    find = _line_finder(plan["lines"])
    text = {column: df[column].fillna("").astype(str).str.strip() for column in ("FullType", "FullSubType", "MemoMapped")}
    spending = pd.DataFrame({
        "Date": df.Date,
        "Line": [find(*row) for row in zip(text["FullType"], text["FullSubType"])],
        "MemoMapped": text["MemoMapped"],
        "Value": -df.Quantity.fillna(0) * df.Asset.map(rates),
    })
    return spending.reset_index(drop=True)


def refunds_to_purchase(spending: pd.DataFrame) -> pd.DataFrame:
    """Date each refund like its purchase: the latest one at the same shop, in the same line, of which at least
    that much isn't refunded yet. Without one, or without a shop's name, the refund stays at its own date."""
    spending = spending.copy()
    dates = spending.Date.copy()
    refundable = spending.Value.copy()
    refunds = spending[(spending.Value < 0) & (spending.MemoMapped != "")].sort_values("Date", kind="stable")
    for index, refund in refunds.iterrows():
        purchases = spending[
            (spending.MemoMapped == refund.MemoMapped) & (spending.Line == refund.Line)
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
    """What a line may spend in `month` (1 to 12): what went over in an earlier month is taken off the months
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
    - The other lines follow `allowance`. The remaining lines have the plan's budget of the month."""
    month, screen = today.month, plan["screen"]
    transactions = transactions[transactions.Date < pd.Timestamp(today) + pd.Timedelta(days=1)]  # none from the future
    # from before the year, so that a January refund finds its December purchase, and counts there
    start = dt.date(today.year, 1, 1) - dt.timedelta(days=REFUND_DAYS)
    spending = refunds_to_purchase(get_spending(transactions, plan, start))
    spending = spending[spending.Date.dt.year == today.year]
    by_month = spending.pivot_table(index="Line", columns=spending.Date.dt.month, values="Value", aggfunc="sum")
    by_month = by_month.reindex(columns=range(1, 13)).fillna(0.0)
    budgets = plan["budgets"]
    spent = {name: by_month.loc[name].tolist() if name in by_month.index else [0.0] * 12 for name in budgets}
    this_month = {name: values[month - 1] for name, values in spent.items()}

    def line(entry, budget, value, **more):
        # goal: how much less than the year before, for a line to cut back
        goal = 1 - sum(budgets[entry["line"]]) / entry["last_year"] if "last_year" in entry else None
        return {"label": entry.get("label", entry["line"]), "spent": value, "budget": budget, "goal": goal, **more}

    def year_of(name):
        return {"year_spent": sum(spent[name]), "year_budget": sum(budgets[name])}

    bills = [(this_month[name], sum(budgets[name]) / 12) for name in screen["bills"]]
    bills_budget = sum(budget for _, budget in bills)
    bills_paid = sum(min(max(value, 0.0), budget) for value, budget in bills)

    total_spent, to_come, flexible = bills_paid, bills_budget - bills_paid, 0.0
    set_aside, lines = bills_budget, []
    for entry in screen["month"]:
        name = entry["line"]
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

    listed = {*screen["bills"], *(entry["line"] for entry in screen["month"])}
    for name in budgets.keys() - listed:
        flexible += budgets[name][month - 1]
        total_spent += this_month[name]

    budget = set_aside + flexible
    last = transactions.Date.max()
    return {
        "month": f"{today:%B}",
        "goal_year": plan["year"] - 1,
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
        "year": [line(entry, sum(budgets[entry["line"]]), sum(spent[entry["line"]])) for entry in screen["year"]],
    }
