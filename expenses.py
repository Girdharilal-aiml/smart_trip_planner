"""
Actual expense tracking.

IMPORTANT: this module only deals with ACTUAL money the user has spent.
The planner's ESTIMATES (itinerary costs, food/transport reserves) are kept
separately in `planned_by_category`; they are shown next to the actuals for
comparison but are never added into the actual totals.

All amounts are in PKR (the currency of the user's budget).
"""

import math

from models import EXPENSE_CATEGORIES
from validation import validate_category, validate_positive_amount

MAX_DESCRIPTION_LENGTH = 60


class ExpenseTracker:
    def __init__(self, total_budget_pkr, planned_by_category=None):
        if not math.isfinite(total_budget_pkr) or total_budget_pkr <= 0:
            raise ValueError("Total budget must be a positive number.")
        self.total_budget_pkr = round(total_budget_pkr, 2)
        # Estimates from the plan, e.g. {"food": 6000.0, "activities": 4200.0}. Not actual spending.
        self.planned_by_category = dict(planned_by_category or {})
        self.expenses = []

    # ----- adding -----

    def add_expense(self, category, amount_pkr, description=""):
        """Validate and record one actual expense. Returns the stored expense."""
        category = validate_category(str(category))
        amount = validate_positive_amount(amount_pkr, "Expense amount")
        description = (description or "").strip()[:MAX_DESCRIPTION_LENGTH]
        expense = {"category": category, "amount_pkr": amount, "description": description}
        self.expenses.append(expense)
        return expense

    # ----- totals (actual only) -----

    def total_spent(self):
        return round(sum(e["amount_pkr"] for e in self.expenses), 2)

    def spent_by_category(self):
        """Actual spending for every category (0.0 if nothing spent)."""
        totals = {category: 0.0 for category in EXPENSE_CATEGORIES}
        for e in self.expenses:
            totals[e["category"]] = round(totals[e["category"]] + e["amount_pkr"], 2)
        return totals

    def remaining_budget(self):
        """Money left from the overall budget. Never negative (see over_budget_by)."""
        return round(max(0.0, self.total_budget_pkr - self.total_spent()), 2)

    def over_budget_by(self):
        """How far past the overall budget the user is (0.0 if within budget)."""
        return round(max(0.0, self.total_spent() - self.total_budget_pkr), 2)

    def is_over_budget(self):
        return self.total_spent() > self.total_budget_pkr

