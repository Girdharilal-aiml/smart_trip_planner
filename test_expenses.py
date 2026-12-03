import unittest

from expenses import ExpenseTracker
from models import EXPENSE_CATEGORIES


def tracker(budget=10000, planned=None):
    return ExpenseTracker(budget, planned)


class AddingExpensesTests(unittest.TestCase):
    def test_add_and_total(self):
        t = tracker()
        t.add_expense("food", 1200, "Lunch")
        t.add_expense("transportation", "350.50", "Taxi")
        self.assertEqual(t.total_spent(), 1550.5)
        self.assertEqual(len(t.expenses), 2)
        self.assertEqual(t.expenses[0], {"category": "food", "amount_pkr": 1200.0, "description": "Lunch"})

    def test_category_by_name_number_or_alias(self):
        t = tracker()
        t.add_expense("Food", 10)
        t.add_expense("2", 10)
        t.add_expense("transport", 10)
        self.assertEqual([e["category"] for e in t.expenses], ["food", "transportation", "transportation"])

    def test_invalid_expenses_are_rejected_and_not_stored(self):
        t = tracker()
        for category, amount in [("pets", 100), ("food", 0), ("food", -5), ("food", "abc"),
                                 ("food", float("nan")), ("food", float("inf")), ("food", ""), ("", 100)]:
            with self.assertRaises(ValueError, msg=f"{category!r} {amount!r}"):
                t.add_expense(category, amount)
        self.assertEqual(t.expenses, [])
        self.assertEqual(t.total_spent(), 0)

    def test_long_description_is_trimmed(self):
        t = tracker()
        t.add_expense("other", 5, "x" * 500)
        self.assertLessEqual(len(t.expenses[0]["description"]), 60)

    def test_missing_description_is_fine(self):
        t = tracker()
        t.add_expense("other", 5)
        t.add_expense("other", 5, None)
        self.assertEqual([e["description"] for e in t.expenses], ["", ""])


class TotalsTests(unittest.TestCase):
    def test_by_category_includes_every_category(self):
        t = tracker()
        t.add_expense("food", 100)
        t.add_expense("food", 250)
        t.add_expense("shopping", 40)
        by_cat = t.spent_by_category()
        self.assertEqual(set(by_cat), set(EXPENSE_CATEGORIES))
        self.assertEqual((by_cat["food"], by_cat["shopping"], by_cat["other"]), (350, 40, 0))

    def test_category_totals_add_up_to_total(self):
        t = tracker()
        for i, category in enumerate(EXPENSE_CATEGORIES * 2, start=1):
            t.add_expense(category, i * 33.33)
        self.assertAlmostEqual(sum(t.spent_by_category().values()), t.total_spent(), places=2)

    def test_no_floating_point_drift(self):
        t = tracker(100)
        for _ in range(10):
            t.add_expense("other", 0.1)
        self.assertEqual(t.total_spent(), 1.0)


class BudgetStatusTests(unittest.TestCase):
    def test_remaining_budget(self):
        t = tracker(10000)
        t.add_expense("food", 2500)
        self.assertEqual(t.remaining_budget(), 7500)
        self.assertFalse(t.is_over_budget())
        self.assertEqual(t.over_budget_by(), 0)

    def test_nothing_spent(self):
        t = tracker(10000)
        self.assertEqual((t.total_spent(), t.remaining_budget(), t.is_over_budget()), (0, 10000, False))

    def test_spending_exactly_the_budget_is_not_over(self):
        t = tracker(1000)
        t.add_expense("food", 1000)
        self.assertEqual(t.remaining_budget(), 0)
        self.assertFalse(t.is_over_budget())

    def test_exceeding_budget_is_reported_and_remaining_never_negative(self):
        t = tracker(1000)
        t.add_expense("shopping", 1000)
        t.add_expense("food", 250.25)
        self.assertTrue(t.is_over_budget())
        self.assertEqual(t.over_budget_by(), 250.25)
        self.assertEqual(t.remaining_budget(), 0)

    def test_bad_budget_rejected(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ExpenseTracker(bad)


class EstimatesAreSeparateTests(unittest.TestCase):
    def test_planned_estimates_never_count_as_spending(self):
        t = tracker(10000, {"food": 2500, "activities": 6500, "transportation": 1000})
        self.assertEqual(t.total_spent(), 0)
        self.assertEqual(t.remaining_budget(), 10000)
        self.assertEqual(t.planned_by_category["food"], 2500)

    def test_actual_spending_does_not_change_estimates(self):
        t = tracker(10000, {"food": 2500})
        t.add_expense("food", 4000)
        self.assertEqual(t.planned_by_category, {"food": 2500})
        self.assertEqual(t.spent_by_category()["food"], 4000)

    def test_trackers_do_not_share_state(self):
        planned = {"food": 1}
        a, b = tracker(100, planned), tracker(100, planned)
        a.add_expense("food", 5)
        planned["food"] = 999
        self.assertEqual(b.expenses, [])
        self.assertEqual(a.planned_by_category["food"], 1)


if __name__ == "__main__":
    unittest.main()
