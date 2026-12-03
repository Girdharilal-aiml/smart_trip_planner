import unittest

from models import MAX_DAYS
from validation import (
    check_activity_data, validate_budget, validate_category, validate_currency,
    validate_day_number, validate_days, validate_destination, validate_interests,
    validate_travel_style,
)

CITIES = ["Karachi", "Lahore", "Islamabad"]
TAGS = ["food", "history", "nature"]


class DestinationTests(unittest.TestCase):
    def test_case_and_spaces_are_forgiven(self):
        self.assertEqual(validate_destination("  lAhOrE ", CITIES), "Lahore")

    def test_bad_destinations(self):
        for bad in ("", "   ", None, "Paris", "Lahore City", "123"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_destination(bad, CITIES)

    def test_error_lists_available_cities(self):
        with self.assertRaises(ValueError) as ctx:
            validate_destination("Paris", CITIES)
        self.assertIn("Karachi", str(ctx.exception))


class DaysTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_days("3"), 3)
        self.assertEqual(validate_days(" 1 "), 1)
        self.assertEqual(validate_days(str(MAX_DAYS)), MAX_DAYS)

    def test_invalid(self):
        for bad in ("", "abc", "2.5", "0", "-3", str(MAX_DAYS + 1), "1e3", "NaN", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_days(bad)


class BudgetTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate_budget("25000"), 25000.0)
        self.assertEqual(validate_budget("25,000.50"), 25000.5)
        self.assertEqual(validate_budget(" 1 "), 1.0)

    def test_invalid(self):
        for bad in ("", "abc", "0", "-100", "nan", "inf", "-inf", "1e30", "12abc", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_budget(bad)

    def test_rounded_to_two_decimals(self):
        self.assertEqual(validate_budget("100.999"), 101.0)


class InterestsTests(unittest.TestCase):
    def test_valid_cleaned_and_deduplicated(self):
        valid, unknown = validate_interests(" History, FOOD ,history", TAGS)
        self.assertEqual((valid, unknown), (["history", "food"], []))

    def test_blank_means_no_interests(self):
        self.assertEqual(validate_interests("", TAGS), ([], []))
        self.assertEqual(validate_interests(" , ,", TAGS), ([], []))
        self.assertEqual(validate_interests(None, TAGS), ([], []))

    def test_unknown_interests_are_reported_but_valid_ones_kept(self):
        self.assertEqual(validate_interests("history,skydiving", TAGS), (["history"], ["skydiving"]))

    def test_only_unknown_interests_is_an_error(self):
        with self.assertRaises(ValueError) as ctx:
            validate_interests("skydiving", TAGS)
        self.assertIn("food", str(ctx.exception))


class StyleAndCurrencyTests(unittest.TestCase):
    def test_style(self):
        self.assertEqual(validate_travel_style("Packed "), "packed")
        self.assertEqual(validate_travel_style(""), "balanced")
        for bad in ("extreme", "123", "relaxed,packed"):
            with self.assertRaises(ValueError):
                validate_travel_style(bad)

    def test_currency(self):
        self.assertEqual(validate_currency("usd"), "USD")
        self.assertEqual(validate_currency(""), "USD")
        for bad in ("US", "DOLLARS", "U$D", "123", "US D"):
            with self.assertRaises(ValueError, msg=bad):
                validate_currency(bad)


class CategoryAndDayTests(unittest.TestCase):
    def test_category(self):
        self.assertEqual(validate_category("Food"), "food")
        self.assertEqual(validate_category("1"), "food")
        self.assertEqual(validate_category("transport"), "transportation")
        self.assertEqual(validate_category("transportation"), "transportation")
        for bad in ("", "0", "99", "pets", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_category(bad)

    def test_day_number(self):
        self.assertEqual(validate_day_number("2", 3), 2)
        for bad in ("0", "4", "x", "", "1.5"):
            with self.assertRaises(ValueError, msg=bad):
                validate_day_number(bad, 3)


class ActivityDataTests(unittest.TestCase):
    GOOD = {"Lahore": [{"name": "Fort", "type": "outdoor", "cost_pkr": 0, "tags": ["history"]}]}

    def test_good_data_passes(self):
        check_activity_data(self.GOOD)

    def test_bad_data_is_described(self):
        def activity(**changes):
            base = {"name": "Fort", "type": "outdoor", "cost_pkr": 0, "tags": ["history"]}
            base.update(changes)
            return {"Lahore": [base]}
        bad = [
            [], {}, {"Lahore": []}, {"Lahore": ["x"]}, {"Lahore": [{"name": "Fort"}]},
            activity(type="underwater"), activity(cost_pkr=-5), activity(cost_pkr="free"),
            activity(cost_pkr=True), activity(tags="history"),
        ]
        for data in bad:
            with self.assertRaises(ValueError, msg=str(data)):
                check_activity_data(data)


if __name__ == "__main__":
    unittest.main()
