import itertools
import unittest

from fake_responses import good_day, rainy_day
from main import load_all_activities
from models import TRAVEL_STYLES
from planner import allocate_budget, build_itinerary, periods_for_style, total_activity_cost

ALL_ACTIVITIES = load_all_activities()
LAHORE = ALL_ACTIVITIES["Lahore"]


def sunny(days):
    return [good_day() for _ in range(days)]


def plan(days, budget, style, interests=("history", "food"), activities=LAHORE, weather=None):
    """Helper: allocate the budget and build the itinerary, like main.py does."""
    b = allocate_budget(budget, days, style)
    weather = weather if weather is not None else sunny(days)
    itinerary, warnings = build_itinerary(
        activities, weather, list(interests), b["activity_budget_pkr"], style)
    return b, itinerary, warnings


class TravelStyleTests(unittest.TestCase):
    def test_activities_per_day_match_style(self):
        expected = {"relaxed": 1, "balanced": 2, "packed": 3}
        for style, per_day in expected.items():
            _, itinerary, warnings = plan(2, 50000, style)
            self.assertEqual(len(itinerary), 2 * per_day, style)
            self.assertEqual(warnings, [], style)

    def test_relaxed_has_fewer_than_balanced_fewer_than_packed(self):
        counts = [len(plan(3, 50000, s)[1]) for s in ("relaxed", "balanced", "packed")]
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_relaxed_leaves_free_periods(self):
        _, itinerary, _ = plan(2, 50000, "relaxed")
        used_periods = {s["period"] for s in itinerary}
        self.assertEqual(used_periods, set(TRAVEL_STYLES["relaxed"]))

    def test_style_changes_which_activities_are_recommended(self):
        names = {s: {x["activity"]["name"] for x in plan(2, 50000, s)[1]} for s in TRAVEL_STYLES}
        self.assertNotEqual(names["relaxed"], names["packed"])

    def test_unknown_style_rejected(self):
        with self.assertRaises(ValueError):
            periods_for_style("extreme")
        with self.assertRaises(ValueError):
            allocate_budget(10000, 2, "extreme")


class AllocateBudgetTests(unittest.TestCase):
    def test_parts_add_up_to_total_never_more(self):
        for total, style in itertools.product([1, 99.99, 1234.56, 20000, 987654.32], TRAVEL_STYLES):
            b = allocate_budget(total, 3, style)
            parts = b["food_reserve_pkr"] + b["transport_reserve_pkr"] + b["activity_budget_pkr"]
            self.assertLessEqual(round(parts, 2), total, (total, style))
            self.assertAlmostEqual(parts, total, places=2)
            self.assertGreaterEqual(b["activity_budget_pkr"], 0)

    def test_slot_count_depends_on_style(self):
        self.assertEqual(allocate_budget(10000, 4, "relaxed")["slot_count"], 4)
        self.assertEqual(allocate_budget(10000, 4, "balanced")["slot_count"], 8)
        self.assertEqual(allocate_budget(10000, 4, "packed")["slot_count"], 12)

    def test_relaxed_gets_bigger_slot_budget_than_packed(self):
        relaxed = allocate_budget(20000, 2, "relaxed")["slot_budget_pkr"]
        packed = allocate_budget(20000, 2, "packed")["slot_budget_pkr"]
        self.assertGreater(relaxed, packed)

    def test_bad_values_rejected(self):
        for bad in (0, -5, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=str(bad)):
                allocate_budget(bad, 2)
        with self.assertRaises(ValueError):
            allocate_budget(1000, 0)


class BudgetCapTests(unittest.TestCase):
    def test_itinerary_never_exceeds_activity_budget(self):
        budgets = [0.01, 1, 100, 450, 1000, 5000, 20000, 100000]
        for budget, days, style in itertools.product(budgets, [1, 2, 3, 5], TRAVEL_STYLES):
            b, itinerary, _ = plan(days, budget, style)
            self.assertLessEqual(total_activity_cost(itinerary), b["activity_budget_pkr"],
                                 (budget, days, style))

    def test_every_city_respects_budget(self):
        for city, acts in ALL_ACTIVITIES.items():
            for budget in (500, 3000, 30000):
                b, itinerary, _ = plan(3, budget, "packed", activities=acts)
                self.assertLessEqual(total_activity_cost(itinerary), b["activity_budget_pkr"], city)

    def test_tiny_budget_only_picks_free_activities_and_warns(self):
        b, itinerary, warnings = plan(2, 100, "packed")
        self.assertTrue(all(s["activity"]["cost_pkr"] == 0 for s in itinerary))
        self.assertTrue(warnings, "empty slots must be explained")

    def test_expensive_activities_are_skipped_not_forced(self):
        pricey = [{"name": "Luxury Tour", "type": "indoor", "cost_pkr": 50000, "tags": ["food"]}]
        _, itinerary, warnings = plan(1, 1000, "balanced", activities=pricey)
        self.assertEqual(itinerary, [])
        self.assertEqual(len(warnings), 2)
        self.assertIn("budget", warnings[0])

    def test_unspent_money_carries_over_to_later_slots(self):
        acts = [
            {"name": "Free Walk", "type": "outdoor", "cost_pkr": 0, "tags": ["nature"]},
            {"name": "Big Show", "type": "indoor", "cost_pkr": 900, "tags": ["art"]},
        ]
        # 1000 activity budget over 2 slots: 500 each at first, but the free walk leaves 1000 for slot 2.
        itinerary, warnings = build_itinerary(acts, sunny(1), ["nature"], 1000, "balanced")
        self.assertEqual({s["activity"]["name"] for s in itinerary}, {"Free Walk", "Big Show"})
        self.assertEqual(warnings, [])


class DurationTests(unittest.TestCase):
    def test_no_activity_repeats_for_any_trip_length(self):
        for days, style in itertools.product([1, 2, 3, 5, 8, 16], TRAVEL_STYLES):
            _, itinerary, _ = plan(days, 500000, style)
            names = [s["activity"]["name"] for s in itinerary]
            self.assertEqual(len(names), len(set(names)), (days, style))

    def test_running_out_of_activities_is_reported(self):
        # 10 activities, balanced 2/day x 8 days = 16 slots -> 6 cannot be filled.
        _, itinerary, warnings = plan(8, 500000, "balanced")
        self.assertEqual(len(itinerary), 10)
        self.assertEqual(len(warnings), 6)
        self.assertIn("already used", warnings[0])

    def test_days_and_periods_are_valid_and_ordered(self):
        _, itinerary, _ = plan(3, 50000, "packed")
        keys = [(s["day"], ["morning", "afternoon", "evening"].index(s["period"])) for s in itinerary]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(1 <= s["day"] <= 3 for s in itinerary))

    def test_empty_forecast_gives_empty_plan(self):
        self.assertEqual(build_itinerary(LAHORE, [], [], 1000, "balanced"), ([], []))


class WeatherAwarePlanningTests(unittest.TestCase):
    def test_no_outdoor_activity_on_bad_weather_day(self):
        weather = [good_day(), rainy_day(), good_day()]
        _, itinerary, _ = plan(3, 60000, "balanced", weather=weather)
        for slot in itinerary:
            if slot["day"] == 2:
                self.assertEqual(slot["activity"]["type"], "indoor")

    def test_bad_days_get_indoor_activities_first(self):
        # Interests match outdoor sights, yet the rainy day must still receive indoor activities.
        weather = [good_day(), good_day(), rainy_day()]
        _, itinerary, _ = plan(3, 60000, "balanced", interests=("history", "nature"), weather=weather)
        day3 = [s for s in itinerary if s["day"] == 3]
        self.assertEqual(len(day3), 2)

    def test_all_rain_with_few_indoor_options_warns(self):
        weather = [rainy_day() for _ in range(3)]
        _, itinerary, warnings = plan(3, 60000, "packed", weather=weather)  # 9 slots, 4 indoor in Lahore
        self.assertEqual(len(itinerary), 4)
        self.assertTrue(all(s["activity"]["type"] == "indoor" for s in itinerary))
        self.assertEqual(len(warnings), 5)
        self.assertIn("bad weather", warnings[0])

    def test_unknown_weather_is_not_treated_as_bad(self):
        unknown = {"date": None, "temp_max": None, "temp_min": None, "rain_mm": None,
                   "weather_code": None, "is_bad_weather": False, "weather_known": False}
        _, itinerary, _ = plan(1, 50000, "balanced", weather=[unknown])
        self.assertEqual(len(itinerary), 2)


class InterestTests(unittest.TestCase):
    def test_interests_influence_choices(self):
        _, art, _ = plan(1, 50000, "balanced", interests=("shopping",))
        _, nat, _ = plan(1, 50000, "balanced", interests=("nature",))
        self.assertNotEqual({s["activity"]["name"] for s in art}, {s["activity"]["name"] for s in nat})
        self.assertTrue(all("shopping" in s["activity"]["tags"] for s in art))
        self.assertTrue(all("nature" in s["activity"]["tags"] for s in nat))


if __name__ == "__main__":
    unittest.main()
