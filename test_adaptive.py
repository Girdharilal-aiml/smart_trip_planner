import copy
import unittest

from fake_responses import good_day, rainy_day
from main import load_all_activities
from planner import adapt_to_weather, allocate_budget, build_itinerary, total_activity_cost

LAHORE = load_all_activities()["Lahore"]


def slot(day, period, activity):
    return {"day": day, "period": period, "activity": activity, "score": 5.0}


def act(name, kind="indoor", cost=0, tags=("art",)):
    return {"name": name, "type": kind, "cost_pkr": cost, "tags": list(tags)}


def planned_in_good_weather(days=2, budget=30000, style="packed", interests=("history", "food")):
    b = allocate_budget(budget, days, style)
    weather = [good_day() for _ in range(days)]
    itinerary, _ = build_itinerary(LAHORE, weather, list(interests), b["activity_budget_pkr"], style)
    return b, itinerary


class ReplacementTests(unittest.TestCase):
    def test_outdoor_on_rainy_day_becomes_indoor(self):
        b, itinerary = planned_in_good_weather(days=2)
        forecast = [good_day(), rainy_day()]
        updated, changes = adapt_to_weather(itinerary, forecast, LAHORE, ["history", "food"],
                                            b["activity_budget_pkr"])
        day2 = [s for s in updated if s["day"] == 2]
        self.assertTrue(all(s["activity"]["type"] == "indoor" for s in day2))
        self.assertTrue(changes)

    def test_other_days_are_untouched(self):
        b, itinerary = planned_in_good_weather(days=2)
        updated, _ = adapt_to_weather(itinerary, [good_day(), rainy_day()], LAHORE, [], b["activity_budget_pkr"])
        self.assertEqual([s for s in updated if s["day"] == 1], [s for s in itinerary if s["day"] == 1])

    def test_good_weather_means_no_changes(self):
        b, itinerary = planned_in_good_weather(days=2)
        updated, changes = adapt_to_weather(itinerary, [good_day(), good_day()], LAHORE, [], b["activity_budget_pkr"])
        self.assertEqual(updated, itinerary)
        self.assertEqual(changes, [])

    def test_input_itinerary_is_not_modified(self):
        b, itinerary = planned_in_good_weather(days=2)
        before = copy.deepcopy(itinerary)
        adapt_to_weather(itinerary, [rainy_day(), rainy_day()], LAHORE, [], b["activity_budget_pkr"])
        self.assertEqual(itinerary, before)

    def test_change_log_describes_each_swap(self):
        itinerary = [slot(1, "morning", act("Park", "outdoor"))]
        pool = [act("Park", "outdoor"), act("Museum", "indoor", 100)]
        _, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual(len(changes), 1)
        c = changes[0]
        self.assertEqual((c["dropped"], c["replacement"], c["action"]), ("Park", "Museum", "replaced"))
        self.assertEqual((c["day"], c["period"]), (1, "morning"))


class NoRepeatTests(unittest.TestCase):
    def test_replacements_are_never_repeated(self):
        outdoors = [act(f"Outdoor {i}", "outdoor") for i in range(3)]
        indoors = [act(f"Indoor {i}", "indoor") for i in range(3)]
        itinerary = [slot(1, p, outdoors[i]) for i, p in enumerate(["morning", "afternoon", "evening"])]
        updated, _ = adapt_to_weather(itinerary, [rainy_day()], outdoors + indoors, [], 1000)
        names = [s["activity"]["name"] for s in updated]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 3)

    def test_does_not_pick_indoor_activity_already_in_itinerary(self):
        museum = act("Museum", "indoor")
        itinerary = [slot(1, "morning", museum), slot(1, "afternoon", act("Park", "outdoor"))]
        pool = [museum, act("Park", "outdoor"), act("Gallery", "indoor")]
        updated, _ = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual([s["activity"]["name"] for s in updated], ["Museum", "Gallery"])

    def test_real_dataset_no_duplicates_after_adapting(self):
        b, itinerary = planned_in_good_weather(days=3, budget=60000)
        forecast = [rainy_day(), rainy_day(), rainy_day()]
        updated, _ = adapt_to_weather(itinerary, forecast, LAHORE, ["history"], b["activity_budget_pkr"])
        names = [s["activity"]["name"] for s in updated]
        self.assertEqual(len(names), len(set(names)))


class InterestAndBudgetTests(unittest.TestCase):
    def test_replacement_follows_user_interests(self):
        pool = [act("Park", "outdoor"),
                act("Art Gallery", "indoor", 100, ["art"]),
                act("Food Hall", "indoor", 100, ["food"])]
        itinerary = [slot(1, "morning", pool[0])]
        food, _ = adapt_to_weather(itinerary, [rainy_day()], pool, ["food"], 1000)
        art, _ = adapt_to_weather(itinerary, [rainy_day()], pool, ["art"], 1000)
        self.assertEqual(food[0]["activity"]["name"], "Food Hall")
        self.assertEqual(art[0]["activity"]["name"], "Art Gallery")

    def test_total_cost_stays_within_budget(self):
        for budget in (400, 1500, 6000, 13000, 60000):
            b, itinerary = planned_in_good_weather(days=2, budget=budget)
            forecast = [rainy_day(), rainy_day()]
            updated, _ = adapt_to_weather(itinerary, forecast, LAHORE, ["food"], b["activity_budget_pkr"])
            self.assertLessEqual(total_activity_cost(updated), b["activity_budget_pkr"], budget)

    def test_too_expensive_replacement_is_not_chosen(self):
        pool = [act("Park", "outdoor", 0), act("Luxury Spa", "indoor", 5000)]
        itinerary = [slot(1, "morning", pool[0])]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual(updated, [])
        self.assertEqual(changes[0]["action"], "removed")
        self.assertIn("budget", changes[0]["reason"])

    def test_cheaper_indoor_chosen_when_budget_tight(self):
        pool = [act("Park", "outdoor", 0), act("Luxury Spa", "indoor", 5000), act("Cinema", "indoor", 400)]
        itinerary = [slot(1, "morning", pool[0])]
        updated, _ = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual(updated[0]["activity"]["name"], "Cinema")

    def test_savings_from_one_swap_fund_another(self):
        # Pricey Tour (900) is swapped for the cheap Cinema (100), which frees money
        # so the second slot can still afford the Mall (800).
        pool = [act("Pricey Tour", "outdoor", 900), act("Park", "outdoor", 0),
                act("Cinema", "indoor", 100), act("Mall", "indoor", 800)]
        itinerary = [slot(1, "morning", pool[0]), slot(1, "afternoon", pool[1])]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual([s["activity"]["name"] for s in updated], ["Cinema", "Mall"])
        self.assertLessEqual(total_activity_cost(updated), 1000)
        self.assertEqual([c["action"] for c in changes], ["replaced", "replaced"])

    def test_budget_that_cannot_fund_two_swaps_removes_the_second(self):
        pool = [act("Pricey Tour", "outdoor", 900), act("Park", "outdoor", 0),
                act("Cinema", "indoor", 900), act("Mall", "indoor", 900)]
        itinerary = [slot(1, "morning", pool[0]), slot(1, "afternoon", pool[1])]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertLessEqual(total_activity_cost(updated), 1000)
        self.assertEqual([c["action"] for c in changes], ["replaced", "removed"])


class NoSuitableReplacementTests(unittest.TestCase):
    def test_no_indoor_exists_outdoor_is_removed_and_explained(self):
        pool = [act("Park", "outdoor"), act("Beach", "outdoor")]
        itinerary = [slot(1, "morning", pool[0])]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual(updated, [])
        self.assertEqual(len(changes), 1)
        self.assertIsNone(changes[0]["replacement"])
        self.assertEqual(changes[0]["action"], "removed")
        self.assertIn("no unused indoor", changes[0]["reason"])

    def test_all_indoor_options_used_up(self):
        museum = act("Museum", "indoor")
        pool = [museum, act("Park", "outdoor"), act("Beach", "outdoor")]
        itinerary = [slot(1, "morning", museum), slot(1, "afternoon", pool[1]), slot(1, "evening", pool[2])]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], pool, [], 1000)
        self.assertEqual([s["activity"]["name"] for s in updated], ["Museum"])
        self.assertEqual([c["action"] for c in changes], ["removed", "removed"])

    def test_never_leaves_outdoor_activity_on_a_bad_day(self):
        for budget in (0.01, 500, 5000, 50000):
            b, itinerary = planned_in_good_weather(days=3, budget=budget)
            forecast = [rainy_day(), good_day(), rainy_day()]
            updated, _ = adapt_to_weather(itinerary, forecast, LAHORE, [], b["activity_budget_pkr"])
            for s in updated:
                if s["day"] in (1, 3):
                    self.assertEqual(s["activity"]["type"], "indoor", budget)

    def test_every_dropped_slot_is_logged(self):
        b, itinerary = planned_in_good_weather(days=3, budget=60000)
        forecast = [rainy_day()] * 3
        updated, changes = adapt_to_weather(itinerary, forecast, LAHORE, [], b["activity_budget_pkr"])
        outdoor_before = sum(1 for s in itinerary if s["activity"]["type"] == "outdoor")
        self.assertEqual(len(changes), outdoor_before)
        self.assertEqual(len(updated), len(itinerary) - sum(1 for c in changes if c["action"] == "removed"))

    def test_day_outside_forecast_is_ignored(self):
        itinerary = [slot(5, "morning", act("Park", "outdoor"))]
        updated, changes = adapt_to_weather(itinerary, [rainy_day()], [], [], 1000)
        self.assertEqual(updated, itinerary)
        self.assertEqual(changes, [])


if __name__ == "__main__":
    unittest.main()
