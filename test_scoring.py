import unittest

from fake_responses import good_day, rainy_day
from scoring import (
    budget_score, day_is_bad, interest_score, is_bad_weather, score_activity, weather_score,
)

MOSQUE = {"name": "Badshahi Mosque", "type": "outdoor", "cost_pkr": 0, "tags": ["history", "architecture"]}
MUSEUM = {"name": "Lahore Museum", "type": "indoor", "cost_pkr": 300, "tags": ["history", "art"]}
MARKET = {"name": "Liberty Market", "type": "indoor", "cost_pkr": 1500, "tags": ["shopping", "food"]}


class BadWeatherTests(unittest.TestCase):
    def test_good_and_bad_days(self):
        self.assertFalse(is_bad_weather(good_day()))
        self.assertTrue(is_bad_weather(rainy_day()))

    def test_extreme_temperatures_are_bad(self):
        self.assertTrue(is_bad_weather(good_day(temp_max=41.0)))
        self.assertTrue(is_bad_weather(good_day(temp_max=3.0)))

    def test_missing_values_are_ignored_not_guessed(self):
        unknown = {"rain_mm": None, "weather_code": None, "temp_max": None}
        self.assertFalse(is_bad_weather(unknown))

    def test_day_is_bad_uses_flag_when_present(self):
        self.assertTrue(day_is_bad({"is_bad_weather": True, "rain_mm": 0.0}))
        self.assertTrue(day_is_bad({"rain_mm": 5.0, "weather_code": 63, "temp_max": 30}))


class SubScoreTests(unittest.TestCase):
    def test_interest_match_beats_no_match(self):
        self.assertGreater(interest_score(MUSEUM, ["history"]), interest_score(MARKET, ["history"]))

    def test_interest_score_never_above_ten(self):
        self.assertLessEqual(interest_score(MUSEUM, ["history", "art"]), 10.0)

    def test_weather_score_prefers_indoor_when_bad(self):
        self.assertGreater(weather_score(MUSEUM, rainy_day()), weather_score(MOSQUE, rainy_day()))

    def test_weather_score_prefers_outdoor_when_good(self):
        self.assertGreater(weather_score(MOSQUE, good_day()), weather_score(MUSEUM, good_day()))

    def test_budget_score_penalises_expensive(self):
        self.assertEqual(budget_score(MUSEUM, 1000), 10.0)
        self.assertLess(budget_score(MARKET, 1000), 10.0)

    def test_free_activity_scores_full_even_with_zero_budget(self):
        self.assertEqual(budget_score(MOSQUE, 0), 10.0)

    def test_paid_activity_scores_zero_with_zero_budget(self):
        self.assertEqual(budget_score(MUSEUM, 0), 0.0)


class FinalScoreTests(unittest.TestCase):
    def test_score_is_within_range(self):
        for a in (MOSQUE, MUSEUM, MARKET):
            for day in (good_day(), rainy_day()):
                self.assertTrue(0 <= score_activity(a, ["history", "food"], day, 1000) <= 10)

    def test_rain_changes_ranking(self):
        good = score_activity(MOSQUE, ["history"], good_day(), 1000)
        bad = score_activity(MOSQUE, ["history"], rainy_day(), 1000)
        self.assertGreater(good, bad)


if __name__ == "__main__":
    unittest.main()
