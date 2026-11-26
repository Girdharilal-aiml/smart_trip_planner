import datetime
import unittest

from recsys import itinerary as it
from recsys.itinerary import build_trip_itinerary, travel_minutes
from tests.helpers import get_service


def cand(i, price=1000, dur=60, setting="outdoor", score=0.5, **kw):
    return {"item_id": i, "name": f"Place {i}", "price_local": price, "duration_min": dur,
            "setting": setting, "score": score, **kw}


def good(n):
    return [{"date": None, "weather_known": True, "is_bad_weather": False, "temp_max": 25} for _ in range(n)]


class Rules(unittest.TestCase):
    def test_total_cost_never_exceeds_budget_on_real_data(self):
        svc = get_service()
        for city in ("Yogyakarta", "Jakarta", "Lahore"):
            pool = svc.hybrid.recommend(city=city, k=80).to_dict("records")
            for style in ("relaxed", "balanced", "packed"):
                for budget in (0, 3000, 25000, 150000, 2_000_000):
                    res = build_trip_itinerary(pool, good(4), budget, style)
                    self.assertLessEqual(res["total_cost"], budget + 1e-6, (city, style, budget))
                    self.assertAlmostEqual(res["total_cost"], sum(s["cost"] for d in res["days"] for s in d["stops"]), 2)

    def test_stops_per_day_follow_travel_style(self):
        pool = [cand(i, price=0, dur=30) for i in range(40)]
        for style, n in (("relaxed", 1), ("balanced", 2), ("packed", 3)):
            res = build_trip_itinerary(pool, good(3), 1000, style)
            self.assertTrue(all(len(d["stops"]) <= n for d in res["days"]))
            self.assertTrue(all(len(d["stops"]) == n for d in res["days"]))

    def test_daily_time_limit_includes_travel(self):
        pool = [cand(i, price=0, dur=200) for i in range(10)]          # two stops = 400 min + 30 travel
        res = build_trip_itinerary(pool, good(2), 0, "balanced")        # limit 420
        self.assertTrue(all(len(d["stops"]) == 1 for d in res["days"]))
        res = build_trip_itinerary(pool, good(2), 0, "packed")          # limit 600
        self.assertTrue(all(len(d["stops"]) == 2 for d in res["days"]))
        for d in res["days"]:
            self.assertLessEqual(d["day_minutes"], 600)

    def test_attraction_longer_than_the_day_is_never_scheduled(self):
        res = build_trip_itinerary([cand(1, dur=700, price=0)], good(1), 0, "packed")
        self.assertEqual(res["days"][0]["stops"], [])
        self.assertTrue(res["days"][0]["note"])

    def test_times_are_consistent(self):
        res = build_trip_itinerary([cand(1, dur=90, price=0, score=.9), cand(2, dur=60, price=0, score=.8)], good(1), 0, "balanced")
        a, b = res["days"][0]["stops"]
        self.assertEqual((a["start"], a["end"]), ("09:00", "10:30"))
        self.assertEqual(b["start"], "11:00")        # 30 min flat travel (no coordinates)
        self.assertEqual(b["end"], "12:00")

    def test_no_attraction_is_used_twice(self):
        pool = [cand(i, price=0) for i in range(5)]
        res = build_trip_itinerary(pool, good(5), 0, "packed")
        ids = [s["item_id"] for d in res["days"] for s in d["stops"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 5)

    def test_bad_weather_day_has_no_outdoor_stops(self):
        weather = good(3)
        weather[1].update(is_bad_weather=True)
        pool = [cand(i, price=0, setting="outdoor") for i in range(10)] + [cand(100 + i, price=0, setting="indoor", score=0.1) for i in range(3)]
        res = build_trip_itinerary(pool, weather, 0, "packed")
        bad_day = res["days"][1]
        self.assertTrue(bad_day["stops"])
        self.assertTrue(all(s["setting"] == "indoor" for s in bad_day["stops"]))

    def test_bad_weather_without_indoor_options_gives_empty_day_with_reason(self):
        weather = good(1)
        weather[0].update(is_bad_weather=True)
        res = build_trip_itinerary([cand(1, price=0)], weather, 0, "balanced")
        self.assertEqual(res["days"][0]["stops"], [])
        self.assertIn("weather", res["days"][0]["note"].lower())

    def test_budget_carries_over_and_expensive_places_respect_daily_share(self):
        pool = [cand(1, price=900, score=.9), cand(2, price=900, score=.8)]
        res = build_trip_itinerary(pool, good(2), 1000, "relaxed")      # day 1 share is 500: nothing fits
        self.assertEqual(res["days"][0]["stops"], [])                   # ...so the money carries over:
        self.assertEqual(res["days"][1]["day_cost"], 900)               # day 2's share is now 1000
        self.assertEqual(res["total_cost"], 900)
        res = build_trip_itinerary(pool, good(1), 1000, "packed")
        self.assertEqual(res["total_cost"], 900)

    def test_zero_budget_gives_only_free_places(self):
        res = build_trip_itinerary([cand(1, price=0), cand(2, price=5)], good(2), 0, "packed")
        self.assertEqual([s["item_id"] for d in res["days"] for s in d["stops"]], [1])

    def test_unknown_weather_adds_warning_and_does_not_restrict(self):
        unknown = [{"date": None, "weather_known": False, "is_bad_weather": False} for _ in range(2)]
        res = build_trip_itinerary([cand(i, price=0) for i in range(4)], unknown, 0, "balanced")
        self.assertTrue(any("NOT weather-checked" in w for w in res["warnings"]))
        self.assertEqual(sum(len(d["stops"]) for d in res["days"]), 4)

    def test_estimated_durations_are_flagged(self):
        res = build_trip_itinerary([cand(1, price=0, duration_estimated=True)], good(1), 0, "balanced")
        self.assertTrue(res["days"][0]["stops"][0]["duration_estimated"])
        self.assertTrue(any("estimates" in w for w in res["warnings"]))

    def test_closed_weekday_is_respected_when_date_known(self):
        monday = datetime.date(2026, 11, 23)
        pool = [cand(1, price=0, score=.9, closed_weekdays=[0]), cand(2, price=0, score=.1)]
        res = build_trip_itinerary(pool, good(1), 0, "relaxed", start_date=monday)
        self.assertEqual(res["days"][0]["stops"][0]["item_id"], 2)
        res = build_trip_itinerary(pool, good(1), 0, "relaxed", start_date=monday + datetime.timedelta(days=1))
        self.assertEqual(res["days"][0]["stops"][0]["item_id"], 1)

    def test_nearby_places_are_preferred_over_far_ones(self):
        near = cand(2, price=0, score=.50, lat=-7.80, lon=110.37)
        far = cand(3, price=0, score=.52, lat=-7.00, lon=111.30)            # about 130 km away
        seed = cand(1, price=0, score=.99, lat=-7.80, lon=110.36)
        res = build_trip_itinerary([seed, far, near], good(1), 0, "balanced")
        self.assertEqual([s["item_id"] for s in res["days"][0]["stops"]], [1, 2])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_trip_itinerary([], good(1), 0, "wild")
        with self.assertRaises(ValueError):
            build_trip_itinerary([], good(1), -1, "balanced")
        with self.assertRaises(ValueError):
            build_trip_itinerary([], good(1), float("nan"), "balanced")
        with self.assertRaises(ValueError):
            build_trip_itinerary([], [], 10, "balanced")

    def test_empty_candidates_is_not_an_error(self):
        res = build_trip_itinerary([], good(2), 100, "balanced")
        self.assertEqual(res["total_cost"], 0)
        self.assertTrue(all(d["note"] for d in res["days"]))

    def test_travel_minutes(self):
        self.assertEqual(travel_minutes({"lat": float("nan")}, {"lat": 1}), it.FLAT_TRAVEL_MIN)
        a, b = {"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 0.0}
        self.assertEqual(travel_minutes(a, b), it.TRAVEL_OVERHEAD_MIN)
        self.assertGreater(travel_minutes(a, {"lat": 0.0, "lon": 1.0}), 100)


if __name__ == "__main__":
    unittest.main()
