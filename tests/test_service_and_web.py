import datetime
import unittest
from unittest import mock

import services
import validation
from app import create_app
from recsys.service import PlanningError, TripPlanningService
from tests.helpers import fake_rate, fake_weather, get_service

BASE = {"city": "Yogyakarta", "days": 3, "budget": "800000", "interests": ["culture"], "travel_style": "balanced",
        "display_currency": "USD"}


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.svc = get_service()

    def test_indonesian_plan_end_to_end(self):
        out = self.svc.plan({**BASE, "user_id": 5, "start_date": "2026-11-25"})
        self.assertEqual(out["currency"], "IDR")
        self.assertEqual(out["mode"], "personalised")
        self.assertEqual(len(out["itinerary"]["days"]), 3)
        b = out["budget"]
        self.assertAlmostEqual(b["food_reserve"] + b["transport_reserve"] + b["activity_budget"], b["total"], 1)
        self.assertLessEqual(out["itinerary"]["total_cost"], b["activity_budget"])
        self.assertTrue(all(r["city"] == "Yogyakarta" for r in out["recommendations"]))
        bad_day = out["itinerary"]["days"][1]                          # fake weather: day 2 is rainy
        self.assertTrue(bad_day["weather"]["is_bad_weather"])
        self.assertTrue(all(s["setting"] == "indoor" for s in bad_day["stops"]))
        self.assertEqual(bad_day["weather"]["description"], "Moderate rain")

    def test_pakistani_plan_keeps_pkr_and_notes_missing_cf(self):
        out = self.svc.plan({"city": "lahore", "days": 2, "budget": "60,000", "interests": ["history"], "user_id": 5})
        self.assertEqual(out["currency"], "PKR")
        self.assertTrue(any("no public ratings or collaborative-filtering history" in n for n in out["notes"]))
        stops = [s for d in out["itinerary"]["days"] for s in d["stops"]]
        self.assertTrue(stops)
        self.assertTrue(all(s["duration_estimated"] for s in stops))

    def test_budget_in_another_currency_is_converted(self):
        out = self.svc.plan({**BASE, "budget": "100", "budget_currency": "USD"})
        self.assertAlmostEqual(out["budget"]["total"], 100 * 16000.0)
        self.assertTrue(any("converted" in n for n in out["notes"]))

    def test_currency_failure_is_reported_not_hidden(self):
        def failing(base, target):
            raise services.ServiceError("exchange-rate service is down")
        svc = TripPlanningService(self.svc.catalog, self.svc.ratings, self.svc.hybrid, weather_fn=fake_weather, rate_fn=failing)
        with self.assertRaises(PlanningError) as ctx:
            svc.plan({**BASE, "budget_currency": "USD"})
        self.assertIn("Enter the budget in IDR", str(ctx.exception))
        # when no conversion is needed for the budget, a failing rate only removes the display conversion
        out = svc.plan({**BASE})
        self.assertTrue(any("Could not show amounts" in n for n in out["notes"]))
        self.assertIsNone(out["display"]["rate"])

    def test_unsupported_currency_code(self):
        def unsupported(base, target):
            raise services.UnsupportedCurrencyError("Unknown currency")
        svc = TripPlanningService(self.svc.catalog, self.svc.ratings, self.svc.hybrid, weather_fn=fake_weather, rate_fn=unsupported)
        with self.assertRaises(PlanningError):
            svc.plan({**BASE, "budget_currency": "ZZZ"})

    def test_weather_failure_does_not_stop_planning(self):
        def failing(lat, lon, days, start=None):
            raise services.ServiceError("weather service is down")
        today = datetime.date.today()
        start_date = today + datetime.timedelta(days=5)
        svc = TripPlanningService(self.svc.catalog, self.svc.ratings, self.svc.hybrid, weather_fn=failing,
                                  rate_fn=fake_rate, today_fn=lambda: today)
        out = svc.plan({**BASE, "start_date": start_date.isoformat()})
        self.assertTrue(any("not weather-checked" in n for n in out["notes"]))
        self.assertEqual(out["itinerary"]["days"][0]["date"], start_date.isoformat())
        self.assertEqual(out["itinerary"]["days"][0]["weather"]["description"], "Forecast unavailable")
        self.assertTrue(any(d["stops"] for d in out["itinerary"]["days"]))

    def test_short_weather_forecast_is_padded(self):
        short = lambda lat, lon, days, start=None: fake_weather(lat, lon, days, start)[:1]
        svc = TripPlanningService(self.svc.catalog, self.svc.ratings, self.svc.hybrid, weather_fn=short, rate_fn=fake_rate)
        out = svc.plan(BASE)
        self.assertEqual(len(out["itinerary"]["days"]), 3)
        self.assertTrue(any("fewer days" in n for n in out["notes"]))

    def test_dates_beyond_forecast_window_skip_the_weather_call(self):
        called = []
        spy = lambda *a, **k: called.append(1) or fake_weather(*a)
        svc = TripPlanningService(self.svc.catalog, self.svc.ratings, self.svc.hybrid, weather_fn=spy, rate_fn=fake_rate,
                                  today_fn=lambda: datetime.date(2026, 11, 20))
        out = svc.plan({**BASE, "start_date": "2027-03-01"})
        self.assertEqual(called, [])
        self.assertTrue(any("16-day forecast window" in n for n in out["notes"]))

    def test_tiny_budget_still_plans_free_places_and_never_overspends(self):
        out = self.svc.plan({**BASE, "budget": "10"})
        self.assertEqual(out["itinerary"]["total_cost"], 0)
        self.assertTrue(any(d["stops"] for d in out["itinerary"]["days"]))     # 137 attractions are free

    def test_budget_too_small_for_any_paid_place_is_explained(self):
        from recsys.content_based import ContentBasedRecommender
        from recsys.hybrid import HybridRecommender
        paid = self.svc.catalog[self.svc.catalog["price_local"] > 0].reset_index(drop=True)
        hybrid = HybridRecommender(paid, self.svc.ratings, self.svc.hybrid.cf, ContentBasedRecommender.fit(paid))
        svc = TripPlanningService(paid, self.svc.ratings, hybrid, weather_fn=fake_weather, rate_fn=fake_rate)
        out = svc.plan({**BASE, "budget": "10"})
        self.assertTrue(any("affordable" in n for n in out["notes"]))
        self.assertEqual(out["itinerary"]["total_cost"], 0)

    def test_new_traveller_with_a_few_ratings(self):
        out = self.svc.plan({**BASE, "user_ratings": [{"item_id": 1, "rating": 5}, {"item_id": 2, "rating": 2}]})
        self.assertEqual(out["mode"], "limited_history")

    def test_unknown_user_id_gets_cold_start_note(self):
        out = self.svc.recommend({"city": "Bandung", "user_id": 424242, "interests": ["nature"]})
        self.assertEqual(out["mode"], "interests_only")
        self.assertTrue(any("not in the rating data" in n for n in out["notes"]))

    def test_only_selected_interests_filter(self):
        out = self.svc.recommend({"city": "Bandung", "interests": ["nature"], "only_interests": True})
        self.assertTrue(all("nature" in r["tags"] for r in out["recommendations"]))

    def test_only_selected_interests_requires_at_least_one_valid_interest(self):
        for interests in ([], ["unknown-interest"], ""):
            with self.subTest(interests=interests):
                with self.assertRaises(PlanningError):
                    self.svc.recommend({"city": "Bandung", "interests": interests, "only_interests": True})

    def test_pakistan_without_interests_is_clearly_unranked(self):
        out = self.svc.recommend({"city": "Karachi"})
        self.assertEqual(out["mode"], "catalog_only")
        self.assertTrue(any("shown in catalog order" in note for note in out["notes"]))

    def test_result_is_json_serialisable(self):
        import json
        json.dumps(self.svc.plan({**BASE, "user_id": 9}))
        json.dumps(self.svc.plan({"city": "Karachi", "days": 1, "budget": 20000}))


class InvalidInputs(unittest.TestCase):
    def setUp(self):
        self.svc = get_service()

    def bad(self, **override):
        payload = {**BASE, **override}
        with self.assertRaises(PlanningError, msg=str(override)):
            self.svc.plan(payload)

    def test_rejected_requests(self):
        self.bad(city="Atlantis")
        self.bad(city="")
        self.bad(days=0)
        self.bad(days=17)
        self.bad(days="two")
        self.bad(budget="abc")
        self.bad(budget="-5")
        self.bad(budget="0")
        self.bad(budget="nan")
        self.bad(budget=None)
        self.bad(start_date="2020-01-01")
        self.bad(start_date="31/12/2026")
        self.bad(start_date="2035-01-01")
        self.bad(travel_style="wild")
        self.bad(budget_currency="DOLLARS")
        self.bad(interests=["unknown-interest"])
        self.bad(interests="nonsense")
        self.bad(user_id="abc")
        self.bad(user_ratings=[{"item_id": 1, "rating": 6}])
        self.bad(user_ratings=[{"item_id": 99999999, "rating": 3}])
        self.bad(user_ratings=[{"rating": 3}])
        self.bad(user_ratings="x")
        self.bad(user_ratings=[{"item_id": 1, "rating": 3}] * 31)

    def test_payload_must_be_an_object(self):
        for payload in (None, [], "x", 5):
            with self.assertRaises(PlanningError):
                self.svc.plan(payload)

    def test_unknown_interest_mixed_with_valid_is_reported_not_fatal(self):
        out = self.svc.plan({**BASE, "interests": ["culture", "skydiving"]})
        self.assertTrue(any("skydiving" in n for n in out["notes"]))


class ExpenseTests(unittest.TestCase):
    def test_summary_and_over_budget(self):
        out = TripPlanningService.expense_summary({"total_budget": 1000, "expenses": [
            {"category": "food", "amount": "250"}, {"category": "shopping", "amount": 900, "description": "gift"}],
            "planned_by_category": {"food": 300}})
        self.assertEqual(out["total_spent"], 1150)
        self.assertTrue(out["is_over_budget"])
        self.assertEqual(out["over_budget_by"], 150)
        self.assertEqual(out["remaining"], 0)
        self.assertEqual(out["planned_by_category"], {"food": 300.0})

    def test_invalid_expenses_rejected(self):
        for expenses in ([{"category": "food", "amount": "-1"}], [{"category": "yacht", "amount": 5}],
                         [{"category": "food", "amount": "abc"}], ["junk"]):
            with self.assertRaises(PlanningError):
                TripPlanningService.expense_summary({"total_budget": 1000, "expenses": expenses})
        with self.assertRaises(PlanningError):
            TripPlanningService.expense_summary({"total_budget": 0, "expenses": []})


class WebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app(get_service()).test_client()

    def test_pages_and_reference_endpoints(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        dest = self.client.get("/api/destinations").get_json()
        self.assertEqual(len(dest["destinations"]), 8)
        self.assertEqual(len(self.client.get("/api/users").get_json()["users"]), 300)
        places = self.client.get("/api/popular?city=Bandung").get_json()["places"]
        self.assertEqual(len(places), 8)

    def test_plan_endpoint(self):
        r = self.client.post("/api/plan", json={**BASE, "user_id": 3})
        self.assertEqual(r.status_code, 200)
        self.assertIn("itinerary", r.get_json())

    def test_errors_are_json_with_correct_status(self):
        r = self.client.post("/api/plan", json={**BASE, "days": 0})
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.get_json())
        self.assertEqual(self.client.post("/api/plan", data="not json").status_code, 400)
        self.assertEqual(self.client.post("/api/plan", json=[1, 2]).status_code, 400)
        self.assertEqual(self.client.get("/api/popular?city=Nowhere").status_code, 400)
        self.assertEqual(self.client.get("/nope").status_code, 404)
        self.assertEqual(self.client.post("/api/plan", data="x" * 70000, content_type="application/json").status_code, 413)

    def test_unexpected_exception_returns_generic_500(self):
        svc = get_service()
        with mock.patch.object(svc, "plan", side_effect=RuntimeError("secret internals")), \
                self.assertLogs("trip_planner", level="ERROR"):
            r = self.client.post("/api/plan", json=BASE)
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret", r.get_data(as_text=True))

    def test_expense_endpoint(self):
        r = self.client.post("/api/expenses/summary", json={"total_budget": 500, "expenses": [{"category": "food", "amount": 100}]})
        self.assertEqual(r.get_json()["remaining"], 400)


class ExternalServiceChanges(unittest.TestCase):
    def test_weather_request_uses_trip_dates_when_given(self):
        payload = {"daily": {"time": ["2026-11-25"], "temperature_2m_max": [30], "temperature_2m_min": [22],
                             "precipitation_sum": [0.0], "weathercode": [1]}}
        with mock.patch.object(services, "_get_json", return_value=payload) as get:
            days = services.get_weather_days(1.0, 2.0, 1, datetime.date(2026, 11, 25))
        params = get.call_args[0][1]
        self.assertEqual((params["start_date"], params["end_date"]), ("2026-11-25", "2026-11-25"))
        self.assertNotIn("forecast_days", params)
        self.assertTrue(days[0]["weather_known"])

    def test_original_weather_behaviour_is_unchanged_without_a_date(self):
        payload = {"daily": {"time": ["2026-11-25"], "temperature_2m_max": [30], "temperature_2m_min": [22],
                             "precipitation_sum": [0.0], "weathercode": [1]}}
        with mock.patch.object(services, "_get_json", return_value=payload) as get:
            services.get_weather_days(1.0, 2.0, 1)
        params = get.call_args[0][1]
        self.assertEqual(params["forecast_days"], 1)
        self.assertNotIn("start_date", params)

    def test_unknown_weather_days_dates(self):
        days = services.unknown_weather_days(2, datetime.date(2026, 12, 30))
        self.assertEqual([d["date"] for d in days], ["2026-12-30", "2026-12-31"])
        self.assertIsNone(services.unknown_weather_days(1)[0]["date"])

    def test_validate_start_date(self):
        today = datetime.date(2026, 11, 20)
        self.assertIsNone(validation.validate_start_date("", today))
        self.assertEqual(validation.validate_start_date("2026-11-20", today), today)
        for bad in ("2026-11-19", "tomorrow", "2026-13-01", "2030-01-01"):
            with self.assertRaises(ValueError):
                validation.validate_start_date(bad, today)


if __name__ == "__main__":
    unittest.main()
