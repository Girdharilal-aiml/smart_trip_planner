"""
End-to-end tests: run main() with scripted keyboard input and mocked services,
so every module (validation, services, planner, expenses, output) works together.
"""

import contextlib
import io
import re
import unittest
from unittest.mock import patch

import main
from fake_responses import good_day, rainy_day
from services import ServiceError

LOCATION = {"name": "Lahore", "country": "Pakistan", "latitude": 31.5, "longitude": 74.3}
FX = {"base": "PKR", "target": "USD", "rate": 0.0035, "updated": "Thu, 12 Nov 2026", "warning": None}
SUNNY = [good_day(date=f"2026-11-{12 + i}") for i in range(16)]


def run_app(answers, weather=None, fx=FX, coords=LOCATION, weather_error=None, fx_error=None):
    """Run main() feeding `answers` to input(). Returns everything that was printed."""
    answers = list(answers)

    def fake_input(prompt=""):
        if not answers:
            raise EOFError
        return answers.pop(0)

    def fake_weather(lat, lon, days):
        if weather_error:
            raise weather_error
        return (weather or SUNNY)[:days]

    out = io.StringIO()
    with contextlib.redirect_stdout(out), \
         patch("builtins.input", side_effect=fake_input), \
         patch("main.get_coordinates", side_effect=weather_error) if weather_error else \
         patch("main.get_coordinates", return_value=coords), \
         patch("main.get_weather_days", side_effect=fake_weather), \
         patch("main.get_exchange_rate", side_effect=fx_error) if fx_error else \
         patch("main.get_exchange_rate", return_value=fx):
        main.main()
    return out.getvalue(), answers  # answers left over = inputs the app never asked for


def trip(days="3", budget="50000", interests="history,food", style="balanced", currency="USD"):
    return ["Lahore", days, budget, interests, style, currency]


class HappyPathTests(unittest.TestCase):
    def test_full_run_with_expenses(self):
        text, left = run_app(trip() + ["n",            # no weather simulation
                                       "1", "1", "1200", "Lunch",    # add food 1200
                                       "1", "transport", "300", "",  # add transport 300
                                       "2",                          # view
                                       "3"])                         # finish
        self.assertEqual(left, [])
        for expected in ("TRIP PLAN: Lahore, Pakistan", "BUDGET ALLOCATION", "ITINERARY",
                         "ESTIMATED COSTS", "ACTUAL EXPENSES", "Total spent:", "1,500.00 PKR",
                         "Remaining budget: 48,500.00 PKR", "within budget", "~"):
            self.assertIn(expected, text)
        self.assertNotIn("Unexpected error", text)
        self.assertNotIn("OVER BUDGET", text)

    def test_exchange_rate_and_disclaimer_displayed(self):
        text, _ = run_app(trip() + ["n", "3"])
        self.assertIn("1 PKR = 0.0035 USD", text)
        self.assertIn("Thu, 12 Nov 2026", text)
        self.assertIn("indicative", text)
        self.assertIn("50,000.00 PKR (~175.00 USD)", text)

    def test_estimates_and_actuals_are_separate_sections(self):
        text, _ = run_app(trip() + ["n", "1", "1", "500", "", "3"])
        self.assertLess(text.index("ESTIMATED COSTS"), text.index("ACTUAL EXPENSES"))
        # Planned food reserve is shown as an estimate, while only 500 is actually spent.
        self.assertIn("12,500.00", text)           # 25% food reserve of 50,000
        self.assertIn("Total spent:      500.00 PKR", text)


class TravelStyleOutputTests(unittest.TestCase):
    def test_free_time_shown_more_for_relaxed(self):
        counts = {}
        for style in ("relaxed", "balanced", "packed"):
            text, _ = run_app(trip(days="3", style=style) + ["n", "3"])
            counts[style] = text.count("(free time)")
        self.assertGreater(counts["relaxed"], counts["balanced"])
        self.assertGreater(counts["balanced"], counts["packed"])
        self.assertEqual(counts["relaxed"], 6)
        self.assertEqual(counts["packed"], 0)

    def test_style_description_in_header(self):
        text, _ = run_app(trip(style="relaxed") + ["n", "3"])
        self.assertIn("relaxed (1 activity per day", text)


class InvalidInputTests(unittest.TestCase):
    def test_bad_answers_are_re_asked_not_crashed(self):
        answers = [
            "Paris", "", "lahore",                    # destination: unknown, empty, then fine (case-insensitive)
            "abc", "0", "17", "2.5", "2",             # days
            "abc", "-100", "0", "nan", "inf", "20,000",  # budget
            "skydiving", "history",                   # interests
            "wild", "Packed",                         # travel style
            "12", "US", "eur",                        # currency
            "n", "3",
        ]
        eur = {**FX, "target": "EUR", "rate": 0.003}
        text, left = run_app(answers, fx=eur)
        self.assertEqual(left, [])
        self.assertGreaterEqual(text.count("Invalid input"), 14)
        self.assertNotIn("Unexpected error", text)
        self.assertIn("TRIP PLAN", text)
        self.assertIn("20,000.00 PKR (~60.00 EUR)", text)

    def test_unknown_interest_is_ignored_with_notice(self):
        text, _ = run_app(trip(interests="history, skydiving") + ["n", "3"])
        self.assertIn("Ignoring unrecognised interests: skydiving", text)
        self.assertIn("Interests:   history", text)

    def test_blank_interests_allowed(self):
        text, _ = run_app(trip(interests="") + ["n", "3"])
        self.assertIn("Interests:   (none)", text)

    def test_blank_style_and_currency_use_defaults(self):
        text, _ = run_app(trip(style="", currency="") + ["n", "3"])
        self.assertIn("Style:       balanced", text)
        self.assertIn("USD", text)

    def test_invalid_expense_inputs_are_re_asked(self):
        text, left = run_app(trip() + ["n", "1", "pets", "0", "food", "abc", "-5", "100", "Snacks", "3"])
        self.assertEqual(left, [])
        self.assertGreaterEqual(text.count("Invalid input"), 4)
        self.assertIn("Total spent:      100.00 PKR", text)

    def test_invalid_menu_choice(self):
        text, _ = run_app(trip() + ["n", "9", "3"])
        self.assertIn("Please choose 1, 2 or 3", text)

    def test_ctrl_c_or_eof_exits_politely(self):
        text, _ = run_app(["Lahore", "2"])   # input ends early
        self.assertIn("Cancelled", text)
        self.assertNotIn("Traceback", text)


class BudgetBehaviourTests(unittest.TestCase):
    def test_tiny_budget_still_produces_valid_plan_with_notes(self):
        text, _ = run_app(trip(budget="100", style="packed") + ["n", "3"])
        self.assertIn("NOTES", text)
        self.assertIn("free time", text)
        self.assertNotIn("Unexpected error", text)

    def test_unallocated_buffer_is_never_negative(self):
        for budget in ("1", "100", "5000", "100000"):
            for style in ("relaxed", "packed"):
                text, _ = run_app(trip(budget=budget, style=style) + ["n", "3"])
                match = re.search(r"Unallocated buffer:\s+(-?[\d,]+\.\d\d)", text)
                self.assertIsNotNone(match, (budget, style))
                self.assertGreaterEqual(float(match.group(1).replace(",", "")), 0, (budget, style))

    def test_exceeding_budget_is_flagged(self):
        text, _ = run_app(trip(budget="1000") + ["n", "1", "shopping", "1500", "Souvenirs", "3"])
        self.assertIn("OVER BUDGET by 500.00 PKR", text)
        self.assertIn("Remaining budget: 0.00 PKR", text)

    def test_exact_budget_is_not_over(self):
        text, _ = run_app(trip(budget="1000") + ["n", "1", "food", "1000", "", "3"])
        self.assertNotIn("OVER BUDGET", text)
        self.assertIn("Remaining budget: 0.00 PKR", text)


class DurationTests(unittest.TestCase):
    def test_many_durations_and_styles_run_cleanly(self):
        for days in ("1", "2", "5", "10", "16"):
            for style in ("relaxed", "balanced", "packed"):
                text, left = run_app(trip(days=days, style=style) + ["n", "3"])
                self.assertEqual(left, [], (days, style))
                self.assertNotIn("Unexpected error", text, (days, style))
                self.assertIn(f"Day {days} ", text)

    def test_long_trip_reports_activities_running_out(self):
        text, _ = run_app(trip(days="10", style="packed", budget="500000") + ["n", "3"])
        self.assertIn("every activity for this city is already used", text)

    def test_shorter_forecast_plans_available_days_only(self):
        text, _ = run_app(trip(days="5") + ["n", "3"], weather=SUNNY[:2])
        self.assertIn("only covers 2 of your 5 days", text)
        self.assertIn("Days:        2", text)
        self.assertNotIn("Day 3", text)


class WeatherAdaptationFlowTests(unittest.TestCase):
    def test_simulated_rain_replaces_outdoor_activities(self):
        text, left = run_app(trip(days="2") + ["y", "2", "n", "3"])
        self.assertEqual(left, [])
        self.assertIn("SIMULATED rain", text)
        self.assertIn("ADAPTED ITINERARY (Day 2 only)", text)
        self.assertIn("->", text)

    def test_invalid_day_for_simulation_is_re_asked(self):
        text, left = run_app(trip(days="2") + ["y", "9", "x", "1", "n", "3"])
        self.assertEqual(left, [])
        self.assertGreaterEqual(text.count("Invalid input"), 2)

    def test_keeping_adapted_plan_updates_the_planned_activity_estimate(self):
        base = trip(days="2", style="packed", budget="30000")
        # simulate rain on day 1, then keep (y) or decline (n) the adapted plan; add 1 PKR; view report
        kept, _ = run_app(base + ["y", "1", "y", "1", "1", "1", "", "2", "3"])
        declined, _ = run_app(base + ["y", "1", "n", "1", "1", "1", "", "2", "3"])
        table_line = lambda text: next(l for l in text.splitlines() if l.strip().startswith("activities") and "Actual" not in l)
        self.assertIn("3,600.00", table_line(kept))      # adapted plan: cheaper indoor activities
        self.assertIn("4,400.00", table_line(declined))  # original plan unchanged

    def test_known_rainy_forecast_has_no_outdoor_activity_that_day(self):
        weather = [good_day(), rainy_day(), good_day()]
        text, _ = run_app(trip(days="3", style="packed", budget="60000") + ["n", "3"], weather=weather)
        day2 = text.split("Day 2")[1].split("Day 3")[0]
        self.assertNotIn("[outdoor", day2)
        self.assertIn("bad weather", day2)


class ApiFailureFlowTests(unittest.TestCase):
    def test_weather_failure_user_stops(self):
        text, _ = run_app(trip() + ["n"], weather_error=ServiceError("The weather service is unavailable."))
        self.assertIn("Could not get weather data", text)
        self.assertIn("Stopped", text)
        self.assertNotIn("ITINERARY", text)

    def test_weather_failure_user_continues_without_weather(self):
        text, _ = run_app(trip() + ["y", "n", "3"], weather_error=ServiceError("The weather service is unavailable."))
        self.assertIn("weather data unavailable", text)
        self.assertIn("ITINERARY", text)
        self.assertNotIn("Unexpected error", text)
        self.assertNotIn("rain 0", text)       # no invented weather

    def test_currency_failure_shows_pkr_only(self):
        text, _ = run_app(trip() + ["n", "3"], fx_error=ServiceError("The exchange-rate service is unavailable."))
        self.assertIn("Currency conversion unavailable", text)
        self.assertIn("PKR only", text)
        self.assertNotIn("~", text)
        self.assertIn("ITINERARY", text)

    def test_stale_rate_warning_shown(self):
        stale = {**FX, "warning": "This exchange rate is about 5 days old and may be outdated."}
        text, _ = run_app(trip() + ["n", "3"], fx=stale)
        self.assertIn("WARNING: This exchange rate is about 5 days old", text)

    def test_unexpected_crash_is_shown_politely(self):
        with patch("main.build_itinerary", side_effect=RuntimeError("bug")):
            text, _ = run_app(trip() + ["n", "3"])
        self.assertIn("Unexpected error: bug", text)
        self.assertNotIn("Traceback", text)


if __name__ == "__main__":
    unittest.main()
