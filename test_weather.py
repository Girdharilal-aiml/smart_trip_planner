"""Tests for weather parsing in services.py. No real network calls are made."""

import unittest
from unittest.mock import patch

from fake_responses import FakeResponse, weather_payload
from services import ServiceError, describe_weather, get_weather_days, unknown_weather_days


def fetch(payload, days=3):
    with patch("services.requests.get", return_value=FakeResponse(payload)):
        return get_weather_days(31.5, 74.3, days)


class WeatherParsingTests(unittest.TestCase):
    def test_normal_forecast_is_normalised(self):
        days = fetch(weather_payload(3, rain=[0.0, 6.0, 0.0], codes=[1, 63, 1]))
        self.assertEqual(len(days), 3)
        self.assertEqual(days[0]["date"], "2026-11-12")
        self.assertEqual([d["is_bad_weather"] for d in days], [False, True, False])
        self.assertTrue(all(d["weather_known"] for d in days))

    def test_request_asks_for_the_right_number_of_days(self):
        with patch("services.requests.get", return_value=FakeResponse(weather_payload(2))) as get:
            get_weather_days(31.5, 74.3, 2)
        self.assertEqual(get.call_args.kwargs["params"]["forecast_days"], 2)

    def test_newer_api_field_name_weather_code_is_accepted(self):
        payload = weather_payload(2)
        payload["daily"]["weather_code"] = payload["daily"].pop("weathercode")
        self.assertEqual(len(fetch(payload, 2)), 2)

    def test_missing_values_become_unknown_not_invented(self):
        days = fetch(weather_payload(2, rain=[None, 0.0]), 2)
        self.assertIsNone(days[0]["rain_mm"])
        self.assertFalse(days[0]["weather_known"])
        self.assertFalse(days[0]["is_bad_weather"])
        self.assertTrue(days[1]["weather_known"])

    def test_non_numeric_values_become_unknown(self):
        days = fetch(weather_payload(1, temperature_2m_max=["hot"]), 1)
        self.assertIsNone(days[0]["temp_max"])
        self.assertFalse(days[0]["weather_known"])

    def test_fewer_days_than_requested_is_returned_as_is(self):
        self.assertEqual(len(fetch(weather_payload(2), days=5)), 2)

    def test_more_days_than_requested_is_trimmed(self):
        self.assertEqual(len(fetch(weather_payload(5), days=3)), 3)

    def test_bad_payloads_raise_service_error(self):
        broken = [
            None, [], {}, {"daily": None}, {"daily": {}},
            weather_payload(0),
            weather_payload(3, precipitation_sum=[0.0]),   # mismatched lengths
            weather_payload(3, time="not a list"),
        ]
        for payload in broken:
            with self.assertRaises(ServiceError, msg=str(payload)[:60]):
                fetch(payload)

    def test_missing_column_raises_service_error(self):
        payload = weather_payload(2)
        del payload["daily"]["precipitation_sum"]
        with self.assertRaises(ServiceError):
            fetch(payload, 2)


class WeatherHelpersTests(unittest.TestCase):
    def test_unknown_weather_days(self):
        days = unknown_weather_days(3)
        self.assertEqual(len(days), 3)
        for d in days:
            self.assertFalse(d["weather_known"])
            self.assertFalse(d["is_bad_weather"])
            self.assertIsNone(d["rain_mm"])

    def test_describe_weather(self):
        self.assertEqual(describe_weather(63), "Moderate rain")
        self.assertEqual(describe_weather(None), "Unknown")
        self.assertEqual(describe_weather(1234), "Code 1234")


if __name__ == "__main__":
    unittest.main()
