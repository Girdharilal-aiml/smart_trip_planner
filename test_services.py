"""Tests for the shared request helper and geocoding. No real network calls are made."""

import unittest
from unittest.mock import patch

import requests

import services
from fake_responses import FakeResponse
from services import ServiceError, get_coordinates


def patched_get(*responses):
    """Patch requests.get to return/raise the given items in order."""
    return patch("services.requests.get", side_effect=list(responses))


NO_SLEEP = patch("services.time.sleep")


class RequestHelperTests(unittest.TestCase):
    def setUp(self):
        self.sleep = NO_SLEEP.start()
        self.addCleanup(NO_SLEEP.stop)

    def test_success_returns_json(self):
        with patched_get(FakeResponse({"ok": 1})) as get:
            self.assertEqual(services._get_json("http://x", None, "test service"), {"ok": 1})
        self.assertEqual(get.call_args.kwargs["timeout"], services.TIMEOUT_SECONDS)

    def test_every_request_has_a_timeout(self):
        with patched_get(FakeResponse({})) as get:
            services._get_json("http://x", {"a": 1}, "test service")
        self.assertIn("timeout", get.call_args.kwargs)
        self.assertGreater(get.call_args.kwargs["timeout"], 0)

    def test_timeout_is_retried_then_succeeds(self):
        with patched_get(requests.exceptions.Timeout(), FakeResponse({"ok": 1})) as get:
            self.assertEqual(services._get_json("http://x", None, "test service"), {"ok": 1})
        self.assertEqual(get.call_count, 2)

    def test_timeout_every_time_gives_friendly_error(self):
        err = requests.exceptions.Timeout()
        with patched_get(err, err, err) as get:
            with self.assertRaises(ServiceError) as ctx:
                services._get_json("http://x", None, "weather service")
        self.assertEqual(get.call_count, services.MAX_ATTEMPTS)
        self.assertIn("weather service", str(ctx.exception))
        self.assertIn("too long", str(ctx.exception))

    def test_connection_error_gives_friendly_error(self):
        err = requests.exceptions.ConnectionError("boom")
        with patched_get(err, err, err):
            with self.assertRaises(ServiceError) as ctx:
                services._get_json("http://x", None, "weather service")
        self.assertIn("internet connection", str(ctx.exception))
        self.assertNotIn("boom", str(ctx.exception))  # no raw technical text for the user

    def test_server_error_is_retried(self):
        with patched_get(FakeResponse(status_code=503), FakeResponse({"ok": 1})) as get:
            self.assertEqual(services._get_json("http://x", None, "s"), {"ok": 1})
        self.assertEqual(get.call_count, 2)

    def test_rate_limit_waits_for_retry_after_then_succeeds(self):
        limited = FakeResponse(status_code=429, headers={"Retry-After": "3"})
        with patched_get(limited, FakeResponse({"ok": 1})):
            self.assertEqual(services._get_json("http://x", None, "s"), {"ok": 1})
        self.sleep.assert_called_with(3.0)

    def test_rate_limit_wait_is_capped(self):
        limited = FakeResponse(status_code=429, headers={"Retry-After": "9999"})
        with patched_get(limited, FakeResponse({"ok": 1})):
            services._get_json("http://x", None, "s")
        self.sleep.assert_called_with(services.MAX_RETRY_AFTER_SECONDS)

    def test_rate_limit_with_junk_header_still_works(self):
        limited = FakeResponse(status_code=429, headers={"Retry-After": "tomorrow"})
        with patched_get(limited, FakeResponse({"ok": 1})):
            self.assertEqual(services._get_json("http://x", None, "s"), {"ok": 1})

    def test_persistent_rate_limit_reports_rate_limit(self):
        limited = FakeResponse(status_code=429)
        with patched_get(limited, limited, limited):
            with self.assertRaises(ServiceError) as ctx:
                services._get_json("http://x", None, "exchange-rate service")
        self.assertIn("rate limit", str(ctx.exception))

    def test_client_error_is_not_retried(self):
        with patched_get(FakeResponse(status_code=404)) as get:
            with self.assertRaises(ServiceError) as ctx:
                services._get_json("http://x", None, "s")
        self.assertEqual(get.call_count, 1)
        self.assertIn("404", str(ctx.exception))

    def test_invalid_json_gives_friendly_error(self):
        with patched_get(FakeResponse(bad_json=True)):
            with self.assertRaises(ServiceError) as ctx:
                services._get_json("http://x", None, "s")
        self.assertIn("could not read", str(ctx.exception))

    def test_unexpected_requests_error_is_wrapped(self):
        with patched_get(requests.exceptions.InvalidURL("bad")):
            with self.assertRaises(ServiceError):
                services._get_json("http://x", None, "s")


class GeocodingTests(unittest.TestCase):
    def setUp(self):
        NO_SLEEP.start()
        self.addCleanup(NO_SLEEP.stop)

    GOOD = {"results": [{"name": "Lahore", "country": "Pakistan", "latitude": 31.55, "longitude": 74.34}]}

    def test_city_found(self):
        with patched_get(FakeResponse(self.GOOD)):
            loc = get_coordinates("Lahore")
        self.assertEqual(loc, {"name": "Lahore", "country": "Pakistan", "latitude": 31.55, "longitude": 74.34})

    def test_city_not_found_is_a_value_error(self):
        for payload in ({}, {"results": []}, []):
            with patched_get(FakeResponse(payload)):
                with self.assertRaises(ValueError):
                    get_coordinates("Atlantis")

    def test_empty_city_name_never_calls_api(self):
        with patched_get() as get:
            with self.assertRaises(ValueError):
                get_coordinates("   ")
        get.assert_not_called()

    def test_missing_coordinates_in_response(self):
        with patched_get(FakeResponse({"results": [{"name": "Lahore"}]})):
            with self.assertRaises(ServiceError):
                get_coordinates("Lahore")

    def test_missing_optional_country_is_ok(self):
        payload = {"results": [{"name": "Lahore", "latitude": 31.5, "longitude": 74.3}]}
        with patched_get(FakeResponse(payload)):
            self.assertEqual(get_coordinates("Lahore")["country"], "")

    def test_api_failure_propagates_as_service_error(self):
        err = requests.exceptions.Timeout()
        with patched_get(err, err, err):
            with self.assertRaises(ServiceError):
                get_coordinates("Lahore")


if __name__ == "__main__":
    unittest.main()
