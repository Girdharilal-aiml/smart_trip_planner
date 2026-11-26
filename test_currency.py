"""Tests for currency conversion and its failure handling. No real network calls are made."""

import unittest
from unittest.mock import patch

import requests

from fake_responses import FakeResponse, rates_payload
from main import choose_currency, money, print_currency_note
from services import STALE_RATE_HOURS, ServiceError, UnsupportedCurrencyError, get_exchange_rate


def fetch(payload=None, target="USD", **kwargs):
    with patch("services.requests.get", return_value=FakeResponse(payload or rates_payload(**kwargs))) as get:
        result = get_exchange_rate("PKR", target)
    return result, get


class ExchangeRateTests(unittest.TestCase):
    def test_successful_rate(self):
        result, get = fetch()
        self.assertEqual(result["rate"], 0.0035)
        self.assertEqual((result["base"], result["target"]), ("PKR", "USD"))
        self.assertIsNone(result["warning"])
        self.assertIn("PKR", get.call_args.args[0])

    def test_lowercase_codes_are_accepted(self):
        with patch("services.requests.get", return_value=FakeResponse(rates_payload())):
            self.assertEqual(get_exchange_rate("pkr", "usd")["target"], "USD")

    def test_conversion_arithmetic(self):
        result, _ = fetch()
        self.assertAlmostEqual(20000 * result["rate"], 70.0)

    def test_same_currency_needs_no_api_call(self):
        with patch("services.requests.get") as get:
            result = get_exchange_rate("PKR", "PKR")
        get.assert_not_called()
        self.assertEqual(result["rate"], 1.0)

    def test_unsupported_currency(self):
        with self.assertRaises(UnsupportedCurrencyError):
            fetch(target="XYZ")

    def test_invalid_code_format_never_calls_api(self):
        with patch("services.requests.get") as get:
            for bad in ("US", "USDX", "12$", ""):
                with self.assertRaises(ValueError):
                    get_exchange_rate("PKR", bad)
        get.assert_not_called()

    def test_error_result_from_api(self):
        with self.assertRaises(ServiceError):
            fetch({"result": "error", "error-type": "unsupported-code"})

    def test_malformed_responses(self):
        for payload in (["x"], {"result": "success"}, {"result": "success", "rates": "none"}):
            with self.assertRaises(ServiceError, msg=str(payload)):
                fetch(payload)

    def test_invalid_rate_values_are_rejected(self):
        for bad_rate in (0, -1, None, "0.0035", float("nan"), True):
            with self.assertRaises(ServiceError, msg=str(bad_rate)):
                fetch(rates_payload(rates={"USD": bad_rate}))


class OutdatedRateTests(unittest.TestCase):
    def test_fresh_rate_has_no_warning(self):
        self.assertIsNone(fetch(age_hours=3)[0]["warning"])

    def test_old_rate_has_warning(self):
        result, _ = fetch(age_hours=STALE_RATE_HOURS + 48)
        self.assertIn("outdated", result["warning"])

    def test_unknown_age_has_warning(self):
        payload = rates_payload()
        del payload["time_last_update_unix"]
        self.assertIn("recent", fetch(payload)[0]["warning"])


class ApiFailureTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("services.time.sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_failures_become_service_errors_never_a_fake_rate(self):
        failures = [
            [requests.exceptions.Timeout()] * 3,
            [requests.exceptions.ConnectionError()] * 3,
            [FakeResponse(status_code=500)] * 3,
            [FakeResponse(status_code=429)] * 3,
            [FakeResponse(bad_json=True)],
        ]
        for responses in failures:
            with patch("services.requests.get", side_effect=responses):
                with self.assertRaises(ServiceError):
                    get_exchange_rate("PKR", "USD")

    def test_temporary_failure_then_success(self):
        with patch("services.requests.get",
                   side_effect=[requests.exceptions.Timeout(), FakeResponse(rates_payload())]):
            self.assertEqual(get_exchange_rate("PKR", "USD")["rate"], 0.0035)


class DisplayTests(unittest.TestCase):
    FX = {"base": "PKR", "target": "USD", "rate": 0.0035, "updated": "Thu, 12 Nov 2026", "warning": None}

    def test_money_with_conversion(self):
        self.assertEqual(money(20000, self.FX), "20,000.00 PKR (~70.00 USD)")

    def test_money_without_rate_shows_pkr_only(self):
        self.assertEqual(money(20000, None), "20,000.00 PKR")

    def test_money_for_pkr_target_has_no_duplicate(self):
        self.assertEqual(money(500, {**self.FX, "target": "PKR", "rate": 1.0}), "500.00 PKR")

    def test_zero_amount(self):
        self.assertEqual(money(0, self.FX), "0.00 PKR (~0.00 USD)")

    def test_currency_note_shows_rate_date_and_disclaimer(self):
        with patch("builtins.print") as out:
            print_currency_note({}, self.FX)
        text = " ".join(str(c.args[0]) for c in out.call_args_list)
        self.assertIn("0.0035", text)
        self.assertIn("Thu, 12 Nov 2026", text)
        self.assertIn("indicative", text)

    def test_currency_note_shows_stale_warning(self):
        with patch("builtins.print") as out:
            print_currency_note({}, {**self.FX, "warning": "This exchange rate is about 5 days old and may be outdated."})
        self.assertIn("WARNING", " ".join(str(c.args[0]) for c in out.call_args_list))

    def test_currency_note_when_unavailable(self):
        with patch("builtins.print") as out:
            print_currency_note({}, None)
        self.assertIn("PKR only", out.call_args_list[0].args[0])


class ChooseCurrencyTests(unittest.TestCase):
    def test_unsupported_code_asks_again(self):
        good = {"target": "EUR", "rate": 0.003, "updated": "x", "warning": None, "base": "PKR"}
        with patch("builtins.input", side_effect=["XYZ", "EUR"]), \
             patch("main.get_exchange_rate", side_effect=[UnsupportedCurrencyError("no"), good]), \
             patch("builtins.print"):
            code, fx = choose_currency()
        self.assertEqual((code, fx), ("EUR", good))

    def test_api_down_falls_back_to_pkr_only(self):
        with patch("builtins.input", return_value="USD"), \
             patch("main.get_exchange_rate", side_effect=ServiceError("down")), \
             patch("builtins.print"):
            code, fx = choose_currency()
        self.assertEqual(code, "USD")
        self.assertIsNone(fx)

    def test_blank_defaults_to_usd(self):
        with patch("builtins.input", return_value=""), \
             patch("main.get_exchange_rate", side_effect=ServiceError("down")) as rate, \
             patch("builtins.print"):
            code, _ = choose_currency()
        self.assertEqual(code, "USD")
        self.assertEqual(rate.call_args.args, ("PKR", "USD"))


if __name__ == "__main__":
    unittest.main()
