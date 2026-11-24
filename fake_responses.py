"""
Helpers shared by the tests: fake API responses so no test needs the internet.
(This file is not a test itself.)
"""

import time


class FakeResponse:
    """Looks enough like requests.Response for services.py."""

    def __init__(self, json_data=None, status_code=200, headers=None, bad_json=False):
        self._json = json_data
        self.status_code = status_code
        self.headers = headers or {}
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._json


def weather_payload(days=3, rain=None, codes=None, **column_overrides):
    """An Open-Meteo style forecast. `rain` and `codes` are optional per-day lists."""
    rain = rain or [0.0] * days
    codes = codes or [1] * days
    daily = {
        "time": [f"2026-11-{12 + i:02d}" for i in range(days)],
        "temperature_2m_max": [30.0] * days,
        "temperature_2m_min": [20.0] * days,
        "precipitation_sum": list(rain),
        "weathercode": list(codes),
    }
    daily.update(column_overrides)
    return {"daily": daily}


def rates_payload(rates=None, age_hours=1, **overrides):
    """An open.er-api.com style response whose 'last update' is age_hours old."""
    last_update = time.time() - age_hours * 3600
    data = {
        "result": "success",
        "time_last_update_unix": last_update,
        "time_last_update_utc": "Thu, 12 Nov 2026 00:00:01 +0000",
        "rates": rates if rates is not None else {"PKR": 1, "USD": 0.0035, "EUR": 0.003, "AED": 0.013},
    }
    data.update(overrides)
    return data


def good_day(**overrides):
    day = {"date": "2026-11-12", "temp_max": 30.0, "temp_min": 22.0, "rain_mm": 0.0,
           "weather_code": 1, "is_bad_weather": False, "weather_known": True}
    day.update(overrides)
    return day


def rainy_day(**overrides):
    return good_day(rain_mm=8.0, weather_code=63, is_bad_weather=True, **overrides)
