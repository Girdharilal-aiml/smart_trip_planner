"""Shared test fixtures (built once; loading the real project data takes about a second)."""

import datetime

import services
from recsys.service import TripPlanningService

_service = None
CALLS = {"weather": 0, "rate": 0}


def fake_weather(lat, lon, days, start_date=None, bad_days=(1,)):
    CALLS["weather"] += 1
    out = services.unknown_weather_days(days, start_date or datetime.date(2026, 12, 1))
    for n, d in enumerate(out):
        bad = n in bad_days
        d.update(temp_max=30, temp_min=23, rain_mm=10.0 if bad else 0.0, weather_code=63 if bad else 1,
                 weather_known=True, is_bad_weather=bad)
    return out


def fake_rate(base, target):
    CALLS["rate"] += 1
    table = {("PKR", "IDR"): 55.0, ("IDR", "PKR"): 1 / 55.0, ("USD", "IDR"): 16000.0, ("IDR", "USD"): 1 / 16000.0,
             ("PKR", "USD"): 0.0036, ("USD", "PKR"): 280.0}
    rate = 1.0 if base == target else table[(base, target)]
    return {"base": base, "target": target, "rate": rate, "updated": "test", "warning": None}


def get_service():
    global _service
    if _service is None:
        _service = TripPlanningService.from_project(
            weather_fn=fake_weather, rate_fn=fake_rate, today_fn=lambda: datetime.date(2026, 11, 20))
    return _service
