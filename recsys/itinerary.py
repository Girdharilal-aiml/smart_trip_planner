"""
Time-, budget- and weather-aware day-by-day itinerary builder.

Works on the unified catalog (Indonesia and Pakistan). The ORIGINAL slot-based planner
(planner.py, used by main.py) is kept unchanged; this module reuses its weather rule
(`day_is_bad`), its budget carry-over idea and the travel-style definitions (models.TRAVEL_STYLES).

Rules (all enforced in code, all covered by tests):
  * Total cost never exceeds the activity budget. A day may spend at most
    (remaining budget / remaining days); unspent money carries over to later days.
  * Number of stops per day = number of periods of the travel style (relaxed 1, balanced 2, packed 3).
  * Each day has a time limit (relaxed 4 h, balanced 7 h, packed 10 h) covering visit durations
    PLUS travel between stops, starting at 09:00.
  * Outdoor places are never scheduled on a bad-weather day.
  * An attraction is used at most once per trip.
  * Next stop = best recommendation score, minus a small penalty for travel time, so stops in one
    day tend to be close together. Travel time uses straight-line distance x 1.3 at 25 km/h + 10 min
    when coordinates exist; otherwise a flat 30 min (Pakistani data has no coordinates).
  * Optional `closed_weekdays` (0=Monday) on a candidate is respected when the trip date is known.
    The shipped datasets contain no opening hours, so this is unused by the shipped data.
"""

import datetime
import math

from models import TRAVEL_STYLES
from scoring import day_is_bad

EPSILON = 1e-9
DAY_START_MINUTES = 9 * 60
STYLE_TIME_LIMIT_MIN = {"relaxed": 240, "balanced": 420, "packed": 600}
FLAT_TRAVEL_MIN = 30
AVG_SPEED_KMH = 25.0
ROAD_FACTOR = 1.3
TRAVEL_OVERHEAD_MIN = 10
TRAVEL_PENALTY_PER_HOUR = 0.10
WEATHER_BONUS = 0.05


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


def _finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def travel_minutes(a, b):
    """Estimated minutes between two attractions (see module docstring)."""
    if all(_finite(v) for v in (a.get("lat"), a.get("lon"), b.get("lat"), b.get("lon"))):
        km = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * ROAD_FACTOR
        return round(km / AVG_SPEED_KMH * 60 + TRAVEL_OVERHEAD_MIN)
    return FLAT_TRAVEL_MIN


def _clock(minutes):
    return f"{int(minutes) // 60:02d}:{int(minutes) % 60:02d}"


def _day_order(weather_days):
    return sorted(range(len(weather_days)), key=lambda i: (not day_is_bad(weather_days[i]), i))


def _is_closed(candidate, date):
    closed = candidate.get("closed_weekdays")
    return bool(closed) and date is not None and date.weekday() in closed


def build_trip_itinerary(candidates, weather_days, activity_budget, travel_style="balanced",
                         start_date=None):
    """
    candidates: list of dicts with item_id, name, price_local, duration_min, setting, score
                (0-1), and optionally lat, lon, closed_weekdays, duration_estimated, why.
    weather_days: one weather dict per trip day (see services.get_weather_days).
    Returns {"days": [...], "total_cost", "activity_budget", "unspent", "warnings"}.
    """
    if travel_style not in TRAVEL_STYLES:
        raise ValueError(f"Unknown travel style '{travel_style}'. Choose from: {', '.join(TRAVEL_STYLES)}")
    if not math.isfinite(activity_budget) or activity_budget < 0:
        raise ValueError("Activity budget must be zero or a positive number.")
    if not weather_days:
        raise ValueError("At least one trip day is required.")

    max_stops = len(TRAVEL_STYLES[travel_style])
    time_limit = STYLE_TIME_LIMIT_MIN[travel_style]
    pool = list(candidates)
    used = set()
    remaining_budget = float(activity_budget)
    n_days = len(weather_days)
    plans = {}

    for order_pos, day_idx in enumerate(_day_order(weather_days)):
        weather = weather_days[day_idx]
        bad = day_is_bad(weather)
        known = bool(weather.get("weather_known", False))
        date = start_date + datetime.timedelta(days=day_idx) if start_date else None
        day_cap = remaining_budget / (n_days - order_pos)
        spent, elapsed, stops, last = 0.0, 0.0, [], None

        while len(stops) < max_stops:
            best = None
            for c in pool:
                if c["item_id"] in used or _is_closed(c, date):
                    continue
                if bad and c.get("setting") == "outdoor":
                    continue
                if spent + c["price_local"] > day_cap + EPSILON:
                    continue
                travel = 0 if last is None else travel_minutes(last, c)
                if elapsed + travel + c["duration_min"] > time_limit + EPSILON:
                    continue
                bonus = 0.0
                if known and ((bad and c.get("setting") == "indoor") or (not bad and c.get("setting") == "outdoor")):
                    bonus = WEATHER_BONUS
                value = c["score"] + bonus - TRAVEL_PENALTY_PER_HOUR * travel / 60
                key = (value, c["score"], -c["price_local"], -c["item_id"])
                if best is None or key > best[0]:
                    best = (key, c, travel)
            if best is None:
                break
            _, c, travel = best
            start = DAY_START_MINUTES + elapsed + travel
            end = start + c["duration_min"]
            stops.append({
                "item_id": c["item_id"], "name": c["name"], "category": c.get("category"),
                "setting": c.get("setting"), "start": _clock(start), "end": _clock(end),
                "duration_min": int(c["duration_min"]), "duration_estimated": bool(c.get("duration_estimated")),
                "travel_min_from_previous": int(travel), "cost": round(c["price_local"], 2),
                "score": round(float(c["score"]), 4), "why": c.get("why", ""),
            })
            used.add(c["item_id"])
            spent += c["price_local"]
            elapsed += travel + c["duration_min"]
            last = c

        remaining_budget -= spent
        note = ""
        if not stops:
            note = ("Bad weather and no suitable indoor attraction fits the remaining budget and time."
                    if bad else "No remaining attraction fits the time and budget limits.")
        plans[day_idx] = {"day": day_idx + 1, "date": weather.get("date") or (date.isoformat() if date else None),
                          "weather": weather, "stops": stops, "day_cost": round(spent, 2),
                          "day_minutes": int(elapsed), "note": note}

    days = [plans[i] for i in sorted(plans)]
    total = round(sum(d["day_cost"] for d in days), 2)
    warnings = []
    if not any(day.get("weather", {}).get("weather_known") for day in days):
        warnings.append("Weather data was not available: this plan is NOT weather-checked.")
    if any(s["duration_estimated"] for d in days for s in d["stops"]):
        warnings.append("Some visit durations are estimates (marked 'est.'), not measured values.")
    warnings.append("Opening hours are not part of the datasets, so closing days and times are not checked.")
    return {"days": days, "total_cost": total, "activity_budget": round(float(activity_budget), 2),
            "unspent": round(activity_budget - total, 2), "warnings": warnings}
