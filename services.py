"""
External services: weather (Open-Meteo) and currency (open.er-api.com).
All network calls live here — nothing else in the project touches requests.

Every function either returns real data from the API or raises ServiceError
with a message that is safe to show to the user. We never invent or guess data.
"""

import datetime
import math
import re
import time

import requests

from models import WEATHER_CODE_MAP
from scoring import is_bad_weather

# ---------- SETTINGS ----------
TIMEOUT_SECONDS = 10        # per request
MAX_ATTEMPTS = 3            # 1 try + 2 retries for temporary problems
RETRY_DELAY_SECONDS = 1     # wait grows with each attempt (1s, 2s, ...)
MAX_RETRY_AFTER_SECONDS = 10  # never wait longer than this for a rate limit
STALE_RATE_HOURS = 48       # exchange rates are updated about once a day


class ServiceError(Exception):
    """An external service failed. The message is meant for the user."""


class UnsupportedCurrencyError(ServiceError):
    """The exchange-rate service does not know the requested currency."""


# ---------- SHARED REQUEST HELPER ----------

def _retry_after_seconds(response):
    """Read the Retry-After header of a 429 response (seconds), capped and with a safe default."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        seconds = RETRY_DELAY_SECONDS * 2
    return max(0.0, min(seconds, MAX_RETRY_AFTER_SECONDS))


def _get_json(url, params, service_name):
    """
    GET a URL and return the decoded JSON.
    Temporary problems (timeout, connection error, HTTP 429, HTTP 5xx) are
    retried a few times. Anything else fails immediately.
    """
    problem = "unknown problem"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = RETRY_DELAY_SECONDS * attempt
        try:
            response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
        except requests.exceptions.Timeout:
            problem = "it took too long to respond"
        except requests.exceptions.ConnectionError:
            problem = "could not connect (check your internet connection)"
        except requests.exceptions.RequestException as error:
            raise ServiceError(f"The {service_name} request failed: {error}")
        else:
            status = response.status_code
            if status == 429:
                problem = "too many requests (rate limit reached)"
                wait = _retry_after_seconds(response)
            elif status >= 500:
                problem = f"the service had a server error (HTTP {status})"
            elif status >= 400:
                raise ServiceError(f"The {service_name} rejected the request (HTTP {status}).")
            else:
                try:
                    return response.json()
                except ValueError:
                    raise ServiceError(f"The {service_name} returned data we could not read.")

        if attempt < MAX_ATTEMPTS:
            time.sleep(wait)

    raise ServiceError(f"The {service_name} is unavailable: {problem}. Please try again later.")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------- GEOCODING + WEATHER ----------

def get_coordinates(city_name):
    """Look up a city. Returns {"name", "country", "latitude", "longitude"}."""
    if not city_name or not city_name.strip():
        raise ValueError("City name cannot be empty.")

    data = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": city_name.strip(), "count": 1, "language": "en", "format": "json"},
        "location service",
    )
    results = data.get("results") if isinstance(data, dict) else None
    if not results:
        raise ValueError(f"City not found: {city_name}")

    r = results[0]
    if not isinstance(r, dict) or not _is_number(r.get("latitude")) or not _is_number(r.get("longitude")):
        raise ServiceError("The location service returned incomplete data for this city.")
    return {
        "name": r.get("name", city_name.strip()),
        "country": r.get("country", ""),
        "latitude": r["latitude"],
        "longitude": r["longitude"],
    }


def unknown_weather_days(days, start_date=None):
    """
    Placeholder days for when the weather service is unavailable.
    All values are None and is_bad_weather is False: the plan is NOT weather-checked.
    If start_date (a datetime.date) is given, each placeholder still carries its calendar date.
    """
    return [
        {"date": (start_date + datetime.timedelta(days=n)).isoformat() if start_date else None,
         "temp_max": None, "temp_min": None, "rain_mm": None,
         "weather_code": None, "is_bad_weather": False, "weather_known": False}
        for n in range(days)
    ]


def get_weather_days(latitude, longitude, days, start_date=None):
    """
    Return a list of normalized weather day dicts.
    With start_date (a datetime.date inside the 16-day forecast window) the forecast covers the
    trip dates; without it, it covers the next `days` days from today (original behaviour).
    The list can be SHORTER than `days` if the API returns fewer days; callers must check.
    Individual missing values become None and that day gets weather_known=False.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode",
        "timezone": "auto",
    }
    if start_date is None:
        params["forecast_days"] = days
    else:
        params["start_date"] = start_date.isoformat()
        params["end_date"] = (start_date + datetime.timedelta(days=days - 1)).isoformat()
    data = _get_json("https://api.open-meteo.com/v1/forecast", params, "weather service")

    daily = data.get("daily") if isinstance(data, dict) else None
    if not isinstance(daily, dict):
        raise ServiceError("The weather service returned no forecast data.")

    # Newer API versions may call the code field "weather_code".
    codes = daily.get("weathercode", daily.get("weather_code"))
    columns = [daily.get("time"), daily.get("temperature_2m_max"),
               daily.get("temperature_2m_min"), daily.get("precipitation_sum"), codes]
    if not all(isinstance(c, list) for c in columns):
        raise ServiceError("The weather service returned an incomplete forecast.")
    if len({len(c) for c in columns}) != 1 or len(columns[0]) == 0:
        raise ServiceError("The weather service returned a forecast with mismatched or no days.")

    out = []
    for date, t_max, t_min, rain, code in zip(*columns):
        day = {
            "date": date,
            "temp_max": t_max if _is_number(t_max) else None,
            "temp_min": t_min if _is_number(t_min) else None,
            "rain_mm": rain if _is_number(rain) else None,
            "weather_code": code if isinstance(code, int) and not isinstance(code, bool) else None,
        }
        day["weather_known"] = all(day[k] is not None for k in ("temp_max", "temp_min", "rain_mm", "weather_code"))
        day["is_bad_weather"] = is_bad_weather(day)
        out.append(day)
    return out[:days]


def describe_weather(code):
    if code is None:
        return "Unknown"
    return WEATHER_CODE_MAP.get(code, f"Code {code}")


# ---------- CURRENCY ----------

def get_exchange_rate(base="PKR", target="USD"):
    """
    Return live exchange-rate info as a dict:
      {"base", "target", "rate", "updated", "warning"}
    `warning` is None, or a message when the rate may be outdated or its age is unknown.
    Raises UnsupportedCurrencyError for an unknown currency code and
    ServiceError for any other failure. No fallback or made-up rate is ever used.
    """
    base = (base or "").strip().upper()
    target = (target or "").strip().upper()
    for code in (base, target):
        if not re.fullmatch(r"[A-Z]{3}", code):
            raise ValueError(f"'{code}' is not a valid 3-letter currency code.")

    if base == target:
        return {"base": base, "target": target, "rate": 1.0, "updated": "n/a", "warning": None}

    data = _get_json(f"https://open.er-api.com/v6/latest/{base}", None, "exchange-rate service")

    if not isinstance(data, dict) or data.get("result") != "success":
        raise ServiceError("The exchange-rate service returned an error response.")
    rates = data.get("rates")
    if not isinstance(rates, dict):
        raise ServiceError("The exchange-rate service returned no rates.")
    if target not in rates:
        raise UnsupportedCurrencyError(f"'{target}' is not a supported currency code.")

    rate = rates[target]
    if not _is_number(rate) or rate <= 0:
        raise ServiceError(f"The exchange-rate service returned an invalid rate for {target}.")

    updated = data.get("time_last_update_utc") or "unknown"
    warning = None
    last_update = data.get("time_last_update_unix")
    if not _is_number(last_update):
        warning = "Could not verify how recent this exchange rate is."
    else:
        age_hours = (time.time() - last_update) / 3600
        if age_hours > STALE_RATE_HOURS:
            warning = f"This exchange rate is about {age_hours / 24:.0f} days old and may be outdated."

    return {"base": base, "target": target, "rate": rate, "updated": updated, "warning": warning}
