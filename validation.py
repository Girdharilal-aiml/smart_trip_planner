"""
Input validation for the Smart Trip Planner.
Every function takes the raw text typed by the user and either returns a clean
value or raises ValueError with a message that is safe to show to the user.
Pure logic — no input(), no print(), no API calls.
"""

import datetime
import math
import re

from models import (
    ACTIVITY_KEYS,
    DEFAULT_TARGET_CURRENCY,
    DEFAULT_TRAVEL_STYLE,
    EXPENSE_CATEGORIES,
    MAX_AMOUNT_PKR,
    MAX_DAYS,
    TRAVEL_STYLES,
)


def validate_destination(raw, available_cities):
    """Case-insensitive match against the cities in our activities database."""
    name = (raw or "").strip()
    if not name:
        raise ValueError("Destination cannot be empty.")
    for city in available_cities:
        if city.lower() == name.lower():
            return city
    raise ValueError(
        f"'{name}' is not in our activities database. "
        f"Available cities: {', '.join(available_cities)}."
    )


def validate_days(raw):
    """Whole number between 1 and MAX_DAYS."""
    text = str(raw).strip()
    try:
        days = int(text)
    except ValueError:
        raise ValueError("Number of days must be a whole number, for example 3.")
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"Number of days must be between 1 and {MAX_DAYS}.")
    return days


def validate_positive_amount(raw, label="Amount"):
    """A money amount in PKR: a finite number greater than zero. Commas are allowed."""
    text = str(raw).strip().replace(",", "")
    if not text:
        raise ValueError(f"{label} cannot be empty.")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{label} must be a number, for example 25000.")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a real number.")
    if value <= 0:
        raise ValueError(f"{label} must be greater than zero.")
    if value > MAX_AMOUNT_PKR:
        raise ValueError(f"{label} is unrealistically large (maximum {MAX_AMOUNT_PKR:,} PKR).")
    return round(value, 2)


def validate_budget(raw):
    return validate_positive_amount(raw, "Budget")


def validate_interests(raw, known_interests):
    """
    Returns (valid_interests, unknown_interests).
    - Blank input is allowed: it means "no particular interests".
    - Interests are lowercased and duplicates removed.
    - Interests that match no activity tag are reported back as unknown.
    - If the user typed something but NOTHING was recognised, raise ValueError.
    """
    typed = []
    for item in (raw or "").split(","):
        item = item.strip().lower()
        if item and item not in typed:
            typed.append(item)

    valid = [i for i in typed if i in known_interests]
    unknown = [i for i in typed if i not in known_interests]
    if typed and not valid:
        raise ValueError(
            f"None of those interests were recognised. Choose from: {', '.join(known_interests)}."
        )
    return valid, unknown


MAX_DAYS_AHEAD = 730  # travel dates more than two years away are almost certainly typos


def validate_start_date(raw, today=None):
    """
    Optional trip start date as YYYY-MM-DD. Blank means "no date given" and returns None.
    The date cannot be in the past or more than two years ahead.
    """
    text = (str(raw) if raw is not None else "").strip()
    if not text:
        return None
    today = today or datetime.date.today()
    try:
        date = datetime.date.fromisoformat(text)
    except ValueError:
        raise ValueError("Start date must look like 2026-12-31.")
    if date < today:
        raise ValueError("Start date cannot be in the past.")
    if (date - today).days > MAX_DAYS_AHEAD:
        raise ValueError("Start date is too far in the future (maximum two years ahead).")
    return date


def validate_travel_style(raw):
    """One of the known travel styles. Blank means the default."""
    style = (raw or "").strip().lower() or DEFAULT_TRAVEL_STYLE
    if style not in TRAVEL_STYLES:
        raise ValueError(f"Travel style must be one of: {', '.join(TRAVEL_STYLES)}.")
    return style


def validate_currency(raw):
    """A 3-letter currency code such as USD. Blank means the default."""
    code = (raw or "").strip().upper() or DEFAULT_TARGET_CURRENCY
    if not re.fullmatch(r"[A-Z]{3}", code):
        raise ValueError("Currency must be a 3-letter code such as USD, EUR or AED.")
    return code


def validate_category(raw):
    """Expense category, given either as a name or as its number in EXPENSE_CATEGORIES."""
    text = (raw or "").strip().lower()
    if text.isdigit() and 1 <= int(text) <= len(EXPENSE_CATEGORIES):
        return EXPENSE_CATEGORIES[int(text) - 1]
    if text == "transport":  # common shorthand
        text = "transportation"
    if text in EXPENSE_CATEGORIES:
        return text
    raise ValueError(f"Category must be one of: {', '.join(EXPENSE_CATEGORIES)} (or its number).")


def validate_day_number(raw, number_of_days):
    """A day number between 1 and number_of_days."""
    try:
        day = int(str(raw).strip())
    except ValueError:
        raise ValueError("Day must be a whole number.")
    if not 1 <= day <= number_of_days:
        raise ValueError(f"Day must be between 1 and {number_of_days}.")
    return day


def check_activity_data(data):
    """
    Check the structure of the loaded activities.json so a typo in the dataset
    gives a clear message instead of a crash later.
    Expected: {city: [{"name", "type", "cost_pkr", "tags"}, ...], ...}
    """
    if not isinstance(data, dict) or not data:
        raise ValueError("activities.json must contain a non-empty object of cities.")
    for city, activities in data.items():
        if not isinstance(activities, list) or not activities:
            raise ValueError(f"activities.json: '{city}' must have a non-empty list of activities.")
        for position, activity in enumerate(activities, start=1):
            where = f"activities.json: {city} activity #{position}"
            if not isinstance(activity, dict):
                raise ValueError(f"{where} must be an object.")
            missing = [key for key in ACTIVITY_KEYS if key not in activity]
            if missing:
                raise ValueError(f"{where} is missing: {', '.join(missing)}.")
            if activity["type"] not in ("indoor", "outdoor"):
                raise ValueError(f"{where} has type '{activity['type']}' (must be indoor or outdoor).")
            cost = activity["cost_pkr"]
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost < 0:
                raise ValueError(f"{where} has an invalid cost_pkr (must be a number >= 0).")
            if not isinstance(activity["tags"], list):
                raise ValueError(f"{where} has tags that are not a list.")

