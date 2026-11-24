"""
Scoring functions for the Smart Trip Planner.
Pure logic — no API calls, no file I/O.
"""

BAD_WEATHER_CODES = {45, 48, 51, 53, 55, 61, 63, 65, 71, 73, 75, 80, 81, 82, 95, 96, 99}


# ---------- WEATHER HELPERS ----------

def is_bad_weather(weather_day):
    """
    Decide whether a day's weather is 'bad' for outdoor activities.
    Rules:
      - Any meaningful rain (>= 1.0 mm)  -> bad
      - Weather code indicating fog / drizzle / rain / thunder -> bad
      - Extreme heat (max >= 40 C) or extreme cold (max <= 5 C) -> bad
    Missing values (None) are ignored: we never guess weather we don't know.
    """
    code = weather_day.get("weather_code")
    rain = weather_day.get("rain_mm")
    temp_max = weather_day.get("temp_max")

    if rain is not None and rain >= 1.0:
        return True
    if code in BAD_WEATHER_CODES:
        return True
    if temp_max is not None and (temp_max >= 40 or temp_max <= 5):
        return True
    return False


def day_is_bad(weather_day):
    """Use the day's 'is_bad_weather' flag if it has one, otherwise work it out."""
    if "is_bad_weather" in weather_day:
        return bool(weather_day["is_bad_weather"])
    return is_bad_weather(weather_day)


# ---------- SUB-SCORES (each returns 0-10) ----------

def interest_score(activity, user_interests):
    """High score if any user interest matches an activity tag, else 3 (not zero, to keep small value)."""
    activity_tags = set(activity["tags"])
    user_interests = set(user_interests)
    matches = activity_tags & user_interests
    if not matches:
        return 3.0
    # Cap at 10 even if activity has multiple matching tags
    return min(10.0, 7.0 + 3.0 * len(matches) / max(1, len(user_interests)))


def weather_score(activity, weather_day):
    """
    10 if activity type suits the weather, low otherwise.
    - Bad weather + indoor -> 10
    - Bad weather + outdoor -> 2
    - Good weather + outdoor -> 10
    - Good weather + indoor -> 7  (indoor still fine but less optimal)
    """
    bad = day_is_bad(weather_day)
    act_type = activity["type"]

    if bad and act_type == "indoor":
        return 10.0
    if bad and act_type == "outdoor":
        return 2.0
    if not bad and act_type == "outdoor":
        return 10.0
    return 7.0  # not bad, indoor


def budget_score(activity, slot_budget_pkr):
    """
    10 if cost <= slot budget (this includes free activities, even when the slot budget is 0).
    Scales down as cost exceeds the slot budget; hard floor 0.
    """
    cost = activity["cost_pkr"]
    if cost <= slot_budget_pkr:
        return 10.0
    if slot_budget_pkr <= 0:
        return 0.0
    ratio = cost / slot_budget_pkr
    # Penalty: for each 10% over budget, lose 1 point
    return max(0.0, 10.0 - (ratio - 1.0) * 10.0)


# ---------- FINAL SCORE ----------

def score_activity(activity, user_interests, weather_day, slot_budget_pkr):
    """Combined weighted score (0-10)."""
    i = interest_score(activity, user_interests)
    w = weather_score(activity, weather_day)
    b = budget_score(activity, slot_budget_pkr)
    return round(i * 0.5 + w * 0.3 + b * 0.2, 2)
