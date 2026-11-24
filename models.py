"""
Data structures and shared constants used throughout the Smart Trip Planner.
No logic here — only definitions and documentation.
"""

# ---------- SHARED CONSTANTS ----------

# Time periods in a day, in order.
PERIODS = ["morning", "afternoon", "evening"]

# Travel style -> which periods of the day get an activity.
# Periods that are not listed are left as free time.
#   relaxed  = 1 activity/day  (lots of free time)
#   balanced = 2 activities/day
#   packed   = 3 activities/day
TRAVEL_STYLES = {
    "relaxed": ["afternoon"],
    "balanced": ["morning", "afternoon"],
    "packed": ["morning", "afternoon", "evening"],
}
DEFAULT_TRAVEL_STYLE = "balanced"

# Open-Meteo can forecast at most 16 days ahead, so a trip cannot be longer.
MAX_DAYS = 16

# Sanity limit for any money amount typed by the user (in PKR).
MAX_AMOUNT_PKR = 1_000_000_000

# Categories for actual expenses entered by the user.
EXPENSE_CATEGORIES = [
    "food",
    "transportation",
    "activities",
    "accommodation",
    "shopping",
    "other",
]

# The currency the user's budget is always entered in.
BASE_CURRENCY = "PKR"
DEFAULT_TARGET_CURRENCY = "USD"


# ---------- USER PREFERENCES ----------
# Example:
# {
#     "destination": "Lahore",
#     "days": 2,
#     "budget_pkr": 20000,
#     "interests": ["history", "food"],
#     "travel_style": "relaxed",
#     "target_currency": "USD"
# }
USER_PREF_KEYS = [
    "destination", "days", "budget_pkr", "interests", "travel_style", "target_currency",
]


# ---------- ACTIVITY (from activities.json) ----------
# Example:
# {
#     "name": "Badshahi Mosque",
#     "type": "outdoor",           # "indoor" or "outdoor"
#     "cost_pkr": 0,
#     "tags": ["history", "architecture", "culture"]
# }
ACTIVITY_KEYS = ["name", "type", "cost_pkr", "tags"]


# ---------- WEATHER (from Open-Meteo) ----------
# Per-day dict we produce from the raw API response:
# {
#     "date": "2026-11-09",
#     "temp_max": 32.6,
#     "temp_min": 22.9,
#     "rain_mm": 0.0,
#     "weather_code": 45,
#     "is_bad_weather": False,      # computed — True if rain or extreme temp or fog
#     "weather_known": True         # False if the API gave no data for this day
# }
# When weather_known is False the numeric fields are None and the day is
# NOT treated as bad weather (we never invent weather data).
WEATHER_DAY_KEYS = [
    "date", "temp_max", "temp_min", "rain_mm", "weather_code",
    "is_bad_weather", "weather_known",
]


# ---------- ITINERARY SLOT ----------
# One slot = one activity placed in one time period of one day.
# Periods without a slot are free time.
# {
#     "day": 1,
#     "period": "morning",          # "morning" | "afternoon" | "evening"
#     "activity": { ...activity dict... },
#     "score": 7.5                  # final score from ranking algorithm
# }
ITINERARY_SLOT_KEYS = ["day", "period", "activity", "score"]


# ---------- WEATHER CODE MAP (WMO codes → human label) ----------
WEATHER_CODE_MAP = {
    0: "Clear sky",
    1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}
