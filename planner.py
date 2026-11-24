"""
Budget allocation + itinerary construction + weather adaptation.
Pure logic — no API calls.
"""

import math

import numpy as np

from models import PERIODS, TRAVEL_STYLES
from scoring import score_activity, day_is_bad

FOOD_PCT = 0.25
TRANSPORT_PCT = 0.10

# Tiny allowance so float rounding never wrongly rejects an exact-fit cost.
EPSILON = 1e-9


# ---------- TRAVEL STYLE ----------

def periods_for_style(travel_style):
    """Return the list of periods that get an activity for this travel style."""
    if travel_style not in TRAVEL_STYLES:
        raise ValueError(
            f"Unknown travel style '{travel_style}'. Choose from: {', '.join(TRAVEL_STYLES)}"
        )
    return list(TRAVEL_STYLES[travel_style])


# ---------- BUDGET ----------

def allocate_budget(total_budget_pkr, days, travel_style="balanced"):
    """
    Split the user's total budget into:
      - food reserve (FOOD_PCT)
      - transport reserve (TRANSPORT_PCT)
      - activity budget (whatever is left)
    The activity budget is computed as "total minus the other two", so the three
    parts always add up to the total and can never exceed it.

    slot_count is the number of activities the travel style will plan
    (days x activities per day); slot_budget is the average per slot.
    """
    if not math.isfinite(total_budget_pkr) or total_budget_pkr <= 0:
        raise ValueError("Total budget must be a positive number.")
    if days < 1:
        raise ValueError("Number of days must be at least 1.")

    # NumPy is used here for the percentage split of the budget.
    splits = np.array([FOOD_PCT, TRANSPORT_PCT])
    food, transport = (float(x) for x in np.round(splits * total_budget_pkr, 2))
    activity_budget = round(total_budget_pkr - food - transport, 2)

    slot_count = days * len(periods_for_style(travel_style))
    slot_budget = round(activity_budget / slot_count, 2)

    return {
        "total_budget_pkr": total_budget_pkr,
        "food_reserve_pkr": food,
        "transport_reserve_pkr": transport,
        "activity_budget_pkr": activity_budget,
        "slot_count": slot_count,
        "slot_budget_pkr": slot_budget,
    }


def total_activity_cost(itinerary):
    """Estimated cost of every activity in an itinerary."""
    return round(sum(slot["activity"]["cost_pkr"] for slot in itinerary), 2)


# ---------- ITINERARY ----------

def _day_order(weather_days):
    """Plan bad-weather days first (they have fewer suitable activities), then the rest."""
    return sorted(range(len(weather_days)),
                  key=lambda i: (not day_is_bad(weather_days[i]), i))


def _why_slot_is_empty(unused, bad_weather):
    """Short human-readable reason for a slot that could not be filled."""
    if not unused:
        return "every activity for this city is already used"
    allowed = [a for a in unused if not (bad_weather and a["type"] == "outdoor")]
    if not allowed:
        return "bad weather and no unused indoor activities are left"
    return "no unused activity fits the remaining budget"


def build_itinerary(activities, weather_days, user_interests, activity_budget_pkr,
                    travel_style="balanced"):
    """
    Build an itinerary and return (itinerary, warnings).

    - Travel style decides how many slots each day gets (see TRAVEL_STYLES).
    - The total cost of the itinerary never exceeds activity_budget_pkr.
      Each slot may spend at most (remaining budget / remaining slots), so
      money left over from a cheap slot carries over to later slots.
    - Outdoor activities are never planned on a bad-weather day.
    - An activity is never used twice.
    - If a slot cannot be filled it is left as free time and a warning
      explains why. Nothing is silently dropped.
    """
    periods = periods_for_style(travel_style)
    itinerary = []
    warnings = []
    if not weather_days:
        return itinerary, warnings

    unused = list(activities)
    remaining_budget = round(activity_budget_pkr, 2)
    slots_left = len(weather_days) * len(periods)

    for day_index in _day_order(weather_days):
        weather_day = weather_days[day_index]
        bad = day_is_bad(weather_day)

        for period in periods:
            slot_budget = remaining_budget / slots_left
            slots_left -= 1

            candidates = [
                a for a in unused
                if a["cost_pkr"] <= slot_budget + EPSILON
                and not (bad and a["type"] == "outdoor")
            ]
            if not candidates:
                reason = _why_slot_is_empty(unused, bad)
                warnings.append(f"Day {day_index + 1} {period}: left as free time - {reason}.")
                continue

            # Highest score first; ties go to the more expensive option (uses budget better).
            scored = [
                (score_activity(a, user_interests, weather_day, slot_budget), a)
                for a in candidates
            ]
            scored.sort(key=lambda pair: (pair[0], pair[1]["cost_pkr"]), reverse=True)
            best_score, best = scored[0]

            unused.remove(best)
            remaining_budget = round(remaining_budget - best["cost_pkr"], 2)
            itinerary.append({
                "day": day_index + 1,
                "period": period,
                "activity": best,
                "score": best_score,
            })

    itinerary.sort(key=lambda slot: (slot["day"], PERIODS.index(slot["period"])))
    return itinerary, warnings


# ---------- WEATHER ADAPTATION ----------

def _needs_replacing(slot, weather_days):
    """True if this slot is an outdoor activity on a day with bad weather."""
    day_index = slot["day"] - 1
    if not 0 <= day_index < len(weather_days):
        return False
    return day_is_bad(weather_days[day_index]) and slot["activity"]["type"] == "outdoor"


def adapt_to_weather(itinerary, weather_days, activities, user_interests, activity_budget_pkr):
    """
    Replace outdoor activities that fall on bad-weather days.

    For each such slot we look for an UNUSED indoor activity that
      - is not already anywhere in the itinerary (no repeats), and
      - keeps the whole itinerary within activity_budget_pkr.
    The best one (by score: interests + weather + budget) is swapped in.

    If no suitable indoor activity exists, the outdoor activity is REMOVED
    (the slot becomes free time) and the change log says why. We never keep an
    outdoor activity on a bad-weather day without telling the user.

    Returns (updated_itinerary, changes). Each change is a dict with:
      day, period, dropped, replacement (None if removed), action, reason.
    """
    used_names = {slot["activity"]["name"] for slot in itinerary}
    remaining = round(activity_budget_pkr - total_activity_cost(itinerary), 2)
    left_to_fix = sum(1 for slot in itinerary if _needs_replacing(slot, weather_days))

    updated = []
    changes = []

    for slot in itinerary:
        if not _needs_replacing(slot, weather_days):
            updated.append(slot)
            continue

        weather = weather_days[slot["day"] - 1]
        old = slot["activity"]

        # Hard limit: the new activity may cost at most the old cost + what is left.
        max_cost = old["cost_pkr"] + remaining
        pool = [
            a for a in activities
            if a["type"] == "indoor"
            and a["name"] not in used_names
            and a["cost_pkr"] <= max_cost + EPSILON
        ]
        # Fair share: do not let one swap eat the money the other swaps will need.
        fair_slot_budget = old["cost_pkr"] + remaining / left_to_fix
        left_to_fix -= 1

        change = {"day": slot["day"], "period": slot["period"], "dropped": old["name"]}
        used_names.discard(old["name"])

        if not pool:
            any_indoor_left = any(
                a["type"] == "indoor" and a["name"] not in used_names for a in activities
            )
            if any_indoor_left:
                reason = "bad weather; unused indoor activities cost more than the remaining budget allows"
            else:
                reason = "bad weather; no unused indoor activity is available"
            remaining = round(remaining + old["cost_pkr"], 2)
            change.update(replacement=None, action="removed",
                          reason=f"{reason} (slot is now free time)")
            changes.append(change)
            continue

        # Best score first; ties go to the cheaper option.
        scored = [
            (score_activity(a, user_interests, weather, fair_slot_budget), a) for a in pool
        ]
        scored.sort(key=lambda pair: (pair[0], -pair[1]["cost_pkr"]), reverse=True)
        best_score, best = scored[0]

        used_names.add(best["name"])
        remaining = round(remaining + old["cost_pkr"] - best["cost_pkr"], 2)
        updated.append({
            "day": slot["day"],
            "period": slot["period"],
            "activity": best,
            "score": best_score,
        })
        change.update(replacement=best["name"], action="replaced",
                      reason="bad weather (rain/extreme temp/fog)")
        changes.append(change)

    return updated, changes
