"""
Smart Trip Planner — command line entry point.
Run with:  python main.py
"""

import json
import os

from expenses import ExpenseTracker
from models import (
    BASE_CURRENCY,
    DEFAULT_TARGET_CURRENCY,
    DEFAULT_TRAVEL_STYLE,
    EXPENSE_CATEGORIES,
    MAX_DAYS,
    PERIODS,
    TRAVEL_STYLES,
)
from planner import (
    FOOD_PCT,
    TRANSPORT_PCT,
    adapt_to_weather,
    allocate_budget,
    build_itinerary,
    total_activity_cost,
)
from services import (
    ServiceError,
    UnsupportedCurrencyError,
    describe_weather,
    get_coordinates,
    get_exchange_rate,
    get_weather_days,
    unknown_weather_days,
)
from validation import (
    check_activity_data,
    validate_budget,
    validate_category,
    validate_currency,
    validate_day_number,
    validate_days,
    validate_destination,
    validate_interests,
    validate_positive_amount,
    validate_travel_style,
)

ACTIVITIES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "activities.json")


# ---------- DATA ----------

def load_all_activities(path=ACTIVITIES_FILE):
    """Load and check activities.json. Returns {city: [activity, ...]}."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"Activities file not found: {path}")
    except json.JSONDecodeError as error:
        raise ValueError(f"activities.json is not valid JSON: {error}")
    check_activity_data(data)
    return data


def load_activities(city, path=ACTIVITIES_FILE):
    """Activities for one city (city name is matched case-insensitively)."""
    data = load_all_activities(path)
    return data[validate_destination(city, list(data))]


# ---------- INPUT ----------

def ask(prompt, convert):
    """Keep asking until `convert(text)` accepts the answer (i.e. does not raise ValueError)."""
    while True:
        text = input(prompt)
        try:
            return convert(text)
        except ValueError as error:
            print(f"  Invalid input: {error}")


def ask_yes_no(prompt):
    return input(prompt).strip().lower().startswith("y")


def choose_currency():
    """
    Ask for the currency to convert the PKR budget into, and fetch the live rate.
    Returns (currency_code, fx). fx is None when the rate could not be fetched,
    in which case the app simply shows PKR only.
    """
    prompt = (f"Convert PKR to currency (e.g., USD, EUR, AED) [{DEFAULT_TARGET_CURRENCY}]: ")
    while True:
        code = ask(prompt, validate_currency)
        try:
            return code, get_exchange_rate(BASE_CURRENCY, code)
        except UnsupportedCurrencyError as error:
            print(f"  Invalid input: {error}")
        except ServiceError as error:
            print(f"  Currency conversion unavailable: {error}")
            return code, None


def prompt_inputs(all_activities):
    """Ask for every trip detail, re-asking until each answer is valid. Returns (prefs, fx)."""
    print("=" * 60)
    print("   AI-BASED SMART TRIP PLANNER")
    print("=" * 60)

    cities = list(all_activities)
    destination = ask(
        f"Destination city ({', '.join(cities)}): ",
        lambda text: validate_destination(text, cities),
    )
    days = ask(f"Number of days (1-{MAX_DAYS}): ", validate_days)
    budget_pkr = ask("Total budget in PKR: ", validate_budget)

    known_interests = sorted({tag for a in all_activities[destination] for tag in a["tags"]})
    print(f"  Interests available in {destination}: {', '.join(known_interests)}")
    interests, unknown = ask(
        "Your interests (comma-separated, blank for none): ",
        lambda text: validate_interests(text, known_interests),
    )
    if unknown:
        print(f"  Ignoring unrecognised interests: {', '.join(unknown)}")

    travel_style = ask(
        f"Travel style ({'/'.join(TRAVEL_STYLES)}) [{DEFAULT_TRAVEL_STYLE}]: ",
        validate_travel_style,
    )
    target_currency, fx = choose_currency()

    prefs = {
        "destination": destination,
        "days": days,
        "budget_pkr": budget_pkr,
        "interests": interests,
        "travel_style": travel_style,
        "target_currency": target_currency,
    }
    return prefs, fx


def get_trip_weather(destination, days):
    """
    Fetch location + weather. Returns (location, weather_days), or None if the user
    chose to stop after a weather-service failure. If the user chooses to continue
    without weather, the days are marked as unknown (never invented).
    """
    print("\nFetching location and weather...")
    try:
        location = get_coordinates(destination)
        weather_days = get_weather_days(location["latitude"], location["longitude"], days)
    except (ServiceError, ValueError) as error:
        print(f"\n  Could not get weather data: {error}")
        if not ask_yes_no("  Continue WITHOUT weather data? The plan will not be weather-checked. (y/N): "):
            return None
        return {"name": destination, "country": ""}, unknown_weather_days(days)

    if len(weather_days) < days:
        print(f"  Note: the forecast only covers {len(weather_days)} of your {days} days. "
              f"Planning those {len(weather_days)} days only.")
    return location, weather_days


# ---------- OUTPUT HELPERS ----------

def money(amount_pkr, fx):
    """Format a PKR amount, with the converted amount in brackets when we have a live rate."""
    text = f"{amount_pkr:,.2f} {BASE_CURRENCY}"
    if fx and fx["target"] != BASE_CURRENCY:
        text += f" (~{amount_pkr * fx['rate']:,.2f} {fx['target']})"
    return text


def print_currency_note(prefs, fx):
    if fx is None:
        print(f"\n  Currency conversion is unavailable: all amounts are shown in {BASE_CURRENCY} only.")
        return
    if fx["target"] == BASE_CURRENCY:
        return
    print(f"\n  Exchange rate: 1 {BASE_CURRENCY} = {fx['rate']:.6g} {fx['target']} "
          f"(source: open.er-api.com, updated {fx['updated']})")
    print("  Rates are indicative only: check a bank or exchange for the real rate.")
    if fx["warning"]:
        print(f"  WARNING: {fx['warning']}")


def describe_day(w):
    if not w.get("weather_known", True):
        return "weather data unavailable (not weather-checked)"
    flag = "  (bad weather -> indoor preferred)" if w["is_bad_weather"] else ""
    return (f"{describe_weather(w['weather_code'])}, "
            f"{w['temp_min']:.0f}-{w['temp_max']:.0f}°C, rain {w['rain_mm']}mm{flag}")


def print_header(location, prefs, fx):
    place = location["name"] + (f", {location['country']}" if location["country"] else "")
    style_slots = len(TRAVEL_STYLES[prefs["travel_style"]])
    print("\n" + "=" * 60)
    print(f"  TRIP PLAN: {place}")
    print("=" * 60)
    print(f"  Days:        {prefs['days']}")
    print(f"  Budget:      {money(prefs['budget_pkr'], fx)}")
    print(f"  Interests:   {', '.join(prefs['interests']) or '(none)'}")
    print(f"  Style:       {prefs['travel_style']} ({style_slots} activit"
          f"{'y' if style_slots == 1 else 'ies'} per day, the rest is free time)")
    print_currency_note(prefs, fx)


def print_budget_summary(budget, fx):
    print("\n--- BUDGET ALLOCATION (estimates) ---")
    print(f"  Total budget:                {money(budget['total_budget_pkr'], fx)}")
    print(f"  Food reserve ({FOOD_PCT:.0%}):        {money(budget['food_reserve_pkr'], fx)}")
    print(f"  Transport reserve ({TRANSPORT_PCT:.0%}):   {money(budget['transport_reserve_pkr'], fx)}")
    print(f"  Activity budget:             {money(budget['activity_budget_pkr'], fx)}")
    print(f"  Average per activity slot:   {money(budget['slot_budget_pkr'], fx)} "
          f"({budget['slot_count']} slots)")


def print_itinerary(itinerary, weather_days):
    print("\n--- ITINERARY ---")
    slots = {(s["day"], s["period"]): s for s in itinerary}
    for day_number, w in enumerate(weather_days, start=1):
        print(f"\n  Day {day_number} — {w['date'] or 'date unknown'}  {describe_day(w)}")
        for period in PERIODS:
            slot = slots.get((day_number, period))
            if slot is None:
                print(f"    {period:<10} (free time)")
                continue
            a = slot["activity"]
            print(f"    {period:<10} {a['name']:<35} [{a['type']:<7}] {a['cost_pkr']:>6} PKR  "
                  f"score={slot['score']}")


def print_warnings(warnings):
    if warnings:
        print("\n  NOTES:")
        for message in warnings:
            print(f"   - {message}")


def print_estimate_summary(itinerary, budget, fx):
    """Estimated (planned) costs only. Actual spending is tracked separately."""
    activities_cost = total_activity_cost(itinerary)
    planned_total = round(activities_cost + budget["food_reserve_pkr"]
                          + budget["transport_reserve_pkr"], 2)
    unallocated = round(budget["total_budget_pkr"] - planned_total, 2)
    print("\n--- ESTIMATED COSTS (plan, not actual spending) ---")
    print(f"  Activities in itinerary:     {money(activities_cost, fx)}")
    print(f"  Food reserve:                {money(budget['food_reserve_pkr'], fx)}")
    print(f"  Transport reserve:           {money(budget['transport_reserve_pkr'], fx)}")
    print(f"  Total planned:               {money(planned_total, fx)}")
    print(f"  Unallocated buffer:          {money(unallocated, fx)}")


# ---------- WEATHER ADAPTATION ----------

def offer_adaptation(itinerary, weather_days, activities, prefs, budget, fx):
    """
    Optional what-if: pretend the forecast for one day turned bad.
    Returns (itinerary, weather_days): the adapted ones if the user keeps the new plan,
    otherwise the originals.
    """
    if not ask_yes_no("\nSimulate a weather change to see adaptive replanning? (y/N): "):
        return itinerary, weather_days

    count = len(weather_days)
    day_num = ask(f"Which day should turn bad? (1-{count}): ",
                  lambda text: validate_day_number(text, count))

    # SIMULATION: copy the forecast and mark that one day as rainy. Real data is not modified.
    new_forecast = [dict(d) for d in weather_days]
    day = new_forecast[day_num - 1]
    day.update(is_bad_weather=True, weather_code=63, weather_known=True,
               rain_mm=max(day["rain_mm"] or 0.0, 5.0))

    updated, changes = adapt_to_weather(
        itinerary, new_forecast, activities, prefs["interests"], budget["activity_budget_pkr"]
    )

    print(f"\n--- ADAPTATION FOR DAY {day_num} (SIMULATED rain, not a real forecast) ---")
    if not changes:
        print("  No changes needed — no outdoor activities were planned that day.")
        return itinerary, weather_days
    for c in changes:
        target = c["replacement"] or "[removed -> free time]"
        print(f"  {c['period']:<10} {c['dropped']}  ->  {target}")
        print(f"             reason: {c['reason']}")

    print(f"\n--- ADAPTED ITINERARY (Day {day_num} only) ---")
    kept = [s for s in updated if s["day"] == day_num]
    for period in PERIODS:
        slot = next((s for s in kept if s["period"] == period), None)
        if slot is None:
            print(f"  {period:<10} (free time)")
        else:
            a = slot["activity"]
            print(f"  {period:<10} {a['name']:<35} [{a['type']:<7}] {a['cost_pkr']:>6} PKR")

    new_total = total_activity_cost(updated)
    print(f"\n  New estimated activity cost: {money(new_total, fx)}")
    print(f"  Activity budget:             {money(budget['activity_budget_pkr'], fx)}")

    if ask_yes_no("\nKeep this adapted plan? (y/N): "):
        return updated, new_forecast
    return itinerary, weather_days


# ---------- EXPENSE TRACKING (ACTUAL SPENDING) ----------

def print_expense_report(tracker, fx):
    print("\n--- ACTUAL EXPENSES ---")
    if not tracker.expenses:
        print("  No expenses entered yet.")
    for number, e in enumerate(tracker.expenses, start=1):
        print(f"  {number:>2}. {e['category']:<14} {e['description'][:30]:<30} {e['amount_pkr']:>12,.2f} PKR")

    print(f"\n  {'Category':<15}{'Planned (est.)':>18}{'Actual':>16}   (PKR)")
    spent = tracker.spent_by_category()
    for category in EXPENSE_CATEGORIES:
        planned = tracker.planned_by_category.get(category)
        planned_text = f"{planned:,.2f}" if planned is not None else "-"
        print(f"  {category:<15}{planned_text:>18}{spent[category]:>16,.2f}")

    print(f"\n  Total budget:     {money(tracker.total_budget_pkr, fx)}")
    print(f"  Total spent:      {money(tracker.total_spent(), fx)}")
    print(f"  Remaining budget: {money(tracker.remaining_budget(), fx)}")
    if tracker.is_over_budget():
        print(f"  !! OVER BUDGET by {money(tracker.over_budget_by(), fx)}")
    else:
        print("  Status: within budget")


def add_expense_flow(tracker, fx):
    print("\n  Categories:")
    for number, category in enumerate(EXPENSE_CATEGORIES, start=1):
        print(f"    {number}) {category}")
    category = ask("  Category (name or number): ", validate_category)
    amount = ask("  Amount spent in PKR: ",
                 lambda text: validate_positive_amount(text, "Expense amount"))
    description = input("  Short description (optional): ").strip()
    tracker.add_expense(category, amount, description)

    if tracker.is_over_budget():
        print(f"  Added. !! You are now OVER BUDGET by {money(tracker.over_budget_by(), fx)}.")
    else:
        print(f"  Added. Remaining budget: {money(tracker.remaining_budget(), fx)}")


def expense_menu(tracker, fx):
    print("\n--- EXPENSE TRACKER (enter what you actually spend) ---")
    while True:
        print("\n  1) Add an actual expense")
        print("  2) View expenses and budget status")
        print("  3) Finish")
        choice = input("  Choose 1-3 [3]: ").strip() or "3"
        if choice == "1":
            add_expense_flow(tracker, fx)
        elif choice == "2":
            print_expense_report(tracker, fx)
        elif choice == "3":
            if tracker.expenses:
                print_expense_report(tracker, fx)
            return
        else:
            print("  Please choose 1, 2 or 3.")


# ---------- MAIN ----------

def run():
    all_activities = load_all_activities()
    prefs, fx = prompt_inputs(all_activities)
    activities = all_activities[prefs["destination"]]

    result = get_trip_weather(prefs["destination"], prefs["days"])
    if result is None:
        print("\nStopped. Please try again later.\n")
        return
    location, weather_days = result
    prefs["days"] = len(weather_days)  # the forecast may cover fewer days than requested

    budget = allocate_budget(prefs["budget_pkr"], prefs["days"], prefs["travel_style"])
    itinerary, warnings = build_itinerary(
        activities, weather_days, prefs["interests"],
        budget["activity_budget_pkr"], prefs["travel_style"],
    )

    print_header(location, prefs, fx)
    print_budget_summary(budget, fx)
    print_itinerary(itinerary, weather_days)
    print_warnings(warnings)
    print_estimate_summary(itinerary, budget, fx)

    itinerary, weather_days = offer_adaptation(itinerary, weather_days, activities, prefs, budget, fx)

    # Estimates stay separate from the actual expenses the user will enter.
    tracker = ExpenseTracker(prefs["budget_pkr"], {
        "activities": total_activity_cost(itinerary),
        "food": budget["food_reserve_pkr"],
        "transportation": budget["transport_reserve_pkr"],
    })
    expense_menu(tracker, fx)

    print("\n" + "=" * 60)
    print("  Plan generated. Costs are estimates: verify before booking.")
    print("=" * 60 + "\n")


def main():
    try:
        run()
    except (KeyboardInterrupt, EOFError):
        print("\n\nCancelled. Goodbye.\n")
    except ValueError as error:
        print(f"\nInput error: {error}\n")
    except ServiceError as error:
        print(f"\nService error: {error}\n")
    except Exception as error:  # last resort: never show a raw traceback to the user
        print(f"\nUnexpected error: {error}\n")


if __name__ == "__main__":
    main()
