"""
Service layer: one place that connects the recommender to the ORIGINAL application modules
(services.py for weather and currency, validation.py, planner.allocate_budget, expenses.py).
The web app and the command line both call this class; neither contains planning logic.

External calls (weather, exchange rate, geocoding) are injected, so tests run without internet.
Failures of the weather service never stop planning: the plan is simply marked as not
weather-checked. A failed currency conversion DOES stop planning when it is needed for the budget,
because inventing an exchange rate would be wrong.
"""

import datetime
import math

import numpy as np
import pandas as pd

import services
import validation
from expenses import ExpenseTracker
from models import MAX_DAYS
from planner import allocate_budget
from recsys import catalog as catalog_mod, data_loader, paths
from recsys.collaborative import MatrixFactorizationModel, fit_numpy_mf
from recsys.content_based import load_or_fit
from recsys.hybrid import HybridParams, HybridRecommender
from recsys.itinerary import build_trip_itinerary

FORECAST_WINDOW_DAYS = 16   # Open-Meteo forecast horizon (matches models.MAX_DAYS)
RECOMMENDATIONS_SHOWN = 12
ITINERARY_POOL_SIZE = 80
MAX_USER_RATINGS = 30


class PlanningError(ValueError):
    """A problem with the request that is safe to show to the user."""


def _clean(value):
    """Make a value JSON-safe (NumPy types -> Python, NaN -> None)."""
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    return value


def _records(df):
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


class TripPlanningService:
    def __init__(self, catalog, ratings, hybrid, users=None, status=None, weather_fn=None, rate_fn=None,
                 geocode_fn=None, today_fn=None):
        self.catalog, self.ratings, self.hybrid = catalog, ratings, hybrid
        self.users = users
        self.status = status or {}
        self._weather = weather_fn or services.get_weather_days
        self._rate = rate_fn or services.get_exchange_rate
        self._geocode = geocode_fn or services.get_coordinates
        self._today = today_fn or datetime.date.today
        self._destinations = catalog_mod.list_destinations(catalog)
        self._by_city = {d["city"]: d for d in self._destinations}

    # ----- construction -----
    @classmethod
    def from_project(cls, **injected):
        """Load data and saved models from the project folder; fall back gracefully."""
        ratings = data_loader.load_ratings()
        catalog = catalog_mod.build_catalog(ratings=ratings)
        status = {}
        cf = None
        for path in (paths.RECOVERED_SVD_NPZ, paths.NUMPY_MF_NPZ):
            try:
                cf = MatrixFactorizationModel.load(path)
                status["collaborative"] = cf.kind
                break
            except (FileNotFoundError, ValueError):
                continue
        if cf is None:
            train, _ = data_loader.split_ratings(ratings)
            cf = fit_numpy_mf(train)
            status["collaborative"] = "numpy_mf (trained at start-up: no saved model found)"
        content, how = load_or_fit(catalog, paths.CONTENT_MODEL)
        status["content"] = f"tfidf ({how})"
        try:
            users = data_loader.load_users()
        except data_loader.DataError:
            users = None
        hybrid = HybridRecommender(catalog, ratings, cf, content, HybridParams.load(paths.HYBRID_PARAMS_JSON))
        return cls(catalog, ratings, hybrid, users, status, **injected)

    # ----- reference data for the interface -----
    def destinations(self):
        return self._destinations

    def sample_users(self):
        if self.users is None:
            return []
        known = set(self.hybrid.cf.user_ids) if self.hybrid.cf is not None else set(self.users["User_Id"])
        df = self.users[self.users["User_Id"].isin(known)].sort_values("User_Id")
        return [{"user_id": int(r.User_Id), "label": f"User {int(r.User_Id)} ({r.Location}, age {int(r.Age)})"}
                for r in df.itertuples()]

    def popular_places(self, city, n=8):
        """Most-rated places of a city (for the optional 'rate a few places' panel)."""
        try:
            city = validation.validate_destination(city, list(self._by_city))
        except ValueError as error:
            raise PlanningError(str(error)) from error
        counts = self.ratings["Place_Id"].value_counts()
        group = self.catalog[(self.catalog["city"] == city) & self.catalog["has_cf"]].copy()
        group["n"] = group["item_id"].map(counts).fillna(0)
        group = group.sort_values(["n", "item_id"], ascending=[False, True]).head(n)
        return [{"item_id": int(r.item_id), "name": r.name, "category": r.category} for r in group.itertuples()]

    # ----- request validation -----
    def _parse(self, payload, need_trip=True):
        if not isinstance(payload, dict):
            raise PlanningError("The request must be a JSON object.")
        try:
            city = validation.validate_destination(payload.get("city"), list(self._by_city))
            dest = self._by_city[city]
            interests_in = payload.get("interests") or []
            if isinstance(interests_in, str):
                interests_in = interests_in.split(",")
            if not isinstance(interests_in, list):
                raise ValueError("Interests must be a list.")
            valid, unknown = validation.validate_interests(
                ",".join(str(i) for i in interests_in), dest["interests"])
            only_interests = bool(payload.get("only_interests"))
            if only_interests and not valid:
                raise ValueError("Select at least one valid interest before enabling 'only selected interests'.")
            req = {"city": city, "dest": dest, "interests": valid, "unknown_interests": unknown,
                   "only_interests": only_interests}

            uid = payload.get("user_id")
            if uid in (None, ""):
                req["user_id"] = None
            else:
                try:
                    req["user_id"] = int(uid)
                except (TypeError, ValueError):
                    raise ValueError("User id must be a whole number.")

            ratings = {}
            raw_ratings = payload.get("user_ratings") or []
            if not isinstance(raw_ratings, list) or len(raw_ratings) > MAX_USER_RATINGS:
                raise ValueError(f"User ratings must be a list of at most {MAX_USER_RATINGS} entries.")
            valid_ids = set(self.catalog["item_id"])
            for entry in raw_ratings:
                try:
                    item_id, rating = int(entry["item_id"]), float(entry["rating"])
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Each user rating needs a numeric item_id and rating.")
                if item_id not in valid_ids:
                    raise ValueError(f"Unknown attraction id {item_id}.")
                if not 1 <= rating <= 5:
                    raise ValueError("Ratings must be between 1 and 5.")
                ratings[item_id] = rating
            req["user_ratings"] = ratings

            if need_trip:
                req["days"] = validation.validate_days(payload.get("days"))
                req["start_date"] = validation.validate_start_date(payload.get("start_date"), self._today())
                req["budget"] = validation.validate_budget(payload.get("budget"))
                req["budget_currency"] = validation.validate_currency(payload.get("budget_currency") or dest["currency"])
                req["travel_style"] = validation.validate_travel_style(payload.get("travel_style"))
                req["display_currency"] = validation.validate_currency(payload.get("display_currency"))
        except ValueError as error:
            raise PlanningError(str(error)) from error
        return req

    # ----- helpers -----
    def _notes_for_user(self, req, mode):
        notes = []
        if req["unknown_interests"]:
            notes.append("Ignored unknown interests: " + ", ".join(req["unknown_interests"]) + ".")
        uid = req["user_id"]
        if uid is not None and not (self.hybrid.cf and self.hybrid.cf.knows_user(uid)) and not req["user_ratings"]:
            notes.append(f"User {uid} is not in the rating data, so recommendations use your interests and available destination information (cold start).")
        if req["dest"]["region"] == "pakistan":
            notes.append("This destination has no public ratings or collaborative-filtering history. Results use your selected interests "
                         "and/or content similarity to places you have rated; without either signal, attractions are shown in catalog order.")
        return notes

    def _rank(self, req, k, max_price=None):
        return self.hybrid.recommend(
            user_id=req["user_id"], user_ratings=req["user_ratings"] or None, interests=req["interests"],
            city=req["city"], categories=req["interests"] if req["only_interests"] else None,
            max_price=max_price, k=k)

    # ----- public operations -----
    def recommend(self, payload):
        req = self._parse(payload, need_trip=False)
        df = self._rank(req, RECOMMENDATIONS_SHOWN)
        mode = df["mode"].iloc[0] if len(df) else "none"
        return {"city": req["city"], "currency": req["dest"]["currency"], "mode": mode,
                "recommendations": _records(df.drop(columns=["lat", "lon", "mode"], errors="ignore")),
                "notes": self._notes_for_user(req, mode)}

    def _convert_budget(self, req, notes):
        local = req["dest"]["currency"]
        if req["budget_currency"] == local:
            return req["budget"], 1.0
        try:
            info = self._rate(req["budget_currency"], local)
        except ValueError as error:
            raise PlanningError(str(error)) from error
        except services.ServiceError as error:
            raise PlanningError(f"Could not convert your budget from {req['budget_currency']} to {local}: {error} "
                                f"Enter the budget in {local} instead.") from error
        if info.get("warning"):
            notes.append(info["warning"])
        notes.append(f"Budget converted at 1 {req['budget_currency']} = {info['rate']:,.4f} {local} "
                     f"(rate updated {info['updated']}).")
        return round(req["budget"] * info["rate"], 2), info["rate"]

    def _weather_days(self, req, notes):
        days, start = req["days"], req["start_date"]
        today = self._today()
        if start is not None and (start + datetime.timedelta(days=days - 1) - today).days >= FORECAST_WINDOW_DAYS:
            notes.append("Trip dates are beyond the 16-day forecast window, so the plan is not weather-checked.")
            return services.unknown_weather_days(days, start)
        try:
            center = catalog_mod.city_center(self.catalog, req["city"])
            if center is None:
                geo = self._geocode(req["city"])
                center = (geo["latitude"], geo["longitude"])
            forecast = self._weather(center[0], center[1], days, start)
        except services.ServiceError as error:
            notes.append(f"Weather unavailable ({error}); the plan is not weather-checked.")
            return services.unknown_weather_days(days, start)
        if len(forecast) < days:
            notes.append("The weather service returned fewer days than the trip; the rest are not weather-checked.")
            forecast = forecast + services.unknown_weather_days(days, start)[len(forecast):]
        return forecast

    def plan(self, payload):
        """Recommendations + weather + budget + itinerary for one trip."""
        req = self._parse(payload)
        local = req["dest"]["currency"]
        notes = self._notes_for_user(req, None)
        budget_local, rate = self._convert_budget(req, notes)
        try:
            split = allocate_budget(budget_local, req["days"], req["travel_style"])
        except ValueError as error:
            raise PlanningError(str(error)) from error
        activity_budget = split["activity_budget_pkr"]    # field names are historical; the unit is `local`

        shown = self._rank(req, RECOMMENDATIONS_SHOWN, max_price=activity_budget)
        pool = self._rank(req, ITINERARY_POOL_SIZE, max_price=activity_budget)
        weather = self._weather_days(req, notes)
        itinerary = build_trip_itinerary(_records(pool), weather, activity_budget, req["travel_style"], req["start_date"])

        for day in itinerary["days"]:
            w = day["weather"]
            w["description"] = services.describe_weather(w.get("weather_code")) if w.get("weather_known") else "Forecast unavailable"

        display_rate = None
        if req["display_currency"] != local:
            try:
                display_rate = self._rate(local, req["display_currency"])["rate"]
            except (ValueError, services.ServiceError) as error:
                notes.append(f"Could not show amounts in {req['display_currency']}: {error}")
        else:
            display_rate = 1.0

        if len(pool) and not any(d["stops"] for d in itinerary["days"]):
            notes.append("No attractions fit your budget, time and weather limits. Try a larger budget or another travel style.")
        if not len(pool):
            notes.append("No attractions in this destination are affordable with this budget.")

        return {
            "city": req["city"], "currency": local, "days": req["days"], "travel_style": req["travel_style"],
            "mode": shown["mode"].iloc[0] if len(shown) else "none",
            "budget": {"total": budget_local, "entered": req["budget"], "entered_currency": req["budget_currency"],
                       "food_reserve": split["food_reserve_pkr"], "transport_reserve": split["transport_reserve_pkr"],
                       "activity_budget": activity_budget, "planned_activities": itinerary["total_cost"],
                       "unspent_activity_budget": itinerary["unspent"]},
            "display": {"currency": req["display_currency"], "rate": display_rate},
            "recommendations": _records(shown.drop(columns=["lat", "lon", "mode"], errors="ignore")),
            "itinerary": itinerary, "notes": notes,
        }

    @staticmethod
    def expense_summary(payload):
        """Validate actual expenses with the original ExpenseTracker and return totals."""
        try:
            total = validation.validate_budget(payload.get("total_budget"))
            planned = {k: float(v) for k, v in (payload.get("planned_by_category") or {}).items()}
            tracker = ExpenseTracker(total, planned)
            for e in payload.get("expenses") or []:
                tracker.add_expense(e.get("category"), e.get("amount"), e.get("description", ""))
        except (ValueError, TypeError, AttributeError) as error:
            raise PlanningError(str(error)) from error
        return {"total_budget": tracker.total_budget_pkr, "total_spent": tracker.total_spent(),
                "spent_by_category": tracker.spent_by_category(), "planned_by_category": tracker.planned_by_category,
                "remaining": tracker.remaining_budget(), "over_budget_by": tracker.over_budget_by(),
                "is_over_budget": tracker.is_over_budget()}
