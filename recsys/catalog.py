"""
One attraction table for every destination.

Two sources are merged WITHOUT altering either of them:
  * Indonesia: data/processed/attractions_clean.csv (Kaggle tourism dataset, prices in IDR,
    has ratings from 300 users, coordinates and visit durations).
  * Pakistan: activities.json (prices in PKR, interest tags, indoor/outdoor) plus the
    descriptions and ESTIMATED durations in data/pakistan/activity_details.json.
    Pakistan has no user ratings, so collaborative filtering cannot score those places.

Unified columns:
    item_id            unique integer (Indonesia = original Place_Id, Pakistan = 100001, 100002, ...)
    name, city, country, region ("indonesia" | "pakistan")
    category           English interest label (e.g. "culture", "nature")
    tags               list of interest tags
    description        text (Indonesian for the Kaggle data, English for Pakistan)
    price_local, currency
    rating             public rating 0-5 from the dataset (NaN for Pakistan)
    duration_min, duration_estimated   (True when the value is an estimate)
    setting, setting_estimated         "indoor"/"outdoor"
    lat, lon           coordinates (NaN for Pakistan: no coordinates in the source data)
    has_cf             True when the item exists in the user-rating data
"""

import json
import re

import numpy as np
import pandas as pd

from recsys import data_loader, paths

PAKISTAN_ID_OFFSET = 100000

# Indonesian category -> English interest tag.
CATEGORY_MAP = {
    "Budaya": "culture",
    "Taman Hiburan": "entertainment",
    "Cagar Alam": "nature",
    "Bahari": "marine",
    "Tempat Ibadah": "religious",
    "Pusat Perbelanjaan": "shopping",
}

# Default indoor/outdoor setting per Indonesian category. This is a HEURISTIC
# (the dataset has no such field); name keywords below can override it.
DEFAULT_SETTING = {
    "culture": "outdoor", "entertainment": "outdoor", "nature": "outdoor",
    "marine": "outdoor", "religious": "indoor", "shopping": "indoor",
}
INDOOR_NAME_WORDS = re.compile(r"\b(museum|mall|galeria|plaza|gallery|galeri|planetarium|aquarium|"
                               r"teater|theater|theatre|gedung|perpustakaan|library|cafe|kafe|trade center)\b", re.I)
OUTDOOR_NAME_WORDS = re.compile(r"\b(pantai|beach|gunung|bukit|air terjun|curug|kebun|taman|hutan|pulau|"
                                r"danau|telaga|kawah|candi|situ|goa|gua|waterpark|water)\b", re.I)
HISTORY_WORDS = re.compile(r"sejarah|bersejarah|museum|monumen|benteng|candi|keraton|peninggalan|kolonial", re.I)


def _indonesian_rows(attractions, estimated_duration_ids):
    rows = []
    for r in attractions.itertuples(index=False):
        category = CATEGORY_MAP.get(r.Category, str(r.Category).lower())
        tags = [category]
        text = f"{r.Place_Name} {r.Description}"
        if HISTORY_WORDS.search(text) and "history" not in tags:
            tags.append("history")
        setting = DEFAULT_SETTING.get(category, "outdoor")
        if INDOOR_NAME_WORDS.search(r.Place_Name):
            setting = "indoor"
        elif OUTDOOR_NAME_WORDS.search(r.Place_Name):
            setting = "outdoor"
        rows.append({
            "item_id": int(r.Place_Id), "name": r.Place_Name, "city": r.City,
            "country": "Indonesia", "region": "indonesia", "category": category, "tags": tags,
            "description": r.Description, "price_local": float(r.Price), "currency": "IDR",
            "rating": float(r.Rating), "duration_min": float(r.Time_Minutes),
            "duration_estimated": int(r.Place_Id) in estimated_duration_ids,
            "setting": setting, "setting_estimated": True,
            "lat": float(r.Lat), "lon": float(r.Long),
        })
    return rows


def _pakistan_rows(activities_path, details_path):
    try:
        with open(activities_path, "r", encoding="utf-8") as f:
            activities = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        raise data_loader.DataError(f"Could not read {activities_path}: {error}") from error
    try:
        with open(details_path, "r", encoding="utf-8") as f:
            details = json.load(f)
    except (OSError, json.JSONDecodeError):
        details = {}  # details are optional; durations fall back to a flat estimate below

    rows = []
    next_id = PAKISTAN_ID_OFFSET + 1
    for city, items in activities.items():
        for a in items:
            extra = details.get(city, {}).get(a["name"], {})
            rows.append({
                "item_id": next_id, "name": a["name"], "city": city, "country": "Pakistan",
                "region": "pakistan", "category": a["tags"][0] if a["tags"] else "other",
                "tags": list(a["tags"]), "description": extra.get("description", ""),
                "price_local": float(a["cost_pkr"]), "currency": "PKR",
                "rating": np.nan,
                "duration_min": float(extra.get("duration_min", 90)),
                "duration_estimated": True,  # always an estimate for Pakistan
                "setting": a["type"], "setting_estimated": False,
                "lat": np.nan, "lon": np.nan,
            })
            next_id += 1
    return rows


def build_catalog(attractions_path=None, ratings=None, activities_path=None, details_path=None,
                  include_pakistan=True):
    """Return the unified catalog as a DataFrame sorted by item_id."""
    attractions = data_loader.load_attractions_table(attractions_path)
    estimated = data_loader.load_raw_duration_missing_ids() if attractions_path is None else set()
    rows = _indonesian_rows(attractions, estimated)
    if include_pakistan:
        rows += _pakistan_rows(activities_path or paths.ACTIVITIES_JSON,
                               details_path or paths.PAKISTAN_DETAILS_JSON)
    catalog = pd.DataFrame(rows).sort_values("item_id").reset_index(drop=True)

    rated_ids = set(ratings["Place_Id"]) if ratings is not None else set()
    catalog["has_cf"] = catalog["item_id"].isin(rated_ids)
    return catalog


def list_destinations(catalog):
    """One summary row per city, for the user interface and validation."""
    out = []
    for city, group in catalog.groupby("city", sort=True):
        interests = sorted({t for tags in group["tags"] for t in tags})
        out.append({
            "city": city, "country": group["country"].iloc[0], "currency": group["currency"].iloc[0],
            "region": group["region"].iloc[0], "attractions": int(len(group)),
            "interests": interests, "has_ratings": bool(group["has_cf"].any()),
            "has_coordinates": bool(group["lat"].notna().all()),
        })
    return out


def city_center(catalog, city):
    """Average coordinates of a city's attractions, or None when the city has none."""
    group = catalog[catalog["city"].str.lower() == city.lower()]
    if group.empty or group["lat"].isna().any():
        return None
    return float(group["lat"].mean()), float(group["lon"].mean())
