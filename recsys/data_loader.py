"""
Load the cleaned datasets produced by notebooks/tourism_recommendation.ipynb.

The train/test split here is the SAME split as the notebook
(sklearn train_test_split, test_size=0.2, random_state=42), so results can be
compared with the notebook's recorded SVD results.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from recsys import paths

RATING_COLUMNS = ["User_Id", "Place_Id", "Place_Ratings"]
ATTRACTION_COLUMNS = ["Place_Id", "Place_Name", "Description", "Category", "City",
                      "Price", "Rating", "Time_Minutes", "Lat", "Long"]
RATING_MIN, RATING_MAX = 1.0, 5.0
SPLIT_TEST_SIZE = 0.2
SPLIT_SEED = 42


class DataError(Exception):
    """A dataset file is missing or does not have the expected content."""


def _read_csv(path, required_columns):
    if not path.exists():
        raise DataError(f"Data file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as error:  # parsing problems of any kind
        raise DataError(f"Could not read {path.name}: {error}") from error
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise DataError(f"{path.name} is missing columns: {', '.join(missing)}")
    return df


def load_ratings(path=None):
    """Cleaned ratings (one row per user-place pair)."""
    df = _read_csv(path or paths.DATA_PROCESSED / "ratings_clean.csv", RATING_COLUMNS)
    df = df[RATING_COLUMNS].dropna()
    if df.empty:
        raise DataError("The ratings file contains no usable rows.")
    if (df["Place_Ratings"] < RATING_MIN).any() or (df["Place_Ratings"] > RATING_MAX).any():
        raise DataError(f"Ratings must be between {RATING_MIN:g} and {RATING_MAX:g}.")
    if df.duplicated(subset=["User_Id", "Place_Id"]).any():
        raise DataError("Ratings contain repeated user-place pairs; run the notebook cleaning first.")
    df = df.astype({"User_Id": int, "Place_Id": int, "Place_Ratings": float})
    return df.reset_index(drop=True)


def load_attractions_table(path=None):
    """Cleaned Indonesian attractions (437 rows)."""
    df = _read_csv(path or paths.DATA_PROCESSED / "attractions_clean.csv", ATTRACTION_COLUMNS)
    if df["Place_Id"].duplicated().any():
        raise DataError("attractions_clean.csv has duplicated Place_Id values.")
    return df.reset_index(drop=True)


def load_raw_duration_missing_ids(path=None):
    """
    Place_Ids whose Time_Minutes was EMPTY in the raw file. The notebook filled
    those with a category median, so they are estimates, not real durations.
    """
    raw = _read_csv(path or paths.DATA_RAW / "tourism_with_id.csv", ["Place_Id", "Time_Minutes"])
    return set(raw.loc[raw["Time_Minutes"].isna(), "Place_Id"].astype(int))


def load_users(path=None):
    return _read_csv(path or paths.DATA_RAW / "user.csv", ["User_Id", "Location", "Age"])


def split_ratings(ratings):
    """Return (train, test) using the notebook's split."""
    train, test = train_test_split(ratings, test_size=SPLIT_TEST_SIZE, random_state=SPLIT_SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)
