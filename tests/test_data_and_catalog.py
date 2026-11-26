import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from recsys import catalog as catalog_mod, data_loader, paths
from recsys.text_processing import expand_interests, preprocess_text


class RatingsLoading(unittest.TestCase):
    def test_cleaned_ratings_match_notebook_statistics(self):
        ratings = data_loader.load_ratings()
        self.assertEqual(len(ratings), 9597)
        self.assertEqual(ratings["User_Id"].nunique(), 300)
        self.assertTrue(ratings["Place_Ratings"].between(1, 5).all())

    def test_split_reproduces_notebook_sizes(self):
        train, test = data_loader.split_ratings(data_loader.load_ratings())
        self.assertEqual((len(train), len(test)), (7677, 1920))
        merged = train.merge(test, on=["User_Id", "Place_Id"])
        self.assertEqual(len(merged), 0, "train and test must not share user-place pairs")

    def test_missing_file_gives_clear_error(self):
        with self.assertRaises(data_loader.DataError):
            data_loader.load_ratings(Path("does_not_exist.csv"))

    def test_missing_column_and_bad_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cols = Path(tmp) / "a.csv"
            pd.DataFrame({"User_Id": [1]}).to_csv(bad_cols, index=False)
            with self.assertRaises(data_loader.DataError):
                data_loader.load_ratings(bad_cols)
            out_of_range = Path(tmp) / "b.csv"
            pd.DataFrame({"User_Id": [1], "Place_Id": [1], "Place_Ratings": [9]}).to_csv(out_of_range, index=False)
            with self.assertRaises(data_loader.DataError):
                data_loader.load_ratings(out_of_range)
            dup = Path(tmp) / "c.csv"
            pd.DataFrame({"User_Id": [1, 1], "Place_Id": [2, 2], "Place_Ratings": [3, 4]}).to_csv(dup, index=False)
            with self.assertRaises(data_loader.DataError):
                data_loader.load_ratings(dup)


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ratings = data_loader.load_ratings()
        cls.catalog = catalog_mod.build_catalog(ratings=cls.ratings)

    def test_both_datasets_are_preserved(self):
        self.assertEqual((self.catalog["region"] == "indonesia").sum(), 437)
        with open(paths.ACTIVITIES_JSON, encoding="utf-8") as f:
            pakistan_count = sum(len(v) for v in json.load(f).values())
        self.assertEqual((self.catalog["region"] == "pakistan").sum(), pakistan_count)
        self.assertEqual(self.catalog["item_id"].is_unique, True)

    def test_currencies_and_cities(self):
        by_city = self.catalog.groupby("city")["currency"].first().to_dict()
        self.assertEqual(by_city["Lahore"], "PKR")
        self.assertEqual(by_city["Yogyakarta"], "IDR")

    def test_pakistani_estimates_are_labelled(self):
        pk = self.catalog[self.catalog["region"] == "pakistan"]
        self.assertTrue(pk["duration_estimated"].all())
        self.assertTrue((pk["description"].str.len() > 0).all())
        self.assertTrue(pk["rating"].isna().all())

    def test_only_indonesia_has_collaborative_data(self):
        self.assertTrue(self.catalog.loc[self.catalog["region"] == "indonesia", "has_cf"].all())
        self.assertFalse(self.catalog.loc[self.catalog["region"] == "pakistan", "has_cf"].any())

    def test_some_indonesian_durations_flagged_as_imputed(self):
        indo = self.catalog[self.catalog["region"] == "indonesia"]
        self.assertGreater(indo["duration_estimated"].sum(), 0)
        self.assertLess(indo["duration_estimated"].sum(), len(indo))

    def test_destinations_summary(self):
        cities = {d["city"]: d for d in catalog_mod.list_destinations(self.catalog)}
        self.assertEqual(set(cities), {"Karachi", "Lahore", "Islamabad", "Jakarta", "Bandung", "Yogyakarta", "Semarang", "Surabaya"})
        self.assertFalse(cities["Lahore"]["has_ratings"])
        self.assertIsNone(catalog_mod.city_center(self.catalog, "Lahore"))
        self.assertIsNotNone(catalog_mod.city_center(self.catalog, "bandung"))


class TextProcessing(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(preprocess_text("The Beach, 2024! https://x.com dan di"), "beach")
        self.assertEqual(preprocess_text(None), "")

    def test_expand_interests(self):
        self.assertIn("museum", expand_interests(["Culture"]))
        self.assertEqual(expand_interests([]), "")
        self.assertEqual(expand_interests(["zzz"]), "zzz")


if __name__ == "__main__":
    unittest.main()
