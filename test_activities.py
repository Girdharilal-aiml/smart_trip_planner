import json
import os
import tempfile
import unittest

import main
from models import MAX_DAYS
from validation import check_activity_data


class DatasetTests(unittest.TestCase):
    def test_dataset_is_valid(self):
        data = main.load_all_activities()
        check_activity_data(data)
        self.assertEqual(set(data), {"Karachi", "Lahore", "Islamabad"})

    def test_activity_names_unique_within_each_city(self):
        for city, activities in main.load_all_activities().items():
            names = [a["name"] for a in activities]
            self.assertEqual(len(names), len(set(names)), city)

    def test_every_city_has_indoor_and_outdoor_and_free_options(self):
        for city, activities in main.load_all_activities().items():
            self.assertTrue(any(a["type"] == "indoor" for a in activities), city)
            self.assertTrue(any(a["type"] == "outdoor" for a in activities), city)
            self.assertTrue(any(a["cost_pkr"] == 0 for a in activities), city)

    def test_load_activities_is_case_insensitive(self):
        self.assertEqual(main.load_activities("lahore"), main.load_all_activities()["Lahore"])

    def test_unknown_city(self):
        with self.assertRaises(ValueError):
            main.load_activities("Paris")


class LoadingErrorTests(unittest.TestCase):
    def write_temp(self, text):
        handle, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(text)
        self.addCleanup(os.remove, path)
        return path

    def test_missing_file(self):
        with self.assertRaises(ValueError) as ctx:
            main.load_all_activities("/no/such/file.json")
        self.assertIn("not found", str(ctx.exception))

    def test_broken_json(self):
        with self.assertRaises(ValueError) as ctx:
            main.load_all_activities(self.write_temp("{not json"))
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_wrong_structure(self):
        with self.assertRaises(ValueError):
            main.load_all_activities(self.write_temp(json.dumps({"Lahore": [{"name": "x"}]})))


class ImportSafetyTests(unittest.TestCase):
    def test_importing_main_does_not_ask_for_input_or_print(self):
        import importlib
        from unittest.mock import patch
        with patch("builtins.input", side_effect=AssertionError("input() called on import")), \
             patch("builtins.print", side_effect=AssertionError("print() called on import")):
            importlib.reload(main)

    def test_max_days_matches_forecast_limit(self):
        self.assertEqual(MAX_DAYS, 16)


if __name__ == "__main__":
    unittest.main()
