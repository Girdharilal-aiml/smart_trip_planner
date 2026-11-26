import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from recsys import data_loader, paths
from recsys.collaborative import MatrixFactorizationModel, fit_numpy_mf
from recsys.evaluation import rating_metrics


def tiny_ratings():
    rows = [(u, i, 5.0 if (u + i) % 2 == 0 else 1.0) for u in range(1, 9) for i in range(1, 9) if (u * i) % 3 != 0]
    return pd.DataFrame(rows, columns=["User_Id", "Place_Id", "Place_Ratings"])


class RecoveredSVD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MatrixFactorizationModel.load(paths.RECOVERED_SVD_NPZ)
        cls.train, cls.test = data_loader.split_ratings(data_loader.load_ratings())

    def test_reproduces_recorded_original_results(self):
        recorded = pd.read_csv(paths.ORIGINAL_SVD_RESULTS).set_index("Model").loc["SVD - Optimized"]
        pred = [self.model.predict(r.User_Id, r.Place_Id) for r in self.test.itertuples()]
        m = rating_metrics(self.test["Place_Ratings"], pred)
        self.assertAlmostEqual(m["RMSE"], recorded.RMSE, places=6)
        self.assertAlmostEqual(m["MAE"], recorded.MAE, places=6)

    def test_trained_on_exactly_the_training_split(self):
        self.assertEqual(set(self.model.user_ids), set(self.train["User_Id"]))
        self.assertEqual(set(self.model.item_ids), set(self.train["Place_Id"]))

    def test_original_pickle_is_untouched(self):
        self.assertTrue(paths.ORIGINAL_SVD_PICKLE.exists())

    def test_unknown_user_and_item_do_not_crash(self):
        known_user, known_item = int(self.model.user_ids[0]), int(self.model.item_ids[0])
        self.assertAlmostEqual(self.model.predict(999999, 999999), self.model.global_mean)
        for p in (self.model.predict(999999, known_item), self.model.predict(known_user, 999999),
                  self.model.predict("abc", None)):
            self.assertTrue(1.0 <= p <= 5.0)
        self.assertFalse(self.model.knows_user(999999))
        self.assertFalse(self.model.knows_item(-5))

    def test_predictions_are_clipped(self):
        preds, known = self.model.predict_items(int(self.model.user_ids[0]), self.model.item_ids)
        self.assertTrue(known.all())
        self.assertTrue(((preds >= 1) & (preds <= 5)).all())

    def test_vectorised_matches_scalar(self):
        u = int(self.model.user_ids[3])
        ids = self.model.item_ids[:20]
        vec, _ = self.model.predict_items(u, ids)
        for i, p in zip(ids, vec):
            self.assertAlmostEqual(self.model.predict(u, int(i)), p)


class FoldIn(unittest.TestCase):
    def test_new_user_profile_uses_only_known_valid_ratings(self):
        model = MatrixFactorizationModel.load(paths.RECOVERED_SVD_NPZ)
        item = int(model.item_ids[0])
        bu, pu, used = model.fold_in({item: 5, 999999: 3, int(model.item_ids[1]): 99})
        self.assertEqual(used, 1)
        self.assertEqual(model.fold_in({})[2], 0)
        preds, known = model.predict_for_profile(bu, pu, model.item_ids[:5])
        self.assertTrue(known.all() and np.isfinite(preds).all())

    def test_high_ratings_raise_predictions_for_that_user(self):
        model = MatrixFactorizationModel.load(paths.RECOVERED_SVD_NPZ)
        ids = [int(i) for i in model.item_ids[:15]]
        hi = model.fold_in({i: 5 for i in ids})
        lo = model.fold_in({i: 1 for i in ids})
        p_hi = model.predict_for_profile(hi[0], hi[1], model.item_ids[20:40])[0].mean()
        p_lo = model.predict_for_profile(lo[0], lo[1], model.item_ids[20:40])[0].mean()
        self.assertGreater(p_hi, p_lo)


class NumpyMF(unittest.TestCase):
    def test_trains_on_observed_ratings_and_beats_constant_on_structured_data(self):
        data = tiny_ratings()
        model = fit_numpy_mf(data, n_factors=4, n_epochs=200, lr=0.02, reg=0.01, seed=1)
        pred = [model.predict(r.User_Id, r.Place_Id) for r in data.itertuples()]
        fit_rmse = rating_metrics(data["Place_Ratings"], pred)["RMSE"]
        const_rmse = rating_metrics(data["Place_Ratings"], [data["Place_Ratings"].mean()] * len(data))["RMSE"]
        self.assertLess(fit_rmse, const_rmse * 0.6)
        self.assertEqual(model.kind, "numpy_mf")

    def test_deterministic_for_same_seed(self):
        a = fit_numpy_mf(tiny_ratings(), n_epochs=5, seed=3)
        b = fit_numpy_mf(tiny_ratings(), n_epochs=5, seed=3)
        self.assertTrue(np.allclose(a.pu, b.pu))

    def test_empty_training_data_rejected(self):
        with self.assertRaises(ValueError):
            fit_numpy_mf(tiny_ratings().iloc[0:0])

    def test_missing_ratings_are_not_zeros(self):
        model = fit_numpy_mf(tiny_ratings(), n_epochs=30, seed=2)
        self.assertAlmostEqual(model.global_mean, tiny_ratings()["Place_Ratings"].mean())  # mean over observed only


class SaveAndLoad(unittest.TestCase):
    def test_roundtrip(self):
        model = fit_numpy_mf(tiny_ratings(), n_epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = model.save(Path(tmp) / "m.npz")
            loaded = MatrixFactorizationModel.load(path)
        self.assertEqual(loaded.kind, "numpy_mf")
        self.assertAlmostEqual(loaded.predict(1, 1), model.predict(1, 1))

    def test_missing_and_corrupt_files(self):
        with self.assertRaises(FileNotFoundError):
            MatrixFactorizationModel.load("no_such_model.npz")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.npz"
            bad.write_bytes(b"not a real npz file")
            with self.assertRaises(ValueError):
                MatrixFactorizationModel.load(bad)


class Metrics(unittest.TestCase):
    def test_rating_metrics(self):
        m = rating_metrics([1, 3], [2, 5])
        self.assertAlmostEqual(m["MAE"], 1.5)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(2.5))
        with self.assertRaises(ValueError):
            rating_metrics([], [])
        with self.assertRaises(ValueError):
            rating_metrics([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
