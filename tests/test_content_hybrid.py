import tempfile
import unittest
from pathlib import Path

import numpy as np

from recsys import catalog as catalog_mod, data_loader, paths
from recsys.collaborative import MatrixFactorizationModel
from recsys.content_based import ContentBasedRecommender, ModelCompatibilityError, catalog_fingerprint, load_or_fit
from recsys.evaluation import precision_recall_f1, ranking_metrics
from recsys.hybrid import HybridParams, HybridRecommender


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ratings = data_loader.load_ratings()
        cls.catalog = catalog_mod.build_catalog(ratings=cls.ratings)
        cls.content = ContentBasedRecommender.fit(cls.catalog)
        cls.cf = MatrixFactorizationModel.load(paths.RECOVERED_SVD_NPZ)
        cls.hybrid = HybridRecommender(cls.catalog, cls.ratings, cls.cf, cls.content, HybridParams())


class ContentBased(Base):
    def test_similar_items_exclude_self_and_are_sorted(self):
        out = self.content.similar_items(1, k=8)
        self.assertNotIn(1, out["item_id"].tolist())
        self.assertEqual(out["similarity"].tolist(), sorted(out["similarity"], reverse=True))
        self.assertTrue(((out["similarity"] >= 0) & (out["similarity"] <= 1.0001)).all())

    def test_similar_items_city_filter_and_unknown_id(self):
        out = self.content.similar_items(100011, k=5, city="Lahore")  # Badshahi Mosque
        self.assertTrue((out["city"] == "Lahore").all())
        with self.assertRaises(KeyError):
            self.content.similar_items(-1)

    def test_museum_is_closest_to_museums(self):
        name = self.catalog.set_index("item_id").loc[24, "name"]            # Museum Nasional
        top = self.content.similar_items(24, k=5)["name"].str.lower().tolist()
        self.assertTrue(any("museum" in n or "monumen" in n for n in top), (name, top))

    def test_interest_vector(self):
        self.assertIsNone(self.content.interest_vector([]))
        self.assertIsNotNone(self.content.interest_vector(["nature"]))

    def test_save_load_and_stale_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.content.save(Path(tmp) / "c.joblib")
            loaded = ContentBasedRecommender.load(path, self.catalog)
            self.assertEqual(loaded.matrix.shape, self.content.matrix.shape)
            with self.assertRaises(ModelCompatibilityError):
                ContentBasedRecommender.load(path, self.catalog.iloc[:50])
            model, how = load_or_fit(self.catalog.iloc[:50], path)
            self.assertEqual(how, "refit")
            model, how = load_or_fit(self.catalog, Path(tmp) / "missing.joblib")
            self.assertEqual(how, "refit")
            corrupt = Path(tmp) / "x.joblib"
            corrupt.write_bytes(b"garbage")
            self.assertEqual(load_or_fit(self.catalog, corrupt)[1], "refit")

    def test_same_length_description_edit_changes_fingerprint(self):
        edited = self.catalog.copy(deep=True)
        original = str(edited.loc[edited.index[0], "description"])
        replacement = ("X" if not original.startswith("X") else "Y") + original[1:]
        self.assertEqual(len(original), len(replacement))
        edited.loc[edited.index[0], "description"] = replacement
        self.assertNotEqual(catalog_fingerprint(self.catalog), catalog_fingerprint(edited))

    def test_refitted_content_model_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "content.joblib"
            model, how = load_or_fit(self.catalog, path)
            self.assertEqual(how, "refit")
            self.assertTrue(path.exists())
            loaded = ContentBasedRecommender.load(path, self.catalog)
            self.assertEqual(loaded.matrix.shape, model.matrix.shape)

    def test_empty_catalog_rejected(self):
        with self.assertRaises(ValueError):
            ContentBasedRecommender.fit(self.catalog.iloc[0:0])


class HybridBehaviour(Base):
    def test_known_user_is_personalised_and_sorted(self):
        out = self.hybrid.recommend(user_id=5, city="Bandung", k=10)
        self.assertEqual(out["mode"].iloc[0], "personalised")
        self.assertEqual(out["score"].tolist(), sorted(out["score"], reverse=True))
        self.assertTrue(((out["score"] >= 0) & (out["score"] <= 1)).all())
        self.assertTrue((out["w_cf"] > 0).all())

    def test_weights_sum_to_one(self):
        out = self.hybrid.recommend(user_id=5, city="Bandung", interests=["nature"], k=10)
        self.assertTrue(np.allclose(out["w_cf"] + out["w_cb"] + out["w_prior"], 1.0))

    def test_unknown_user_is_cold_start_not_an_error(self):
        out = self.hybrid.recommend(user_id=987654, city="Jakarta", interests=["culture"], k=5)
        self.assertEqual(out["mode"].iloc[0], "interests_only")
        self.assertTrue((out["w_cf"] == 0).all())
        self.assertEqual(len(out), 5)

    def test_no_information_at_all_returns_best_rated(self):
        out = self.hybrid.recommend(city="Jakarta", k=5)
        self.assertEqual(out["mode"].iloc[0], "prior_only")
        self.assertEqual(out["rating"].iloc[0], self.catalog[self.catalog["city"] == "Jakarta"]["rating"].max())
        self.assertTrue(np.allclose(out["w_prior"], 1.0))

    def test_limited_history_user_gets_folded_in_cf(self):
        out = self.hybrid.recommend(user_ratings={1: 5, 2: 4, 3: 2}, city="Jakarta", interests=["culture"], k=5)
        self.assertEqual(out["mode"].iloc[0], "limited_history")
        self.assertTrue((out["w_cf"] > 0).all())
        self.assertFalse({1, 2, 3} & set(out["item_id"]), "rated places must not be recommended again")

    def test_more_ratings_means_more_cf_weight(self):
        few = self.hybrid.recommend(user_ratings={1: 5}, city="Jakarta", k=3)["w_cf"].iloc[0]
        many = self.hybrid.recommend(user_ratings={i: 4 for i in range(1, 31)}, city="Jakarta", k=3)["w_cf"].iloc[0]
        self.assertGreater(many, few)

    def test_rated_places_are_excluded_unless_asked(self):
        rated = set(self.hybrid.user_history(5))
        self.assertTrue(rated)
        out = self.hybrid.recommend(user_id=5, k=400)
        self.assertFalse(rated & set(out["item_id"]))
        out = self.hybrid.recommend(user_id=5, k=400, exclude_rated=False)
        self.assertTrue(rated & set(out["item_id"]))

    def test_city_category_and_price_filters(self):
        out = self.hybrid.recommend(city="yogyakarta", categories=["nature"], max_price=10000, k=50)
        self.assertGreater(len(out), 0)
        self.assertTrue((out["city"] == "Yogyakarta").all())
        self.assertTrue(out["tags"].apply(lambda t: "nature" in t).all())
        self.assertTrue((out["price_local"] <= 10000).all())

    def test_interests_change_the_ranking(self):
        a = self.hybrid.recommend(city="Bandung", interests=["shopping"], k=3)["name"].tolist()
        b = self.hybrid.recommend(city="Bandung", interests=["nature"], k=3)["name"].tolist()
        self.assertNotEqual(a, b)

    def test_pakistani_destination_works_without_cf(self):
        out = self.hybrid.recommend(user_id=5, city="Lahore", interests=["history"], k=5)
        self.assertEqual(len(out), 5)
        self.assertTrue((out["w_cf"] == 0).all())
        self.assertTrue(np.allclose(out["w_cb"], 1.0))
        self.assertTrue(np.allclose(out["w_prior"], 0.0))
        self.assertTrue((out["currency"] == "PKR").all())
        self.assertTrue(out["rating"].isna().all())

    def test_pakistani_destination_without_any_signal_is_unranked_not_neutral_prior(self):
        out = self.hybrid.recommend(city="Lahore", k=5)
        self.assertEqual(out["mode"].iloc[0], "catalog_only")
        self.assertTrue(np.allclose(out["score"], 0.0))
        self.assertTrue(np.allclose(out["w_cf"], 0.0))
        self.assertTrue(np.allclose(out["w_cb"], 0.0))
        self.assertTrue(np.allclose(out["w_prior"], 0.0))
        self.assertTrue(out["why"].str.contains("catalog order").all())
        self.assertEqual(out["item_id"].tolist(), sorted(out["item_id"].tolist()))

    def test_only_available_component_gets_full_remaining_weight(self):
        content_only = HybridRecommender(
            self.catalog, self.ratings, self.cf, self.content,
            HybridParams(content_share=0.0)
        ).recommend(city="Lahore", interests=["history"], k=3)
        self.assertTrue(np.allclose(content_only["w_cb"], 1.0))
        self.assertTrue(np.allclose(content_only["w_prior"], 0.0))

        prior_only = HybridRecommender(
            self.catalog, self.ratings, self.cf, self.content,
            HybridParams(content_share=1.0)
        ).recommend(city="Jakarta", k=3)
        self.assertTrue(np.allclose(prior_only["w_prior"], 1.0))
        self.assertTrue(np.allclose(prior_only["w_cb"], 0.0))

    def test_zero_budget_returns_only_free_places_and_unknown_city_is_empty(self):
        free = self.hybrid.recommend(city="Jakarta", max_price=0, k=20)
        self.assertGreater(len(free), 0)
        self.assertTrue((free["price_local"] == 0).all())
        self.assertEqual(len(self.hybrid.recommend(city="Nowhere")), 0)

    def test_every_recommendation_has_an_explanation(self):
        out = self.hybrid.recommend(user_id=5, city="Yogyakarta", interests=["culture"], k=10)
        self.assertTrue((out["why"].str.len() > 5).all())
        self.assertTrue(out["why"].str[0].str.isupper().all())

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            self.hybrid.recommend(city="Jakarta", k=0)
        with self.assertRaises(ValueError):
            self.hybrid.recommend(city="Jakarta", max_price=-5)
        with self.assertRaises(ValueError):
            self.hybrid.recommend(city="Jakarta", user_ratings={1: 7})

    def test_hybrid_without_cf_model_still_works(self):
        h = HybridRecommender(self.catalog, self.ratings, None, self.content)
        out = h.recommend(user_id=5, city="Bandung", interests=["nature"], k=3)
        self.assertTrue((out["w_cf"] == 0).all())

    def test_params_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            HybridParams(cf_max=0.2).save(path)
            self.assertEqual(HybridParams.load(path).cf_max, 0.2)
            self.assertEqual(HybridParams.load(Path(tmp) / "none.json").cf_max, HybridParams().cf_max)


class RankingMetrics(unittest.TestCase):
    def test_precision_recall_f1(self):
        p, r, f = precision_recall_f1([1, 2, 3, 4], {2, 9}, k=2)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(f, 0.5)
        self.assertEqual(precision_recall_f1([1, 2], {7}, 2), (0.0, 0.0, 0.0))

    def test_perfect_scorer_beats_random_in_the_harness(self):
        import pandas as pd
        train = pd.DataFrame({"User_Id": [1] * 3, "Place_Id": [1, 2, 3], "Place_Ratings": [3, 3, 3]})
        test = pd.DataFrame({"User_Id": [1] * 2, "Place_Id": [10, 11], "Place_Ratings": [5, 1]})
        oracle = lambda u, h, c: np.array([1.0 if i == 10 else 0.0 for i in c])
        res = ranking_metrics(oracle, train, test, {1, 2, 3, 10, 11, 12}, ks=(1,))
        self.assertEqual(res[1]["P"], 1.0)
        self.assertEqual(res[1]["R"], 1.0)


if __name__ == "__main__":
    unittest.main()
