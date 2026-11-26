"""
Train and save the recommendation models.

  1. Recover the original Surprise SVD into NumPy form if models/svd_recovered.npz is missing
     (needs a machine where Surprise imports; skipped with a message otherwise).
  2. Tune the NumPy matrix-factorisation settings and the hybrid weights on a VALIDATION split
     taken from the training data only. The test set is never used for tuning.
  3. Train the final NumPy MF on the full training split, fit the TF-IDF content model, save all.

Existing files (svd_model.pkl, svd_evaluation.csv) are never modified.
Usage:  python scripts/train_models.py
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.model_selection import train_test_split

from recsys import catalog as catalog_mod, data_loader, paths
from recsys.collaborative import MatrixFactorizationModel, fit_numpy_mf
from recsys.content_based import ContentBasedRecommender
from recsys.evaluation import rating_metrics, ranking_metrics
from recsys.hybrid import HybridParams, HybridRecommender

MF_GRID = {"n_factors": [10, 30], "reg": [0.05, 0.1, 0.2], "n_epochs": [20, 40]}
HYBRID_GRID = {"cf_max": [0.0, 0.3, 0.6], "cf_halfway": [10.0, 40.0], "content_share": [0.5, 0.8, 1.0]}


def hybrid_score_fn(hybrid):
    def score(user_id, history, candidate_ids):
        comp = hybrid.components(history, user_id, None)
        mask = np.isin(hybrid.item_ids, candidate_ids)
        scores = hybrid.blend(comp, mask)[0]
        pos = {int(i): n for n, i in enumerate(hybrid.item_ids)}
        return np.array([scores[pos[int(i)]] for i in candidate_ids])
    return score


def main():
    ratings = data_loader.load_ratings()
    train, test = data_loader.split_ratings(ratings)
    catalog = catalog_mod.build_catalog(ratings=ratings)
    print(f"ratings={len(ratings)}  train={len(train)}  test={len(test)}  (test is NOT used below)")

    # ---- 1. recovered SVD ----
    if not paths.RECOVERED_SVD_NPZ.exists():
        print("models/svd_recovered.npz not found. Run scripts/recover_svd.py on a machine where "
              "Surprise imports. Continuing without the recovered SVD.")

    # ---- 2a. tune NumPy MF on validation ----
    fit_part, val = train_test_split(train, test_size=0.2, random_state=data_loader.SPLIT_SEED)
    print(f"\nTuning NumPy MF on validation (fit={len(fit_part)}, val={len(val)})")
    best = None
    for n_factors, reg, n_epochs in itertools.product(*MF_GRID.values()):
        model = fit_numpy_mf(fit_part, n_factors=n_factors, n_epochs=n_epochs, reg=reg)
        pred = [model.predict(r.User_Id, r.Place_Id) for r in val.itertuples()]
        rmse = rating_metrics(val["Place_Ratings"], pred)["RMSE"]
        print(f"  n_factors={n_factors:<3} reg={reg:<5} epochs={n_epochs:<3} val RMSE={rmse:.4f}")
        if best is None or rmse < best[0]:
            best = (rmse, dict(n_factors=n_factors, reg=reg, n_epochs=n_epochs))
    mf_params = best[1]
    print(f"Best NumPy MF settings: {mf_params} (val RMSE {best[0]:.4f})")

    # ---- 2b. tune hybrid weights on validation (using NumPy MF fit on fit_part) ----
    content = ContentBasedRecommender.fit(catalog)
    val_mf = fit_numpy_mf(fit_part, **mf_params)
    universe = set(ratings["Place_Id"])
    print("\nTuning hybrid weights on validation (selection metric: F1@10, protocol A)")
    best_h = None
    for cf_max, halfway, share in itertools.product(*HYBRID_GRID.values()):
        params = HybridParams(cf_max=cf_max, cf_halfway=halfway, content_share=share)
        hybrid = HybridRecommender(catalog, fit_part, val_mf, content, params)
        res = ranking_metrics(hybrid_score_fn(hybrid), fit_part, val, universe, ks=(10,))[10]
        print(f"  cf_max={cf_max:<4} halfway={halfway:<5} content_share={share:<4} F1@10={res['F1']:.4f}")
        if best_h is None or res["F1"] > best_h[0]:
            best_h = (res["F1"], params)
    print(f"Best hybrid parameters: {best_h[1]} (val F1@10 {best_h[0]:.4f})")

    # ---- 3. final models on the full training split ----
    final_mf = fit_numpy_mf(train, **mf_params)
    final_mf.save(paths.NUMPY_MF_NPZ)
    content.save(paths.CONTENT_MODEL)
    best_h[1].save(paths.HYBRID_PARAMS_JSON, {"selected_on": "validation split of train, F1@10 protocol A",
                                              "validation_f1_at_10": best_h[0], "numpy_mf": mf_params})
    print(f"\nSaved: {paths.NUMPY_MF_NPZ.name}, {paths.CONTENT_MODEL.name}, {paths.HYBRID_PARAMS_JSON.name}")


if __name__ == "__main__":
    main()
