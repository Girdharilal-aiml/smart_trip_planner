"""
Collaborative filtering: explicit-feedback matrix factorisation.

Prediction (identical to Surprise's biased SVD):
    rating(u, i) = mu + bu[u] + bi[i] + qi[i] . pu[u]      (clipped to 1..5)

Two ways to obtain a model, both stored in the same class:
  1. `from_surprise_svd`  - copies the learned parameters out of the ORIGINAL Surprise SVD
     pickle (models/svd_model.pkl). Needs scikit-surprise only once, on a machine where it
     can be imported (see scripts/recover_svd.py). Afterwards the model is plain NumPy.
  2. `fit_numpy_mf`       - trains the same kind of model with NumPy SGD on observed ratings
     only. It is a re-implementation, NOT Surprise: results differ slightly.

Missing ratings are never treated as zero: training loops over observed ratings only.
Unknown users/items follow Surprise's rule: unknown parts contribute nothing.
"""

import json
from pathlib import Path

import numpy as np

RATING_MIN, RATING_MAX = 1.0, 5.0


class MatrixFactorizationModel:
    def __init__(self, global_mean, user_ids, item_ids, bu, bi, pu, qi, kind, params=None):
        self.global_mean = float(global_mean)
        self.user_ids = np.asarray(user_ids, dtype=np.int64)
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        self.bu, self.bi = np.asarray(bu, float), np.asarray(bi, float)
        self.pu, self.qi = np.asarray(pu, float), np.asarray(qi, float)
        self.kind = kind          # "surprise_svd_recovered" or "numpy_mf"
        self.params = dict(params or {})
        self._u = {int(u): n for n, u in enumerate(self.user_ids)}
        self._i = {int(i): n for n, i in enumerate(self.item_ids)}
        if self.pu.shape != (len(self.user_ids), self.qi.shape[1]) or self.bi.shape != (len(self.item_ids),):
            raise ValueError("Inconsistent model array shapes.")

    # ----- lookup -----
    def knows_user(self, user_id):
        return _as_int(user_id) in self._u

    def knows_item(self, item_id):
        return _as_int(item_id) in self._i

    # ----- prediction -----
    def predict(self, user_id, item_id):
        """Predicted rating (1-5). Unknown user and/or item never raises."""
        u, i = self._u.get(_as_int(user_id)), self._i.get(_as_int(item_id))
        est = self.global_mean
        if u is not None:
            est += self.bu[u]
        if i is not None:
            est += self.bi[i]
        if u is not None and i is not None:
            est += float(self.qi[i] @ self.pu[u])
        return float(np.clip(est, RATING_MIN, RATING_MAX))

    def predict_items(self, user_id, item_ids):
        """Vectorised predictions for one known user. Returns (predictions, known_item_mask)."""
        item_ids = np.asarray(item_ids, dtype=np.int64)
        u = self._u.get(_as_int(user_id))
        idx = np.array([self._i.get(int(x), -1) for x in item_ids])
        known = idx >= 0
        est = np.full(len(item_ids), self.global_mean)
        if u is not None:
            est = est + self.bu[u]
        if known.any():
            est[known] += self.bi[idx[known]]
            if u is not None:
                est[known] += self.qi[idx[known]] @ self.pu[u]
        return np.clip(est, RATING_MIN, RATING_MAX), known

    def fold_in(self, ratings, reg=None):
        """
        Estimate (bu, pu) for a NEW user from a few ratings {item_id: rating}, keeping the item
        side fixed (regularised least squares). Ratings for items the model does not know are
        ignored. Returns (bu, pu, n_used); n_used == 0 means nothing could be used.
        """
        reg = float(self.params.get("reg", 0.05) if reg is None else reg) * 10  # few ratings: shrink more
        rows, targets = [], []
        for item_id, rating in (ratings or {}).items():
            i = self._i.get(_as_int(item_id))
            if i is None or not (RATING_MIN <= float(rating) <= RATING_MAX):
                continue
            rows.append(np.concatenate(([1.0], self.qi[i])))
            targets.append(float(rating) - self.global_mean - self.bi[i])
        if not rows:
            return 0.0, np.zeros(self.qi.shape[1]), 0
        X, y = np.array(rows), np.array(targets)
        A = X.T @ X + reg * np.eye(X.shape[1])
        theta = np.linalg.solve(A, X.T @ y)
        return float(theta[0]), theta[1:], len(rows)

    def predict_for_profile(self, bu, pu, item_ids):
        """Predictions for a folded-in user profile. Returns (predictions, known_item_mask)."""
        item_ids = np.asarray(item_ids, dtype=np.int64)
        idx = np.array([self._i.get(int(x), -1) for x in item_ids])
        known = idx >= 0
        est = np.full(len(item_ids), self.global_mean + bu)
        if known.any():
            est[known] += self.bi[idx[known]] + self.qi[idx[known]] @ pu
        return np.clip(est, RATING_MIN, RATING_MAX), known

    # ----- persistence (NumPy .npz + JSON metadata; no pickle) -----
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({"kind": self.kind, "params": self.params})
        np.savez_compressed(path, global_mean=self.global_mean, user_ids=self.user_ids,
                            item_ids=self.item_ids, bu=self.bu, bi=self.bi, pu=self.pu,
                            qi=self.qi, meta=np.array(meta))
        return path

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                return cls(float(z["global_mean"]), z["user_ids"], z["item_ids"], z["bu"], z["bi"],
                           z["pu"], z["qi"], meta["kind"], meta.get("params"))
        except (KeyError, ValueError, OSError) as error:
            raise ValueError(f"Model file {path.name} is corrupt or incompatible: {error}") from error

    # ----- construction -----
    @classmethod
    def from_surprise_svd(cls, surprise_model):
        """Copy parameters out of a fitted surprise.SVD object."""
        ts = surprise_model.trainset
        users = [int(ts.to_raw_uid(n)) for n in range(ts.n_users)]
        items = [int(ts.to_raw_iid(n)) for n in range(ts.n_items)]
        params = {"n_factors": surprise_model.n_factors, "n_epochs": surprise_model.n_epochs,
                  "lr": surprise_model.lr_pu, "reg": surprise_model.reg_pu,
                  "source": "models/svd_model.pkl (Surprise SVD, optimized)"}
        return cls(ts.global_mean, users, items, surprise_model.bu, surprise_model.bi,
                   surprise_model.pu, surprise_model.qi, "surprise_svd_recovered", params)


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def fit_numpy_mf(train, n_factors=20, n_epochs=30, lr=0.005, reg=0.05, seed=42, init_std=0.1):
    """
    Biased matrix factorisation trained by stochastic gradient descent on OBSERVED ratings
    only (same objective as Surprise SVD). `train` needs User_Id, Place_Id, Place_Ratings.
    """
    if len(train) == 0:
        raise ValueError("Cannot train on an empty ratings table.")
    rng = np.random.default_rng(seed)
    users = np.sort(train["User_Id"].unique())
    items = np.sort(train["Place_Id"].unique())
    u_idx = {int(u): n for n, u in enumerate(users)}
    i_idx = {int(i): n for n, i in enumerate(items)}
    U = train["User_Id"].map(u_idx).to_numpy()
    I = train["Place_Id"].map(i_idx).to_numpy()
    R = train["Place_Ratings"].to_numpy(float)

    mu = float(R.mean())
    bu, bi = np.zeros(len(users)), np.zeros(len(items))
    pu = rng.normal(0, init_std, (len(users), n_factors))
    qi = rng.normal(0, init_std, (len(items), n_factors))

    for _ in range(n_epochs):
        for n in rng.permutation(len(R)):
            u, i = U[n], I[n]
            err = R[n] - (mu + bu[u] + bi[i] + qi[i] @ pu[u])
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            p_old = pu[u].copy()
            pu[u] += lr * (err * qi[i] - reg * pu[u])
            qi[i] += lr * (err * p_old - reg * qi[i])

    params = {"n_factors": n_factors, "n_epochs": n_epochs, "lr": lr, "reg": reg, "seed": seed,
              "source": "NumPy SGD re-implementation (not Surprise)"}
    return MatrixFactorizationModel(mu, users, items, bu, bi, pu, qi, "numpy_mf", params)
