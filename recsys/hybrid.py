"""
Hybrid recommender = collaborative + content-based + quality prior, as a weighted blend.

Design (kept simple so it can be explained and defended):

    score(u, i) = w_cf * CF(u, i) + w_cb * CB(u, i) + w_pr * PRIOR(i)        all parts in 0..1

  CF     predicted rating from matrix factorisation, rescaled (r - 1) / 4.
  CB     cosine similarity to the user's profile (places they liked + stated interests),
         min-max scaled over the candidate places.
  PRIOR  the dataset's public rating of the place (0..5 -> 0..1). Missing ratings are
         unavailable; they do not receive an artificial neutral score.

  Weights depend on how much we know about the user (confidence-based):
        w_cf = cf_max * n / (n + cf_halfway)       n = number of ratings the user has
  so a user with many ratings leans on CF, a user with few ratings leans on content, and a
  brand-new user (n = 0) gets w_cf = 0. The rest is split: content_share to CB, the remainder
  to PRIOR. When a part cannot be computed for an item (e.g. Pakistani places have no ratings,
  so no CF) its weight is redistributed to the remaining parts for that item.

Cold start:
  * known user, many ratings   -> "personalised"
  * few ratings supplied       -> CF by fold-in (limited-history user) + content
  * no ratings, interests only -> content (interests) + prior when known
  * nothing at all             -> prior where public ratings exist
  * no usable signals          -> stable catalog order, clearly marked as unranked
Parameters are chosen on a VALIDATION split, never on the test set (see scripts/evaluate.py).
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class HybridParams:
    cf_max: float = 0.6          # largest share CF can ever get
    cf_halfway: float = 20.0     # number of ratings at which CF reaches half of cf_max
    content_share: float = 0.7   # share of the non-CF weight given to content (rest: prior)
    interest_weight: float = 0.6  # weight of stated interests inside the content profile
    like_threshold: float = 4.0  # ratings >= this count as "liked" for the content profile

    @classmethod
    def load(cls, path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(**{k: v for k, v in data.get("params", data).items() if k in cls.__dataclass_fields__})
        except (OSError, json.JSONDecodeError, TypeError):
            return cls()

    def save(self, path, extra=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"params": asdict(self), **(extra or {})}, f, indent=2)


def _minmax(values, mask):
    """Scale values to 0..1 over the masked entries (others get 0). Constant input -> 0."""
    out = np.zeros(len(values))
    if mask.any():
        v = values[mask]
        span = v.max() - v.min()
        out[mask] = (v - v.min()) / span if span > 1e-12 else 0.0
    return out


class HybridRecommender:
    def __init__(self, catalog, ratings, cf_model, content_model, params=None):
        self.catalog = catalog.reset_index(drop=True)
        self.ratings = ratings
        self.cf = cf_model
        self.content = content_model
        self.params = params or HybridParams()
        self.item_ids = self.catalog["item_id"].to_numpy(np.int64)
        rating = self.catalog["rating"].to_numpy(float)
        self.prior_known = ~np.isnan(rating)
        self.prior = np.where(self.prior_known, rating / 5.0, 0.0)
        self._user_cache = {}
        self._by_user = {int(u): g for u, g in ratings.groupby("User_Id")} if ratings is not None else {}

    # ----- helpers -----
    def user_history(self, user_id):
        """{item_id: rating} of a dataset user, empty if unknown."""
        g = self._by_user.get(int(user_id)) if user_id is not None else None
        return dict(zip(g["Place_Id"].astype(int), g["Place_Ratings"])) if g is not None else {}

    def _candidate_mask(self, city, categories, max_price, exclude_ids):
        mask = np.ones(len(self.catalog), bool)
        if city:
            mask &= (self.catalog["city"].str.lower() == str(city).strip().lower()).to_numpy()
        if categories:
            wanted = {c.lower() for c in categories}
            mask &= self.catalog["tags"].apply(lambda tags: bool(wanted & set(tags))).to_numpy()
        if max_price is not None:
            mask &= (self.catalog["price_local"] <= max_price).to_numpy()
        if exclude_ids:
            mask &= ~np.isin(self.item_ids, list(exclude_ids))
        return mask

    def components(self, history, user_id=None, interests=None, use_cf=True, use_cb=True, use_prior=True):
        """
        Raw component arrays for the WHOLE catalog (before filtering):
        returns component values and availability masks for CF, content and public ratings.
        `history` = {item_id: rating} (may be empty).
        """
        p, n = self.params, len(history)
        cf = np.zeros(len(self.catalog)); cf_ok = np.zeros(len(self.catalog), bool)
        state = "prior_only"
        if use_cf and self.cf is not None:
            if user_id is not None and self.cf.knows_user(user_id) and n > 0:
                pred, known = self.cf.predict_items(user_id, self.item_ids)
                cf, cf_ok, state = (pred - 1.0) / 4.0, known, "personalised"
            elif n > 0:
                bu, pu, used = self.cf.fold_in(history)
                if used > 0:
                    pred, known = self.cf.predict_for_profile(bu, pu, self.item_ids)
                    cf, cf_ok, state = (pred - 1.0) / 4.0, known, "limited_history"
        liked = {i: r - 3.0 for i, r in history.items() if r >= p.like_threshold}
        cb, cb_ok = np.zeros(len(self.catalog)), np.zeros(len(self.catalog), bool)
        if use_cb and self.content is not None:
            hv = self.content.history_vector(liked)
            iv = self.content.interest_vector(interests)
            raw = self.content.score_all(hv, iv, p.interest_weight)
            if raw is not None:
                cb, cb_ok = raw, np.ones(len(self.catalog), bool)
                if state == "prior_only":
                    state = "interests_only" if hv is None else "content_only"
        return {"cf": cf, "cf_ok": cf_ok, "cb": cb, "cb_ok": cb_ok,
                "prior": self.prior, "prior_ok": self.prior_known,
                "n": n, "state": state, "use_prior": use_prior}

    def blend(self, comp, mask):
        """Combine components for the masked candidates. Returns (score, cf_n, cb_n, w_cf, w_cb, w_pr)."""
        p, n = self.params, comp["n"]
        cf_n = np.where(comp["cf_ok"], comp["cf"], 0.0)
        cb_n = _minmax(comp["cb"], comp["cb_ok"] & mask)
        base_cf = p.cf_max * n / (n + p.cf_halfway) if n > 0 else 0.0
        w_cf = np.where(comp["cf_ok"], base_cf, 0.0)
        rest = 1.0 - w_cf

        # A component only receives weight when it has a real signal for this item.
        # Normalize the available components below, so a missing public rating gives
        # its share to content/CF instead of creating an artificial neutral prior.
        prior_available = comp["prior_ok"] & comp["use_prior"]
        cb_available = comp["cb_ok"]
        cb_share = np.where(prior_available, p.content_share, 1.0)
        prior_share = np.where(cb_available, 1.0 - p.content_share, 1.0)
        w_cb = np.where(cb_available, rest * cb_share, 0.0)
        w_pr = np.where(prior_available, rest * prior_share, 0.0)
        total = w_cf + w_cb + w_pr
        has_signal = total > 0
        safe_total = np.where(has_signal, total, 1.0)
        w_cf, w_cb, w_pr = w_cf / safe_total, w_cb / safe_total, w_pr / safe_total
        score = w_cf * cf_n + w_cb * cb_n + w_pr * comp["prior"]
        return score, cf_n, cb_n, w_cf, w_cb, w_pr

    # ----- public API -----
    def recommend(self, user_id=None, user_ratings=None, interests=None, city=None, categories=None,
                  max_price=None, k=10, exclude_rated=True, exclude_ids=None):
        """
        Ranked recommendations as a DataFrame. Columns include `score` (0-1), the three
        weighted parts (cf_part, cb_part, prior_part), `mode` and a plain-language `why`.
        `user_ratings` ({item_id: rating}) is for users who are not in the dataset.
        """
        if k < 1:
            raise ValueError("k must be at least 1.")
        if max_price is not None and max_price < 0:
            raise ValueError("max_price cannot be negative.")
        history = self.user_history(user_id)
        for item_id, rating in (user_ratings or {}).items():
            if not 1.0 <= float(rating) <= 5.0:
                raise ValueError(f"Rating for item {item_id} must be between 1 and 5.")
            history[int(item_id)] = float(rating)

        exclude = set(exclude_ids or [])
        if exclude_rated:
            exclude |= set(history)
        mask = self._candidate_mask(city, categories, max_price, exclude)
        comp = self.components(history, user_id, interests)
        score, cf_n, cb_n, w_cf, w_cb, w_pr = self.blend(comp, mask)

        # The model state is global, but a filtered destination may have no usable
        # signal at all (for example, Pakistan has no public ratings or CF data).
        # Do not label such results as "prior_only" or imply they are ranked by quality.
        has_cf = bool((comp["cf_ok"] & mask).any())
        has_cb = bool((comp["cb_ok"] & mask).any())
        has_prior = bool((comp["prior_ok"] & mask).any()) and comp["use_prior"]
        result_state = comp["state"] if (has_cf or has_cb or has_prior) else "catalog_only"

        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return pd.DataFrame(columns=["item_id", "name", "score"])
        idx = idx[np.argsort(-score[idx], kind="stable")][:k]
        out = self.catalog.iloc[idx][["item_id", "name", "city", "country", "category", "tags", "price_local",
                                      "currency", "rating", "duration_min", "duration_estimated",
                                      "setting", "lat", "lon", "description"]].copy()
        out["score"] = score[idx]
        out["cf_part"], out["cb_part"], out["prior_part"] = w_cf[idx] * cf_n[idx], w_cb[idx] * cb_n[idx], w_pr[idx] * comp["prior"][idx]
        out["w_cf"], out["w_cb"], out["w_prior"] = w_cf[idx], w_cb[idx], w_pr[idx]
        out["mode"] = result_state
        out["why"] = [self._explain(comp, interests, history, int(pos), float(w_cf[pos]), float(cf_n[pos]),
                                    result_state)
                      for pos in idx]
        return out.reset_index(drop=True)

    def _explain(self, comp, interests, history, pos, w_cf, cf_n, result_state=None):
        row = self.catalog.iloc[pos]
        reasons = []
        wanted = {i.lower() for i in (interests or [])}
        matched = sorted(wanted & set(row["tags"]))
        if matched:
            reasons.append(f"Your selected interests overlap this place's tags ({', '.join(matched)})")
        if w_cf > 0 and 1 + 4 * cf_n >= 3.5:
            reasons.append(f"users with similar taste are predicted to rate it {1 + 4 * cf_n:.1f}/5")
        liked = [i for i, r in history.items() if r >= self.params.like_threshold]
        if liked and comp["cb_ok"][pos]:
            sims = [(self.content.similarity_matrix()[pos, self.content.position(i)], i)
                    for i in liked if self.content.position(i) is not None and i != row["item_id"]]
            if sims:
                s, best = max(sims)
                if s > 0.05:
                    reasons.append(f"similar to {self.catalog.iloc[self.content.position(best)]['name']}, which you rated highly")
        if self.prior_known[pos] and row["rating"] >= 4.5:
            reasons.append(f"highly rated in the dataset ({row['rating']:.1f}/5)")
        if not reasons:
            state = result_state or comp["state"]
            if state == "catalog_only":
                reasons.append("no rating or preference signal is available; shown in catalog order")
            elif state == "prior_only":
                reasons.append("ranked using available public rating data")
            else:
                reasons.append("related to your profile")
        text = "; ".join(reasons)
        return text[0].upper() + text[1:]
