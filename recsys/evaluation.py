"""
Evaluation helpers: rating error (RMSE, MAE) and ranking quality (Precision/Recall/F1 @K).

ASSUMPTIONS (also written into README and the generated report):
  * Relevant item = a held-out TEST rating >= RELEVANT_THRESHOLD (4.0 on the 1-5 scale).
  * Protocol A "full catalogue": for each user, rank every attraction in the rating data that
    the user did NOT rate in training, and count hits among the top K. Attractions the user
    never rated are counted as not relevant, although some might have been liked. This is
    pessimistic, so absolute numbers are small; compare MODELS, not numbers against 1.0.
  * Protocol B "re-rank held-out items": rank only the user's own held-out rated items.
    The random baseline then equals the share of relevant items, which makes differences easier
    to read when data is this sparse.
  * Users without any relevant test item are skipped. Metrics are averaged over users.
  * Confidence intervals: bootstrap over users (2000 resamples, 95%).
"""

import numpy as np

RELEVANT_THRESHOLD = 4.0
DEFAULT_KS = (5, 10, 20)


def rating_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    err = y_pred - y_true
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}


def precision_recall_f1(ranked_ids, relevant_ids, k):
    hits = len(set(ranked_ids[:k]) & set(relevant_ids))
    precision = hits / k
    recall = hits / len(relevant_ids) if relevant_ids else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1


def _bootstrap_ci(values, rng, n=2000):
    values = np.asarray(values, float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ranking_metrics(score_fn, train, test, universe_ids, ks=DEFAULT_KS, protocol="A", seed=0,
                    threshold=RELEVANT_THRESHOLD):
    """
    score_fn(user_id, train_history, candidate_ids) -> array of scores (higher = better).
    `train_history` is {item_id: rating} from TRAIN only. Returns {K: {P, R, F1, P_ci}}.
    """
    rng = np.random.default_rng(seed)
    train_by_user = {int(u): dict(zip(g["Place_Id"], g["Place_Ratings"])) for u, g in train.groupby("User_Id")}
    universe = np.asarray(sorted(universe_ids), dtype=np.int64)
    per_user = {k: [] for k in ks}

    for user_id, group in test.groupby("User_Id"):
        relevant = set(group.loc[group["Place_Ratings"] >= threshold, "Place_Id"].astype(int))
        if not relevant:
            continue
        history = train_by_user.get(int(user_id), {})
        if protocol == "A":
            cand = universe[~np.isin(universe, list(history))]
        else:
            cand = group["Place_Id"].to_numpy(np.int64)
        scores = np.asarray(score_fn(int(user_id), history, cand), float)
        ranked = cand[np.argsort(-scores, kind="stable")].tolist()
        for k in ks:
            if protocol == "B" and k > len(cand):
                continue
            per_user[k].append(precision_recall_f1(ranked, relevant, k))

    out = {}
    for k, rows in per_user.items():
        if not rows:
            continue
        arr = np.array(rows)
        lo, hi = _bootstrap_ci(arr[:, 0], rng)
        out[k] = {"P": arr[:, 0].mean(), "R": arr[:, 1].mean(), "F1": arr[:, 2].mean(),
                  "P_lo": lo, "P_hi": hi, "users": len(rows)}
    return out
