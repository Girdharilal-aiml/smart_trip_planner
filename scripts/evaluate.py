"""
Evaluate all recommenders on the notebook's held-out TEST split and write reports/.

Models trained on the training split only (the recovered Surprise SVD was trained on exactly
that split; this is checked). Nothing here is tuned on the test set.
Outputs: reports/rating_metrics.csv, reports/ranking_metrics.csv,
         reports/ranking_metrics_limited_history.csv, reports/evaluation_report.md
Usage:  python scripts/evaluate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from recsys import catalog as catalog_mod, data_loader, paths
from recsys.collaborative import MatrixFactorizationModel
from recsys.content_based import load_or_fit
from recsys.evaluation import RELEVANT_THRESHOLD, rating_metrics, ranking_metrics
from recsys.hybrid import HybridParams, HybridRecommender

KS = (5, 10, 20)


def main():
    ratings = data_loader.load_ratings()
    train, test = data_loader.split_ratings(ratings)
    catalog = catalog_mod.build_catalog(ratings=ratings)
    content, how = load_or_fit(catalog, paths.CONTENT_MODEL)
    params = HybridParams.load(paths.HYBRID_PARAMS_JSON)
    svd = MatrixFactorizationModel.load(paths.RECOVERED_SVD_NPZ)
    mf = MatrixFactorizationModel.load(paths.NUMPY_MF_NPZ)
    universe = set(ratings["Place_Id"])
    print(f"content model {how}; params {params}")

    # sanity: the recovered SVD must have been trained on exactly this training split
    assert set(svd.user_ids) == set(train["User_Id"]), "SVD users differ from the training split"
    assert set(svd.item_ids) == set(train["Place_Id"]), "SVD items differ from the training split"

    y = test["Place_Ratings"].to_numpy()
    mu = train["Place_Ratings"].mean()
    item_mean = train.groupby("Place_Id")["Place_Ratings"].mean()
    user_mean = train.groupby("User_Id")["Place_Ratings"].mean()
    train_by_user = {int(u): dict(zip(g["Place_Id"], g["Place_Ratings"])) for u, g in train.groupby("User_Id")}

    hyb_svd = HybridRecommender(catalog, train, svd, content, params)
    hyb_mf = HybridRecommender(catalog, train, mf, content, params)

    # ---------------- rating prediction ----------------
    def cb_pred(u, i):
        hist = train_by_user.get(int(u), {})
        return content.predict_rating(hist, [i], fallback=user_mean.get(u, mu))[0]

    def hybrid_rating(cf_model):
        def f(u, i):
            n = len(train_by_user.get(int(u), {}))
            w = params.cf_max * n / (n + params.cf_halfway) if cf_model.knows_user(u) and cf_model.knows_item(i) else 0.0
            return w * cf_model.predict(u, i) + (1 - w) * cb_pred(u, i)
        return f

    rows = []
    def add(name, fn, note=""):
        m = rating_metrics(y, [fn(r.User_Id, r.Place_Id) for r in test.itertuples()])
        rows.append({"Model": name, **m, "Note": note})
        print(f"  {name:<46} RMSE={m['RMSE']:.4f} MAE={m['MAE']:.4f}")
    print("\nRating prediction (test split):")
    add("Baseline: global mean", lambda u, i: mu, "constant")
    add("Baseline: item mean", lambda u, i: item_mean.get(i, mu))
    add("Baseline: user mean", lambda u, i: user_mean.get(u, mu))
    add("Collaborative: Surprise SVD (optimized, recovered)", svd.predict, "original model, NumPy inference")
    add("Collaborative: NumPy MF (re-implementation)", mf.predict, "NOT Surprise")
    add("Content-based (similarity-weighted own ratings)", cb_pred)
    add("Hybrid (recovered SVD + content)", hybrid_rating(svd))
    add("Hybrid (NumPy MF + content)", hybrid_rating(mf))
    rating_df = pd.DataFrame(rows)
    rating_df.to_csv(paths.REPORTS_DIR / "rating_metrics.csv", index=False)

    # ---------------- ranking ----------------
    pos = {int(i): n for n, i in enumerate(hyb_svd.item_ids)}
    pop = train["Place_Id"].value_counts()
    public_rating = catalog.set_index("item_id")["rating"]
    rng = np.random.default_rng(0)

    def cf_only(model):
        return lambda u, h, c: model.predict_items(u, c)[0]

    def hybrid_fn(h, use_cf=True, use_cb=True, use_prior=True):
        def f(u, hist, cand):
            comp = h.components(hist, u, None, use_cf=use_cf, use_cb=use_cb, use_prior=use_prior)
            mask = np.isin(h.item_ids, cand)
            s = h.blend(comp, mask)[0]
            return np.array([s[pos[int(i)]] for i in cand])
        return f

    def cb_only(u, hist, cand):
        comp = hyb_svd.components(hist, u, None, use_cf=False, use_prior=False)
        s = comp["cb"]
        return np.array([s[pos[int(i)]] for i in cand])

    models = {
        "Baseline: random": lambda u, h, c: rng.random(len(c)),
        "Baseline: most-rated (popularity)": lambda u, h, c: np.array([pop.get(i, 0) for i in c], float),
        "Baseline: public rating": lambda u, h, c: np.array([public_rating.get(i, 0) for i in c], float),
        "Collaborative: Surprise SVD (recovered)": cf_only(svd),
        "Collaborative: NumPy MF": cf_only(mf),
        "Content-based (TF-IDF profile)": cb_only,
        "Hybrid (recovered SVD + content + prior)": hybrid_fn(hyb_svd),
        "Hybrid (NumPy MF + content + prior)": hybrid_fn(hyb_mf),
    }

    def table(protocol, ks, label, wrap=None):
        out = []
        print(f"\nRanking, {label}:")
        for name, fn in models.items():
            fn2 = wrap(fn) if wrap else fn
            res = ranking_metrics(fn2, train, test, universe, ks=ks, protocol=protocol, seed=1)
            for k, m in res.items():
                out.append({"Protocol": protocol, "Model": name, "K": k, "Precision": m["P"], "Recall": m["R"],
                            "F1": m["F1"], "Precision_CI95_low": m["P_lo"], "Precision_CI95_high": m["P_hi"],
                            "Users": m["users"]})
            m10 = res.get(10) or res.get(max(res))
            print(f"  {name:<44} P@{max(res) if 10 not in res else 10}={m10['P']:.4f} R={m10['R']:.4f} F1={m10['F1']:.4f}")
        return pd.DataFrame(out)

    rank_a = table("A", KS, "protocol A (full catalogue)")
    rank_b = table("B", (3,), "protocol B (re-rank held-out items)")
    ranking_df = pd.concat([rank_a, rank_b], ignore_index=True)
    ranking_df.to_csv(paths.REPORTS_DIR / "ranking_metrics.csv", index=False)

    # ---------------- limited-history simulation ----------------
    N_KEEP = 3
    sub_rng = np.random.default_rng(7)
    kept = {}
    for u, h in train_by_user.items():
        ids = list(h)
        chosen = sub_rng.choice(len(ids), min(N_KEEP, len(ids)), replace=False)
        kept[u] = {int(ids[j]): float(h[ids[j]]) for j in chosen}
    reduced = pd.DataFrame([(u, i, r) for u, h in kept.items() for i, r in h.items()],
                           columns=["User_Id", "Place_Id", "Place_Ratings"])

    def limited(fn_factory):
        # users are treated as NEW (user_id=None): only their 3 kept ratings are visible
        def f(u, hist, cand):
            return fn_factory(None, kept[u], cand)
        return f

    limited_models = {
        "Baseline: public rating": lambda u, h, c: np.array([public_rating.get(i, 0) for i in c], float),
        "Content-based (3 ratings)": cb_only,
        "Hybrid (3 ratings, fold-in CF + content + prior)": hybrid_fn(hyb_svd),
    }
    lim_rows = []
    print(f"\nLimited-history simulation ({N_KEEP} ratings per user, protocol A):")
    for name, fn in limited_models.items():
        res = ranking_metrics(limited(fn), reduced, test, universe, ks=(10,), protocol="A", seed=1)[10]
        lim_rows.append({"Model": name, "K": 10, "Precision": res["P"], "Recall": res["R"], "F1": res["F1"],
                         "Precision_CI95_low": res["P_lo"], "Precision_CI95_high": res["P_hi"], "Users": res["users"]})
        print(f"  {name:<50} P@10={res['P']:.4f} R={res['R']:.4f} F1={res['F1']:.4f}")
    lim_df = pd.DataFrame(lim_rows)
    lim_df.to_csv(paths.REPORTS_DIR / "ranking_metrics_limited_history.csv", index=False)

    write_report(rating_df, ranking_df, lim_df, params, len(train), len(test), N_KEEP)
    print(f"\nReports written to {paths.REPORTS_DIR}")


def write_report(rating_df, ranking_df, lim_df, params, n_train, n_test, n_keep):
    recorded = pd.read_csv(paths.ORIGINAL_SVD_RESULTS)
    def md(df, floatfmt="{:.4f}"):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    a = ranking_df[(ranking_df.Protocol == "A") & (ranking_df.K == 10)].copy()
    a["P@10 95% CI"] = a.apply(lambda r: f"[{r.Precision_CI95_low:.4f}, {r.Precision_CI95_high:.4f}]", axis=1)
    a = a[["Model", "Precision", "Recall", "F1", "P@10 95% CI"]].rename(
        columns={"Precision": "P@10", "Recall": "R@10", "F1": "F1@10"})
    b = ranking_df[ranking_df.Protocol == "B"][["Model", "Precision", "Recall", "F1"]].rename(
        columns={"Precision": "P@3", "Recall": "R@3", "F1": "F1@3"})
    other_k = ranking_df[(ranking_df.Protocol == "A") & (ranking_df.K != 10)][["Model", "K", "Precision", "Recall", "F1"]]
    lim = lim_df.copy()
    lim["P@10 95% CI"] = lim.apply(lambda r: f"[{r.Precision_CI95_low:.4f}, {r.Precision_CI95_high:.4f}]", axis=1)
    lim = lim[["Model", "Precision", "Recall", "F1", "P@10 95% CI"]]

    text = f"""# Evaluation report (generated by `scripts/evaluate.py`)

All numbers below were computed by running the code in this repository. Nothing is hand-edited.

## Setup
- Split: notebook split (`train_test_split`, test_size=0.2, random_state=42): {n_train} train / {n_test} test ratings.
- Hybrid parameters (chosen on a validation split of the *training* data, not on test): `{params}`.
- Relevant item for ranking metrics = held-out test rating >= {RELEVANT_THRESHOLD:g}. See `recsys/evaluation.py` for protocols.
- The recovered SVD is the original Surprise model; its parameters were copied to NumPy and verified to
  reproduce `data/processed/svd_evaluation.csv` exactly.

## Previously recorded results (from `data/processed/svd_evaluation.csv`, unchanged)
{md(recorded)}

## Rating prediction (test split)
{md(rating_df)}

## Ranking, protocol A: full catalogue, K=10 (users with a relevant test item)
{md(a)}

Other K (protocol A):

{md(other_k)}

## Ranking, protocol B: re-rank each user's held-out items, K=3
{md(b)}

## Limited-history simulation: only {n_keep} ratings per user visible (new-user setting), protocol A, K=10
{md(lim)}

## How to read these results (honest interpretation)
1. In rating prediction, the constant *global mean* is as good as or better than every learned model.
   The data's ratings show almost no per-user or per-item structure (e.g. the public `Rating` column has
   about zero correlation with the users' ratings, and the rating distribution is nearly uniform). This is
   a property of the dataset, not a bug: there is little signal for collaborative filtering to learn.
2. Protocol A numbers are very small because each user has only ~6 held-out ratings among ~400 candidate
   places, and unrated places count as not relevant. Compare models using the confidence intervals; where
   intervals overlap, no model is reliably better.
3. The hybrid is justified by *design* (it works for new users, respects interests, filters by city/price)
   rather than by a large accuracy gain on this dataset.
"""
    (paths.REPORTS_DIR / "evaluation_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
