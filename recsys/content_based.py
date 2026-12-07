"""
Content-based filtering: TF-IDF + cosine similarity.

Each attraction becomes one text document built from its name, English category
terms, tags, city and description (see make_document). TF-IDF turns documents into
vectors; cosine similarity measures how alike two attractions are, or how well an
attraction matches a user profile (liked places and/or stated interests).
Noisy columns (price, coordinates, rating) are NOT part of the text.
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.text_processing import CATEGORY_TERMS, expand_interests, preprocess_text


class ModelCompatibilityError(Exception):
    """A saved model was made with different data or library versions."""


def make_document(row):
    """Text used to describe one attraction. The name is repeated to give it more weight."""
    terms = " ".join(CATEGORY_TERMS.get(t, t) for t in row["tags"])
    raw = f"{row['name']} {row['name']} {terms} {' '.join(row['tags'])} {row['city']} {row['description']}"
    return preprocess_text(raw)


def catalog_fingerprint(catalog):
    """Short hash of what the content model depends on, to detect stale saved models."""
    h = hashlib.sha256()
    # Hash the exact normalized text fed to TF-IDF, not merely the description length.
    # This detects same-length text edits as well as changes to names, cities or tags.
    h.update(b"tfidf-document-input-v2\0")
    for _, row in catalog.iterrows():
        h.update(str(int(row["item_id"])).encode("utf-8"))
        h.update(b"\0")
        h.update(make_document(row).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


class ContentBasedRecommender:
    def __init__(self, catalog, vectorizer, matrix):
        self.catalog = catalog.reset_index(drop=True)
        self.vectorizer = vectorizer
        self.matrix = matrix                                   # L2-normalised TF-IDF (n_items x n_terms)
        self.item_ids = self.catalog["item_id"].to_numpy(np.int64)
        self._pos = {int(i): n for n, i in enumerate(self.item_ids)}
        self._sim = None

    @classmethod
    def fit(cls, catalog):
        if len(catalog) == 0:
            raise ValueError("Cannot fit the content model on an empty catalog.")
        docs = [make_document(r) for _, r in catalog.iterrows()]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, norm="l2")
        matrix = vectorizer.fit_transform(docs)
        return cls(catalog, vectorizer, matrix)

    # ----- similarity -----
    def similarity_matrix(self):
        """Item-to-item cosine similarity (cached). Rows/columns follow catalog order."""
        if self._sim is None:
            self._sim = (self.matrix @ self.matrix.T).toarray()
        return self._sim

    def position(self, item_id):
        return self._pos.get(int(item_id))

    def similar_items(self, item_id, k=10, city=None):
        """The k attractions most similar to `item_id` (never the item itself)."""
        pos = self.position(item_id)
        if pos is None:
            raise KeyError(f"Unknown attraction id: {item_id}")
        sims = self.similarity_matrix()[pos].copy()
        sims[pos] = -1.0
        if city:
            sims[(self.catalog["city"].str.lower() != city.lower()).to_numpy()] = -1.0
        order = np.argsort(-sims)[:k]
        out = self.catalog.iloc[order][["item_id", "name", "city", "category"]].copy()
        out["similarity"] = sims[order]
        return out[out["similarity"] > 0].reset_index(drop=True)

    # ----- user profile scoring -----
    def interest_vector(self, interests):
        text = expand_interests(interests)
        if not text:
            return None
        vec = self.vectorizer.transform([text])
        return vec if vec.nnz else None

    def history_vector(self, liked):
        """Weighted average of liked items' vectors. `liked` is {item_id: weight>0}."""
        rows, weights = [], []
        for item_id, w in (liked or {}).items():
            pos = self.position(item_id)
            if pos is not None and w > 0:
                rows.append(pos)
                weights.append(float(w))
        if not rows:
            return None
        vec = self.matrix[rows].multiply(np.array(weights)[:, None]).sum(axis=0)
        vec = np.asarray(vec).ravel()
        return normalize(vec.reshape(1, -1)) if vec.any() else None

    def score_all(self, history_vec=None, interest_vec=None, interest_weight=0.6):
        """
        Cosine similarity of every attraction to the profile (0..1), or None if there is
        no profile at all. With both parts, interests get `interest_weight` of the profile.
        """
        parts = []
        if history_vec is not None:
            parts.append((1.0 - interest_weight if interest_vec is not None else 1.0, history_vec))
        if interest_vec is not None:
            parts.append((interest_weight if history_vec is not None else 1.0, interest_vec))
        if not parts:
            return None
        profile = sum(w * (v.toarray() if hasattr(v, "toarray") else np.asarray(v)) for w, v in parts)
        profile = normalize(np.asarray(profile).reshape(1, -1))
        return np.asarray(self.matrix @ profile.T).ravel()

    def predict_rating(self, user_ratings, item_ids, fallback, neighbours=20, shrink=2.0):
        """
        Rating prediction from content: similarity-weighted mean of the user's own ratings,
        shrunk toward `fallback` (e.g. the user's mean) when similarities are weak.
        `user_ratings` is {item_id: rating}. Returns an array aligned with item_ids.
        """
        sim = self.similarity_matrix()
        rated = [(self.position(i), r) for i, r in user_ratings.items() if self.position(i) is not None]
        out = np.full(len(item_ids), float(fallback))
        if not rated:
            return out
        pos_r = np.array([p for p, _ in rated])
        vals = np.array([r for _, r in rated], float)
        for n, item_id in enumerate(item_ids):
            p = self.position(item_id)
            if p is None:
                continue
            s = sim[p, pos_r].copy()
            s[pos_r == p] = 0.0                     # never use the item's own rating
            top = np.argsort(-s)[:neighbours]
            num, den = float((s[top] * vals[top]).sum()), float(s[top].sum())
            out[n] = (num + shrink * fallback) / (den + shrink)
        return np.clip(out, 1.0, 5.0)

    # ----- persistence -----
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "matrix": self.matrix, "item_ids": self.item_ids,
                     "fingerprint": catalog_fingerprint(self.catalog), "sklearn": sklearn.__version__}, path)
        return path

    @classmethod
    def load(cls, path, catalog):
        """Load a saved model; raises ModelCompatibilityError when it no longer matches."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        try:
            data = joblib.load(path)
        except Exception as error:
            raise ModelCompatibilityError(f"Could not read {path.name}: {error}") from error
        if data.get("sklearn") != sklearn.__version__:
            raise ModelCompatibilityError(
                f"{path.name} was saved with scikit-learn {data.get('sklearn')}, this is {sklearn.__version__}.")
        if data.get("fingerprint") != catalog_fingerprint(catalog):
            raise ModelCompatibilityError(f"{path.name} was built from a different catalog.")
        return cls(catalog, data["vectorizer"], data["matrix"])


def load_or_fit(catalog, path):
    """Load a compatible saved model, otherwise refit and persist the replacement."""
    try:
        return ContentBasedRecommender.load(path, catalog), "loaded"
    except (FileNotFoundError, ModelCompatibilityError):
        model = ContentBasedRecommender.fit(catalog)
        model.save(path)
        return model, "refit"
