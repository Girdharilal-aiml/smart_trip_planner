"""
Text preprocessing for the content-based model.

The attraction descriptions are mostly in Indonesian, while interests typed by
the user are in English. To bridge this, each attraction's text also receives a
few English "category terms" (see CATEGORY_TERMS), and a user's interests are
expanded with the same terms before comparing.

We deliberately do not use stemming: no reliable Indonesian stemmer is a
dependency of this project, and an unexplained black box is hard to defend.
"""

import re

# Small, readable stop-word lists (English + Indonesian). Not exhaustive.
ENGLISH_STOPWORDS = frozenset("""
a an and are as at be but by for from has have in is it its of on or that the this to was were with
""".split())
INDONESIAN_STOPWORDS = frozenset("""
yang dan di ke dari pada untuk dengan ini itu atau juga adalah ada dalam oleh akan sebagai para
karena sudah telah dapat bisa serta lebih sangat tersebut antara agar saat hingga sampai atas
bagi mereka kami kita anda nya pun lagi masih seperti setiap banyak berbagai
""".split())
STOPWORDS = ENGLISH_STOPWORDS | INDONESIAN_STOPWORDS

# English terms that describe each interest/category. Used both inside attraction
# documents and to expand the user's interests into a query.
CATEGORY_TERMS = {
    "culture": "culture cultural heritage tradition museum art",
    "history": "history historical heritage monument museum",
    "nature": "nature natural outdoor park mountain forest scenery",
    "marine": "marine beach sea island coast water",
    "entertainment": "entertainment amusement fun park family rides",
    "religious": "religious worship mosque church temple spiritual",
    "shopping": "shopping market mall retail",
    "family": "family kids children park",
    "food": "food dining restaurant cuisine street",
    "art": "art gallery museum creative",
    "architecture": "architecture building design historic",
    "relaxation": "relaxation relax calm scenic quiet",
    "adventure": "adventure hiking trail trek active",
    "fashion": "fashion clothing shopping",
}

_NON_LETTERS = re.compile(r"[^a-z\s]")
_URL = re.compile(r"https?://\S+|www\.\S+")


def preprocess_text(text):
    """Lowercase, drop URLs/digits/punctuation, remove stop-words and 1-2 letter tokens."""
    if text is None:
        return ""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _NON_LETTERS.sub(" ", text)
    return " ".join(t for t in text.split() if len(t) > 2 and t not in STOPWORDS)


def expand_interests(interests):
    """Turn interests like ['culture', 'food'] into query text with related English terms."""
    parts = []
    for interest in interests or []:
        key = str(interest).strip().lower()
        if key:
            parts.append(CATEGORY_TERMS.get(key, key))
    return preprocess_text(" ".join(parts))
