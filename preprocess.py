"""
preprocess.py
-------------
Text cleaning shared by the training notebook AND the Streamlit app.

Why a separate file? The model was trained on *cleaned* text, so every new
tweet must be cleaned in exactly the same way before prediction. Keeping one
copy of the logic guarantees training and deployment never disagree.

Pipeline:  raw tweet -> basic_clean -> tokenize -> remove stopwords -> lemmatize
"""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk_data():
    """Download the NLTK resources we need (only if missing)."""
    for pkg, path in (("stopwords", "corpora/stopwords"),
                      ("wordnet", "corpora/wordnet")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk_data()

# Negation / intensity words flip or change sentiment ("not good", "very late"),
# so we KEEP them even though NLTK lists them as stopwords.
KEEP_WORDS = {"no", "nor", "not", "never", "but", "very"}
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS

_lemmatizer = WordNetLemmatizer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
TOKEN_RE = re.compile(r"[a-z]+")


def basic_clean(text):
    """Lowercase; remove URLs, @mentions; keep hashtag words; strip symbols."""
    text = str(text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")   # curly apostrophes
    text = URL_RE.sub(" ", text)                                  # links
    text = MENTION_RE.sub(" ", text)                              # @AmericanAir
    text = HASHTAG_RE.sub(r" \1 ", text)                          # #delayed -> delayed
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\b", " not", text)                         # didn't -> did not
    text = re.sub(r"[^a-z\s]", " ", text)                         # digits, emojis, punctuation
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    """Split a cleaned string into word tokens."""
    return TOKEN_RE.findall(text)


def remove_stopwords(tokens):
    """Drop stopwords and single-letter tokens (keeps negations)."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def lemmatize(tokens):
    """Reduce words to their base form: delayed -> delay, flights -> flight."""
    return [_lemmatizer.lemmatize(_lemmatizer.lemmatize(t, pos="v")) for t in tokens]


def clean_text(text):
    """Full pipeline: returns the cleaned tweet as a single string."""
    tokens = tokenize(basic_clean(text))
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


if __name__ == "__main__":
    demo = "@united my flight was DELAYED 3 hours!!! Didn't get any help :( https://t.co/abc #worstairline"
    print("RAW  :", demo)
    print("CLEAN:", clean_text(demo))
