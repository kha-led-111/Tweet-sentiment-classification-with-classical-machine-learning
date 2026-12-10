"""Text cleaning for the sentiment140 demo app.

The vectoriser and the LinearSVC were fitted on the output of `preprocess_text`
in the notebook. This module holds a copy of that function.

DO NOT EDIT the function below. It must stay identical to the notebook's copy,
character for character. If this version cleans text differently (an extra
regex, a different stopword filter, lemmatising instead of stemming, a changed
tokenizer), every prediction drifts a little and nothing complains: no error,
no warning, just quietly worse answers. Check the two copies with

    python verify_preprocessing.py <notebook.ipynb>

Source of this copy: cell 8 of Assessment_1_extended-*.ipynb
(the cell that starts with `stop_words = set(stopwords.words('english'))`).
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# The NLTK data preprocess_text needs. word_tokenize needs punkt (and punkt_tab
# on NLTK 3.8.2+), the stopword filter needs the stopwords corpus.
_NLTK_DATA = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
}


def ensure_nltk_data():
    """Download the NLTK data preprocess_text needs, if it is not there yet."""
    missing = []
    for package, resource in _NLTK_DATA.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            missing.append(package)
    for package in missing:
        if not nltk.download(package, quiet=True):
            raise RuntimeError(
                "NLTK data is missing and could not be downloaded (are you "
                "offline?). Run this once, then start the app again:\n\n"
                "    python -m nltk.downloader " + " ".join(_NLTK_DATA)
            )


# Runs on import so the two names below exist. Raises RuntimeError with the
# exact command to run if the data is missing and cannot be fetched.
ensure_nltk_data()

# --------------------------------------------------------------------------
# Everything from here to the end of preprocess_text is copied from the
# notebook. Keep it that way.
# --------------------------------------------------------------------------
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r'\d+', '', text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"&\w+;", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = text.replace("#", " ")
    
    text = text.lower()                                   # lowercase
    tokens = word_tokenize(text)                          # tokenization
    tokens = [t for t in tokens if t.isalpha()]           # remove punctuation and numbers
    # Stopwords 
    filtered_tokens = [w for w in tokens if w not in stop_words or w in ['not', 'no']]
    # Stemming
    normalized_tokens = [stemmer.stem(w) for w in filtered_tokens]
    return " ".join(normalized_tokens)
