import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords

# Ensure required NLTK corpora (runs once; safe if already present)
try:
    _ = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

PUNCT_TABLE = str.maketrans("", "", string.punctuation)
STOPWORDS = set(stopwords.words("english"))

def basic_clean(text: str) -> str:
    """
    Lowercase, remove punctuation, collapse whitespace, simple URL/user cleanup.
    Keep it ML-friendly; lemmatization is optional and omitted for speed/offline.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)         # URLs
    text = re.sub(r"@\w+|#\w+", " ", text)                # mentions/hashtags
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\d+", " ", text)                      # remove digits
    text = " ".join(token for token in text.split() if token not in STOPWORDS)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def batch_clean(texts: List[str]) -> List[str]:
    return [basic_clean(t) for t in texts]
