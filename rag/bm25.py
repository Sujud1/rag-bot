"""BM25 keyword search, written from scratch (about 40 lines of logic).

Embeddings match MEANING but are fuzzy about exact words: names, numbers
and rare terms ("GPT Tutor", "Bonferroni", "1,000") can get lost. BM25 is
the classic search-engine formula that rewards exactly those: a chunk scores
high when it contains the query's words, especially RARE words, and
especially when the chunk is short.

For each query word w found in chunk d:

    idf(w)   = ln(1 + (N - df + 0.5) / (df + 0.5))       rare words count more
    tf part  = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

- tf = how often w occurs in d. The k1 term makes repeats count less and
  less (the 10th "learning" adds little).
- b = how much long chunks are penalised (they contain more words by chance).

score(d) = sum over query words of idf * tf part.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Very common English words carry no topic information.
STOPWORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i if in "
    "into is it its me my of on or our so that the their them then there these they "
    "this to was we were what when where which who whom why will with would you your "
    "about also any not no than".split()
)
_WORD = re.compile(r"\w+", re.UNICODE)
_THOUSANDS = re.compile(r"(\d),(\d{3})\b")


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus stopwords, with a light plural fold (results -> result)."""
    tokens = []
    text = _THOUSANDS.sub(r"\1\2", text.lower())  # "1,000" and "1000" match
    for w in _WORD.findall(text):
        if w in STOPWORDS or (len(w) < 2 and not w.isdigit()):
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    return tokens


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if len(self.docs) else 0.0
        df = Counter(w for d in self.docs for w in d)  # chunks containing each word
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        """One BM25 score per chunk (0 = shares no query word)."""
        out = np.zeros(len(self.docs), dtype=np.float32)
        if not self.docs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg_len, 1e-9))
        for w in set(tokenize(query)):
            if w not in self.idf:
                continue
            tf = np.array([d.get(w, 0) for d in self.docs], dtype=np.float32)
            out += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
        return out
