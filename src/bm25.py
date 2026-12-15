"""BM25 со стеммингом: лексический baseline.

Хорошо находит точные номера статей и термины, плохо — перефразирования.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[а-яёa-z]+|\d+(?:\.\d+)*")

try:
    from py_rust_stemmers import SnowballStemmer

    _stemmer = SnowballStemmer("russian")

    def _stem(token: str) -> str:
        return _stemmer.stem_word(token)

except Exception:  # noqa: BLE001 — без стеммера тоже работоспособно

    def _stem(token: str) -> str:
        return token


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    tokens = TOKEN_RE.findall(text)
    return [_stem(token) if token[0].isalpha() else token for token in tokens]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(text) for text in texts]
        self.n = len(self.docs)
        self.avgdl = sum(len(doc) for doc in self.docs) / max(self.n, 1)
        self.term_freq = [Counter(doc) for doc in self.docs]

        doc_freq: Counter[str] = Counter()
        for doc in self.docs:
            doc_freq.update(set(doc))
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        result: list[float] = []
        for index in range(self.n):
            doc_len = len(self.docs[index])
            score = 0.0
            for term in terms:
                freq = self.term_freq[index].get(term, 0)
                if not freq:
                    continue
                norm = self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + norm)
            result.append(score)
        return result

    def top_k(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.scores(query)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [item for item in ranked[:k] if item[1] > 0]
