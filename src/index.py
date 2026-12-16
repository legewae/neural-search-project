"""Векторный индекс.

Один документ может иметь несколько векторов: основной текст и отдельные
алиасы (бытовые поисковые фразы). При поиске по документу берётся максимум
по его векторам.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE / "artifacts"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


class VectorIndex:
    def __init__(
        self, doc_ids: list[str], vectors: np.ndarray, main_count: int | None = None
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.vectors = _normalize(np.asarray(vectors, dtype=np.float32))
        self.main_count = len(self.doc_ids) if main_count is None else main_count
        self.alias_penalty = 0.0

    @classmethod
    def build(cls, documents, embedder) -> "VectorIndex":
        doc_ids: list[str] = []
        vectors: list[np.ndarray] = []

        main_vectors = embedder.embed_passages([document.text for document in documents])
        for document, vector in zip(documents, main_vectors):
            doc_ids.append(document.id)
            vectors.append(vector)

        alias_doc_ids: list[str] = []
        alias_texts: list[str] = []
        for document in documents:
            for alias in document.meta.get("aliases") or []:
                alias_doc_ids.append(document.id)
                alias_texts.append(str(alias))

        if alias_texts:
            alias_vectors = embedder.embed_passages(alias_texts)
            doc_ids.extend(alias_doc_ids)
            vectors.extend(alias_vectors)

        return cls(doc_ids, np.vstack(vectors), main_count=len(documents))

    def search(self, query_vector: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        query = np.asarray(query_vector, dtype=np.float32).ravel()
        query = query / max(float(np.linalg.norm(query)), 1e-9)
        scores = self.vectors @ query
        if self.alias_penalty:
            scores = scores.copy()
            scores[self.main_count :] -= self.alias_penalty
        order = np.argsort(-scores)
        best: dict[str, float] = {}
        for index in order:
            doc_id = self.doc_ids[int(index)]
            if doc_id in best:
                continue
            best[doc_id] = float(scores[int(index)])
            if len(best) >= k:
                break
        return list(best.items())

    def save(self, directory: Path = ARTIFACTS_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        (directory / "meta.json").write_text(
            json.dumps(
                {"doc_ids": self.doc_ids, "main_count": self.main_count},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path = ARTIFACTS_DIR) -> "VectorIndex":
        vectors = np.load(directory / "vectors.npz")["vectors"]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        main_count = meta.get("main_count", len(set(meta["doc_ids"])))
        return cls(meta["doc_ids"], vectors, main_count=main_count)
