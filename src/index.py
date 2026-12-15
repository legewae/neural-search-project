"""Векторный индекс: один вектор на документ (статья, разбор, термин)."""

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
    def __init__(self, doc_ids: list[str], vectors: np.ndarray) -> None:
        self.doc_ids = list(doc_ids)
        self.vectors = _normalize(np.asarray(vectors, dtype=np.float32))

    @classmethod
    def build(cls, documents, embedder) -> "VectorIndex":
        vectors = embedder.embed_passages([document.text for document in documents])
        return cls([document.id for document in documents], vectors)

    def search(self, query_vector: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        query = np.asarray(query_vector, dtype=np.float32).ravel()
        query = query / max(float(np.linalg.norm(query)), 1e-9)
        scores = self.vectors @ query
        order = np.argsort(-scores)[:k]
        return [(self.doc_ids[int(index)], float(scores[int(index)])) for index in order]

    def save(self, directory: Path = ARTIFACTS_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        (directory / "meta.json").write_text(
            json.dumps({"doc_ids": self.doc_ids}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path = ARTIFACTS_DIR) -> "VectorIndex":
        vectors = np.load(directory / "vectors.npz")["vectors"]
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(meta["doc_ids"], vectors)
