"""Эмбеддинги e5-large через ONNX (fastembed).

Кэш модели лежит внутри проекта, чтобы не зависеть от профиля пользователя.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

os.environ.setdefault("HF_HOME", str(BASE / ".hf_cache"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(BASE / "fastembed_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
from fastembed import TextEmbedding  # noqa: E402

# Выбор модели зафиксирован в docs/model-comparison.md:
# e5-large лучше всех различает русские юридические формулировки,
# окно 512 токенов вмещает статью, префиксы query/passage ставит fastembed.
DEFAULT_MODEL = "intfloat/multilingual-e5-large"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        method = getattr(self._model, "passage_embed", None) or self._model.embed
        vectors = [np.asarray(vector, dtype=np.float32) for vector in method(list(texts))]
        return np.vstack(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        method = getattr(self._model, "query_embed", None) or self._model.embed
        return np.asarray(next(iter(method([text]))), dtype=np.float32)
