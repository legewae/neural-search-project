"""Сборка нейронного индекса по корпусу.

Запуск: python scripts/build_index.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.corpus import load_documents  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.index import VectorIndex  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    documents = load_documents()
    print(f"документов: {len(documents)}")
    started = time.time()
    embedder = Embedder()
    print(f"модель: {embedder.model_name}")
    index = VectorIndex.build(documents, embedder)
    index.save()
    print(
        f"векторов: {len(index.doc_ids)} (документов {len(documents)}), "
        f"размерность: {index.vectors.shape[1]}"
    )
    print(f"время: {time.time() - started:.1f} c")
    return 0


if __name__ == "__main__":
    sys.exit(main())
