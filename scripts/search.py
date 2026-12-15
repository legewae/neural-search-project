"""Поиск из командной строки.

Примеры:
    python scripts/search.py "попал в дтп погиб человек"
    python scripts/search.py "264 ч 3" --mode bm25
    python scripts/search.py "кража" --code uk --article 158
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.corpus import load_documents  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.index import VectorIndex  # noqa: E402
from src.search import Searcher  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    parser = argparse.ArgumentParser(description="Поиск по корпусу норм")
    parser.add_argument("query", help="текст запроса")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=["neural", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--code", help="uk или koap")
    parser.add_argument("--article", help="номер статьи, например 264")
    args = parser.parse_args()

    documents = load_documents()
    index = VectorIndex.load()
    embedder = Embedder()
    searcher = Searcher(documents, index=index, embedder=embedder)
    hits = searcher.search(
        args.query, mode=args.mode, k=args.k, code=args.code, article=args.article
    )

    print(f"\nЗапрос: {args.query}\nРежим: {args.mode}\n")
    if not hits:
        print("Ничего не найдено.")
        return 0
    for position, hit in enumerate(hits, start=1):
        print(f"{position}. [{hit.score:.3f}] {hit.title}")
        print(f"   {hit.snippet}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
