"""Сравнение моделей эмбеддингов на датасете оценки.

Запуск: python scripts/bench_model.py --model <hf-name> --json <file>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.corpus import load_documents  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.index import VectorIndex  # noqa: E402
from src.search import Searcher  # noqa: E402

EVAL_FILE = BASE / "data" / "eval" / "queries.yaml"


def metrics(searcher: Searcher, cases: list[dict], mode: str) -> tuple[float, float]:
    recall_sum = mrr_sum = 0.0
    for case in cases:
        relevant = set(str(item) for item in case.get("relevant", []))
        hits = searcher.search(case["query"], mode=mode, k=10)
        ranking = [hit.doc_id for hit in hits]
        recall_sum += len(set(ranking[:5]) & relevant) / max(len(relevant), 1)
        mrr_sum += next(
            (1.0 / position for position, doc_id in enumerate(ranking, start=1) if doc_id in relevant),
            0.0,
        )
    total = len(cases)
    return recall_sum / total, mrr_sum / total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    cases = yaml.safe_load(EVAL_FILE.read_text(encoding="utf-8"))
    documents = load_documents()

    started = time.time()
    embedder = Embedder(args.model)
    index = VectorIndex.build(documents, embedder)
    build_seconds = time.time() - started

    searcher = Searcher(documents, index=index, embedder=embedder)
    neural_recall, neural_mrr = metrics(searcher, cases, "neural")
    bm25_recall, bm25_mrr = metrics(searcher, cases, "bm25")

    payload = {
        "model": args.model,
        "neural_recall5": round(neural_recall, 3),
        "neural_mrr": round(neural_mrr, 3),
        "bm25_recall5": round(bm25_recall, 3),
        "bm25_mrr": round(bm25_mrr, 3),
        "build_seconds": round(build_seconds, 1),
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
