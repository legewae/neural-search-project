"""Оценка поиска: neural, bm25, hybrid на датасете запросов.

Запуск: python scripts/evaluate.py
Отчёт пишется в artifacts/eval.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.corpus import load_documents  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.index import VectorIndex  # noqa: E402
from src.search import Searcher  # noqa: E402

EVAL_FILE = BASE / "data" / "eval" / "queries.yaml"
REPORT_FILE = BASE / "artifacts" / "eval.md"
MODES = ("neural", "bm25", "hybrid")


def evaluate(searcher: Searcher, cases: list[dict]) -> dict:
    result: dict[str, dict] = {}
    for mode in MODES:
        rows = []
        for case in cases:
            relevant = set(str(item) for item in case.get("relevant", []))
            hits = searcher.search(case["query"], mode=mode, k=10)
            ranking = [hit.doc_id for hit in hits]
            found = len(set(ranking[:5]) & relevant) / max(len(relevant), 1)
            rr = next(
                (1.0 / position for position, doc_id in enumerate(ranking, start=1) if doc_id in relevant),
                0.0,
            )
            rows.append(
                {
                    "query": case["query"],
                    "type": case.get("type", "other"),
                    "relevant": sorted(relevant),
                    "ranking": ranking,
                    "recall": found,
                    "rr": rr,
                }
            )
        result[mode] = rows
    return result


def summarize(rows: list[dict]) -> tuple[float, float]:
    return (
        sum(row["recall"] for row in rows) / max(len(rows), 1),
        sum(row["rr"] for row in rows) / max(len(rows), 1),
    )


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    cases = yaml.safe_load(EVAL_FILE.read_text(encoding="utf-8"))
    documents = load_documents()
    index = VectorIndex.load()
    searcher = Searcher(documents, index=index, embedder=Embedder())
    results = evaluate(searcher, cases)

    types = sorted({case.get("type", "other") for case in cases})
    lines = [
        "# Оценка поиска",
        "",
        f"Запросов: {len(cases)}. Метрики на уровне документов, top-5 для recall.",
        "",
        "## Итог",
        "",
        "| метод | recall@5 | MRR |",
        "|---|---|---|",
    ]
    for mode in MODES:
        recall, mrr = summarize(results[mode])
        lines.append(f"| {mode} | {recall:.3f} | {mrr:.3f} |")
        print(f"{mode:<8} recall@5={recall:.3f}  MRR={mrr:.3f}")

    lines += ["", "## По типам запросов", "", "| тип | метод | recall@5 | MRR |", "|---|---|---|---|"]
    for kind in types:
        for mode in MODES:
            subset = [row for row in results[mode] if row["type"] == kind]
            recall, mrr = summarize(subset)
            lines.append(f"| {kind} | {mode} | {recall:.3f} | {mrr:.3f} |")

    lines += [
        "",
        "## По каждому запросу",
        "",
        "| запрос | тип | эталон | neural: топ-1 | bm25: топ-1 | hybrid: топ-1 |",
        "|---|---|---|---|---|---|",
    ]
    for position, case in enumerate(cases):
        cells = []
        for mode in MODES:
            row = results[mode][position]
            top = row["ranking"][0] if row["ranking"] else "—"
            cells.append(f"`{top}`")
        lines.append(
            f"| {case['query']} | {case.get('type', '')} | "
            f"`{','.join(results['hybrid'][position]['relevant'])}` | "
            + " | ".join(cells)
            + " |"
        )

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nотчёт: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
