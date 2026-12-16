"""Регрессионные проверки поиска.

Запуск: python scripts/test_regression.py
Проверяет, что эталонные документы попадают в топ-5 для ключевых запросов
и что общие метрики на датасете оценки не ниже порогов.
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

# Запрос → какие документы считаются правильным ответом (нужен хотя бы один в топ-5).
CASES = [
    ("украл шоколадку в магазине 1", {"koap-7-27", "guide-theft-or-petty"}, "hybrid"),
    ("украл шоколадку в магазине", {"koap-7-27", "guide-theft-or-petty"}, "hybrid"),
    ("украл шоколадку за 300 рублей", {"koap-7-27", "guide-theft-or-petty"}, "hybrid"),
    ("украл телефон в магазине за 15 тысяч", {"uk-158", "guide-theft-or-petty"}, "hybrid"),
    ("попал в дтп погиб человек", {"uk-264", "guide-fatal-accident"}, "hybrid"),
    ("пьяный за рулём второй раз", {"uk-264-1", "guide-drunk-driving"}, "hybrid"),
    ("ударил соседа, побои", {"koap-6-1-1", "guide-battery"}, "hybrid"),
    ("не заплатил штраф", {"koap-20-25", "guide-unpaid-fine"}, "hybrid"),
    ("264 ч 3", {"uk-264"}, "hybrid"),
    ("20.25 КоАП", {"koap-20-25"}, "hybrid"),
    ("что такое крупный размер", {"term-krupny-razmer"}, "hybrid"),
    ("украл шоколадку в магазине 1", {"koap-7-27", "guide-theft-or-petty"}, "neural"),
    ("украл шоколадку в магазине 1", {"koap-7-27", "guide-theft-or-petty"}, "bm25"),
    ("стащил шоколадку", {"koap-7-27", "guide-theft-or-petty"}, "hybrid"),
    ("отобрал телефон на улице", {"uk-161", "guide-robbery"}, "hybrid"),
    ("напал с ножом", {"uk-162", "guide-robbery"}, "hybrid"),
    ("нашли наркотики", {"uk-228", "guide-drugs"}, "hybrid"),
    ("продал наркотики", {"uk-228-1", "guide-drugs"}, "hybrid"),
    ("ударил полицейского", {"uk-318", "guide-authority-violence"}, "hybrid"),
    ("оскорбил полицейского", {"uk-319", "guide-authority-violence"}, "hybrid"),
    ("не платит алименты", {"uk-157"}, "hybrid"),
    ("угнал машину", {"uk-166"}, "hybrid"),
    ("пьяный за рулем", {"koap-12-8", "guide-drunk-driving"}, "hybrid"),
    ("мошенники обманули", {"uk-159", "guide-fraud"}, "hybrid"),
    ("угрожал убийством", {"uk-119", "guide-threat"}, "hybrid"),
    ("сломал чужую машину", {"uk-167", "uk-168"}, "hybrid"),
]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    documents = load_documents()
    searcher = Searcher(documents, index=VectorIndex.load(), embedder=Embedder())
    failures: list[str] = []

    for query, expected, mode in CASES:
        hits = searcher.search(query, mode=mode, k=5)
        found = [hit.doc_id for hit in hits]
        ok = bool(expected & set(found))
        print(("OK  " if ok else "FAIL") + f" [{mode:<6}] {query} -> {found}")
        if not ok:
            failures.append(f"{mode}: {query} (ожидались {sorted(expected)})")

    cases = yaml.safe_load(EVAL_FILE.read_text(encoding="utf-8"))
    recall = mrr = 0.0
    for case in cases:
        relevant = set(map(str, case.get("relevant", [])))
        hits = searcher.search(case["query"], mode="hybrid", k=10)
        ranking = [hit.doc_id for hit in hits]
        recall += len(set(ranking[:5]) & relevant) / max(len(relevant), 1)
        mrr += next(
            (1.0 / rank for rank, doc_id in enumerate(ranking, start=1) if doc_id in relevant),
            0.0,
        )
    recall /= len(cases)
    mrr /= len(cases)
    print(f"\nhybrid на датасете ({len(cases)} запросов): recall@5={recall:.3f} MRR={mrr:.3f}")
    if recall < 0.80 or mrr < 0.75:
        failures.append(f"метрики ниже порога: recall={recall:.3f} mrr={mrr:.3f}")

    if failures:
        print("\nПРОВАЛЫ:")
        for item in failures:
            print(" -", item)
        return 1
    print("\nвсе проверки прошли")
    return 0


if __name__ == "__main__":
    sys.exit(main())
