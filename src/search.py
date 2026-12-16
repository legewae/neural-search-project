"""Поиск: нейронный, BM25 и гибридный (RRF)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .bm25 import BM25
from .chunking import build_chunks
from .corpus import Document
from .expand import expand_query

NUMBER_WORDS = {"ст", "статья", "ук", "коап", "рф", "ч", "часть", "кодекс", "кодекса"}


def is_number_query(query: str) -> bool:
    """Запрос-номер: «264 ч 3», «12.36.1», «ст. 158 УК»."""
    if not any(char.isdigit() for char in query):
        return False
    for token in re.findall(r"[а-яёa-z]+|[\d.]+", query.lower()):
        if token in NUMBER_WORDS:
            continue
        if not any(char.isalnum() for char in token):
            continue
        if not re.fullmatch(r"\d+(?:\.\d+)*", token):
            return False
    return True

CODE_ALIASES = {
    "uk": "УК РФ",
    "коап": "КоАП РФ",
    "koap": "КоАП РФ",
}


@dataclass
class Hit:
    doc_id: str
    title: str
    doc_type: str
    score: float
    snippet: str
    code: str = ""
    article: str = ""
    part: str = ""


def _matches(document: Document, code: str | None, article: str | None) -> bool:
    if document.type != "article":
        return not code and not article
    if code:
        wanted = CODE_ALIASES.get(code.lower(), code)
        if document.meta.get("code") != wanted:
            return False
    if article is not None and str(document.meta.get("article")) != str(article):
        return False
    return True


class Searcher:
    def __init__(
        self,
        documents: list[Document],
        chunks=None,
        index=None,
        embedder=None,
        bm25: BM25 | None = None,
        bm25_weight: float = 0.5,
        alias_penalty: float = 0.03,
    ) -> None:
        self.documents = documents
        self.by_id = {document.id: document for document in documents}
        self.chunks = chunks if chunks is not None else build_chunks(documents)
        self.index = index
        self.embedder = embedder
        self.bm25 = bm25 or BM25([chunk.text for chunk in self.chunks])
        self.bm25_weight = bm25_weight
        self.alias_penalty = alias_penalty
        if self.index is not None:
            self.index.alias_penalty = alias_penalty

    # --- ранжирование на уровне документов ---

    def neural_ranking(self, query: str, limit: int = 50) -> list[tuple[str, float]]:
        if self.index is None or self.embedder is None:
            raise RuntimeError("нейронный индекс не загружен")
        return self.index.search(self.embedder.embed_query(query), k=limit)

    def bm25_ranking(self, query: str, limit: int = 50) -> tuple[list[tuple[str, float]], dict[str, object]]:
        chunk_hits = self.bm25.top_k(query, k=limit * 5)
        best: dict[str, float] = {}
        best_chunk: dict[str, object] = {}
        for position, score in chunk_hits:
            chunk = self.chunks[position]
            if score > best.get(chunk.doc_id, -1.0):
                best[chunk.doc_id] = score
                best_chunk[chunk.doc_id] = chunk
        ranking = sorted(best.items(), key=lambda item: item[1], reverse=True)[:limit]
        return ranking, best_chunk

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        k: int = 5,
        code: str | None = None,
        article: str | None = None,
    ) -> list[Hit]:
        neural: list[tuple[str, float]] = []
        lexical: list[tuple[str, float]] = []
        snippets: dict[str, object] = {}

        number_query = is_number_query(query)
        search_query = query if number_query else expand_query(query)

        if mode in ("neural", "hybrid"):
            neural = self.neural_ranking(search_query)
        if mode in ("bm25", "hybrid"):
            lexical, snippets = self.bm25_ranking(search_query)
        if mode not in ("neural", "bm25", "hybrid"):
            raise ValueError("mode должен быть neural, bm25 или hybrid")

        if mode == "neural":
            ranking = [(doc_id, score) for doc_id, score in neural]
        elif mode == "bm25":
            ranking = list(lexical)
        else:
            scores: dict[str, float] = {}
            for rank, (doc_id, _score) in enumerate(neural, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (60 + rank)
            for rank, (doc_id, _score) in enumerate(lexical, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + self.bm25_weight / (60 + rank)
            ranking = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        hits: list[Hit] = []
        if number_query:
            numbers = set(re.findall(r"\d+(?:\.\d+)*", query))
            exact = [
                doc_id
                for doc_id, _score in ranking
                if self.by_id.get(doc_id) is not None
                and self.by_id[doc_id].type == "article"
                and str(self.by_id[doc_id].meta.get("article", "")) in numbers
            ]
            if exact:
                ranking = [
                    (doc_id, score) for doc_id, score in ranking if doc_id in exact
                ]
        for doc_id, score in ranking:
            document = self.by_id.get(doc_id)
            if document is None or not _matches(document, code, article):
                continue
            if number_query and document.type != "article":
                continue
            chunk = snippets.get(doc_id)
            part = getattr(chunk, "part", "") or ""
            snippet = getattr(chunk, "text", document.text)
            hits.append(
                Hit(
                    doc_id=doc_id,
                    title=document.title,
                    doc_type=document.type,
                    score=round(float(score), 4),
                    snippet=" ".join(str(snippet).split())[:260],
                    code=document.meta.get("code", ""),
                    article=str(document.meta.get("article", "")),
                    part=str(part),
                )
            )
            if len(hits) >= k:
                break
        return hits
