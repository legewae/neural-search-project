"""Чанкинг: статья режется по частям и примечаниям.

Используется для BM25 и для сниппетов выдачи. Нейронный индекс строится по
документам целиком: статья — смысловая единица.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Document


@dataclass
class Chunk:
    id: str
    doc_id: str
    kind: str
    text: str
    part: str | None = None


def chunk_article(document: Document) -> list[Chunk]:
    meta = document.meta
    aliases = " ".join(str(alias) for alias in (meta.get("aliases") or []))
    head = f"{meta['code']}, статья {meta['article']}. {meta['title']}."
    chunks: list[Chunk] = []

    for part in meta.get("parts", []):
        number = str(part["part"])
        text = " ".join(
            piece
            for piece in (
                head,
                f"Часть {number}.",
                part.get("disposition", ""),
                part.get("sanction", ""),
                aliases,
            )
            if piece
        )
        chunks.append(
            Chunk(
                id=f"{document.id}#part-{number}",
                doc_id=document.id,
                kind="part",
                text=text,
                part=number,
            )
        )

    if meta.get("notes"):
        chunks.append(
            Chunk(
                id=f"{document.id}#notes",
                doc_id=document.id,
                kind="notes",
                text=f"{head} Примечания. {meta['notes']} {aliases}".strip(),
            )
        )

    return chunks


def chunk_guide(document: Document) -> list[Chunk]:
    steps = " ".join(document.meta.get("steps", []))
    aliases = " ".join(str(alias) for alias in (document.meta.get("aliases") or []))
    text = f"{document.title}. {document.meta.get('summary', '')}. {steps}"
    if aliases:
        text = f"{text}. {aliases}"
    return [Chunk(id=f"{document.id}#0", doc_id=document.id, kind="guide", text=text)]


def chunk_glossary(document: Document) -> list[Chunk]:
    return [
        Chunk(
            id=f"{document.id}#0",
            doc_id=document.id,
            kind="glossary",
            text=document.text,
        )
    ]


def build_chunks(documents: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        if document.type == "article":
            chunks.extend(chunk_article(document))
        elif document.type == "guide":
            chunks.extend(chunk_guide(document))
        elif document.type == "glossary":
            chunks.extend(chunk_glossary(document))
    return chunks
