"""Загрузка корпуса: статьи кодексов, разборы, термины."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
ARTICLES_DIR = BASE / "data" / "articles"
GUIDES_DIR = BASE / "data" / "guides"
GLOSSARY_DIR = BASE / "data" / "glossary"


@dataclass
class Document:
    id: str
    type: str
    title: str
    text: str
    meta: dict = field(default_factory=dict)


def _load_yaml_files(directory: Path) -> list[dict]:
    items = []
    if not directory.exists():
        return items
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            items.append(data)
    return items


def load_documents() -> list[Document]:
    documents: list[Document] = []

    for item in _load_yaml_files(ARTICLES_DIR):
        documents.append(
            Document(
                id=item["id"],
                type="article",
                title=f"{item['code']}, ст. {item['article']}. {item['title']}",
                text=item["text"],
                meta=item,
            )
        )

    for item in _load_yaml_files(GUIDES_DIR):
        text = f"{item['title']}. {item['summary']}. " + " ".join(item.get("steps", []))
        documents.append(
            Document(id=item["id"], type="guide", title=item["title"], text=text, meta=item)
        )

    for item in _load_yaml_files(GLOSSARY_DIR):
        text = f"{item['term']}. {item['definition']}"
        documents.append(
            Document(id=item["id"], type="glossary", title=item["term"], text=text, meta=item)
        )

    return documents


def documents_by_id(documents: list[Document]) -> dict[str, Document]:
    return {document.id: document for document in documents}
