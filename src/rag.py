"""RAG: контекст из найденных документов и ответ языковой модели.

LLM вызывается через OpenAI-совместимый API (routerai.ru, DeepSeek).
Если ключа нет или запрос не удался — работает экстрактивный ответ по полям
найденной статьи.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field

from . import config
from .corpus import Document

LLM_BASE_URL = config.env("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = config.env("LLM_API_KEY", "")
LLM_MODEL = config.env("LLM_MODEL", "")
LLM_APP_TITLE = config.env("LLM_APP_TITLE", "Norma")
LLM_APP_URL = config.env("LLM_APP_URL", "http://127.0.0.1:8765")

SYSTEM_PROMPT = """Ты справочный помощник по российскому законодательству.
Отвечай по-русски простыми словами и опирайся ТОЛЬКО на фрагменты ниже.
Не придумывай номера статей, сроки, суммы и санкции, которых нет во фрагментах.
После каждого утверждения ставь ссылку на источник в квадратных скобках: [1], [2] (из данных тебе в фрагментах. Фрагменты, которые не связаны с вопросом никак - не включать).
Структура ответа:
- одной фразой: о какой норме или ситуации речь;
- что это значит простыми словами;
- от чего зависит, если в статье есть части или условия;
- что проверить или сделать дальше.
- возможно, спроси какую информацию добавить в вопрос, если ситуация неясна.
В конце напомни проверить актуальную редакцию по ссылке на источник.
Не давай юридическую консультацию и не обещай точный исход дела."""


@dataclass
class Source:
    doc_id: str
    title: str
    kind: str
    snippet: str


@dataclass
class Answer:
    text: str
    mode: str
    sources: list[Source] = field(default_factory=list)
    error: str = ""


def llm_available() -> bool:
    return bool(LLM_BASE_URL and LLM_API_KEY and LLM_MODEL)


def _snippet(document: Document, limit: int = 220) -> str:
    text = " ".join(document.text.split())
    return text[:limit] + ("…" if len(text) > limit else "")


def build_sources(documents: list[Document]) -> list[Source]:
    return [
        Source(
            doc_id=document.id,
            title=document.title,
            kind=document.type,
            snippet=_snippet(document),
        )
        for document in documents
    ]


def build_context(documents: list[Document], limit_chars: int = 1200) -> str:
    blocks = []
    for position, document in enumerate(documents, start=1):
        text = " ".join(document.text.split())
        if len(text) > limit_chars:
            text = text[:limit_chars].rsplit(" ", 1)[0] + "…"
        blocks.append(f"[{position}] {document.title}\n{text}")
    return "\n\n".join(blocks)


def _chat(messages: list[dict], max_tokens: int = 700) -> str:
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    request = urllib.request.Request(
        f"{LLM_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
            "HTTP-Referer": LLM_APP_URL,
            "X-Title": LLM_APP_TITLE,
        },
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def extractive_answer(documents: list[Document]) -> Answer:
    """Ответ по полям статьи, без языковой модели."""
    if not documents:
        return Answer(text="Ничего не найдено. Попробуйте описать ситуацию иначе.", mode="fallback")
    document = documents[0]
    meta = document.meta
    lines = [f"**{document.title}**"]

    if document.type == "article":
        lines.append(f"Редакция от {meta.get('redaction', '')}.")
        for part in meta.get("parts", [])[:4]:
            sanction = part.get("sanction") or "санкция не указана"
            lines.append(f"- **Часть {part['part']}.** {sanction}")
        if meta.get("notes"):
            notes = " ".join(meta["notes"].split())
            lines.append(f"\n**Примечания.** {notes[:400]}")
    elif document.type == "guide":
        lines.append(f"\n{meta.get('summary', '')}")
        for number, step in enumerate(meta.get("steps", [])[:5], start=1):
            lines.append(f"{number}. {step}")
    else:
        lines.append(f"\n{meta.get('definition', '')}")

    return Answer(text="\n".join(lines), mode="fallback", sources=build_sources(documents))


def explain(question: str, documents: list[Document]) -> Answer:
    """Объяснить ситуацию или статью простыми словами."""
    sources = build_sources(documents)
    if not llm_available():
        fallback = extractive_answer(documents)
        fallback.sources = sources
        return fallback

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Фрагменты:\n{build_context(documents)}\n\nВопрос: {question}",
        },
    ]
    try:
        text = _chat(messages)
    except Exception as error:  # noqa: BLE001 — сеть и чужие ответы бывают любыми
        fallback = extractive_answer(documents)
        fallback.sources = sources
        fallback.error = str(error)
        return fallback

    return Answer(text=text, mode="llm", sources=sources)
