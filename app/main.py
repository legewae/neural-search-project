"""Веб-приложение «Норма»: поиск по корпусу норм."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.corpus import load_documents  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.index import VectorIndex  # noqa: E402
from src.rag import explain  # noqa: E402
from src.render import md_to_html  # noqa: E402
from src.search import Searcher  # noqa: E402

from .limits import AnswerCache, InFlight, RateLimiter  # noqa: E402

STATE: dict = {}

# Защита лимита API и страницы от спама.
# Значения можно переопределить переменными окружения.
LLM_LIMIT = RateLimiter(
    max_requests=int(os.getenv("LLM_RATE_LIMIT", "8")),
    window_seconds=float(os.getenv("LLM_RATE_WINDOW", "300")),
    min_interval=float(os.getenv("LLM_RATE_INTERVAL", "2")),
)
SEARCH_LIMIT = RateLimiter(max_requests=120, window_seconds=60)
ANSWER_CACHE = AnswerCache(max_items=200, ttl_seconds=3600)
LLM_INFLIGHT = InFlight()
MAX_QUERY_LENGTH = 500

EXAMPLES = [
    "попал в ДТП, погиб человек",
    "пьяный за рулём второй раз",
    "украл шоколадку в магазине",
    "не заплатил штраф вовремя",
    "264 ч 3",
    "что такое крупный размер",
]

STYLE_PRIORITY = {
    "pro": {"article": 0, "guide": 1, "glossary": 2},
    "plain": {"guide": 0, "glossary": 1, "article": 2},
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    documents = load_documents()
    by_id = {document.id: document for document in documents}
    index = VectorIndex.load()
    embedder = Embedder()
    searcher = Searcher(documents, index=index, embedder=embedder)

    guides_by_article: dict[str, list] = {}
    terms_by_article: dict[str, list] = {}
    for document in documents:
        if document.type == "guide":
            for article_id in document.meta.get("related_articles", []):
                guides_by_article.setdefault(article_id, []).append(document)
        elif document.type == "glossary":
            for article_id in document.meta.get("related_articles", []):
                terms_by_article.setdefault(article_id, []).append(document)

    STATE.update(
        documents=documents,
        by_id=by_id,
        searcher=searcher,
        guides_by_article=guides_by_article,
        terms_by_article=terms_by_article,
    )
    yield
    STATE.clear()


app = FastAPI(title="Норма", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE / "app" / "templates"))


def get_stats() -> dict:
    documents = STATE["documents"]
    return {
        "articles": sum(1 for document in documents if document.type == "article"),
        "guides": sum(1 for document in documents if document.type == "guide"),
        "terms": sum(1 for document in documents if document.type == "glossary"),
    }


def client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def too_many(request: Request, title: str, message: str, retry_after: int = 1):
    response = templates.TemplateResponse(
        request,
        "limited.html",
        {"title": title, "message": message, "retry_after": retry_after},
        status_code=429,
    )
    if retry_after:
        response.headers["Retry-After"] = str(retry_after)
    return response


def answer_response(request: Request, query: str, result):
    return templates.TemplateResponse(
        request,
        "answer.html",
        {
            "query": query,
            "answer_html": md_to_html(result.text, result.sources),
            "mode": result.mode,
            "sources": result.sources,
            "error": result.error,
            "examples": EXAMPLES,
        },
    )


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request, "index.html", {"examples": EXAMPLES, "stats": get_stats()}
    )


@app.get("/search", response_class=HTMLResponse)
def search_page(
    request: Request,
    q: str = "",
    mode: str = "hybrid",
    style: str = "pro",
    code: str = "",
):
    query = q.strip()
    if not query:
        return RedirectResponse("/", status_code=303)
    if len(query) > MAX_QUERY_LENGTH:
        return templates.TemplateResponse(
            request,
            "limited.html",
            {
                "title": "Слишком длинный запрос",
                "message": f"Сократите запрос до {MAX_QUERY_LENGTH} символов.",
                "retry_after": 0,
            },
            status_code=400,
        )
    allowed, retry = SEARCH_LIMIT.check(client_key(request))
    if not allowed:
        return too_many(
            request,
            "Слишком много запросов",
            "Подождите немного и повторите поиск.",
            max(1, int(retry) + 1),
        )
    if mode not in ("neural", "bm25", "hybrid"):
        mode = "hybrid"
    if style not in ("pro", "plain"):
        style = "pro"

    hits = STATE["searcher"].search(query, mode=mode, k=40, code=code or None)
    priority = STYLE_PRIORITY[style]
    hits = sorted(hits, key=lambda hit: priority.get(hit.doc_type, 9))[:12]

    return templates.TemplateResponse(
        request,
        "search.html",
        {
            "query": query,
            "mode": mode,
            "style": style,
            "code": code,
            "hits": hits,
            "stats": get_stats(),
        },
    )


@app.get("/doc/{doc_id}", response_class=HTMLResponse)
def doc_page(request: Request, doc_id: str):
    document = STATE["by_id"].get(doc_id)
    if document is None:
        return templates.TemplateResponse(
            request, "not_found.html", {"doc_id": doc_id}, status_code=404
        )

    if document.type == "article":
        return templates.TemplateResponse(
            request,
            "article.html",
            {
                "doc": document,
                "meta": document.meta,
                "guides": STATE["guides_by_article"].get(doc_id, []),
                "terms": STATE["terms_by_article"].get(doc_id, []),
            },
        )

    related = [
        STATE["by_id"][article_id]
        for article_id in document.meta.get("related_articles", [])
        if article_id in STATE["by_id"]
    ]
    template_name = "guide.html" if document.type == "guide" else "glossary.html"
    return templates.TemplateResponse(
        request, template_name, {"doc": document, "meta": document.meta, "related": related}
    )


@app.get("/ask", response_class=HTMLResponse)
def ask_page(request: Request, q: str = ""):
    query = q.strip()
    if not query:
        return templates.TemplateResponse(
            request, "answer.html", {"query": "", "examples": EXAMPLES}
        )
    if len(query) > MAX_QUERY_LENGTH:
        return templates.TemplateResponse(
            request,
            "limited.html",
            {
                "title": "Слишком длинный запрос",
                "message": f"Сократите вопрос до {MAX_QUERY_LENGTH} символов.",
                "retry_after": 0,
            },
            status_code=400,
        )

    client = client_key(request)
    cache_key = ("ask", query.casefold())
    cached = ANSWER_CACHE.get(cache_key)
    if cached is not None:
        return answer_response(request, query, cached)

    allowed, retry = LLM_LIMIT.check(client)
    if not allowed:
        return too_many(
            request,
            "Слишком много запросов",
            "Подождите немного: так защищён лимит языковой модели.",
            max(1, int(retry) + 1),
        )

    if not LLM_INFLIGHT.acquire(client):
        return too_many(
            request,
            "Ответ ещё готовится",
            "Дождитесь завершения текущего запроса — параллельный вызов не запускается.",
            2,
        )
    try:
        hits = STATE["searcher"].search(query, mode="hybrid", k=5)
        documents = [
            STATE["by_id"][hit.doc_id] for hit in hits if hit.doc_id in STATE["by_id"]
        ]
        result = explain(query, documents)
        if result.mode == "llm":
            ANSWER_CACHE.set(cache_key, result)
    finally:
        LLM_INFLIGHT.release(client)
    return answer_response(request, query, result)


@app.get("/explain/{doc_id}", response_class=HTMLResponse)
def explain_page(request: Request, doc_id: str):
    document = STATE["by_id"].get(doc_id)
    if document is None:
        return templates.TemplateResponse(
            request, "not_found.html", {"doc_id": doc_id}, status_code=404
        )

    client = client_key(request)
    cache_key = ("explain", doc_id)
    query = f"Объясни простыми словами: {document.title}"
    cached = ANSWER_CACHE.get(cache_key)
    if cached is not None:
        return answer_response(request, query, cached)

    allowed, retry = LLM_LIMIT.check(client)
    if not allowed:
        return too_many(
            request,
            "Слишком много запросов",
            "Подождите немного: так защищён лимит языковой модели.",
            max(1, int(retry) + 1),
        )

    if not LLM_INFLIGHT.acquire(client):
        return too_many(
            request,
            "Ответ ещё готовится",
            "Дождитесь завершения текущего запроса — параллельный вызов не запускается.",
            2,
        )
    try:
        result = explain(query, [document])
        if result.mode == "llm":
            ANSWER_CACHE.set(cache_key, result)
    finally:
        LLM_INFLIGHT.release(client)
    return answer_response(request, query, result)


@app.get("/catalog", response_class=HTMLResponse)
def catalog_page(request: Request):
    documents = STATE["documents"]

    def sort_key(document) -> tuple:
        parts = []
        for piece in str(document.meta.get("article", "")).split("."):
            if piece.isdigit():
                parts.append(int(piece))
        return tuple(parts)

    uk = sorted(
        [d for d in documents if d.type == "article" and d.meta.get("code") == "УК РФ"],
        key=sort_key,
    )
    koap = sorted(
        [d for d in documents if d.type == "article" and d.meta.get("code") == "КоАП РФ"],
        key=sort_key,
    )
    guides = [d for d in documents if d.type == "guide"]
    terms = [d for d in documents if d.type == "glossary"]
    return templates.TemplateResponse(
        request,
        "catalog.html",
        {"uk": uk, "koap": koap, "guides": guides, "terms": terms, "stats": get_stats()},
    )


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(STATE.get("documents", []))}
