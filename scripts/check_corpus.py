"""Проверка корпуса: статьи, разборы, термины.

Запуск: python scripts/check_corpus.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
ARTICLES = BASE / "data" / "articles"
GUIDES = BASE / "data" / "guides"
GLOSSARY = BASE / "data" / "glossary"

DATE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}$")


def load(directory: Path) -> list[tuple[Path, dict]]:
    items = []
    if not directory.exists():
        return items
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as error:  # noqa: BLE001
            raise ValueError(f"{path.name}: YAML не читается: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"{path.name}: ожидался словарь")
        items.append((path, data))
    return items


def check_articles() -> tuple[list[str], dict[str, int], int]:
    errors: list[str] = []
    counts: dict[str, int] = {}
    with_aliases = 0
    articles = load(ARTICLES)
    seen_ids: set[str] = set()
    seen_numbers: set[tuple[str, str]] = set()

    for path, item in articles:
        doc_id = item.get("id")
        for field in ("id", "code", "article", "title", "redaction", "source_url", "parts", "text"):
            if field not in item or item[field] in ("", None, []):
                errors.append(f"{path.name}: нет поля {field}")
        if not doc_id:
            continue
        if doc_id in seen_ids:
            errors.append(f"{path.name}: дубль id {doc_id}")
        seen_ids.add(doc_id)
        if path.stem != doc_id:
            errors.append(f"{path.name}: имя файла не совпадает с id {doc_id}")

        code = item.get("code", "")
        counts[code] = counts.get(code, 0) + 1
        key = (code, str(item.get("article", "")))
        if key in seen_numbers:
            errors.append(f"{path.name}: дубль статьи {key}")
        seen_numbers.add(key)

        if not DATE_RE.match(str(item.get("redaction", ""))):
            errors.append(f"{path.name}: redaction не в формате ДД.ММ.ГГГГ")
        if not str(item.get("source_url", "")).startswith("https://www.consultant.ru/"):
            errors.append(f"{path.name}: source_url не на КонсультантПлюс")

        aliases = item.get("aliases")
        if aliases is not None:
            if not isinstance(aliases, list) or not all(
                isinstance(alias, str) and alias.strip() for alias in aliases
            ):
                errors.append(f"{path.name}: aliases должен быть списком непустых строк")
            elif aliases:
                with_aliases += 1

        parts = item.get("parts") or []
        if not isinstance(parts, list):
            errors.append(f"{path.name}: parts не список")
            continue
        for index, part in enumerate(parts, start=1):
            if not isinstance(part, dict):
                errors.append(f"{path.name}: часть {index} не словарь")
                continue
            if "part" not in part or "disposition" not in part:
                errors.append(f"{path.name}: часть {index} без part/disposition")
            if not str(part.get("disposition", "")).strip():
                errors.append(f"{path.name}: часть {index} с пустой диспозицией")
        if not parts:
            errors.append(f"{path.name}: нет ни одной части")

    return errors, counts, with_aliases


def check_guides(article_ids: set[str]) -> tuple[list[str], int]:
    errors: list[str] = []
    guides = load(GUIDES)
    for path, item in guides:
        for field in ("id", "title", "summary", "steps", "related_articles"):
            if field not in item or item[field] in ("", None, []):
                errors.append(f"{path.name}: нет поля {field}")
        if item.get("id") and path.stem != item["id"]:
            errors.append(f"{path.name}: имя файла не совпадает с id")
        for article_id in item.get("related_articles") or []:
            if article_id not in article_ids:
                errors.append(f"{path.name}: ссылка на неизвестную статью {article_id}")
    return errors, len(guides)


def check_glossary(article_ids: set[str]) -> tuple[list[str], int]:
    errors: list[str] = []
    items = load(GLOSSARY)
    for path, item in items:
        for field in ("id", "term", "definition", "related_articles"):
            if field not in item or item[field] in ("", None, []):
                errors.append(f"{path.name}: нет поля {field}")
        if item.get("id") and path.stem != item["id"]:
            errors.append(f"{path.name}: имя файла не совпадает с id")
        for article_id in item.get("related_articles") or []:
            if article_id not in article_ids:
                errors.append(f"{path.name}: ссылка на неизвестную статью {article_id}")
    return errors, len(items)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    article_errors, counts, with_aliases = check_articles()
    article_ids = {item["id"] for _, item in load(ARTICLES) if item.get("id")}
    guide_errors, guides_total = check_guides(article_ids)
    glossary_errors, glossary_total = check_glossary(article_ids)

    total_articles = sum(counts.values())
    print(f"статей: {total_articles}")
    for code, number in sorted(counts.items()):
        print(f"  {code}: {number}")
    print(f"с алиасами: {with_aliases} из {total_articles}")
    print(f"разборов: {guides_total}")
    print(f"терминов: {glossary_total}")

    errors = article_errors + guide_errors + glossary_errors
    if errors:
        print(f"\nошибок: {len(errors)}")
        for error in errors[:40]:
            print(f" - {error}")
        return 1

    print("\nошибок нет")
    return 0


if __name__ == "__main__":
    sys.exit(main())
