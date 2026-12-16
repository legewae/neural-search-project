"""Расширение бытовых запросов юридическими терминами.

Словарь лежит в data/synonyms.yaml: если запрос содержит бытовое слово или
фразу из patterns, к запросу добавляется expansion. Совпадение ищется без
учёта регистра, окончаний и разницы ё/е.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
SYNONYMS_FILE = BASE / "data" / "synonyms.yaml"


def _normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def _pattern_regex(pattern: str) -> re.Pattern:
    tokens = _normalize(pattern).split()
    parts = [re.escape(token) + r"\w*" for token in tokens]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)")


def _load_rules() -> list[tuple[re.Pattern, str]]:
    if not SYNONYMS_FILE.exists():
        return []
    data = yaml.safe_load(SYNONYMS_FILE.read_text(encoding="utf-8")) or []
    rules: list[tuple[re.Pattern, str]] = []
    for item in data:
        expansion = item.get("expansion", "").strip()
        for pattern in item.get("patterns", []):
            rules.append((_pattern_regex(str(pattern)), expansion))
    return rules


RULES = _load_rules()


def expand_query(query: str) -> str:
    """Дописывает к запросу юридические термины, если сработало правило."""
    normalized = _normalize(query)
    additions: list[str] = []
    seen: set[str] = set()
    for regex, expansion in RULES:
        if expansion and expansion not in seen and regex.search(normalized):
            seen.add(expansion)
            additions.append(expansion)
    if not additions:
        return query
    return query + " " + " ".join(additions)
