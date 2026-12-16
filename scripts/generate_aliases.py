"""Генерация алиасов (бытовых поисковых фраз) для статей через LLM.

Алиасы записываются в YAML-поле `aliases` и потом подмешиваются в текст
документа при индексации: e5-large получает их в passage, BM25 — в чанках.

Запуск:
    python scripts/generate_aliases.py --limit 10
    python scripts/generate_aliases.py --batch-size 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src import config  # noqa: E402

ARTICLES_DIR = BASE / "data" / "articles"

SYSTEM_PROMPT = (
    "Ты помогаешь улучшить поиск по российскому законодательству. "
    "Отвечай строго JSON-массивом, без пояснений и без Markdown."
)


def build_prompt(batch: list[dict]) -> str:
    blocks = []
    for item in batch:
        text = " ".join(str(item.get("text", "")).split())[:350]
        blocks.append(
            f"id: {item['id']}\nзаголовок: {item.get('code','')}, ст. {item.get('article','')} {item.get('title','')}\n"
            f"фрагмент: {text}"
        )
    return (
        "Для каждой статьи ниже придумай 5 коротких бытовых поисковых запросов "
        "(2–6 слов), которыми гражданин мог бы искать именно эту статью. "
        "Используй разговорные слова и синонимы, не копируй название статьи. "
        "Верни JSON-массив вида "
        '[{"id": "uk-158", "aliases": ["украл в магазине", "стащил вещь"]}].\n\n'
        + "\n\n".join(blocks)
    )


def chat(prompt: str) -> str:
    base = config.env("LLM_BASE_URL", "").rstrip("/")
    api_key = config.env("LLM_API_KEY", "")
    model = config.env("LLM_MODEL", "deepseek/deepseek-chat-v3.1")
    payload = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def parse_aliases(content: str) -> dict[str, list[str]]:
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("в ответе модели не найден JSON-массив")
    data = json.loads(cleaned[start : end + 1])
    result: dict[str, list[str]] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        doc_id = item.get("id")
        aliases = item.get("aliases")
        if not doc_id or not isinstance(aliases, list):
            continue
        clean = []
        for alias in aliases:
            alias = str(alias).strip().strip('"').strip("'")
            if 2 <= len(alias) <= 90 and alias not in clean:
                clean.append(alias)
        result[doc_id] = clean[:8]
    return result


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="сколько статей обработать")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="перегенерировать алиасы")
    args = parser.parse_args()

    files: list[tuple[Path, dict]] = []
    for path in sorted(ARTICLES_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("id"):
            files.append((path, data))

    pending = [
        (path, data)
        for path, data in files
        if args.force or not data.get("aliases")
    ]
    if args.limit:
        pending = pending[: args.limit]
    print(f"статей всего: {len(files)}, генерировать: {len(pending)}")

    done = 0
    for start in range(0, len(pending), args.batch_size):
        batch_files = pending[start : start + args.batch_size]
        batch = [data for _, data in batch_files]
        try:
            content = chat(build_prompt(batch))
            aliases_by_id = parse_aliases(content)
        except Exception as error:  # noqa: BLE001 — сеть и формат ответа
            print(f"пачка {start // args.batch_size + 1}: ошибка {error}")
            time.sleep(2)
            continue

        for path, data in batch_files:
            aliases = aliases_by_id.get(data["id"], [])
            if not aliases:
                print(f"  {data['id']}: алиасы не получены")
                continue
            data["aliases"] = aliases
            path.write_text(
                yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
                encoding="utf-8",
            )
            print(f"  {data['id']}: {', '.join(aliases)}")
            done += 1
        time.sleep(0.5)

    print(f"\nобновлено статей: {done} из {len(pending)}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
