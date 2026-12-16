"""Смоук-тест сайта: коды ответов и ключевые блоки страниц."""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8765"
OUT = Path(__file__).resolve().parent.parent / "tmp"
OUT.mkdir(exist_ok=True)

CASES = [
    ("/", {}, 200, ["Норма", "статей кодексов"]),
    ("/search", {"q": "попал в дтп погиб человек"}, 200, ["Статья", "264"]),
    ("/search", {"q": "попал в дтп погиб человек", "mode": "neural"}, 200, ["Нейро"]),
    ("/search", {"q": "попал в дтп погиб человек", "mode": "bm25"}, 200, ["BM25"]),
    ("/search", {"q": "попал в дтп погиб человек", "style": "plain"}, 200, ["Разбор"]),
    ("/search", {"q": "264 ч 3"}, 200, ["Статья"]),
    ("/doc/uk-264", {}, 200, ["Часть 3", "Санкция"]),
    ("/doc/guide-fatal-accident", {}, 200, ["Что учесть", "статьи 264"]),
    ("/doc/term-krupny-razmer", {}, 200, ["Крупный размер"]),
    ("/catalog", {}, 200, ["Уголовный кодекс", "Кодекс об административных"]),
    ("/ask", {"q": "попал в дтп погиб человек"}, 200, ["Источники", "Справочная информация"]),
    ("/explain/uk-158", {}, 200, ["Источники", "Кража"]),
    ("/doc/unknown-id", {}, 404, ["не найден"]),
]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    ok = True
    lines = []
    for position, (path, params, expected_status, needles) in enumerate(CASES):
        url = BASE_URL + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        started = time.time()
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read().decode("utf-8", errors="replace")
                status = response.status
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            status = error.code
        elapsed = time.time() - started
        (OUT / f"page_{position}.html").write_text(body, encoding="utf-8")
        missing = [needle for needle in needles if needle not in body]
        state = "OK" if status == expected_status and not missing else f"FAIL status={status} missing={missing}"
        if state != "OK":
            ok = False
        line = f"{status} {elapsed:5.2f} c {path:<32} {state}"
        lines.append(line)
        print(line)

    (OUT / "smoke.txt").write_text("\n".join(lines), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
