"""Загрузка и разбор статей кодексов с КонсультантПлюс.

Что делает:
  1. скачивает оглавление кодекса и строит карту «номер статьи → ссылка»;
  2. качает страницы нужных статей (с паузой и кэшем в data/raw/);
  3. разбирает статью на части, санкции и примечания;
  4. сохраняет YAML в data/articles/.

Запуск:
    python scripts/fetch_articles.py --code uk --toc-only
    python scripts/fetch_articles.py --code uk --articles 158,264,111
    python scripts/fetch_articles.py --code uk --pilot

Сырьё (HTML) кэшируется в data/raw/ и в git не попадает.
"""

from __future__ import annotations

import argparse
import html as html_module
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "raw"
OUT_DIR = BASE / "data" / "articles"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 PrintDoctorStudy/0.1"
)

CODES = {
    "uk": {
        "name": "УК РФ",
        "doc": "cons_doc_LAW_10699",
        "official": "http://pravo.gov.ru/proxy/ips/?docbody=&nd=102041891",
        "pilot": ["158", "264", "111", "115", "116"],
    },
    "koap": {
        "name": "КоАП РФ",
        "doc": "cons_doc_LAW_34661",
        "official": "",
        "pilot": ["7.27", "6.1.1", "20.25", "12.36.1", "12.8"],
    },
}

TARGETS = {
    "uk": [
        "105", "109", "110", "111", "112", "115", "116", "116.1", "117", "118",
        "119", "122", "125", "126", "127", "128", "128.1", "131", "132", "133",
        "134", "135", "137", "138", "139", "157",
        "158", "158.1", "159", "159.1", "159.2", "159.3", "159.5", "159.6", "160", "161",
        "162", "163", "164", "165", "166", "167", "168",
        "171", "171.1", "172", "174", "174.1", "175", "177", "178", "186", "187",
        "222", "222.1", "223", "228", "228.1", "228.2", "228.3", "230", "231",
        "232", "234", "238",
        "264", "264.1", "264.2", "264.3", "266", "267", "267.1", "268",
        "317", "318", "319", "322", "327", "327.1", "328", "330", "330.1",
    ],
    "koap": [
        "12.1", "12.2", "12.3", "12.7", "12.8", "12.9", "12.10", "12.12", "12.13",
        "12.14", "12.15", "12.16", "12.17", "12.18", "12.19", "12.20", "12.21",
        "12.21.1", "12.22", "12.23", "12.24", "12.25", "12.26", "12.27", "12.28",
        "12.29", "12.30", "12.31", "12.32", "12.33", "12.34", "12.35",
        "12.36.1", "12.37",
        "19.3", "19.4", "19.5", "19.7", "19.13", "19.20", "19.35",
        "20.1", "20.2", "20.5", "20.6.1", "20.7", "20.10", "20.11", "20.18",
        "20.19", "20.20", "20.21", "20.22", "20.25", "20.26", "20.27", "20.28",
        "20.31",
        "6.1.1", "6.8", "6.9", "7.17", "7.19", "7.21", "7.22", "7.23", "7.24",
        "7.27", "7.27.1",
    ],
}

BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "table", "section",
}

PART_RE = re.compile(r"^(\d+(?:\.\d+)?)\.\s+(.*)$")
NOTE_RE = re.compile(r"^Примечани[ея][.:]?\s*(.*)$", re.IGNORECASE)
SANCTION_RE = re.compile(r"^(-?\s*)?(наказыва\w+|влеч\w+)\b", re.IGNORECASE)
INLINE_SANCTION_RE = re.compile(r"\s[-–—]\s*(?=(?:влеч|наказыва)\w+)", re.IGNORECASE)
TITLE_RE = r"Статья\s+{number}\.\s*(.+)"
NOISE_PREFIXES = (
    "(в ред.",
    "(ред.",
    "(с изм.",
    "(см. текст",
    "(часть",
    "(пункт",
    "(абзац",
    "(прим.",
    "(примечания",
    "(п. ",
    "КонсультантПлюс: примечание",
    "О выявлении конституционно-правового смысла",
    "Перспективы и риски",
    "Ситуации, связанные",
)


class TextExtractor(HTMLParser):
    """Вытаскивает текст из HTML, вставляя переводы строк на блочных тегах."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "head"):
            self.skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "head") and self.skip:
            self.skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def html_to_lines(html: str) -> list[str]:
    parser = TextExtractor()
    parser.feed(html)
    raw = parser.text().replace("\xa0", " ")
    lines = []
    for line in raw.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def clean_lines(lines: list[str]) -> list[str]:
    result: list[str] = []
    skip_next = False
    for line in lines:
        if skip_next:
            skip_next = False
            continue
        if line.startswith(("КонсультантПлюс: примечание", "Перспективы и риски")):
            skip_next = True
            continue
        if line.startswith(NOISE_PREFIXES):
            continue
        result.append(line)
    return result


def extract_title(lines: list[str], number: str) -> tuple[str, int]:
    """Ищем шапку статьи, отбрасывая браузерный заголовок и хлебные крошки."""
    pattern = re.compile(TITLE_RE.format(number=re.escape(number)))
    candidates: list[tuple[int, str, str]] = []
    for index, line in enumerate(lines[:60]):
        match = pattern.search(line)
        if match:
            candidates.append((index, line, match.group(1).strip().rstrip(".")))

    for index, line, title in candidates:
        if any(bad in line for bad in ("Главная", "Документы", "КонсультантПлюс", "\\")):
            continue
        return title, index

    if candidates:
        return candidates[0][2], candidates[0][0]
    raise ValueError(f"не найдена шапка статьи {number}")


def parse_article(html: str, code_name: str, number: str) -> dict:
    lines = clean_lines(html_to_lines(html))
    title, start = extract_title(lines, number)

    # На странице шапка дублируется: после первой идут «Подготовлены редакции»,
    # название документа и заголовок ещё раз. Пропускаем этот блок.
    position = start + 1
    title_pattern = re.compile(TITLE_RE.format(number=re.escape(number)))
    while position < len(lines):
        line = lines[position]
        if line.startswith(("Подготовлены редакции", "Подготовлена редакция")):
            position += 1
            continue
        if line.startswith('"') or line.startswith("(ред."):
            position += 1
            continue
        if title_pattern.search(line):
            position += 1
            continue
        if line in {"#", "-"}:
            position += 1
            continue
        break

    parts: list[dict] = []
    notes: list[str] = []
    current: dict | None = None
    mode = "disposition"
    started_notes = False

    for line in lines[position:]:
        if line.startswith("Комментарии к статье") or line.startswith("Открыть полный текст"):
            break
        if re.match(r"^(УК РФ|КоАП РФ), Статья", line):
            break
        if line.startswith("Ст. ") and code_name in line:
            break

        note_match = NOTE_RE.match(line)
        if note_match:
            started_notes = True
            current = None
            notes.append(note_match.group(1).strip())
            continue

        if started_notes:
            notes.append(line)
            continue

        part_match = PART_RE.match(line)
        if part_match:
            raw_part = part_match.group(1)
            part_value: int | str = int(raw_part) if raw_part.isdigit() else raw_part
            current = {
                "part": part_value,
                "disposition": part_match.group(2).strip(),
                "sanction": "",
            }
            parts.append(current)
            mode = "disposition"
            continue

        if SANCTION_RE.match(line):
            if current is None:
                current = {"part": 1, "disposition": "", "sanction": ""}
                parts.append(current)
            mode = "sanction"
            current["sanction"] = line.lstrip(" -").strip()
            continue

        if current is None:
            current = {"part": 1, "disposition": line, "sanction": ""}
            parts.append(current)
            continue

        key = "sanction" if mode == "sanction" else "disposition"
        current[key] = (current[key] + " " + line).strip()

    for part in parts:
        for key in ("disposition", "sanction"):
            part[key] = re.sub(r"\s+", " ", part[key]).strip(" -")

    # Санкция может начинаться в середине строки: «..., - влечет ...».
    for part in parts:
        if not part["sanction"]:
            marker = INLINE_SANCTION_RE.search(part["disposition"])
            if marker:
                part["sanction"] = part["disposition"][marker.end() :].strip()
                part["disposition"] = part["disposition"][: marker.start()].strip(" -–—")

    # Части, утратившие силу, в корпусе не нужны: они не отвечают на запросы.
    parts = [
        part
        for part in parts
        if not (part["disposition"].startswith("Утратил") and not part["sanction"])
    ]

    notes_text = re.sub(r"\s+", " ", " ".join(notes)).strip().lstrip(":").strip()
    if notes_text.startswith("Утратил"):
        marker = re.search(r"\.\s+(?=\d+\.\s|Примечани)", notes_text)
        if marker:
            notes_text = notes_text[marker.end() :]

    text_parts = [f"{code_name}, статья {number}. {title}."]
    for part in parts:
        text_parts.append(f"Часть {part['part']}. {part['disposition']} {part['sanction']}")
    if notes_text:
        text_parts.append(f"Примечания. {notes_text}")

    return {
        "code": code_name,
        "article": number,
        "title": title,
        "parts": parts,
        "notes": notes_text,
        "text": " ".join(text_parts),
    }


def extract_redaction(lines: list[str]) -> str:
    for line in lines[:40]:
        match = re.search(r"ред\.\s*от\s*(\d{2}\.\d{2}\.\d{4})", line)
        if match:
            return match.group(1)
    return ""


def build_toc(html: str, doc_id: str) -> dict[str, str]:
    """Карта «номер статьи → полная ссылка» из оглавления кодекса."""
    toc: dict[str, str] = {}
    pattern = re.compile(
        r'href="(/document/' + re.escape(doc_id) + r'/[0-9a-f]+/)"[^>]*>\s*'
        r"Статья\s+([\d.]+)\.?\s*([^<]*)</a>",
        re.IGNORECASE,
    )
    for match in pattern.finditer(html):
        number = match.group(2).rstrip(".")
        url = "https://www.consultant.ru" + match.group(1)
        toc.setdefault(number, url)
    return toc


def fetch(url: str, cache_path: Path, force: bool = False) -> str:
    import requests

    if cache_path.exists() and not force:
        return cache_path.read_text(encoding="utf-8", errors="replace")

    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    response.encoding = "utf-8"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    return response.text


def article_slug(code_id: str, number: str) -> str:
    return f"{code_id}-{number.replace('.', '-')}"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 — консоль бывает разной
        pass

    parser = argparse.ArgumentParser(description="Скачать и разобрать статьи кодекса")
    parser.add_argument("--code", choices=sorted(CODES), required=True)
    parser.add_argument("--articles", help="список номеров через запятую")
    parser.add_argument("--pilot", action="store_true", help="взять пилотный набор")
    parser.add_argument("--all", action="store_true", help="взять полный список статей")
    parser.add_argument("--toc-only", action="store_true", help="только показать оглавление")
    parser.add_argument("--debug-lines", action="store_true", help="показать первые строки страницы")
    parser.add_argument("--delay", type=float, default=1.5, help="пауза между запросами")
    parser.add_argument("--force", action="store_true", help="игнорировать кэш")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    code = CODES[args.code]
    doc_id = code["doc"]
    raw_dir = RAW_DIR / args.code
    out_dir = OUT_DIR

    toc_path = raw_dir / "toc.html"
    print(f"оглавление: https://www.consultant.ru/document/{doc_id}/")
    toc_html = fetch(
        f"https://www.consultant.ru/document/{doc_id}/", toc_path, force=args.force
    )
    toc = build_toc(toc_html, doc_id)
    print(f"найдено статей в оглавлении: {len(toc)}")

    if args.toc_only:
        for number in sorted(toc, key=lambda item: [int(p) for p in item.split(".")])[:20]:
            print(f"  {number:<8} {toc[number]}")
        return 0

    if args.all:
        wanted = TARGETS[args.code]
    elif args.pilot:
        wanted = code["pilot"]
    elif args.articles:
        wanted = [item.strip() for item in args.articles.split(",") if item.strip()]
    else:
        parser.error("укажите --articles, --pilot, --all или --toc-only")

    if args.limit:
        wanted = wanted[: args.limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for index, number in enumerate(wanted, start=1):
        url = toc.get(number)
        if not url:
            print(f"[{index}/{len(wanted)}] {number}: НЕТ В ОГЛАВЛЕНИИ")
            continue

        page_path = raw_dir / f"article-{article_slug(args.code, number)}.html"
        try:
            html = fetch(url, page_path, force=args.force)
        except Exception as error:  # noqa: BLE001 — сеть бывает любой
            print(f"[{index}/{len(wanted)}] {number}: ОШИБКА ЗАГРУЗКИ {error}")
            continue

        if args.debug_lines:
            print(f"--- первые строки статьи {number} ---")
            for line_number, line in enumerate(clean_lines(html_to_lines(html))[:40]):
                print(f"{line_number:02d} | {line[:150]}")
            return 0

        try:
            parsed = parse_article(html, code["name"], number)
        except ValueError as error:
            print(f"[{index}/{len(wanted)}] {number}: НЕ РАЗОБРАНО {error}")
            continue

        if parsed["title"].startswith("Утратил") or not parsed["parts"]:
            print(f"[{index}/{len(wanted)}] {number}: УТРАТИЛА СИЛУ, пропущено")
            continue

        payload = {
            "id": article_slug(args.code, number),
            "code": code["name"],
            "article": number,
            "title": parsed["title"],
            "redaction": extract_redaction(html_to_lines(html)),
            "source_url": url,
            "official_url": code["official"],
            "parts": parsed["parts"],
            "notes": parsed["notes"],
            "text": parsed["text"],
        }

        out_path = out_dir / f"{payload['id']}.yaml"
        out_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=100),
            encoding="utf-8",
        )
        parts_count = len(parsed["parts"])
        has_notes = "да" if parsed["notes"] else "нет"
        print(f"[{index}/{len(wanted)}] {number:<8} частей={parts_count} примечания={has_notes} -> {out_path.name}")
        saved += 1

        if index < len(wanted):
            time.sleep(args.delay)

    print(f"\nсохранено статей: {saved} из {len(wanted)}")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
