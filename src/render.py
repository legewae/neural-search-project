"""Markdown → HTML для ответов модели.

Поддерживает заголовки (#, ##, ###), жирный и курсив, списки, цитаты,
код, внешние ссылки и сноски [n] — превращает их в ссылки на источники.
Весь текст экранируется, HTML из ответа модели не исполняется.
"""

from __future__ import annotations

import html
import re

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
ITALIC_UNDER_RE = re.compile(r"(?<![\w])_([^_\n]+)_(?![\w])")
CODE_RE = re.compile(r"`([^`\n]+)`")
ORDERED_RE = re.compile(r"^\d+[.)]\s+")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
BULLET_RE = re.compile(r"^[-*+]\s+(.*)$")
QUOTE_RE = re.compile(r"^>\s?(.*)$")
HR_RE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
CITE_RE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")


def _cite(body: str, sources) -> str:
    if not sources:
        return f"[{body}]"

    numbers: list[int] = []
    for piece in body.split(","):
        piece = piece.strip()
        ranged = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", piece)
        if ranged:
            start, end = int(ranged.group(1)), int(ranged.group(2))
            if start <= end and end - start <= 5:
                numbers.extend(range(start, end + 1))
        elif piece.isdigit():
            numbers.append(int(piece))

    links: list[str] = []
    for number in numbers:
        if 1 <= number <= len(sources):
            source = sources[number - 1]
            title = html.escape(str(source.title), quote=True)
            links.append(
                f'<a class="cite" href="/doc/{source.doc_id}" title="{title}">[{number}]</a>'
            )
        else:
            links.append(f'<span class="cite-missing">[{number}]</span>')

    if not links:
        return f"[{body}]"
    return '<span class="cites">' + "".join(links) + "</span>"


def _inline(text: str, sources=None) -> str:
    escaped = html.escape(text)

    def link_replacement(match: re.Match) -> str:
        label, url = match.group(1), match.group(2)
        return f'<a href="{url}" target="_blank" rel="noopener">{label}</a>'

    escaped = LINK_RE.sub(link_replacement, escaped)
    escaped = CODE_RE.sub(r"<code>\1</code>", escaped)
    escaped = BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = ITALIC_STAR_RE.sub(r"<em>\1</em>", escaped)
    escaped = ITALIC_UNDER_RE.sub(r"<em>\1</em>", escaped)
    escaped = CITE_RE.sub(lambda match: _cite(match.group(1), sources), escaped)
    return escaped


def md_to_html(text: str, sources=None) -> str:
    lines = text.splitlines()
    output: list[str] = []
    list_kind: str | None = None

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            output.append(f"</{list_kind}>")
            list_kind = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            close_list()
            continue

        if HR_RE.match(stripped):
            close_list()
            output.append("<hr>")
            continue

        heading = HEADING_RE.match(stripped)
        if heading:
            close_list()
            level = min(len(heading.group(1)) + 1, 4)
            output.append(f"<h{level}>{_inline(heading.group(2), sources)}</h{level}>")
            continue

        quote = QUOTE_RE.match(stripped)
        if quote:
            close_list()
            output.append(f"<blockquote>{_inline(quote.group(1), sources)}</blockquote>")
            continue

        bullet = BULLET_RE.match(stripped)
        if bullet:
            if list_kind != "ul":
                close_list()
                output.append("<ul>")
                list_kind = "ul"
            output.append(f"<li>{_inline(bullet.group(1), sources)}</li>")
            continue

        if ORDERED_RE.match(stripped):
            if list_kind != "ol":
                close_list()
                output.append("<ol>")
                list_kind = "ol"
            output.append(f"<li>{_inline(ORDERED_RE.sub('', stripped), sources)}</li>")
            continue

        close_list()
        output.append(f"<p>{_inline(stripped, sources)}</p>")

    close_list()
    return "\n".join(output)
