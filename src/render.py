"""Минимальный рендер ответа (Markdown → HTML) с экранированием."""

from __future__ import annotations

import html
import re

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
ITALIC_RE = re.compile(r"(?<![\w])_([^_]+)_(?![\w])")
ORDERED_RE = re.compile(r"^\d+[.)]\s+")


def _inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    return ITALIC_RE.sub(r"<em>\1</em>", escaped)


def md_to_html(text: str) -> str:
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
        if stripped.startswith("- "):
            if list_kind != "ul":
                close_list()
                output.append("<ul>")
                list_kind = "ul"
            output.append(f"<li>{_inline(stripped[2:])}</li>")
        elif ORDERED_RE.match(stripped):
            if list_kind != "ol":
                close_list()
                output.append("<ol>")
                list_kind = "ol"
            output.append(f"<li>{_inline(ORDERED_RE.sub('', stripped))}</li>")
        else:
            close_list()
            output.append(f"<p>{_inline(stripped)}</p>")

    close_list()
    return "\n".join(output)
