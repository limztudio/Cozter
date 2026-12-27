"""Forward-only extraction of HTML titles and anchor links without backtracking."""

from __future__ import annotations

import re
from collections.abc import Iterator

from .base import (
    HTML_TAG_WHITESPACE as _WHITESPACE,
    _is_html_tag_start,
    _scan_html_markup,
    _skip_html_raw_text,
)


_TITLE_END = re.compile(r"</title\s*>", re.IGNORECASE)
_ANCHOR_END = re.compile(r"</a\s*>", re.IGNORECASE)


def _tags(value: str) -> Iterator[tuple[str, bool, int, int]]:
    index = 0
    while (opening := value.find("<", index)) >= 0:
        if not _is_html_tag_start(value, opening) and not value.startswith(("<!", "<?"), opening):
            index = opening + 1
            continue
        markup = _scan_html_markup(value, opening)
        if markup is None:
            return
        tag, is_end, is_self_closing, end = markup
        yield tag, is_end, opening, end
        index = end
        if tag in {"script", "style", "title", "textarea"} and not is_end and not is_self_closing:
            index = _skip_html_raw_text(value, end, tag)


def first_title_contents(value: str) -> str:
    """Return the first complete title's contents, or an empty string."""
    for tag, is_end, _opening, start in _tags(value):
        if tag == "title" and not is_end:
            closing = _TITLE_END.search(value, start)
            return "" if closing is None else value[start:closing.start()]
    return ""


def _href_attribute(value: str, start: int, end: int) -> str | None:
    """Read an href without rescanning suffixes or matching quoted text."""
    index = start
    while index < end:
        while index < end and (value[index] in _WHITESPACE or value[index] == "/"):
            index += 1
        name_start = index
        while index < end and value[index] not in _WHITESPACE and value[index] not in "=/>\"'":
            index += 1
        name = value[name_start:index].lower()
        while index < end and value[index] in _WHITESPACE:
            index += 1
        if index >= end:
            break
        if value[index] != "=":
            if index == name_start:
                index += 1
            continue
        index += 1
        while index < end and value[index] in _WHITESPACE:
            index += 1
        if index >= end:
            break
        if value[index] in "\"'":
            quote = value[index]
            content_start = index + 1
            closing = value.find(quote, content_start, end)
            if closing < 0:
                return None
            index = closing + 1
        else:
            content_start = index
            while index < end and value[index] not in _WHITESPACE and value[index] != ">":
                index += 1
            closing = index
        if name == "href":
            return value[content_start:closing] or None
    return None


def iter_anchor_contents(value: str) -> Iterator[tuple[str, str]]:
    """Yield complete ``(href, text)`` anchor pairs in one forward pass."""
    tags = _tags(value)
    for tag, is_end, opening, start in tags:
        if tag != "a" or is_end:
            continue
        href = _href_attribute(value, opening + 2, start - 1)
        if href is None:
            continue
        if _ANCHOR_END.search(value, start) is None:
            return
        for closing_tag, closing_end, closing, _end in tags:
            if closing_tag == "a" and closing_end:
                yield href, value[start:closing]
                break
        else:
            return
