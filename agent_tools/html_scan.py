"""Forward-only extraction of HTML titles and anchor links without backtracking."""

from __future__ import annotations

import re
from collections.abc import Iterator

from .base import HTML_TAG_WHITESPACE as _WHITESPACE, scan_html_tag_end


_TITLE_START = re.compile(r"<title(?=[\s/>])", re.IGNORECASE)
_TITLE_END = re.compile(r"</title>", re.IGNORECASE)
_ANCHOR_START = re.compile(r"<a(?=[\s/>])", re.IGNORECASE)
_ANCHOR_END = re.compile(r"</a>", re.IGNORECASE)


def first_title_contents(value: str) -> str:
    """Return the first complete title's contents, or an empty string."""
    opening = _TITLE_START.search(value)
    if opening is None:
        return ""
    start = scan_html_tag_end(value, opening.end())
    if start is None:
        return ""
    closing = _TITLE_END.search(value, start)
    return "" if closing is None else value[start:closing.start()]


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
    index = 0
    while opening := _ANCHOR_START.search(value, index):
        start = scan_html_tag_end(value, opening.end())
        if start is None:
            return
        href = _href_attribute(value, opening.end(), start - 1)
        if href is None:
            index = start
            continue
        closing = _ANCHOR_END.search(value, start)
        if closing is None:
            return
        yield href, value[start:closing.start()]
        index = closing.end()
