"""Shared formatting helpers for chat platform adapters."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INLINE_CODE_RE = re.compile(r"`([^`]+?)`")
FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"__(.+?)__")
ITALIC_STAR_RE = re.compile(r"(?<!\w)\*([^*]+?)\*(?!\w)")
STRIKE_RE = re.compile(r"~~(.+?)~~")


LineRenderer = Callable[[str], str]
CodeBlockRenderer = Callable[[list[str]], list[str]]


def unused_format_marker(text: str, marker: str) -> str:
    """Append the shortest NUL suffix absent from *text*, in one scan.

    Formatting markers contain a non-NUL character, so a trailing NUL run
    cannot itself contain another marker. Include overlapping occurrences:
    two inline-code markers can share their boundary NUL.
    """
    longest_tail = -1
    start = text.find(marker)
    while start >= 0:
        end = start + len(marker)
        tail_end = end
        while tail_end < len(text) and text[tail_end] == "\x00":
            tail_end += 1
        longest_tail = max(longest_tail, tail_end - end)
        start = text.find(marker, start + 1)
    return marker + "\x00" * (longest_tail + 1)


def render_headings_and_bold(
    text: str, replacement: str | Callable[[re.Match[str]], str],
) -> str:
    """Apply the shared heading/bold rules before platform-specific italics."""
    if text[:1] == "#":
        text = HEADING_RE.sub(replacement, text)
    if "**" in text:
        text = _BOLD_STAR_RE.sub(replacement, text)
    if "__" in text:
        text = _BOLD_UNDER_RE.sub(replacement, text)
    return text


def render_inline_code(
    text: str, *, render_prose: LineRenderer, render_code: LineRenderer,
) -> str:
    """Keep inline code literal while formatting the surrounding Markdown."""
    if "`" not in text:
        return render_prose(text)
    marker = unused_format_marker(text, "\x00CODE\x00")
    blocks: list[str] = []

    def protect(match: re.Match[str]) -> str:
        token = f"{marker}{len(blocks)}{marker}"
        blocks.append(render_code(match.group(1)))
        return token

    rendered = render_prose(_INLINE_CODE_RE.sub(protect, text))
    if not blocks:
        return rendered
    return re.sub(
        re.escape(marker) + r"([0-9]+)" + re.escape(marker),
        lambda match: blocks[int(match.group(1))], rendered,
    )


def match_fence_open(line: str) -> re.Match[str] | None:
    """Match a code fence opener and reject backtick info text."""
    stripped = line.lstrip()
    if not stripped or stripped[0] not in ("`", "~"):
        return None
    match = FENCE_OPEN_RE.match(line)
    if match is None or (match.group(1)[0] == "`" and "`" in match.group(2)):
        return None
    return match


def fence_closes(line: str, marker: str) -> bool:
    """Whether *line* is a valid close for the active fenced block."""
    if not marker:
        return False
    stripped = line.strip()
    return (
        len(stripped) >= len(marker)
        and stripped.strip(marker[0]) == ""
    )


def iter_fenced_markdown(
    text: str,
) -> Iterator[tuple[bool, list[str]]]:
    """Yield normal lines and grouped fenced-code lines.

    The boolean is true for code blocks. Normal lines are yielded one at a
    time so callers can apply line-oriented Markdown rules without rebuilding
    the fence state machine.
    """
    fence_marker: str | None = None
    code_lines: list[str] = []

    if not isinstance(text, str):
        return
    for source_line in text.split("\n"):
        if fence_marker is not None:
            if fence_closes(source_line, fence_marker):
                yield True, code_lines
                code_lines = []
                fence_marker = None
            else:
                code_lines.append(source_line)
            continue

        opener = match_fence_open(source_line)
        if opener is not None:
            fence_marker = opener.group(1)
            continue
        yield False, [source_line]

    if fence_marker is not None and code_lines:
        yield True, code_lines


def render_fenced_markdown(
    text: str,
    *,
    render_line: LineRenderer,
    render_code_block: CodeBlockRenderer,
) -> str:
    """Render Markdown lines while preserving fenced code block grouping."""
    if not isinstance(text, str):
        return ""
    result: list[str] = []
    for is_code, lines in iter_fenced_markdown(text):
        if is_code:
            result.extend(render_code_block(lines))
        else:
            result.append(render_line(lines[0]))

    return "\n".join(result)


def escape_html_entities(text: str) -> str:
    """Escape ``&``, ``<``, ``>`` for HTML/mrkdwn-safe output.

    Shared by Telegram (HTML) and Slack (mrkdwn uses the same escapes).
    Pairs with :func:`strip_html_markup`, which reverses it.
    """
    if not isinstance(text, str):
        return ""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def strip_html_markup(text: str) -> str:
    """Drop simple HTML tags and unescape the entities we emit."""
    if not isinstance(text, str):
        return ""
    plain = _HTML_TAG_RE.sub("", text)
    return (
        plain.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
    )
