"""Slack Socket Mode adapter wiring events and commands to BotPlatform."""

from __future__ import annotations

import asyncio
import logging
import os
import re

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import (
    AsyncSocketModeHandler,
)
from slack_sdk.errors import SlackApiError

from ..config import (
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MESSAGE_QUEUE_SIZE,
    DEFAULT_RECENT_WORKSPACE_LIMIT,
)
from ..utils import split_text_chunks
from .base import (
    AttachmentInfo,
    BotPlatform,
    COMMAND_NAMES,
    MessageHandle,
    PlatformNotReadyError,
    UploadTooLargeError,
    attachment_kind_from_mime,
    bounded_retry_delay,
    download_http_file,
    reserve_upload_path,
    retry_rate_limited,
    upload_limit_message,
    upload_size_exceeds_limit,
)
from .formatting import (
    ITALIC_STAR_RE, STRIKE_RE, escape_html_entities, fence_closes,
    match_fence_open, render_fenced_markdown, render_headings_and_bold,
    render_inline_code, unused_format_marker,
)

logger = logging.getLogger(__name__)


# Ordinary prose uses cheap PUA placeholders; collisions get private markers.
_BOLD_OPEN = ""
_BOLD_CLOSE = ""


def _replace_bold_match(match: re.Match) -> str:
    """Wrap group(1) in bold placeholders (module-level for perf)."""
    return _BOLD_OPEN + match.group(1) + _BOLD_CLOSE


def _md_to_mrkdwn(text: str) -> str:
    """Convert Markdown to Slack mrkdwn (single *, _, ~ and triple backticks)."""
    return render_fenced_markdown(
        text,
        render_line=_mrkdwn_line,
        render_code_block=_mrkdwn_code_block,
    )


def _mrkdwn_line(line: str) -> str:
    return render_inline_code(
        line, render_prose=_mrkdwn_prose,
        render_code=lambda code: f"`{escape_html_entities(code)}`",
    )


def _mrkdwn_prose(line: str) -> str:
    line = escape_html_entities(line)
    bold_open, bold_close = _BOLD_OPEN, _BOLD_CLOSE
    replace_bold = _replace_bold_match
    if bold_open in line or bold_close in line:
        bold_open = unused_format_marker(line, bold_open)
        bold_close = unused_format_marker(line, bold_close)

        def collision_safe_replace_bold(match: re.Match) -> str:
            return bold_open + match.group(1) + bold_close

        replace_bold = collision_safe_replace_bold

    line = render_headings_and_bold(line, replace_bold)
    if "*" in line:
        line = ITALIC_STAR_RE.sub(r"_\1_", line)
    if "~~" in line:
        line = STRIKE_RE.sub(r"~\1~", line)
    if bold_open in line:
        line = line.replace(bold_open, "*").replace(bold_close, "*")
    return line


def _mrkdwn_code_block(lines: list[str]) -> list[str]:
    return ["```", *(escape_html_entities(line) for line in lines), "```"]


_SLACK_MAX_CHARS = 39_000
_SLACK_MARKDOWN_LIMIT = 12_000
_SLACK_SEND_MAX_ATTEMPTS = 5
_SLACK_SEND_MAX_DELAY_SEC = 60.0


def _slack_retry_delay(error: SlackApiError) -> float | None:
    """Return Slack's requested Retry-After wait for rate limits, else None."""
    response = getattr(error, "response", None)
    if response is None:
        return None
    data = response.data if hasattr(response, "data") else None
    headers = getattr(response, "headers", None) or {}
    has_retry_after = (
        "Retry-After" in headers or "retry-after" in headers
    )
    if isinstance(data, dict):
        code = data.get("error")
        # Throttle = ratelimited or bare Retry-After.
        if code is not None and code != "ratelimited":
            return None
        if code is None and not has_retry_after:
            return None
    elif not has_retry_after:
        return None
    raw = headers.get("Retry-After", headers.get("retry-after", "1"))
    return bounded_retry_delay(
        raw, max_delay=_SLACK_SEND_MAX_DELAY_SEC, invalid_default=1.0,
    )


async def _call_slack_with_retry(description: str, method, **kwargs):
    """Call a Slack API method and retry on ``Retry-After`` rate limits."""
    return await retry_rate_limited(
        lambda: method(**kwargs),
        max_attempts=_SLACK_SEND_MAX_ATTEMPTS,
        retry_delay=lambda exc, _attempt: _slack_retry_delay(exc),
        on_retry=lambda attempt, delay, _exc: logger.warning(
            "Slack throttled %s (attempt %d/%d); retrying in %.1fs",
            description,
            attempt,
            _SLACK_SEND_MAX_ATTEMPTS,
            delay,
        ),
        error_types=SlackApiError,
        sleep_fn=asyncio.sleep,
    )


def _fence_open(line: str) -> tuple[str, str] | None:
    """Return the original opener and marker for a fenced code block."""
    match = match_fence_open(line)
    if match is None:
        return None
    return line.strip(), match.group(1)


def _split_slack_markdown(
    text: str, limit: int = _SLACK_MARKDOWN_LIMIT,
) -> list[str]:
    """Split Markdown within Slack's limit while closing and reopening fenced blocks."""
    if len(text) <= limit:
        return [text]

    max_marker = 0
    events: list[tuple[int, int, tuple[str, str] | None]] = []
    source_fence: tuple[str, str] | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if source_fence is not None:
            if fence_closes(line, source_fence[1]):
                source_fence = None
                events.append((offset, offset + len(line), None))
        else:
            source_fence = _fence_open(line)
            if source_fence is not None:
                max_marker = max(max_marker, len(source_fence[1]))
                events.append((offset, offset + len(line), source_fence))
        offset += len(line)
    chunks: list[str] = []
    active_fence: tuple[str, str] | None = None
    event_index = 0
    start = 0
    line_breaks = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
    while start < len(text):
        prefix = f"{active_fence[0]}\n" if active_fence else ""
        reserve = len(active_fence[1]) if active_fence else max_marker
        budget = limit - len(prefix) - reserve - bool(reserve)
        if budget < 1:
            return split_text_chunks(text, limit)
        if len(text) - start <= budget:
            end = len(text)
        else:
            newline = text.rfind("\n", start, start + budget)
            end = newline + 1 if newline >= 0 else start + budget
        probe = event_index
        while probe < len(events):
            event_start, event_end, after_event = events[probe]
            if event_start >= end:
                break
            if event_start > start and (after_event is not None or event_end > end):
                end = event_start
                break
            if event_end > end:
                event_text = text[start:event_end]
                suffix = len(after_event[1]) + (not event_text.endswith("\n")) if after_event else 0
                if len(prefix) + len(event_text) + suffix > limit:
                    return split_text_chunks(text, limit)
                end = event_end
                break
            probe += 1
        if end < len(text) and text[end - 1] not in line_breaks and text[end] in " \t`~":
            safe = end
            while safe > start and text[safe - 1] in " \t`~":
                safe -= 1
            if safe > start and text[safe - 1] not in line_breaks:
                end = safe - 1
        if end <= start:
            return split_text_chunks(text, limit)
        while event_index < len(events) and events[event_index][1] <= end:
            active_fence = events[event_index][2]
            event_index += 1
        raw_chunk = text[start:end]
        chunk = prefix + raw_chunk
        if active_fence:
            if not chunk.endswith("\n"):
                chunk += "\n"
            chunk += active_fence[1]
        if len(chunk) > limit:
            return split_text_chunks(text, limit)
        chunks.append(chunk)
        start = end

    return chunks


async def _call_rich_markdown(method, markdown: str, **kwargs):
    """Call a Slack message method with the native Markdown payload."""
    return await method(
        text=markdown,
        blocks=[{"type": "markdown", "text": markdown}],
        **kwargs,
    )


async def _post_rich_markdown(client, chat_id: str, markdown: str) -> dict:
    """Post one native-Markdown payload."""
    return await _call_rich_markdown(
        client.chat_postMessage, markdown, channel=chat_id,
    )


async def _update_rich_markdown(
    client, handle: MessageHandle, markdown: str,
) -> None:
    """Update a short native-Markdown message."""
    await _call_rich_markdown(
        client.chat_update,
        markdown,
        channel=handle.chat_id,
        ts=handle.message_id,
    )


class SlackBot(BotPlatform):
    """Slack Socket-Mode adapter."""

    def __init__(
        self,
        bot_token: str,
        app_token: str,
        channel_ids: list[str],
        *,
        recent_limit: int = DEFAULT_RECENT_WORKSPACE_LIMIT,
        max_queue_size: int = DEFAULT_MESSAGE_QUEUE_SIZE,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ):
        super().__init__(
            channel_ids,
            recent_limit=recent_limit,
            max_queue_size=max_queue_size,
            max_upload_bytes=max_upload_bytes,
        )
        self.bot_token = bot_token
        self.app_token = app_token
        self.app: AsyncApp | None = None
        self._handler: AsyncSocketModeHandler | None = None
        self._bot_user_id: str | None = None

    @property
    def platform_id(self) -> str:
        if self._bot_user_id is None:
            raise RuntimeError("platform_id is only valid after start()")
        return f"slack:{self._bot_user_id}"

    def authorized(self, user_id: str, chat_id: str) -> bool:
        """Slack authorization is channel-scoped: allow if *chat_id* is listed."""
        return str(chat_id) in self.notify_targets

    async def send_text(
        self, chat_id: str, text: str, *, rich: bool = False,
    ) -> MessageHandle | None:
        if not text:
            return None
        assert self.app is not None
        client = self.app.client
        last: MessageHandle | None = None
        chunks = _split_slack_markdown(text) if rich else split_text_chunks(text, _SLACK_MAX_CHARS)
        for chunk in chunks:
            if not chunk.strip():
                continue
            response = (
                await _post_rich_markdown(client, chat_id, chunk)
                if rich else await client.chat_postMessage(channel=chat_id, text=chunk)
            )
            last = MessageHandle(
                chat_id=str(chat_id), message_id=str(response["ts"]),
            )
        return last

    async def edit_text(
        self, handle: MessageHandle, text: str, *, rich: bool = False,
    ) -> None:
        assert self.app is not None
        if not rich:
            await self.app.client.chat_update(
                channel=handle.chat_id, ts=handle.message_id, text=text,
            )
            return

        chunks = _split_slack_markdown(text)
        if len(chunks) == 1:
            await _update_rich_markdown(self.app.client, handle, chunks[0])
            return

        await self.app.client.chat_update(
            channel=handle.chat_id,
            ts=handle.message_id,
            text=_md_to_mrkdwn(text),
        )

    async def delete_message(self, handle: MessageHandle) -> None:
        assert self.app is not None
        await self.app.client.chat_delete(
            channel=handle.chat_id, ts=handle.message_id,
        )

    async def send_file(self, chat_id: str, path: str) -> None:
        self._check_upload_path(path)
        assert self.app is not None
        name = os.path.basename(path)
        await _call_slack_with_retry(
            f"upload of {name}",
            self.app.client.files_upload_v2,
            channel=chat_id,
            file=path,
            filename=name,
        )

    async def start(self) -> None:
        import aiohttp

        try:
            self.app = AsyncApp(token=self.bot_token)

            auth = await self.app.client.auth_test()
            self._bot_user_id = auth["user_id"]

            for name in COMMAND_NAMES:
                self.app.command(f"/{name}")(self._make_command_handler(name))

            self.app.event("message")(self._on_message)
            self.app.event("app_mention")(self._on_app_mention)

            self._handler = AsyncSocketModeHandler(self.app, self.app_token)
            await self._start_daemon_services()
            await self._handler.connect_async()
        except BaseException as exc:
            await self._cleanup_failed_start("Slack", exc)
            if (
                isinstance(exc, (aiohttp.ClientError, TimeoutError, OSError))
                or (isinstance(exc, SlackApiError) and _slack_retry_delay(exc) is not None)
            ):
                raise PlatformNotReadyError(f"Slack is not ready: {exc}") from exc
            raise
        logger.info(
            "Slack bot started in Socket Mode (bot_user=%s).",
            self._bot_user_id,
        )

    async def stop(self) -> None:
        try:
            await self._stop_daemon_services()
        finally:
            try:
                if self._handler is not None:
                    try:
                        await self._handler.close_async()
                    except Exception:
                        logger.exception("Error during Slack socket close")
            finally:
                self._handler = None
                self.app = None
        logger.info("Slack bot stopped.")

    _ALLOWED_SUBTYPES = frozenset({None, "file_share"})

    def _make_command_handler(self, name: str):
        async def handler(ack, command, **_kwargs) -> None:
            await ack()
            user_id = str(command.get("user_id") or "")
            channel = str(command.get("channel_id") or "")
            if not self.authorized(user_id, channel):
                logger.warning(
                    "Unauthorized Slack command /%s in channel=%s from user=%s",
                    name, channel, user_id,
                )
                return
            args = (command.get("text") or "").strip()
            context = self.make_context(user_id, channel, command=name, args=args)
            try:
                await self.dispatch_command(context)
            except Exception:
                logger.exception("Slack command /%s failed", name)
        return handler

    async def _on_message(
        self, event, *, from_app_mention: bool = False, **_kwargs,
    ) -> None:
        if event.get("subtype") not in self._ALLOWED_SUBTYPES:
            return
        user_id = str(event.get("user") or "")
        channel = str(event.get("channel") or "")
        if (
            event.get("bot_id")
            or user_id == self._bot_user_id
            or not user_id
            or not channel
        ):
            return
        if not self.authorized(user_id, channel):
            return

        text = (event.get("text") or "").strip()
        # message + app_mention: the latter owns it.
        marker = (
            f"<@{self._bot_user_id}>" if self._bot_user_id is not None else ""
        )
        if not from_app_mention and marker and marker in text:
            return
        files = event.get("files") or []
        context = self.make_context(user_id, channel, text=text)

        if files:
            if not await self._dispatch_known_command_text(context):
                await self._handle_files(event, files, text)
            return

        if text:
            await self.dispatch_text(context)

    async def _on_app_mention(self, event, **_kwargs) -> None:
        """Handle a Slack ``@bot`` mention by stripping the bot tag and running normal input."""
        text = str(event.get("text") or "")
        if self._bot_user_id is None:
            return
        marker = f"<@{self._bot_user_id}>"
        if marker not in text:
            return
        text = text.replace(marker, "").strip()
        await self._on_message(
            {**event, "text": text}, from_app_mention=True,
        )

    async def _handle_files(
        self, event: dict, files: list[dict], caption: str,
    ) -> None:
        user_id = str(event["user"])
        channel = str(event["channel"])
        reply_context = self.make_context(user_id, channel, text=caption)
        upload_dir = await self._attachment_upload_dir(reply_context)
        if upload_dir is None:
            return

        async def reply_too_large(filename: str) -> None:
            await reply_context.reply_text(
                f"Not downloading {filename}: "
                f"{upload_limit_message(self.max_upload_bytes)}",
            )

        for attached_file in files:
            filename = os.path.basename(attached_file.get("name") or "")
            if not filename:
                filename = attached_file.get("id") or "file"
            if upload_size_exceeds_limit(
                attached_file.get("size"), self.max_upload_bytes,
            ):
                await reply_too_large(filename)
                continue
            url = attached_file.get("url_private_download") or attached_file.get("url_private")
            if not url:
                continue
            kind = attachment_kind_from_mime(attached_file.get("mimetype"))
            try:
                with reserve_upload_path(upload_dir, filename) as local_path:
                    await _download_private(
                        url,
                        self.bot_token,
                        local_path,
                        max_upload_bytes=self.max_upload_bytes,
                    )
            except UploadTooLargeError:
                await reply_too_large(filename)
                continue
            except Exception as error:
                await reply_context.reply_text(
                    f"Failed to download {filename}: {error}"
                )
                continue

            await self.dispatch_file(self.make_context(
                user_id, channel,
                attachment=AttachmentInfo(local_path, filename, kind, caption),
            ))


async def _download_private(
    url: str,
    bot_token: str,
    local_path: str,
    *,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> None:
    """Download a bounded ``url_private`` file using the bot token."""
    headers = {"Authorization": f"Bearer {bot_token}"}
    await download_http_file(
        url, local_path, max_upload_bytes, headers=headers,
    )
