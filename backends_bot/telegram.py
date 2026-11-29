"""Telegram adapter: wires python-telegram-bot events to BotPlatform."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re

os.environ.setdefault("PTB_TIMEDELTA", "1")

from telegram import Update
from telegram.error import BadRequest, NetworkError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..config import (
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MESSAGE_QUEUE_SIZE,
    DEFAULT_RECENT_WORKSPACE_LIMIT,
)
from .. import workspace
from ..utils import split_text_chunks
from .base import (
    AttachmentInfo,
    BotContext,
    BotPlatform,
    COMMAND_NAMES,
    MessageHandle,
    NO_WORKSPACE_TEXT,
    PlatformNotReadyError,
    UploadTooLargeError,
    copy_file_with_limit_async,
    download_http_file,
    ensure_upload_dir,
    is_http_url,
    reserve_upload_path,
    upload_limit_message,
)
from .formatting import (
    escape_html_entities,
    render_fenced_markdown,
    render_headings_and_bold,
    render_inline_code,
    strip_html_markup,
)

logger = logging.getLogger(__name__)

_TELEGRAM_PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_TELEGRAM_TEXT_LIMIT = 4096
_TELEGRAM_SEND_MAX_ATTEMPTS = 5
_TELEGRAM_SEND_MAX_DELAY_SEC = 60.0
_TELEGRAM_HTML_TOKEN_RE = re.compile(
    r"</?(?:b|i|s|code|pre)>|&(?:amp|lt|gt);|[^<&]+|.", re.DOTALL,
)


def _telegram_message_id(handle: MessageHandle) -> int:
    """Parse a Telegram message id, rejecting junk instead of ValueError.

    Callers pass ``MessageHandle.message_id`` (a string). A bool, float,
    or non-numeric string surfaces ``TelegramApiError``-style context via
    ValueError with a clear message rather than a bare ``int()`` stack.
    """
    raw = handle.message_id
    if isinstance(raw, bool):
        raise ValueError(f"invalid Telegram message id: {raw!r}")
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"invalid Telegram message id: {raw!r}",
        ) from exc

_TELEGRAM_ITALIC_STAR_RE = re.compile(r"(?<!\w)\*([^*]+?)\*(?!\w)")
_TELEGRAM_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_]+?)_(?!\w)")
_TELEGRAM_STRIKE_RE = re.compile(r"~~(.+?)~~")


def _telegram_retry_delay(exc: BaseException) -> float | None:
    """Return the wait Telegram requests before a flood-control retry.

    python-telegram-bot raises ``RetryAfter`` (with ``retry_after`` seconds)
    when we hit flood control. Network blips (``TimedOut``/``NetworkError``)
    get a short 1s backoff. Anything else returns None (fail, don't retry).
    """
    retry_after = getattr(exc, "retry_after", None)
    if isinstance(retry_after, bool) or retry_after is None:
        # A bool is not a duration.
        pass
    else:
        try:
            seconds = retry_after.total_seconds() if hasattr(
                retry_after, "total_seconds",
            ) else float(retry_after)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(seconds):
            if seconds == float("inf"):
                return _TELEGRAM_SEND_MAX_DELAY_SEC
            return None
        if seconds < 0:
            return None
        return min(seconds + 0.5, _TELEGRAM_SEND_MAX_DELAY_SEC)
    if isinstance(exc, NetworkError):
        return 1.0
    return None


def _rich_telegram_chunks(text: str) -> list[str]:
    """Split rendered HTML, balancing tags and keeping entities intact."""
    html = _md_to_html(text)
    if len(html) <= _TELEGRAM_TEXT_LIMIT:
        return [html]
    chunks: list[str] = []
    tags: list[str] = []
    parts: list[str] = []
    length = 0

    def closing_tags() -> str:
        return "".join(f"</{tag}>" for tag in reversed(tags))

    def flush() -> None:
        nonlocal parts, length
        chunks.append("".join(parts) + closing_tags())
        prefix = "".join(f"<{tag}>" for tag in tags)
        parts = [prefix] if prefix else []
        length = len(prefix)

    for match in _TELEGRAM_HTML_TOKEN_RE.finditer(html):
        token = match.group()
        if token.startswith("<"):
            closing = token.startswith("</")
            tag = token[2:-1] if closing else token[1:-1]
            if closing and (not tags or tags[-1] != tag):
                # Malformed nested Markdown can render crossing tags. Preserve
                # its text without carrying invalid tag state across chunks.
                return [
                    escape_html_entities(chunk)
                    for chunk in split_text_chunks(
                        strip_html_markup(html), _TELEGRAM_TEXT_LIMIT // 5,
                    )
                ]
            reserve = len(closing_tags()) + (-len(token) if closing else len(tag) + 3)
            if length + len(token) + reserve > _TELEGRAM_TEXT_LIMIT:
                flush()
            parts.append(token)
            length += len(token)
            if closing:
                tags.pop()
            else:
                tags.append(tag)
            continue

        offset = 0
        atomic = token.startswith("&")
        while offset < len(token):
            available = _TELEGRAM_TEXT_LIMIT - length - len(closing_tags())
            if available < (len(token) if atomic else 1):
                flush()
                continue
            piece = token if atomic else token[offset:offset + available]
            parts.append(piece)
            length += len(piece)
            offset += len(piece)
    if parts:
        chunks.append("".join(parts) + closing_tags())
    return chunks


def _md_to_html(text: str) -> str:
    """Convert common Markdown to Telegram-compatible HTML."""
    return render_fenced_markdown(
        text,
        render_line=_html_line,
        render_code_block=_html_code_block,
    )


def _html_line(line: str) -> str:
    return render_inline_code(
        line, render_prose=_html_prose,
        render_code=lambda code: f"<code>{escape_html_entities(code)}</code>",
    )


def _html_prose(line: str) -> str:
    line = escape_html_entities(line)
    # Substring guards skip the regex for plain lines.
    line = render_headings_and_bold(line, r"<b>\1</b>")
    if "*" in line:
        line = _TELEGRAM_ITALIC_STAR_RE.sub(r"<i>\1</i>", line)
    if "_" in line:
        line = _TELEGRAM_ITALIC_UNDER_RE.sub(r"<i>\1</i>", line)
    if "~~" in line:
        line = _TELEGRAM_STRIKE_RE.sub(r"<s>\1</s>", line)
    return line


def _html_code_block(lines: list[str]) -> list[str]:
    escaped = escape_html_entities("\n".join(lines))
    return [f"<pre>{escaped}</pre>"]


class TelegramBot(BotPlatform):
    """One-to-one adapter around a python-telegram-bot Application."""

    def __init__(
        self,
        token: str,
        user_ids: list[int | str],
        *,
        recent_limit: int = DEFAULT_RECENT_WORKSPACE_LIMIT,
        max_queue_size: int = DEFAULT_MESSAGE_QUEUE_SIZE,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ):
        super().__init__(
            user_ids,
            recent_limit=recent_limit,
            max_queue_size=max_queue_size,
            max_upload_bytes=max_upload_bytes,
        )
        self.token = token
        self.app: Application | None = None

    @property
    def platform_id(self) -> str:
        # Each Telegram bot has its own stable numeric platform identity.
        if self.app is None:
            raise RuntimeError("platform_id is only valid after start()")
        return str(self.app.bot.id)

    async def send_text(
        self, chat_id: str, text: str, *, rich: bool = False,
    ) -> MessageHandle | None:
        if not text:
            return None
        if not rich:
            # Plain replies can exceed the cap: split losslessly.
            last: MessageHandle | None = None
            for chunk in split_text_chunks(text, _TELEGRAM_TEXT_LIMIT):
                msg = await self.app.bot.send_message(
                    chat_id=chat_id, text=chunk,
                )
                last = MessageHandle(
                    chat_id=str(chat_id), message_id=str(msg.message_id),
                )
            return last

        last: MessageHandle | None = None
        for chunk in _rich_telegram_chunks(text):
            if not chunk.strip():
                continue
            try:
                msg = await self.app.bot.send_message(
                    chat_id=chat_id, text=chunk, parse_mode="HTML",
                )
            except BadRequest:
                # Rejected markup is safe to resend as plain text. Network
                # errors can lose the acknowledgement of an accepted send.
                plain = strip_html_markup(chunk)
                if not plain.strip():
                    continue
                msg = await self.app.bot.send_message(
                    chat_id=chat_id, text=plain,
                )
            last = MessageHandle(
                chat_id=str(chat_id), message_id=str(msg.message_id),
            )
        return last

    async def edit_text(
        self, handle: MessageHandle, text: str, *, rich: bool = False,
    ) -> None:
        if not rich:
            await self.app.bot.edit_message_text(
                chat_id=handle.chat_id,
                message_id=_telegram_message_id(handle),
                text=text,
            )
            return

        html = _md_to_html(text)
        try:
            await self.app.bot.edit_message_text(
                chat_id=handle.chat_id,
                message_id=_telegram_message_id(handle),
                text=html,
                parse_mode="HTML",
            )
        except BadRequest:
            plain = strip_html_markup(html)
            await self.app.bot.edit_message_text(
                chat_id=handle.chat_id,
                message_id=_telegram_message_id(handle),
                text=plain,
            )

    async def delete_message(self, handle: MessageHandle) -> None:
        await self.app.bot.delete_message(
            chat_id=handle.chat_id,
            message_id=_telegram_message_id(handle),
        )

    async def send_file(self, chat_id: str, path: str) -> None:
        self._check_upload_path(path)
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        if ext in _TELEGRAM_PHOTO_EXTENSIONS:
            try:
                await self._send_file_with_retry(
                    lambda file_handle: self.app.bot.send_photo(
                        chat_id=chat_id, photo=file_handle, filename=name,
                    ),
                    path,
                )
                return
            except Exception:
                logger.warning(
                    "Failed to send %s as photo; falling back to document",
                    path,
                    exc_info=True,
                )
        await self._send_file_with_retry(
            lambda file_handle: self.app.bot.send_document(
                chat_id=chat_id, document=file_handle, filename=name,
            ),
            path,
        )

    async def _send_file_with_retry(
        self, sender, path: str,
    ) -> None:
        """Upload one file, honoring Telegram flood-control waits.

        Many attachments in one reply trip Telegram's per-chat flood
        control (``RetryAfter``). Each attempt reopens the file (the
        previous file object is consumed/closed by the failed call), then
        sleeps the server-requested ``retry_after`` before retrying.
        Non-rate-limit errors still fail fast after the photo fallback.
        """
        last_exc: BaseException | None = None
        for attempt in range(1, _TELEGRAM_SEND_MAX_ATTEMPTS + 1):
            try:
                with open(path, "rb") as file_handle:
                    await sender(file_handle)
                return
            except Exception as exc:
                last_exc = exc
                parsed = _telegram_retry_delay(exc)
                if parsed is None:
                    raise
                if attempt >= _TELEGRAM_SEND_MAX_ATTEMPTS:
                    break
                delay = parsed
                logger.warning(
                    "Telegram throttled upload of %s (attempt %d/%d); "
                    "retrying in %.1fs: %s",
                    os.path.basename(path),
                    attempt,
                    _TELEGRAM_SEND_MAX_ATTEMPTS,
                    delay,
                    exc,
                )
            await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def start(self) -> None:
        self.app = (
            Application.builder()
            .token(self.token)
            .concurrent_updates(True)
            .build()
        )

        for name in COMMAND_NAMES:
            self.app.add_handler(
                CommandHandler(name, self._make_command_handler(name)),
            )
        self.app.add_handler(
            MessageHandler(
                filters.COMMAND & filters.UpdateType.MESSAGE,
                self._on_command_fallback,
            ),
        )

        attachment_filter = (
            filters.Document.ALL
            | filters.PHOTO
            | filters.AUDIO
            | filters.VIDEO
            | filters.VOICE
            | filters.VIDEO_NOTE
        )
        self.app.add_handler(
            MessageHandler(
                attachment_filter & filters.UpdateType.MESSAGE,
                self._on_file,
            ),
        )
        self.app.add_handler(
            MessageHandler(
                filters.TEXT & ~filters.COMMAND & filters.UpdateType.MESSAGE,
                self._on_text,
            ),
        )

        try:
            await self.app.initialize()
            await self.app.start()
            await self._start_daemon_services()
            assert self.app.updater is not None
            await self.app.updater.start_polling(drop_pending_updates=True)
        except BaseException as exc:
            try:
                await self.stop()
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    "Telegram startup failed and its cleanup failed",
                    [exc, cleanup_error],
                ) from None
            if isinstance(exc, NetworkError):
                raise PlatformNotReadyError(f"Telegram is not ready: {exc}") from exc
            raise
        logger.info("Telegram bot started polling.")

    async def stop(self) -> None:
        try:
            await self._stop_daemon_services()
        finally:
            if self.app:
                app = self.app
                try:
                    if app.updater is not None and app.updater.running:
                        await app.updater.stop()
                finally:
                    try:
                        if app.running:
                            await app.stop()
                    finally:
                        try:
                            await app.shutdown()
                        finally:
                            self.app = None
                logger.info("Telegram bot stopped.")

    def _make_command_handler(self, name: str):
        async def handler(
            update: Update, context: ContextTypes.DEFAULT_TYPE,
        ) -> None:
            if not self._precheck(update):
                return
            args = " ".join(context.args) if context.args else ""
            ctx = self._build_context(
                update, text="", command=name, args=args,
            )
            if ctx is None:
                return
            await self.dispatch_command(ctx)
        return handler

    async def _on_command_fallback(
        self, update: Update, _context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self._precheck(update):
            return
        text = (update.message.text or "").strip() if update.message else ""
        if not text.startswith("/"):
            return
        parts = text[1:].split(None, 1)
        if not parts:
            return
        raw_cmd = parts[0]
        command = raw_cmd if "/" in raw_cmd else raw_cmd.split("@", 1)[0]
        args = parts[1] if len(parts) > 1 else ""
        ctx = self._build_context(update, text="", command=command, args=args)
        if ctx is None:
            return
        await self.dispatch_command(ctx)

    async def _on_text(
        self, update: Update, _context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self._precheck(update):
            return
        text = (update.message.text or "").strip()
        ctx = self._build_context(update, text=text)
        if ctx is None:
            return
        await self.dispatch_text(ctx)

    async def _reply_file_error(self, update: Update, text: str) -> None:
        """Reply to a file event when its context can still be resolved."""
        ctx = self._build_context(update, text="")
        if ctx:
            await ctx.reply_text(text)

    async def _on_file(
        self, update: Update, _context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        if not self._precheck(update):
            return
        message = update.message
        caption = (message.caption or "").strip()
        ctx = self._build_context(update, text=caption)
        if ctx is None or await self._dispatch_known_command_text(ctx):
            return
        ws = workspace.get_current(ctx.user_id, self.platform_id)

        if message.document:
            media = message.document
            filename = (
                message.document.file_name
                or f"file_{message.document.file_id}"
            )
            kind = "document"
        elif message.photo:
            media = message.photo[-1]
            filename = f"photo_{media.file_id}.jpg"
            kind = "photo"
        elif message.audio:
            media = message.audio
            filename = (
                message.audio.file_name
                or f"audio_{message.audio.file_id}.ogg"
            )
            kind = "audio"
        elif message.video:
            media = message.video
            filename = (
                message.video.file_name
                or f"video_{message.video.file_id}.mp4"
            )
            kind = "video"
        elif message.voice:
            media = message.voice
            filename = f"voice_{message.voice.file_id}.ogg"
            kind = "voice"
        elif message.video_note:
            media = message.video_note
            filename = f"videonote_{message.video_note.file_id}.mp4"
            kind = "video note"
        else:
            return

        try:
            self._check_upload_size(getattr(media, "file_size", None))
        except UploadTooLargeError:
            await self._reply_file_error(
                update, upload_limit_message(self.max_upload_bytes),
            )
            return

        telegram_file = await media.get_file()
        try:
            # getFile may supply size; reject first.
            self._check_upload_size(getattr(telegram_file, "file_size", None))
        except UploadTooLargeError:
            await self._reply_file_error(
                update, upload_limit_message(self.max_upload_bytes),
            )
            return

        filename = os.path.basename(filename) or f"file_{telegram_file.file_id}"

        if not ws or not os.path.isdir(ws):
            await ctx.reply_text(NO_WORKSPACE_TEXT)
            return

        try:
            upload_dir = ensure_upload_dir(ws)
            with reserve_upload_path(upload_dir, filename) as local_path:
                await _download_telegram_file(
                    telegram_file, local_path, self.max_upload_bytes,
                )
        except UploadTooLargeError:
            await self._reply_file_error(
                update, upload_limit_message(self.max_upload_bytes),
            )
            return
        except Exception as exc:
            await self._reply_file_error(update, f"Failed to download file: {exc}")
            return

        ctx.text = ""
        ctx.attachment = AttachmentInfo(local_path, filename, kind, caption)
        await self.dispatch_file(ctx)

    def _precheck(self, update: Update) -> bool:
        """Reject events without an effective_user or from non-whitelisted users.

        Runs before any side effects (file download, subprocess spawn) so an
        unauthorized user can't cause work to happen.
        """
        user = update.effective_user
        if user is None:
            return False
        chat = update.effective_chat
        chat_id = str(chat.id) if chat else ""
        if not self.authorized(str(user.id), chat_id):
            logger.warning(
                "Unauthorized access attempt from user %s (%s)",
                user.id, user.full_name,
            )
            return False
        return True

    async def send_startup_messages(
        self, version: str, commit_date: str,
    ) -> None:
        """Greet each authorized user with their current workspace info."""
        for uid in self.notify_targets:
            ws = workspace.get_current(uid, self.platform_id)
            msg = (
                f"Cozter started.\nVersion: {version}\nUpdated: {commit_date}"
            )
            if ws:
                msg += f"\nWorkspace: {ws}"
            else:
                msg += "\nNo workspace selected. Use /new or /open."
            try:
                await self.send_text(uid, msg)
            except Exception as exc:
                logger.warning(
                    "Failed to notify user %s: %s", uid, exc,
                )

    def _build_context(
        self,
        update: Update,
        *,
        text: str,
        command: str | None = None,
        args: str = "",
        attachment: AttachmentInfo | None = None,
    ) -> BotContext | None:
        if not update.effective_user:
            return None
        return self.make_context(
            update.effective_user.id,
            update.effective_chat.id,
            text=text,
            command=command,
            args=args,
            attachment=attachment,
        )


async def _download_telegram_file(
    telegram_file: object,
    local_path: str,
    max_upload_bytes: int,
) -> None:
    """Stream a Telegram file into an atomically-created bounded upload.

    ``python-telegram-bot``'s convenient ``download_to_drive`` first
    materializes the complete response in memory, then writes it to disk.
    That is unsafe when an update lacks a trustworthy ``file_size``. Files
    returned by ``get_file`` carry either a signed HTTP(S) URL or a local Bot
    API path, both of which can be copied while enforcing our own byte cap.
    """
    file_path = getattr(telegram_file, "file_path", None)
    if not isinstance(file_path, str) or not file_path:
        raise RuntimeError("Telegram did not supply an attachment download path")

    get_encoded_url = getattr(telegram_file, "_get_encoded_url", None)
    url = get_encoded_url() if callable(get_encoded_url) else file_path
    if not isinstance(url, str):
        raise RuntimeError("Telegram supplied an invalid attachment download URL")

    if is_http_url(url):
        await download_http_file(url, local_path, max_upload_bytes)
        return

    await copy_file_with_limit_async(
        file_path, local_path, max_upload_bytes,
    )
