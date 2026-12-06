"""Chat-platform abstraction and shared command handlers.

Each concrete BotPlatform (telegram, slack, ...) is responsible for:
  1. Starting/stopping its framework and dispatching platform events.
  2. Building a BotContext per event and calling into the shared
     ``dispatch_command`` / ``dispatch_text`` / ``dispatch_file`` hooks.
  3. Providing the send/edit/delete/file primitives through the abstract
     methods at the bottom of BotPlatform.

All command logic lives here on BotPlatform itself, so the per-platform
adapters only deal with framework plumbing.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any, BinaryIO, ClassVar, TypeVar
from urllib.parse import urlparse

import aiohttp

from .. import (
    agent, backends_agent, colony, config, schedules, session, updater,
    workspace,
)
from ..queue_store import AdmissionResult, QueueStore, ScheduledOccurrence
from ..agent_tools.owned_worker import run_owned_worker
from ..utils import await_cancelled
from ..utils import clip_status_value
from ..utils import create_background_task
from ..utils import drain_queue as _drain_queue
from ..utils import ensure_lock
from ..utils import json_digest
from ..utils import load_json_object
from ..utils import IMAGE_EXTENSIONS
from ..utils import parse_decimal_int
from ..utils import probe_image_dimensions
from ..utils import save_json_object
from ..utils import raise_task_errors
from ..utils import try_parse_int
from ..utils import wait_all_settled
from ..backends_agent.base import DetachedTaskRef, DetachedTaskRequest

logger = logging.getLogger(__name__)
performance_logger = logging.getLogger("Cozter.performance")

_FileResult = TypeVar("_FileResult")
_DeliveryResult = TypeVar("_DeliveryResult")
_RetryResult = TypeVar("_RetryResult")


class QueueCapacityError(RuntimeError):
    """The configured waiting-work capacity has been reached."""


def bounded_retry_delay(
    raw: object,
    *,
    max_delay: float,
    padding: float = 0.5,
    invalid_default: float | None = None,
    allow_inf: bool = True,
) -> float | None:
    """Parse a retry-after value into a bounded non-negative delay."""
    if isinstance(raw, bool):
        return None
    try:
        total_seconds = getattr(raw, "total_seconds", None)
        delay = float(total_seconds() if callable(total_seconds) else raw)
    except (TypeError, ValueError, OverflowError):
        if invalid_default is None:
            return None
        delay = invalid_default
    if not math.isfinite(delay):
        if allow_inf and delay == float("inf"):
            return max_delay
        return None
    if delay < 0:
        return None
    return min(delay + padding, max_delay)


async def retry_rate_limited(
    attempt_fn: Callable[[], Awaitable[_RetryResult]],
    *,
    max_attempts: int,
    retry_delay: Callable[[BaseException, int], float | None],
    on_retry: Callable[[int, float, BaseException], None] | None = None,
    error_types: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
) -> _RetryResult:
    """Retry *attempt_fn* across rate-limit waits up to *max_attempts*."""
    wait_fn = asyncio.sleep if sleep_fn is None else sleep_fn
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await attempt_fn()
        except error_types as exc:
            last_exc = exc
            delay = retry_delay(exc, attempt)
            if delay is None or attempt >= max_attempts:
                raise
            if on_retry is not None:
                on_retry(attempt, delay, exc)
        await wait_fn(delay)
    assert last_exc is not None
    raise last_exc


class PlatformNotReadyError(RuntimeError):
    """A platform dependency is temporarily unavailable during startup.

    Raise this only after the failed attempt has successfully released its
    resources. The daemon may then retry ``start`` on the same platform.
    Configuration, durable-state, and cleanup failures are not retryable.
    """


async def _run_owned_poll_tasks(tasks: list[asyncio.Task[None]]) -> None:
    """Keep worker cleanup owned when shutdown is cancelled repeatedly."""
    if not tasks:
        return
    group = asyncio.gather(*tasks)
    interrupted: asyncio.CancelledError | None = None
    try:
        # wait() prevents parent cancellation from repeatedly cancelling a
        # provider's already-running process/RPC cleanup through gather().
        await asyncio.wait((group,))
        group.result()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        interrupted = await wait_all_settled(tasks)
        # A child cancellation can finish gather before its siblings; all
        # siblings have now settled and its exception must still be consumed.
        with suppress(asyncio.CancelledError, Exception):
            group.result()
        if interrupted is not None:
            raise interrupted


async def run_durable_file_operation(
    lock: asyncio.Lock, operation: Callable[[], _FileResult], *,
    on_complete: Callable[[_FileResult], None] | None = None,
    required_cleanup: bool = False,
) -> _FileResult:
    """Run file I/O off-loop, retaining lock ownership through cancellation.

    A queued operation can be cancelled before it acquires its file lock,
    except required cleanup of a session which has already been created.
    Once submitted, its executor future must physically finish before this
    coroutine unwinds any caller-owned admission or delivery locks. Apply
    in-memory commit bookkeeping on the event loop before replaying a cancel.
    """
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            await lock.acquire()
            break
        except asyncio.CancelledError as error:
            if not required_cleanup:
                raise
            cancelled = error
    try:
        context = contextvars.copy_context()
        future = asyncio.get_running_loop().run_in_executor(
            None, context.run, operation,
        )
        while not future.done():
            try:
                # Cancelling asyncio.wait does not cancel its input future.
                await asyncio.wait((future,))
            except asyncio.CancelledError as error:
                cancelled = error
        try:
            result = future.result()
            if on_complete is not None:
                on_complete(result)
        except Exception:
            if cancelled is not None:
                logger.error(
                    "Durable file operation failed during cancellation",
                    exc_info=True,
                )
                raise cancelled
            raise
        if cancelled is not None:
            raise cancelled
        return result
    finally:
        lock.release()


_TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".sh", ".bash", ".zsh", ".fish",
    ".html", ".htm", ".css", ".scss", ".xml", ".csv",
    ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp",
    ".rb", ".php", ".swift", ".kt", ".r", ".m",
    ".sql", ".graphql", ".proto",
    ".dockerfile", ".gitignore", ".env",
    ".log", ".diff", ".patch",
})
_INLINE_SIZE_LIMIT = 50_000


def _read_inline_text_attachment(path: str) -> str:
    """Read only enough text to decide whether an attachment can be inlined."""
    with open(path, encoding="utf-8", errors="replace") as file_handle:
        return file_handle.read(_INLINE_SIZE_LIMIT + 1)


UPLOADS_DIR = "uploads"
# Status previews must never block the stream or answer.
_STATUS_OPERATION_TIMEOUT_SEC = 4.0
_STATUS_EDIT_INTERVAL_SEC = 1.5
_INJECT_ACK_TIMEOUT_SEC = 8.0
_ATTACHMENT_TAIL_WAIT_SEC = 5.0
_ATTACHMENT_UPLOAD_CONCURRENCY = 3
_DETACHED_TASK_POLL_INTERVAL_SEC = 5.0
# Cap parallel polls so one slow chat cannot stall others.
_DURABLE_POLL_CONCURRENCY = 4
_DETACHED_TERMINAL_STATES = frozenset({"done", "failed", "stopped"})
_OUTER_REPEAT_STALL_LIMIT = 7
_OUTER_CONTINUATION_LIMIT = 8
# Plain resume words wake paused work without queueing a turn.
_RESUME_ONLY_TEXTS = frozenset({
    "resume", "resumed", "continue", "proceed", "unpause", "go on",
})
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
NO_WORKSPACE_TEXT = (
    "No workspace selected (or it was deleted). Use /new or /open."
)


def _record_with_required_string_fields(
    value: object, required: tuple[str, ...],
) -> dict | None:
    """Return a durable record only when all identity fields are strings."""
    if not isinstance(value, dict) or not all(
        isinstance(value.get(key), str) and value[key] for key in required
    ):
        return None
    return value


def ensure_upload_dir(workspace_path: str) -> str:
    """Return the workspace upload directory, creating it if needed."""
    return workspace.ensure_workspace_state_dir(workspace_path, UPLOADS_DIR)


@contextmanager
def reserve_upload_path(upload_dir: str, filename: str) -> Iterator[str]:
    """Reserve a collision-free upload path until its transfer completes.

    The placeholder is created exclusively so concurrent inbound transfers
    cannot pick the same destination.  A successful atomic writer replaces
    it; a failed transfer removes it along with its temporary output.
    """
    safe_name = os.path.basename(filename) or "file"
    stem, suffix = os.path.splitext(safe_name)
    index = 1

    while True:
        candidate = (
            safe_name if index == 1 else f"{stem} ({index}){suffix}"
        )
        local_path = os.path.join(upload_dir, candidate)
        try:
            descriptor = os.open(
                local_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600,
            )
        except FileExistsError:
            index += 1
            continue
        else:
            os.close(descriptor)
            break

    completed = False
    try:
        yield local_path
        completed = True
    finally:
        if not completed:
            try:
                os.unlink(local_path)
            except FileNotFoundError:
                pass


def attachment_kind_from_mime(value: object) -> str:
    """Map a transport MIME value to Cozter's coarse attachment labels."""
    mime = str(value or "").lower()
    if mime.startswith("image/"):
        return "photo"
    if mime.startswith("audio/"):
        return "audio"
    if mime.startswith("video/"):
        return "video"
    return "document"


class UploadTooLargeError(ValueError):
    """Raised before an attachment can exceed the configured size cap."""

    def __init__(self, max_upload_bytes: int):
        self.max_upload_bytes = max_upload_bytes
        super().__init__(upload_limit_message(max_upload_bytes))


def upload_size_exceeds_limit(size: object, max_upload_bytes: int) -> bool:
    """Whether a trustworthy byte count is above the configured cap.

    Transport metadata is optional, so an unknown or malformed value cannot
    be rejected here. Download/copy code still measures streamed data where
    a transport does not provide a usable size upfront.
    """
    if (
        not isinstance(max_upload_bytes, int)
        or isinstance(max_upload_bytes, bool)
    ):
        return False
    return (
        isinstance(size, int)
        and not isinstance(size, bool)
        and size > max_upload_bytes
    )


def upload_limit_message(max_upload_bytes: int) -> str:
    """Short user-facing explanation for a rejected attachment."""
    if (
        not isinstance(max_upload_bytes, int)
        or isinstance(max_upload_bytes, bool)
    ):
        return "File is too large."
    return (
        "File is too large "
        f"(maximum upload size: {max_upload_bytes:,} bytes)."
    )


@contextmanager
def atomic_output_file(local_path: str) -> Iterator[BinaryIO]:
    """Yield a temporary binary output file, then atomically replace *local_path*.

    Attachment adapters all need the same guarantee: a failed download or
    copy must leave neither a partial destination nor a temporary file
    behind.  Keeping that lifecycle here prevents the platform-specific
    transports from drifting apart.
    """
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=os.path.dirname(os.path.abspath(local_path)),
            prefix=f".{os.path.basename(local_path)}.",
            delete=False,
        ) as output:
            temp_path = output.name
            yield output
        os.replace(temp_path, local_path)
        temp_path = ""
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


async def write_limited_async_stream(
    chunks: AsyncIterator[bytes],
    local_path: str,
    max_upload_bytes: int,
) -> None:
    """Atomically write an async byte stream without exceeding a byte cap."""
    written = 0
    with atomic_output_file(local_path) as output:
        async for chunk in chunks:
            written += len(chunk)
            if upload_size_exceeds_limit(written, max_upload_bytes):
                raise UploadTooLargeError(max_upload_bytes)
            output.write(chunk)


def is_http_url(url: str) -> bool:
    """Whether *url* uses one of the network schemes attachment adapters allow."""
    return urlparse(url).scheme in ("http", "https")


async def download_http_file(
    url: str,
    local_path: str,
    max_upload_bytes: int,
    *,
    headers: dict[str, str] | None = None,
) -> None:
    """Download an HTTP(S) attachment atomically while enforcing its cap.

    Platform adapters supply any provider-specific request headers, while
    this shared transport path consistently validates the scheme, handles
    HTTP errors, rejects known oversize files, and cleans up partial streams.
    """
    if not is_http_url(url):
        raise ValueError(f"Refusing to fetch non-http url: {url!r}")

    async with (
        aiohttp.ClientSession() as http_session,
        http_session.get(url, headers=headers) as response,
    ):
        response.raise_for_status()
        if upload_size_exceeds_limit(
            response.content_length, max_upload_bytes,
        ):
            raise UploadTooLargeError(max_upload_bytes)
        await write_limited_async_stream(
            response.content.iter_chunked(64 * 1024),
            local_path,
            max_upload_bytes,
        )


def copy_file_with_limit(
    source_path: str,
    local_path: str,
    max_upload_bytes: int,
) -> None:
    """Atomically copy a local file without exceeding a byte cap."""
    if upload_size_exceeds_limit(
        os.path.getsize(source_path), max_upload_bytes,
    ):
        raise UploadTooLargeError(max_upload_bytes)

    with (
        open(source_path, "rb") as source,
        atomic_output_file(local_path) as output,
    ):
        copied = 0
        while chunk := source.read(64 * 1024):
            copied += len(chunk)
            if upload_size_exceeds_limit(copied, max_upload_bytes):
                raise UploadTooLargeError(max_upload_bytes)
            output.write(chunk)


async def copy_file_with_limit_async(
    source_path: str,
    local_path: str,
    max_upload_bytes: int,
) -> None:
    """Copy off-loop, settling the writer before caller-owned path cleanup.

    Cancelling ``to_thread`` would leave its worker running after an upload
    reservation removed the destination. The atomic writer could then recreate
    the cancelled file. Delay cancellation until the copy physically finishes
    so the reservation also removes any completed output.
    """
    await run_durable_file_operation(
        asyncio.Lock(),
        functools.partial(
            copy_file_with_limit, source_path, local_path, max_upload_bytes,
        ),
    )


def write_bytes_atomically(local_path: str, data: bytes) -> None:
    """Atomically write already-bounded binary attachment data."""
    with atomic_output_file(local_path) as output:
        output.write(data)


@dataclass
class MessageHandle:
    """A reference to a sent message that can be edited or deleted later."""
    chat_id: str
    message_id: str


def _format_status_event_line(event: agent.ChatEvent) -> str:
    content = event.content.split("\n")[0] if event.kind == "tool" else event.content
    return f"» {clip_status_value(content, 80)}"


@asynccontextmanager
async def collect_cleanup_errors(
    message: str,
) -> AsyncIterator[Callable[[Awaitable[object]], Awaitable[None]]]:
    errors: list[BaseException] = []

    async def cleanup(operation: Awaitable[object]) -> None:
        try:
            await operation
        except BaseException as error:
            errors.append(error)

    yield cleanup
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup(message, errors)


class _RecoverableTurnStatus:
    """Own an editable status without letting slow creation block agent work."""

    def __init__(self, platform: BotPlatform, user_id: str, chat_id: str) -> None:
        self.platform = platform
        self.user_id = user_id
        self.chat_id = chat_id
        self.handle: MessageHandle | None = None
        self.pending: str | None = None
        self.lines: deque[str] = deque(maxlen=5)
        self.total_lines = 0
        self.latest_text = ""
        self.updates = 0
        self.last_edit = 0.0
        self.next_post = 0.0
        self.closed = False
        self.wake = asyncio.Event()
        self.initial: asyncio.Future[MessageHandle | None] = asyncio.get_running_loop().create_future()
        self.worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        started = time.monotonic()
        self.worker = create_background_task(
            self._run(), name=f"{self.platform.platform_id}:status-owner:{self.user_id}", log=logger,
        )
        # wait() leaves creation owned by this turn after its short foreground
        # allowance. A late acknowledgement can still supply the edit handle.
        await asyncio.wait((self.initial,), timeout=_STATUS_OPERATION_TIMEOUT_SEC)
        outcome = "pending"
        if self.initial.done():
            outcome = "posted" if self.initial.result() is not None else "no_handle"
        performance_logger.info(
            "stage=thinking_status platform=%s outcome=%s elapsed_ms=%.3f",
            self.platform.platform_id, outcome, (time.monotonic() - started) * 1_000,
        )

    def on_event(self, event: agent.ChatEvent) -> None:
        if self.closed:
            return
        if event.kind == "text":
            if event.content.strip():
                self.latest_text = event.content
        elif event.kind in ("tool", "file"):
            self.lines.append(_format_status_event_line(event))
            self.total_lines += 1
        else:
            return
        self.pending = self.platform._compose_thinking_display(
            self.lines, self.latest_text, total_status_lines=self.total_lines,
        )
        self.wake.set()

    async def _wait_until(self, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        while (delay := deadline - loop.time()) > 0:
            await asyncio.sleep(max(delay, 2 * time.get_clock_info("monotonic").resolution))

    async def _post(self, text: str, reason: str) -> bool:
        started = time.monotonic()
        result = await self.platform._run_status_operation(
            self.platform.send_text(self.chat_id, text),
            action="posting a recoverable progress status",
            timeout=self.platform.status_initial_timeout_sec,
        )
        loop = asyncio.get_running_loop()
        assert self.platform.status_recovery_interval_sec is not None
        self.next_post = loop.time() + self.platform.status_recovery_interval_sec
        success = isinstance(result, MessageHandle)
        performance_logger.info(
            "stage=status_post platform=%s reason=%s outcome=%s elapsed_ms=%.3f",
            self.platform.platform_id, reason, "posted" if success else "no_handle",
            (time.monotonic() - started) * 1_000,
        )
        if isinstance(result, MessageHandle):
            old_handle = self.handle
            self.handle = result
            self.updates = 0
            self.last_edit = loop.time()
            if old_handle is not None and old_handle != result:
                self._delete(old_handle)
        return success

    def _delete(self, handle: MessageHandle) -> None:
        create_background_task(
            self.platform._run_status_operation(
                self.platform.delete_message(handle), action="deleting the Thinking status",
            ),
            name=f"{self.platform.platform_id}:status-delete:{self.user_id}", log=logger,
        )

    async def _run(self) -> None:
        try:
            await self._post("Thinking...", "initial")
            self.initial.set_result(self.handle)
            while not self.closed:
                if self.pending is None:
                    await self.wake.wait()
                    self.wake.clear()
                    continue
                limit = self.platform.status_update_limit
                if self.handle is None or (limit is not None and self.updates >= limit):
                    await self._wait_until(self.next_post)
                    display, self.pending = self.pending, None
                    if not await self._post(display, "recovery" if self.handle is None else "rotation"):
                        # Retry the latest real activity even if the provider
                        # becomes quiet while status transport is unavailable.
                        if self.pending is None:
                            self.pending = display
                    continue
                await self._wait_until(self.last_edit + max(
                    _STATUS_EDIT_INTERVAL_SEC, self.platform.status_update_interval_sec,
                ))
                display, self.pending = self.pending, None
                self.updates += 1  # Ambiguous failures consume the per-message cap.

                async def edit() -> bool:
                    assert self.handle is not None
                    await self.platform.edit_text(self.handle, display)
                    return True

                succeeded = await self.platform._run_status_operation(
                    edit(), action="updating the progress status",
                )
                self.last_edit = asyncio.get_running_loop().time()
                performance_logger.info(
                    "stage=status_edit platform=%s outcome=%s attempt=%d",
                    self.platform.platform_id, "ok" if succeeded else "unavailable", self.updates,
                )
                if not succeeded and self.pending is None:
                    self.pending = display
        finally:
            if not self.initial.done():
                self.initial.set_result(self.handle)

    async def close(self) -> None:
        self.closed = True  # Close before yielding, so no event can reopen it.
        self.pending = None
        interrupted = False
        if self.worker is not None:
            self.worker.cancel()
            while not self.worker.done():
                try:
                    await asyncio.wait((self.worker,))
                except asyncio.CancelledError:
                    # Settle the owned send/edit even under repeated /stop.
                    interrupted = True
        if not self.initial.done():
            self.initial.set_result(self.handle)
        if self.handle is not None:
            self._delete(self.handle)
        if interrupted:
            raise asyncio.CancelledError


@dataclass
class AttachmentInfo:
    """An incoming file upload already downloaded to the workspace."""
    local_path: str
    filename: str
    kind: str  # "document", "photo", "audio", "video", "voice", "video note"
    caption: str = ""


@dataclass
class BotContext:
    """Per-event context passed to command handlers.

    All identifiers are stringified so the same dicts/logic work on both
    Telegram (int ids) and Slack (U... string ids).
    """
    user_id: str
    chat_id: str
    text: str
    command: str | None
    args: str
    attachment: AttachmentInfo | None
    platform: BotPlatform
    # Set when this command cleared a pending input flow.
    had_pending: bool = False

    async def reply_text(
        self, text: str, *, rich: bool = False,
    ) -> MessageHandle | None:
        return await self.platform.send_text(
            self.chat_id, text, rich=rich,
        )


Handler = Callable[[BotContext], Awaitable[None]]
QueueEntry = tuple[str, str, str, bool]


# Cap for the redacted per-turn progress label kept for stuck diagnostics.
_TURN_PROGRESS_LABEL_LIMIT = 80


def _redact_progress_label(value: object, *, limit: int = _TURN_PROGRESS_LABEL_LIMIT) -> str:
    """Return a non-sensitive one-line progress label for stuck diagnostics.

    Only the first line is kept (multi-line output bodies are dropped),
    clipped to *limit* chars with a visible marker. Callers must pass a
    label they constructed from non-sensitive parts (tool/file *kind*
    plus a tool *name*, never prompts, arguments, command text, file
    contents, or credentials).
    """
    text = value if isinstance(value, str) else str(value)
    first_line = text.split("\n")[0].strip()
    if len(first_line) <= limit:
        return first_line
    marker = "… [clipped]"
    if limit <= len(marker):
        return first_line[:max(0, limit - 1)] + "…" if limit > 1 else "…"[:limit]
    return first_line[:limit - len(marker)] + marker


@dataclass
class _TurnProgress:
    """Non-sensitive attribution for one in-flight agent turn.

    ``backend``/``model`` name the agent driving the turn; ``started``
    is a monotonic timestamp for the turn start; ``last_kind`` is the
    last observed event kind (``"tool"`` / ``"file"`` / ...); ``label``
    is a redacted first-line label built from non-sensitive parts only
    (tool name, never arguments or command text); ``event_count`` counts
    observed progress events; ``last_at`` is the monotonic timestamp of
    the most recent one; ``pid`` is the backend subprocess id when the
    backend runs as an OS process (``None`` for in-process HTTP agents
    and for phases that have not launched a process).
    """

    backend: str = ""
    model: str = ""
    started: float = 0.0
    last_kind: str = ""
    label: str = ""
    event_count: int = 0
    last_at: float = 0.0
    pid: int | None = None


class _InjectQueue(asyncio.Queue[str]):
    """A turn-owned queue that can atomically stop accepting injections.

    ``/inject`` must never acknowledge text after the agent has produced its
    final answer.  Both ``put_if_active`` and ``close`` are synchronous, so
    on the event loop there is no await-point between checking the window and
    enqueueing (or closing) it.
    """
    def __init__(self, maxsize: int) -> None:
        super().__init__(maxsize=maxsize)
        self._accepting = True

    def put_if_active(self, text: str) -> str:
        """Queue *text* or return ``finished`` / ``full`` without waiting."""
        if not self._accepting:
            return "finished"
        if self.full():
            return "full"
        self.put_nowait(text)
        return "accepted"

    def close(self) -> None:
        """Prevent any later ``/inject`` from being acknowledged."""
        self._accepting = False


class BotPlatform(ABC):
    """Base class: holds all command logic, leaves I/O to subclasses."""

    supports_transient_status: ClassVar[bool] = True
    # Platform-specific limits supplement the shared preview throttle.
    status_update_interval_sec: ClassVar[float] = 0.0
    status_update_limit: ClassVar[int | None] = None
    status_fallback_messages: ClassVar[bool] = True
    # Opt in to owned late creation, recovery and per-message edit rotation.
    status_initial_timeout_sec: ClassVar[float | None] = None
    status_recovery_interval_sec: ClassVar[float | None] = None
    _update_handoff_pending: bool = False

    def __init__(
        self,
        notify_targets: list[str],
        *,
        recent_limit: int = config.DEFAULT_RECENT_WORKSPACE_LIMIT,
        max_queue_size: int = config.DEFAULT_MESSAGE_QUEUE_SIZE,
        max_upload_bytes: int = config.DEFAULT_MAX_UPLOAD_BYTES,
    ):
        self.notify_targets: list[str] = [str(target) for target in notify_targets]
        self.recent_limit = recent_limit
        self.max_queue_size = max_queue_size
        self.max_upload_bytes = (
            max_upload_bytes
            if isinstance(max_upload_bytes, int)
            and not isinstance(max_upload_bytes, bool)
            and max_upload_bytes > 0
            else config.DEFAULT_MAX_UPLOAD_BYTES
        )

        self._stopping = False
        self._queue_drain_tasks: dict[str, asyncio.Task[None]] = {}
        self._queue_drain_requests: set[str] = set()
        self._running_tasks: dict[str, asyncio.Task] = {}
        self._task_locks: dict[str, asyncio.Lock] = {}
        self._message_queues: dict[str, asyncio.Queue] = {}
        self._inject_queues: dict[str, _InjectQueue] = {}
        self._awaiting_answer: set[str] = set()
        # An unfinished job needing input blocks every later entry, including
        # scheduled work. Its checkpoint is also retained in the queue file.
        self._paused_jobs: set[str] = set()
        # Manual hold from /pause. Same drain/scheduler/retry/delivery hold
        # as _paused_jobs, cleared by resume input or /stop.
        self._manually_paused: set[str] = set()
        self._pending_input: dict[str, Handler] = {}
        self._scheduler_task: asyncio.Task | None = None
        self._daemon_services_started = False
        # Update pulled; waiting for active replies before restart.
        self._update_restart_pending = False
        # Update waiting for idle handoff; active multi-attempt turns yield at checkpoints.
        self._update_handoff_pending = False
        self._queue_file_lock: asyncio.Lock = asyncio.Lock()
        self._reply_delivery_file_lock: asyncio.Lock = asyncio.Lock()
        self._reply_delivery_locks: dict[str, asyncio.Lock] = {}
        # Recovery poll classes run independently; outbound chunks for one
        # owner still form one ordered delivery rather than interleaving.
        self._recovery_delivery_locks: dict[str, asyncio.Lock] = {}
        self._reply_delivery_tasks: dict[str, set[asyncio.Task]] = {}
        self._pending_reply_delivery_users: set[str] = set()
        # Stop/cancel can overlap while durable file operations settle.
        self._cancel_work_depths: dict[str, int] = {}
        self._attachment_tasks: dict[str, set[asyncio.Task]] = {}
        self._attachment_tails: dict[str, asyncio.Task] = {}
        # Detached tasks: results awaiting delivery, not prompts.
        self._detached_task_file_lock: asyncio.Lock = asyncio.Lock()
        self._detached_task_watcher: asyncio.Task | None = None
        self._detached_delivery_locks: dict[str, asyncio.Lock] = {}
        self._detached_delivery_tasks: dict[str, set[asyncio.Task]] = {}
        # Pending explicit launches remain independently owned during foreground turns.
        self._detached_launch_tasks: dict[str, set[asyncio.Task]] = {}
        # Non-sensitive per-turn progress for stuck-wait attribution
        # (backend/model, timestamps, tool/file kinds, redacted label, PIDs).
        self._turn_progress: dict[str, _TurnProgress] = {}
        self._cancel_acknowledged: set[str] = set()
        self._cancel_generations: dict[str, int] = {}
        self._dispatch_admission_locks: dict[str, asyncio.Lock] = {}
        self._active_queue_entries: dict[str, str] = {}

    def _check_upload_size(self, size: object) -> None:
        """Raise before accepting or sending a known-oversized file."""
        if upload_size_exceeds_limit(size, self.max_upload_bytes):
            raise UploadTooLargeError(self.max_upload_bytes)

    async def _attachment_upload_dir(self, context: BotContext) -> str | None:
        """Return a safe upload directory, replying when no workspace exists."""
        workspace_path = workspace.get_current(context.user_id, self.platform_id)
        if not workspace_path or not os.path.isdir(workspace_path):
            await context.reply_text(NO_WORKSPACE_TEXT)
            return None
        try:
            return ensure_upload_dir(workspace_path)
        except (OSError, ValueError) as exc:
            await context.reply_text(f"Workspace state is unsafe: {exc}")
            return None

    def _check_upload_path(self, path: str) -> None:
        """Raise before an outbound adapter hands a large file to its API."""
        self._check_upload_size(os.path.getsize(path))

    def make_context(
        self,
        user_id: str | int,
        chat_id: str | int,
        *,
        text: str = "",
        command: str | None = None,
        args: str = "",
        attachment: AttachmentInfo | None = None,
    ) -> BotContext:
        """Build the common command context used by platform adapters."""
        return BotContext(
            user_id=str(user_id),
            chat_id=str(chat_id),
            text=text,
            command=command,
            args=args,
            attachment=attachment,
            platform=self,
        )

    @property
    @abstractmethod
    def platform_id(self) -> str:
        """Stable id used to scope workspace/session state to this bot."""

    @abstractmethod
    async def start(self) -> None:
        """Start listening for events."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop listening and shut down."""

    @abstractmethod
    async def send_text(
        self, chat_id: str, text: str, *, rich: bool = False,
    ) -> MessageHandle | None:
        """Send a message; return a handle for later edit/delete if supported."""

    @abstractmethod
    async def edit_text(
        self, handle: MessageHandle, text: str, *, rich: bool = False,
    ) -> None:
        """Edit a previously sent message."""

    @abstractmethod
    async def delete_message(self, handle: MessageHandle) -> None:
        """Delete a previously sent message."""

    @abstractmethod
    async def send_file(self, chat_id: str, path: str) -> None:
        """Upload a file to the chat."""

    async def notify_users(self, message: str) -> None:
        """Best-effort broadcast of *message* to every notify target."""
        for target in self.notify_targets:
            try:
                await self.send_text(target, message)
            except Exception as exc:
                logger.warning("Failed to notify %s: %s", target, exc)

    async def send_status(self, chat_id: str, text: str) -> None:
        """Emit a transient progress/status message ("» <tool>", etc.).

        Default: delegate to ``send_text``. Platforms that can render
        these visually distinct from the final reply (e.g. CLI mode
        with ANSI dim grey) should override.
        """
        await self.send_text(chat_id, text)

    async def _start_daemon_services(self) -> None:
        """Restore durable state and start services used by daemon bots.

        Telegram, Slack, and Signal all persist queues, schedule recurring
        prompts, and poll detached provider tasks. CLI mode deliberately
        skips the first two, so its lifecycle remains separate.
        """
        self._stopping = False
        await self.restore_queues()
        self.start_detached_task_watcher()
        if not self._update_restart_pending:
            await self.start_scheduler()
        self._daemon_services_started = True

    async def _stop_daemon_services(self) -> None:
        """Stop the background services started by _start_daemon_services.

        Owned durable-reply retries keep the staged ledger durable, so a
        blocked send must be cancelled (not awaited) here: restart
        delivery resumes from the retained record via
        ``restore_reply_deliveries``.
        """
        self._stopping = True
        self._daemon_services_started = False
        async with collect_cleanup_errors("Daemon service cleanup failed") as cleanup:
            for owner in list(self._detached_launch_tasks):
                await cleanup(self._cancel_owned_deliveries(owner, self._detached_launch_tasks))
            await cleanup(self.stop_detached_task_watcher())
            await cleanup(self.stop_scheduler())
            await cleanup(self._stop_queue_consumers())
            for owner in list(self._attachment_tasks):
                await cleanup(self._cancel_attachment_uploads(owner))
            for owner in list(self._reply_delivery_tasks):
                await cleanup(self._cancel_owned_deliveries(owner, self._reply_delivery_tasks))

    async def _send_text_best_effort(
        self, chat_id: str, text: str, *, rich: bool = False,
    ) -> bool:
        """Send text and return whether it succeeded, swallowing I/O errors."""
        try:
            await self.send_text(chat_id, text, rich=rich)
        except Exception:
            return False
        return True

    async def _run_status_operation(
        self, operation: Awaitable[object], *, action: str, timeout: float | None = None,
    ) -> object | None:
        """Run noncritical status I/O without delaying a chat reply.

        Thinking previews can be posted, edited, or deleted independently of
        the answer. A transient platform API stall should therefore be bounded
        and best-effort rather than backpressure the agent event stream.
        """
        limit = _STATUS_OPERATION_TIMEOUT_SEC if timeout is None else timeout
        try:
            return await asyncio.wait_for(
                operation, timeout=limit,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            logger.debug(
                "Timed out %s after %.1fs",
                action,
                limit,
            )
        except Exception:
            logger.debug("Failed %s", action, exc_info=True)
        return None

    async def _stop_queue_consumers(self) -> None:
        """Join every owned/active consumer before its platform is closed."""
        current = asyncio.current_task()
        tasks = set(self._queue_drain_tasks.values()) | set(self._running_tasks.values())
        if current is not None:
            tasks.discard(current)
        for task in tasks:
            if not task.done():
                task.cancel()
        interruptions: list[BaseException] = []
        await wait_all_settled(tasks, interruptions)
        # Retain consumer cleanup ownership during repeated shutdown.
        raise_task_errors(
            tasks,
            extra_errors=interruptions,
            message="Queue consumer cleanup failed",
        )

    def _start_queue_drain(self, user_id: str) -> asyncio.Task[None] | None:
        if self._stopping or user_id in self._paused_jobs or user_id in self._manually_paused:
            return None
        current = self._queue_drain_tasks.get(user_id)
        if current is not None and not current.done():
            # A wake can arrive while the current consumer is exiting or
            # handling cancellation. Its completion callback owns that wake.
            self._queue_drain_requests.add(user_id)
            return current
        self._queue_drain_requests.discard(user_id)
        task = create_background_task(
            self._drain_message_queue(user_id),
            name=f"{self.platform_id}:drain:{user_id}",
            log=logger,
        )
        self._queue_drain_tasks[user_id] = task

        def finished(done: asyncio.Task[None]) -> None:
            if self._queue_drain_tasks.get(user_id) is not done:
                return
            self._queue_drain_tasks.pop(user_id, None)
            requested = user_id in self._queue_drain_requests
            self._queue_drain_requests.discard(user_id)
            if requested:
                self._start_queue_drain(user_id)

        task.add_done_callback(finished)
        return task

    async def send_startup_messages(
        self, version: str, commit_date: str,
    ) -> None:
        """Announce startup to each notify target.

        Default: generic "Cozter started" broadcast. Platforms where the
        notify target is a specific user (Telegram) may override to
        include per-user workspace info.
        """
        message = (
            f"Cozter started.\nVersion: {version}\nUpdated: {commit_date}"
        )
        await self.notify_users(message)

    async def begin_update_restart(self) -> None:
        """Freeze new execution for the final update handoff."""
        self._update_restart_pending = True
        await self.stop_scheduler()

    async def cancel_update_restart(self) -> None:
        """Resume normal processing if an update restart is aborted."""
        self._update_restart_pending = False
        self._update_handoff_pending = False
        if self._daemon_services_started:
            await self.start_scheduler()
        if not self._stopping:
            for user_id in list(self._message_queues):
                self._start_queue_drain(user_id)

    async def request_update_handoff(self) -> None:
        """Ask active multi-attempt turns to yield cleanly at their next checkpoint."""
        self._update_handoff_pending = True

    async def cancel_update_handoff(self) -> None:
        """Resume any turns that yielded before an update restart began."""
        self._update_handoff_pending = False
        if not self._stopping:
            for user_id in list(self._message_queues):
                self._start_queue_drain(user_id)

    def has_active_turns(self) -> bool:
        """Return True while a reply or cancellation cleanup is in progress.

        Standalone durable-reply retries (the watcher/restart path that
        re-sends an already staged reply without holding the per-user
        turn lock) own their sends in ``_reply_delivery_tasks``. They
        count here so an update restart waits for the in-flight send
        instead of racing ahead of it; the staged ledger stays durable
        either way. Explicit ``/cancel``/``/stop`` still interrupts
        them via ``_clear_reply_deliveries``.
        Cancellation also stays active while its durable cleanup settles.
        """
        if self._cancel_work_depths:
            return True
        if any(not task.done() for task in self._running_tasks.values()):
            return True
        if any(not task.done() for owned in self._detached_launch_tasks.values() for task in owned):
            return True
        tasks = self._attachment_tasks
        if any(
            not task.done() for owned in tasks.values() for task in owned
        ):
            return True
        deliveries = self._reply_delivery_tasks
        if any(
            not task.done() for owned in deliveries.values() for task in owned
        ):
            return True
        return any(lock.locked() for lock in self._task_locks.values())

    def stuck_turn_diagnostics(self) -> str:
        """Human-readable dump of turn-tracking state, for stuck waits.

        Called when the update loop's idle wait blows past its ceiling
        (``update_idle_timeout``) so the critical log names the exact
        uid(s) still holding state, plus whether it's a not-yet-done
        task, a held lock, or both — the key evidence for diagnosing a
        wedged ``has_active_turns()`` that would otherwise only surface
        as repeated ``Delaying update check`` lines.

        Active turns also report their non-sensitive attribution
        (backend/model, backend PID when the backend runs as an OS
        process, elapsed seconds since the turn started, seconds since
        the last progress event, and the redacted last-progress label),
        so a historical command-output wait can be attributed to the
        tool/backend/PID it was waiting on without logging prompts,
        arguments, or credentials.
        """
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            now = time.monotonic()
        tasks = {
            user_id: task for user_id, task in self._running_tasks.items()
            if not task.done()
        }
        locks = {
            user_id for user_id, lock in self._task_locks.items() if lock.locked()
        }
        parts: list[str] = []
        if tasks:
            names = [
                self._describe_running_task(user_id, task, now)
                for user_id, task in tasks.items()
            ]
            parts.append("running_tasks=[" + ", ".join(names) + "]")
        pending_uploads = {
            owner: sum(1 for task in owned if not task.done())
            for owner, owned in self._attachment_tasks.items()
        }
        pending_uploads = {
            owner: count for owner, count in pending_uploads.items()
            if count
        }
        if pending_uploads:
            uploads = [
                f"{owner}({count})"
                for owner, count in sorted(pending_uploads.items())
            ]
            parts.append("pending_uploads=[" + ", ".join(uploads) + "]")
        pending_deliveries = {
            owner: sum(1 for task in owned if not task.done())
            for owner, owned in self._reply_delivery_tasks.items()
        }
        pending_deliveries = {
            owner: count for owner, count in pending_deliveries.items()
            if count
        }
        if pending_deliveries:
            deliveries = [
                f"{owner}({count})"
                for owner, count in sorted(pending_deliveries.items())
            ]
            parts.append("pending_deliveries=[" + ", ".join(deliveries) + "]")
        if locks:
            parts.append("held_locks=[" + ", ".join(sorted(locks)) + "]")
        return "; ".join(parts) or "<no stuck state found>"

    def _describe_running_task(
        self, user_id: str, task: asyncio.Task, now: float,
    ) -> str:
        """Render one running turn with a consistent non-sensitive attribution."""
        base = f"{user_id}(cancelled={task.cancelled()})"
        progress = self._turn_progress.get(user_id, _TurnProgress())
        elapsed = max(0.0, now - progress.started) if progress.started else 0.0
        detail = f"backend={progress.backend or '?'}"
        detail += f" model={progress.model or '?'}"
        detail += f" pid={progress.pid if progress.pid is not None else '?'}"
        detail += f" elapsed={elapsed:.1f}s"
        if progress.event_count:
            idle = max(0.0, now - progress.last_at) if progress.last_at else 0.0
            detail += (
                f" last={progress.last_kind or '?'}"
                f"({progress.event_count} events,"
                f" idle={idle:.1f}s)"
            )
            if progress.label:
                detail += f" {progress.label}"
        else:
            detail += " last=<no progress events yet>"
        return f"{base}[{detail}]"

    def _begin_turn_progress(
        self, user_id: str, *, backend: str, model: str,
    ) -> None:
        """Start (or restart) the non-sensitive progress record for *user_id*."""
        try:
            started = asyncio.get_running_loop().time()
        except RuntimeError:
            started = time.monotonic()
        self._turn_progress[user_id] = _TurnProgress(
            backend=backend if isinstance(backend, str) else str(backend),
            model=model if isinstance(model, str) else str(model),
            started=started,
            last_at=started,
        )

    def _note_turn_process(self, user_id: str, pid: object) -> None:
        """Record the backend subprocess id for *user_id* when it is numeric.

        In-process HTTP agents report ``pid=-1`` (``HttpAgentProcess``);
        that sentinel — and any non-integer value — is stored as ``None``
        so diagnostics render ``pid=?`` instead of a bogus id.
        """
        progress = self._turn_progress.get(user_id)
        if progress is None:
            return
        if isinstance(pid, bool):
            return
        if isinstance(pid, int) and pid > 0:
            progress.pid = pid
        elif pid is None:
            progress.pid = None

    def record_turn_progress(self, user_id: str, *, kind: str, label: str) -> None:
        """Record one non-sensitive progress event for *user_id*'s turn.

        *kind* is the event kind (``"tool"`` / ``"file"`` / ...);
        *label* must already be redacted by the caller — a tool/file
        *name*, never prompts, arguments, command text, file contents,
        or credentials. Unknown/empty kinds are ignored so a malformed
        event can never poison the attribution record.
        """
        progress = self._turn_progress.get(user_id)
        if progress is None:
            return
        if not isinstance(kind, str) or not kind.strip():
            return
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            now = time.monotonic()
        progress.last_kind = kind.strip()
        progress.label = _redact_progress_label(label)
        progress.event_count += 1
        progress.last_at = now

    def _clear_turn_progress(self, user_id: str) -> None:
        """Drop the attribution record for *uid* (turn finished/cancelled)."""
        self._turn_progress.pop(user_id, None)

    def _record_turn_event_progress(self, user_id: str, event: object) -> None:
        """Fold one streamed event into *user_id*'s attribution record.

        Only the event *kind* plus a redacted label are kept. The label
        is the leading tool-name token of the event's first line
        (``"read_file: ..."`` → ``"tool: read_file"``;
        ``"$ ..."`` shell lines → ``"tool: shell"``), so arguments,
        command text, paths, prompts, file contents, and credentials
        are never stored. ``file`` events record ``"file: change"``
        without any path; every other kind records just its kind.
        """
        kind = getattr(event, "kind", "")
        content = getattr(event, "content", "")
        if not isinstance(kind, str) or not kind.strip():
            return
        kind = kind.strip()
        label = kind
        if kind == "tool" and isinstance(content, str) and content.strip():
            first_line = content.strip().split("\n")[0].strip()
            if first_line.startswith("»"):
                first_line = first_line[1:].strip()
            if first_line.startswith("$"):
                label = "tool: shell"
            else:
                token = first_line.split(":")[0].split(" ")[0].split("(")[0].strip()
                if token and len(token) <= 64 and token.replace(
                    "_", "").replace("-", "").isalnum():
                    label = f"tool: {token}"
                else:
                    label = "tool"
        elif kind == "file":
            label = "file: change"
        self.record_turn_progress(user_id, kind=kind, label=label)

    async def _cleanup_failed_start(self, label: str, error: BaseException) -> None:
        try:
            await self.stop()
        except BaseException as cleanup_error:
            raise BaseExceptionGroup(
                f"{label} startup failed and its cleanup failed",
                [error, cleanup_error],
            ) from None

    def authorized(self, user_id: str, _chat_id: str) -> bool:
        """Return True if an event from *(user_id, chat_id)* is allowed.

        Default scopes by user_id (Telegram semantics). Platforms that
        scope by channel instead (Slack) override to check *chat_id*.
        """
        return str(user_id) in self.notify_targets

    async def dispatch_command(self, context: BotContext) -> None:
        """Entry point for slash commands."""
        if not self.authorized(context.user_id, context.chat_id):
            logger.warning(
                "Unauthorized command from user=%s chat=%s",
                context.user_id, context.chat_id,
            )
            return
        handler = self._COMMANDS.get((context.command or "").lower())
        if handler is None:
            pending = self._pending_input.pop(context.user_id, None)
            if pending is not None:
                context.text = "/" + (context.command or "")
                if context.args:
                    context.text += f" {context.args}"
                context.command = None
                context.args = ""
                await pending(context)
                return
            await context.reply_text(
                f"Unknown command: /{context.command}."
                f" Available: /{' /'.join(sorted(self._COMMANDS))}"
            )
            return
        context.had_pending = (
            self._pending_input.pop(context.user_id, None) is not None
        )
        await handler(self, context)

    async def _dispatch_known_command_text(self, context: BotContext) -> bool:
        text = context.text.strip()
        if not text.startswith(("/", "\\")):
            return False
        parts = text[1:].split(None, 1)
        command = parts[0].split("@", 1)[0].lower() if parts else ""
        if command not in self._COMMANDS:
            return False
        context.text = ""
        context.command = command
        context.args = parts[1] if len(parts) > 1 else ""
        await self.dispatch_command(context)
        return True

    async def dispatch_text(self, context: BotContext) -> None:
        """Entry point for plain text and command aliases."""
        if not self.authorized(context.user_id, context.chat_id):
            return
        text = context.text.strip()
        if not text or await self._dispatch_known_command_text(context):
            return

        pending = self._pending_input.pop(context.user_id, None)
        if pending is not None:
            await pending(context)
            return
        if context.user_id in self._manually_paused and text.lower() in _RESUME_ONLY_TEXTS:
            self._resume_manual_pause(context.user_id)
            await context.reply_text("Resumed.")
            return
        if self._resume_manual_pause(context.user_id):
            await context.reply_text("Resumed.")
        await self._ai_chat(context)

    async def dispatch_file(self, context: BotContext) -> None:
        """Entry point for file/attachment uploads."""
        if not self.authorized(context.user_id, context.chat_id):
            return
        if context.attachment is None:
            return
        self._pending_input.pop(context.user_id, None)
        resumed = self._resume_manual_pause(context.user_id)
        if resumed:
            await context.reply_text("Resumed.")
        attachment = context.attachment
        assert attachment is not None
        if resumed:
            caption = (attachment.caption or "").strip().lower()
            if not caption or caption in _RESUME_ONLY_TEXTS:
                # A bare resume photo/file only wakes held work; nothing queued.
                return
        await self._ai_file(context)

    def _expect_input(self, user_id: str, callback: Handler) -> None:
        """Arm a one-shot text-input handler for *user_id*."""
        self._pending_input[user_id] = callback

    def _ensure_task_lock(self, user_id: str) -> asyncio.Lock:
        return ensure_lock(self._task_locks, user_id)

    def _ensure_dispatch_admission_lock(self, user_id: str) -> asyncio.Lock:
        """Return the per-user barrier for durable inbound queue writes."""
        return ensure_lock(self._dispatch_admission_locks, user_id)

    def _ensure_message_queue(self, user_id: str) -> asyncio.Queue:
        """Return the runnable cache; capacity is enforced at admission.

        Restored, already accepted work must fit even when configuration has
        lowered the admission limit. Publication never waits for a consumer.
        """
        message_queue = self._message_queues.get(user_id)
        if message_queue is None:
            message_queue = asyncio.Queue()
            self._message_queues[user_id] = message_queue
        return message_queue

    @staticmethod
    def _has_pending_normal_entries(message_queue: asyncio.Queue) -> bool:
        """True if *msg_queue* holds at least one non-ephemeral queued entry.

        ``QueueEntry`` is ``(text, chat_id, entry_id, ephemeral)``.
        Used by :meth:`_send_result` to avoid arming a ``[[await]]``
        pause when the user already sent follow-up messages during the
        turn, which would strand that backlog forever.
        """
        for entry in message_queue._queue:  # type: ignore[attr-defined]
            if (
                isinstance(entry, tuple)
                and len(entry) == 4
                and entry[3] is False
            ):
                return True
        return False

    @staticmethod
    def _select_queue_entry(
        message_queue: asyncio.Queue,
        predicate: Callable[[QueueEntry], bool],
        *,
        requeue_selected: bool = False,
    ) -> QueueEntry | None:
        """Select the first matching entry while preserving FIFO order.

        When *requeue_selected* is true, restore the match ahead of every
        remaining entry. This makes the same stable queue partition usable
        for both selecting a runnable entry and promoting a user's answer.
        """
        selected: QueueEntry | None = None
        buffered: list[QueueEntry] = []
        while not message_queue.empty():
            entry = message_queue.get_nowait()
            if selected is None and predicate(entry):
                selected = entry
            else:
                buffered.append(entry)

        if selected is not None and requeue_selected:
            message_queue.put_nowait(selected)
        for entry in buffered:
            message_queue.put_nowait(entry)
        return selected

    @staticmethod
    def _pop_next_queue_entry(
        message_queue: asyncio.Queue, *, ephemeral_only: bool = False,
    ) -> QueueEntry | None:
        """Pop the next runnable queue entry.

        When a collaborative turn is awaiting an answer, normal chat
        entries must remain paused, but scheduled ``/reserve`` entries
        are independent ephemeral runs and may continue.
        """
        if not ephemeral_only:
            return message_queue.get_nowait()
        # Guard the shape: skip malformed entries.
        return BotPlatform._select_queue_entry(
            message_queue,
            lambda entry: (
                isinstance(entry, tuple)
                and len(entry) == 4
                and entry[3] is True
            ),
        )

    @staticmethod
    def _promote_queue_entry(
        message_queue: asyncio.Queue, entry_id: str,
    ) -> None:
        """Move a queued entry to the front, preserving all others."""
        BotPlatform._select_queue_entry(
            message_queue,
            lambda entry: (
                isinstance(entry, tuple)
                and len(entry) == 4
                and isinstance(entry[2], str)
                and entry[2] == entry_id
            ),
            requeue_selected=True,
        )

    async def _persist_promote(
        self, user_id: str, entry_id: str,
    ) -> None:
        """Move a persisted queue entry to the front for restart parity."""
        def promote() -> None:
            data = self._read_queue_file()
            entries = self._queue_entries(data.get(user_id))
            selected: dict | None = None
            remaining: list[dict] = []
            for entry in entries:
                if selected is None and entry.get("id") == entry_id:
                    selected = entry
                else:
                    remaining.append(entry)
            if selected is None:
                return
            data[user_id] = [selected, *remaining]
            self._write_queue_file(data)

        await run_durable_file_operation(self._queue_file_lock, promote)

    async def _resume_awaiting_answer(
        self, user_id: str, message_queue: asyncio.Queue, entry_id: str, *,
        reason: str,
    ) -> bool:
        """Clear an answer pause and promote the answer before backlog."""
        if user_id not in self._awaiting_answer:
            return False
        self._awaiting_answer.discard(user_id)
        self._promote_queue_entry(message_queue, entry_id)
        await self._persist_promote(user_id, entry_id)
        logger.info("User %s answered while %s; queue resumed", user_id, reason)
        return True

    async def cmd_start(self, context: BotContext) -> None:
        await context.reply_text("Cozter bot is running.")

    async def cmd_version(self, context: BotContext) -> None:
        version, date = await asyncio.gather(
            asyncio.to_thread(updater.get_current_version),
            asyncio.to_thread(updater.get_last_commit_date),
        )
        await context.reply_text(f"Version: {version}\nUpdated: {date}")

    async def cmd_doctor(self, context: BotContext) -> None:
        """Report readiness of every backend (CLI on PATH / server up)."""
        lines = ["Backend readiness:"]
        # Only direct backends have anything to probe.
        for name in backends_agent.DIRECT_BACKENDS:
            backend = backends_agent.get_backend(name)
            healthy, detail = await asyncio.to_thread(backend.health_check)
            lines.append(f"  {'ok' if healthy else 'XX'} {name}: {detail}")

        workspace_path = workspace.get_current(context.user_id, self.platform_id)
        if workspace_path and os.path.isdir(workspace_path):
            chat_backend = workspace.get_backend_name(workspace_path)
            summary_backend = workspace.get_summary_backend_name(workspace_path)
            lines.append("")
            lines.append(
                f"This workspace: chat={chat_backend},"
                f" summary={summary_backend}"
            )
            if chat_backend == workspace.FLEXIBLE_BACKEND:
                for tier, (name, model) in workspace.get_flexible_run_config(
                    workspace_path,
                ).items():
                    lines.append(f"  flexible {tier:<4} = {name}/{model}"
                                 f" · effort {self._flexible_effort_text(workspace_path, tier)}")
        await context.reply_text("\n".join(lines))

    async def cmd_cancel(self, context: BotContext) -> None:
        if context.had_pending:
            await context.reply_text("Cancelled.")
            return

        task_running, cancelled_work = await self._cancel_user_work(context.user_id)
        if task_running or cancelled_work:
            await context.reply_text("Cancelled.")
            return
        await context.reply_text("Nothing to cancel.")

    async def _cancel_user_work(self, user_id: str) -> tuple[bool, bool]:
        """Cancel a user's foreground turn and discard its queued work.

        Return whether a foreground task was running and whether any paused,
        queued, delayed, or detached work was removed. Both ``/cancel`` and
        ``/stop`` use the same cleanup; only their no-work reply differs.
        """
        # Advance pre-await so suspended dispatches notice /stop.
        self._cancel_generations[user_id] = (
            self._cancel_generations.get(user_id, 0) + 1
        )
        self._cancel_work_depths[user_id] = self._cancel_work_depths.get(user_id, 0) + 1
        try:
            task = self._running_tasks.get(user_id)
            task_running = task is not None and not task.done()
            if task_running:
                self._cancel_acknowledged.add(user_id)
                task.cancel()

            launches = tuple(task for task in self._detached_launch_tasks.get(user_id, ())
                             if not task.done())
            for launch in launches:
                launch.cancel()

            # Signal outbound work before durable cleanup yields to the loop.
            for owned_tasks in (self._reply_delivery_tasks, self._detached_delivery_tasks):
                for delivery in tuple(owned_tasks.get(user_id, ())):
                    delivery.cancel()
            # Hold uploads while a file write settles.
            uploads = tuple(
                task for task in self._attachment_tasks.get(user_id, ())
                if not task.done()
            )
            for upload in uploads:
                upload.cancel()

            # Settle provider handoffs before clearing their possible ledger rows.
            await self._cancel_owned_deliveries(user_id, self._detached_launch_tasks)

            deferred_sessions: list[tuple[str, str]] = []
            # Order the bump + clear against persists; delete workspace sessions
            # only after releasing admission_lock to keep lock order acyclic.
            admission_lock = self._ensure_dispatch_admission_lock(user_id)
            try:
                async with admission_lock:
                    cancelled_uploads = max(
                        len(uploads), await self._cancel_attachment_uploads(user_id),
                    )
                    was_awaiting = user_id in self._awaiting_answer
                    was_manually_paused = user_id in self._manually_paused
                    self._awaiting_answer.discard(user_id)
                    self._manually_paused.discard(user_id)
                    drained: list = []
                    _drain_queue(self._message_queues.get(user_id), collect=drained)
                    # Dropped work must not return after restart.
                    persisted = await self._clear_persistent_queue(
                        user_id, defer_session_cleanup=deferred_sessions,
                    )
                    # Admit the next prompt only after its predecessor's entire
                    # cancellation is finished, including delayed outbound work.
                    delayed_replies = await self._clear_reply_deliveries(user_id)
                    detached_cancelled = await self._cancel_detached_tasks(user_id)
            finally:
                if deferred_sessions:
                    await self._delete_ephemeral_sessions(deferred_sessions)
            cleared = max(len(drained), persisted, delayed_replies)
            return task_running, bool(
                was_awaiting or was_manually_paused or cleared or detached_cancelled
                or cancelled_uploads or launches
            )
        finally:
            depth = self._cancel_work_depths[user_id] - 1
            if depth:
                self._cancel_work_depths[user_id] = depth
            else:
                self._cancel_work_depths.pop(user_id, None)

    async def cmd_new(self, context: BotContext) -> None:
        current = workspace.get_current(context.user_id, self.platform_id)
        await context.reply_text(
            f"Current workspace: {current or '(none)'}\n\n"
            "Enter the full path for the new workspace directory"
            " (or /cancel):"
        )
        self._expect_input(context.user_id, self._receive_new_dir)

    async def _receive_new_dir(self, context: BotContext) -> None:
        path = context.text.strip()
        if os.path.exists(path):
            await context.reply_text(
                f"Directory already exists:\n{path}\n\n"
                "Please choose a different path (or /cancel):"
            )
            self._expect_input(context.user_id, self._receive_new_dir)
            return
        try:
            os.makedirs(path)
        except OSError as exc:
            await context.reply_text(
                f"Failed to create directory: {exc}\n\n"
                "Please try again (or /cancel):"
            )
            self._expect_input(context.user_id, self._receive_new_dir)
            return
        try:
            workspace.ensure_cozter_dir(path)
        except ValueError as exc:
            await context.reply_text(
                f"Failed to initialize secure workspace state: {exc}\n\n"
                "Please choose a different directory (or /cancel):"
            )
            self._expect_input(context.user_id, self._receive_new_dir)
            return
        workspace.select_workspace(context.user_id, path, self.platform_id)
        await context.reply_text(f"Workspace created and selected:\n{path}")

    async def cmd_open(self, context: BotContext) -> None:
        if context.args.strip():
            await self._open_workspace_from_text(
                context, context.args.strip(), rearm_on_error=False,
            )
            return

        current = workspace.get_current(context.user_id, self.platform_id)
        recent = workspace.get_recent(context.user_id, self.recent_limit)
        lines = [f"Current workspace: {current or '(none)'}"]
        if recent:
            lines.append("\nRecent workspaces:")
            for recent_index, recent_path in enumerate(recent, 1):
                lines.append(f"  {recent_index}. {recent_path}")
        else:
            lines.append("\nNo recent workspaces.")
        lines.append(
            "\nEnter a directory path or number from the list (or /cancel):"
        )
        await context.reply_text("\n".join(lines))
        self._expect_input(context.user_id, self._receive_open_dir)

    async def _receive_open_dir(self, context: BotContext) -> None:
        await self._open_workspace_from_text(
            context, context.text.strip(), rearm_on_error=True,
        )

    async def _open_workspace_from_text(
        self, context: BotContext, text: str, *, rearm_on_error: bool,
    ) -> None:
        recent = workspace.get_recent(context.user_id, self.recent_limit)
        if text.isdecimal():
            number = parse_decimal_int(text)
            index = -1 if number is None else number - 1
            if 0 <= index < len(recent):
                path = recent[index]
            else:
                if rearm_on_error:
                    await context.reply_text(
                        "Invalid number. Please try again (or /cancel):"
                    )
                    self._expect_input(context.user_id, self._receive_open_dir)
                else:
                    await context.reply_text(
                        "Invalid number. Use /open to choose from recent"
                        " workspaces."
                    )
                return
        else:
            path = text
        if not os.path.isdir(path):
            if rearm_on_error:
                await context.reply_text(
                    f"Directory does not exist:\n{path}\n\n"
                    "Please enter a valid directory (or /cancel):"
                )
                self._expect_input(context.user_id, self._receive_open_dir)
            else:
                await context.reply_text(
                    f"Directory does not exist:\n{path}\n\n"
                    "Use /open to choose from recent workspaces."
                )
            return
        try:
            workspace.ensure_cozter_dir(path)
        except ValueError as exc:
            message = f"Workspace state is unsafe: {exc}"
            if rearm_on_error:
                message += "\n\nPlease enter a different directory (or /cancel):"
                self._expect_input(context.user_id, self._receive_open_dir)
            else:
                message += "\n\nUse /open to choose a different workspace."
            await context.reply_text(message)
            return
        workspace.select_workspace(context.user_id, path, self.platform_id)
        await context.reply_text(f"Workspace selected:\n{path}")

    async def cmd_model(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        backend_name = workspace.get_backend_name(workspace_path)
        if backend_name == workspace.FLEXIBLE_BACKEND:
            await context.reply_text(self._flexible_summary(workspace_path))
            return
        current = workspace.get_model(workspace_path)
        options = await asyncio.to_thread(workspace.get_available_models, workspace_path)
        await context.reply_text("\n".join([
            f"Current model: {current} (backend: {backend_name})\n",
            *self._picker_list(options, current, noun="model"),
        ]))
        self._expect_input(context.user_id, self._receive_model)

    async def _receive_model(
        self, context: BotContext,
    ) -> None:
        await self._apply_model_choice(
            context,
            fetch_options=workspace.get_available_models,
            retry_handler=self._receive_model,
            set_model=workspace.set_model,
            success_text="Model set to: {model}",
        )

    async def cmd_summary_model(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_summary_model(workspace_path)
        summary_backend = workspace.get_summary_backend_name(workspace_path)
        options = await asyncio.to_thread(
            workspace.get_available_summary_models, workspace_path,
        )
        await context.reply_text("\n".join([
            f"Current summary model: {current}"
            f" (summary agent: {summary_backend})\n",
            *self._picker_list(options, current, noun="model"),
        ]))
        self._expect_input(context.user_id, self._receive_summary_model)

    async def _receive_summary_model(
        self, context: BotContext,
    ) -> None:
        await self._apply_model_choice(
            context,
            fetch_options=workspace.get_available_summary_models,
            retry_handler=self._receive_summary_model,
            set_model=workspace.set_summary_model,
            success_text="Summary model set to: {model}",
        )

    async def cmd_agent(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_backend_name(workspace_path)
        options = workspace.AVAILABLE_BACKENDS
        await context.reply_text("\n".join([
            f"Current agent: {current}\n",
            *self._picker_list(
                options, current, noun="agent", first_number=0,
            ),
            f"\n{workspace.FLEXIBLE_BACKEND} splits each request by"
            " difficulty and routes the parts to its low/mid/high agents.",
        ]))
        self._expect_input(context.user_id, self._receive_agent)

    async def _receive_agent(self, context: BotContext) -> None:
        selected = await self._receive_backend_choice(
            context,
            options=workspace.AVAILABLE_BACKENDS,
            retry_handler=self._receive_agent,
            first_number=0,
        )
        if selected is None:
            return
        workspace_path, name = selected
        workspace.set_backend_name(workspace_path, name)
        if name == workspace.FLEXIBLE_BACKEND:
            await context.reply_text(
                f"Agent set to: {name}\n\n{self._flexible_summary(workspace_path)}"
            )
            return
        _, model, summary_model, _, summary_backend = (
            workspace.get_run_config(workspace_path)
        )
        await context.reply_text(
            f"Agent set to: {name}\n"
            f"Model: {model}\n"
            f"Summary agent: {summary_backend}\n"
            f"Summary model: {summary_model}"
        )

    async def _receive_backend_choice(
        self,
        context: BotContext,
        *,
        options: list[str],
        retry_handler: Callable[[BotContext], Awaitable[None]],
        first_number: int = 1,
    ) -> tuple[str, str] | None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return None
        text = context.text.strip()
        name = self._pick_option(text, options, first_number=first_number)
        if name is None:
            await context.reply_text(
                f"Unknown agent: {text}\nTry again (or /cancel):"
            )
            self._expect_input(context.user_id, retry_handler)
            return None
        return workspace_path, name

    async def _receive_model_choice(
        self,
        context: BotContext,
        *,
        fetch_options: Callable[[str], list[str]],
        retry_handler: Callable[[BotContext], Awaitable[None]],
    ) -> tuple[str, str] | None:
        """Shared picker-input handler for /model and /summarymodel.

        Resolves the workspace off-thread via *fetch_options*, matches the
        user's text against the available models, and re-prompts through
        *retry_handler* on an unknown name. Returns ``(ws, model)`` or
        ``None`` when the workspace is gone or the input did not match.
        """
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return None
        text = context.text.strip()
        options = await asyncio.to_thread(fetch_options, workspace_path)
        model = self._pick_option(text, options)
        if model is None:
            await context.reply_text(
                f"Unknown model: {text}\nTry again (or /cancel):"
            )
            self._expect_input(context.user_id, retry_handler)
            return None
        return workspace_path, model

    async def _apply_model_choice(
        self,
        context: BotContext,
        *,
        fetch_options: Callable[[str], list[str]],
        retry_handler: Callable[[BotContext], Awaitable[None]],
        set_model: Callable[[str, str], None],
        success_text: str,
    ) -> None:
        """Resolve a model-picker input, save it, and confirm the choice."""
        selected = await self._receive_model_choice(
            context,
            fetch_options=fetch_options,
            retry_handler=retry_handler,
        )
        if selected is None:
            return
        workspace_path, model = selected
        set_model(workspace_path, model)
        await context.reply_text(success_text.format(model=model))

    @staticmethod
    def _option_lines(
        options: list[str], current: str, *, first_number: int = 1,
    ) -> list[str]:
        """Number a picker's options and mark the active one."""
        return [
            f"  {option_index}. {name}{' <-' if name == current else ''}"
            for option_index, name in enumerate(options, first_number)
        ]

    @staticmethod
    def _picker_list(
        options: list[str], current: str, *, noun: str,
        first_number: int = 1,
    ) -> list[str]:
        """The shared body of a model/agent picker: the "Available …" list,
        the numbered options, and the trailing input prompt."""
        return [
            f"Available {noun}s:",
            *BotPlatform._option_lines(
                options, current, first_number=first_number,
            ),
            f"\nEnter a number or {noun} name (or /cancel):",
        ]

    @staticmethod
    def _flexible_summary(workspace_path: str) -> str:
        """Describe how the flexible agent is currently wired up."""
        lines = [
            "The flexible agent has no single model — it splits your"
            " request and routes each part to a difficulty tier:",
            "",
        ]
        for tier, (name, model) in workspace.get_flexible_run_config(
            workspace_path,
        ).items():
            lines.append(
                f"  {tier:<4} {name}/{model}"
                f" · effort {BotPlatform._flexible_effort_text(workspace_path, tier)}"
                f" — {workspace.FLEXIBLE_TIER_DESCRIPTIONS[tier]}"
            )
        lines.append(
            "\nPlanning and merging run on the summary agent:"
            f" {workspace.get_summary_backend_name(workspace_path)}"
            f"/{workspace.get_summary_model(workspace_path)}"
        )
        lines.append(
            "\nRebind a tier with /agent_flexible_<tier> or"
            " /model_flexible_<tier>, or set its effort with"
            " /effort_flexible_<tier>, where <tier> is "
            + "|".join(workspace.FLEXIBLE_TIERS)
            + "."
        )
        return "\n".join(lines)

    @staticmethod
    def _flexible_effort_text(workspace_path: str, tier: str) -> str:
        value = workspace.get_flexible_reasoning_effort(workspace_path, tier)
        inherited = workspace.get_flexible_reasoning_effort_override(workspace_path, tier) is None
        return f"{value}%" + (" (inherited from workspace)" if inherited else " (tier override)")

    @staticmethod
    def _effort_resolution_text(workspace_path: str, tier: str | None = None) -> str:
        """Show the native request level for the current backend or tiers."""
        name = workspace.get_backend_name(workspace_path)
        if tier is not None or name == workspace.FLEXIBLE_BACKEND:
            tiers = workspace.get_flexible_run_config(workspace_path)
            efforts = workspace.get_flexible_reasoning_efforts(workspace_path)
            lines = []
            for selected in ([tier] if tier is not None else workspace.FLEXIBLE_TIERS):
                backend_name, model = tiers[selected]
                native = backends_agent.get_backend(backend_name).describe_effort(efforts[selected], model)
                inherited = workspace.get_flexible_reasoning_effort_override(workspace_path, selected) is None
                source = "inherited from workspace" if inherited else "tier override"
                label = f"{backend_name}/{model} — {efforts[selected]}% ({source}) → {native}"
                if tier is None:
                    label = f"{selected}: {label}"
                lines.append(label)
            return "\n".join(lines)
        model = workspace.get_model(workspace_path)
        native = backends_agent.get_backend(name).describe_effort(workspace.get_reasoning_effort(workspace_path), model)
        return f"{name}/{model} → {native}"

    async def _show_flexible_picker(
        self,
        context: BotContext,
        workspace_path: str,
        tier: str,
        summary_line: str,
        options: Sequence[str],
        current: str,
        noun: str,
        handler: Callable[[BotContext], Awaitable[None]],
    ) -> None:
        await context.reply_text("\n".join([
            f"Flexible {tier} tier —"
            f" {workspace.FLEXIBLE_TIER_DESCRIPTIONS[tier]}",
            summary_line,
            f"Reasoning effort: {self._flexible_effort_text(workspace_path, tier)}\n",
            *self._picker_list(options, current, noun=noun),
        ]))
        self._expect_input(context.user_id, handler)

    async def _show_flexible_agent(self, context: BotContext, tier: str) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_flexible_backend_name(workspace_path, tier)
        # Exclude flexible to avoid tier loops.
        await self._show_flexible_picker(
            context,
            workspace_path,
            tier,
            f"Current agent: {current}\n",
            workspace.DIRECT_BACKENDS,
            current,
            "agent",
            functools.partial(self._receive_flexible_agent, tier=tier),
        )

    async def _receive_flexible_agent(
        self, context: BotContext, *, tier: str,
    ) -> None:
        selected = await self._receive_backend_choice(
            context,
            options=workspace.DIRECT_BACKENDS,
            retry_handler=functools.partial(
                self._receive_flexible_agent, tier=tier,
            ),
        )
        if selected is None:
            return
        workspace_path, name = selected
        workspace.set_flexible_backend_name(workspace_path, tier, name)
        await context.reply_text(
            f"Flexible {tier} agent set to: {name}\n"
            f"Flexible {tier} model: {workspace.get_flexible_model(workspace_path, tier)}"
        )

    async def _show_flexible_model(self, context: BotContext, tier: str) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_flexible_model(workspace_path, tier)
        backend_name = workspace.get_flexible_backend_name(workspace_path, tier)
        options = await asyncio.to_thread(
            workspace.get_available_flexible_models, workspace_path, tier,
        )
        await self._show_flexible_picker(
            context,
            workspace_path,
            tier,
            f"Current model: {current} (agent: {backend_name})\n",
            options,
            current,
            "model",
            functools.partial(self._receive_flexible_model, tier=tier),
        )

    async def _receive_flexible_model(
        self, context: BotContext, *, tier: str,
    ) -> None:
        def set_flexible_model(workspace_path: str, model: str) -> None:
            workspace.set_flexible_model(workspace_path, tier, model)

        await self._apply_model_choice(
            context,
            fetch_options=functools.partial(
                workspace.get_available_flexible_models, tier=tier,
            ),
            retry_handler=functools.partial(
                self._receive_flexible_model, tier=tier,
            ),
            set_model=set_flexible_model,
            success_text=f"Flexible {tier} model set to: {{model}}",
        )


    async def cmd_summary_agent(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_summary_backend_name(workspace_path)
        options = workspace.SUMMARY_BACKENDS
        await context.reply_text("\n".join([
            f"Current summary agent: {current}\n",
            *self._picker_list(options, current, noun="agent"),
        ]))
        self._expect_input(context.user_id, self._receive_summary_agent)

    async def _receive_summary_agent(self, context: BotContext) -> None:
        selected = await self._receive_backend_choice(
            context,
            options=workspace.SUMMARY_BACKENDS,
            retry_handler=self._receive_summary_agent,
        )
        if selected is None:
            return
        workspace_path, name = selected
        workspace.set_summary_backend_name(workspace_path, name)
        summary_model = workspace.get_summary_model(workspace_path)
        await context.reply_text(
            f"Summary agent set to: {name}\n"
            f"Summary model: {summary_model}"
        )


    async def _show_described_picker(
        self,
        context: BotContext,
        *,
        current: str,
        current_label: str,
        plural_label: str,
        noun: str,
        options: Sequence[str],
        descriptions: dict[str, str],
        notes: Sequence[str],
        receiver: Callable[[BotContext], Awaitable[None]],
    ) -> None:
        lines = [f"Current {current_label}: {current}\n", f"Available {plural_label}:"]
        for option_index, option in enumerate(options, 1):
            marker = " <-" if option == current else ""
            lines.append(f"  {option_index}. {option} - {descriptions[option]}{marker}")
        lines.extend(notes)
        lines.append(f"\nEnter a number or {noun} name (or /cancel):")
        await context.reply_text("\n".join(lines))
        self._expect_input(context.user_id, receiver)

    async def _receive_described_choice(
        self,
        context: BotContext,
        *,
        noun: str,
        options: Sequence[str],
        descriptions: dict[str, str],
        setter: Callable[[str, str], None],
        set_label: str,
        retry_handler: Callable[[BotContext], Awaitable[None]],
    ) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        text = context.text.strip().lower()
        choice = self._pick_option(text, options)
        if choice is None:
            await context.reply_text(
                f"Unknown {noun}: {text}\nTry again (or /cancel):"
            )
            self._expect_input(context.user_id, retry_handler)
            return
        try:
            setter(workspace_path, choice)
        except ValueError as exc:
            await context.reply_text(f"{exc}\nTry again (or /cancel):")
            self._expect_input(context.user_id, retry_handler)
            return
        await context.reply_text(f"{set_label} set to: {choice}\n{descriptions[choice]}")

    async def cmd_permission(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        notes: list[str] = []
        ceiling = workspace.permission_ceiling()
        if ceiling != "full":
            notes.append(
                f"\n(Capped at '{ceiling}' by config max_permission;"
                " higher modes are rejected.)"
            )
        notes.append(
            "\nTip: chat surfaces can't show a per-tool approval dialog, so"
            " 'confirm' is best-effort. For ask-before-acting behavior on"
            " any backend use /style collaborative — it pauses the turn for"
            " your reply."
        )
        await self._show_described_picker(
            context,
            current=workspace.get_permission(workspace_path),
            current_label="permission",
            plural_label="modes",
            noun="mode",
            options=workspace.AVAILABLE_PERMISSIONS,
            descriptions=workspace.PERMISSION_DESCRIPTIONS,
            notes=notes,
            receiver=self._receive_permission,
        )

    async def _receive_permission(self, context: BotContext) -> None:
        await self._receive_described_choice(
            context,
            noun="mode",
            options=workspace.AVAILABLE_PERMISSIONS,
            descriptions=workspace.PERMISSION_DESCRIPTIONS,
            setter=workspace.set_permission,
            set_label="Permission",
            retry_handler=self._receive_permission,
        )

    async def cmd_style(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        await self._show_described_picker(
            context,
            current=workspace.get_interaction_style(workspace_path),
            current_label="interaction style",
            plural_label="styles",
            noun="style",
            options=workspace.AVAILABLE_STYLES,
            descriptions=workspace.STYLE_DESCRIPTIONS,
            notes=[
                "\nCollaborative makes the agent ask before big or ambiguous"
                " actions and pause for your reply; autonomous makes it decide"
                " and proceed. Applies to chat turns (scheduled runs are always"
                " autonomous)."
            ],
            receiver=self._receive_style,
        )

    async def _receive_style(self, context: BotContext) -> None:
        await self._receive_described_choice(
            context,
            noun="style",
            options=workspace.AVAILABLE_STYLES,
            descriptions=workspace.STYLE_DESCRIPTIONS,
            setter=workspace.set_interaction_style,
            set_label="Interaction style",
            retry_handler=self._receive_style,
        )


    async def cmd_effort(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        if context.args.strip():
            context.text = context.args
            await self._receive_effort(context)
            return
        current = workspace.get_reasoning_effort(workspace_path)
        await context.reply_text(
            f"Current reasoning effort: {current}%\n"
            f"{self._effort_resolution_text(workspace_path)}\n\n"
            "Pick a percentage 0-100. Higher = more reasoning,"
            " slower & costlier. 0 = no override (server picks).\n\n"
            "100% selects the highest reasoning-effort level supported by"
            " the selected model. 1-99% use its lower levels. Models without"
            " adjustable effort keep their native behavior; Z.ai thinking"
            " switches retain their enabled/disabled behavior.\n\n"
            "Flexible tiers inherit this setting unless overridden with"
            " /effort_flexible_low, /effort_flexible_mid, or"
            " /effort_flexible_high.\n\n"
            "Applies to your chat turns (not compaction/routing)."
            "\nEnter a number 0-100 (or /cancel):"
        )
        self._expect_input(context.user_id, self._receive_effort)

    async def cmd_summary_effort(self, context: BotContext) -> None:
        if context.args.strip():
            context.text = context.args
            await self._receive_effort(context, summary=True)
            return
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        current = workspace.get_summary_reasoning_effort(workspace_path)
        await context.reply_text(
            f"Current summary reasoning effort: {current}%\n"
            f"{self._summary_effort_resolution_text(workspace_path, current)}\n\n"
            "0 uses the backend default. 100 selects the model's highest supported effort."
            "\nEnter a number 0-100 (or /cancel):"
        )
        self._expect_input(context.user_id, functools.partial(self._receive_effort, summary=True))

    @staticmethod
    def _summary_effort_resolution_text(workspace_path: str, value: int) -> str:
        name = workspace.get_summary_backend_name(workspace_path)
        model = workspace.get_summary_model(workspace_path)
        native = backends_agent.get_backend(name).describe_effort(value, model)
        return f"{name}/{model} → {native}"

    async def _receive_effort(self, context: BotContext, *, summary: bool = False) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        text = context.text.strip().rstrip("%").strip()
        value = try_parse_int(text)
        if value is None or not 0 <= value <= 100:
            error = f"Not a number: {context.text!r}" if value is None else f"Out of range: {value}"
            await context.reply_text(f"{error}\nEnter 0-100 (or /cancel):")
            self._expect_input(context.user_id, functools.partial(self._receive_effort, summary=summary))
            return
        if summary:
            workspace.set_summary_reasoning_effort(workspace_path, value)
            await context.reply_text(
                f"Summary reasoning effort set to: {value}%\n"
                + self._summary_effort_resolution_text(workspace_path, value)
            )
            return
        workspace.set_reasoning_effort(workspace_path, value)
        await context.reply_text(
            f"Reasoning effort set to: {value}%\n"
            + self._effort_resolution_text(workspace_path)
        )

    async def _show_flexible_effort(self, context: BotContext, tier: str) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        if context.args.strip():
            context.text = context.args
            await self._receive_flexible_effort(context, tier=tier)
            return
        await context.reply_text(
            f"Flexible {tier} reasoning effort: {self._flexible_effort_text(workspace_path, tier)}\n"
            f"{self._effort_resolution_text(workspace_path, tier)}\n\n"
            "Enter 0-100, or default to inherit the workspace effort."
            " 0 explicitly uses the backend default; 100 selects the model's"
            " highest supported effort.\nEnter a value (or /cancel):"
        )
        self._expect_input(context.user_id, functools.partial(self._receive_flexible_effort, tier=tier))

    async def _receive_flexible_effort(self, context: BotContext, *, tier: str) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        text = context.text.strip().rstrip("%").strip()
        if text.casefold() == "default":
            value = None
        else:
            value = try_parse_int(text)
            if value is None or not 0 <= value <= 100:
                await context.reply_text("Enter 0-100, or default to inherit (or /cancel):")
                self._expect_input(context.user_id, functools.partial(self._receive_flexible_effort, tier=tier))
                return
        workspace.set_flexible_reasoning_effort(workspace_path, tier, value)
        await context.reply_text(f"Flexible {tier} reasoning effort set to: {self._flexible_effort_text(workspace_path, tier)}"
                             + f"\n{self._effort_resolution_text(workspace_path, tier)}")


    async def cmd_refresh(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        names = workspace.DIRECT_BACKENDS
        catalogs = await asyncio.gather(*(
            asyncio.to_thread(workspace.refresh_available_models_for_backend, name, workspace_path)
            for name in names
        ), return_exceptions=True)
        lines = [
            f"{name}: refresh failed" if isinstance(models, BaseException)
            else f"{name}: {len(models)} model(s)"
            for name, models in zip(names, catalogs)
        ]
        await context.reply_text(
            "Model catalogs refreshed for chat, summaries, and Flexible.\n"
            + "\n".join(lines)
            + "\nSelected models, configuration, and native conversations are preserved."
        )


    @staticmethod
    def _first_command_argument(context: BotContext) -> str:
        """Return the normalized first argument supplied to a command."""
        arguments = context.args.strip().lower().split()
        return arguments[0] if arguments else ""

    @staticmethod
    async def _set_decimal_workspace_setting(
        context: BotContext,
        workspace_path: str,
        argument: str,
        *,
        setter: Callable[[str, int], None],
        success_message: str,
    ) -> bool:
        """Set a decimal workspace value, returning whether it was handled."""
        if not argument.isdecimal():
            return False
        value = parse_decimal_int(argument)
        if value is None:
            await context.reply_text("Error: number is too large.")
            return True
        try:
            setter(workspace_path, value)
        except ValueError as exc:
            await context.reply_text(f"Error: {exc}")
            return True
        await context.reply_text(success_message.format(value=value))
        return True

    async def _workspace_for_decimal_setting(
        self,
        context: BotContext,
        *,
        setter: Callable[[str, int], None],
        success_message: str,
    ) -> str | None:
        """Return the workspace when a decimal setting was not handled."""
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return None
        if await self._set_decimal_workspace_setting(
            context,
            workspace_path,
            self._first_command_argument(context),
            setter=setter,
            success_message=success_message,
        ):
            return None
        return workspace_path

    async def cmd_compact(self, context: BotContext) -> None:
        workspace_path = await self._workspace_for_decimal_setting(
            context,
            setter=workspace.set_compact_interval,
            success_message="Fallback compact interval set to {value} messages.",
        )
        if workspace_path is None:
            return

        current = workspace.get_compact_interval(workspace_path)
        sessions = session.list_sessions(workspace_path)
        total_messages = sum(session.get("message_count", 0) for session in sessions)
        lines = [
            f"Fallback compact interval: {current} messages",
            f"Sessions: {len(sessions)} ({total_messages} total messages)",
            "",
            "Compaction is automatic. When every selected recipient model "
            "has a known context window, Cozter compacts from its estimated "
            "token use (while respecting /context). Otherwise it falls back "
            f"to every {current} stored messages.",
            "",
            "Usage:",
            "  /compact <number> - set fallback interval",
        ]
        await context.reply_text("\n".join(lines))


    async def cmd_context(self, context: BotContext) -> None:
        workspace_path = await self._workspace_for_decimal_setting(
            context,
            setter=workspace.set_history_budget,
            success_message="Context budget set to {value} characters.",
        )
        if workspace_path is None:
            return

        current = workspace.get_history_budget(workspace_path)
        lines = [
            f"Context budget: {current} characters",
            "",
            "Colony memory, long-term memory, the session summary, and"
            " recent messages are prepended to each turn up to this"
            " budget; the oldest recent messages are dropped first to fit."
            " Measured in characters as a provider-agnostic proxy for"
            " tokens — raise it for large-context models, lower it for"
            " small local ones.",
            "",
            "Usage:",
            "  /context <number> - set the budget (characters)",
        ]
        await context.reply_text("\n".join(lines))


    async def cmd_new_session(self, context: BotContext) -> None:
        """Start a fresh session in the current workspace.

        Normally every turn continues the user's last-active session
        (persisted in ``.cozter/last_session.json``, so a bot restart
        resumes where the user left off). This command creates a new
        session and pins it as the new last_session, so the next
        message starts a clean conversation without affecting any
        existing session's history.
        """
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        data = session.create_session(workspace_path)
        session.set_last_session(workspace_path, context.user_id, data["id"])
        await context.reply_text(
            f"Started new session: {data['name']}\n"
            "Your next message goes into this fresh session.",
        )


    @staticmethod
    def _pick_session(choice: str, sessions: list[dict]) -> dict | None:
        """Resolve a /sessions selection: 1-based number, exact, or substring."""
        if not isinstance(choice, str) or not isinstance(sessions, list):
            return None
        choice = choice.strip()
        if choice.isdecimal():
            number = parse_decimal_int(choice)
            if number is None:
                return None
            index = number - 1
            if 0 <= index < len(sessions) and isinstance(sessions[index], dict):
                return sessions[index]
            return None
        low = choice.lower()
        named = [
            session for session in sessions
            if isinstance(session, dict) and isinstance(session.get("name"), str)
        ]
        for named_session in named:
            if named_session["name"].lower() == low:
                return named_session
        for named_session in named:
            if low and low in named_session["name"].lower():
                return named_session
        return None

    async def cmd_sessions(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        argument = context.args.strip()
        if argument:
            await self._switch_session(context, workspace_path, argument)
            return
        sessions = session.list_sessions(workspace_path)
        if not sessions:
            await context.reply_text(
                "No sessions yet — send a message to start one.",
            )
            return
        current = session.get_last_session(workspace_path, context.user_id)
        lines = ["Sessions (newest first):"]
        for session_index, existing in enumerate(sessions, 1):
            marker = " <-" if existing["id"] == current else ""
            lines.append(
                f"  {session_index}. {existing['name']} ({existing['message_count']} msgs){marker}"
            )
        lines.append(
            "\nReply with a number or name to switch, /newsession for a"
            " fresh one (or /cancel):"
        )
        await context.reply_text("\n".join(lines))
        self._expect_input(context.user_id, self._receive_session_switch)

    async def _receive_session_switch(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        await self._switch_session(context, workspace_path, context.text.strip())

    async def _switch_session(
        self, context: BotContext, workspace_path: str, choice: str,
    ) -> None:
        sessions = session.list_sessions(workspace_path)
        target = self._pick_session(choice, sessions)
        if target is None:
            await context.reply_text(
                f"No session matches {choice!r}. Use /sessions to list them.",
            )
            return
        session.set_last_session(workspace_path, context.user_id, target["id"])
        await context.reply_text(
            f"Switched to session: {target['name']}\n"
            "Your next message continues this conversation.",
        )

    async def cmd_colony(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        first = self._first_command_argument(context)

        if first == "now":
            await context.reply_text("Consolidating colony...")
            summary_model = workspace.get_summary_model(workspace_path)
            summary_backend = workspace.get_summary_backend_name(workspace_path)
            consolidated = await colony.consolidate(
                workspace_path, summary_model, backend_name=summary_backend,
            )
            if consolidated:
                items = colony.get_items(workspace_path)
                await context.reply_text(
                    f"Colony consolidated ({len(items)} item(s))."
                )
            else:
                await context.reply_text(
                    "Colony pass produced no changes (see logs)."
                )
            return

        if await self._set_decimal_workspace_setting(
            context,
            workspace_path,
            first,
            setter=workspace.set_colony_interval,
            success_message="Colony interval set to {value} compaction(s).",
        ):
            return

        items = colony.get_items(workspace_path)
        count = colony.get_compact_count(workspace_path)
        interval = workspace.get_colony_interval(workspace_path)
        remainder = count % interval if interval > 0 else 0
        until = interval - remainder if interval > 0 else 0
        lines = [
            f"Colony items: {len(items)}",
            f"Compactions since last pass: {remainder}/{interval}",
            f"Compactions until next pass: {until}",
            "",
        ]
        if items:
            lines.append("Items:")
            for item_index, item in enumerate(items, 1):
                lines.append(f"  {item_index}. {item}")
            lines.append("")
        lines.extend([
            "Usage:",
            "  /colony <number> - set interval (compactions per pass)",
            "  /colony now - run consolidation immediately",
        ])
        await context.reply_text("\n".join(lines))

    def _holds_queue(self, user_id: str) -> bool:
        return user_id in self._paused_jobs or user_id in self._manually_paused

    def _requeue_active_entry_for_pause(self, user_id: str, entry_id: str) -> None:
        """Re-queue a frozen active entry in memory from its durable row.

        Synchronous so ``/pause`` can run inside the dispatch while the
        frozen turn still owns the per-user task lock. Falls back to a
        prompt-less marker only when the durable row is already gone; the
        drain loop drops malformed shapes, and resume still clears the
        hold and restarts the queue.
        """
        try:
            data = self._read_queue_file()
        except Exception:
            logger.exception(
                "Could not read queue file for paused user=%s", user_id,
            )
            return
        stored = next(
            (entry for entry in self._queue_entries(data.get(user_id))
             if entry.get("id") == entry_id),
            None,
        )
        queue = self._ensure_message_queue(user_id)
        if any(
            isinstance(item, tuple) and len(item) == 4 and item[2] == entry_id
            for item in queue._queue
        ):
            self._promote_queue_entry(queue, entry_id)
            return
        if stored is None:
            queue.put_nowait(("", "", entry_id, False))
        else:
            queue.put_nowait((stored.get("text", ""), stored.get("chat_id", ""),
                              entry_id, stored.get("ephemeral") is True))
        self._promote_queue_entry(queue, entry_id)

    def _freeze_active_turn_for_pause(self, user_id: str) -> None:
        """Cancel only the in-flight drain/turn tasks, retaining queued work.

        Synchronous: cancelling here avoids awaiting the turn's own settling
        inside the ``/pause`` command while it still owns the per-user task
        lock. ``CancelledError`` keeps the active queue entry durable, and
        ``/pause`` re-queues it in memory so resume restarts it. Returns
        nothing; a cancelled background deliverer counts as frozen too.
        """
        inject_queue = self._inject_queues.get(user_id)
        if inject_queue is not None:
            inject_queue.close()
        active_entry = self._active_queue_entries.get(user_id)
        drain = self._queue_drain_tasks.get(user_id)
        running = self._running_tasks.get(user_id)
        in_flight: list = []
        for task in (drain, running):
            if (
                task is not None
                and not task.done()
                and all(task is not seen for seen in in_flight)
            ):
                in_flight.append(task)
        if not in_flight and active_entry is None:
            return
        self._cancel_acknowledged.add(user_id)
        for task in in_flight:
            task.cancel()
        if active_entry:
            self._requeue_active_entry_for_pause(user_id, active_entry)

    async def cmd_pause(self, context: BotContext) -> None:
        """Hold all work until next user message resumes it."""
        self._pending_input.pop(context.user_id, None)
        user_id = context.user_id
        self._manually_paused.add(user_id)
        # Freeze a live turn as well: the flag alone only gates future
        # queue drain, scheduler, retries and delivery.
        self._freeze_active_turn_for_pause(user_id)
        await context.reply_text(
            "Paused. Send 'resume', a new task message or a file to resume."
        )

    def _resume_manual_pause(self, user_id: str) -> bool:
        if user_id not in self._manually_paused:
            return False
        self._manually_paused.discard(user_id)
        self._start_queue_drain(user_id)
        return True

    async def cmd_stop(self, context: BotContext) -> None:
        task_running, cancelled_work = await self._cancel_user_work(context.user_id)
        if task_running or cancelled_work:
            await context.reply_text("Cancelled.")
            return
        await context.reply_text("Nothing is running.")


    async def cmd_background(self, context: BotContext) -> None:
        """Launch a provider-owned detached task and arrange its callback."""
        task_prompt = context.args.strip()
        if not task_prompt:
            await context.reply_text("Usage: /bg <task>")
            return
        if self._stopping:
            await context.reply_text("Cozter is stopping. Retry /bg after startup.")
            return
        if self._update_restart_pending:
            await context.reply_text("Update handoff in progress. Please retry /bg shortly.")
            return
        if self._cancel_work_depths.get(context.user_id, 0):
            await context.reply_text("Cancellation is still finishing. Please retry /bg afterward.")
            return
        generation = self._cancel_generations.get(context.user_id, 0)
        task = asyncio.create_task(self._run_background_command(context, task_prompt, generation))
        tasks = self._detached_launch_tasks.setdefault(context.user_id, set())
        tasks.add(task)
        try:
            await task
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.wait((task,))
                except asyncio.CancelledError:
                    continue
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        finally:
            tasks.discard(task)
            if not tasks:
                self._detached_launch_tasks.pop(context.user_id, None)

    async def _run_background_command(
        self, context: BotContext, task_prompt: str, generation: int,
    ) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None or self._cancel_generations.get(context.user_id, 0) != generation:
            return
        backend_name, model, summary_model, permission, summary_backend = (
            workspace.get_run_config(workspace_path)
        )
        try:
            launch = await agent.launch_detached(
                task_prompt,
                workspace_path,
                context.user_id,
                model=model,
                summary_model=summary_model,
                approval=permission,
                backend_name=backend_name,
                summary_backend_name=summary_backend,
            )
        except Exception as exc:
            await context.reply_text(f"Could not start background task: {exc}")
            return
        try:
            if self._cancel_generations.get(context.user_id, 0) != generation:
                raise asyncio.CancelledError
            tracked = await self._register_detached_task(
                user_id=context.user_id,
                chat_id=context.chat_id,
                workspace_path=workspace_path,
                session_id=launch.session_id,
                backend_name=launch.backend_name,
                task_id=launch.task_id,
                validate=True,
                generation=generation,
            )
            if self._cancel_generations.get(context.user_id, 0) != generation:
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            await self._cleanup_cancelled_detached_launch(context.user_id, workspace_path, launch)
            raise
        except Exception:
            logger.exception(
                "Could not persist detached task %s", launch.task_id,
            )
            tracked = False
        try:
            await self._acknowledge_background_launch(context, launch, tracked, generation)
        except asyncio.CancelledError:
            await self._cleanup_cancelled_detached_launch(context.user_id, workspace_path, launch)
            raise

    async def _acknowledge_background_launch(
        self, context: BotContext, launch: agent.DetachedTaskLaunch, tracked: bool, generation: int,
    ) -> None:
        if self._cancel_generations.get(context.user_id, 0) != generation:
            raise asyncio.CancelledError
        if tracked:
            await context.reply_text(
                f"Started background task {launch.task_id}. "
                "I’ll post its final result here.",
            )
            return
        await context.reply_text(
            f"Started background task {launch.task_id}, but Cozter could "
            "not verify it for completion delivery. Check it with "
            f"`claude agents` or `claude logs {launch.task_id}`.",
        )

    async def _cleanup_cancelled_detached_launch(
        self, user_id: str, workspace_path: str, launch: agent.DetachedTaskLaunch,
    ) -> None:
        cleanup = asyncio.create_task(self._stop_cancelled_detached_launch(user_id, workspace_path, launch))
        while not cleanup.done():
            try:
                await asyncio.wait((cleanup,))
            except asyncio.CancelledError:
                continue
        cleanup.result()

    async def _stop_cancelled_detached_launch(
        self, user_id: str, workspace_path: str, launch: agent.DetachedTaskLaunch,
    ) -> None:
        """Stop a known provider task cancelled during validation or persistence."""
        try:
            backend = backends_agent.get_backend(launch.backend_name)
            stopped = await backend.stop_detached_task(workspace_path, launch.task_id)
            if stopped:
                for record in await self._list_detached_task_records():
                    if (record["user_id"] == user_id and record["backend_name"] == launch.backend_name
                            and record["task_id"] == launch.task_id):
                        await self._remove_detached_task_record(record["id"])
        except Exception:
            logger.warning("Could not stop cancelled detached launch %s", launch.task_id, exc_info=True)

    async def cmd_inject(self, context: BotContext) -> None:
        text = context.args.strip()
        if not text:
            await context.reply_text("Usage: /inject <message>")
            return
        if context.user_id in self._manually_paused:
            await context.reply_text(
                "Paused. Your message resumes work; send it as plain text"
                " instead of /inject.",
            )
            return
        inject_queue = self._inject_queues.get(context.user_id)
        if inject_queue is not None:
            outcome = inject_queue.put_if_active(text)
            if outcome == "accepted":
                try:
                    await asyncio.wait_for(
                        context.reply_text("Injected."),
                        timeout=_INJECT_ACK_TIMEOUT_SEC,
                    )
                except TimeoutError:
                    logger.warning(
                        "Inject ack send timed out after %.1fs (message queued)",
                        _INJECT_ACK_TIMEOUT_SEC,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("Inject ack send failed", exc_info=True)
                return
            if outcome == "full":
                await context.reply_text("Inject queue full.")
                return
            # "finished": delivery may hold the lock; queue a follow-up, don't drop.
        user_id = context.user_id
        lock = self._task_locks.get(user_id)
        running = self._running_tasks.get(user_id)
        turn_active = (
            inject_queue is not None
            or (lock is not None and lock.locked())
            or (running is not None and not running.done())
            or user_id in self._pending_reply_delivery_users
        )
        if not turn_active:
            await context.reply_text("No task is running.")
            return
        generation = self._cancel_generations.get(user_id, 0)
        message_queue = self._ensure_message_queue(user_id)
        was_awaiting = user_id in self._awaiting_answer
        try:
            result = await self._admit_queue_entry(user_id, text, context.chat_id, generation)
        except QueueCapacityError:
            await context.reply_text("Queue full. Wait or /stop first.")
            return
        if result is None or result.entry is None:
            return
        entry_id = result.entry["id"]
        try:
            if was_awaiting:
                await self._resume_awaiting_answer(
                    user_id, message_queue, entry_id,
                    reason="inject arrived after turn finished",
                )
            await context.reply_text(
                f"Queued ({message_queue.qsize()}/{self.max_queue_size})."
                " Running next.",
            )
        finally:
            if self._cancel_generations.get(user_id, 0) == generation:
                self._start_queue_drain(user_id)


    async def cmd_reserve(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        await context.reply_text(
            "Select days for this schedule.\n"
            "Weekday names repeat weekly (e.g., 'mon,wed,fri').\n"
            "Numbers 1-31 are dates every month (e.g., '1,15').\n"
            "MM/dd dates repeat yearly (e.g., '12/25' or '02/29').\n"
            "Use 'all' for daily, or combine them (e.g., 'mon,15,12/25').\n"
            "Dates missing from a month are skipped; '02/29' uses leap years.\n\n"
            "Enter days (or /cancel):"
        )
        self._expect_input(context.user_id, self._receive_reserve_days)

    async def _receive_reserve_days(self, context: BotContext) -> None:
        text = context.text.strip().lower()
        days = schedules.parse_days(text)
        if not days:
            await context.reply_text(
                "Could not parse days. Use weekday names for weekly,"
                " dates 1-31 for monthly, MM/dd for yearly, or 'all' for daily"
                " (e.g., 'mon,15,12/25'). Use valid dates; '02/29' is allowed"
                " (or /cancel):"
            )
            self._expect_input(context.user_id, self._receive_reserve_days)
            return
        await context.reply_text(
            f"Days: {schedules.format_days(days)}\n\n"
            "Enter time in HH:MM (24-hour) format (or /cancel):"
        )

        self._expect_input(
            context.user_id,
            functools.partial(self._receive_reserve_time, days=days),
        )

    async def _receive_reserve_time(
        self, context: BotContext, days: list[schedules.ScheduleDay],
    ) -> None:
        time_str = schedules.parse_time(context.text.strip())
        if time_str is None:
            await context.reply_text(
                "Invalid time. Enter HH:MM (24-hour, e.g., 09:30)"
                " (or /cancel):"
            )

            self._expect_input(
                context.user_id,
                functools.partial(self._receive_reserve_time, days=days),
            )
            return
        await context.reply_text(
            f"Time: {time_str}\n\n"
            "Enter the command to run at that time (or /cancel):"
        )

        self._expect_input(
            context.user_id,
            functools.partial(
                self._receive_reserve_command,
                days=days,
                time_str=time_str,
            ),
        )

    async def _receive_reserve_command(
        self, context: BotContext, days: list[schedules.ScheduleDay], time_str: str,
    ) -> None:
        command = context.text.strip()
        if not command:
            await context.reply_text(
                "Command cannot be empty. Try again (or /cancel):"
            )

            self._expect_input(
                context.user_id,
                functools.partial(
                    self._receive_reserve_command,
                    days=days,
                    time_str=time_str,
                ),
            )
            return

        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return

        schedule = {
            "id": uuid.uuid4().hex[:12],
            "days": days,
            "time": time_str,
            "command": command,
            "created": datetime.now().isoformat(),
            "chat_id": context.chat_id,
            "user_id": context.user_id,
            "platform_id": self.platform_id,
        }
        # Hold the lock against scheduler ticks.
        async with workspace.get_lock(workspace_path):
            schedules.add_schedule(workspace_path, context.user_id, schedule)
        await context.reply_text(
            "Schedule created:\n"
            f"  Days: {schedules.format_days(days)}\n"
            f"  Time: {time_str}\n"
            f"  Command: {command}"
        )


    def _platform_schedules(self, workspace_path: str, user_id: str) -> list[dict]:
        """Return only schedules explicitly owned by this platform."""
        return [
            record for record in schedules.list_schedules(workspace_path, user_id)
            if record.get("platform_id") == self.platform_id
        ]

    async def cmd_schedules(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        user_schedules = self._platform_schedules(workspace_path, context.user_id)
        if not user_schedules:
            await context.reply_text("No schedules.")
            return
        lines = ["Schedules:"]
        for schedule_index, schedule in enumerate(user_schedules, 1):
            days_str = schedules.format_days(schedule.get("days"))
            lines.append(
                f"  {schedule_index}. [{days_str}] {schedule.get('time', '?')}"
                f" — {schedule.get('command', '')}"
            )
        lines.append(
            "\nEnter a number to delete, or /cancel to exit:"
        )
        await context.reply_text("\n".join(lines))
        self._expect_input(context.user_id, self._receive_schedules)

    async def _receive_schedules(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        user_schedules = self._platform_schedules(workspace_path, context.user_id)
        text = context.text.strip()
        if not text.isdecimal():
            await context.reply_text(
                "Invalid input. Enter a number or /cancel:"
            )
            self._expect_input(context.user_id, self._receive_schedules)
            return
        number = parse_decimal_int(text)
        index = -1 if number is None else number - 1
        if not (0 <= index < len(user_schedules)):
            await context.reply_text(
                "Invalid number. Try again (or /cancel):"
            )
            self._expect_input(context.user_id, self._receive_schedules)
            return
        removed = user_schedules[index]
        schedule_id = removed.get("id")
        if not isinstance(schedule_id, str) or not schedule_id:
            await context.reply_text(
                "That schedule entry is malformed and cannot be deleted "
                "by id. Fix or remove it from .cozter/schedules.json."
            )
            return
        async with workspace.get_lock(workspace_path):
            schedules.remove_schedule(workspace_path, context.user_id, schedule_id)
        await context.reply_text(
            f"Removed: [{schedules.format_days(removed.get('days'))}]"
            f" {removed.get('time', '?')} — {removed.get('command', '')}"
        )

    def _platform_state_file_path(self, stem: str) -> str:
        """Return a durable per-platform state path with a safe file name."""
        os.makedirs(workspace.CONFIG_DIR, exist_ok=True)
        safe = _UNSAFE_FILENAME_CHARS_RE.sub('_', self.platform_id)
        return os.path.join(workspace.CONFIG_DIR, f"{stem}_{safe}.json")

    def _read_platform_state_file(self, path: str, label: str) -> dict:
        """Load one platform-scoped durable state file."""
        return load_json_object(path, label, logger)

    def _write_platform_state_file(self, path: str, data: dict) -> None:
        """Atomically save one platform-scoped durable state file."""
        save_json_object(path, data)

    def _queue_file_path(self) -> str:
        return os.path.splitext(self._platform_state_file_path("queue"))[0] + ".sqlite3"

    def _queue_store(self) -> QueueStore:
        return QueueStore(self._queue_file_path())

    def _read_queue_file(self) -> dict:
        return self._queue_store().read_entries()

    @staticmethod
    def _queue_entries(value: object) -> list[dict]:
        if not isinstance(value, list):
            return []
        return [entry for entry in value if isinstance(entry, dict)]

    def _write_queue_file(self, data: dict) -> None:
        self._queue_store().write_entries(data)

    async def _load_job_checkpoint(self, user_id: str, entry_id: str) -> dict:
        def read() -> dict:
            for entry in self._queue_entries(self._read_queue_file().get(user_id)):
                if entry.get("id") == entry_id:
                    job = entry.get("job")
                    return job if isinstance(job, dict) else {}
            return {}

        return await run_durable_file_operation(self._queue_file_lock, read)

    async def _save_job_checkpoint(
        self, user_id: str, entry_id: str, job: dict,
    ) -> bool:
        """Checkpoint an existing job without resurrecting a cancelled entry."""
        def save() -> bool:
            data = self._read_queue_file()
            entries = self._queue_entries(data.get(user_id))
            for entry in entries:
                if entry.get("id") == entry_id:
                    entry["job"] = job
                    # The running request must win over later arrivals even
                    # if it originally entered through the direct path.
                    data[user_id] = [entry, *[item for item in entries if item is not entry]]
                    self._write_queue_file(data)
                    return True
            return False

        return await run_durable_file_operation(self._queue_file_lock, save)

    async def _retain_job_entry(self, user_id: str, entry_id: str) -> None:
        """Put unfinished work first in memory, retaining durable FIFO order."""
        def read() -> dict | None:
            return next((entry for entry in self._queue_entries(
                self._read_queue_file().get(user_id),
            ) if entry.get("id") == entry_id), None)

        entry = await run_durable_file_operation(self._queue_file_lock, read)
        if entry is None:
            return
        queue = self._ensure_message_queue(user_id)
        if not any(isinstance(item, tuple) and len(item) == 4
                   and item[2] == entry_id for item in queue._queue):
            queue.put_nowait((entry.get("text", ""), entry.get("chat_id", ""),
                              entry_id, entry.get("ephemeral") is True))
        self._promote_queue_entry(queue, entry_id)

    async def _pause_job_after_failure(
        self, user_id: str, entry_id: str, chat_id: str, error: Exception,
    ) -> None:
        async with self._ensure_dispatch_admission_lock(user_id):
            try:
                job = await self._load_job_checkpoint(user_id, entry_id)
                job.update({"state": "paused", "instruction": f"Resolve this failure and finish the original job: {error}"})
                await self._save_job_checkpoint(user_id, entry_id, job)
                await self._retain_job_entry(user_id, entry_id)
            except Exception:
                # The original inbound entry is already durable. A failed
                # checkpoint write must never turn it into a completed request.
                logger.exception("Could not save failure checkpoint for unfinished job")
            finally:
                self._paused_jobs.add(user_id)
        await self._send_text_best_effort(
            chat_id, f"Current job remains unfinished: {error}. "
            "Later jobs are held; reply with guidance or use /stop to cancel.",
        )

    async def _resume_paused_job(
        self, user_id: str, chat_id: str, guidance: str, generation: int,
    ) -> bool:
        if user_id not in self._paused_jobs:
            return False

        def resume() -> bool:
            if self._cancel_generations.get(user_id, 0) != generation:
                return False
            data = self._read_queue_file()
            entries = self._queue_entries(data.get(user_id))
            if not entries or entries[0].get("chat_id") != chat_id:
                return False
            job = entries[0].get("job")
            if not isinstance(job, dict) or job.get("state") != "paused":
                return False
            request = job.get("request") or entries[0].get("text", "")
            job["request"] = request + "\n\n[User guidance for the unfinished job]:\n" + guidance
            job["state"] = "running"
            for key in (
                "next_retry_at",
                "retry_count",
                "retry_reason",
                "continued_status_sent",
                "stall_count",
                "stall_signature",
                "continuation_count",
            ):
                job.pop(key, None)
            self._write_queue_file(data)
            return True

        async with self._ensure_dispatch_admission_lock(user_id):
            resumed = await run_durable_file_operation(self._queue_file_lock, resume)
        if self._cancel_generations.get(user_id, 0) != generation:
            return False
        if resumed:
            self._paused_jobs.discard(user_id)
            self._awaiting_answer.discard(user_id)
            self._start_queue_drain(user_id)
        return resumed

    async def _admit_queue_entry(
        self, user_id: str, text: str, chat_id: str, generation: int, *,
        ephemeral: bool = False, workspace_path: str | None = None,
        occurrence: ScheduledOccurrence | None = None,
    ) -> AdmissionResult | None:
        """Commit durable ownership and publish once at a single boundary.

        Every producer uses the same per-owner admission barrier. /stop bumps
        its generation before acquiring that barrier, then clears the store.
        Once I/O starts, cancellation waits for the transaction and publishes
        accepted work before unwinding; no accepted job depends on its caller
        surviving to a separate queue.put().
        """
        if ephemeral and workspace_path is None:
            workspace_path = await self._current_workspace_for_turn(user_id, chat_id)
        if ephemeral and (not isinstance(workspace_path, str) or not workspace_path.strip()):
            raise ValueError("Scheduled queue entries require an originating workspace")
        entry = {"id": occurrence.entry_id(self.platform_id) if occurrence else uuid.uuid4().hex,
                 "text": text, "chat_id": chat_id}
        if ephemeral:
            entry["ephemeral"] = True
        if workspace_path is not None:
            entry["job"] = {"workspace_path": workspace_path}
        if occurrence is not None:
            if not ephemeral or occurrence.owner_id != user_id:
                raise ValueError("Scheduled admission requires its owning user")
            entry["job"] = {"workspace_path": occurrence.workspace_path,
                            "schedule_id": occurrence.schedule_id, "schedule_slot": occurrence.slot}
        message_queue = self._ensure_message_queue(user_id)
        published = False

        def publish(result: AdmissionResult) -> None:
            nonlocal published
            if self._cancel_generations.get(user_id, 0) != generation or result.entry is None:
                return
            stored = result.entry
            if self._active_queue_entries.get(user_id) == stored["id"]:
                return
            if not any(isinstance(item, tuple) and len(item) == 4 and item[2] == stored["id"]
                       for item in message_queue._queue):
                message_queue.put_nowait((stored["text"], stored["chat_id"], stored["id"],
                                      stored.get("ephemeral") is True))
            published = True

        try:
            async with self._ensure_dispatch_admission_lock(user_id):
                if self._cancel_generations.get(user_id, 0) != generation:
                    return None
                if self.max_queue_size > 0 and message_queue.qsize() >= self.max_queue_size:
                    raise QueueCapacityError("Waiting-work queue is full")
                result = await run_durable_file_operation(
                    self._queue_file_lock,
                    lambda: self._queue_store().admit(user_id, entry, occurrence),
                    on_complete=publish,
                )
                if self._cancel_generations.get(user_id, 0) != generation:
                    return None
                return result
        except BaseException:
            if published and self._cancel_generations.get(user_id, 0) == generation:
                self._start_queue_drain(user_id)
            raise

    async def _persist_complete(
        self, user_id: str, entry_id: str,
    ) -> None:
        completed_job: tuple[str, str | None] | None = None

        def complete() -> tuple[str, str | None] | None:
            data = self._read_queue_file()
            entries = self._queue_entries(data.get(user_id))
            if not entries:
                if user_id in data:
                    data.pop(user_id, None)
                    self._write_queue_file(data)
                return None
            completed = next((entry for entry in entries if entry.get("id") == entry_id), {})
            job = completed.get("job", {})
            workspace_path = job.get("workspace_path") if isinstance(job, dict) else None
            remaining = [entry for entry in entries if entry.get("id") != entry_id]
            if len(remaining) == len(entries):
                return None
            if remaining:
                data[user_id] = remaining
            else:
                data.pop(user_id, None)
            self._write_queue_file(data)
            if not isinstance(workspace_path, str) or not workspace_path:
                return None
            session_id = job.get("session_id") if completed.get("ephemeral") is True else None
            return workspace_path, session_id if isinstance(session_id, str) and session_id else None

        def committed(job: tuple[str, str | None] | None) -> None:
            nonlocal completed_job
            completed_job = job

        try:
            await run_durable_file_operation(self._queue_file_lock, complete, on_complete=committed)
        finally:
            if completed_job is not None:
                completed_workspace, session_id = completed_job
                from .. import execution_state

                try:
                    if session_id is not None:
                        await self._delete_ephemeral_session(completed_workspace, session_id)
                finally:
                    try:
                        await execution_state.discard_execution(completed_workspace, entry_id)
                    except (OSError, ValueError):
                        logger.warning("Could not clean completed backend continuation", exc_info=True)

    async def _delete_ephemeral_session(self, workspace_path: str, session_id: str) -> None:
        try:
            await run_durable_file_operation(
                workspace.get_lock(workspace_path),
                lambda: session.delete_session(workspace_path, session_id),
                required_cleanup=True,
            )
        except Exception:
            logger.warning("Failed to delete ephemeral session %s", session_id, exc_info=True)

    async def _delete_ephemeral_sessions(
        self, sessions: list[tuple[str, str]],
    ) -> None:
        cancelled: asyncio.CancelledError | None = None
        for workspace_path, session_id in sessions:
            try:
                await self._delete_ephemeral_session(workspace_path, session_id)
            except asyncio.CancelledError as error:
                cancelled = error
        if cancelled is not None:
            raise cancelled

    async def _clear_persistent_queue(
        self,
        user_id: str,
        *,
        defer_session_cleanup: list[tuple[str, str]] | None = None,
    ) -> int:
        sessions: list[tuple[str, str]] = []

        def clear() -> int:
            data = self._read_queue_file()
            removed = data.pop(user_id, None)
            if removed is None:
                return 0
            self._write_queue_file(data)
            entries = self._queue_entries(removed)
            for entry in entries:
                job = entry.get("job")
                if (entry.get("ephemeral") is True and isinstance(job, dict)
                        and isinstance(job.get("workspace_path"), str)
                        and isinstance(job.get("session_id"), str)):
                    sessions.append((job["workspace_path"], job["session_id"]))
            return len(entries) or 1

        try:
            return await run_durable_file_operation(
                self._queue_file_lock, clear,
                on_complete=lambda _: self._paused_jobs.discard(user_id),
            )
        finally:
            if defer_session_cleanup is not None:
                defer_session_cleanup.extend(sessions)
            else:
                await self._delete_ephemeral_sessions(sessions)

    async def restore_queues(self) -> None:
        """Rehydrate in-memory queues from disk and resume processing.

        Called once after the platform has started. For each user with
        persisted entries, refill the in-memory queue and spawn a drain
        task so the oldest entry runs first.
        """
        await self.restore_reply_deliveries()
        data = await run_durable_file_operation(
            self._queue_file_lock, self._read_queue_file,
        )
        if not data:
            return

        drained_users: list[str] = []
        for user_id, raw_entries in data.items():
            entries = self._queue_entries(raw_entries)
            if not entries:
                continue
            self._ensure_task_lock(user_id)
            message_queue = self._ensure_message_queue(user_id)
            cached_ids = {item[2] for item in message_queue._queue
                          if isinstance(item, tuple) and len(item) == 4}
            for entry in entries:
                if entry.get("id") in cached_ids or entry.get("id") == self._active_queue_entries.get(user_id):
                    continue
                message_queue.put_nowait((
                    entry.get("text", ""),
                    entry.get("chat_id", ""),
                    entry.get("id", ""),
                    # Malformed flags must not make ephemeral turns.
                    entry.get("ephemeral") is True,
                ))
            first_job = entries[0].get("job")
            if isinstance(first_job, dict) and first_job.get("state") == "paused":
                self._paused_jobs.add(user_id)
            drained_users.append(user_id)

        for user_id in drained_users:
            self._start_queue_drain(user_id)

    def _reply_deliveries_file_path(self) -> str:
        """Return the per-platform ledger for completed text replies."""
        return self._platform_state_file_path("reply_deliveries")

    def _read_reply_deliveries_file(self) -> dict:
        return self._read_platform_state_file(
            self._reply_deliveries_file_path(), "reply delivery ledger",
        )

    def _write_reply_deliveries_file(self, data: dict) -> None:
        self._write_platform_state_file(
            self._reply_deliveries_file_path(), data,
        )

    @staticmethod
    def _reply_delivery_records(value: object) -> list[dict]:
        """Normalize staged text payloads from durable user-editable state."""
        if not isinstance(value, list):
            return []
        records: list[dict] = []
        required = ("id", "user_id", "chat_id")
        for value_item in value:
            record = _record_with_required_string_fields(value_item, required)
            if record is None:
                continue
            messages = record.get("messages")
            if not isinstance(messages, list) or not all(
                isinstance(message, str) for message in messages
            ):
                continue
            records.append({
                "id": record["id"],
                "user_id": record["user_id"],
                "chat_id": record["chat_id"],
                "messages": list(messages),
                "awaiting": record.get("awaiting") is True,
            })
        return records

    async def _list_reply_delivery_records(self) -> list[dict]:
        def read() -> list[dict]:
            data = self._read_reply_deliveries_file()
            return self._reply_delivery_records(data.get("deliveries"))

        return await run_durable_file_operation(
            self._reply_delivery_file_lock, read,
        )

    def _reply_delivery_lock(self, user_id: str) -> asyncio.Lock:
        """Return the per-user lock for delivery/cancellation ordering."""
        return ensure_lock(self._reply_delivery_locks, user_id)

    def _recovery_delivery_lock(self, user_id: str) -> asyncio.Lock:
        return ensure_lock(self._recovery_delivery_locks, user_id)

    async def _get_reply_delivery_record(
        self, record_id: str,
    ) -> dict | None:
        """Load the live delivery record, if it has not been cancelled."""
        def read() -> dict | None:
            data = self._read_reply_deliveries_file()
            return next(
                (
                    record
                    for record in self._reply_delivery_records(
                        data.get("deliveries"),
                    )
                    if record["id"] == record_id
                ),
                None,
            )

        return await run_durable_file_operation(
            self._reply_delivery_file_lock, read,
        )

    async def restore_reply_deliveries(self) -> None:
        """Block later prompts until any prior completed reply is delivered."""
        records = await self._list_reply_delivery_records()
        users = {record["user_id"] for record in records}
        self._pending_reply_delivery_users.intersection_update(users)
        self._pending_reply_delivery_users.update(users)

    def _reply_delivery_payload(
        self, workspace_path: str, result: agent.AgentResult,
    ) -> tuple[list[str], bool]:
        """Extract the retry-safe text part of an agent result.

        Attachments deliberately remain on the normal best-effort path. A
        platform upload has no stable idempotency key, so retrying it after a
        lost acknowledgement could duplicate the file. Text has the same
        unavoidable at-least-once delivery boundary, but retaining it avoids
        rerunning the completed agent and its tools.
        """
        messages: list[str] = []
        awaiting = False
        for event in result.events:
            if event.kind != "text":
                continue
            text, _ = agent.extract_attachment_sources(event.content, workspace_path)
            text, event_awaiting = agent.extract_await(text)
            awaiting = awaiting or event_awaiting
            if text:
                messages.append(text)
        if result.usage and config.get_show_usage():
            footer = agent.format_usage(result.usage)
            if footer:
                messages.append(footer)
        return messages, awaiting

    async def _stage_reply_delivery(
        self,
        user_id: str,
        entry_id: str,
        chat_id: str,
        workspace_path: str,
        result: agent.AgentResult,
        *,
        allow_await: bool,
    ) -> dict:
        """Persist a final text reply before any non-idempotent send."""
        messages, awaiting = self._reply_delivery_payload(workspace_path, result)
        awaiting = awaiting and allow_await
        def stage() -> tuple[dict, bool]:
            data = self._read_reply_deliveries_file()
            records = self._reply_delivery_records(data.get("deliveries"))
            for record in records:
                if record["id"] == entry_id:
                    return record, False
            record = {
                "id": entry_id,
                "user_id": user_id,
                "chat_id": chat_id,
                "messages": messages,
                "awaiting": awaiting,
            }
            records.append(record)
            data["deliveries"] = records
            self._write_reply_deliveries_file(data)
            return record, True

        def staged(outcome: tuple[dict, bool]) -> None:
            if outcome[1]:
                self._pending_reply_delivery_users.add(user_id)
                self.start_detached_task_watcher()

        record, _ = await run_durable_file_operation(
            self._reply_delivery_file_lock, stage, on_complete=staged,
        )
        return record

    async def _complete_reply_input(self, record: dict) -> bool:
        """Consume a staged reply's original prompt without running it.

        The two ledgers are separate files, so a crash can leave both an
        inbound prompt and its completed reply on disk. Complete the prompt
        before delivery, and remove a restored in-memory copy too, so the
        reply ledger remains the sole recovery source.
        """
        try:
            await self._persist_complete(record["user_id"], record["id"])
        except Exception:
            logger.warning(
                "Could not complete input for staged reply %s",
                record["id"], exc_info=True,
            )
            return False
        message_queue = self._message_queues.get(record["user_id"])
        if message_queue is not None:
            self._select_queue_entry(
                message_queue,
                lambda entry: (
                    isinstance(entry, tuple)
                    and len(entry) == 4
                    and entry[2] == record["id"]
                ),
            )
        return True

    async def _remove_reply_delivery_record(self, record_id: str) -> None:
        def remove() -> str | None:
            data = self._read_reply_deliveries_file()
            records = self._reply_delivery_records(data.get("deliveries"))
            removed = next(
                (record for record in records if record["id"] == record_id),
                None,
            )
            if removed is None:
                return
            remaining = [record for record in records if record["id"] != record_id]
            if remaining:
                data["deliveries"] = remaining
            else:
                data.pop("deliveries", None)
            self._write_reply_deliveries_file(data)
            user_id = removed["user_id"]
            if not any(record["user_id"] == user_id for record in remaining):
                return user_id
            return None

        def removed(cleared_user: str | None) -> None:
            if cleared_user is not None:
                self._pending_reply_delivery_users.discard(cleared_user)

        await run_durable_file_operation(
            self._reply_delivery_file_lock, remove, on_complete=removed,
        )

    async def _clear_reply_deliveries(self, user_id: str) -> int:
        """Discard delayed replies the user explicitly cancelled.

        A delivery which was already accepted by the platform cannot be
        recalled, but this lock guarantees a reply which has not begun its
        outbound send cannot race past this explicit cancellation.
        """
        await self._cancel_owned_deliveries(user_id, self._reply_delivery_tasks)
        def clear() -> int:
            data = self._read_reply_deliveries_file()
            records = self._reply_delivery_records(data.get("deliveries"))
            remaining = [
                record for record in records if record["user_id"] != user_id
            ]
            removed = len(records) - len(remaining)
            if removed:
                if remaining:
                    data["deliveries"] = remaining
                else:
                    data.pop("deliveries", None)
                self._write_reply_deliveries_file(data)
            return removed

        async with self._reply_delivery_lock(user_id):
            return await run_durable_file_operation(
                self._reply_delivery_file_lock, clear,
                on_complete=lambda _: self._pending_reply_delivery_users.discard(user_id),
            )

    async def _run_owned_delivery(
        self,
        user_id: str,
        registry: dict[str, set[asyncio.Task[Any]]],
        coroutine: Coroutine[Any, Any, _DeliveryResult],
        cancelled_default: _DeliveryResult,
    ) -> _DeliveryResult:
        """Own an outbound task so /stop can cancel stalled delivery I/O."""
        if self._cancel_work_depths.get(user_id, 0):
            coroutine.close()
            return cancelled_default
        task = asyncio.create_task(coroutine)
        tasks = registry.setdefault(user_id, set())
        tasks.add(task)
        try:
            return await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return cancelled_default
        finally:
            tasks.discard(task)
            if not tasks:
                registry.pop(user_id, None)

    async def _deliver_staged_reply(
        self, record: dict, *, workspace_path: str | None = None,
        result: agent.AgentResult | None = None,
        awaiting_user_id: str | None = None,
    ) -> bool:
        """Own each delivery so explicit cancellation can interrupt its I/O."""
        return await self._run_owned_delivery(
            record["user_id"],
            self._reply_delivery_tasks,
            self._deliver_current_staged_reply(
                record, workspace_path=workspace_path, result=result, awaiting_user_id=awaiting_user_id,
            ),
            False,
        )

    async def _deliver_current_staged_reply(
        self, record: dict, *, workspace_path: str | None = None,
        result: agent.AgentResult | None = None,
        awaiting_user_id: str | None = None,
    ) -> bool:
        """Deliver a staged reply once, retaining it after a send failure.

        The foreground path supplies ``result`` so attachments retain their
        existing best-effort behavior. Restart retries send only the already
        staged text payload and never invoke an agent again.
        """
        record_id = record["id"]
        user_id = record["user_id"]
        if user_id in self._manually_paused:
            return False
        # Re-check under the lock before sending.
        async with self._recovery_delivery_lock(user_id), self._reply_delivery_lock(user_id):
            record = await self._get_reply_delivery_record(record_id)
            if record is None:
                return False
            if not self.authorized(record["user_id"], record["chat_id"]):
                logger.warning(
                    "Discarding undeliverable reply for unauthorized "
                    "user=%s chat=%s",
                    record["user_id"], record["chat_id"],
                )
                if not await self._complete_reply_input(record):
                    return False
                await self._remove_reply_delivery_record(record_id)
                return True

            try:
                if not await self._complete_reply_input(record):
                    return False
                if result is not None:
                    assert workspace_path is not None
                    await self._send_result(
                        record["chat_id"], workspace_path, result, user_id=awaiting_user_id,
                    )
                else:
                    for text in record["messages"]:
                        await self.send_text(
                            record["chat_id"], text, rich=True,
                        )
                    if record["awaiting"]:
                        self._arm_awaiting_answer(record["user_id"])
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Failed to deliver completed reply %s; retaining it for "
                    "retry", record_id, exc_info=True,
                )
                return False

            try:
                await self._remove_reply_delivery_record(record_id)
            except Exception:
                # Keep the ledger for at-least-once recovery.
                logger.warning(
                    "Delivered completed reply %s but could not clear its "
                    "ledger", record_id, exc_info=True,
                )
                return False
        self._start_queue_drain(user_id)
        return True

    async def _check_reply_deliveries(self) -> None:
        await self._poll_records_by_owner(
            await self._list_reply_delivery_records(),
            self._deliver_staged_reply,
            label="completed reply",
        )

    async def _poll_records_by_owner(
        self, records: list[dict], operation: Callable[[dict], Awaitable[object]],
        *, label: str,
    ) -> None:
        """Poll independent owners concurrently, preserving each owner's order.

        Fixed workers bound both live operations and task creation. A failed
        staged reply returns False, holding later replies for that same owner
        until recovery, while other owners can continue immediately. Manually
        paused owners keep their records durable until resume input arrives.

        This is one bounded parallel pass. Its next pass waits for the slowest
        owner; existing provider/platform operation deadlines bound that wait.
        The three recovery classes have independent polling cycles.
        """
        grouped: dict[str, list[dict]] = {}
        for record in records:
            if record["user_id"] in self._manually_paused:
                continue
            grouped.setdefault(record["user_id"], []).append(record)
        owners = iter(grouped.values())

        async def worker() -> None:
            for owner_records in owners:
                for record in owner_records:
                    try:
                        if await operation(record) is False:
                            break
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Could not poll %s %s", label, record["id"], exc_info=True,
                        )
                        break

        workers = [asyncio.create_task(worker()) for _ in range(
            min(_DURABLE_POLL_CONCURRENCY, len(grouped)),
        )]
        await _run_owned_poll_tasks(workers)

    def _detached_tasks_file_path(self) -> str:
        """Return this platform's durable detached-task ledger path."""
        return self._platform_state_file_path("detached_tasks")

    def _read_detached_tasks_file(self) -> dict:
        return self._read_platform_state_file(
            self._detached_tasks_file_path(), "detached task ledger",
        )

    def _write_detached_tasks_file(self, data: dict) -> None:
        self._write_platform_state_file(
            self._detached_tasks_file_path(), data,
        )

    @staticmethod
    def _detached_task_records(value: object) -> list[dict]:
        """Normalize durable records, ignoring stale/malformed entries."""
        if not isinstance(value, list):
            return []
        records: list[dict] = []
        required = (
            "id", "backend_name", "task_id", "workspace_path",
            "user_id", "chat_id",
        )
        for value_item in value:
            record = _record_with_required_string_fields(value_item, required)
            if record is None:
                continue
            record = dict(record)
            if not isinstance(record.get("session_id"), str):
                record["session_id"] = None
            for key in ("delivery_text", "last_reported_state"):
                if not isinstance(record.get(key), str):
                    record.pop(key, None)
            records.append(record)
        return records

    async def _list_detached_task_records(self) -> list[dict]:
        def read() -> list[dict]:
            data = self._read_detached_tasks_file()
            return self._detached_task_records(data.get("tasks"))

        return await run_durable_file_operation(
            self._detached_task_file_lock, read,
        )

    async def _get_detached_task_record(self, record_id: str) -> dict | None:
        """Re-read a callback's identity after acquiring its delivery lock."""
        def read() -> dict | None:
            data = self._read_detached_tasks_file()
            return next(
                (record for record in self._detached_task_records(data.get("tasks"))
                 if record["id"] == record_id),
                None,
            )

        return await run_durable_file_operation(
            self._detached_task_file_lock, read,
        )

    async def _register_detached_task(
        self,
        *,
        user_id: str,
        chat_id: str,
        workspace_path: str,
        session_id: str | None,
        backend_name: str,
        task_id: str,
        validate: bool,
        generation: int | None = None,
    ) -> bool:
        """Persist a task before any completion callback can be sent.

        Parser-discovered task ids are validated against the provider's task
        list first. That prevents a model/tool transcript from forging a
        ``backgrounded`` line that attaches Cozter to an unrelated session.
        """
        if generation is None:
            generation = self._cancel_generations.get(user_id, 0)
        if self._cancel_generations.get(user_id, 0) != generation:
            return False
        if validate:
            try:
                backend = backends_agent.get_backend(backend_name)
                status = None
                for delay in (0.0, 0.25, 0.75):
                    if delay:
                        await asyncio.sleep(delay)
                    status = await backend.get_detached_task_status(
                        workspace_path, task_id,
                    )
                    if status is not None and status.state != "unknown":
                        break
                if status is None or status.state == "unknown":
                    logger.warning(
                        "Ignoring unverified detached task %s from %s",
                        task_id, backend_name,
                    )
                    return False
            except Exception:
                logger.warning(
                    "Could not validate detached task %s from %s",
                    task_id, backend_name, exc_info=True,
                )
                return False

        def register() -> bool:
            if self._cancel_generations.get(user_id, 0) != generation:
                return False
            data = self._read_detached_tasks_file()
            records = self._detached_task_records(data.get("tasks"))
            if any(
                item["backend_name"] == backend_name
                and item["task_id"] == task_id
                and item["user_id"] == user_id
                and item["chat_id"] == chat_id
                for item in records
            ):
                return False
            records.append({
                "id": uuid.uuid4().hex,
                "backend_name": backend_name,
                "task_id": task_id,
                "workspace_path": workspace_path,
                "user_id": user_id,
                "chat_id": chat_id,
                "session_id": session_id,
            })
            data["tasks"] = records
            self._write_detached_tasks_file(data)
            return True

        def registered(created: bool) -> None:
            if created and self._cancel_generations.get(user_id, 0) == generation:
                self.start_detached_task_watcher()

        async with self._ensure_dispatch_admission_lock(user_id):
            if self._cancel_generations.get(user_id, 0) != generation:
                return False
            await run_durable_file_operation(
                self._detached_task_file_lock, register, on_complete=registered,
            )
        return self._cancel_generations.get(user_id, 0) == generation

    async def _update_detached_task_record(
        self, record_id: str, **changes: object,
    ) -> None:
        def update() -> None:
            data = self._read_detached_tasks_file()
            records = self._detached_task_records(data.get("tasks"))
            changed = False
            for record in records:
                if record["id"] != record_id:
                    continue
                record.update(changes)
                changed = True
                break
            if changed:
                data["tasks"] = records
                self._write_detached_tasks_file(data)

        await run_durable_file_operation(self._detached_task_file_lock, update)

    async def _remove_detached_task_record(self, record_id: str) -> None:
        def remove() -> None:
            data = self._read_detached_tasks_file()
            records = self._detached_task_records(data.get("tasks"))
            remaining = [record for record in records if record["id"] != record_id]
            if len(remaining) == len(records):
                return
            if remaining:
                data["tasks"] = remaining
            else:
                data.pop("tasks", None)
            self._write_detached_tasks_file(data)

        await run_durable_file_operation(self._detached_task_file_lock, remove)

    def start_detached_task_watcher(self) -> None:
        """Start the durable completion watcher once per platform."""
        if (
            self._detached_task_watcher is not None
            and not self._detached_task_watcher.done()
        ):
            return
        self._detached_task_watcher = create_background_task(
            self._detached_task_loop(),
            name=f"{self.platform_id}:detached-tasks",
            log=logger,
        )

    async def stop_detached_task_watcher(self) -> None:
        task = self._detached_task_watcher
        self._detached_task_watcher = None
        if task is not None and not task.done():
            task.cancel()
            await await_cancelled(task)

    async def _detached_task_loop(self) -> None:
        async def poll(check: Callable[[], Awaitable[None]], label: str) -> None:
            while True:
                try:
                    await check()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Durable %s poll failed", label)
                await asyncio.sleep(_DETACHED_TASK_POLL_INTERVAL_SEC)

        # Slow sends never block due jobs or peers.
        tasks = [asyncio.create_task(poll(check, label), name=f"{self.platform_id}:{label}")
                 for check, label in (
                     (self._check_job_retries, "job-retries"),
                     (self._check_reply_deliveries, "reply-deliveries"),
                     (self._check_detached_tasks, "detached-completions"),
                 )]
        await _run_owned_poll_tasks(tasks)

    async def _check_job_retries(self) -> None:
        """Wake due prerequisite recovery without occupying a foreground turn.

        Only the durable head can be claimed. Admission and queue locks keep
        a concurrent /stop or user update from resurrecting cancelled work.
        Waiting is persisted, so a daemon restart preserves the retry time.
        """
        if self._update_restart_pending:
            return
        data = await run_durable_file_operation(
            self._queue_file_lock, self._read_queue_file,
        )
        now = time.time()
        for user_id, raw_entries in data.items():
            if user_id in self._pending_reply_delivery_users:
                continue
            if user_id in self._manually_paused:
                continue
            entries = self._queue_entries(raw_entries)
            if not entries:
                continue
            entry_id = entries[0].get("id")
            if not isinstance(entry_id, str) or not entry_id or not self._job_retry_due(entries[0], now):
                continue
            generation = self._cancel_generations.get(user_id, 0)
            task_lock = self._ensure_task_lock(user_id)
            async with self._ensure_dispatch_admission_lock(user_id):
                def claim() -> bool:
                    if (self._update_restart_pending
                            or self._cancel_work_depths.get(user_id, 0)
                            or user_id in self._pending_reply_delivery_users
                            or self._cancel_generations.get(user_id, 0) != generation
                            or task_lock.locked()):
                        return False
                    current = self._read_queue_file()
                    rows = self._queue_entries(current.get(user_id))
                    if (not rows or rows[0].get("id") != entry_id
                            or not self._job_retry_due(rows[0], time.time())):
                        return False
                    job = rows[0]["job"]
                    job["state"] = "running"
                    job.pop("next_retry_at", None)
                    self._write_queue_file(current)
                    return True

                def claimed(ready: bool) -> None:
                    if ready and self._cancel_generations.get(user_id, 0) == generation:
                        self._paused_jobs.discard(user_id)

                ready = await run_durable_file_operation(
                    self._queue_file_lock, claim, on_complete=claimed,
                )
                if (ready and self._cancel_generations.get(user_id, 0) == generation
                        and not self._cancel_work_depths.get(user_id, 0)):
                    await self._retain_job_entry(user_id, entry_id)
            if (ready and self._cancel_generations.get(user_id, 0) == generation
                    and not self._update_restart_pending
                    and not self._cancel_work_depths.get(user_id, 0)):
                self._start_queue_drain(user_id)

    @staticmethod
    def _job_retry_due(entry: dict, now: float) -> bool:
        job = entry.get("job")
        if not isinstance(job, dict) or job.get("state") != "paused":
            return False
        retry_at = job.get("next_retry_at")
        if not isinstance(retry_at, (int, float)) or isinstance(retry_at, bool):
            return False
        try:
            return math.isfinite(retry_at) and 0 <= retry_at <= now
        except OverflowError:
            return False

    async def _check_detached_tasks(self) -> None:
        await self._poll_records_by_owner(
            await self._list_detached_task_records(), self._check_detached_task,
            label="detached task",
        )

    async def _check_detached_task(self, record: dict) -> None:
        """Poll/deliver one record. A final payload is persisted before I/O."""
        if not self.authorized(record["user_id"], record["chat_id"]):
            logger.warning(
                "Discarding detached task for unauthorized user=%s chat=%s",
                record["user_id"], record["chat_id"],
            )
            await self._remove_detached_task_record(record["id"])
            return

        delivery_text = record.get("delivery_text")
        if isinstance(delivery_text, str) and delivery_text:
            await self._deliver_detached_task(record, delivery_text)
            return

        try:
            backend = backends_agent.get_backend(record["backend_name"])
            status = await backend.get_detached_task_status(
                record["workspace_path"], record["task_id"],
            )
        except Exception:
            logger.warning(
                "Could not poll detached task %s", record["task_id"],
                exc_info=True,
            )
            return

        if status is None:
            await self._stage_detached_task_delivery(
                record,
                f"Background task {record['task_id']} is no longer available.",
            )
            return
        if status.state == "unknown":
            return
        if status.state == "working":
            if record.get("last_reported_state"):
                await self._update_detached_task_record(
                    record["id"], last_reported_state="",
                )
            return
        if status.state == "blocked":
            if record.get("last_reported_state") == "blocked":
                return
            try:
                output = await backend.get_detached_task_output(
                    record["workspace_path"], record["task_id"],
                )
            except Exception:
                output = ""
            reason = f" ({status.waiting_for})" if status.waiting_for else ""
            message = (
                f"Background task {record['task_id']} needs input{reason}.\n\n"
                "Use Claude Code's agent view or `claude attach` to answer it."
            )
            if output:
                message += f"\n\nRecent output:\n{output}"
            await self._report_blocked_detached_task(record, message)
            return
        if status.state not in _DETACHED_TERMINAL_STATES:
            logger.warning(
                "Detached task %s has unrecognized state %r",
                record["task_id"], status.state,
            )
            return
        try:
            output = await backend.get_detached_task_output(
                record["workspace_path"], record["task_id"],
            )
        except Exception:
            logger.warning(
                "Could not collect completed detached task %s",
                record["task_id"], exc_info=True,
            )
            return
        label = {
            "done": "completed",
            "failed": "failed",
            "stopped": "stopped",
        }[status.state]
        message = f"Background task {record['task_id']} {label}."
        if output:
            message += f"\n\n{output}"
        await self._stage_detached_task_delivery(record, message)

    async def _report_blocked_detached_task(self, record: dict, message: str) -> None:
        """Serialize a needs-input notification against explicit cancellation."""
        await self._run_detached_delivery(
            record["user_id"], self._report_live_blocked_detached_task(record, message),
        )

    def _detached_task_delivery_lock(self, user_id: str) -> asyncio.Lock:
        return ensure_lock(self._detached_delivery_locks, user_id)

    async def _run_detached_delivery(self, user_id: str, delivery: Coroutine[None, None, None]) -> None:
        """Own each outbound callback so cancellation can interrupt stalled I/O."""
        await self._run_owned_delivery(user_id, self._detached_delivery_tasks, delivery, None)

    async def _report_live_blocked_detached_task(self, record: dict, message: str) -> None:
        user_id = record["user_id"]
        async with self._recovery_delivery_lock(user_id), self._detached_task_delivery_lock(user_id):
            if user_id in self._pending_reply_delivery_users:
                return  # Keep the notification eligible after the owed reply.
            record = await self._get_detached_task_record(record["id"])
            if record is None or record.get("last_reported_state") == "blocked":
                return
            if not self.authorized(record["user_id"], record["chat_id"]):
                return
            try:
                await self.send_text(record["chat_id"], message, rich=True)
            except Exception:
                logger.warning(
                    "Failed to report blocked detached task %s",
                    record["task_id"], exc_info=True,
                )
                return
            await self._update_detached_task_record(
                record["id"], last_reported_state="blocked",
            )

    async def _stage_detached_task_delivery(
        self, record: dict, message: str,
    ) -> None:
        """Durably save a completion payload before platform delivery."""
        await self._update_detached_task_record(
            record["id"], delivery_text=message,
        )
        staged = dict(record)
        staged["delivery_text"] = message
        await self._deliver_detached_task(staged, message)

    async def _deliver_detached_task(self, record: dict, message: str) -> None:
        """Deliver an already-persisted completion, then remove its ledger row."""
        await self._run_detached_delivery(
            record["user_id"], self._deliver_current_detached_task(record, message),
        )

    async def _deliver_current_detached_task(self, record: dict, message: str) -> None:
        user_id = record["user_id"]
        if user_id in self._manually_paused:
            return
        async with self._recovery_delivery_lock(user_id), self._detached_task_delivery_lock(user_id):
            if user_id in self._pending_reply_delivery_users:
                return  # Its staged payload remains durable for the next poll.
            live = await self._get_detached_task_record(record["id"])
            if live is None:
                return
            await self._deliver_live_detached_task(live, message)

    async def _deliver_live_detached_task(self, record: dict, message: str) -> None:
        """Send a live callback while holding the user's delivery lock."""
        if not self.authorized(record["user_id"], record["chat_id"]):
            await self._remove_detached_task_record(record["id"])
            return
        result = agent.AgentResult()
        agent.append_text_result(result, message)
        try:
            await self._send_detached_result(
                record["chat_id"], record["workspace_path"], result,
                record["user_id"],
            )
        except Exception:
            logger.warning(
                "Failed to deliver detached task %s",
                record["task_id"], exc_info=True,
            )
            return
        await agent.log_detached_task_completion(
            record["workspace_path"], record.get("session_id"), message,
        )
        await self._remove_detached_task_record(record["id"])

    async def _register_result_detached_tasks(
        self,
        user_id: str,
        chat_id: str,
        workspace_path: str,
        result: agent.AgentResult,
        *,
        session_id: str | None,
    ) -> None:
        for task in result.detached_tasks:
            await self._register_detached_task(
                user_id=user_id,
                chat_id=chat_id,
                workspace_path=workspace_path,
                session_id=session_id,
                backend_name=task.backend_name,
                task_id=task.task_id,
                validate=True,
            )

    async def _launch_result_detached_tasks(
        self,
        user_id: str,
        chat_id: str,
        workspace_path: str,
        result: agent.AgentResult,
        *,
        model: str | None,
        summary_model: str | None,
        approval: str,
        backend_name: str,
        summary_backend_name: str,
    ) -> None:
        """Start agent-requested durable tasks and queue their callbacks."""
        requests = result.detached_task_requests
        if not requests:
            return
        if result.error:
            agent.append_text_result(
                result,
                "I did not start the requested background task because the "
                "foreground agent run failed.",
            )
            return
        backend = backends_agent.get_backend(backend_name)
        if not getattr(backend, "supports_detached_tasks", False):
            agent.append_text_result(
                result,
                f"{backend.name} does not support restart-safe background "
                "tasks on this Cozter installation.",
            )
            return

        for request in requests:
            generation = self._cancel_generations.get(user_id, 0)
            try:
                launch = await agent.launch_detached(
                    request.prompt,
                    workspace_path,
                    user_id,
                    model=model,
                    summary_model=summary_model,
                    approval=approval,
                    backend_name=backend_name,
                    summary_backend_name=summary_backend_name,
                )
            except Exception as exc:
                logger.exception("Could not start agent-requested background task")
                agent.append_text_result(
                    result, f"Could not start background task: {exc}",
                )
                continue
            try:
                tracked = await self._register_detached_task(
                    user_id=user_id,
                    chat_id=chat_id,
                    workspace_path=workspace_path,
                    session_id=launch.session_id,
                    backend_name=launch.backend_name,
                    task_id=launch.task_id,
                    validate=True,
                    generation=generation,
                )
                if self._cancel_generations.get(user_id, 0) != generation:
                    raise asyncio.CancelledError
            except asyncio.CancelledError:
                await self._cleanup_cancelled_detached_launch(user_id, workspace_path, launch)
                raise
            except Exception:
                logger.exception(
                    "Could not persist agent-requested detached task %s",
                    launch.task_id,
                )
                tracked = False
            if tracked:
                agent.append_text_result(
                    result,
                    f"Started background task {launch.task_id}. "
                    "I’ll post its final result here.",
                )
            else:
                agent.append_text_result(
                    result,
                    f"Started background task {launch.task_id}, but Cozter "
                    "could not verify it for completion delivery. Check it "
                    f"with `claude agents` or `claude logs {launch.task_id}`.",
                )

    async def _cancel_detached_tasks(self, user_id: str) -> int:
        """Cancel/dismiss every tracked detached task owned by one user."""
        await self._cancel_owned_deliveries(user_id, self._detached_delivery_tasks)
        async with self._detached_task_delivery_lock(user_id):
            return await self._cancel_detached_tasks_locked(user_id)

    async def _cancel_owned_deliveries(
        self, user_id: str, owned_tasks: dict[str, set[asyncio.Task]],
    ) -> None:
        tasks = tuple(owned_tasks.get(user_id, ()))
        for task in tasks:
            task.cancel()
        for task in tasks:
            await await_cancelled(task)

    async def _cancel_detached_tasks_locked(self, user_id: str) -> int:
        """Remove detached callbacks while excluding sends for this user."""
        cancelled = 0
        for record in await self._list_detached_task_records():
            if record["user_id"] != user_id:
                continue
            # A staged terminal payload: /cancel drops the delayed message.
            if isinstance(record.get("delivery_text"), str):
                await self._remove_detached_task_record(record["id"])
                cancelled += 1
                continue
            try:
                backend = backends_agent.get_backend(record["backend_name"])
                stopped = await backend.stop_detached_task(
                    record["workspace_path"], record["task_id"],
                )
            except Exception:
                logger.warning(
                    "Could not cancel detached task %s",
                    record["task_id"], exc_info=True,
                )
                stopped = False
            if stopped:
                await self._remove_detached_task_record(record["id"])
                cancelled += 1
        return cancelled

    async def start_scheduler(self) -> None:
        """Kick off the background scheduler task. Idempotent."""
        if self._scheduler_task and not self._scheduler_task.done():
            return
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())

    async def stop_scheduler(self) -> None:
        if self._scheduler_task and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            await await_cancelled(self._scheduler_task)
        self._scheduler_task = None

    async def _scheduler_loop(self) -> None:
        """Poll every 30s; fire schedules whose day+time match 'now'."""
        await asyncio.sleep(5)
        while True:
            try:
                await self._scheduler_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Scheduler tick failed")
            await asyncio.sleep(30)

    async def _scheduler_tick(self) -> None:
        """Admit due occurrences using the transactional schedule watermark.

        schedules.json remains the editable definition and status projection.
        Its last_fired write is retried independently and cannot block queued
        work or make a consumed occurrence due again.
        """
        now = datetime.now()
        watermarks = await run_durable_file_operation(
            self._queue_file_lock, lambda: self._queue_store().schedule_watermarks(),
        )
        to_fire: list[tuple[str, str, dict, datetime]] = []
        for user_id, workspace_path in workspace.iter_current_workspaces(self.platform_id):
            if not os.path.isdir(workspace_path):
                continue
            paused = user_id in self._manually_paused
            try:
                records = self._platform_schedules(workspace_path, user_id)
                for schedule in records:
                    schedule_id = schedule.get("id")
                    if not isinstance(schedule_id, str) or not schedule_id:
                        continue
                    slot = schedules.most_recent_slot(schedule, now)
                    if slot is None:
                        continue
                    occurrence = ScheduledOccurrence(workspace_path, user_id, schedule_id, slot.isoformat())
                    receipt = watermarks.get(occurrence.key())
                    parsed_last = schedules.parse_iso(schedule.get("last_fired"))
                    parsed_receipt = schedules.parse_iso(receipt)
                    if (
                        receipt is not None
                        and (parsed_last is None or parsed_receipt is None or parsed_last < parsed_receipt)
                    ):
                        await self._project_schedule_receipt(user_id, workspace_path, schedule_id, receipt)
                    if paused:
                        continue
                    baseline = max((value for value in (
                        schedules.parse_iso(schedule.get("last_fired")),
                        schedules.parse_iso(receipt), schedules.parse_iso(schedule.get("created")),
                    ) if value is not None), default=None)
                    if baseline is None or slot > baseline:
                        to_fire.append((user_id, workspace_path, schedule, slot))
            except Exception:
                logger.exception("Could not inspect schedules for user=%s workspace=%s", user_id, workspace_path)
        to_fire.sort(key=lambda item: str(item[2].get("created") or ""))
        for user_id, workspace_path, schedule, slot in to_fire:
            admission = None
            try:
                async with workspace.get_lock(workspace_path):
                    current = next((record for record in self._platform_schedules(workspace_path, user_id)
                                    if record.get("id") == schedule["id"]), None)
                    if current is None:
                        continue
                    slot = schedules.most_recent_slot(current, now)
                    if slot is None:
                        continue
                    baseline = max((value for value in (
                        schedules.parse_iso(current.get("last_fired")),
                        schedules.parse_iso(current.get("created")),
                    ) if value is not None), default=None)
                    if baseline is not None and slot <= baseline:
                        continue
                    admission = await self._admit_schedule(
                        user_id, current, workspace_path=workspace_path, schedule_slot=slot.isoformat(),
                    )
                if admission is not None:
                    await self._project_schedule_receipt(user_id, workspace_path, current["id"], slot.isoformat())
                    await self._announce_schedule(user_id, current, admission)
            except Exception:
                logger.exception("Could not admit schedule user=%s schedule=%s", user_id, schedule["id"])
            finally:
                if admission is not None:
                    self._wake_schedule(user_id, admission)

    def _claim_scheduled_slot(self, user_id: str, workspace_path: str, schedule_id: str, slot: str) -> None:
        """Project a committed receipt into the editable schedule document."""
        current = next((record for record in self._platform_schedules(workspace_path, user_id)
                        if record.get("id") == schedule_id), None)
        if current is None:
            return
        claimed_at = schedules.parse_iso(slot)
        if claimed_at is None:
            raise ValueError("Invalid scheduled admission slot")
        previous = schedules.parse_iso(current.get("last_fired"))
        if previous is None or previous < claimed_at:
            schedules.update_schedule_fired(workspace_path, user_id, schedule_id, slot)

    async def _project_schedule_receipt(self, user_id: str, workspace_path: str, schedule_id: str, slot: str) -> None:
        try:
            await run_durable_file_operation(
                workspace.get_lock(workspace_path),
                lambda: self._claim_scheduled_slot(user_id, workspace_path, schedule_id, slot),
            )
        except Exception:
            logger.exception("Could not project committed schedule receipt user=%s schedule=%s; will retry",
                             user_id, schedule_id)

    async def _admit_schedule(
        self, user_id: str, schedule: dict, *, workspace_path: str,
        schedule_slot: str,
    ) -> tuple[str, int, bool] | None:
        command = schedule.get("command", "")
        chat_id = schedule.get("chat_id", "")
        generation = self._cancel_generations.get(user_id, 0)
        if schedule.get("platform_id") != self.platform_id or not command or not chat_id:
            return None
        if not self.authorized(user_id, chat_id):
            logger.warning("Skipping schedule for unauthorized user=%s chat=%s", user_id, chat_id)
            return None
        if not isinstance(workspace_path, str) or not workspace_path.strip():
            raise ValueError("Schedules require their source workspace")
        occurrence = ScheduledOccurrence(workspace_path, user_id, schedule["id"], schedule_slot)
        try:
            result = await self._admit_queue_entry(
                user_id, command, chat_id, generation, ephemeral=True,
                workspace_path=workspace_path, occurrence=occurrence,
            )
        except QueueCapacityError:
            logger.info("Deferring scheduled task because its queue is full user=%s schedule=%s",
                        user_id, schedule.get("id"))
            return None
        if result is None:
            return None
        if result.entry is None:
            return None
        return result.entry["id"], generation, result.created

    def _wake_schedule(self, user_id: str, admission: tuple[str, int, bool]) -> None:
        if self._cancel_generations.get(user_id, 0) == admission[1]:
            self._start_queue_drain(user_id)

    async def _announce_schedule(
        self, user_id: str, schedule: dict, admission: tuple[str, int, bool],
    ) -> None:
        _entry_id, generation, created = admission
        if self._cancel_generations.get(user_id, 0) != generation:
            return

        if created:
            await self._run_status_operation(
                self.send_text(schedule["chat_id"], f"⏰ Queued scheduled task: {schedule['command']}"),
                action="announcing a queued scheduled task",
            )

    async def _require_workspace(self, context: BotContext) -> str | None:
        workspace_path = workspace.get_current(context.user_id, self.platform_id)
        if not workspace_path or not os.path.isdir(workspace_path):
            await context.reply_text(NO_WORKSPACE_TEXT)
            return None
        try:
            workspace.ensure_cozter_dir(workspace_path)
        except ValueError:
            await context.reply_text(
                "Workspace state is unsafe. Choose another workspace with /open."
            )
            return None
        return workspace_path

    async def _ai_chat(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        await self._dispatch_ai(context, context.text.strip())

    async def _ai_file(self, context: BotContext) -> None:
        workspace_path = await self._require_workspace(context)
        if workspace_path is None:
            return
        attachment = context.attachment
        assert attachment is not None

        relative_path = os.path.relpath(attachment.local_path, workspace_path)
        parts: list[str] = []
        if attachment.caption:
            parts.append(attachment.caption)
        parts.append(
            f"[{attachment.kind.capitalize()} attachment saved to: {relative_path}]"
        )

        extension = os.path.splitext(attachment.filename)[1].lower()
        if (
            extension in IMAGE_EXTENSIONS or attachment.kind in ("photo", "video")
        ) and extension not in _TEXT_EXTENSIONS:
            try:
                dimensions = await asyncio.to_thread(
                    probe_image_dimensions, attachment.local_path,
                )
                size = 0
                try:
                    size = os.path.getsize(attachment.local_path)
                except OSError:
                    size = 0
                if dimensions is not None:
                    width, height, image_format = dimensions
                    parts.append(
                        f"[Image: {attachment.filename} is a {width}x{height} {image_format}"
                        f" ({size:,} bytes) at {relative_path}."
                        " Vision-capable backends receive these pixels"
                        " natively: describe what is actually in the image."
                        " If your backend cannot see pixels, say what you"
                        " verified (dimensions, format, size) and ask the"
                        " user to describe the content.]"
                    )
                elif size:
                    parts.append(
                        f"[Image: {attachment.filename} ({size:,} bytes) at"
                        f" {relative_path}. Vision-capable backends receive its"
                        " pixels natively; otherwise say what you verified"
                        " and ask the user to describe the"
                        " content if needed.]"
                    )
            except OSError:
                pass
        if extension in _TEXT_EXTENSIONS:
            try:
                # Check size off-loop so huge files never block.
                content = await asyncio.to_thread(
                    _read_inline_text_attachment, attachment.local_path,
                )
                if len(content) <= _INLINE_SIZE_LIMIT:
                    parts.append(
                        f"[File contents of {attachment.filename}]\n"
                        f"{content}\n"
                        "[End of file]"
                    )
                else:
                    parts.append(
                        "[File too large to inline (over "
                        f"{_INLINE_SIZE_LIMIT:,} chars);"
                        f" read it from {relative_path}]"
                    )
            except OSError:
                pass

        await self._dispatch_ai(context, "\n".join(parts))

    def _cleanup_turn(self, user_id: str, lock: asyncio.Lock) -> None:
        self._active_queue_entries.pop(user_id, None)
        self._running_tasks.pop(user_id, None)
        self._inject_queues.pop(user_id, None)
        self._cancel_acknowledged.discard(user_id)
        self._clear_turn_progress(user_id)
        lock.release()

    async def _dispatch_ai(self, context: BotContext, text: str) -> None:
        user_id, chat_id = context.user_id, context.chat_id
        generation = self._cancel_generations.get(user_id, 0)
        if await self._resume_paused_job(user_id, chat_id, text, generation):
            await context.reply_text("Resuming the unfinished job with your guidance.")
            return
        lock = self._ensure_task_lock(user_id)
        queued = (lock.locked() or self._update_restart_pending
                  or user_id in self._pending_reply_delivery_users or self._holds_queue(user_id))
        try:
            result = await self._admit_queue_entry(user_id, text, chat_id, generation)
        except QueueCapacityError:
            await context.reply_text("Queue full. Wait or /stop first.")
            return
        if result is None or result.entry is None:
            return
        draining = False
        try:
            message_queue = self._ensure_message_queue(user_id)
            await self._resume_awaiting_answer(
                user_id, message_queue, result.entry["id"], reason="a new message arrived",
            )
            if self._cancel_generations.get(user_id, 0) != generation:
                return
            if queued or lock.locked() or self._update_restart_pending:
                await context.reply_text(f"Queued ({message_queue.qsize()}/{self.max_queue_size}).")
            else:
                draining = True
                consumer = self._start_queue_drain(user_id)
                if consumer is not None:
                    await asyncio.shield(consumer)
        finally:
            if not draining and self._cancel_generations.get(user_id, 0) == generation:
                self._start_queue_drain(user_id)

    @staticmethod
    def _compose_thinking_display(
        status_lines: list[str] | deque[str], latest_text: str,
        *, total_status_lines: int | None = None,
    ) -> str:
        """Build the live 'Thinking...' preview.

        Recent tool/file activity plus the latest streamed answer text
        (tail-truncated so the newest content is kept). Rendered into the
        editable status message during a turn. The final reply is sent
        independently, so a slow status cleanup cannot delay it.
        """
        parts = ["Thinking..."]
        if status_lines:
            total = len(status_lines) if total_status_lines is None else total_status_lines
            if total > 5:
                parts.append(
                    f"… [{total - 5} older update(s) omitted"
                    " — preview only]",
                )
            parts.append("\n".join(list(status_lines)[-5:]))
        text = latest_text.strip()
        if text:
            if len(text) > 600:
                marker = "… [preview] "
                text = marker + text[-(600 - len(marker)):]
            parts.append(text)
        return "\n\n".join(parts)

    async def _run_turn(
        self, user_id: str, chat_id: str, text: str,
        *, session_id: str | None = None,
        queue_entry_id: str | None = None,
        is_scheduled: bool = False,
    ) -> bool:
        """Keep one job current until its full scope is complete.

        Each execution allowance is a checkpoint boundary, not a queue
        completion. The original request, progress and pinned session remain
        durable before a restart can yield to anything else.
        """
        job = await self._load_job_checkpoint(user_id, queue_entry_id) if queue_entry_id else {}
        workspace_path = job.get("workspace_path")
        if not isinstance(workspace_path, str) or not workspace_path:
            workspace_path = await self._current_workspace_for_turn(user_id, chat_id)
        if workspace_path is None or not os.path.isdir(workspace_path):
            if queue_entry_id:
                job.update({"state": "paused", "request": text,
                            "instruction": "Restore the job's workspace and finish the original scope."})
                await self._save_job_checkpoint(user_id, queue_entry_id, job)
            self._paused_jobs.add(user_id)
            return False
        request = job.get("request")
        if not isinstance(request, str) or not request:
            request = text
        pinned_session = job.get("session_id")
        if not isinstance(pinned_session, str) or not pinned_session:
            pinned_session = session_id
        if job.get("state") == "paused":
            self._paused_jobs.add(user_id)
            return False

        while True:
            job.update({"workspace_path": workspace_path, "session_id": pinned_session,
                        "request": request, "state": "running"})
            if queue_entry_id and not await self._save_job_checkpoint(user_id, queue_entry_id, job):
                return False
            prompt = request
            checkpoint = job.get("checkpoint")
            instruction = job.get("instruction")
            if checkpoint or instruction:
                prompt += (
                    "\n\n[Resume the SAME unfinished job; later queued jobs remain held.]\n"
                    "Keep the original full scope above. Re-check saved artifacts and "
                    "working-tree changes before doing more work. Use prior worker "
                    "evidence to avoid repeating verified completed steps. Reports may "
                    "be partial or truncated; inspect their artifacts to verify them. "
                    "Complete every remaining obligation, including final verification "
                    "and requested commit/push. Return DONE only when the full original "
                    "request is complete; otherwise state the exact remainder.\n"
                    + (instruction if isinstance(instruction, str) else "")
                    + "\n[Saved progress checkpoint]:\n"
                    + json.dumps(checkpoint or {}, ensure_ascii=False)
                )
            previous = self._job_output(job.get("output"))

            async def session_ready(selected_session: str) -> None:
                nonlocal pinned_session
                pinned_session = selected_session
                job["session_id"] = selected_session
                if queue_entry_id and not await self._save_job_checkpoint(user_id, queue_entry_id, job):
                    raise asyncio.CancelledError

            with agent.turn_budget(fresh=True):
                result = await self._run_turn_with_budget(
                    user_id, chat_id, prompt, session_id=pinned_session,
                    queue_entry_id=queue_entry_id,
                    workspace_path=workspace_path, previous_result=previous,
                    on_session=session_ready,
                    original_request=request,
                    is_scheduled=is_scheduled,
                )
            if result is None:
                self._paused_jobs.discard(user_id)
                return True

            checkpoint = result.continuation_checkpoint or {}
            if not isinstance(checkpoint, dict):
                checkpoint = {}
            additions = checkpoint.get("accepted_additions", [])
            if checkpoint.get("accepted_additions_truncated"):
                checkpoint_session = result.session_id or pinned_session
                data = (await asyncio.to_thread(session.load_session, workspace_path, checkpoint_session)
                        if checkpoint_session else None)
                messages = data.get("messages", []) if isinstance(data, dict) else []
                full_request = next((message.get("content") for message in reversed(messages)
                                     if isinstance(message, dict) and message.get("role") == "user"
                                     and isinstance(message.get("content"), str)), "")
                if full_request.startswith(prompt):
                    request += full_request[len(prompt):]
                else:
                    # Refuse completion when dropped additions cannot be recovered.
                    result.continuation_reason = None
                    result.continue_instruction = ""
                    result.completion_verified = False
                    result.error = "Cannot recover the full accepted job updates from its saved session."
            elif isinstance(additions, list):
                for addition in additions:
                    if isinstance(addition, str) and addition:
                        request += "\n\n[Added while working]:\n" + addition
            pinned_session = result.session_id or pinned_session
            resumable = bool(result.continuation_reason or (
                result.continue_instruction and not result.error
            ) or (not result.error and result.completion_verified is not False
                  and result.text.lstrip().upper().startswith("PARTIAL")))
            prerequisite_retry = result.continuation_reason == "prerequisite"
            stalled_pause = False
            continuation_limit_pause = False
            stall_count = 0
            continuation_count = 0
            if resumable and not prerequisite_retry:
                stall_signature = json_digest({
                    "reason": result.continuation_reason,
                    "error": result.error or "",
                    "continue_instruction": result.continue_instruction,
                    "text": result.text,
                    "pending": checkpoint.get("pending", []),
                    "reports": checkpoint.get("reports", []),
                    "completed_work": sorted(result.completed_work),
                    "tool_events": [
                        [event.kind, event.content]
                        for event in result.events
                        if event.kind in ("tool", "file")
                    ],
                })
                previous_stalls = job.get("stall_count", 0)
                if (not isinstance(previous_stalls, int)
                        or isinstance(previous_stalls, bool) or previous_stalls < 0):
                    previous_stalls = 0
                stall_count = (
                    previous_stalls + 1
                    if job.get("stall_signature") == stall_signature
                    else 0
                )
                job["stall_signature"] = stall_signature
                job["stall_count"] = stall_count
                previous_continuations = job.get("continuation_count", 0)
                if (not isinstance(previous_continuations, int)
                        or isinstance(previous_continuations, bool) or previous_continuations < 0):
                    previous_continuations = 0
                continuation_count = previous_continuations + 1
                job["continuation_count"] = continuation_count
                if stall_count >= _OUTER_REPEAT_STALL_LIMIT:
                    stalled_pause = True
                    resumable = False
                elif continuation_count >= _OUTER_CONTINUATION_LIMIT:
                    continuation_limit_pause = True
                    resumable = False
            else:
                for key in ("stall_signature", "stall_count", "continuation_count"):
                    job.pop(key, None)
            job.update({
                "request": request, "session_id": pinned_session,
                "instruction": result.continue_instruction or (
                    "Finish the remaining original scope and verify completion.\n"
                    + (result.text or result.error or "No completed answer was produced.")
                ),
                "checkpoint": self._merge_job_checkpoint(job.get("checkpoint"), checkpoint, result),
                "attempts": (job.get("attempts", 0) if isinstance(job.get("attempts", 0), int)
                             and not isinstance(job.get("attempts", 0), bool) else 0) + 1,
                "state": "running" if resumable else "paused",
                "output": self._job_output_record(result, workspace_path),
            })
            if prerequisite_retry:
                previous_retries = job.get("retry_count", 0)
                if (not isinstance(previous_retries, int) or isinstance(previous_retries, bool)
                        or previous_retries < 0):
                    previous_retries = 0
                retries = min(previous_retries + 1, 1_000_000)
                delay = min(30 * 2 ** min(retries - 1, 4), 300)
                job.update({
                    "state": "paused", "next_retry_at": time.time() + delay,
                    "retry_count": retries,
                    "retry_reason": result.blocked_reason or result.continue_instruction,
                })
            if queue_entry_id and not await self._save_job_checkpoint(user_id, queue_entry_id, job):
                return False
            if prerequisite_retry:
                self._paused_jobs.add(user_id)
                self.start_detached_task_watcher()
                await self._run_status_operation(
                    self.send_status(
                        chat_id, "Completed work is saved. Retrying prerequisite recovery "
                        f"automatically in {delay} seconds; the current job keeps its place.",
                    ),
                    action="announcing automatic prerequisite recovery",
                )
                return False
            if not resumable:
                self._paused_jobs.add(user_id)
                if stalled_pause:
                    explanation = (
                        f"Paused after {stall_count + 1} continuation attempts without new progress.\n\n"
                        "Latest draft:\n"
                    )
                elif continuation_limit_pause:
                    explanation = (
                        f"Paused after {continuation_count} continuation attempts without completing.\n\n"
                        "Latest draft:\n"
                    )
                elif result.completion_verified is False:
                    explanation = "Completion could not be verified.\n\nLatest draft:\n"
                else:
                    explanation = ""
                paused_text, _ = agent.extract_await(result.text or result.error or
                                                     "No completed answer was produced.")
                await self._send_text_best_effort(
                    chat_id,
                    explanation + paused_text
                    + "\n\nThe current job is still unfinished. Later jobs are held. "
                    "Reply with guidance to resume it, or use /stop to cancel.",
                )
                return False
            if self._update_restart_pending or self._update_handoff_pending:
                return False  # leave on disk for updater restart
            if not job.get("continued_status_sent"):
                job["continued_status_sent"] = True
                if queue_entry_id and not await self._save_job_checkpoint(user_id, queue_entry_id, job):
                    return False
                await self._run_status_operation(
                    self.send_status(chat_id, "Saved progress; continuing the current "
                                     "job before starting any later queued job."),
                    action="announcing continued work",
                )
            await asyncio.sleep(0)

    @staticmethod
    def _merge_job_checkpoint(previous: object, current: dict, result: agent.AgentResult) -> dict:
        """Retain worker evidence across attempts without nesting resume prompts."""
        checkpoint = {key: value for key, value in current.items()
                      if key not in {"request", "accepted_additions", "reports"}}
        if not current:
            checkpoint["pending"] = [result.continue_instruction] if result.continue_instruction else []
            checkpoint["latest_draft"] = result.text[:12_000]
        reports = []
        seen = set()
        for source in (previous, current):
            rows = source.get("reports", []) if isinstance(source, dict) else []
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                instruction, report = row.get("instruction"), row.get("report")
                if not isinstance(instruction, str) or not isinstance(report, str):
                    continue
                key = (instruction, report)
                if key not in seen:
                    seen.add(key)
                    reports.append({"instruction": instruction, "report": report})
        truncated = bool(checkpoint.get("truncated") or (
            isinstance(previous, dict) and previous.get("truncated")
        ))
        if len(reports) > 128:
            reports = reports[:64] + reports[-64:]
            truncated = True
        available = max(0, agent.CONTINUATION_CHECKPOINT_CHARS
                        - len(json.dumps(checkpoint, ensure_ascii=False)) - 8192)
        quota = available // max(1, len(reports))
        for row in reports:
            instruction_limit = min(2000, quota // 3)
            report_limit = max(0, quota - instruction_limit)
            for key, limit in (("instruction", instruction_limit), ("report", report_limit)):
                value = row[key]
                if len(value) > limit:
                    marker = "… [saved evidence excerpt truncated; verify its artifacts]"
                    row[key] = value[:max(0, limit - len(marker))] + marker[:limit]
                    truncated = True
        checkpoint.update({"reports": reports, "truncated": truncated})
        return checkpoint

    @staticmethod
    def _job_output_record(result: agent.AgentResult, workspace_path: str) -> dict:
        """Keep cumulative artifacts/usage without replaying old partial replies."""
        retained = agent.AgentResult()
        agent.carry_forward_turn_output(result, retained, workspace_path)
        return {
            "attachments": list(dict.fromkeys(event.content for event in retained.events
                                               if event.kind == "attachment")),
            "usage": result.usage,
            "detached_tasks": [{"backend_name": task.backend_name, "task_id": task.task_id}
                               for task in result.detached_tasks],
            "detached_task_requests": [request.prompt for request in result.detached_task_requests],
        }

    @staticmethod
    def _job_output(payload: object) -> agent.AgentResult | None:
        if not isinstance(payload, dict):
            return None
        result = agent.AgentResult()
        attachments = payload.get("attachments")
        if isinstance(attachments, list):
            result.events = [agent.ChatEvent(kind="attachment", content=path)
                             for path in attachments if isinstance(path, str)]
        usage = payload.get("usage")
        result.usage = usage if isinstance(usage, dict) else None
        tasks = payload.get("detached_tasks")
        if isinstance(tasks, list):
            result.detached_tasks = [DetachedTaskRef(task["backend_name"], task["task_id"])
                                     for task in tasks if isinstance(task, dict)
                                     and isinstance(task.get("backend_name"), str)
                                     and isinstance(task.get("task_id"), str)]
        requests = payload.get("detached_task_requests")
        if isinstance(requests, list):
            result.detached_task_requests = [DetachedTaskRequest(prompt)
                                            for prompt in requests if isinstance(prompt, str)]
        return result

    @staticmethod
    def _job_result_is_incomplete(result: agent.AgentResult) -> bool:
        text = result.text or "\n\n".join(event.content for event in result.events
                                           if event.kind == "text")
        _, awaiting = agent.extract_await(text)
        return bool(result.continuation_reason or result.continue_instruction
                    or result.error or awaiting or result.completion_verified is False
                    or (not text.strip()
                        and not any(event.kind == "attachment" for event in result.events)
                        and not result.detached_tasks)
                    or text.lstrip().upper().startswith("PARTIAL"))

    async def _run_turn_with_budget(
        self, user_id: str, chat_id: str, text: str,
        *, session_id: str | None = None,
        queue_entry_id: str | None = None,
        workspace_path: str | None = None,
        previous_result: agent.AgentResult | None = None,
        on_session: Callable[[str], Awaitable[None]] | None = None,
        original_request: str | None = None,
        is_scheduled: bool = False,
    ) -> agent.AgentResult | None:
        """Send a "Thinking..." status, run the agent, then post the reply.

        ``session_id`` pins the run to a specific session, including resumed
        interactive jobs. ``is_scheduled`` independently identifies unattended
        work routed by ``_run_ephemeral_turn``. When None, ``agent.run`` routes the prompt
        to the best-matching session via ``router.select_or_create_session``.

        ``_running_tasks`` is already populated by the caller
        (``_dispatch_ai`` or ``_drain_message_queue``) right after
        lock.acquire(), so /stop can cancel this turn during any of
        its await points.
        """
        resolved_workspace = workspace_path or await self._current_workspace_for_turn(user_id, chat_id)
        if resolved_workspace is None:
            return
        backend_name, model, summary_model, permission, summary_backend = (
            workspace.get_run_config(resolved_workspace)
        )
        # Start attribution before the first yield so a stuck wait can
        # name backend/model/elapsed even without a first progress event.
        self._begin_turn_progress(user_id, backend=backend_name, model=model)

        inject_queue = _InjectQueue(maxsize=self.max_queue_size)
        self._inject_queues[user_id] = inject_queue

        recovering_status = (
            _RecoverableTurnStatus(self, user_id, chat_id)
            if self.supports_transient_status and self.status_recovery_interval_sec is not None
            else None
        )
        thinking_result = None
        if self.supports_transient_status and recovering_status is None:
            status_started = time.monotonic()
            thinking_result = await self._run_status_operation(
                self.send_text(chat_id, "Thinking..."),
                action="posting the Thinking status",
            )
            performance_logger.info(
                "stage=thinking_status platform=%s outcome=%s elapsed_ms=%.3f",
                self.platform_id,
                "posted" if isinstance(thinking_result, MessageHandle) else "no_handle",
                (time.monotonic() - status_started) * 1_000,
            )
        thinking_handle = (
            thinking_result
            if isinstance(thinking_result, MessageHandle) else None
        )

        status_lines: deque[str] = deque(maxlen=5)
        total_status_lines = 0
        latest_text = ""
        last_edit = (
            asyncio.get_running_loop().time()
            if self.status_update_interval_sec > 0 else 0.0
        )
        status_updates = 0
        pending_status: str | None = None
        status_edit_task: asyncio.Task[object] | None = None

        async def flush_status_edits() -> None:
            """Rate-limit one worker, keeping the latest pending preview."""
            nonlocal pending_status, last_edit, status_updates
            while pending_status is not None:
                if (
                    self.status_update_limit is not None
                    and status_updates >= self.status_update_limit
                ):
                    pending_status = None
                    return
                loop = asyncio.get_running_loop()
                next_edit = last_edit + max(
                    _STATUS_EDIT_INTERVAL_SEC, self.status_update_interval_sec,
                )
                delay = next_edit - loop.time()
                while delay > 0:
                    # Windows timers can wake one clock tick early. Recheck
                    # the deadline without spinning on sub-tick sleeps.
                    await asyncio.sleep(max(
                        delay, 2 * time.get_clock_info("monotonic").resolution,
                    ))
                    delay = next_edit - loop.time()
                # Select after sleeping so superseded previews are discarded.
                display = pending_status
                pending_status = None
                # Count attempts before I/O: ambiguous failures/timeouts must
                # not cause us to exceed a platform's per-message edit cap.
                status_updates += 1
                operation = (
                    self.edit_text(thinking_handle, display)
                    if thinking_handle is not None
                    else self.send_status(chat_id, display)
                )
                await self._run_status_operation(
                    operation, action="updating the progress status",
                )
                # Start the next interval after the op settles so edits
                # cannot bunch behind a delayed dispatch.
                last_edit = loop.time()

        async def on_event(event: agent.ChatEvent) -> None:
            nonlocal latest_text, total_status_lines
            nonlocal pending_status, status_edit_task
            self._record_turn_event_progress(user_id, event)
            if recovering_status is not None:
                recovering_status.on_event(event)
                return
            if not self.supports_transient_status:
                return
            if (
                (thinking_handle is None and not self.status_fallback_messages)
                or (
                    self.status_update_limit is not None
                    and status_updates >= self.status_update_limit
                )
            ):
                return
            if event.kind == "text":
                if event.content.strip():
                    latest_text = event.content
            elif event.kind in ("tool", "file"):
                status_lines.append(_format_status_event_line(event))
                total_status_lines += 1
            else:
                return
            if thinking_handle is None:
                # No editable status: progress as fresh messages; skip answer text.
                if event.kind == "text":
                    return
                pending_status = status_lines[-1]
            else:
                pending_status = self._compose_thinking_display(
                    status_lines, latest_text,
                    total_status_lines=total_status_lines,
                )
            if status_edit_task is None or status_edit_task.done():
                status_edit_task = create_background_task(
                    flush_status_edits(),
                    name=f"{self.platform_id}:status-edit:{user_id}",
                    log=logger,
                )

        try:
            if recovering_status is not None:
                await recovering_status.start()
            result = await agent.run(
                text, resolved_workspace, user_id=user_id,
                model=model, summary_model=summary_model,
                approval=permission,
                on_event=on_event, inject_queue=inject_queue,
                backend_name=backend_name,
                summary_backend_name=summary_backend,
                session_id=session_id,
                on_session=on_session,
                execution_id=queue_entry_id,
                original_request=original_request,
                is_scheduled=is_scheduled,
                on_process=lambda process, user_id=user_id: self._note_turn_process(
                    user_id, getattr(process, "pid", None),
                ),
            )
            if previous_result is not None:
                agent.carry_forward_turn_output(previous_result, result, resolved_workspace)
                seen_attachments: set[str] = set()
                events = []
                for event in result.events:
                    if event.kind == "attachment":
                        if event.content in seen_attachments:
                            continue
                        seen_attachments.add(event.content)
                    events.append(event)
                result.events = events
            if self._job_result_is_incomplete(result):
                return result  # checkpoint first; never enter the final reply ledger

            if not is_scheduled:
                try:
                    await self._launch_result_detached_tasks(
                        user_id,
                        chat_id,
                        resolved_workspace,
                        result,
                        model=model,
                        summary_model=summary_model,
                        approval=permission,
                        backend_name=backend_name,
                        summary_backend_name=summary_backend,
                    )
                except Exception:
                    # The foreground reply is still owed on handoff failure.
                    logger.exception("Could not launch detached task request")
                    agent.append_text_result(
                        result, "Could not start the requested background task.",
                    )
            # Register background ids before sending the reply.
            try:
                await self._register_result_detached_tasks(
                    user_id,
                    chat_id,
                    resolved_workspace,
                    result,
                    session_id=(
                        None if is_scheduled else result.session_id
                    ),
                )
            except Exception:
                # Ledger failures must never hide the owed foreground answer.
                logger.exception("Could not register detached task callback")
        finally:
            # Idempotent window close before I/O can yield.
            inject_queue.close()
            # Attribution record ends with the agent phase; delivery/post-turn
            # work no longer counts as a command-output wait.
            self._clear_turn_progress(user_id)
            if recovering_status is not None:
                await recovering_status.close()
            if status_edit_task is not None and not status_edit_task.done():
                status_edit_task.cancel()
            if thinking_handle is not None:
                # Stale-status cleanup must not hold the answer hostage.
                create_background_task(
                    self._run_status_operation(
                        self.delete_message(thinking_handle),
                        action="deleting the Thinking status",
                    ),
                    name=f"{self.platform_id}:status-delete:{user_id}",
                    log=logger,
                )

        if queue_entry_id is None:
            await self._send_result(
                chat_id, resolved_workspace, result,
                user_id=user_id if not is_scheduled else None,
            )
            return

        # Preserve the reply: a failed send must not rerun the agent.
        record = await self._stage_reply_delivery(
            user_id, queue_entry_id, chat_id, resolved_workspace, result,
            allow_await=not is_scheduled,
        )
        await self._deliver_staged_reply(
            record,
            workspace_path=resolved_workspace,
            result=result,
            awaiting_user_id=user_id if not is_scheduled else None,
        )

    async def _run_ephemeral_turn(
        self, user_id: str, chat_id: str, text: str,
        *, queue_entry_id: str | None = None,
    ) -> bool:
        """Keep a scheduled session until its job completes or is cancelled."""
        job = await self._load_job_checkpoint(user_id, queue_entry_id) if queue_entry_id else {}
        workspace_path = job.get("workspace_path")
        if not isinstance(workspace_path, str) or not workspace_path:
            # A durable entry without a workspace has no trustworthy origin. Pause
            # rather than assigning the user's current workspace after restart.
            workspace_path = (await self._current_workspace_for_turn(user_id, chat_id)
                  if queue_entry_id is None else None)
        if workspace_path is None or not os.path.isdir(workspace_path):
            if queue_entry_id:
                job.update({"state": "paused", "request": text,
                            "instruction": "Restore the scheduled job's workspace and finish its original scope."})
                await self._save_job_checkpoint(user_id, queue_entry_id, job)
            self._paused_jobs.add(user_id)
            return False

        # Distinctive name: avoids the auto-title race.
        stripped = text.strip()
        label = clip_status_value(
            stripped.splitlines()[0] if stripped else "scheduled", 40,
        )
        session_id = job.get("session_id")
        if session_id is not None and (
            not isinstance(session_id, str) or await asyncio.to_thread(session.load_session, workspace_path, session_id) is None
        ):
            raise RuntimeError("Saved scheduled-job session is missing or unreadable. Restore it to resume")
        completed = False

        def created(session_data: dict) -> None:
            nonlocal session_id
            session_id = session_data["id"]

        try:
            if session_id is None:
                await run_durable_file_operation(
                    workspace.get_lock(workspace_path),
                    lambda: session.create_session(workspace_path, name=f"⏰ {label}"),
                    on_complete=created,
                )
            if queue_entry_id:
                job.update({"workspace_path": workspace_path, "session_id": session_id})
                if not await self._save_job_checkpoint(user_id, queue_entry_id, job):
                    return False
            await self._run_status_operation(
                self.send_text(chat_id, f"⏰ Starting scheduled task: {text}"),
                action="announcing a starting scheduled task",
            )
            outcome = await self._run_turn(
                user_id, chat_id, text, session_id=session_id,
                queue_entry_id=queue_entry_id,
                is_scheduled=True,
            )
            completed = outcome is not False
            return completed
        finally:
            # The durable queue owns a pinned session, including during /pause.
            if session_id is not None and not (queue_entry_id and completed):
                try:
                    pending = await self._load_job_checkpoint(user_id, queue_entry_id) if queue_entry_id else {}
                    if pending.get("session_id") != session_id:
                        await self._delete_ephemeral_session(workspace_path, session_id)
                except Exception:
                    logger.warning("Failed to delete ephemeral session %s", session_id, exc_info=True)

    async def _current_workspace_for_turn(
        self, user_id: str, chat_id: str,
    ) -> str | None:
        workspace_path = workspace.get_current(user_id, self.platform_id)
        if not workspace_path or not os.path.isdir(workspace_path):
            await self.send_text(
                chat_id,
                "Workspace not available (deleted?). Use /new or /open.",
            )
            return None
        return workspace_path

    async def _await_attachment_tail(self, chat_id: str) -> None:
        """Give earlier pictures a short head start without stranding text.

        The upload chain retains its own ordering and cancellation owner.
        Timing out or cancelling this wait must never cancel that chain.
        """
        tail = self._attachment_tails.get(chat_id)
        if tail is None or tail.done():
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        settled, _ = await asyncio.wait({tail}, timeout=_ATTACHMENT_TAIL_WAIT_SEC)
        # asyncio.wait does not propagate an older upload's exception or
        # cancel it when this foreground wait is cancelled or times out.
        performance_logger.info(
            "stage=attachment_tail_wait outcome=%s elapsed_seconds=%.3f",
            "settled" if settled else "timeout", loop.time() - started,
        )

    def _track_attachment_upload(
        self, owner: str, chat_id: str, paths: list[str],
    ) -> asyncio.Task[None]:
        """Own a bounded upload pool, preserving per-chat batch order."""
        tail = self._attachment_tails.get(chat_id)
        if tail is not None and tail.done():
            tail = None

        async def _send_one(abs_path: str) -> None:
            try:
                await self.send_file(chat_id, abs_path)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to send attachment %s: %s", abs_path, exc,
                )
                await self._send_text_best_effort(
                    chat_id,
                    f"Failed to attach {os.path.basename(abs_path)}: {exc}",
                )

        async def _run() -> None:
            if tail is not None and not tail.done():
                try:
                    await asyncio.shield(tail)
                except asyncio.CancelledError:
                    # Cancelling this owner must stop its batch. Cancellation
                    # of an earlier owner's tail merely releases the chain.
                    current = asyncio.current_task()
                    if current is not None and current.cancelling():
                        raise
                except Exception:
                    pass
            remaining = iter(paths)

            async def worker() -> None:
                for path in remaining:
                    await _send_one(path)

            workers = [asyncio.create_task(
                worker(), name=f"{self.platform_id}:upload-file:{index}",
            ) for index in range(min(_ATTACHMENT_UPLOAD_CONCURRENCY, len(paths)))]
            try:
                await asyncio.gather(*workers)
            finally:
                for worker_task in workers:
                    if not worker_task.done():
                        worker_task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)

        task: asyncio.Task[None] = create_background_task(
            _run(),
            name=f"{self.platform_id}:upload:{owner}",
            log=logger,
        )
        owned = self._attachment_tasks.setdefault(owner, set())
        owned.add(task)
        self._attachment_tails[chat_id] = task

        def _done(done: asyncio.Task[None]) -> None:
            owned.discard(done)
            if not owned:
                self._attachment_tasks.pop(owner, None)
            if self._attachment_tails.get(chat_id) is done:
                self._attachment_tails.pop(chat_id, None)

        task.add_done_callback(_done)
        return task

    async def _cancel_attachment_uploads(self, owner: str) -> int:
        """Cancel background uploads owned by *owner*; return count."""
        owned = self._attachment_tasks.get(owner)
        if not owned:
            return 0
        tasks = [task for task in owned if not task.done()]
        for task in tasks:
            task.cancel()
        interrupted = await wait_all_settled(tasks)
        for task in tasks:
            if not task.cancelled():
                with suppress(Exception):
                    task.exception()
        if interrupted is not None:
            raise interrupted
        return len(tasks)

    async def _send_detached_result(
        self, chat_id: str, workspace_path: str, result: agent.AgentResult, user_id: str,
    ) -> None:
        """Send a detached callback without arming the [[await]] pause.

        Uploads stay owned by *user_id* so /cancel still finds them; only
        the queue-pause side effect is suppressed, since a provider's
        textual ``[[await]]`` marker must not park the normal queue.
        A prior interactive question keeps its existing pause.
        """
        await self._send_result(chat_id, workspace_path, result, user_id=user_id, allow_await=False)

    async def _send_result(
        self, chat_id: str, workspace_path: str, result: agent.AgentResult,
        *, user_id: str | None = None,
        allow_await: bool = True,
    ) -> None:
        """Send the agent's reply (text + attachments) and honor [[await]].

        ``user_id`` has two jobs: it opts the user's queue into the await
        pause, and it owns the background picture uploads so /cancel can
        find them. Detached callbacks pass the user id with awaiting
        disabled with ``allow_await=False`` (their textual ``[[await]]``
        marker must not pause the normal queue); ephemeral schedule turns
        omit ``user_id`` because their session is deleted right after, so
        ownership falls back to the chat.

        Latency shape: texts (and the usage footer) send synchronously
        first, then pictures upload in a per-chat background chain. The
        turn returns as soon as texts are out, so the per-user lock
        releases and the next queued turn's agent work overlaps the
        uploads. The next reply's texts give the earlier tail at most five
        seconds to finish; attachment batches retain their own order.
        Attachments stay best-effort: a crash mid-upload loses only the
        pictures, never the staged text payload.
        """
        await self._await_attachment_tail(chat_id)
        awaiting = False
        sent_sources: set[str] = set()
        pending_uploads: list[str] = []

        def collect_attachment(path: str) -> None:
            source_path = agent.attachment_source_path(path, workspace_path)
            if source_path is None:
                logger.warning(
                    "Refusing to send missing or unsafe attachment: %s", path,
                )
                return
            if source_path in sent_sources:
                return
            abs_path = agent.prepare_attachment_path(path, workspace_path)
            if abs_path is None:
                logger.warning(
                    "Failed to prepare attachment for sending: %s", path,
                )
                return
            sent_sources.add(source_path)
            pending_uploads.append(abs_path)

        for event in result.events:
            if event.kind == "attachment":
                # Explicit generated images can require a large atomic copy.
                # Keep that I/O off-loop and owned until it physically settles,
                # so cancellation cannot acknowledge while a copy still writes.
                await run_owned_worker(collect_attachment, event.content)
                continue
            if event.kind != "text":
                continue
            text, attach_paths = agent.extract_attachment_sources(
                event.content, workspace_path,
            )
            text, event_awaiting = agent.extract_await(text)
            if event_awaiting:
                awaiting = True
            if text:
                await self.send_text(chat_id, text, rich=True)
            for path in attach_paths:
                await run_owned_worker(collect_attachment, path)

        if result.usage and config.get_show_usage():
            footer = agent.format_usage(result.usage)
            if footer:
                await self._send_text_best_effort(
                    chat_id, footer, rich=True,
                )

        if pending_uploads:
            owner = user_id if user_id is not None else f"chat:{chat_id}"
            self._track_attachment_upload(owner, chat_id, pending_uploads)

        if awaiting and user_id is not None and allow_await:
            self._arm_awaiting_answer(user_id)

    def _arm_awaiting_answer(self, user_id: str) -> None:
        """Honor a delivered ``[[await]]`` reply without stranding backlog."""
        # [[await]] parks new messages; queued turns still drain.
        message_queue = self._message_queues.get(user_id)
        if message_queue is not None and self._has_pending_normal_entries(message_queue):
            logger.info(
                "User %s reply ended with [[await]] but messages sent "
                "earlier are queued; skipping answer pause",
                user_id,
            )
            return
        self._awaiting_answer.add(user_id)
        logger.info(
            "User %s awaiting answer; queue paused until next message", user_id,
        )

    async def _drain_message_queue(self, user_id: str) -> None:
        if self._stopping:
            return
        message_queue = self._message_queues.get(user_id)
        if not message_queue:
            return
        # Retry the unaccepted answer before a new turn.
        if user_id in self._pending_reply_delivery_users:
            return
        lock = self._ensure_task_lock(user_id)

        while not message_queue.empty():
            if self._stopping:
                break
            if user_id in self._pending_reply_delivery_users:
                break
            if self._update_restart_pending:
                break
            if user_id in self._paused_jobs or user_id in self._manually_paused:
                break
            if lock.locked():
                break
            await lock.acquire()
            try:
                entry = self._pop_next_queue_entry(
                    message_queue,
                    ephemeral_only=user_id in self._awaiting_answer,
                )
            except asyncio.QueueEmpty:
                lock.release()
                break
            if entry is None:
                # [[await]] pause: chat waits; ephemeral entries still drain.
                lock.release()
                break
            # Drop malformed shapes; never wedge the drain loop.
            if (
                not isinstance(entry, tuple)
                or len(entry) != 4
                or not isinstance(entry[0], str)
                or not entry[0]
                or not isinstance(entry[1], str)
                or not entry[1]
                or not isinstance(entry[2], str)
                or not entry[2]
                or not isinstance(entry[3], bool)
            ):
                logger.warning(
                    "Dropping malformed queue entry for user=%s: %r",
                    user_id, entry,
                )
                lock.release()
                continue
            text, message_chat_id, entry_id, ephemeral = entry

            if not self.authorized(user_id, message_chat_id):
                logger.warning(
                    "Dropping queued entry for unauthorized user=%s chat=%s",
                    user_id, message_chat_id,
                )
                try:
                    await self._persist_complete(user_id, entry_id)
                except Exception:
                    logger.exception(
                        "Failed to persist completion of unauthorized entry",
                    )
                finally:
                    lock.release()
                continue

            self._active_queue_entries[user_id] = entry_id
            self._running_tasks[user_id] = asyncio.current_task()
            try:
                if ephemeral:
                    completed = await self._run_ephemeral_turn(
                        user_id, message_chat_id, text, queue_entry_id=entry_id,
                    )
                else:
                    completed = await self._run_turn(
                        user_id, message_chat_id, text, queue_entry_id=entry_id,
                    )
            except asyncio.CancelledError:
                # Leave on disk for restart; /pause skips "Cancelled." and re-queues.
                if user_id not in self._cancel_acknowledged:
                    await self._send_text_best_effort(
                        message_chat_id, "Cancelled.",
                    )
                if user_id in self._manually_paused:
                    await self._retain_job_entry(user_id, entry_id)
                break
            except Exception as exc:
                logger.exception("Queued AI chat failed")
                await self._pause_job_after_failure(user_id, entry_id, message_chat_id, exc)
                if self._update_restart_pending or self._update_handoff_pending or self._holds_queue(user_id):
                    break
            else:
                if completed is False:
                    await self._retain_job_entry(user_id, entry_id)
                    if self._update_restart_pending or self._update_handoff_pending or self._holds_queue(user_id):
                        break
                    continue  # guidance arrived while the pause notice was sending
                await self._persist_complete(user_id, entry_id)
            finally:
                self._cleanup_turn(user_id, lock)

    @staticmethod
    def _pick_option(
        text: str, options: list[str], *, first_number: int = 1,
    ) -> str | None:
        if not isinstance(text, str) or not isinstance(options, list):
            return None
        text = text.strip()
        if text.isdecimal():
            number = parse_decimal_int(text)
            if number is None:
                return None
            index = number - first_number
            if (
                0 <= index < len(options)
                and isinstance(options[index], str)
            ):
                return options[index]
            return None
        if text in options:
            return text
        return None

    _COMMANDS: ClassVar[dict[str, Handler]] = {}


def _flexible_tier_commands() -> dict[str, Handler]:
    """Register each tier's agent, model, and effort settings.

    Tier additions only change :mod:`Cozter.flexible`.
    """
    commands: dict[str, Handler] = {}
    for tier in workspace.FLEXIBLE_TIERS:
        commands[f"agent_flexible_{tier}"] = _flexible_command(
            BotPlatform._show_flexible_agent, tier,
        )
        commands[f"model_flexible_{tier}"] = _flexible_command(
            BotPlatform._show_flexible_model, tier,
        )
        commands[f"effort_flexible_{tier}"] = _flexible_command(
            BotPlatform._show_flexible_effort, tier,
        )
    return commands


def _flexible_command(show: Callable, tier: str) -> Handler:
    async def command(self: BotPlatform, context: BotContext) -> None:
        await show(self, context, tier)
    return command


def _build_command_registry() -> dict[str, Handler]:
    return {
        "start":        BotPlatform.cmd_start,
        "version":      BotPlatform.cmd_version,
        "doctor":       BotPlatform.cmd_doctor,
        "cancel":       BotPlatform.cmd_cancel,
        "new":          BotPlatform.cmd_new,
        "open":         BotPlatform.cmd_open,
        "model":        BotPlatform.cmd_model,
        "summarymodel": BotPlatform.cmd_summary_model,
        "summaryeffort": BotPlatform.cmd_summary_effort,
        "agent":        BotPlatform.cmd_agent,
        "summaryagent": BotPlatform.cmd_summary_agent,
        **_flexible_tier_commands(),
        "permission":   BotPlatform.cmd_permission,
        "style":        BotPlatform.cmd_style,
        "effort":       BotPlatform.cmd_effort,
        "refresh":      BotPlatform.cmd_refresh,
        "compact":      BotPlatform.cmd_compact,
        "context":      BotPlatform.cmd_context,
        "newsession":   BotPlatform.cmd_new_session,
        "sessions":     BotPlatform.cmd_sessions,
        "colony":       BotPlatform.cmd_colony,
        "stop":         BotPlatform.cmd_stop,
        "pause":        BotPlatform.cmd_pause,
        "bg":           BotPlatform.cmd_background,
        "background":   BotPlatform.cmd_background,
        "inject":       BotPlatform.cmd_inject,
        "reserve":      BotPlatform.cmd_reserve,
        "schedules":    BotPlatform.cmd_schedules,
    }


BotPlatform._COMMANDS = _build_command_registry()

COMMAND_NAMES: tuple[str, ...] = tuple(BotPlatform._COMMANDS.keys())
