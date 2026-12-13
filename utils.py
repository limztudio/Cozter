"""Shared low-level utilities."""

import asyncio
import contextlib
import copy
from contextvars import ContextVar
import hashlib
import inspect
import json
import logging
import os
import signal
import struct
import subprocess
import tempfile
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

COZTER_DIR = ".cozter"
CONFIG_DIR = os.path.join(  # package-wide config dir (config.json, queues, etc.)
    os.path.dirname(os.path.abspath(__file__)), ".config",
)
_STDERR_CAPTURE_BYTES = 64 * 1024
# Malformed CLIs can emit endless lines.
_MAX_STREAM_LINE_BYTES = 4 * 1024 * 1024
# Escaped JSON can bloat text; cap the line.
HTTP_EVENT_LINE_MAX_BYTES = 32 * 1024 * 1024
_HTTP_EVENT_STREAM_TOKEN = object()
# Cap nesting so deepcopy and JSON dumps stay safe.
_MAX_JSON_NESTING_DEPTH = 100
_PROCESS_GROUP_ID_ATTR = "_cozter_process_group_id"
# After signalling the group, allow a short pipe-shutdown grace.
_POST_EXIT_STREAM_DRAIN_TIMEOUT = 1.0
_POST_EXIT_STREAM_DRAIN_BYTES = 8 * 1024 * 1024
_PROCESS_EXIT_POLL_INTERVAL = 0.05
_BackgroundResult = TypeVar("_BackgroundResult")
_ContextValue = TypeVar("_ContextValue")
_TaskResult = TypeVar("_TaskResult")
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def is_path_within(path: object, root: object) -> bool:
    """Return whether *path* resolves inside *root*, including *root*.

    This is the common filesystem-boundary check for workspace and provider
    state paths. Resolving both values rejects ``..`` traversal and symlink
    escapes; ``commonpath`` avoids sibling-prefix false positives such as
    treating ``/work2`` as part of ``/work``. Invalid values and paths on
    different drives are safely treated as outside.
    """
    if not isinstance(path, str) or not isinstance(root, str):
        return False
    if not path or not root or "\x00" in path or "\x00" in root:
        return False
    try:
        resolved_path = os.path.realpath(path)
        resolved_root = os.path.realpath(root)
        return (
            os.path.normcase(os.path.commonpath((resolved_path, resolved_root)))
            == os.path.normcase(resolved_root)
        )
    except (OSError, ValueError):
        return False


def try_parse_int(value: str) -> int | None:
    """Return *value* as an integer, or ``None`` when it is invalid.

    Python limits conversion of exceptionally long decimal strings to avoid
    denial-of-service inputs.  User-facing parsers should turn that
    ``ValueError`` into an ordinary invalid value rather than let it escape a
    command or scheduler loop. Bools and non-string numerics are rejected:
    ``int(True) == 1`` and ``int(1.9) == 1`` would silently turn junk into
    a different number (callers pass stripped text, so this only fires on
    direct misuse).
    """
    if not isinstance(value, str):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def parse_decimal_int(value: object) -> int | None:
    """Return a decimal text input as an integer, or ``None`` if invalid."""
    if not isinstance(value, str) or not value.isdecimal():
        return None
    return try_parse_int(value)


def clip_text(
    value: object,
    max_chars: int,
    marker: str = "… [clipped]",
    *,
    validate_budget: bool = False,
) -> str:
    """Clip *value* to *max_chars* characters with a visible cut marker."""
    if validate_budget:
        validated = _validated_line_budget(max_chars)
        max_chars = 0 if validated is None else validated
    if max_chars <= 0:
        return ""
    text = value if isinstance(value, str) else str(value)
    if len(text) <= max_chars:
        return text
    if max_chars <= len(marker):
        return text[:max(0, max_chars - 1)] + "…" if max_chars > 1 else "…"[:max_chars]
    return text[:max_chars - len(marker)] + marker


def clip_status_value(value: object, max_chars: int = 200) -> str:
    """Return a status-line preview with a visible cut marker when clipped."""
    return clip_text(value, max_chars, validate_budget=True)


# BMP sizes; bare BM bytes prove nil.
_BMP_HEADER_SIZES = frozenset({12, 40, 52, 56, 64, 108, 124})


def image_header_extension(head: bytes) -> str | None:
    """Return the image extension proved by a file header, else None."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:2] == b"BM" and int.from_bytes(head[14:18], "little") in _BMP_HEADER_SIZES:
        return ".bmp"
    return None


def _webp_dimensions(head: bytes) -> tuple[int, int] | None:
    chunk = head[12:16]
    if chunk == b"VP8 " and len(head) >= 30 and head[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", head[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L" and len(head) >= 25 and head[20] == 0x2F:
        bits = int.from_bytes(head[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X" and len(head) >= 30:
        width = int.from_bytes(head[24:27], "little") + 1
        height = int.from_bytes(head[27:30], "little") + 1
        return width, height
    return None


def probe_image_dimensions(path: str) -> tuple[int, int, str] | None:
    """Return (width, height, format) for common image files, else None.

    Pure-stdlib header probe (PNG/JPEG/GIF/WebP/BMP) so photo uploads can
    be described without adding a Pillow dependency. Reads only the first
    64 KiB of headers; never raises. One shared implementation replaces
    the copies that used to live in the bot platform, the read_file
    tool, and the signal adapter.
    """
    try:
        with open(path, "rb") as file_handle:
            head = file_handle.read(64 * 1024)
    except OSError:
        return None
    if len(head) < 16:
        return None
    kind = image_header_extension(head)
    try:
        if kind == ".png" and len(head) >= 24:
            width, height = struct.unpack(">II", head[16:24])
            if 0 < width <= 100000 and 0 < height <= 100000:
                return (width, height, "PNG")
        elif kind == ".gif":
            width, height = struct.unpack("<HH", head[6:10])
            if width and height:
                return (width, height, "GIF")
        elif kind == ".webp":
            size = _webp_dimensions(head)
            if size is not None and all(size):
                return (*size, "WEBP")
        elif kind == ".jpg":
            offset = 2
            while offset + 1 < len(head):
                if head[offset] != 0xFF:
                    offset += 1
                    continue
                # JPEG permits any number of FF fill bytes before a marker.
                while offset + 1 < len(head) and head[offset + 1] == 0xFF:
                    offset += 1
                if offset + 1 >= len(head):
                    return None
                marker = head[offset + 1]
                if marker in (0xD9, 0xDA):
                    # Size sits pre-scan; skip entropy bytes.
                    return None
                if marker in (0xD8, 0x00, 0x01) or 0xD0 <= marker <= 0xD7:
                    offset += 2
                    continue
                if offset + 4 > len(head):
                    return None
                segment_length = (head[offset + 2] << 8) | head[offset + 3]
                if segment_length < 2:
                    return None
                # C4/C8/CC are table/extension markers, not frame headers.
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    if segment_length < 8 or offset + 2 + segment_length > len(head):
                        return None
                    height = (head[offset + 5] << 8) | head[offset + 6]
                    width = (head[offset + 7] << 8) | head[offset + 8]
                    if width and height:
                        return (width, height, "JPEG")
                    return None
                offset += 2 + segment_length
        # BMP: width/height at offset 18; old core headers use 16-bit sizes.
        elif kind == ".bmp" and len(head) >= 26:
            if int.from_bytes(head[14:18], "little") == 12:
                width, height = struct.unpack("<HH", head[18:22])
            else:
                width, height = struct.unpack("<ii", head[18:26])
            if width and height:
                return (abs(width), abs(height), "BMP")
    except (OSError, struct.error):
        return None
    return None


# Canonical image extensions (agent.py sniffs by content).
IMAGE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp",
})


def drain_queue(
    message_queue: asyncio.Queue | None, collect: list | None = None,
) -> None:
    """Empty a queue non-blocking. If collect is given, append items to it."""
    if message_queue is None:
        return
    while not message_queue.empty():
        try:
            item = message_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if collect is not None:
            collect.append(item)


def atomic_write(target: str, data: dict, temp_dir: str) -> None:
    """Write data as JSON to target atomically via a temp file + os.replace.

    A crash during the write leaves the temp file orphaned but the target
    untouched, so the file is never left in a half-written corrupt state.
    Both the new file and its containing directory are synced on POSIX: the
    directory sync makes the rename itself durable across a power loss.
    """
    file_descriptor, temp_path = tempfile.mkstemp(dir=temp_dir, suffix=".tmp")
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file_handle:
            json.dump(data, file_handle, indent=2)
            # fsync before rename: a torn write reads as "absent".
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temp_path, target)
        fsync_directory(os.path.dirname(os.path.abspath(target)) or ".")
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)
        raise


def fsync_directory(path: str) -> None:
    """Sync a POSIX directory so a preceding rename survives a crash.

    ``os.replace`` makes a new file visible atomically, but its directory
    entry can still be lost after a sudden power failure unless the parent
    directory is synced too. Windows does not expose a portable directory
    file descriptor through :func:`os.open`, so its existing replace behavior
    is retained there.
    """
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_descriptor = os.open(path, flags)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


async def await_cancelled(task: Awaitable[object]) -> None:
    """Await a task after cancellation, ignoring the expected cancel."""
    with contextlib.suppress(asyncio.CancelledError):
        await task


@contextlib.contextmanager
def contextvar_scope(
    context_var: ContextVar[_ContextValue],
    value: _ContextValue,
) -> Iterator[None]:
    """Set *context_var* for one block and always reset it."""
    token = context_var.set(value)
    try:
        yield
    finally:
        context_var.reset(token)


async def _wait_task_done(task: asyncio.Task[Any]) -> asyncio.CancelledError | None:
    interrupted: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            if interrupted is None:
                interrupted = exc
    return interrupted


async def cancel_and_settle(
    task: asyncio.Task[Any],
    reason: str | None = None,
    *,
    reraise_cancel: bool = True,
) -> None:
    """Cancel once and retain ownership through repeated caller cancellation."""
    cancelling = getattr(task, "cancelling", None)
    if not task.done() and (cancelling is None or not cancelling()):
        if reason is None:
            task.cancel()
        else:
            task.cancel(reason)
    interrupted = await _wait_task_done(task)
    with contextlib.suppress(asyncio.CancelledError):
        task.exception()
    if interrupted is not None and reraise_cancel:
        raise interrupted


async def settle_task(
    task: asyncio.Task[_TaskResult],
    *,
    reraise_cancel: bool = True,
) -> _TaskResult:
    """Wait until *task* finishes without cancelling it on caller cancellation."""
    interrupted = await _wait_task_done(task)
    if interrupted is not None and reraise_cancel:
        with contextlib.suppress(asyncio.CancelledError):
            task.exception()
        raise interrupted
    return task.result()


async def wait_all_settled(
    tasks: Iterable[asyncio.Task[Any]],
    interruptions: list[BaseException] | None = None,
) -> asyncio.CancelledError | None:
    """Wait until every task finishes without letting cancel abort teardown."""
    pending = [task for task in tasks if not task.done()]
    first_interrupted: asyncio.CancelledError | None = None
    while pending:
        try:
            _, still_pending = await asyncio.wait(pending)
        except asyncio.CancelledError as exc:
            if first_interrupted is None:
                first_interrupted = exc
            if interruptions is not None:
                interruptions.append(exc)
            pending = [task for task in pending if not task.done()]
        else:
            pending = [task for task in still_pending if not task.done()]
    return first_interrupted


def raise_task_errors(
    tasks: Iterable[asyncio.Task[Any]],
    *,
    extra_errors: Iterable[BaseException] = (),
    include_cancelled: bool = False,
    message: str = "Background tasks failed",
) -> None:
    """Propagate errors raised by settled tasks plus any interruptions."""
    errors: list[BaseException] = []
    for task in tasks:
        if task.cancelled():
            if include_cancelled:
                try:
                    task.result()
                except BaseException as error:
                    errors.append(error)
            continue
        exception_item = task.exception()
        if exception_item is not None:
            errors.append(exception_item)
    errors.extend(extra_errors)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        exception_errors = [
            item_error for item_error in errors if isinstance(item_error, Exception)
        ]
        if len(exception_errors) == len(errors):
            raise ExceptionGroup(message, exception_errors)
        raise BaseExceptionGroup(message, errors)


def ensure_lock(
    registry: dict[str, asyncio.Lock], key: str,
) -> asyncio.Lock:
    """Return the lock for *key*, creating it on first use."""
    lock = registry.get(key)
    if lock is None:
        lock = asyncio.Lock()
        registry[key] = lock
    return lock


def create_background_task(
    coroutine: Coroutine[Any, Any, _BackgroundResult],
    *,
    name: str,
    log: logging.Logger | None = None,
) -> asyncio.Task[_BackgroundResult]:
    """Start a background task and log unhandled exceptions when it exits."""
    task = asyncio.create_task(coroutine, name=name)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(
        lambda done: _finalize_background_task(done, name, log or logger),
    )
    return task


def _finalize_background_task(
    task: asyncio.Task[Any],
    name: str,
    log: logging.Logger,
) -> None:
    _BACKGROUND_TASKS.discard(task)
    try:
        task.result()
    except asyncio.CancelledError:
        return
    except Exception:
        log.exception("Background task %s failed", name)


def terminate_windows_process_tree(pid: object) -> bool:
    """Best-effort terminate the Windows process tree rooted at *pid*.

    ``asyncio`` has no Windows equivalent of POSIX process groups.  Calling
    ``taskkill /T`` is therefore the common teardown primitive for both
    long-lived backend processes and short-lived CLI probes.  The boolean
    result lets callers choose their appropriate single-process fallback.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        completed = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def mark_process_group_leader(process: asyncio.subprocess.Process) -> None:
    """Record the POSIX process group owned by a newly spawned process.

    Call this immediately after creating a process with
    ``start_new_session=True``.  The process's PID is then also the process
    group ID, and remains useful after the leader has exited while one of its
    children still owns a captured stdout/stderr descriptor.
    """
    if os.name == "nt":
        return
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return
    with contextlib.suppress(AttributeError, TypeError):
        setattr(process, _PROCESS_GROUP_ID_ATTR, pid)


def has_managed_process_group(process: object) -> bool:
    """Whether *process* has a POSIX group Cozter created and owns."""
    group_id = getattr(process, _PROCESS_GROUP_ID_ATTR, None)
    return (
        os.name != "nt"
        and isinstance(group_id, int)
        and not isinstance(group_id, bool)
        and group_id > 1
    )


def _kill_process_group(group_id: int) -> bool:
    """Kill one non-current POSIX process group, if it is still reachable."""
    if (
        os.name == "nt"
        or not isinstance(group_id, int)
        or isinstance(group_id, bool)
        or group_id <= 1
    ):
        return False
    killpg = getattr(os, "killpg", None)
    getpgid = getattr(os, "getpgid", None)
    sigkill = getattr(signal, "SIGKILL", None)
    if killpg is None or getpgid is None or sigkill is None:
        return False
    try:
        if group_id != getpgid(0):
            killpg(group_id, sigkill)
            return True
    except (ProcessLookupError, PermissionError, OSError):
        pass
    return False


_WORKER_KILL_DEFER = threading.local()


def terminate_process_group(process: asyncio.subprocess.Process) -> None:
    """Force-stop a subprocess and, where possible, all of its children.

    CLI backends are spawned with ``start_new_session`` so each leads a new
    process group. Killing only the parent PID orphans the grandchildren the
    CLI spawns (builds, test runs, MCP servers via its own bash tool): they
    are reparented to init and keep running - and mutating the workspace -
    after /stop or an inject-restart. POSIX can signal the new process group;
    Windows instead uses ``taskkill /T`` to terminate the process tree rooted
    at the backend process.

    Guarded so we never signal our own group (which would kill the bot):
    a process that isn't a group leader (its pgid equals ours) or the
    fake HttpAgentProcess (pid <= 0, whose ``kill()`` just cancels a task)
    falls back to a single-target ``process.kill()``.
    """
    pid = getattr(process, "pid", None)
    if os.name == "nt":
        if terminate_windows_process_tree(pid):
            return
    elif has_managed_process_group(process):
        # Use the stored group (parent may have exited).
        if _kill_process_group(getattr(process, _PROCESS_GROUP_ID_ATTR)):
            return
    elif isinstance(pid, int) and not isinstance(pid, bool) and pid > 1:
        getpgid = getattr(os, "getpgid", None)
        try:
            pgid = getpgid(pid) if getpgid is not None else None
        except (ProcessLookupError, PermissionError, OSError):
            pgid = None  # already gone or no permission - fall back below
        if pgid is not None and _kill_process_group(pgid):
            return
    if getattr(_WORKER_KILL_DEFER, "defer", False):
        _WORKER_KILL_DEFER.needs_kill = True
        return
    with contextlib.suppress(OSError):
        process.kill()


def close_subprocess_pipe(process: object, pipe_descriptor: int) -> None:
    """Best-effort close one captured subprocess pipe transport.

    ``StreamReader`` has no public close operation.  This is only used after
    Cozter has abandoned a reader because a descendant outside the owned tree
    retained the descriptor; closing the private asyncio pipe transport then
    releases the otherwise-leaked file descriptor and lets the subprocess
    transport finish.
    """
    transport = getattr(process, "_transport", None)
    get_pipe_transport = getattr(transport, "get_pipe_transport", None)
    if not callable(get_pipe_transport):
        return
    with contextlib.suppress(Exception):
        pipe_transport = get_pipe_transport(pipe_descriptor)
        if pipe_transport is not None:
            pipe_transport.close()


async def abandon_subprocess_stream_task(
    process: object, pipe_descriptor: int, task: asyncio.Task,
) -> None:
    """Close an abandoned stream, cancel its reader, and await its exit."""
    close_subprocess_pipe(process, pipe_descriptor)
    task.cancel()
    await await_cancelled(task)


async def terminate_process_group_async(process: asyncio.subprocess.Process) -> None:
    """Force-stop a subprocess tree without blocking the event loop.

    Windows native process trees need a blocking ``taskkill`` spawn, which
    runs in a worker thread. In-process HTTP adapters cancel an asyncio task
    through ``kill()`` and must stay on that task's owning event loop. POSIX
    group signals likewise need no blocking child process. Both paths retain
    the synchronous teardown seam for callers that mock it.
    """
    pid = getattr(process, "pid", None)
    if os.name == "nt" and isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        def run_on_worker() -> bool:
            previous_defer = getattr(_WORKER_KILL_DEFER, "defer", False)
            _WORKER_KILL_DEFER.defer = True
            _WORKER_KILL_DEFER.needs_kill = False
            try:
                terminate_process_group(process)
                return bool(getattr(_WORKER_KILL_DEFER, "needs_kill", False))
            finally:
                _WORKER_KILL_DEFER.defer = previous_defer
                _WORKER_KILL_DEFER.needs_kill = False

        if await asyncio.to_thread(run_on_worker):
            with contextlib.suppress(OSError):
                process.kill()
    else:
        terminate_process_group(process)


async def kill_and_wait(process: asyncio.subprocess.Process) -> None:
    """Kill a subprocess (its group if it leads one) and await its exit.

    Do not await ``Process.wait()`` here: asyncio can defer that waiter until
    every captured pipe closes, including one still held by a descendant that
    escaped the process group.  The child watcher has already reaped the
    parent once ``returncode`` is populated.
    """
    await terminate_process_group_async(process)
    try:
        await asyncio.wait_for(
            wait_for_process_exit(process),
            timeout=_POST_EXIT_STREAM_DRAIN_TIMEOUT,
        )
    except TimeoutError:
        logger.warning(
            "Process %s did not exit after tree teardown",
            getattr(process, "pid", "?"),
        )


async def wait_for_process_exit(process: asyncio.subprocess.Process) -> int:
    """Wait until a process has exited without waiting for inherited pipes.

    ``asyncio.subprocess.Process.wait()`` can wait for its captured pipe
    transports to close as well as for the child itself.  A descendant that
    inherited stdout or stderr therefore makes it unsuitable for deciding
    whether the parent has exited.  ``returncode`` is populated by the child
    watcher independently of those pipes.
    """
    while process.returncode is None:
        await asyncio.sleep(_PROCESS_EXIT_POLL_INTERVAL)
    return process.returncode


async def finish_process_stderr(
    process: asyncio.subprocess.Process,
    stderr_task: asyncio.Task[str],
    *,
    preserve_process_tree: Callable[[], bool] | None = None,
) -> str:
    """Return captured stderr without letting an inherited pipe block cleanup.

    The normal drain remains lossless.  If an exited parent leaves stderr open
    in a child, signal the owned group and give the reader a bounded grace
    period.  A descendant that deliberately escaped that group cannot be
    forced down portably, so cancel its reader rather than holding a cancelled
    turn (or daemon shutdown) forever.  A caller that has already recognized a
    provider-owned detached task can instead preserve its tree by supplying a
    predicate; its inherited pipe is still closed after the same bounded grace.
    """
    try:
        if stderr_task.done():
            return await stderr_task

        if process.returncode is None:
            await kill_and_wait(process)

        # One scheduling turn for buffered stderr first.
        await asyncio.sleep(0)
        if stderr_task.done():
            return await stderr_task

        preserve_tree = bool(
            preserve_process_tree and preserve_process_tree()
        )
        if has_managed_process_group(process) and not preserve_tree:
            logger.warning(
                "Backend process %s exited with stderr still open; "
                "terminating its process tree",
                getattr(process, "pid", "?"),
            )
            await terminate_process_group_async(process)
        elif preserve_tree:
            logger.warning(
                "Backend process %s exited with stderr still open; "
                "preserving its reported detached task",
                getattr(process, "pid", "?"),
            )

        try:
            return await asyncio.wait_for(
                asyncio.shield(stderr_task),
                timeout=_POST_EXIT_STREAM_DRAIN_TIMEOUT,
            )
        except TimeoutError:
            logger.warning(
                "Backend process %s stderr remained open after cleanup grace; "
                "abandoning stream drain",
                getattr(process, "pid", "?"),
            )
            await abandon_subprocess_stream_task(process, 2, stderr_task)
            return ""
    except asyncio.CancelledError:
        # A second cancellation must not leak a background reader.
        if not stderr_task.done():
            await abandon_subprocess_stream_task(process, 2, stderr_task)
        raise


async def cleanup_backend_process(
    backend: object,
    process: asyncio.subprocess.Process,
    *,
    log: logging.Logger = logger,
) -> None:
    """Run an optional backend cleanup hook after its process is reaped."""
    cleanup = getattr(backend, "cleanup_process", None)
    if not callable(cleanup):
        return
    try:
        result = cleanup(process)
        if inspect.isawaitable(result):
            await result
    except Exception:
        name = getattr(backend, "name", type(backend).__name__)
        log.warning("%s backend cleanup failed", name, exc_info=True)


def save_json_object(path: str, data: dict) -> None:
    """Create *path*'s parent directory and atomically write JSON data."""
    target_dir = os.path.dirname(path) or "."
    os.makedirs(target_dir, exist_ok=True)
    atomic_write(path, data, target_dir)


def save_cached_json_object(
    path: str,
    data: dict,
    cache: dict[str, "JsonCacheEntry"],
    *,
    save_fn: Callable[[str, dict], None] = save_json_object,
) -> None:
    """Persist JSON data via *save_fn* and invalidate *cache*."""
    save_fn(path, data)
    cache.pop(path, None)


def stat_mtime_size(path: str) -> tuple[int | None, int | None]:
    """Return ``(mtime_ns, size)`` for *path*, or ``(None, None)`` on OSError.

    Shared by the small mtime+size-guarded JSON caches (colony, session,
    workspace state/settings) so the stat idiom lives in one place.
    """
    try:
        stat_result = os.stat(path)
        return stat_result.st_mtime_ns, stat_result.st_size
    except OSError:
        return None, None


def read_bytes_digest(path: str) -> tuple[bytes, str] | None:
    """Return ``(raw, sha256)`` for *path*, or ``None`` when unreadable.

    Lets tiny mtime+size-guarded JSON caches confirm a stat hit without
    re-parsing: same-size rewrites landing inside one mtime tick otherwise
    serve stale data on coarse filesystems.
    """
    try:
        with open(path, "rb") as file_handle:
            raw = file_handle.read()
    except OSError:
        return None
    return raw, hashlib.sha256(raw).hexdigest()


def normalize_string_list(
    value: object,
    *,
    allow_scalar: bool = False,
    strip: bool = True,
    skip_blank: bool = False,
) -> list[str]:
    """Return non-empty strings from a list, optionally accepting one string."""
    if isinstance(value, str) and allow_scalar:
        value = [value]
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        if skip_blank and not item.strip():
            continue
        text = item.strip() if strip else item
        if text:
            items.append(text)
    return items


def load_json_object(
    path: str,
    label: str,
    log: logging.Logger | None = None,
    *,
    raw: bytes | None = None,
) -> dict:
    """Load a JSON object from *path*, returning {} on missing/invalid data."""
    if raw is None and not os.path.exists(path):
        return {}
    try:
        if raw is None:
            with open(path, encoding="utf-8") as file_handle:
                data = json.load(file_handle)
        else:
            data = json.loads(raw.decode("utf-8"))
        validate_json_nesting(data)
    except (ValueError, OSError, RecursionError) as exc:
        (log or logger).warning(
            "Corrupt or unreadable %s (%s): %s", label, path, exc,
        )
        return {}
    if isinstance(data, dict):
        return data
    (log or logger).warning("Ignoring non-object %s (%s)", label, path)
    return {}


JsonCacheEntry = tuple[int | None, int | None, str, dict[str, Any]]


def load_cached_json_object(
    path: str,
    label: str,
    log: logging.Logger | None,
    cache: dict[str, JsonCacheEntry],
    *,
    stat_fn: Callable[[str], tuple[int | None, int | None]] = stat_mtime_size,
    digest_fn: Callable[[str], tuple[bytes, str] | None] = read_bytes_digest,
    load_fn: Callable[..., dict[str, Any]] = load_json_object,
) -> dict[str, Any]:
    """Load a JSON object with stamp-and-digest caching in *cache*."""
    mtime_ns, size = stat_fn(path)
    cached = cache.get(path)
    snapshot = digest_fn(path)
    if (
        cached is not None
        and cached[0] == mtime_ns
        and cached[1] == size
        and snapshot is not None
        and snapshot[1] == cached[2]
    ):
        return copy.deepcopy(cached[3])
    data = load_fn(
        path, label, log,
        raw=snapshot[0] if snapshot is not None else None,
    )
    if snapshot is not None and mtime_ns is not None:
        cache[path] = (mtime_ns, size, snapshot[1], copy.deepcopy(data))
    else:
        cache.pop(path, None)
    return data


def json_digest(value: object) -> str:
    """SHA-256 of canonical JSON, so equal values get equal digests."""
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def validate_json_nesting(value: object) -> None:
    """Reject decoded JSON too deeply nested for recursive state consumers.

    Newer CPython JSON decoders can accept substantially deeper nesting than
    deepcopy or serialization can process. Walk iteratively with memory
    proportional to depth so even those decoded inputs fail cleanly before
    they reach a cache or a persisted record.
    """
    stack: list[Iterator[Any]] = [iter((value,))]
    while stack:
        try:
            node = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        children: Iterable[Any]
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if len(stack) > _MAX_JSON_NESTING_DEPTH:
            raise ValueError(
                f"JSON nesting exceeds {_MAX_JSON_NESTING_DEPTH} levels",
            )
        stack.append(iter(children))


def mark_http_event_stream(stream: asyncio.StreamReader) -> None:
    """Mark a locally owned HTTP adapter stream, never untrusted CLI output."""
    setattr(stream, "_cozter_http_event_stream_token", _HTTP_EVENT_STREAM_TOKEN)


def _is_http_event_stream(stream: asyncio.StreamReader) -> bool:
    return getattr(stream, "_cozter_http_event_stream_token", None) is _HTTP_EVENT_STREAM_TOKEN


async def iter_stream_lines(
    stream: asyncio.StreamReader, chunk_size: int = 64 * 1024,
) -> AsyncIterator[str]:
    """Yield decoded stdout lines without ``readline()`` limits.

    Individual JSONL lines are bounded so a broken child that omits a newline
    cannot make the in-memory decoder buffer grow without limit. An oversized
    line is discarded and the next complete line is still processed.
    """
    async def chunks() -> AsyncIterator[bytes]:
        while chunk := await stream.read(chunk_size):
            yield chunk

    line_limit = HTTP_EVENT_LINE_MAX_BYTES if _is_http_event_stream(stream) else _MAX_STREAM_LINE_BYTES
    async for line in iter_bounded_lines(
        chunks(),
        max_line_bytes=line_limit,
        source="backend stdout",
    ):
        yield line


async def iter_bounded_lines(
    chunks: AsyncIterator[bytes],
    *,
    max_line_bytes: int,
    source: str,
    log: logging.Logger | None = None,
    on_line_too_long: Callable[[], None] | None = None,
) -> AsyncIterator[str]:
    """Decode newline-delimited *chunks* while bounding each retained line.

    Both subprocess JSONL and HTTP SSE transports can receive arbitrarily
    chunked data. Keeping the framing logic here makes their memory cap and
    recovery behavior identical: discard an oversized line, then resume at
    the next newline instead of retaining an unbounded malformed stream.
    A transport that cannot safely lose a line may supply
    ``on_line_too_long`` to raise before discarding it.
    """
    buffer = bytearray()
    discarding_long_line = False

    async for chunk in chunks:
        cursor = 0
        while cursor < len(chunk):
            if discarding_long_line:
                newline = chunk.find(b"\n", cursor)
                if newline == -1:
                    break
                discarding_long_line = False
                cursor = newline + 1
                continue

            newline = chunk.find(b"\n", cursor)
            end = newline if newline != -1 else len(chunk)
            segment = chunk[cursor:end]
            remaining = max_line_bytes - len(buffer)
            if len(segment) > remaining:
                if on_line_too_long is not None:
                    on_line_too_long()
                (log or logger).warning(
                    "Discarding %s line larger than %d bytes",
                    source, max_line_bytes,
                )
                buffer.clear()
                if newline == -1:
                    discarding_long_line = True
                    break
                cursor = newline + 1
                continue

            buffer.extend(segment)
            if newline == -1:
                break
            yield buffer.decode("utf-8", errors="replace")
            buffer.clear()
            cursor = newline + 1

    if buffer and not discarding_long_line:
        yield buffer.decode("utf-8", errors="replace")


async def iter_json_events(
    stream: asyncio.StreamReader,
    *,
    on_invalid: Callable[[str], None] | None = None,
    on_event_line: Callable[[str], None] | None = None,
) -> AsyncIterator[dict]:
    """Yield non-empty JSON objects from a line-oriented byte stream."""
    async for line in iter_stream_lines(stream):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
            validate_json_nesting(event)
        except (ValueError, RecursionError):
            if on_invalid:
                on_invalid(stripped)
            continue
        if isinstance(event, dict):
            if on_event_line:
                on_event_line(line)
            yield event
        elif on_invalid:
            on_invalid(stripped)


async def iter_process_json_events(
    process: asyncio.subprocess.Process,
    *,
    on_invalid: Callable[[str], None] | None = None,
    preserve_process_tree: Callable[[], bool] | None = None,
) -> AsyncIterator[dict]:
    """Yield JSON events while detecting descendants that keep stdout open.

    A CLI parent can emit its final JSON line, spawn a background child that
    inherits stdout/stderr, and exit.  Waiting only for ``stdout`` EOF then
    hangs forever: EOF arrives only after that child exits.  Race the next
    stream event against the parent process wait; once the parent has exited,
    bound the time spent reading/decoding and the size of its remaining output,
    including immediately ready events.  Time spent in the caller while an
    event is yielded does not consume that drain allowance.  A caller that has
    already recognized a provider-owned detached task can supply a predicate to
    keep that tree alive; the inherited stdout reader is still abandoned after
    the same bounded grace.

    The caller still owns normal process teardown.  This helper only handles
    the special parent-exited/stream-still-open case that would otherwise
    prevent the caller from reaching its ``finally`` block.
    """
    stream = process.stdout
    assert stream is not None
    if _is_http_event_stream(stream):
        # In-house bytes always end with EOF; keep them whole.
        async for event in iter_json_events(stream, on_invalid=on_invalid):
            yield event
        return
    parent_exited = False
    post_exit_bytes = 0

    def _account_event_line(line: str) -> None:
        nonlocal post_exit_bytes
        if parent_exited:
            post_exit_bytes += len(line.encode("utf-8", errors="replace"))

    events = iter_json_events(
        stream,
        on_invalid=on_invalid,
        on_event_line=_account_event_line,
    ).__aiter__()

    async def _next_event() -> dict:
        return await anext(events)

    next_event_task: asyncio.Task[dict] = asyncio.create_task(_next_event())

    exit_task = asyncio.create_task(wait_for_process_exit(process))
    loop = asyncio.get_running_loop()
    post_exit_deadline: float | None = None

    async def _abandon_post_exit_stream() -> None:
        """Stop reading an exited parent's inherited stdout safely."""
        preserve_tree = bool(
            preserve_process_tree and preserve_process_tree()
        )
        if preserve_tree:
            logger.warning(
                "Backend process %s exited with stdout still open; "
                "preserving its reported detached task",
                getattr(process, "pid", "?"),
            )
        else:
            logger.warning(
                "Backend process %s exited with stdout still open; "
                "terminating its process tree",
                getattr(process, "pid", "?"),
            )
            await terminate_process_group_async(process)
        # Preserved provider tasks may outlive us; don't retain the read end.
        close_subprocess_pipe(process, 1)
        if not next_event_task.done():
            next_event_task.cancel()
            await await_cancelled(next_event_task)

    try:
        while True:
            if parent_exited:
                assert post_exit_deadline is not None
                if not next_event_task.done():
                    await asyncio.sleep(0)
                if not next_event_task.done():
                    remaining = post_exit_deadline - loop.time()
                    if remaining <= 0:
                        await _abandon_post_exit_stream()
                        return
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(next_event_task),
                            timeout=remaining,
                        )
                    except StopAsyncIteration:
                        return
                    except TimeoutError:
                        await _abandon_post_exit_stream()
                        return
            else:
                done, _ = await asyncio.wait(
                    (next_event_task, exit_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if exit_task in done:
                    await exit_task
                    parent_exited = True
                    post_exit_deadline = (
                        loop.time() + _POST_EXIT_STREAM_DRAIN_TIMEOUT
                    )
                # Observe parent exit even while events are continuously ready.
                if next_event_task not in done:
                    continue

            try:
                event = await next_event_task
            except StopAsyncIteration:
                return
            if parent_exited:
                assert post_exit_deadline is not None
                if (
                    loop.time() >= post_exit_deadline
                    or post_exit_bytes >= _POST_EXIT_STREAM_DRAIN_BYTES
                ):
                    # Same cap for stalled EOF and live pipe.
                    await _abandon_post_exit_stream()
                    return
            consumer_started = loop.time()
            yield event
            if parent_exited:
                assert post_exit_deadline is not None
                post_exit_deadline += loop.time() - consumer_started
            next_event_task = asyncio.create_task(_next_event())
    finally:
        if not next_event_task.done():
            close_subprocess_pipe(process, 1)
            next_event_task.cancel()
            await await_cancelled(next_event_task)
        if not exit_task.done():
            exit_task.cancel()
            await await_cancelled(exit_task)


async def drain_text_stream(
    stream: asyncio.StreamReader | None,
    *,
    limit: int = _STDERR_CAPTURE_BYTES,
) -> str:
    """Drain a byte stream and return decoded text capped to *limit* bytes."""
    if stream is None:
        return ""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            break
        if total < limit:
            remaining = limit - total
            chunks.append(chunk[:remaining])
        total += len(chunk)

    text = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if total > limit:
        suffix = (
            f"… [stderr truncated, {total} bytes total — preview only;"
            " say PARTIAL + remainder when coverage is unclear]"
        )
        text = f"{text}\n{suffix}" if text else suffix
    return text


def _marker_block_slices(text: str, tag: str) -> tuple[slice, slice] | None:
    """Return whole-block and body slices for the first ``[TAG]`` block."""
    if not isinstance(text, str) or not isinstance(tag, str) or not tag:
        return None
    open_tag = f"[{tag}]"
    close_tag = f"[/{tag}]"
    open_index = text.find(open_tag)
    if open_index == -1:
        return None
    body_start = open_index + len(open_tag)
    close_index = text.find(close_tag, body_start)
    if close_index == -1:
        return None
    return slice(open_index, close_index + len(close_tag)), slice(body_start, close_index)


def extract_marker_block(text: str, tag: str) -> str | None:
    """Return the body of ``[TAG]...[/TAG]`` (stripped), or None if absent."""
    slices = _marker_block_slices(text, tag)
    if slices is None:
        return None
    _, body = slices
    return text[body].strip()


def strip_marker_block(text: str, tag: str) -> str:
    """Return *text* with the first ``[TAG]...[/TAG]`` block removed."""
    if not isinstance(text, str):
        return ""
    slices = _marker_block_slices(text, tag)
    if slices is None:
        return text
    block, _ = slices
    return text[:block.start] + text[block.stop:]


def _validated_line_budget(budget: object) -> int | None:
    """Validate a char budget as a real non-negative int, else None.

    Rejects bools (True would silently become 1) and non-integral
    floats, and accepts integral floats by truncation-free conversion.
    """
    if isinstance(budget, bool):
        return None
    if isinstance(budget, float):
        if not budget.is_integer():
            return None
        candidate = int(budget)
    elif isinstance(budget, int):
        candidate = budget
    else:
        return None
    return candidate if candidate >= 0 else None


def _validated_split_limit(limit: object) -> int:
    """Validate a chunk-split limit as a positive int, else raise.

    Rejects bools (True would silently split per-character) and
    non-integral floats, and accepts integral floats by conversion.
    Non-int types raise TypeError; non-positive ints raise ValueError.
    """
    if isinstance(limit, bool):
        raise ValueError("limit must be >= 1")
    if isinstance(limit, float):
        if not limit.is_integer():
            raise ValueError("limit must be >= 1")
        candidate = int(limit)
    elif isinstance(limit, int):
        candidate = limit
    else:
        raise TypeError("limit must be an integer")
    if candidate < 1:
        raise ValueError("limit must be >= 1")
    return candidate


def take_recent_lines(
    items: list,
    budget: int,
    formatter,
) -> list[str]:
    """Format the most recent items that fit in *budget* chars.

    Iterates ``items`` newest-first, calls ``formatter(item)`` on each,
    accumulates lines until the next one would exceed ``budget``, then
    reverses back into chronological order. Newlines that join the
    output count toward the budget.
    """
    if not isinstance(items, list) or not callable(formatter):
        return []
    validated = _validated_line_budget(budget)
    if validated is None:
        return []
    budget = validated
    used = 0
    lines: list[str] = []
    for item in reversed(items):
        try:
            line = formatter(item)
        except Exception:
            continue
        if not isinstance(line, str):
            continue
        if used + len(line) > budget:
            break
        lines.append(line)
        used += len(line) + 1
    lines.reverse()
    return lines


def parse_bullets(block: str | None) -> list[str]:
    """Parse a block into list items. Accepts ``- `` or ``* `` bullet prefixes
    and skips blank lines. Returns ``[]`` for an empty/None block.
    """
    if not isinstance(block, str) or not block:
        return []
    items: list[str] = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("- ", "* ")):
            line = line[2:].strip()
        if line:
            items.append(line)
    return items


def text_chunk_ranges(text: str, limit: int) -> list[tuple[int, int]]:
    """Return contiguous <=limit text ranges, preferring newline boundaries.

    The ranges always cover *text* exactly. When a newline is used as a
    boundary it stays at the end of the preceding range, rather than being
    silently discarded with any adjacent blank lines. Keeping offsets also
    lets rich-text senders preserve style ranges after splitting.
    """
    if not isinstance(text, str):
        return []
    limit = _validated_split_limit(limit)
    if len(text) <= limit:
        return [(0, len(text))]
    ranges: list[tuple[int, int]] = []
    start = 0
    text_length = len(text)
    while text_length - start > limit:
        split_at = text.rfind("\n", start, start + limit)
        end = split_at + 1 if split_at >= 0 else start + limit
        ranges.append((start, end))
        start = end
    ranges.append((start, text_length))
    return ranges


def split_text_chunks(text: str, limit: int) -> list[str]:
    """Split text into <=limit chunks, preferring newline boundaries.

    Concatenating the returned chunks always reconstructs *text* exactly.
    """
    return [
        text[start:end] for start, end in text_chunk_ranges(text, limit)
    ]


async def drain_llm_subprocess(
    process: asyncio.subprocess.Process,
    backend,
    label: str,
    *,
    log: logging.Logger | None = None,
    timeout: float | None = None,
) -> str:
    """Drain an internal response, keeping its last complete message.

    A positive ``timeout`` bounds response draining. Without one, the call
    runs until completion or cancel; the caller owns its launch deadline.
    The subprocess is *always* killed and reaped on exit — including on
    cancellation — so /stop or any other exception path can't leak a
    running subprocess past the cancelled task.
    """
    active_log = log or logger
    from . import supervision

    raw = ""
    finished = False
    stderr_task = asyncio.create_task(drain_text_stream(process.stderr))

    def _capture_bare_text(line: str) -> None:
        nonlocal raw
        if not raw and line.strip():
            raw = line
            supervision.note_output(line)

    assert process.stdout is not None
    try:
        drain_timeout = timeout if timeout is not None and timeout > 0 else None
        async with asyncio.timeout(drain_timeout):
            async for event in iter_process_json_events(
                process, on_invalid=_capture_bare_text,
            ):
                text = backend.extract_agent_text(event)
                if text:
                    if text != raw:
                        supervision.note_output(text)
                    raw = text
            await wait_for_process_exit(process)
            finished = True
    except TimeoutError:
        finished = True
        # Maintenance callers replace saved state; drop partial timeout output.
        raw = ""
        active_log.warning("%s timed out after %ss", label, timeout)
    finally:
        try:
            if process.returncode is None:
                await kill_and_wait(process)
            stderr = await finish_process_stderr(process, stderr_task)
            # Internal LLM calls own no detached work.
            if has_managed_process_group(process):
                await terminate_process_group_async(process)
        finally:
            if not stderr_task.done():
                await abandon_subprocess_stream_task(process, 2, stderr_task)
            await cleanup_backend_process(backend, process, log=active_log)
        if finished and process.returncode not in (0, None) and raw:
            active_log.warning(
                "%s failed (exit %s); discarding incomplete response%s",
                label, process.returncode, f": {stderr}" if stderr else "",
            )
            raw = ""
        if finished and not raw:
            suffix = f": {stderr}" if stderr else ""
            active_log.warning(
                "%s produced no output (exit %s)%s",
                label,
                process.returncode,
                suffix,
            )
        elif stderr:
            active_log.debug("%s stderr: %s", label, stderr)
    return raw


async def run_internal_backend(
    backend,
    workspace_path: str,
    prompt: str,
    model: str | None,
    *,
    label: str,
    log: logging.Logger,
    missing_executable_message: str,
    missing_level: int = logging.ERROR,
    timeout: float | None = None,
) -> str | None:
    """Launch and drain an internal no-tools backend call.

    Internal prompts include user-controlled conversation content.  Keep them
    at the least-privileged ``deny`` level instead of treating summarization,
    titling, and routing as a reason to bypass backend safety controls.

    A positive ``timeout`` bounds launch and response together, including
    backend startup. Without one, the call runs until completion or cancel.

    Return ``None`` when the backend executable is missing and an empty
    string when it runs without producing an agent response.
    """
    from . import supervision, workspace

    effort = workspace.get_summary_reasoning_effort(workspace_path)

    async def launch_and_drain() -> str | None:
        from . import execution_state
        with execution_state.suspended_run():
            try:
                process = await backend.launch(
                    workspace_path, prompt, model, approval="deny", compaction=True,
                    effort=effort,
                )
            except FileNotFoundError:
                log.log(missing_level, missing_executable_message, backend.executable)
                return None
            except (OSError, RuntimeError) as error:
                log.error("%s could not start: %s", label, error)
                return ""
            supervision.attach_process(process)
            return await drain_llm_subprocess(process, backend, label, log=log)

    async def supervised_call() -> str | None:
        for attempt in range(2):
            ticket = supervision.new_operation(
                workspace_path, "internal", details=(
                    f"role={label} backend={getattr(backend, 'name', type(backend).__name__)} "
                    f"model={model or 'default'}"
                ),
            )
            with supervision.operation_scope(ticket):
                if ticket is None:
                    return await launch_and_drain()
                task = asyncio.create_task(launch_and_drain(), name=f"internal-worker:{label}")
                try:
                    diagnosis = await supervision.wait_owned(task, ticket)
                finally:
                    await cancel_and_settle(task)
                if diagnosis is None:
                    return task.result()
                log.warning("%s confirmed stalled; owned worker stopped (attempt %d)", label, attempt + 1)
        return ""

    if timeout is None or timeout <= 0:
        return await supervised_call()
    try:
        async with asyncio.timeout(timeout):
            return await supervised_call()
    except TimeoutError:
        # drain handles cleanup; drop partial timeout output for memory callers.
        log.warning("%s timed out after %ss (including startup)", label, timeout)
        return ""
