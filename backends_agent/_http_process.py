"""Process adapter and error mapper for in-process HTTP agent loops."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable

import aiohttp

from ..utils import HTTP_EVENT_LINE_MAX_BYTES, await_cancelled, mark_http_event_stream

logger = logging.getLogger(__name__)


class HttpAgentProcess:
    """Process-like adapter for in-process HTTP agent loops (stdout, kill, wait)."""

    pid: int = -1

    def __init__(self, label: str) -> None:
        """*label* is used only in the crash log message."""
        self._label = label
        self.stdout: asyncio.StreamReader = asyncio.StreamReader()
        mark_http_event_stream(self.stdout)
        self.stderr: asyncio.StreamReader = asyncio.StreamReader()
        self.stderr.feed_eof()
        self.returncode: int | None = None
        self._task: asyncio.Task | None = None

    def emit(self, event: dict) -> None:
        """Emit complete bounded JSON, preserving Unicode and escaped controls."""
        try:
            line = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        except UnicodeEncodeError:
            # Keep lone surrogates escaped instead of failing UTF-8.
            line = (json.dumps(event, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > HTTP_EVENT_LINE_MAX_BYTES:
            raise RuntimeError("HTTP agent event exceeded the 32 MiB transport limit")
        self.stdout.feed_data(line)

    def kill(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def wait(self) -> int:
        if self._task is not None:
            await await_cancelled(self._task)
        return self.returncode if self.returncode is not None else 0

    def start(self, coroutine: Awaitable[None]) -> None:
        async def _driver() -> None:
            try:
                await coroutine
                self.returncode = 0
            except asyncio.CancelledError:
                self.returncode = 130
                raise
            except RuntimeError as exc:
                logger.warning("%s: %s", self._label, exc)
                self.returncode = 1
                self._emit_error(str(exc))
            except Exception as exc:
                logger.exception("%s loop crashed", self._label)
                self.returncode = 1
                self._emit_error(str(exc))

        def _finalize(task: asyncio.Task[None]) -> None:
            # Send EOF even if cancelled before _driver runs.
            if task.cancelled():
                if inspect.iscoroutine(coroutine):
                    coroutine.close()
                elif isinstance(coroutine, asyncio.Future):
                    coroutine.cancel()
                if self.returncode is None:
                    self.returncode = 130
            self.stdout.feed_eof()

        self._task = asyncio.create_task(_driver())
        self._task.add_done_callback(_finalize)

    def _emit_error(self, message: str) -> None:
        try:
            self.emit({"type": "error", "message": message})
        except RuntimeError:
            self.emit({"type": "error", "message": "Error message exceeded transport limit"})


@contextlib.asynccontextmanager
async def http_error_translator(
    label: str,
) -> AsyncIterator[None]:
    """Turn aiohttp errors into clear RuntimeError messages for *label*."""
    try:
        yield
    except aiohttp.ClientConnectorError as exc:
        raise RuntimeError(
            f"{label} is unreachable - check the service is up and"
            " the network/VPN is reachable"
        ) from exc
    except (
        aiohttp.ServerDisconnectedError,
        aiohttp.ClientPayloadError,
    ) as exc:
        raise RuntimeError(
            f"{label} dropped the connection mid-response"
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError(
            f"{label} request timed out: {exc}"
        ) from exc
    except aiohttp.ClientError as exc:
        raise RuntimeError(f"{label} request failed: {exc}") from exc
