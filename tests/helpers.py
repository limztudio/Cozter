"""Shared fixtures and helpers for tests."""

from collections.abc import Iterator
from contextlib import contextmanager
import asyncio
import copy
import json
import os
import signal
import sys
import tempfile
import time
import uuid

from Cozter import config
from Cozter.agent_tools.base import _glob_segments, _match_glob_parts
from Cozter.backends_agent import _openai_agent as openai_agent
from Cozter.backends_bot.base import BotPlatform, MessageHandle


def native_started_event(module, native_id):
    from Cozter.backends_agent import codex, copilot

    if module is codex:
        return {"type": "thread.started", "thread_id": native_id}
    if module is copilot:
        return {"type": "session.start", "data": {"sessionId": native_id}}
    return {"type": "system", "subtype": "init", "session_id": native_id}


class BytesContent:
    """In-memory HTTP body with the bounded asynchronous read interface."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    async def read(self, limit: int) -> bytes:
        chunk, self.body = self.body[:limit], self.body[limit:]
        return chunk


class EventCaptureProcess:
    """In-memory process stub that records emitted agent events."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)


class OfflineRecord:
    """In-memory execution record that keeps a snapshot after each save."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.snapshots: list[dict] = []

    def get(self, key, default=None):
        return copy.deepcopy(self.values.get(key, default))

    async def save(self, **values) -> None:
        self.values.update(copy.deepcopy(values))
        self.snapshots.append(copy.deepcopy(self.values))


class OfflineHttpBackend(openai_agent.OpenAIChatBackend):
    """OpenAI-style backend whose endpoint is never reached."""

    name = "offline-http"

    def _chat_endpoint(self):
        return "http://offline.invalid/chat/completions"


class OfflineBot(BotPlatform):
    """No-op BotPlatform base for bot logic tests."""

    @property
    def platform_id(self) -> str:
        return "test:bot"

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def send_text(
        self, _chat_id: str, _text: str, *, rich: bool = False,
    ) -> MessageHandle | None:
        return None

    async def edit_text(
        self, _handle: MessageHandle, _text: str, *, rich: bool = False,
    ) -> None:
        return None

    async def delete_message(self, _handle: MessageHandle) -> None:
        return None

    async def send_file(self, _chat_id: str, _path: str) -> None:
        return None


async def persist_queue_entry(
    bot: BotPlatform, user_id: str, text: str, chat_id: str,
    *, ephemeral: bool = False, workspace_path: str | None = None,
) -> str:
    """Save a durable queue row directly (without going through admission)."""
    if ephemeral and workspace_path is None:
        workspace_path = await bot._current_workspace_for_turn(user_id, chat_id)
    entry_id = uuid.uuid4().hex
    entry: dict = {"id": entry_id, "text": text, "chat_id": chat_id}
    if ephemeral:
        entry["ephemeral"] = True
    if workspace_path is not None:
        entry["job"] = {"workspace_path": workspace_path}

    def stage() -> None:
        data = bot._read_queue_file()
        data.setdefault(user_id, []).append(entry)
        bot._write_queue_file(data)

    async with bot._queue_file_lock:
        await asyncio.to_thread(stage)
    return entry_id


@contextmanager
def temporary_config(body: object) -> Iterator[str]:
    """Point the runtime config reader at a temporary JSON configuration."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "config.json")
        with open(path, "w", encoding="utf-8") as file_handle:
            json.dump(body, file_handle)
        old_path = config.CONFIG_PATH
        config.CONFIG_PATH = path
        try:
            yield path
        finally:
            config.CONFIG_PATH = old_path


async def create_python_script_process(script: str) -> asyncio.subprocess.Process:
    """Start a Python child process with both output streams captured."""
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


def path_matches_glob(relative_path: str, pattern: str) -> bool:
    """Apply the discovery matcher to a path in test reference scans."""
    return _match_glob_parts(
        _glob_segments(pattern or "**/*"), _glob_segments(relative_path),
    )


async def cancel_after_delay_and_read_pid(
    task: asyncio.Task[str], pid_path: str,
) -> int:
    """Cancel a running tool after its child has had time to record its PID."""
    await asyncio.sleep(1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    with open(pid_path, encoding="utf-8") as file_handle:
        return int(file_handle.read().strip())


def process_is_running(pid: int) -> bool:
    """Return whether a process is live, treating Linux zombies as exited."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A reparented zombie can't mutate; kill(0) suffices off Linux.
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as file_handle:
            text = file_handle.read()
            end = text.rfind(")")
            fields = text[end + 1:].split() if end >= 0 else []
            return not fields or fields[0] != "Z"
    except OSError:
        return True


def wait_for_process_exit(pid: int, timeout: float = 2.0) -> bool:
    """Wait briefly for a child process to exit and report its final state."""
    deadline = time.monotonic() + timeout
    while process_is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not process_is_running(pid)


def kill_process(pid: int) -> None:
    """Best-effort test cleanup for a process which may already be gone."""
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
