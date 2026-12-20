"""Backend abstract base class and shared data types."""

import asyncio
import base64
import json
import os
import re
import shutil
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from ..execution_state import ExecutionRecord, record_missing_native_session
from ..utils import (
    clip_status_value,
    clip_text,
    json_digest,
)

MODEL_CATALOG_TTL_SEC = 60.0
_DETACHED_UNSUPPORTED_SUFFIX = "does not support detached tasks"
# CLI probe timeouts (copilot/HTTP use their own).
CLI_MODEL_DISCOVERY_TIMEOUT_SEC = 15
MAX_COMPLETED_WORK = 4096


class NativeSessionUnavailableError(Exception):
    """Raised when an exact native session is missing before a run starts."""

    def __init__(self, backend_name: str, native_session_id: str) -> None:
        self.backend_name = backend_name
        self.native_session_id = native_session_id
        super().__init__(f"{backend_name} exact native session {native_session_id} is unavailable")


WHOLE_SCOPE_RULE = (
    "Whole-scope: all/entire/every/whole = list every target first,"
    " do each, re-check leftovers; never sample; never claim done"
    " with work left — say PARTIAL + remainder."
)
DOC_FOLLOWING_RULE = (
    "Doc-following: told to follow a file/doc/standard = enumerate"
    " every rule/section first (read fully via offset+grep), apply each,"
    " never stop after first/last few."
)
PROGRESS_RULE = (
    "Progress is tool status (Thinking... preview, done/total may grow);"
    " notify DONE only when everything is done."
)
SHELL_INPUT_RULE = (
    "Shell tools run without human input. On Windows, run PowerShell scripts with"
    " -NoProfile -NonInteractive so an unexpected prompt fails instead of waiting."
    " Inspect and fix the cause; never answer hidden confirmations automatically."
    " Remove-Item can prompt for nonempty directories without -Recurse even with"
    " -Force or -ErrorAction SilentlyContinue. Do not add recursive deletion just"
    " to unblock a command. Verify exact cleanup scope and preserve existing logs"
    " and crash evidence before any authorized cleanup."
)
VISION_RULE = (
    "Photo uploads: the prompt carries the saved path plus verified"
    " dimensions/format/size. On vision backends the image pixels also"
    " ride as a native image part — look at them and answer what is in"
    " the picture. On text-only backends there are no pixels: say what"
    " tools verified and ask the user to describe the content instead"
    " of guessing."
)

# Curated fallback model spec.
FallbackModelSpec = tuple[str, tuple[str, ...], int]

# Match npm Windows shim to run Node directly without cmd.exe.
_NPM_NODE_SHIM_TARGET_RE = re.compile(
    r'^endLocal & goto #_undefined_# 2>NUL \|\| title %COMSPEC% & '
    r'"%_prog%"\s+"%dp0%\\(?P<script>node_modules\\[^"\r\n]+)"\s+%\*\s*\Z',
    re.IGNORECASE | re.MULTILINE,
)
_MAX_NPM_SHIM_BYTES = 16 * 1024
_NPM_NODE_SHIM_HEADER = (
    "@echo off", "goto start", ":find_dp0", "set dp0=%~dp0", "exit /b",
    ":start", "setlocal", "call :find_dp0", 'if exist "%dp0%\\node.exe" (',
    'set "_prog=%dp0%\\node.exe"', ") else (", 'set "_prog=node"',
    "set pathext=%pathext:;.js;=;%", ")",
)


def _npm_node_shim_prefix(path: str) -> list[str] | None:
    """Resolve an npm Node ``.cmd`` shim to its direct node + script argv prefix."""
    try:
        with open(path, "rb") as shim_file:
            raw = shim_file.read(_MAX_NPM_SHIM_BYTES + 1)
        if len(raw) > _MAX_NPM_SHIM_BYTES:
            return None
        shim = raw.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    match = _NPM_NODE_SHIM_TARGET_RE.search(shim)
    if match is None:
        return None
    header = tuple(
        line.strip().casefold() for line in shim[:match.start()].splitlines()
        if line.strip()
    )
    if header != _NPM_NODE_SHIM_HEADER:
        return None
    relative_script = match.group("script")
    if "%" in relative_script or ".." in relative_script.split("\\"):
        return None
    if not relative_script.casefold().endswith((".js", ".cjs", ".mjs")):
        return None
    shim_dir = os.path.dirname(os.path.abspath(path))
    script = os.path.join(shim_dir, relative_script.replace("\\", os.sep))
    if not os.path.isfile(script):
        return None
    bundled_node = os.path.join(shim_dir, "node.exe")
    node = bundled_node if os.path.isfile(bundled_node) else shutil.which("node")
    return [node, script] if node else None


def resolve_executable_prefix(name: str) -> list[str] | None:
    """Resolve *name* to a launch argv prefix (unwrap npm shims / ``cmd.exe`` on Windows)."""
    found = shutil.which(name)
    if found is None:
        return None
    if sys.platform == "win32" and found.lower().endswith((".cmd", ".bat")):
        return _npm_node_shim_prefix(found) or ["cmd.exe", "/c", found]
    return [found]


def executable_command(name: str) -> list[str]:
    """Return a launch argv prefix, falling back to subprocess lookup."""
    return resolve_executable_prefix(name) or [name]


def effort_band(percent: int, levels: tuple[str, ...]) -> str | None:
    """Map 0-100 effort to a level name, reserving the top level for 100."""
    if percent <= 0 or not levels:
        return None
    if percent >= 100:
        return levels[-1]
    if len(levels) == 1:
        return None
    level_index = min(percent * len(levels) // 100, len(levels) - 2)
    return levels[level_index]


def fresh_model_catalog(
    models: tuple[str, ...] | None,
    expires_at: float,
    *,
    now: float | None = None,
) -> tuple[str, ...] | None:
    """Return *models* if cached and unexpired, else None."""
    current = time.monotonic() if now is None else now
    if models is not None and current < expires_at:
        return models
    return None


def fallback_model_tables(
    specs: tuple[FallbackModelSpec, ...],
) -> tuple[
    tuple[str, ...],
    dict[str, tuple[str, ...]],
    dict[str, int],
]:
    """Project curated ``(model, efforts, window)`` rows into lookup tables."""
    models = tuple(model for model, _efforts, _window in specs)
    efforts = {
        model: model_efforts for model, model_efforts, _window in specs
    }
    windows = {model: window for model, _efforts, window in specs}
    return models, efforts, windows


class CachedModelCatalog:
    """Thread-safe TTL cache for a backend's live model catalog."""

    _model_catalog_ttl_sec = MODEL_CATALOG_TTL_SEC

    def __init__(self) -> None:
        self._cached_models: tuple[str, ...] | None = None
        self._cached_models_key: object = None
        self._catalog_expires_at = 0.0
        self._models_lock = threading.Lock()

    def _model_catalog_key(self) -> object:
        """Return the endpoint identity used by this catalog."""
        return None

    def invalidate_model_catalog(self, workspace_path: str | None = None) -> None:
        """Discard catalog metadata without touching native conversations."""
        with self._models_lock:
            self._cached_models = None
            self._catalog_expires_at = 0.0

    def _fetch_models(self) -> tuple[str, ...]:
        """Return this provider's current model catalog."""
        raise NotImplementedError

    def _live_model_catalog(self) -> tuple[str, ...]:
        """Return the cached catalog, refreshing it after the shared TTL."""
        with self._models_lock:
            for _attempt in range(2):
                key = self._model_catalog_key()
                cached = fresh_model_catalog(
                    self._cached_models, self._catalog_expires_at,
                )
                if cached is not None and self._cached_models_key == key:
                    return cached
                models = self._fetch_models()
                if self._model_catalog_key() != key:
                    self._cached_models = None
                    self._catalog_expires_at = 0.0
                    continue
                self._cached_models = models
                self._cached_models_key = key
                self._catalog_expires_at = (
                    time.monotonic() + self._model_catalog_ttl_sec
                )
                return models
            return ()


class ProcessResourceMap:
    """Map a live process object to its temp path (keyed by ``id()`` to avoid PID reuse)."""

    def __init__(self) -> None:
        self._items: dict[int, str] = {}
        self._lock = threading.Lock()

    def remember(self, process: object, path: str) -> None:
        with self._lock:
            self._items[id(process)] = path

    def pop(self, process: object) -> str | None:
        with self._lock:
            return self._items.pop(id(process), None)


VISION_MAX_IMAGE_BYTES = 4 * 1024 * 1024
VISION_MIME_TYPES_BY_EXTENSION = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
VISION_MAX_IMAGES_PER_TURN = 4
_ATTACHMENT_SAVED_WORD_RE = re.compile("attachment saved to:", re.IGNORECASE)


def _attachment_saved_relative_paths(prompt: str) -> Iterator[str]:
    """Yield relative paths from ``[... attachment saved to: <path>]`` markers."""
    start = 0
    while (end := prompt.find("]", start)) >= 0:
        last_nonspace = end - 1
        while last_nonspace >= start and prompt[last_nonspace].isspace():
            last_nonspace -= 1
        last_newline = prompt.rfind("\n", start, last_nonspace + 1)
        first_open = -1
        cursor = start
        chosen_open = -1
        chosen_start = end
        for keyword in _ATTACHMENT_SAVED_WORD_RE.finditer(prompt, start, end):
            newline = prompt.rfind("\n", cursor, keyword.start())
            if newline >= 0:
                first_open = prompt.find("[", newline + 1, keyword.start())
            elif first_open < 0:
                first_open = prompt.find("[", cursor, keyword.start())
            cursor = keyword.end()
            if chosen_open >= 0 and first_open != chosen_open:
                break
            if first_open < 0:
                continue
            path_start = keyword.end()
            if path_start > last_nonspace:
                # Require a non-LF char when only whitespace follows.
                if not any(prompt[index] != "\n" for index in range(path_start, end)):
                    continue
                path_start = end
            else:
                while prompt[path_start].isspace():
                    path_start += 1
                if last_newline >= path_start:
                    continue
            chosen_open = first_open
            chosen_start = path_start
        if chosen_open >= 0 and chosen_start <= last_nonspace:
            yield prompt[chosen_start:last_nonspace + 1]
        start = end + 1


def attachment_image_paths(
    prompt: str, workspace_path: str,
) -> list[str]:
    """Return valid in-workspace image paths referenced in *prompt*."""
    if not isinstance(prompt, str) or "attachment saved to:" not in prompt.casefold():
        return []
    seen: set[str] = set()
    found: list[str] = []
    seen_targets: set[str] = set()
    try:
        root = os.path.realpath(workspace_path)
    except OSError:
        return []
    for relative_path in _attachment_saved_relative_paths(prompt):
        if not relative_path or relative_path in seen:
            continue
        seen.add(relative_path)
        if os.path.splitext(relative_path)[1].lower() not in VISION_MIME_TYPES_BY_EXTENSION:
            continue
        try:
            candidate = os.path.realpath(os.path.join(workspace_path, relative_path))
            target_key = os.path.normcase(candidate)
            if target_key in seen_targets:
                continue
            if os.path.normcase(os.path.commonpath([candidate, root])) != os.path.normcase(root):
                continue
            if not os.path.isfile(candidate):
                continue
            if os.path.getsize(candidate) > VISION_MAX_IMAGE_BYTES:
                continue
        except (OSError, ValueError):
            continue
        seen_targets.add(target_key)
        found.append(candidate)
        if len(found) >= VISION_MAX_IMAGES_PER_TURN:
            break
    return found


def vision_image_url_parts(image_paths: list[str]) -> list[dict]:
    """Build OpenAI-style image_url parts for *image_paths*, skipping junk."""
    parts: list[dict] = []
    for path in image_paths:
        if not isinstance(path, str) or not path:
            continue
        mime = VISION_MIME_TYPES_BY_EXTENSION.get(os.path.splitext(path)[1].lower())
        if mime is None:
            continue
        try:
            if os.path.getsize(path) > VISION_MAX_IMAGE_BYTES:
                continue
            with open(path, "rb") as handle:
                raw = handle.read(VISION_MAX_IMAGE_BYTES + 1)
            if len(raw) > VISION_MAX_IMAGE_BYTES:
                continue
        except OSError:
            continue
        encoded = base64.b64encode(raw).decode("ascii")
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        })
    return parts


def grok_prompt_json(prompt: str, image_paths: list[str]) -> str:
    """Build Grok's ACP content blocks for a JSON prompt file."""
    content: list[dict] = [{"type": "text", "text": prompt}]
    for part in vision_image_url_parts(image_paths):
        url = part.get("image_url", {}).get("url", "")
        mime, separator, encoded = url.removeprefix("data:").partition(";base64,")
        if separator:
            content.append({"type": "image", "data": encoded, "mimeType": mime})
    return json.dumps(content)


@dataclass
class ChatEvent:
    """An event produced during an agent turn."""
    kind: str
    content: str


@dataclass(frozen=True)
class DetachedTaskRef:
    """A provider-owned task that can outlive the foreground turn."""
    backend_name: str
    task_id: str


@dataclass(frozen=True)
class DetachedTaskRequest:
    """A durable task an agent asks Cozter to start after replying."""
    prompt: str


@dataclass(frozen=True)
class DetachedTaskStatus:
    """Latest state reported by a provider-owned detached task."""
    state: str
    waiting_for: str = ""


NO_RESPONSE_TEXT = "(no response)"


ContinuationReason = Literal["worker_budget", "tool_budget", "judge_limit", "prerequisite"]


class ContinuationReport(TypedDict):
    """Worker evidence retained separately from the final reply excerpt."""

    instruction: str
    report: str


class ContinuationCheckpoint(TypedDict):
    """Bounded, JSON-compatible progress for resuming the same request."""

    reason: str
    request: str
    request_truncated: bool
    accepted_additions: list[str]
    accepted_additions_truncated: bool
    reports: list[ContinuationReport]
    pending: list[str]
    latest_draft: str
    last_activity: str
    streamed_output: str
    truncated: bool


@dataclass
class AgentResult:
    """Collected output, events, errors, and state from one agent run."""
    events: list[ChatEvent] = field(default_factory=list)
    text: str = ""
    error: str | None = None
    # Backend-shaped usage dict; None when unreported.
    usage: dict | None = None
    # Background jobs still running; saved in ledger.
    detached_tasks: list[DetachedTaskRef] = field(default_factory=list)
    # Requests to launch provider tasks post-stream.
    detached_task_requests: list[DetachedTaskRequest] = field(
        default_factory=list,
    )
    session_id: str | None = None
    detached_task_tool_use_ids: set[str] = field(
        default_factory=set, repr=False,
    )
    # Work left after hitting a turn limit.
    continue_instruction: str = ""
    # Marks stopped-at-limit runs as resumable, unlike hard errors.
    continuation_reason: ContinuationReason | None = None
    continuation_checkpoint: ContinuationCheckpoint | None = None
    # None for raw runs; only done checks set a bool.
    completion_verified: bool | None = None
    # Streamed CLI can require terminal result before trusting draft.
    terminal_result_received: bool = False
    # A missing fix stays open; never mark it done or gated.
    blocked_reason: str = ""
    completed_work: set[str] = field(default_factory=set, repr=False)


def record_completed_work(result: AgentResult, operation: str, target: object) -> None:
    """Remember a completed operation by its input, independent of IDs and output."""
    if len(result.completed_work) < MAX_COMPLETED_WORK:
        result.completed_work.add(json_digest([operation, target]))


def append_text_result(result: AgentResult, text: str) -> None:
    """Record text as the latest agent reply and emit a text event."""
    result.text = text
    result.events.append(ChatEvent(kind="text", content=text))


def append_detached_task(
    result: AgentResult, backend_name: str, task_id: str,
) -> None:
    """Record one discovered detached task exactly once on *result*."""
    task_id = task_id.strip()
    if not task_id:
        return
    ref = DetachedTaskRef(backend_name=backend_name, task_id=task_id)
    if ref not in result.detached_tasks:
        result.detached_tasks.append(ref)


def append_detached_task_request(result: AgentResult, prompt: str) -> None:
    """Record one agent-requested detached task exactly once on *result*."""
    prompt = prompt.strip()
    if not prompt:
        return
    request = DetachedTaskRequest(prompt=prompt)
    if request not in result.detached_task_requests:
        result.detached_task_requests.append(request)


def normalize_error_message(message: object) -> str:
    """Return a non-blank string error message (fallback: ``"Unknown error"``)."""
    if isinstance(message, str) and message.strip():
        return message
    return "Unknown error"


def set_error_result(
    result: AgentResult,
    message: object,
    *,
    display_text: str | None = None,
) -> None:
    """Record a normalized error and emit its user-facing text event."""
    error_message = normalize_error_message(message)
    result.error = error_message
    append_text_result(result, display_text or f"Error: {error_message}")


def record_backend_error(result: AgentResult, message: object) -> None:
    """Store *message* on ``result.error`` without overwriting already streamed reply text."""
    if result.text:
        result.error = normalize_error_message(message)
    else:
        set_error_result(result, message)


def record_error_event(event: dict, result: AgentResult) -> bool:
    """Handle a ``{\"type\": \"error\"}`` event if present; return True if handled."""
    if not isinstance(event, dict):
        return False
    if event.get("type") != "error":
        return False
    record_backend_error(result, event.get("message"))
    return True


def terminal_result_text(event: dict) -> str | None:
    """Return Messages-style terminal ``result`` text when it is usable."""
    if not isinstance(event, dict):
        return None
    if event.get("type") != "result" or event.get("is_error"):
        return None
    text = event.get("result")
    return text if isinstance(text, str) and text else None


def messages_content_texts(content: object) -> list[str] | None:
    """Return text blocks from string or list *content*, or None if invalid."""
    if isinstance(content, str):
        return [content] if content else []
    if not isinstance(content, list):
        return None
    texts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text = block.get("text")
        if isinstance(text, str) and text:
            texts.append(text)
    return texts


def extract_messages_style_agent_text(event: dict) -> str | None:
    """Return agent text from a Messages-style terminal ``result`` or assistant event."""
    if not isinstance(event, dict):
        return None
    if event.get("type") == "result":
        return terminal_result_text(event)
    if event.get("type") != "assistant":
        return None
    message = event.get("message") or {}
    if not isinstance(message, dict):
        return None
    texts = messages_content_texts(message.get("content"))
    if not texts:
        return None
    return "\n".join(texts)


def track_messages_stream_session(event: dict, event_type: object) -> None:
    """Save native activity and the session id from a Messages-style event."""
    from .. import execution_state

    record = execution_state.current_run()
    if (record is not None and event_type in ("assistant", "user")
            and not record.get("native_tools_started")):
        record.set(native_tools_started=True)
    if (event_type == "system" and event.get("subtype") == "init"
            and not event.get("parent_tool_use_id")):
        execution_state.adopt_native_session_id(event.get("session_id"))


def apply_messages_assistant_content(
    content: object,
    result: AgentResult,
    *,
    on_tool_use: Callable[[dict], None] | None = None,
) -> None:
    """Record assistant text blocks and forward ``tool_use`` blocks to *on_tool_use*."""
    if isinstance(content, str):
        if content:
            append_text_result(result, content)
        return
    if not isinstance(content, list):
        return
    texts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
                append_text_result(result, text)
        elif block_type == "tool_use" and on_tool_use is not None:
            on_tool_use(block)
    if texts:
        result.text = "\n".join(texts)


def apply_terminal_result_event(
    event: dict,
    result: AgentResult,
    *,
    error_message: object | None = None,
) -> None:
    """Apply usage, cost, error, and fallback text from a terminal ``result`` event."""
    if not isinstance(event, dict):
        return
    usage = event.get("usage")
    if isinstance(usage, dict):
        result.usage = dict(usage)
        cost = event.get("total_cost_usd")
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and cost >= 0
        ):
            result.usage["total_cost_usd"] = cost
    if event.get("is_error") or str(event.get("subtype", "")).startswith("error"):
        if error_message is None:
            error_message = event.get("error") or event.get("result")
        record_missing_native_session(event.get("result"))
        record_missing_native_session(error_message)
        errors = event.get("errors")
        if isinstance(errors, list):
            for message in errors:
                record_missing_native_session(message)
        record_backend_error(result, error_message)
        return
    text = event.get("result")
    if (
        isinstance(text, str)
        and text
        and not any(item.kind == "text" for item in result.events)
    ):
        append_text_result(result, text)


_TRUNCATED_PREVIEW_SUFFIX = "… [truncated preview — say PARTIAL + remainder]"


def truncate_status_text(text: object, *, limit: int = 200) -> str:
    """Return a clipped preview for status events."""
    return clip_text(text, limit, _TRUNCATED_PREVIEW_SUFFIX, validate_budget=True)


def native_launch_state(compaction: bool) -> tuple[ExecutionRecord | None, str | None]:
    from .. import execution_state

    record = None if compaction else execution_state.current_run()
    native_id = execution_state.native_session_id(record.get("native_session_id")) if record else None
    return record, native_id


async def save_native_launch_state(
    record: Any,
    native_id: str | None,
    **extra: object,
) -> None:
    """Persist shared native-resume launch flags on *record*."""
    if record is None:
        return
    await record.save(
        native_session_id=native_id,
        native_resume_supported=True,
        native_resume_attempted=native_id is not None,
        native_tools_started=False,
        native_resume_unavailable=False,
        **extra,
    )


def summarize_cli_tool(name: object, tool_input: object) -> str:
    """Return a compact status line for a provider CLI tool call."""
    label = name if isinstance(name, str) and name else "tool"
    if not isinstance(tool_input, dict):
        return label
    command = tool_input.get("command") or tool_input.get("cmd")
    if isinstance(command, str) and command:
        return f"$ {clip_status_value(command)}"
    path = (
        tool_input.get("path")
        or tool_input.get("file_path")
        or tool_input.get("file")
        or tool_input.get("filename")
    )
    if isinstance(path, str) and path:
        return f"{clip_status_value(label, 40)}: {clip_status_value(path)}"
    return clip_status_value(label, 40)


class Backend(ABC):
    """Base adapter for launching an agent CLI/HTTP backend and reading its events."""

    name: str = ""
    executable: str = ""  # binary name used in "CLI not found" messages
    available_models: tuple[str, ...] = ()
    allow_unverified_extra_models: bool = True
    default_model: str = ""
    default_summary_model: str = ""
    effort_levels: tuple[str, ...] = ()

    tier_models: dict[str, str] = {}

    # True = consumes TOOL_SCHEMA directly (OpenAI-shape HTTP).
    supports_typed_plugins: bool = False

    # Parallel readers share only read-only tools.
    supports_read_only_workers: bool = False
    supports_internal_calls: bool = True

    supports_plugin_prelude: bool = True

    supports_vision: bool = False

    # Provider jobs queryable after process exit.
    supports_detached_tasks: bool = False

    # CLI permission flags (HTTP backends leave None).
    permission_arg_sets: dict[str, tuple[str, ...]] | None = None

    def health_check(self) -> tuple[bool, str]:
        """Return ``(ok, detail)``; runs blocking PATH or network check off the event loop."""
        prefix = resolve_executable_prefix(self.executable)
        if prefix is None:
            return False, f"{self.executable!r} not found on PATH"
        return True, f"{self.executable} ({prefix[-1]})"

    @abstractmethod
    async def launch(
        self,
        workspace_path: str,
        prompt: str,
        model: str | None,
        approval: str,
        *,
        compaction: bool = False,
        effort: int = 0,
    ) -> asyncio.subprocess.Process:
        """Start the backend process with *prompt* (must not broaden approval when *compaction* is True)."""

    async def cleanup_process(
        self, _process: asyncio.subprocess.Process,
    ) -> None:
        """Clean up backend-owned temp resources after *_process* exits."""

    def _detached_unsupported_error(self) -> NotImplementedError:
        return NotImplementedError(
            f"{self.name or type(self).__name__} {_DETACHED_UNSUPPORTED_SUFFIX}",
        )

    async def launch_detached(
        self,
        workspace_path: str,
        prompt: str,
        model: str | None,
        approval: str,
        *,
        effort: int = 0,
    ) -> str:
        """Start a provider-owned detached task and return its identifier."""
        raise self._detached_unsupported_error()

    async def get_detached_task_status(
        self,
        workspace_path: str,
        task_id: str,
    ) -> DetachedTaskStatus | None:
        """Return a task's latest state, or None if it no longer exists."""
        raise self._detached_unsupported_error()

    async def get_detached_task_output(
        self,
        workspace_path: str,
        task_id: str,
    ) -> str:
        """Return a detached task's most recent/final output."""
        raise self._detached_unsupported_error()

    async def stop_detached_task(
        self,
        workspace_path: str,
        task_id: str,
    ) -> bool:
        """Request cancellation; True means the provider accepted it."""
        raise self._detached_unsupported_error()

    def tier_model(self, tier: str) -> str:
        """Default model for one of flexible's difficulty tiers."""
        return self.tier_models.get(tier) or self.default_model

    def available_models_for_workspace(
        self, _workspace_path: str,
    ) -> tuple[str, ...]:
        """Return models available for *workspace_path* (default: global list)."""
        return self.available_models

    def invalidate_model_catalog(self, workspace_path: str | None = None) -> None:
        """Discard cached model metadata; static catalogs need no cleanup."""

    def resolve_configured_model(self, model: str) -> str:
        """Return a safe *model* ID without blocking on network/CLI probes."""
        return model

    def resolve_configured_model_for_workspace(
        self, model: str, _workspace_path: str,
    ) -> str:
        """Resolve a stored *model* for *workspace_path* without blocking."""
        return self.resolve_configured_model(model)

    def context_window_tokens(self, _model: str | None) -> int | None:
        """Return total context window tokens for *model* from known/cached metadata, else None."""
        return None

    def convert_effort(self, percent: int) -> str | None:
        """Map 0-100 effort percentage to the backend's native effort value, or None."""
        return effort_band(percent, self.effort_levels)

    def effort_levels_for_model(
        self, _model: str | None,
    ) -> tuple[str, ...]:
        """Return the reasoning-effort vocabulary for a selected model."""
        return self.effort_levels

    def describe_effort(self, percent: int, model: str | None = None) -> str:
        """Describe the native effort request without probing the provider."""
        if percent <= 0:
            return "backend default (no override)"
        levels = self.effort_levels_for_model(model)
        native = effort_band(percent, levels)
        if native is not None:
            return native
        if not levels:
            return "backend default (no adjustable effort for this model)"
        return "backend default (no lower effort level for this model)"

    @classmethod
    def permission_args(cls, approval: str) -> list[str]:
        """Return backend-specific CLI flags for a permission mode."""
        arg_sets = cls.permission_arg_sets
        if arg_sets is None:
            raise NotImplementedError(
                "this backend does not launch a permission-aware CLI",
            )
        return list(arg_sets.get(approval, arg_sets["restricted"]))

    def append_model_effort_args(
        self,
        command: list[str],
        model: str | None,
        effort: int,
        *,
        model_flag: str = "--model",
        effort_flag: str = "--effort",
        effort_template: str = "{effort}",
        effort_levels: tuple[str, ...] | None = None,
    ) -> None:
        """Append optional model and reasoning-effort CLI arguments."""
        if model:
            command += [model_flag, model]
        native_effort = (
            effort_band(effort, effort_levels)
            if effort_levels is not None
            else self.convert_effort(effort)
        )
        if native_effort:
            command += [
                effort_flag,
                effort_template.format(effort=native_effort),
            ]

    def append_launch_options(
        self,
        command: list[str],
        model: str | None,
        effort: int,
        approval: str,
        *,
        model_flag: str = "--model",
        effort_flag: str | None = None,
        effort_template: str = "{effort}",
    ) -> None:
        """Append model, effort, and permission CLI flags before the prompt argument."""
        if effort_flag is None:
            effort_flag = getattr(self, "effort_flag", "--effort")
        self.append_model_effort_args(
            command,
            model,
            effort,
            model_flag=model_flag,
            effort_flag=effort_flag,
            effort_template=effort_template,
            effort_levels=self.effort_levels_for_model(model),
        )
        command.extend(self.permission_args(approval))

    def finalize_result(self, result: AgentResult) -> None:
        """Validate a completed stream before its reply is accepted."""

    @abstractmethod
    def parse_event(self, event: dict, result: AgentResult) -> None:
        """Mutate *result* based on a single parsed JSON event line."""

    @abstractmethod
    def extract_agent_text(self, event: dict) -> str | None:
        """Return agent reply text from *event*, or None for non-text events."""
