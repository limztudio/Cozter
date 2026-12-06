"""Base interface for agent tools and helpers shared across tools."""

from __future__ import annotations

import asyncio
import errno
import html
import fnmatch
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from typing import Any, ClassVar

import ipaddress
import re
import socket
import urllib.parse

from ..utils import clip_status_value, close_subprocess_pipe, contextvar_scope, is_path_within
from . import _http_types

_MAX_FETCH_BYTES = 5 * 1024 * 1024
_GIT_DISCOVERY_MAX_BYTES = 32 * 1024 * 1024
_GIT_DISCOVERY_TIMEOUT_SECONDS = 10
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
HTTP_USER_AGENT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 compatible; CozterAgent/1.0; +https://local"
    )
}
DISCOVERY_SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".cozter",
    ".codex",
})


class AgentTool(ABC):
    """One tool an agent backend can invoke.

    Backend-agnostic: any agent loop (llama-server, OpenAI, Mistral,
    Gemini, Claude API, etc.) can drive these tools. The tools only
    need a workspace path and an args dict; nothing about how the
    model emitted the call leaks into them.

    Subclasses must define:
      - ``name``: identifier the model uses to call the tool.
      - ``description``: model-facing tool description.
      - ``parameters``: JSON-Schema dict for tool arguments.
      - ``run(workspace_path, args)``: async, returns the result string
        the model will read back.

    Subclasses may optionally set:
      - ``file_action``: one of ``"write"``, ``"edit"``, ``"delete"`` if
        the call should surface as a file-status event in the UI.
      - ``order``: integer for the tool-list ordering sent to the model.
        Lower comes first; ties broken alphabetically by ``name``.
        Defaults to 100.
      - ``requires_full_permission``: whether an HTTP agent must be in
        ``full`` mode before this tool can be exposed or executed. Use this
        for tools that can escape Cozter's workspace-bounded safety model
        (for example, a direct host shell). Defaults to ``False``.
      - ``parallel_safe``: opt into bounded parallel tool waves only when
        every supported action is an independent read-only operation. The
        default is ``False``; tools with writes, state-changing commands, or
        mixed actions must leave it false. This never changes permissions.
      - ``max_result_chars``: requested HTTP tool-result character budget,
        defaulting to 4,000. The dispatcher validates and caps overrides;
        tools should still bound their own reads and mark any truncation.
      - ``summarize(args)``: one-line status-display formatter. The
        default returns just the tool name.

    Every concrete subclass auto-registers itself in
    ``AgentTool.registry`` at class-definition time, so adding a new
    tool only requires dropping a new file in this package - no edits
    to ``__init__.py`` or any backend module are needed.
    """

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    parameters: ClassVar[dict[str, Any]] = {}
    file_action: ClassVar[str | None] = None
    order: ClassVar[int] = 100
    requires_full_permission: ClassVar[bool] = False
    parallel_safe: ClassVar[bool] = False
    max_result_chars: ClassVar[int] = 4_000

    is_plugin: bool = False

    registry: ClassVar[list[AgentTool]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls.run, "__isabstractmethod__", False):
            return
        instance = cls()
        AgentTool.registry[:] = [
            tool for tool in AgentTool.registry if tool.name != instance.name
        ]
        AgentTool.registry.append(instance)

    @property
    def schema(self) -> dict[str, Any]:
        """Return the inner ``function`` dict for OpenAI tool definitions."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    @abstractmethod
    async def run(self, workspace_path: str, args: dict) -> str:
        """Execute the tool and return a string the model can read."""

    def summarize(self, _args: dict) -> str:
        """One-line summary for the agent's status display."""
        return self.name

    @classmethod
    def run_as_script(cls) -> None:
        """Entry point for bash-mode invocation (CLI-backend plugins).

        Reads JSON args from ``sys.argv[1]`` (defaults to ``"{}"``),
        runs the tool against the current working directory (which the
        CLI subprocess already sets to the workspace via ``cwd=`` or
        ``-C``), and prints the result to stdout. Errors go to stderr
        with a non-zero exit code.

        ``--help`` or ``-h`` prints the argument schema without executing
        the tool or touching workspace state.

        A plugin file at ``agent_tools/plugins/<name>.py`` becomes
        invocable as ``python -m Cozter.agent_tools.plugins.<name>``
        by ending the file with::

            if __name__ == "__main__":
                MyTool.run_as_script()
        """
        import asyncio
        import json

        # UTF-8 for CLI backends; locale breaks on Unicode paths.
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(encoding="utf-8", errors=getattr(stream, "errors", None))

        raw = sys.argv[1] if len(sys.argv) > 1 else "{}"
        if raw in ("--help", "-h"):
            # CLI backends can discover exact argument choices/ranges in one
            # cheap call instead of guessing or loading the plugin source.
            print(json.dumps({
                "name": cls.name, "description": cls.description,
                "parameters": cls.parameters,
                "parallel_safe": cls.parallel_safe is True,
                "max_result_chars": cls.max_result_chars,
            }, ensure_ascii=False, indent=2))
            return
        try:
            args = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            print(f"Error: invalid JSON args: {exc}", file=sys.stderr)
            sys.exit(2)
        if not isinstance(args, dict):
            print(
                "Error: JSON args must be an object",
                file=sys.stderr,
            )
            sys.exit(2)
        tool = cls()
        try:
            result = asyncio.run(tool.run(os.getcwd(), args))
        except Exception as exc:
            print(f"Error: tool {cls.__name__} failed: {exc}", file=sys.stderr)
            sys.exit(1)
        print(result)


_TOOL_PERMISSION: ContextVar[str] = ContextVar("tool_permission", default="auto")


def get_tool_permission() -> str:
    """Return the trusted mode of the current tool call, bounded by default."""
    return _TOOL_PERMISSION.get()


@contextmanager
def tool_permission_scope(approval: str) -> Iterator[None]:
    """Apply dispatcher permission to this call without changing plugin APIs.

    Task-local context prevents concurrent full and bounded calls from
    sharing privileges. Worker threads inherit it via ``asyncio.to_thread``;
    spawned processes must receive the mode explicitly. Model arguments
    never select this scope.
    """
    with contextvar_scope(_TOOL_PERMISSION, approval):
        yield


def resolve_workspace_entry(workspace: str, path: str) -> str:
    """Return a checked absolute path without dereferencing its endpoint.

    ``path`` may be relative to the workspace root or an absolute path
    inside or, in full mode, outside it. Bounded modes require both its
    lexical spelling and its current resolved target to stay under the
    workspace root. Returning the lexical endpoint is
    important for operations on a final symlink: deleting or moving
    ``link.txt`` must affect the link itself, not its target. Intermediate
    symlinks remain resolved by the OS when the returned path is used.
    """
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError("path must be a non-empty string without null bytes")
    resolved_workspace = os.path.realpath(workspace)
    candidate = os.path.abspath(
        path if os.path.isabs(path) else os.path.join(resolved_workspace, path)
    )
    if get_tool_permission() == "full":
        return candidate
    try:
        lexical_inside = os.path.normcase(
            os.path.commonpath((candidate, resolved_workspace)),
        ) == os.path.normcase(resolved_workspace)
    except (OSError, ValueError):
        lexical_inside = False
    if not lexical_inside or not is_path_within(candidate, resolved_workspace):
        raise ValueError(f"path escapes workspace: {path}")
    return candidate


def resolve_inside_workspace(workspace: str, path: str) -> str:
    """Resolve a tool path under the current permission mode.

    Most file-content tools deliberately follow a final symlink after
    checking workspace containment in bounded modes. Full calls may follow
    links and paths outside the workspace. Path-entry operations
    such as move and delete should instead use
    :func:`resolve_workspace_entry` to preserve the final link.
    """
    return os.path.realpath(resolve_workspace_entry(workspace, path))


def coerce_int_arg(
    value: object,
    *,
    default: int,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Return an int argument clamped to the provided bounds."""
    try:
        if isinstance(value, bool):
            raise TypeError("bool is not an int arg")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integral float is not an int arg")
        number = int(value)  # type: ignore[arg-type, call-overload]
    except (TypeError, ValueError, OverflowError):
        number = default
    number = max(minimum, number)
    if maximum is not None:
        number = min(number, maximum)
    return number


def utf8_byte_limit_exceeded(
    text: str,
    limit: int,
    *,
    restore_crlf: bool = False,
) -> bool:
    """Return whether encoded *text* would exceed *limit* bytes.

    Counts incrementally (no large encoded copy). With *restore_crlf*, a
    lone LF counts as the CRLF the atomic writer will restore.
    """
    # Every character needs at least one byte. Reject huge arguments before
    # scanning them; encode only small chunks for the remaining exact count.
    if len(text) > limit:
        return bool(text)
    used = 0
    previous_cr = False
    for index in range(0, len(text), 4096):
        chunk = text[index:index + 4096]
        # Match the former codepoint count for lone JSON surrogates. The
        # strict file writer still reports unencodable content separately.
        used += len(chunk.encode("utf-8", errors="surrogatepass"))
        if restore_crlf:
            used += chunk.count("\n") - chunk.count("\r\n")
            if previous_cr and chunk.startswith("\n"):
                used -= 1
            previous_cr = chunk.endswith("\r")
        if used > limit:
            return True
    return False


def require_nonempty_string_arg(
    args: dict,
    key: str,
    *,
    strip: bool = False,
) -> tuple[str | None, str | None]:
    """Return a required string argument, or a model-facing error."""
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        return None, f"Error: '{key}' must be a non-empty string"
    return value.strip() if strip else value, None


def ensure_parent_dir(path: str) -> None:
    """Create the containing directory for *path*, if any."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def object_parameters(
    properties: dict[str, Any],
    required: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Return a JSON-Schema object parameter declaration."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
    }


def source_destination_parameters() -> dict[str, Any]:
    """Return the common schema for tools that move data between paths."""
    return object_parameters(
        {
            "source": {"type": "string"},
            "destination": {"type": "string"},
        },
        ["source", "destination"],
    )


def path_parameters() -> dict[str, Any]:
    """Return the common schema for tools that operate on one path."""
    return object_parameters(
        {
            "path": path_property(),
        },
        ["path"],
    )


def path_property(description: str | None = None) -> dict[str, Any]:
    """Return a fresh JSON-Schema property for one workspace path."""
    schema: dict[str, Any] = {"type": "string"}
    if description:
        schema["description"] = description
    return schema


def replacement_properties() -> dict[str, Any]:
    """Return the common replacement fields for the edit tools.

    A fresh mapping on every call keeps each tool's JSON schema independent:
    tool loaders or plugin code can safely inspect or augment one without
    altering another.
    """
    return {
        "old_string": {"type": "string"},
        "new_string": {"type": "string"},
        "replace_all": {
            "type": "boolean",
            "description": "true = all, else unique.",
        },
    }


def path_replacement_parameters() -> dict[str, Any]:
    """Return the shared schema for a file path and one text replacement.

    Like :func:`replacement_properties`, this builds a fresh nested mapping
    for each caller so a tool or plugin can safely augment its schema without
    mutating another tool's definition.
    """
    return object_parameters(
        {
            "path": path_property(),
            **replacement_properties(),
        },
        ["path", "old_string", "new_string"],
    )


def no_clobber_result(raw_destination: str) -> str:
    """Shared no-clobber refusal for the copy/move transfer tools."""
    return f"Destination already exists: {raw_destination}"


def resolve_tool_path(
    workspace: str, raw_path: object, *, default: str = ".",
) -> tuple[str | None, str, str]:
    """Resolve a ``path`` tool arg or return a model-facing error triple.

    Returns ``(target, raw, error)``: on success *error* is ``""`` and
    *target* holds the resolved path; on failure *target* is None and
    *error* holds the ``Error: ...`` string. Covers the identical
    resolve blocks in the list_dir/make_dir/grep/multi_edit tools so
    their type-check and error wording cannot drift apart.
    """
    raw = raw_path if isinstance(raw_path, str) else default
    try:
        return resolve_inside_workspace(workspace, raw), raw, ""
    except ValueError as exc:
        return None, raw, f"Error: {exc}"


def prepare_source_destination(
    workspace: str,
    args: dict,
    *,
    file_action: str | None = None,
    preserve_final_symlinks: bool = False,
) -> tuple[str, str, str, str] | str:
    """Return validated transfer paths or a model-facing preflight error."""
    raw_source = args.get("source", "")
    raw_destination = args.get("destination", "")
    resolver = (
        resolve_workspace_entry
        if preserve_final_symlinks else resolve_inside_workspace
    )
    try:
        source_path = resolver(workspace, raw_source)
        destination_path = resolver(workspace, raw_destination)
    except (ValueError, OSError) as exc:
        return f"Error: {exc}"
    exists = os.path.lexists if preserve_final_symlinks else os.path.exists
    if not exists(source_path):
        return f"Source not found: {raw_source}"
    if file_action is not None and not os.path.isfile(source_path):
        return f"Not a file (refusing to {file_action}): {raw_source}"
    if exists(destination_path):
        return no_clobber_result(raw_destination)
    return raw_source, raw_destination, source_path, destination_path


def summarize_path(action: str, args: dict, default: str = "?") -> str:
    return f"{action}: {clip_status_value(args.get('path', default))}"


def truncate_with_marker(text: str, max_chars: int, hint: str) -> str:
    """Clip *text* to *max_chars* with a visible PARTIAL + remainder marker.

    One shared implementation for the tool-preview truncation blocks in
    ``agent_tools/__init__``, ``builtin/web_fetch``, shared git output,
    ``plugins/http_request``, and ``plugins/memory`` so their wording and
    edge behavior (tiny budgets that fit only the ellipsis) cannot drift
    apart. *hint* is per-tool paging advice, e.g.
    ``"use read_file offset/limit ..."``.
    """
    if len(text) <= max_chars:
        return text
    suffix = (
        f"\n… [truncated, {len(text)} chars total; {hint};"
        " never treat this preview as full content;"
        " say PARTIAL + remainder when coverage is unclear]"
    )
    if max_chars <= len(suffix):
        return (
            text[:max(0, max_chars - 1)] + "…"
            if max_chars > 1 else "…"[:max_chars]
        )
    return text[:max_chars - len(suffix)] + suffix


def summarize_path_pair(action: str, args: dict) -> str:
    return (
        f"{action}: {clip_status_value(args.get('source', '?'))}"
        f" -> {clip_status_value(args.get('destination', '?'))}"
    )


def summarize_arg(
    action: str,
    args: dict,
    key: str,
    *,
    max_chars: int = 200,
    default: str = "",
) -> str:
    value = args.get(key, default)
    if not isinstance(value, str):
        value = str(value)
    if len(value) <= max_chars:
        return f"{action}: {value}"
    marker = "… [clipped]"
    if max_chars <= len(marker):
        return f"{action}: {value[:max(0, max_chars - 1)]}…" if max_chars > 1 else f"{action}: {'…'[:max_chars]}"
    return f"{action}: {value[:max_chars - len(marker)]}{marker}"


def iter_workspace_files(
    workspace: str,
    root: str,
    pattern: str = "**/*",
    *,
    discovery_pattern: str | None = None,
    sort_entries: bool = False,
    source_files: list[str] | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Yield files under *root* that match *pattern*.

    Returns ``(absolute_path, display_path, root_relative_path)``; display
    paths are workspace-relative for local entries and absolute otherwise.
    Common generated/cache directories are pruned unless the pattern
    explicitly names that directory segment. ``discovery_pattern`` preserves
    those explicit names when a caller strips a literal search prefix.
    ``sort_entries`` gives paged callers a stable directory/file traversal
    while preserving the ordering of unpaged internal callers.
    """
    resolved_workspace = os.path.realpath(workspace)
    resolved_root = os.path.realpath(root)
    normalized_workspace = os.path.normcase(resolved_workspace)
    normalized_root = os.path.normcase(resolved_root)
    skip_dirs = _discovery_skip_dirs(
        pattern if discovery_pattern is None else discovery_pattern,
    )
    full_access = get_tool_permission() == "full"
    pattern_parts = _glob_segments(pattern or "**/*")
    if source_files is not None:
        entries = sorted(source_files, key=_discovery_order) if sort_entries else source_files
        for relative in entries:
            parts = _glob_segments(relative)
            if (
                any(part in skip_dirs for part in parts[:-1])
                or not _match_glob_parts(pattern_parts, parts)
            ):
                continue
            file_path = os.path.join(resolved_root, relative)
            try:
                if (
                    os.path.normcase(
                        os.path.commonpath((os.path.abspath(file_path), resolved_root)),
                    ) != normalized_root
                    or not os.path.lexists(file_path)
                    or os.path.isdir(file_path)
                    or (
                        not full_access
                        and os.path.normcase(
                            os.path.commonpath((os.path.realpath(file_path), resolved_workspace)),
                        ) != normalized_workspace
                    )
                ):
                    continue
            except (OSError, ValueError):
                continue
            display = os.path.relpath(file_path, resolved_workspace).replace(os.sep, "/")
            yield file_path, display, relative.replace(os.sep, "/")
        return
    if "**" in pattern_parts:
        directory_prefix = pattern_parts[:pattern_parts.index("**")]
        max_directory_depth = None
    else:
        # Backslash-only names collapse to zero segments on POSIX.
        filename_depth = 1 if os.sep == "\\" else 0
        max_directory_depth = max(0, len(pattern_parts) - filename_depth)
        directory_prefix = pattern_parts[:max_directory_depth]

    for dirpath, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [dirname for dirname in dirnames if dirname not in skip_dirs]
        # Prune directories that cannot match a nonrecursive depth.
        if directory_prefix or max_directory_depth is not None:
            directory_relative = os.path.relpath(dirpath, resolved_root)
            directory_depth = (
                0 if directory_relative == "."
                else len(_glob_segments(directory_relative))
            )
            if (
                max_directory_depth is not None
                and directory_depth >= max_directory_depth
                and os.sep == "\\"
            ):
                dirnames.clear()
            elif (
                directory_depth < len(directory_prefix)
                or max_directory_depth is not None
            ):
                dirnames[:] = [
                    dirname for dirname in dirnames
                    if _discovery_directory_matches(
                        dirname, directory_depth, directory_prefix,
                        max_directory_depth,
                    )
                ]
        if sort_entries:
            dirnames.sort()
        for filename in sorted(filenames) if sort_entries else filenames:
            file_path = os.path.join(dirpath, filename)
            root_relative = os.path.relpath(file_path, resolved_root).replace(os.sep, "/")
            if not _match_glob_parts(pattern_parts, _glob_segments(root_relative)):
                continue
            if not full_access:
                try:
                    if os.path.normcase(
                        os.path.commonpath((os.path.realpath(file_path), resolved_workspace)),
                    ) != normalized_workspace:
                        continue
                except (OSError, ValueError):
                    continue
            # Lexical display containment, independent of the link target.
            try:
                lexical_inside = os.path.normcase(
                    os.path.commonpath((file_path, resolved_workspace)),
                ) == normalized_workspace
            except (OSError, ValueError):
                lexical_inside = False
            workspace_relative = (
                os.path.relpath(file_path, resolved_workspace)
                if lexical_inside else file_path
            ).replace(os.sep, "/")
            yield file_path, workspace_relative, root_relative


def _discovery_order(relative: str) -> tuple[tuple[int, str], ...]:
    parts = relative.replace("\\", "/").split("/")
    return tuple((1, part) for part in parts[:-1]) + ((0, parts[-1]),)


async def git_discovery_files(
    workspace: str, root: str, pattern: str,
) -> list[str] | None:
    """Use Git's current files for broad root searches; keep explicit paths open."""
    resolved_workspace = os.path.realpath(workspace)
    if (
        os.path.normcase(os.path.realpath(root)) != os.path.normcase(resolved_workspace)
        or not os.path.exists(os.path.join(resolved_workspace, ".git"))
    ):
        return None
    parts = _glob_segments(pattern)
    if (
        not parts
        or any(part not in ("*", "**") for part in parts[:-1])
        or not any(character in parts[-1] for character in "*?[")
    ):
        return None
    git = shutil.which("git")
    if git is None:
        return None

    async def create() -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            git, "-c", "core.fsmonitor=false", "-C", resolved_workspace,
            "ls-files", "--cached", "--others",
            "--exclude-standard", "-z",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    async def cleanup() -> None:
        while not launch.done():
            await asyncio.wait((launch,))
        if launch.cancelled() or launch.exception() is not None:
            return
        process = launch.result()
        if process.returncode is None:
            with suppress(OSError):
                process.kill()
        close_subprocess_pipe(process, 1)
        await process.wait()

    launch = asyncio.create_task(create())
    cancelled: asyncio.CancelledError | None = None
    try:
        async with asyncio.timeout(_GIT_DISCOVERY_TIMEOUT_SECONDS):
            await asyncio.wait((launch,))
            process = launch.result()
            assert process.stdout is not None
            output = bytearray()
            while chunk := await process.stdout.read(65536):
                output.extend(chunk)
                if len(output) > _GIT_DISCOVERY_MAX_BYTES:
                    raise ValueError("Git inventory exceeds the discovery budget")
            if await process.wait():
                raise OSError("Git inventory failed")
        return list(dict.fromkeys(os.fsdecode(path) for path in bytes(output).split(b"\0") if path))
    except (OSError, ValueError, TimeoutError):
        return None
    except asyncio.CancelledError as exc:
        cancelled = exc
        raise
    finally:
        settlement = asyncio.create_task(cleanup())
        interrupted: asyncio.CancelledError | None = None
        while not settlement.done():
            try:
                await asyncio.wait((settlement,))
            except asyncio.CancelledError as exc:
                interrupted = exc
        settlement.result()
        if interrupted is not None and cancelled is None:
            raise interrupted


def _discovery_directory_matches(
    name: str, depth: int, prefix: list[str], max_depth: int | None,
) -> bool:
    """Keep normalized directory components that can still match a file."""
    parts = _glob_segments(name)
    if max_depth is not None and depth + len(parts) > max_depth:
        return False
    return all(
        fnmatch.fnmatchcase(part, prefix[depth + index])
        for index, part in enumerate(parts)
        if depth + index < len(prefix)
    )


def _discovery_skip_dirs(pattern: str) -> set[str]:
    explicit_segments = set(_glob_segments(pattern))
    return {
        dirname for dirname in DISCOVERY_SKIP_DIRS
        if dirname not in explicit_segments
    }


def _glob_segments(pattern: str) -> list[str]:
    normalized = pattern.replace("\\", "/")
    return [
        part for part in normalized.split("/")
        if part not in ("", ".")
    ]


def _match_glob_parts(pattern_parts: list[str], path_parts: list[str]) -> bool:
    """Match path segments iteratively, with constant auxiliary space.

    ``**`` consumes any number of whole segments. Remember the latest such
    segment and extend it when the following literal/wildcard does not match.
    This avoids both recursive stack limits and caching a matrix of equivalent
    globstar branches; ordinary patterns still take one pass over the path.
    """
    pattern_index = path_index = 0
    globstar_index = -1
    globstar_end = 0
    while path_index < len(path_parts):
        if (
            pattern_index < len(pattern_parts)
            and pattern_parts[pattern_index] == "**"
        ):
            globstar_index = pattern_index
            globstar_end = path_index
            pattern_index += 1
        elif (
            pattern_index < len(pattern_parts)
            and fnmatch.fnmatchcase(
                path_parts[path_index], pattern_parts[pattern_index],
            )
        ):
            pattern_index += 1
            path_index += 1
        elif globstar_index >= 0:
            globstar_end += 1
            path_index = globstar_end
            pattern_index = globstar_index + 1
        else:
            return False
    return all(
        pattern_parts[index] == "**"
        for index in range(pattern_index, len(pattern_parts))
    )


def validate_replacement_strings(
    old: object, new: object,
) -> tuple[str, str] | str:
    """Validate edit-tool replacement args.

    Returns ``(old, new)`` on success, otherwise a model-facing error
    message without a leading ``Error:`` prefix.
    """
    if not isinstance(old, str) or not isinstance(new, str):
        return "old_string and new_string must be strings"
    if old == "":
        return "'old_string' must not be empty"
    if old == new:
        return "old_string and new_string are identical; nothing to change"
    return old, new


def apply_string_replacement(
    content: str,
    old: str,
    new: str,
    *,
    replace_all: bool,
) -> tuple[str, int, int]:
    """Apply a validated string replacement and return updated/count/done."""
    count = content.count(old)
    if count == 0 or (count > 1 and not replace_all):
        return content, count, 0
    replacements = count if replace_all else 1
    return content.replace(old, new, replacements), count, replacements


_MAX_EDIT_FILE_BYTES = 5 * 1024 * 1024


def _edit_file_too_large_error() -> str:
    """Return the shared model-facing error for oversized edit targets."""
    return (
        "file is too large to edit "
        f"(maximum {_MAX_EDIT_FILE_BYTES:,} bytes)"
    )


def read_text_for_edit(path: str) -> tuple[str, bool] | str:
    """Read a UTF-8 text file for in-place editing.

    Returns ``(text, uses_crlf)`` with CRLF normalized to LF so match
    strings still match; refuses binary/oversize files (a rewrite would
    corrupt untouched bytes).
    """
    try:
        with open(path, "rb") as file_handle:
            if os.fstat(file_handle.fileno()).st_size > _MAX_EDIT_FILE_BYTES:
                return _edit_file_too_large_error()
            # stat() races growth: bound the read.
            raw = file_handle.read(_MAX_EDIT_FILE_BYTES + 1)
    except OSError as exc:
        return f"could not read file: {exc}"
    if len(raw) > _MAX_EDIT_FILE_BYTES:
        return _edit_file_too_large_error()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return (
            "file is not valid UTF-8 (binary or another encoding); refusing"
            " to edit it because rewriting would corrupt its bytes"
        )
    uses_crlf = "\r\n" in text
    if uses_crlf:
        text = text.replace("\r\n", "\n")
    return text, uses_crlf


def _restore_text_newlines(text: str, *, uses_crlf: bool) -> str:
    """Restore CRLF safely after an edit normalized the original file.

    Normalize tool-supplied CRLF first so inserted ``\\r\\n`` never becomes
    ``\\r\\r\\n``.
    """
    if not uses_crlf:
        return text
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def write_text_after_edit(path: str, text: str, *, uses_crlf: bool) -> None:
    """Atomically replace text at *path*, restoring its newline convention.

    Writes to a temp file in the target dir and replaces only after flush,
    so failures leave the old source intact. ``newline=""`` avoids platform
    newline translation; existing mode bits are preserved.
    """
    text = _restore_text_newlines(text, uses_crlf=uses_crlf)
    parent = os.path.dirname(path) or "."
    try:
        original_mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        original_mode = None
    file_descriptor, temp_path = tempfile.mkstemp(dir=parent, suffix=".tmp")
    try:
        _write_text_to_fd(file_descriptor, text)
        if original_mode is not None:
            os.chmod(temp_path, original_mode)
        os.replace(temp_path, path)
    except Exception:
        if original_mode is not None and not original_mode & stat.S_IWRITE:
            with suppress(OSError):
                os.chmod(temp_path, original_mode | stat.S_IWRITE)
        with suppress(OSError):
            os.unlink(temp_path)
        raise


def create_text_file_atomically(
    path: str, text: str, *, uses_crlf: bool,
) -> bool:
    """Create *path* only when absent, without exposing partial contents.

    The temporary file and target live in the same directory.  Linking the
    completed temporary inode to the target is an atomic no-clobber create:
    unlike ``os.replace``, it fails with :class:`FileExistsError` if another
    writer created the target after the caller's preflight check.  On a
    writable filesystem without hard-link support, an exclusive target
    reservation preserves no-clobber behavior while degrading only the
    crash-atomicity of a brand-new file. Return ``True`` when this call
    created the target and ``False`` when it already existed.
    """
    text = _restore_text_newlines(text, uses_crlf=uses_crlf)
    parent = os.path.dirname(path) or "."
    file_descriptor, temp_path = _new_text_temp_file(parent)
    try:
        _write_text_to_fd(file_descriptor, text)
        return _publish_new_file_no_clobber(temp_path, path)
    finally:
        # Target holds the inode; unlink is safe.
        with suppress(OSError):
            os.unlink(temp_path)


def _write_text_to_fd(file_descriptor: int, text: str) -> None:
    """Write and flush UTF-8 text to an owned temporary-file descriptor.

    Lone surrogates (valid JSON, unencodable UTF-8) surface as OSError so
    call sites report a model-facing message, not a codec traceback.
    """
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as file_handle:
            file_handle.write(text)
            file_handle.flush()
            os.fsync(file_handle.fileno())
    except UnicodeEncodeError as exc:
        raise OSError(f"cannot encode file content as UTF-8: {exc}") from exc


def copy_file_atomically(source_path: str, target_path: str) -> bool:
    """Copy one file to a new path without ever overwriting a concurrent file.

    Preflight ``exists()`` checks race: copy to a same-dir temp file first,
    then publish via atomic hard link (no-clobber). True only when this
    call created the target.
    """
    parent = os.path.dirname(target_path) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError:
        pass
    file_descriptor, temp_path = tempfile.mkstemp(dir=parent, suffix=".tmp")
    try:
        # Windows fsync requires a writable descriptor. Flush before copying
        # metadata, which may make a read-only source's destination read-only.
        with (
            os.fdopen(file_descriptor, "wb") as temp_file,
            open(source_path, "rb") as source_file,
        ):
            shutil.copyfileobj(source_file, temp_file)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        shutil.copystat(source_path, temp_path)
        return _publish_new_file_no_clobber(
            temp_path, target_path, preserve_metadata=True,
        )
    finally:
        with suppress(OSError):
            os.unlink(temp_path)


def _publish_new_file_no_clobber(
    temp_path: str, target_path: str, *, preserve_metadata: bool = False,
) -> bool:
    """Publish a completed temporary file only if *target_path* is vacant."""
    if (
        os.name == "nt"
        and preserve_metadata
        and not os.stat(temp_path).st_mode & stat.S_IWRITE
    ):
        # A read-only hard-linked temp cannot unlink on Windows without
        # touching the published file; rename atomically instead.
        try:
            os.rename(temp_path, target_path)
        except FileExistsError:
            return False
        finally:
            # A failed publication leaves only our unpublished temp behind.
            with suppress(OSError):
                os.chmod(temp_path, stat.S_IWRITE)
        return True
    try:
        os.link(temp_path, target_path)
    except FileExistsError:
        return False
    except OSError as exc:
        if not _hard_link_unsupported(exc):
            raise
        return _copy_to_exclusive_new_path(
            temp_path, target_path, preserve_metadata=preserve_metadata,
        )
    return True


def _new_text_temp_file(parent: str) -> tuple[int, str]:
    """Open a same-directory temp file with normal file-creation mode.

    ``tempfile.mkstemp`` intentionally forces 0600. Source files created by
    a patch historically followed ``open(..., "w")`` and therefore used
    0666 masked by the process umask, so reserve our random temporary name
    with that same mode before it becomes the final hard-linked file.
    """
    # A valid target component may already approach NAME_MAX. Including its
    # basename here would make our temporary component exceed that limit.
    prefix = ".cozter"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    for _ in range(100):
        temp_path = os.path.join(parent, f"{prefix}.{uuid.uuid4().hex}.tmp")
        try:
            return os.open(temp_path, flags, 0o666), temp_path
        except FileExistsError:
            continue
    raise FileExistsError("could not reserve a unique temporary file")


def _hard_link_unsupported(error: OSError) -> bool:
    """Whether a failed link warrants the exclusive-create fallback."""
    unsupported_errnos = {
        errno.EPERM,
        errno.EXDEV,
        errno.ENOSYS,
        errno.EOPNOTSUPP,
    }
    enotsup = getattr(errno, "ENOTSUP", None)
    if enotsup is not None:
        unsupported_errnos.add(enotsup)
    if error.errno in unsupported_errnos:
        return True
    # Hard links unsupported here; other errors raise.
    return getattr(error, "winerror", None) in {1, 50}


def _copy_to_exclusive_new_path(
    temp_path: str, path: str, *, preserve_metadata: bool = False,
) -> bool:
    """Copy a completed temp file through an atomically reserved new path.

    This fallback is for filesystems without hard links. ``O_EXCL`` keeps
    the no-clobber contract even when another process races us. A crash while
    copying can leave a partial *new* target, but can never replace another
    writer's target; an ordinary write error removes our reservation when it
    still names the same inode.
    """
    file_descriptor: int | None = None
    reserved_stat: os.stat_result | None = None
    try:
        file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError:
        return False
    try:
        reserved_stat = os.fstat(file_descriptor)
        with (
            open(temp_path, "rb") as source,
            os.fdopen(file_descriptor, "wb", closefd=True) as output,
        ):
            file_descriptor = None
            while chunk := source.read(64 * 1024):
                output.write(chunk)
            output.flush()
            if preserve_metadata:
                _copy_file_metadata_to_fd(temp_path, output.fileno())
            os.fsync(output.fileno())
        return True
    except BaseException:
        if file_descriptor is not None:
            with suppress(OSError):
                os.close(file_descriptor)
        if reserved_stat is not None:
            _unlink_if_same_file(path, reserved_stat)
        raise


def _copy_file_metadata_to_fd(source_path: str, target_fd: int) -> None:
    """Best-effort copy of standard file metadata through an open target fd.

    Fd-based ops avoid re-opening the reserved destination by name (racing
    a replacement); extended metadata stays hard-link-path-only.
    """
    source_stat = os.stat(source_path, follow_symlinks=False)
    fchmod = getattr(os, "fchmod", None)
    try:
        if fchmod is not None:
            fchmod(target_fd, stat.S_IMODE(source_stat.st_mode))
        # Windows accepts only paths here. Keep the reserved destination
        # private by skipping unsupported fd metadata operations.
        if os.utime in os.supports_fd:
            os.utime(
                target_fd,
                ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns),
            )
    except (AttributeError, OSError):
        # Bytes + no-clobber matter more than metadata here.
        return


def _unlink_if_same_file(path: str, expected: os.stat_result) -> None:
    """Remove a failed exclusive reservation only if nobody replaced it."""
    try:
        current = os.stat(path, follow_symlinks=False)
    except OSError:
        return
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        return
    with suppress(OSError):
        os.unlink(path)


def move_path_no_clobber(source_path: str, target_path: str) -> bool:
    """Move a path only when *target_path* does not already exist.

    ``os.rename`` replaces an existing target on POSIX, so the ordinary
    absence preflight performed by ``move_file`` cannot uphold its documented
    no-clobber contract when another writer creates the target in between.
    Writable regular files use an atomic hard-link publication (with the existing
    no-clobber copy fallback across filesystems); symlinks use exclusive
    symlink creation. Read-only Windows files, directories, and special files
    need the OS's native
    no-replace rename primitive, because they cannot be safely represented by
    a temporary file/link pair.

    Return ``True`` after a completed move and ``False`` only when another
    path already owns the target name.  Other errors leave the source in
    place whenever this helper can do so safely.
    """
    if os.path.islink(source_path):
        return _move_symlink_no_clobber(source_path, target_path)
    if os.path.isfile(source_path):
        return _move_regular_file_no_clobber(source_path, target_path)
    return _rename_path_no_clobber(source_path, target_path)


def _move_regular_file_no_clobber(source_path: str, target_path: str) -> bool:
    """Move a regular file without replacing a concurrent destination."""
    source_stat = os.stat(source_path, follow_symlinks=False)
    if os.name == "nt" and not source_stat.st_mode & stat.S_IWRITE:
        # Windows rename handles read-only files; hard-link publish cannot.
        return _rename_path_no_clobber(source_path, target_path)
    try:
        # Fails if another file raced into place.
        os.link(source_path, target_path, follow_symlinks=False)
        target_stat = source_stat
    except FileExistsError:
        return False
    except OSError as exc:
        if not _hard_link_unsupported(exc):
            raise
        if not copy_file_atomically(source_path, target_path):
            return False
        target_stat = os.stat(target_path, follow_symlinks=False)

    _complete_no_clobber_move(
        source_path, target_path, source_stat, target_stat,
    )
    return True


def _move_symlink_no_clobber(source_path: str, target_path: str) -> bool:
    """Move a symlink without following or overwriting either endpoint."""
    source_stat = os.stat(source_path, follow_symlinks=False)
    link_target = os.readlink(source_path)
    try:
        os.symlink(
            link_target,
            target_path,
            target_is_directory=os.path.isdir(source_path),
        )
    except FileExistsError:
        return False
    target_stat = os.stat(target_path, follow_symlinks=False)
    _complete_no_clobber_move(
        source_path, target_path, source_stat, target_stat,
    )
    return True


def _complete_no_clobber_move(
    source_path: str,
    target_path: str,
    source_stat: os.stat_result,
    target_stat: os.stat_result,
) -> None:
    """Remove a source after safe publication, or roll back only our target."""
    try:
        current_source = os.stat(source_path, follow_symlinks=False)
    except OSError as exc:
        _unlink_if_same_file(target_path, target_stat)
        raise OSError("source changed while move was in progress") from exc
    if (current_source.st_dev, current_source.st_ino) != (
        source_stat.st_dev, source_stat.st_ino,
    ):
        _unlink_if_same_file(target_path, target_stat)
        raise OSError("source changed while move was in progress")
    try:
        os.unlink(source_path)
    except OSError:
        _unlink_if_same_file(target_path, target_stat)
        raise


def _rename_unavailable_error(detail: str) -> OSError:
    """Build the no-clobber-rename-unavailable error for this platform."""
    enotsup = getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)
    return OSError(enotsup, f"atomic no-clobber rename is unavailable {detail}")


def _rename_path_no_clobber(source_path: str, target_path: str) -> bool:
    """Use a platform-native no-replace rename for supported path types."""
    if os.name == "nt":
        # Windows rename fails if the destination exists.
        try:
            os.rename(source_path, target_path)
        except FileExistsError:
            return False
        return True
    if sys.platform.startswith("linux"):
        return _linux_rename_no_replace(source_path, target_path)
    raise _rename_unavailable_error("for this path type")


def _linux_rename_no_replace(source_path: str, target_path: str) -> bool:
    """Call Linux ``renameat2(..., RENAME_NOREPLACE)`` through libc."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (AttributeError, OSError) as exc:
        raise _rename_unavailable_error("on this system") from exc
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    if renameat2(
        -100, os.fsencode(source_path), -100, os.fsencode(target_path), 1,
    ) == 0:
        return True
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        return False
    enotsup = getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)
    if error in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, enotsup}:
        raise _rename_unavailable_error("for this filesystem")
    raise OSError(error, os.strerror(error), target_path)


async def read_bounded_text(
    response: _http_types.ClientResponse,
) -> tuple[str, bool]:
    """Read up to MAX_FETCH_BYTES; return ``(text, truncated)``.

    *truncated* marks a PARTIAL preview so callers never pass a silent cut.
    """
    chunks: list[bytes] = []
    remaining = _MAX_FETCH_BYTES
    truncated = False
    while remaining:
        chunk = await response.content.read(min(64 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
        if remaining <= 0:
            extra = await response.content.read(1)
            if extra:
                truncated = True
            break

    body_bytes = b"".join(chunks)
    encoding = response.charset or "utf-8"
    try:
        return body_bytes.decode(encoding, errors="replace"), truncated
    except LookupError:
        return body_bytes.decode("utf-8", errors="replace"), truncated


def with_fetch_cap_marker(text: str, capped: bool) -> str:
    """Append the shared fetch-cap PARTIAL footer when capped.

    Keeps web_fetch/http_request wording in sync; unchanged when False.
    """
    if not capped:
        return text
    return text + (
        "\n… [fetch capped at 5 MB — preview only, not full"
        " coverage; narrow the request; say PARTIAL + remainder"
        " when coverage is unclear]"
    )


@asynccontextmanager
async def open_http_response(
    url: str,
    *,
    allow_redirects: bool = True,
    timeout: int | float | None = None,
) -> AsyncIterator[_http_types.ClientResponse]:
    """Open one HTTP request with shared web-tool client settings.

    Requests run until completion or cancellation. A caller may explicitly
    request a positive operation ``timeout``; 0/None leaves it unbounded.
    """
    aiohttp = _http_types.aiohttp
    client_timeout = aiohttp.ClientTimeout(
        total=timeout if timeout is not None and timeout > 0 else None,
    )
    async with (
        aiohttp.ClientSession(headers=HTTP_USER_AGENT_HEADERS) as session,
        session.get(
            url,
            allow_redirects=allow_redirects,
            timeout=client_timeout,
        ) as response,
    ):
        yield response


_HOST_LABEL_RE = re.compile(
    r"[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?"
)


class NonPublicAddressError(OSError):
    """Raised when a request hostname resolves outside the public internet."""


def is_public_ip(value: str) -> bool:
    """Return whether *value* is a globally routable, public IP address."""
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False

    if isinstance(address, ipaddress.IPv6Address):
        if (
            address.scope_id
            or address.sixtofour is not None
            or address.teredo is not None
        ):
            return False
        if address.ipv4_mapped is not None:
            return is_public_ip(str(address.ipv4_mapped))

    return (
        address.is_global
        and not address.is_loopback
        and not address.is_private
        and not address.is_link_local
        and not address.is_reserved
        and not address.is_multicast
        and not address.is_unspecified
    )


def _is_valid_host(host: str) -> bool:
    """Check URL-host syntax without performing a DNS lookup."""
    if (
        not host
        or "%" in host
        or any(char.isspace() or ord(char) < 32 for char in host)
    ):
        return False

    try:
        ipaddress.ip_address(host)
    except ValueError:
        if ":" in host:  # valid only inside an IPv6 literal.
            return False
        try:
            ascii_host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return False
        if ascii_host.endswith("."):
            ascii_host = ascii_host[:-1]
        if not ascii_host or len(ascii_host) > 253:
            return False
        return all(
            _HOST_LABEL_RE.fullmatch(label) is not None
            for label in ascii_host.split(".")
        )
    return True


def validate_public_url(url: str) -> str | None:
    """Return a model-facing error unless *url* is a safe public target."""
    if not isinstance(url, str):
        return "Error: only http:// and https:// URLs are allowed"
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return "Error: invalid URL host"

    if parsed.scheme not in ("http", "https"):
        return "Error: only http:// and https:// URLs are allowed"
    if parsed.username is not None or parsed.password is not None:
        return "Error: URL credentials are not allowed"
    if host is None or not _is_valid_host(host):
        return "Error: invalid URL host"

    # aiohttp skips resolvers for numeric hosts.
    default_port = 443 if parsed.scheme == "https" else 80
    try:
        ipaddress.ip_address(host)
    except ValueError:
        numeric_host = host.encode("idna").decode("ascii")
    else:
        numeric_host = host
    try:
        numeric_answers = socket.getaddrinfo(
            numeric_host,
            port if port is not None else default_port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_NUMERICHOST,
        )
    except (OSError, UnicodeError):
        return None

    for answer in numeric_answers:
        address = answer[4][0]
        if not isinstance(address, str) or not is_public_ip(address):
            return "Error: URL host must be a publicly routable address"
    return None


class _PublicHttpPool:
    """Lazy connections owned by one HTTP worker, without shared sessions.

    Each tool call gets its own cookies, headers and response contexts. Only
    already checked sockets are reusable; each new connection still resolves
    through PublicResolver with the connector's DNS cache disabled.
    """

    def __init__(self) -> None:
        self._resolver: _http_types.PublicResolver | None = None
        self._connector: _http_types.TCPConnector | None = None
        self._closed = False

    def connector(self) -> _http_types.TCPConnector:
        if self._closed:
            raise RuntimeError("The owning HTTP worker has finished")
        if self._connector is None:
            self._resolver = _http_types.PublicResolver()
            self._connector = _http_types.aiohttp.TCPConnector(
                resolver=self._resolver,
                use_dns_cache=False,
                limit=8,
                limit_per_host=4,
            )
        return self._connector

    async def close(self) -> None:
        self._closed = True
        try:
            if self._connector is not None:
                await self._connector.close()
        finally:
            if self._resolver is not None:
                await self._resolver.close()


_PUBLIC_HTTP_POOL: ContextVar[_PublicHttpPool | None] = ContextVar(
    "public_http_pool", default=None,
)


@asynccontextmanager
async def public_http_pool_scope() -> AsyncIterator[None]:
    """Give one worker its own lazy connection pool and settle its cleanup.

    Always create a distinct owner, even when another worker's context was
    inherited. Task-local borrowing therefore never crosses worker, workspace
    or model runs. No resolver or connector is allocated unless a tool uses
    the public HTTP helper.
    """
    pool = _PublicHttpPool()
    token = _PUBLIC_HTTP_POOL.set(pool)
    try:
        yield
    finally:
        _PUBLIC_HTTP_POOL.reset(token)
        cleanup = asyncio.create_task(pool.close(), name="close-public-http-pool")
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        cleanup.result()
        if cancelled:
            raise asyncio.CancelledError


@asynccontextmanager
async def open_public_http_session() -> AsyncIterator[_http_types.ClientSession]:
    """Open an isolated session, borrowing only its worker's checked sockets."""
    aiohttp = _http_types.aiohttp
    pool = _PUBLIC_HTTP_POOL.get()
    if pool is not None:
        async with aiohttp.ClientSession(
            headers=HTTP_USER_AGENT_HEADERS,
            connector=pool.connector(),
            connector_owner=False,
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=None),
        ) as session:
            yield session
        return

    # CLI plugins and callers outside a worker retain the original one-call
    # lifetime, including their independently owned resolver and connector.
    resolver = _http_types.PublicResolver()
    connector = aiohttp.TCPConnector(
        resolver=resolver,
        use_dns_cache=False,
    )
    try:
        async with aiohttp.ClientSession(
            headers=HTTP_USER_AGENT_HEADERS,
            connector=connector,
            trust_env=False,
            # Override the library's implicit 300s request deadline.
            timeout=aiohttp.ClientTimeout(total=None),
        ) as session:
            yield session
    finally:
        await resolver.close()


_HTML_RAW_TEXT_TAGS = frozenset({"script", "style"})
_HTML_TAG_WHITESPACE = frozenset(" \t\n\r\f")


def _is_html_tag_start(value: str, index: int) -> bool:
    """Return whether ``value[index:]`` begins a conventional HTML tag."""
    index += 1
    if index < len(value) and value[index] == "/":
        index += 1
    if index >= len(value):
        return False
    character = value[index]
    return "A" <= character <= "Z" or "a" <= character <= "z"


def scan_html_tag_end(value: str, index: int) -> int | None:
    """Return the index after an unquoted '>', or ``None`` if absent."""
    quote = ""
    while index < len(value):
        character = value[index]
        if quote:
            if character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
        elif character == ">":
            return index + 1
        index += 1
    return None


def _scan_html_markup(
    value: str,
    index: int,
) -> tuple[str, bool, bool, int] | None:
    """Parse markup at *index*, returning tag, close/self-close flags, and end.

    The scanner deliberately only recognizes conventional tag starts.  It is
    tolerant of malformed attributes, but returns ``None`` for unfinished
    markup so callers can retain it as visible text instead of rescanning the
    same suffix.
    """
    assert value[index] == "<"
    length = len(value)

    if value.startswith("<!--", index):
        end = value.find("-->", index + 4)
        if end < 0:
            return None
        return "", False, False, end + 3

    marker = index + 1
    if marker < length and value[marker] in "!?":
        markup_end = scan_html_tag_end(value, marker + 1)
        if markup_end is None:
            return None
        return "", False, False, markup_end

    is_end_tag = marker < length and value[marker] == "/"
    if is_end_tag:
        marker += 1
    if marker >= length:
        return None

    character = value[marker]
    if not ("A" <= character <= "Z" or "a" <= character <= "z"):
        return None

    name_start = marker
    while (
        marker < length
        and value[marker] not in _HTML_TAG_WHITESPACE
        and value[marker] not in "/>"
    ):
        marker += 1
    tag = value[name_start:marker].lower()

    markup_end = scan_html_tag_end(value, marker)
    if markup_end is None:
        return None

    before_end = markup_end - 2
    while before_end >= marker and value[before_end] in _HTML_TAG_WHITESPACE:
        before_end -= 1
    is_self_closing = not is_end_tag and value[before_end] == "/"
    return tag, is_end_tag, is_self_closing, markup_end


def _skip_html_raw_text(value: str, index: int, tag: str) -> int:
    """Return the first position after a matching raw-text closing tag.

    ``script`` and ``style`` contents are raw text, so tags inside them must
    not be parsed.  This scans forward exactly once and treats an unfinished
    closing tag as the end of the document, keeping malformed input bounded.
    """
    length = len(value)
    tag_length = len(tag)
    while index < length:
        close_index = value.find("</", index)
        if close_index < 0 or close_index + tag_length + 2 > length:
            return length
        if value[close_index + 2:close_index + tag_length + 2].lower() == tag:
            name_end = close_index + tag_length + 2
            if (
                name_end == length
                or value[name_end] in _HTML_TAG_WHITESPACE
                or value[name_end] in "/>"
            ):
                end = scan_html_tag_end(value, name_end)
                return end if end is not None else length
        index = close_index + 2
    return length


def html_to_text(value: str) -> str:
    """Convert HTML to readable text with a single-pass, non-regex scanner."""
    if not isinstance(value, str):
        return ""
    parts: list[str] = []
    index = 0
    length = len(value)
    while index < length:
        if value[index] != "<":
            next_markup = value.find("<", index)
            if next_markup < 0:
                parts.append(value[index:])
                break
            parts.append(value[index:next_markup])
            index = next_markup
            continue

        if not _is_html_tag_start(value, index) and not (
            index + 1 < length and value[index + 1] in "!?"
        ):
            parts.append("<")
            index += 1
            continue

        markup = _scan_html_markup(value, index)
        if markup is None:
            parts.append(value[index:])
            break

        tag, is_end_tag, is_self_closing, index = markup
        parts.append(" ")
        if (
            not is_end_tag
            and not is_self_closing
            and tag in _HTML_RAW_TEXT_TAGS
        ):
            index = _skip_html_raw_text(value, index, tag)
            parts.append(" ")

    return " ".join(html.unescape("".join(parts)).split())
