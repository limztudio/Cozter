"""Session management - stored in each workspace's .cozter/sessions/.

Each user has a "last session" pointer at
``.cozter/last_session.json`` so that conversations resume in the
same session across bot restarts. The router is only consulted when
that pointer is missing or stale (workspace just created, session
file deleted, user ran ``/newsession``).
"""

import json
import logging
import os
import uuid
from datetime import datetime
from typing import TypeGuard, overload

from . import workspace as workspace_mod
from .utils import take_recent_lines
from .utils import load_json_object
from .utils import normalize_string_list
from .utils import read_bytes_digest
from .utils import save_json_object
from .utils import stat_mtime_size
from .utils import validate_json_nesting

logger = logging.getLogger(__name__)

LONG_TERM_CAP = 50
# Cap each message's content in prompts.
MSG_CONTENT_MAX = 800

SESSIONS_DIR = "sessions"
LAST_SESSION_FILE = "last_session.json"


def _sessions_dir(workspace: str) -> str:
    return workspace_mod.workspace_state_path(workspace, SESSIONS_DIR)


def _is_safe_session_id(session_id: object) -> TypeGuard[str]:
    """Return whether *session_id* is safe to use as one file-name part.

    Session IDs normally come from :func:`uuid.uuid4`, but they are also
    restored from JSON state.  Do not let a corrupt or hand-edited value turn
    the session file helpers into a path traversal on either POSIX or Windows.
    """
    return (
        isinstance(session_id, str)
        and bool(session_id.strip())
        and "\x00" not in session_id
        and "/" not in session_id
        and "\\" not in session_id
        and ":" not in session_id
        and session_id not in {".", ".."}
    )


def _session_path(workspace: str, session_id: str) -> str:
    if not _is_safe_session_id(session_id):
        raise ValueError("unsafe session id")
    return workspace_mod.workspace_state_path(
        workspace, SESSIONS_DIR, f"{session_id}.json",
    )


def _last_session_path(workspace: str) -> str:
    return workspace_mod.workspace_state_path(workspace, LAST_SESSION_FILE)


def _load_last_session_map(workspace: str) -> dict:
    """Return the user_id -> session_id map for *workspace* (empty on failure).

    JSON corruption is logged and swallowed: this is a UX hint, not
    load-bearing state, so a broken file falls back to "no last session"
    rather than blocking the turn. Cached by file stamp and digest; a turn reads
    this map several times (resolve + persist + re-resolve).
    """
    path = _last_session_path(workspace)
    mtime_ns, size = stat_mtime_size(path)
    cached = _LAST_SESSION_CACHE.get(path)
    snapshot = read_bytes_digest(path)
    if (cached is not None and cached[0] == mtime_ns and cached[1] == size
            and snapshot is not None and snapshot[1] == cached[2]):
        return dict(cached[3])
    data = load_json_object(path, "last_session file", logger,
                            raw=snapshot[0] if snapshot is not None else None)
    if snapshot is not None and mtime_ns is not None:
        _LAST_SESSION_CACHE[path] = (mtime_ns, size, snapshot[1], dict(data))
    else:
        _LAST_SESSION_CACHE.pop(path, None)
    return data


_LAST_SESSION_CACHE: dict[str, tuple[int | None, int | None, str, dict]] = {}


def _save_last_session_map(workspace: str, data: dict) -> None:
    path = _last_session_path(workspace)
    save_json_object(path, data)
    _LAST_SESSION_CACHE.pop(path, None)


def get_last_session(workspace: str, user_id: int | str) -> str | None:
    """Return the session id this user was last writing into, or None."""
    session_id = _load_last_session_map(workspace).get(str(user_id))
    return session_id if _is_safe_session_id(session_id) else None


def set_last_session(
    workspace: str, user_id: int | str, session_id: str,
) -> None:
    """Record that *user_id* is now working in *session_id*."""
    if not _is_safe_session_id(session_id):
        logger.warning("Refusing to persist unsafe session id: %r", session_id)
        return
    data = _load_last_session_map(workspace)
    data[str(user_id)] = session_id
    _save_last_session_map(workspace, data)


def _safe_text(value: object, default: str = "") -> str:
    """Return a string for persisted free-text fields."""
    if isinstance(value, str):
        return value
    if value is None:
        return default
    return str(value)


def _normalize_message(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    role = value.get("role", "?")
    if not isinstance(role, str) or not role:
        role = "?"
    content = _safe_text(value.get("content"))
    return {"role": role, "content": content}


def _normalize_session_data(value: object, *, path: str = "") -> dict | None:
    """Return a crash-safe session dict, or None if identity is missing."""
    if not isinstance(value, dict):
        if path:
            logger.warning("Ignoring non-object session file: %s", path)
        return None

    session_id = value.get("id")
    if not _is_safe_session_id(session_id):
        if path:
            logger.warning("Ignoring session without safe id: %s", path)
        return None

    data = dict(value)
    name = data.get("name")
    data["name"] = name if isinstance(name, str) and name else session_id[:8]
    created = data.get("created")
    data["created"] = created if isinstance(created, str) else ""

    messages = data.get("messages", [])
    if isinstance(messages, list):
        data["messages"] = [
            msg for msg in (_normalize_message(message) for message in messages)
            if msg is not None
        ]
    else:
        data["messages"] = []

    summary = data.get("summary")
    data["summary"] = summary if isinstance(summary, str) and summary else None

    long_term = data.get("long_term", [])
    data["long_term"] = normalize_string_list(long_term, strip=False)

    data["compacted_count"] = _coerce_compacted_count(data)

    return data


def _coerce_compacted_count(data: dict) -> int:
    """Return a non-negative ``compacted_count`` from session data.

    Stored counts can be absent or malformed (hand-edited state, a partial
    write): treat any non-int, bool, or negative value as zero rather than
    letting a bogus number inflate the displayed message tally.
    """
    value = data.get("compacted_count", 0)
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        return 0
    return value


def total_message_count(data: dict) -> int:
    """Total messages in a session (compacted + currently stored)."""
    compacted_count = _coerce_compacted_count(data)
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        messages = []
    return compacted_count + len(messages)


def format_msg_line(msg: dict, cap: int | None = MSG_CONTENT_MAX) -> str:
    """Format a session message as ``Role: content``.

    Content is truncated with an ellipsis when it exceeds *cap*.
    Pass ``cap=None`` to disable truncation (used by compaction, where
    the per-call budget is large enough to afford full message text).
    """
    msg = msg if isinstance(msg, dict) else {}
    role = msg.get("role", "?")
    if not isinstance(role, str) or not role:
        role = "?"
    role = role.capitalize()
    content = _safe_text(msg.get("content"))
    if cap is not None and cap <= 0:
        # Non-positive cap: return the role label alone.
        return f"{role}:"
    if cap is not None and len(content) > cap:
        suffix = (
            f"… [truncated {len(content)} chars total;"
            " never treat this preview as full content; say PARTIAL"
            " + remainder when coverage is unclear]"
        )
        if cap <= len(suffix):
            content = content[:max(0, cap - 1)] + "…" if cap > 1 else "…"[:cap]
        else:
            content = content[:cap - len(suffix)] + suffix
    return f"{role}: {content}"


def format_context_blocks(
    data: dict, colony_items: list[str] | None = None,
) -> list[str]:
    """Render persisted conversation context in normal prompt order.

    Ordinary agent turns and compaction both use the same durable context:
    workspace-wide colony notes followed by session-scoped memory, summary,
    and recent messages. Keeping the formatting here prevents their prompt
    formats from drifting apart.
    """
    parts: list[str] = []
    if isinstance(colony_items, list) and colony_items:
        parts.append("[Colony]")
        valid_colony = [
            item for item in colony_items
            if isinstance(item, str) and item
        ]
        parts.extend(f"- {item}" for item in valid_colony)
        if not valid_colony:
            parts.pop()  # no header for an all-junk list

    long_term = data.get("long_term") or []
    if isinstance(long_term, list) and long_term:
        valid_long_term = [
            item for item in long_term
            if isinstance(item, str) and item
        ]
        if valid_long_term:
            parts.append("[Long-term Memory]")
            parts.extend(f"- {item}" for item in valid_long_term)

    summary = data.get("summary")
    if isinstance(summary, str) and summary:
        parts.append("[Session Summary]")
        parts.append(summary)

    messages = data.get("messages") or []
    if isinstance(messages, list) and messages:
        valid_messages = [message for message in messages if isinstance(message, dict)]
        if valid_messages:
            parts.append("[Recent Messages]")
            parts.extend(format_msg_line(message) for message in valid_messages)

    return parts


def take_recent_messages(
    messages: list[dict],
    budget: int,
    *,
    cap: int | None = MSG_CONTENT_MAX,
) -> list[str]:
    """Format the most recent messages that fit in *budget* chars.

    Each line is formatted via :func:`format_msg_line` with the given
    *cap*. Wrapper around :func:`utils.take_recent_lines`.
    """
    return take_recent_lines(
        messages, budget, lambda message: format_msg_line(message, cap=cap),
    )


def _load_session_path(
    path: str,
    expected_id: str,
    *,
    log_corrupt: bool,
) -> dict | None:
    """Read, normalize, and identity-check one durable session file."""
    try:
        with open(path, encoding="utf-8", buffering=65536) as file_handle:
            data = json.load(file_handle)
        validate_json_nesting(data)
    except FileNotFoundError:
        return None
    except (ValueError, OSError, RecursionError):
        if log_corrupt:
            logger.warning("Corrupt session file, ignoring: %s", path)
        return None

    data = _normalize_session_data(data, path=path)
    if data is None:
        return None
    if data["id"] != expected_id:
        logger.warning("Ignoring session with mismatched file/id: %s", path)
        return None
    return data


def list_sessions_with_data(workspace: str) -> list[dict]:
    """Return every session's full data dict, sorted by created desc.

    Skips files that don't parse as JSON or lack an ``id``. Callers
    that only need lightweight metadata can use :func:`list_sessions`,
    which projects from this result. Callers that only need the newest
    N sessions (e.g. the router) should use
    :func:`list_newest_sessions_with_data`, which parses only the newest
    files instead of every session in the workspace.
    """
    return _list_sessions_with_data(workspace, limit=None)


def list_session_memory(workspace: str) -> list[dict]:
    """Return normalized identity/name/date/memory without retaining transcripts.

    Each file still passes the same containment, JSON, and identity checks as
    a full session load. Projection happens before the next file is parsed;
    sorting preserves the full loader's created-date and directory tie order.
    """
    return _list_sessions_with_data(workspace, limit=None, memory_only=True)


def list_newest_sessions_with_data(
    workspace: str, limit: int,
) -> tuple[list[dict], int]:
    """Return (newest *limit* sessions' data, total session count).

    Files are ordered by mtime (newest first) and parsed until *limit*
    valid sessions are found; corrupt files do not hide usable older ones.
    Older sessions are counted but skipped. Falls back to directory order
    when mtimes are unavailable.
    """
    return _list_sessions_with_data(workspace, limit=limit)


@overload
def _list_sessions_with_data(
    workspace: str, limit: None, *, memory_only: bool = False,
    metadata_only: bool = False,
) -> list[dict]: ...


@overload
def _list_sessions_with_data(
    workspace: str, limit: int, *, memory_only: bool = False,
    metadata_only: bool = False,
) -> tuple[list[dict], int]: ...


def _list_sessions_with_data(
    workspace: str,
    limit: int | None,
    *,
    memory_only: bool = False,
    metadata_only: bool = False,
) -> list[dict] | tuple[list[dict], int]:
    sessions_dir = _sessions_dir(workspace)
    if not os.path.isdir(sessions_dir):
        return ([], 0) if limit is not None else []
    filenames = [filename for filename in os.listdir(sessions_dir) if filename.endswith(".json")]
    total = len(filenames)
    if limit is not None:
        if limit < 1:
            return [], total
        filenames = _newest_first(sessions_dir, filenames, total)
    out: list[dict] = []
    for filename in filenames:
        expected_id = filename[:-len(".json")]
        try:
            file_path = _session_path(workspace, expected_id)
        except ValueError:
            logger.warning("Ignoring unsafe session file: %s", filename)
            continue
        data = _load_session_path(
            file_path, expected_id, log_corrupt=False,
        )
        if data is not None:
            if memory_only:
                data = {key: data[key] for key in ("id", "name", "created", "long_term")}
            elif metadata_only:
                data = {
                    "id": data["id"],
                    "name": data.get("name", data["id"][:8]),
                    "created": data.get("created", ""),
                    "message_count": total_message_count(data),
                }
            out.append(data)
            if limit is not None and len(out) >= limit:
                break
    out.sort(key=lambda session_data: session_data.get("created", ""), reverse=True)
    if limit is not None:
        return out, total
    return out


def _newest_first(sessions_dir: str, filenames: list[str], limit: int) -> list[str]:
    """Order session files newest-first by mtime, keeping *limit* names.

    Falls back to the raw directory order when no file can be stated,
    so behavior never degrades below the previous full scan.
    """
    if limit < 1:
        return []
    stamped: list[tuple[int, str]] = []
    unavailable: list[str] = []
    for filename in filenames:
        try:
            mtime_ns = os.stat(os.path.join(sessions_dir, filename)).st_mtime_ns
        except OSError:
            # Keep unavailable names as fallbacks; one bad file keeps no recency.
            unavailable.append(filename)
        else:
            stamped.append((mtime_ns, filename))
    stamped.sort(key=lambda item: item[0], reverse=True)
    return ([filename for _, filename in stamped] + unavailable)[:limit]


def list_sessions(workspace: str) -> list[dict]:
    """Return [{id, name, created, message_count}] sorted by created desc."""
    sessions = _list_sessions_with_data(workspace, None, metadata_only=True)
    assert isinstance(sessions, list)
    return sessions


def create_session(workspace: str, name: str | None = None) -> dict:
    """Create a new session and return its metadata.

    The auto-compaction interval is read from workspace settings at
    compaction time, so it isn't stored on the session itself.
    """
    session_id = uuid.uuid4().hex[:12]
    now = datetime.now().isoformat()
    data: dict = {
        "id": session_id,
        "name": name or f"Session {now[:10]}",
        "created": now,
        "messages": [],
        "summary": None,
        "long_term": [],
        "compacted_count": 0,
    }
    save_json_object(_session_path(workspace, session_id), data)
    return data


def load_session(workspace: str, session_id: str) -> dict | None:
    if not _is_safe_session_id(session_id):
        logger.warning("Ignoring unsafe session id: %r", session_id)
        return None
    try:
        path = _session_path(workspace, session_id)
    except ValueError:
        logger.warning("Ignoring unsafe session path: %r", session_id)
        return None
    if not os.path.exists(path):
        return None
    return _load_session_path(path, session_id, log_corrupt=True)


def save_session(workspace: str, session_id: str, data: dict) -> None:
    if not _is_safe_session_id(session_id):
        logger.warning("Refusing to save unsafe session id: %r", session_id)
        return
    save_json_object(_session_path(workspace, session_id), data)


def delete_session(workspace: str, session_id: str) -> bool:
    """Remove a session file. Returns True if a file was deleted.

    Used by the scheduler to clean up the ephemeral session it spins
    up to run a scheduled command.
    """
    if not _is_safe_session_id(session_id):
        logger.warning("Refusing to delete unsafe session id: %r", session_id)
        return False
    try:
        path = _session_path(workspace, session_id)
    except ValueError:
        logger.warning("Refusing to delete unsafe session path: %r", session_id)
        return False
    try:
        os.remove(path)
        deleted = True
    except FileNotFoundError:
        deleted = False
    except OSError:
        logger.warning("Failed to delete session file: %s", path)
        return False
    from .execution_state import discard_native_conversation
    try:
        discard_native_conversation(workspace, session_id)
    except (OSError, ValueError):
        logger.warning("Failed to clean native state for session %s", session_id, exc_info=True)
    return deleted


def is_default_name(name: str | None) -> bool:
    """True if *name* still matches the auto-generated ``Session YYYY-MM-DD``.

    Used as the trigger for auto-renaming: a session whose name has
    been changed (manually or by a previous title pass) is left alone
    so we don't overwrite a meaningful title with a stale draft.
    """
    if not name:
        return True
    if not name.startswith("Session "):
        return False
    rest = name[len("Session "):]
    if len(rest) != 10:
        return False
    parts = rest.split("-")
    return (
        len(parts) == 3
        and len(parts[0]) == 4
        and all(part.isdigit() for part in parts)
    )


def set_session_name(
    workspace: str,
    session_id: str,
    name: str,
    *,
    only_if_default: bool = False,
) -> bool:
    name = name.strip() if isinstance(name, str) else ""
    if not name:
        return False
    data = load_session(workspace, session_id)
    if data is None:
        return False
    if only_if_default and not is_default_name(data.get("name")):
        return False
    data["name"] = name
    save_session(workspace, session_id, data)
    return True


def append_messages(
    workspace: str, session_id: str, messages: list[dict],
) -> int:
    """Append multiple messages in a single read+write. Returns total count."""
    data = load_session(workspace, session_id)
    if data is None:
        return 0
    data["messages"].extend(messages)
    save_session(workspace, session_id, data)
    return len(data["messages"])


def merge_partial_memory(
    retained: list[str], additions: list[str], cap: int,
) -> list[str]:
    """Append new facts within *cap* without evicting unseen retained facts.

    A partial model input cannot authorize removal of facts it never saw.
    Reserve space for retained memory before accepting generated additions;
    even pre-existing over-cap memory remains intact in this partial path.
    """
    merged = list(retained)
    seen = set(retained)
    for item in additions:
        if len(merged) >= cap:
            break
        if item and item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def set_summary(
    workspace: str,
    session_id: str,
    summary: str,
    keep_recent: int = 10,
    long_term_rewrite: list[str] | None = None,
    title: str | None = None,
    *,
    summarized_count: int,
    first_message_tail: str | None = None,
) -> None:
    """Store a compacted summary, keeping only the last *keep_recent* messages.

    long_term_rewrite, when provided, replaces the long_term list entirely.
    None means the model did not emit a rewrite block; the existing list is
    kept unchanged. The list is capped at LONG_TERM_CAP after writing.

    title, when provided and non-empty, replaces the session name. The
    compaction prompt asks the model for a short title alongside the
    summary so the user-visible name reflects the latest topic.

    summarized_count is how many messages existed (and were thus covered by
    *summary*) when the compaction snapshot was taken. Compaction runs outside
    the workspace lock, so a concurrent turn can append messages while the
    summary is being computed; trimming against the *current* length would
    drop those newer, un-summarized messages. Trimming against the snapshot
    count instead keeps everything appended since. Callers must provide the
    nonnegative snapshot count explicitly.

    first_message_tail is an internal lossless-compaction escape hatch for an
    oversized oldest message. When supplied with summarized_count=0, the
    summary covers only a bounded prefix while this replaces the same raw
    message with its unseen suffix in the one durable write.
    """
    if (
        isinstance(summarized_count, bool)
        or not isinstance(summarized_count, int)
        or summarized_count < 0
    ):
        raise ValueError("summarized_count must be a nonnegative integer")
    data = load_session(workspace, session_id)
    if data is None:
        return
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        messages = []
        data["messages"] = messages
    # keep_recent is a retain-count: negatives clamp to 0.
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int):
        keep_recent = 0
    keep_recent = max(0, keep_recent)
    basis = min(summarized_count, len(messages))
    trimmed = max(0, basis - keep_recent)
    data["compacted_count"] = data.get("compacted_count", 0) + trimmed
    data["messages"] = messages[trimmed:]
    if first_message_tail is not None and data["messages"]:
        first = data["messages"][0]
        if isinstance(first, dict):
            first["content"] = first_message_tail
    data["summary"] = summary

    if long_term_rewrite is not None:
        long_term = normalize_string_list(long_term_rewrite, strip=False)
        if len(long_term) > LONG_TERM_CAP:
            dropped = len(long_term) - LONG_TERM_CAP
            logger.warning(
                "Long-term rewrite exceeded cap (%d); "
                "dropping %d oldest item(s)",
                LONG_TERM_CAP, dropped,
            )
            long_term = long_term[-LONG_TERM_CAP:]
        data["long_term"] = long_term

    if title:
        cleaned = title.strip()
        if cleaned:
            data["name"] = cleaned

    save_session(workspace, session_id, data)
