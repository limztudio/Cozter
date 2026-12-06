"""Plugin: local Git writes for the workspace repository.

HTTP backends (llama, meta, zai, ...) have no shell outside ``full``
permission, so without this tool they can read repo state (``git_info``)
but cannot stage, commit, branch, stash, reset, merge, or tag. This
plugin exposes those local-only operations with a fixed argv the model
cannot extend: every flag is chosen here from constants, model text only
supplies validated branch/tag/ref names, commit messages, and
workspace-bounded pathspecs.

Local-only: no ``fetch``/``pull``/``push``/``remote`` here. Network sync
lives in ``git_sync`` so workspaces can reason about network and
credential use separately.
"""

from __future__ import annotations

import os
import re
from typing import Any, ClassVar

from ..base import (
    AgentTool,
    object_parameters,
    resolve_workspace_entry,
)
from ._git_common import (
    GitFailedError as _GitFailedError,
    MAX_OUTPUT_CHARS,
    clean_ref as _clean_ref,
    finish_git_output as _finish_git_output,
    finish_git_run_error as _finish_git_run_error,
    run_git as _run_git,
    summarize_git_action,
    validate_git_action,
)

_MAX_MESSAGE_CHARS = 2_000
_ACTIONS = (
    "add",
    "unstage",
    "commit",
    "checkout",
    "branch-create",
    "branch-delete",
    "branch-rename",
    "stash-push",
    "stash-pop",
    "stash-apply",
    "stash-drop",
    "reset",
    "merge",
    "rebase",
    "rebase-abort",
    "tag-create",
    "tag-delete",
    "discard",
    "clean",
)
_RESET_MODES = ("soft", "mixed", "hard")
_STASH_RE = re.compile(r"^stash@\{\d+\}$")


def _require_ref(value: object, what: str) -> str:
    cleaned, error_message = _clean_ref(value, what=what)
    if error_message is not None:
        raise ValueError(error_message)
    assert cleaned is not None
    return cleaned


def _require_message(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Error: 'message' must be a non-empty string")
    if "\x00" in value:
        raise ValueError("Error: 'message' cannot contain null bytes")
    text = value.strip()
    if len(text) > _MAX_MESSAGE_CHARS:
        raise ValueError(
            f"Error: 'message' is too long (max {_MAX_MESSAGE_CHARS} chars)"
        )
    return text


def _require_pathspecs(workspace_path: str, args: dict) -> list[str]:
    """Resolve ``paths``/``path`` inside the workspace for ``--`` use."""
    paths = args.get("paths")
    raw_paths: list[str] = (
        [
            entry.strip()
            for entry in paths
            if isinstance(entry, str) and entry.strip()
        ]
        if isinstance(paths, list)
        else []
    )
    single = args.get("path")
    if isinstance(single, str) and single.strip():
        raw_paths.append(single.strip())
    if not raw_paths:
        raise ValueError("Error: 'paths' (or 'path') must list at least one file")
    if len(raw_paths) > 100:
        raise ValueError("Error: too many paths (max 100)")
    resolved: list[str] = []
    for entry in raw_paths:
        try:
            # Git pathspecs name repository entries, including final symlinks.
            # Keep the same containment checks without staging the link target.
            resolved.append(resolve_workspace_entry(workspace_path, entry))
        except ValueError as exc:
            raise ValueError(f"Error: {exc}") from exc
    return resolved


def _has_path_args(args: dict) -> bool:
    return isinstance(args.get("paths"), list) or isinstance(args.get("path"), str)


def _append_optional_ref(argv: list[str], args: dict) -> None:
    ref = args.get("ref")
    if isinstance(ref, str) and ref.strip():
        argv.append(_require_ref(ref.strip(), what="ref"))


class GitOpsTool(AgentTool):
    name = "git_ops"
    order = 21
    max_result_chars = MAX_OUTPUT_CHARS
    description = (
        "Git local writes: add/unstage/commit/checkout/branch/stash/"
        "reset/merge/rebase/tag/discard/clean. Local-only, no network."
    )
    parameters: ClassVar[dict[str, Any]] = object_parameters(
        {
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Workspace files for add/unstage/discard/clean/stash-push.",
            },
            "path": {"type": "string"},
            "message": {"type": "string"},
            "branch": {"type": "string"},
            "new_branch": {"type": "string"},
            "tag": {"type": "string"},
            "ref": {"type": "string"},
            "stash": {"type": "string"},
            "mode": {"type": "string", "enum": list(_RESET_MODES)},
            "all": {"type": "boolean"},
            "create": {"type": "boolean", "description": "checkout: create the branch (-b)."},
            "force": {
                "type": "boolean",
                "description": "branch-delete: -D; branch-rename: -M; clean: confirm delete.",
            },
            "no_ff": {"type": "boolean"},
            "ff_only": {"type": "boolean"},
        },
        ["action"],
    )

    async def run(self, workspace_path: str, args: dict) -> str:
        try:
            action = validate_git_action(args, _ACTIONS)
            argv = self._build_argv(workspace_path, action, args)
        except ValueError as exc:
            text = str(exc)
            return text if text.startswith("Error:") else f"Error: {text}"
        try:
            stdout, stderr = await _run_git(argv, workspace_path)
        except (FileNotFoundError, TimeoutError, _GitFailedError) as exc:
            return _finish_git_run_error(action, exc)
        return _finish_git_output(stdout, stderr)

    def _build_argv(
        self, workspace_path: str, action: str, args: dict,
    ) -> list[str]:
        """Build the fixed git argv or raise ValueError for invalid arguments."""
        base: list[str] = ["git", "-C", os.path.realpath(workspace_path)]
        if action == "add":
            if args.get("all") is True:
                argv = base + ["add", "-A"]
                if _has_path_args(args):
                    argv += ["--", *_require_pathspecs(workspace_path, args)]
                return argv
            return base + ["add", "--", *_require_pathspecs(workspace_path, args)]
        if action == "unstage":
            return base + [
                "restore", "--staged", "--",
                *_require_pathspecs(workspace_path, args),
            ]
        if action == "commit":
            argv = base + ["commit", "-m", _require_message(args.get("message"))]
            if args.get("all") is True:
                argv.append("-a")
            return argv
        if action == "checkout":
            branch = _require_ref(args.get("branch"), what="branch")
            if args.get("create") is True:
                argv = base + ["checkout", "-b", branch]
                _append_optional_ref(argv, args)
                return argv
            # Keep the branch-only form a revision: without the separator a
            # missing branch matching a tracked filename becomes a path checkout.
            return base + ["checkout", branch, "--"]
        if action == "branch-create":
            branch = _require_ref(args.get("branch"), what="branch")
            argv = base + ["branch", branch]
            _append_optional_ref(argv, args)
            return argv
        if action == "branch-delete":
            branch = _require_ref(args.get("branch"), what="branch")
            flag = "-D" if args.get("force") is True else "-d"
            return base + ["branch", flag, branch]
        if action == "branch-rename":
            old = _require_ref(args.get("branch"), what="branch")
            new = _require_ref(args.get("new_branch"), what="new_branch")
            flag = "-M" if args.get("force") is True else "-m"
            return base + ["branch", flag, old, new]
        if action == "stash-push":
            argv = base + ["stash", "push"]
            message = args.get("message")
            if isinstance(message, str) and message.strip():
                argv += ["-m", _require_message(message)]
            if _has_path_args(args):
                argv += ["--", *_require_pathspecs(workspace_path, args)]
            return argv
        if action in ("stash-pop", "stash-apply", "stash-drop"):
            verb = action.split("-", 1)[1]
            argv = base + ["stash", verb]
            stash = args.get("stash")
            if isinstance(stash, str) and stash.strip():
                name = stash.strip()
                if not _STASH_RE.match(name):
                    raise ValueError(
                        f"Error: invalid stash {name!r} (want stash@{{N}})"
                    )
                argv.append(name)
            return argv
        if action == "reset":
            mode = args.get("mode")
            if mode is None:
                mode = "mixed"
            if not isinstance(mode, str) or mode not in _RESET_MODES:
                raise ValueError(
                    f"Error: 'mode' must be one of {', '.join(_RESET_MODES)}"
                )
            ref = args.get("ref")
            if ref is None or (isinstance(ref, str) and not ref.strip()):
                ref_name = "HEAD"
            else:
                ref_name = _require_ref(ref, what="ref")
            if _has_path_args(args):
                return base + [
                    "reset", ref_name, "--",
                    *_require_pathspecs(workspace_path, args),
                ]
            return base + ["reset", f"--{mode}", ref_name]
        if action == "merge":
            branch = _require_ref(args.get("branch"), what="branch")
            ff_only = args.get("ff_only") is True
            no_ff = args.get("no_ff") is True
            if ff_only and no_ff:
                raise ValueError(
                    "Error: 'ff_only' and 'no_ff' are mutually exclusive"
                )
            argv = base + ["merge"]
            if ff_only:
                argv.append("--ff-only")
            elif no_ff:
                argv.append("--no-ff")
            argv.append(branch)
            return argv
        if action == "rebase":
            upstream, error_message = _clean_ref(args.get("branch"), what="branch")
            if error_message is not None:
                upstream = _require_ref(args.get("ref"), what="ref")
            assert upstream is not None
            return base + ["rebase", upstream]
        if action == "rebase-abort":
            return base + ["rebase", "--abort"]
        if action == "tag-create":
            tag = _require_ref(args.get("tag"), what="tag")
            message = args.get("message")
            argv = base + ["tag"]
            if isinstance(message, str) and message.strip():
                argv += ["-a", tag, "-m", _require_message(message)]
            else:
                argv.append(tag)
            _append_optional_ref(argv, args)
            return argv
        if action == "tag-delete":
            return base + ["tag", "-d", _require_ref(args.get("tag"), what="tag")]
        if action == "discard":
            return base + [
                "restore", "--source=HEAD", "--staged", "--worktree",
                "--", *_require_pathspecs(workspace_path, args),
            ]
        if action == "clean":
            if args.get("force") is not True:
                raise ValueError(
                    "Error: 'clean' deletes untracked files; pass force=true to confirm"
                )
            argv = base + ["clean", "-fd"]
            if args.get("all") is True:
                return argv
            if _has_path_args(args):
                argv += ["--", *_require_pathspecs(workspace_path, args)]
                return argv
            raise ValueError(
                "Error: 'clean' needs paths or all=true so it never wipes blindly"
            )
        raise ValueError(f"Error: unknown action {action!r}")

    def summarize(self, args: dict) -> str:
        return summarize_git_action(args, "branch", "tag")


if __name__ == "__main__":
    GitOpsTool.run_as_script()
