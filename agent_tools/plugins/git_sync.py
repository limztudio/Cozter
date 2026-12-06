"""Plugin: Git network sync for the workspace repository.

Local reads live in ``git_info`` and local writes in ``git_ops``. This
plugin holds the three operations that touch the network (and any
configured credentials): ``fetch``, ``pull``, and ``push``, plus a
read-only ``remotes`` listing so the model can see where sync would go.

Network + credential use escapes the workspace-bounded safety model, so
this tool sets ``requires_full_permission``: HTTP agents in ``auto``
mode neither see nor run it. Local-only ``git_ops`` stays available in
``auto``; use that for add/commit/branch/stash/reset/merge/tag work.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..base import (
    AgentTool,
    object_parameters,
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

_ACTIONS = ("fetch", "pull", "push", "remotes")


class GitSyncTool(AgentTool):
    name = "git_sync"
    order = 22
    max_result_chars = MAX_OUTPUT_CHARS
    requires_full_permission = True
    description = (
        "Git network sync: fetch/pull/push/remotes. "
        "Full permission only; local writes live in git_ops."
    )
    parameters: ClassVar[dict[str, Any]] = object_parameters(
        {
            "action": {"type": "string", "enum": list(_ACTIONS)},
            "remote": {"type": "string"},
            "branch": {"type": "string"},
            "prune": {"type": "boolean"},
            "upstream": {
                "type": "boolean",
                "description": "push: set upstream (-u).",
            },
            "force": {
                "type": "boolean",
                "description": "push: --force-with-lease to confirm.",
            },
        },
        ["action"],
    )

    async def run(self, workspace_path: str, args: dict) -> str:
        try:
            action = validate_git_action(args, _ACTIONS)
        except ValueError as exc:
            return f"Error: {exc}"
        rest = self._build_argv(action, args)
        if isinstance(rest, str):
            return rest
        argv = ["git", "-C", workspace_path, *rest]
        try:
            stdout, stderr = await _run_git(argv, workspace_path)
        except (FileNotFoundError, TimeoutError, _GitFailedError) as exc:
            return _finish_git_run_error(action, exc)
        return _finish_git_output(stdout, stderr)

    def _build_argv(
        self, action: str, args: dict,
    ) -> list[str] | str:
        """Build the argv tail, or return a model-facing error string."""
        remote_raw = args.get("remote")
        branch_raw = args.get("branch")
        remote: str | None = None
        branch: str | None = None
        if isinstance(remote_raw, str) and remote_raw.strip():
            cleaned, error_message = _clean_ref(remote_raw.strip(), what="remote")
            if error_message is not None:
                return error_message
            assert cleaned is not None
            remote = cleaned
        if isinstance(branch_raw, str) and branch_raw.strip():
            cleaned, error_message = _clean_ref(branch_raw.strip(), what="branch")
            if error_message is not None:
                return error_message
            assert cleaned is not None
            branch = cleaned

        if action == "remotes":
            return ["remote", "-v"]
        if action == "fetch":
            tail: list[str] = ["fetch"]
            if args.get("prune") is True:
                tail.append("--prune")
            if remote is not None:
                tail.append(remote)
            else:
                tail.append("--all")
                if "--prune" not in tail:
                    tail.append("--prune")
            return tail
        if action == "pull":
            tail = ["pull", "--ff-only"]
            if remote is not None:
                tail.append(remote)
                if branch is not None:
                    tail.append(branch)
            elif branch is not None:
                return "Error: 'branch' needs 'remote' for pull"
            return tail
        tail = ["push"]
        if args.get("upstream") is True:
            tail.append("-u")
        if args.get("force") is True:
            # Use --force-with-lease instead of --force so moved upstream refuses push.
            tail.append("--force-with-lease")
        if remote is not None:
            tail.append(remote)
            if branch is not None:
                tail.append(branch)
        elif branch is not None:
            return "Error: 'branch' needs 'remote' for push"
        return tail

    def summarize(self, args: dict) -> str:
        return summarize_git_action(args, "remote")


if __name__ == "__main__":
    GitSyncTool.run_as_script()
