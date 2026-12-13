"""Isolated runtime tests for built-in and plugin tools."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from Cozter.agent_tools.builtin.apply_patch import ApplyPatchTool
from Cozter.agent_tools.plugins import notes
from Cozter.agent_tools.plugins.git_info import GitInfoTool
from Cozter.backends_agent import claude_background_guard as guard


class ToolIoFailureAndShellGuardTests(unittest.TestCase):
    def test_unreadable_notes_refuse_append_and_preserve_existing_state(self) -> None:
        with tempfile.TemporaryDirectory() as workspace:
            target = Path(workspace, ".cozter", "notes.md")
            target.parent.mkdir()
            target.write_text("durable old notes\n", encoding="utf-8")
            with mock.patch.object(notes, "open", create=True,
                                   side_effect=PermissionError("read denied")):
                result = asyncio.run(notes.NotesTool().run(workspace, {
                    "action": "append", "text": "new entry",
                }))
            self.assertIn("could not read notes", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "durable old notes\n")

    def test_unreadable_notes_report_read_failure(self) -> None:
        with tempfile.TemporaryDirectory() as workspace:
            with mock.patch.object(notes, "open", create=True,
                                   side_effect=PermissionError("read denied")):
                result = asyncio.run(notes.NotesTool().run(workspace, {"action": "read"}))
            self.assertIn("could not read notes", result)
            self.assertNotIn("Notes are empty", result)

    def test_multifile_patch_reports_every_file_after_io_failure(self) -> None:
        with tempfile.TemporaryDirectory() as workspace:
            Path(workspace, "blocked").write_text("parent is a file", encoding="utf-8")
            patch = "".join(
                f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+{content}\n"
                for name, content in (
                    ("first.txt", "first content"),
                    ("blocked/middle.txt", "middle content"),
                    ("last.txt", "last content"),
                )
            )
            result = asyncio.run(ApplyPatchTool().run(workspace, {"patch": patch}))
            self.assertIn("first.txt: created", result)
            self.assertIn("blocked/middle.txt: failed", result)
            self.assertIn("last.txt: created", result)
            self.assertEqual(Path(workspace, "first.txt").read_text(), "first content\n")
            self.assertEqual(Path(workspace, "last.txt").read_text(), "last content\n")
            self.assertEqual(Path(workspace, "blocked").read_text(), "parent is a file")

    def test_failed_head_show_does_not_retry_with_diff_only_flag(self) -> None:
        runner = mock.AsyncMock(return_value=("", "fatal: ambiguous argument 'HEAD'", 128))
        with mock.patch("Cozter.agent_tools.plugins.git_info._git_once", runner):
            result = asyncio.run(GitInfoTool().run(".", {"action": "show"}))
        self.assertTrue(result.startswith("Error: git show:"), result)
        self.assertEqual(runner.await_count, 1)
        self.assertNotIn("--cached", runner.await_args.args[0])

    def test_multifile_patch_preserves_failed_replacement_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as workspace:
            first = Path(workspace, "first.txt")
            failed = Path(workspace, "failed.txt")
            last = Path(workspace, "last.txt")
            for path in (first, failed, last):
                path.write_text("original\n", encoding="utf-8")
            real_replace = os.replace
            def fail_one_replace(source: str, destination: str) -> None:
                if destination == str(failed):
                    raise PermissionError("replace denied")
                real_replace(source, destination)
            patch = "".join(
                f"--- a/{path.name}\n+++ b/{path.name}\n@@ -1 +1 @@\n-original\n+updated\n"
                for path in (first, failed, last)
            )
            with mock.patch("Cozter.agent_tools.base.os.replace", fail_one_replace):
                result = asyncio.run(ApplyPatchTool().run(workspace, {"patch": patch}))
            self.assertIn("first.txt: applied", result)
            self.assertIn("failed.txt: failed (replace denied)", result)
            self.assertIn("last.txt: applied", result)
            self.assertEqual(first.read_text(), "updated\n")
            self.assertEqual(failed.read_text(), "original\n")
            self.assertEqual(last.read_text(), "updated\n")
            self.assertEqual({path.name for path in Path(workspace).iterdir()},
                             {"first.txt", "failed.txt", "last.txt"})

    def test_background_guard_rejects_launchers_after_supported_wrapper_options(self) -> None:
        for command in (
            "exec -- nohup task", "exec -c -l nohup task",
            "exec -a custom-name nohup task", "command -p nohup task",
            "command -- claude --bg task", "command -p -- disown",
        ):
            with self.subTest(command=command):
                self.assertIsNotNone(guard.background_launch_mechanism({"command": command}))
        for command in ("command -v nohup", "command -V disown", "exec -a nohup printf ok"):
            with self.subTest(command=command):
                self.assertIsNone(guard.background_launch_mechanism({"command": command}))


if __name__ == "__main__":
    unittest.main()
