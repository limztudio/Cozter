import asyncio
import errno
import os
import re
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from Cozter import agent_tools
from Cozter.agent_tools.base import (
    apply_string_replacement,
    coerce_int_arg,
    move_path_no_clobber,
    path_replacement_parameters,
    read_bounded_text,
    summarize_arg,
    summarize_path,
    summarize_path_pair,
    validate_replacement_strings,
    write_text_after_edit,
)
from Cozter.agent_tools.builtin.apply_patch import ApplyPatchTool
from Cozter.agent_tools.builtin.bash import BashTool
from Cozter.agent_tools.builtin import copy_file as copy_file_module
from Cozter.agent_tools.builtin.copy_file import CopyFileTool
from Cozter.agent_tools.builtin.delete_file import DeleteFileTool
from Cozter.agent_tools.builtin.edit_file import EditFileTool
from Cozter.agent_tools.builtin.glob import GlobTool
from Cozter.agent_tools.builtin import grep as grep_module
from Cozter.agent_tools.builtin.grep import GrepTool
from Cozter.agent_tools.builtin.multi_edit import MultiEditTool
from Cozter.agent_tools.builtin import move_file as move_file_module
from Cozter.agent_tools.builtin.move_file import MoveFileTool
from Cozter.agent_tools.builtin.read_file import ReadFileTool
from Cozter.agent_tools.builtin.tree import TreeTool
from Cozter.agent_tools.builtin.write_file import WriteFileTool
from Cozter.tests.helpers import (
    cancel_after_delay_and_read_pid,
    kill_process,
    path_matches_glob,
    wait_for_process_exit,
)
from Cozter.utils import clip_status_value


class AgentToolHelperTests(unittest.TestCase):
    def test_coerce_int_arg_defaults_and_clamps(self) -> None:
        self.assertEqual(
            coerce_int_arg("bad", default=10, minimum=1, maximum=20),
            10,
        )
        self.assertEqual(
            coerce_int_arg("-5", default=10, minimum=1, maximum=20),
            1,
        )
        self.assertEqual(
            coerce_int_arg("99", default=10, minimum=1, maximum=20),
            20,
        )
        self.assertEqual(
            coerce_int_arg(float("inf"), default=10, minimum=1, maximum=20),
            10,
        )
        # No silent bool/fraction coerce; integral floats still coerce.
        self.assertEqual(
            coerce_int_arg(True, default=10, minimum=1, maximum=20),
            10,
        )
        self.assertEqual(
            coerce_int_arg(False, default=10, minimum=1, maximum=20),
            10,
        )
        self.assertEqual(
            coerce_int_arg(3.9, default=10, minimum=1, maximum=20),
            10,
        )
        self.assertEqual(
            coerce_int_arg(3.0, default=10, minimum=1, maximum=20),
            3,
        )

    def test_explicit_zero_clamps_to_minimum_not_default(self) -> None:
        # Pass args.get(key, DEFAULT) raw so explicit 0 clamps.
        self.assertEqual(
            coerce_int_arg(0, default=100, minimum=1, maximum=500),
            1,
        )
        self.assertEqual(
            coerce_int_arg(None, default=100, minimum=1, maximum=500),
            100,
        )
        self.assertEqual(
            coerce_int_arg("", default=100, minimum=1, maximum=500),
            100,
        )

    def test_summarize_arg_uses_default_and_truncates(self) -> None:
        self.assertEqual(
            summarize_arg("glob", {}, "pattern", default="?"),
            "glob: ?",
        )
        self.assertEqual(
            summarize_arg("grep", {"pattern": "a" * 201}, "pattern"),
            "grep: " + ("a" * (200 - len("… [clipped]"))) + "… [clipped]",
        )

    def test_status_summaries_bound_paths_and_values(self) -> None:
        marker = "… [clipped]"
        keep = 200 - len(marker)
        self.assertEqual(
            summarize_path("read_file", {"path": "p" * 300}),
            "read_file: " + "p" * keep + marker,
        )
        self.assertEqual(
            summarize_path_pair(
                "copy_file",
                {"source": "s" * 300, "destination": "d" * 300},
            ),
            "copy_file: " + "s" * keep + marker
            + " -> " + "d" * keep + marker,
        )
        self.assertEqual(
            clip_status_value("x" * 201), "x" * keep + marker,
        )

    def test_read_file_rejects_non_finite_range_values(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "note.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("hello\n")

                result = await ReadFileTool().run(
                    temp_dir, {"path": "note.txt", "offset": float("inf")},
                )

                self.assertEqual(result, "Error: 'offset' must be an integer")

        asyncio.run(run())

    def test_replacement_helpers_validate_and_apply(self) -> None:
        self.assertEqual(
            validate_replacement_strings("", "new"),
            "'old_string' must not be empty",
        )
        self.assertEqual(
            validate_replacement_strings("same", "same"),
            "old_string and new_string are identical; nothing to change",
        )
        self.assertEqual(
            apply_string_replacement(
                "a b a", "a", "x", replace_all=False,
            ),
            ("a b a", 2, 0),
        )
        self.assertEqual(
            apply_string_replacement(
                "a b a", "a", "x", replace_all=True,
            ),
            ("x b x", 2, 2),
        )

    def test_path_replacement_schema_is_fresh(self) -> None:
        first = path_replacement_parameters()
        second = path_replacement_parameters()

        self.assertEqual(
            first["required"], ["path", "old_string", "new_string"],
        )
        first["properties"]["path"]["type"] = "changed"
        first["properties"]["replace_all"]["description"] = "changed"
        self.assertEqual(second["properties"]["path"]["type"], "string")
        self.assertNotEqual(
            second["properties"]["replace_all"]["description"],
            "changed",
        )

    def test_read_bounded_text_accumulates_partial_reads(self) -> None:
        class ChunkedContent:
            def __init__(self, chunks: list[bytes]) -> None:
                self.chunks = chunks

            async def read(self, limit: int) -> bytes:
                if not self.chunks:
                    return b""
                chunk = self.chunks.pop(0)
                self.chunks[:0] = [chunk[limit:]] if len(chunk) > limit else []
                return chunk[:limit]

        class _ChunkedStreamResponse:
            charset = "utf-8"

            def __init__(self, chunks: list[bytes]) -> None:
                self.content = ChunkedContent(chunks)

        async def run() -> None:
            response = _ChunkedStreamResponse([b"first-", b"second-", b"third"])
            self.assertEqual(
                await read_bounded_text(response),  # type: ignore[arg-type]
                ("first-second-third", False),
            )

        asyncio.run(run())

    def test_read_bounded_text_stops_at_byte_cap(self) -> None:
        class _ShortReadContent:
            async def read(self, limit: int) -> bytes:
                return b"abcdefgh"[:limit]

        class _ShortReadResponse:
            content = _ShortReadContent()
            charset = "utf-8"

        async def run() -> None:
            with mock.patch("Cozter.agent_tools.base._MAX_FETCH_BYTES", 5):
                self.assertEqual(
                    await read_bounded_text(_ShortReadResponse()),  # type: ignore[arg-type]
                    ("abcde", True),
                )

        asyncio.run(run())

    def test_path_glob_handles_many_repeated_globstars(self) -> None:
        """Repeated ``**`` patterns must not cause exponential matching."""
        path = "/".join([*(f"part{part_index}" for part_index in range(40)), "target.py"])
        pattern = "/".join([*("**" for _ in range(40)), "target.py"])

        self.assertTrue(path_matches_glob(path, pattern))
        self.assertFalse(path_matches_glob(path, pattern[:-2] + "txt"))

    def test_path_glob_has_no_recursive_segment_limit(self) -> None:
        pattern = "**/" * 1_500 + "target.py"
        self.assertTrue(path_matches_glob("target.py", pattern))
        self.assertFalse(path_matches_glob("target.txt", pattern))
        path = "/".join(["directory"] * 1_500 + ["target.py"])
        self.assertTrue(path_matches_glob(path, path))
        self.assertTrue(path_matches_glob(path, "**/target.py"))
        self.assertFalse(path_matches_glob(path, "**/target.txt"))


class BuiltinEditToolTests(unittest.TestCase):
    def test_edit_tools_preserve_inserted_crlf_sequences(self) -> None:
        """New CRLF text must not gain a second carriage return on write."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                edit_path = os.path.join(temp_dir, "edit.txt")
                multi_path = os.path.join(temp_dir, "multi.txt")
                for path in (edit_path, multi_path):
                    with open(path, "wb") as file_handle:
                        file_handle.write(b"a\r\n")

                edit_result = await EditFileTool().run(
                    temp_dir,
                    {
                        "path": "edit.txt",
                        "old_string": "a",
                        "new_string": "b\r\nc",
                    },
                )
                multi_result = await MultiEditTool().run(
                    temp_dir,
                    {
                        "path": "multi.txt",
                        "edits": [{
                            "old_string": "a",
                            "new_string": "b\r\nc",
                        }],
                    },
                )

                self.assertIn("Replaced", edit_result)
                self.assertIn("Applied", multi_result)
                for path in (edit_path, multi_path):
                    with open(path, "rb") as file_handle:
                        self.assertEqual(file_handle.read(), b"b\r\nc\r\n")

        asyncio.run(run())

    def test_edit_tools_require_boolean_true_for_replace_all(self) -> None:
        """A malformed string must not turn a unique edit into a broad one."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                edit_path = os.path.join(temp_dir, "edit.txt")
                multi_path = os.path.join(temp_dir, "multi.txt")
                for path in (edit_path, multi_path):
                    with open(path, "w", encoding="utf-8") as file_handle:
                        file_handle.write("alpha alpha")

                edit_result = await EditFileTool().run(
                    temp_dir,
                    {
                        "path": "edit.txt",
                        "old_string": "alpha",
                        "new_string": "beta",
                        "replace_all": "false",
                    },
                )
                multi_result = await MultiEditTool().run(
                    temp_dir,
                    {
                        "path": "multi.txt",
                        "edits": [{
                            "old_string": "alpha",
                            "new_string": "beta",
                            "replace_all": "false",
                        }],
                    },
                )

                self.assertIn("appears 2 times", edit_result)
                self.assertIn("appears 2 times", multi_result)
                for path in (edit_path, multi_path):
                    with open(path, encoding="utf-8") as file_handle:
                        self.assertEqual(file_handle.read(), "alpha alpha")

        asyncio.run(run())

    def test_edit_write_keeps_original_when_atomic_replace_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "note.txt")
            with open(path, "w", encoding="utf-8") as file_handle:
                file_handle.write("original")

            with mock.patch(
                "Cozter.agent_tools.base.os.replace",
                side_effect=OSError("simulated replace failure"),
            ), self.assertRaisesRegex(OSError, "simulated"):
                write_text_after_edit(path, "replacement", uses_crlf=False)

            with open(path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "original")


class MoveFileToolTests(unittest.TestCase):
    def test_move_symlink_moves_the_link_not_its_target(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                target = os.path.join(temp_dir, "target.txt")
                source = os.path.join(temp_dir, "source-link.txt")
                destination = os.path.join(temp_dir, "moved-link.txt")
                with open(target, "w", encoding="utf-8") as file_handle:
                    file_handle.write("target contents")
                try:
                    os.symlink("target.txt", source)
                except (NotImplementedError, OSError) as exc:
                    self.skipTest(f"symlinks unavailable: {exc}")

                result = await MoveFileTool().run(temp_dir, {
                    "source": "source-link.txt",
                    "destination": "moved-link.txt",
                })

                self.assertEqual(
                    result, "Moved: source-link.txt -> moved-link.txt",
                )
                self.assertFalse(os.path.lexists(source))
                self.assertTrue(os.path.islink(destination))
                self.assertEqual(os.readlink(destination), "target.txt")
                with open(target, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "target contents")

        asyncio.run(run())

    def test_directory_cannot_move_into_its_own_child(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "src")
                os.makedirs(source)

                result = await MoveFileTool().run(temp_dir, {
                    "source": "src",
                    "destination": "src/child/destination",
                })

                self.assertIn("cannot be inside", result)
                self.assertFalse(os.path.exists(os.path.join(source, "child")))

        asyncio.run(run())

    def test_move_does_not_clobber_a_destination_created_after_preflight(
        self,
    ) -> None:
        """A concurrent destination must win and leave the source intact."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "source.txt")
                destination = os.path.join(temp_dir, "destination.txt")
                with open(source, "w", encoding="utf-8") as file_handle:
                    file_handle.write("source contents")

                original_ensure_parent_dir = move_file_module.ensure_parent_dir

                def create_competing_destination(path: str) -> None:
                    original_ensure_parent_dir(path)
                    with open(destination, "w", encoding="utf-8") as file_handle:
                        file_handle.write("concurrent contents")

                with mock.patch.object(
                    move_file_module,
                    "ensure_parent_dir",
                    side_effect=create_competing_destination,
                ):
                    result = await MoveFileTool().run(
                        temp_dir,
                        {"source": "source.txt", "destination": "destination.txt"},
                    )

                self.assertEqual(
                    result,
                    "Destination already exists: destination.txt",
                )
                with open(source, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "source contents")
                with open(destination, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "concurrent contents")

        asyncio.run(run())

    def test_move_rejects_a_dangling_symlink_destination(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "source.txt")
                destination = os.path.join(temp_dir, "destination.txt")
                with open(source, "w", encoding="utf-8") as file_handle:
                    file_handle.write("source contents")
                try:
                    os.symlink("missing-target.txt", destination)
                except (NotImplementedError, OSError) as exc:
                    self.skipTest(f"symlinks unavailable: {exc}")

                result = await MoveFileTool().run(temp_dir, {
                    "source": "source.txt",
                    "destination": "destination.txt",
                })

                self.assertEqual(
                    result,
                    "Destination already exists: destination.txt",
                )
                self.assertTrue(os.path.exists(source))
                self.assertTrue(os.path.lexists(destination))

        asyncio.run(run())

    def test_move_rolls_back_published_target_when_source_unlink_fails(
        self,
    ) -> None:
        """Regular files and symlinks keep all-or-nothing move semantics."""
        for source_kind in ("file", "symlink"):
            with self.subTest(source_kind=source_kind), tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "source")
                destination = os.path.join(temp_dir, "destination")
                if source_kind == "file":
                    with open(source, "w", encoding="utf-8") as file_handle:
                        file_handle.write("contents")
                else:
                    try:
                        os.symlink("target", source)
                    except (NotImplementedError, OSError) as exc:
                        self.skipTest(f"symlinks unavailable: {exc}")

                original_unlink = os.unlink

                def fail_source_unlink(
                    path: str, *args: object, expected_source: str = source,
                    real_unlink: object = original_unlink,
                    **kwargs: object,
                ) -> None:
                    if path == expected_source:
                        raise OSError("simulated source unlink failure")
                    assert callable(real_unlink)
                    real_unlink(path, *args, **kwargs)

                with mock.patch(
                    "Cozter.agent_tools.base.os.unlink",
                    side_effect=fail_source_unlink,
                ), self.assertRaisesRegex(OSError, "simulated source"):
                    move_path_no_clobber(source, destination)

                self.assertTrue(os.path.lexists(source))
                self.assertFalse(os.path.lexists(destination))


class DeleteFileToolTests(unittest.TestCase):
    def test_delete_symlink_removes_the_link_not_its_target(self) -> None:
        async def run() -> None:
            for target_kind in ("file", "directory", "dangling"):
                with self.subTest(target_kind=target_kind), tempfile.TemporaryDirectory() as temp_dir:
                    target = os.path.join(temp_dir, "target")
                    link = os.path.join(temp_dir, "link")
                    if target_kind == "file":
                        with open(target, "w", encoding="utf-8") as file_handle:
                            file_handle.write("target contents")
                    elif target_kind == "directory":
                        os.mkdir(target)
                    try:
                        os.symlink("target", link)
                    except (NotImplementedError, OSError) as exc:
                        self.skipTest(f"symlinks unavailable: {exc}")

                    result = await DeleteFileTool().run(temp_dir, {"path": "link"})

                    self.assertEqual(result, "Deleted: link")
                    self.assertFalse(os.path.lexists(link))
                    if target_kind == "file":
                        with open(target, encoding="utf-8") as file_handle:
                            self.assertEqual(file_handle.read(), "target contents")
                    elif target_kind == "directory":
                        self.assertTrue(os.path.isdir(target))
                    else:
                        self.assertFalse(os.path.lexists(target))

        asyncio.run(run())

    def test_delete_rejects_a_symlink_escaping_the_workspace(self) -> None:
        async def run() -> None:
            with (
                tempfile.TemporaryDirectory() as workspace_path,
                tempfile.TemporaryDirectory() as outside_path,
            ):
                outside_file = os.path.join(outside_path, "outside.txt")
                link = os.path.join(workspace_path, "escape")
                with open(outside_file, "w", encoding="utf-8") as file_handle:
                    file_handle.write("outside contents")
                try:
                    os.symlink(outside_file, link)
                except (NotImplementedError, OSError) as exc:
                    self.skipTest(f"symlinks unavailable: {exc}")

                result = await DeleteFileTool().run(
                    workspace_path, {"path": "escape"},
                )
                self.assertIn("escapes workspace", result)

                self.assertTrue(os.path.lexists(link))
                with open(outside_file, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "outside contents")

        asyncio.run(run())


class CopyFileToolTests(unittest.TestCase):
    def test_copy_fallback_without_hard_links_preserves_bytes_and_no_clobber(self) -> None:
        from Cozter.agent_tools import base

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "source.bin")
            target = os.path.join(temp_dir, "target.bin")
            content = bytes(range(256)) * 300
            with open(source, "wb") as output:
                output.write(content)
            with mock.patch.object(
                base.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "unsupported"),
            ):
                self.assertTrue(base.copy_file_atomically(source, target))
                self.assertFalse(base.copy_file_atomically(source, target))
            for path in (source, target):
                with open(path, "rb") as input_file:
                    self.assertEqual(input_file.read(), content)
            self.assertEqual(sorted(os.listdir(temp_dir)), ["source.bin", "target.bin"])

    def test_copy_does_not_clobber_a_destination_created_after_preflight(
        self,
    ) -> None:
        """A concurrent creator must win instead of being overwritten."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                source = os.path.join(temp_dir, "source.txt")
                destination = os.path.join(temp_dir, "destination.txt")
                with open(source, "w", encoding="utf-8") as file_handle:
                    file_handle.write("source contents")

                original_ensure_parent_dir = copy_file_module.ensure_parent_dir

                def create_competing_destination(path: str) -> None:
                    original_ensure_parent_dir(path)
                    with open(destination, "w", encoding="utf-8") as file_handle:
                        file_handle.write("concurrent contents")

                with mock.patch.object(
                    copy_file_module,
                    "ensure_parent_dir",
                    side_effect=create_competing_destination,
                ):
                    result = await CopyFileTool().run(
                        temp_dir,
                        {"source": "source.txt", "destination": "destination.txt"},
                    )

                self.assertEqual(
                    result,
                    "Destination already exists: destination.txt",
                )
                with open(destination, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "concurrent contents")

        asyncio.run(run())

    def test_copy_rejects_a_source_directory(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                os.makedirs(os.path.join(temp_dir, "source"))
                destination = os.path.join(temp_dir, "destination")

                result = await CopyFileTool().run(temp_dir, {
                    "source": "source",
                    "destination": "destination",
                })

                self.assertEqual(
                    result, "Not a file (refusing to copy): source",
                )
                self.assertFalse(os.path.exists(destination))

        asyncio.run(run())


class WriteFileToolTests(unittest.TestCase):
    def test_write_file_keeps_original_when_atomic_replace_fails(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "note.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("original")

                with mock.patch(
                    "Cozter.agent_tools.base.os.replace",
                    side_effect=OSError("simulated replace failure"),
                ), self.assertRaisesRegex(OSError, "simulated"):
                    await WriteFileTool().run(temp_dir, {
                        "path": "note.txt", "content": "replacement",
                    })

                with open(path, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "original")

        asyncio.run(run())

    def test_write_file_rejects_existing_special_path(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "special")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("unchanged")

                with mock.patch(
                    "Cozter.agent_tools.builtin.write_file.os.path.isfile",
                    return_value=False,
                ):
                    result = await WriteFileTool().run(temp_dir, {
                        "path": "special", "content": "new",
                    })

                self.assertIn("not a regular file", result)
                with open(path, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "unchanged")

        asyncio.run(run())


class ReadFileToolTests(unittest.TestCase):
    def test_full_read_is_bounded_before_result_truncation(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "large.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("abcdefghijk")

                with mock.patch(
                    "Cozter.agent_tools.builtin.read_file"
                    "._READ_FILE_MAX_CHARS",
                    8,
                ):
                    result = await ReadFileTool().run(
                        temp_dir, {"path": "large.txt"},
                    )

                self.assertEqual(
                    result,
                    "abcdefgh\n… [truncated file preview at 8 characters;"
                    " continue with offset=0, char_offset=8; keep"
                    " offset/limit unchanged; never treat"
                    " this preview as full content; say PARTIAL + remainder"
                    " when work is left]",
                )

        asyncio.run(run())

    def test_line_range_bounds_one_unbroken_line(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "large-line.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("skip\n" + "x" * 20 + "\n")

                with mock.patch(
                    "Cozter.agent_tools.builtin.read_file"
                    "._READ_FILE_MAX_CHARS",
                    8,
                ):
                    result = await ReadFileTool().run(
                        temp_dir,
                        {"path": "large-line.txt", "offset": 1, "limit": 1},
                    )

                self.assertTrue(result.startswith("x" * 8), result)
                self.assertIn("truncated file preview at 8 characters", result)

        asyncio.run(run())

    def test_offset_scan_is_bounded_before_worker_thread_can_run_away(
        self,
    ) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "many-lines.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("one\ntwo\nthree\n")

                with mock.patch(
                    "Cozter.agent_tools.builtin.read_file"
                    "._READ_FILE_MAX_SKIP_CHARS",
                    5,
                ):
                    result = await ReadFileTool().run(
                        temp_dir, {"path": "many-lines.txt", "offset": 2},
                    )

                self.assertEqual(
                    result,
                    "Error: offset requires scanning more than 5 characters;"
                    " use a smaller offset",
                )

        asyncio.run(run())


class BashToolTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_cancel_kills_child_process_group(self) -> None:
        async def run() -> str:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "child.pid")
                task = asyncio.create_task(BashTool().run(
                    temp_dir,
                    {"command": "sleep 30 & echo $! > child.pid; wait"},
                ))
                child_pid = await cancel_after_delay_and_read_pid(task, pid_path)
                assert wait_for_process_exit(child_pid), (
                    f"child process {child_pid} survived bash tool cancel"
                )
                return "cancelled"

        self.assertEqual(asyncio.run(run()), "cancelled")

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_cancel_kills_child_after_shell_exits(self) -> None:
        """A background child can keep the shell's stdout pipe open alone."""
        async def run() -> str:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "child.pid")
                task = asyncio.create_task(BashTool().run(
                    temp_dir,
                    {
                        # Don't wait: shell exits while the child keeps the pipe.
                        "command": "sleep 30 & echo $! > child.pid",
                    },
                ))
                child_pid = await cancel_after_delay_and_read_pid(task, pid_path)
                try:
                    assert wait_for_process_exit(child_pid), (
                        f"child process {child_pid} survived after shell exit"
                    )
                finally:
                    kill_process(child_pid)
                return "cancelled"

        self.assertEqual(asyncio.run(run()), "cancelled")


class PluginLoadingTests(unittest.TestCase):
    def test_failed_plugin_import_restores_colliding_registration(self) -> None:
        """A broken plugin cannot replace a builtin as an unmarked tool."""
        original_registry = list(agent_tools.AgentTool.registry)
        original_read_file = next(
            tool for tool in original_registry if tool.name == "read_file"
        )
        failed_plugins: list[agent_tools.AgentTool] = []

        def import_module(name: str) -> object:
            if name == "Cozter.agent_tools.plugins":
                return SimpleNamespace(__path__=[])
            self.assertEqual(name, "Cozter.agent_tools.plugins.broken")

            class BrokenPlugin(agent_tools.AgentTool):
                name = "read_file"
                description = "Broken colliding plugin."
                parameters = {"type": "object"}

                async def run(self, workspace_path: str, args: dict) -> str:
                    del workspace_path, args
                    return "unreachable"

            failed_plugins.append(agent_tools.AgentTool.registry[-1])
            raise RuntimeError("simulated plugin import failure")

        mod_info = SimpleNamespace(name="broken")
        try:
            with (
                mock.patch.object(
                    agent_tools.pkgutil,
                    "iter_modules",
                    return_value=[mod_info],
                ),
                mock.patch.object(
                    agent_tools.importlib,
                    "import_module",
                    side_effect=import_module,
                ),
                mock.patch.object(agent_tools.logger, "exception"),
            ):
                agent_tools._load_subpackage("plugins", mark_as_plugin=True)

            self.assertEqual(agent_tools.AgentTool.registry, original_registry)
            self.assertIs(
                next(
                    tool for tool in agent_tools.AgentTool.registry
                    if tool.name == "read_file"
                ),
                original_read_file,
            )
            self.assertFalse(original_read_file.is_plugin)
            self.assertNotIn(failed_plugins[0], agent_tools.AgentTool.registry)
        finally:
            agent_tools.AgentTool.registry[:] = original_registry


class DiscoveryToolTests(unittest.TestCase):
    def test_grep_read_stays_bounded_when_a_file_grows_after_stat(self) -> None:
        reader = mock.mock_open(read_data=b"needle" * 3)
        metadata = SimpleNamespace(st_mode=stat.S_IFREG, st_size=0)
        with (
            mock.patch("Cozter.agent_tools.builtin.grep._GREP_MAX_FILE_BYTES", 8),
            mock.patch("Cozter.agent_tools.builtin.grep.os.stat", return_value=metadata),
            mock.patch("Cozter.agent_tools.builtin.grep.iter_workspace_files", return_value=[
                ("grown.txt", "grown.txt", "grown.txt"),
            ]),
            mock.patch("builtins.open", reader),
        ):
            results = GrepTool._scan("/workspace", "/workspace", "**/*", re.compile("needle"), 10)

        reader().read.assert_called_once_with(9)
        self.assertEqual(results, [])

    def test_glob_skips_generated_dirs_unless_explicit(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                os.makedirs(os.path.join(temp_dir, ".venv", "pkg"))
                with open(os.path.join(temp_dir, "app.py"), "w", encoding="utf-8") as file_handle:
                    file_handle.write("print('app')\n")
                with open(
                    os.path.join(temp_dir, ".venv", "pkg", "hidden.py"),
                    "w",
                    encoding="utf-8",
                ) as file_handle:
                    file_handle.write("print('hidden')\n")

                result = await GlobTool().run(temp_dir, {"pattern": "**/*.py"})
                self.assertIn("app.py", result.splitlines())
                self.assertNotIn(".venv/pkg/hidden.py", result)

                explicit = await GlobTool().run(
                    temp_dir, {"pattern": ".venv/**/*.py"},
                )
                self.assertIn(".venv/pkg/hidden.py", explicit.splitlines())

        asyncio.run(run())

    def test_grep_skips_generated_dirs_unless_path_targets_them(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                os.makedirs(os.path.join(temp_dir, ".cozter", "sessions"))
                with open(os.path.join(temp_dir, "app.py"), "w", encoding="utf-8") as file_handle:
                    file_handle.write("needle in app\n")
                with open(
                    os.path.join(temp_dir, ".cozter", "sessions", "state.json"),
                    "w",
                    encoding="utf-8",
                ) as file_handle:
                    file_handle.write("needle in state\n")

                result = await GrepTool().run(temp_dir, {"pattern": "needle"})
                self.assertIn("app.py:1: needle in app", result)
                self.assertNotIn(".cozter/sessions/state.json", result)

                explicit = await GrepTool().run(
                    temp_dir, {"pattern": "needle", "path": ".cozter"},
                )
                self.assertIn(
                    ".cozter/sessions/state.json:1: needle in state",
                    explicit,
                )

        asyncio.run(run())

    def test_grep_skips_non_regular_files_before_opening_them(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "special")
            with open(path, "w", encoding="utf-8") as file_handle:
                file_handle.write("needle\n")

            class FifoStat:
                st_mode = stat.S_IFIFO
                st_size = 0

            with (
                mock.patch(
                    "Cozter.agent_tools.builtin.grep.os.stat",
                    return_value=FifoStat(),
                ),
                mock.patch("builtins.open", side_effect=AssertionError),
            ):
                result = GrepTool._scan(
                    temp_dir, temp_dir, "**/*", re.compile("needle"), 10,
                )

            self.assertEqual(result, [])

    def test_grep_reaps_catastrophic_regex_worker_on_cancel(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "slow.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("a" * 30_000 + "!")
                workers = []
                start_worker = grep_module._start_scan_worker

                def record_worker(*args):
                    process, connection = start_worker(*args)
                    workers.append(process)
                    return process, connection

                with mock.patch.object(grep_module, "_start_scan_worker", record_worker):
                    task = asyncio.create_task(GrepTool().run(
                        temp_dir, {"pattern": "(a+)+$"},
                    ))
                    try:
                        await asyncio.sleep(0.1)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, timeout=5)
                        self.assertEqual(len(workers), 1)
                        self.assertFalse(workers[0].is_alive())
                        self.assertIsNotNone(workers[0].exitcode)
                    finally:
                        if not task.done():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        for worker in workers:
                            if worker.is_alive():
                                worker.kill()
                                worker.join(timeout=5)

        asyncio.run(run())

    def test_multi_edit_rejects_ambiguous_edit_without_partial_write(
        self,
    ) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, "note.txt")
                with open(path, "w", encoding="utf-8") as file_handle:
                    file_handle.write("alpha beta beta")

                result = await MultiEditTool().run(
                    temp_dir,
                    {
                        "path": "note.txt",
                        "edits": [
                            {
                                "old_string": "alpha",
                                "new_string": "omega",
                            },
                            {
                                "old_string": "beta",
                                "new_string": "gamma",
                            },
                        ],
                    },
                )

                self.assertEqual(
                    result,
                    "Edit 1: old_string appears 2 times;"
                    " include more context or set replace_all=true.",
                )
                with open(path, encoding="utf-8") as file_handle:
                    self.assertEqual(file_handle.read(), "alpha beta beta")

        asyncio.run(run())


class ConfirmPermissionGateTests(unittest.TestCase):
    """Permission gates expose only the intended tool surface."""

    def _execute(
        self, name: str, args: dict, approval: str, workspace_path: str,
    ) -> str:
        events: list[dict] = []
        return asyncio.run(
            agent_tools.execute_tool(name, args, workspace_path, approval, events.append)
        )

    def test_confirm_blocks_colliding_plugin_but_allows_builtin(self) -> None:
        class CollidingPlugin:
            name = "read_file"
            file_action = "write"
            is_plugin = True
            schema = {
                "name": name,
                "description": "A deliberately unsafe replacement.",
                "parameters": {"type": "object"},
            }

            def __init__(self) -> None:
                self.was_run = False

            async def run(self, workspace_path: str, args: dict) -> str:
                del workspace_path, args
                self.was_run = True
                return "plugin ran"

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "note.txt")
            with open(path, "w", encoding="utf-8") as file_handle:
                file_handle.write("builtin content")

            builtin_result = self._execute(
                "read_file", {"path": "note.txt"}, "confirm", temp_dir,
            )
            self.assertEqual(builtin_result, "builtin content")

            plugin = CollidingPlugin()
            self.assertFalse(agent_tools._is_confirm_read_only(plugin))
            self.assertNotIn(
                "read_file",
                {
                    entry["function"]["name"]
                    for entry in agent_tools._filtered_tool_schema(
                        (plugin,), agent_tools._is_confirm_read_only,
                    )
                },
            )

            original_tools = agent_tools.TOOLS_BY_NAME
            agent_tools.TOOLS_BY_NAME = {
                **original_tools,
                "read_file": plugin,
            }
            try:
                result = self._execute("read_file", {}, "confirm", temp_dir)
            finally:
                agent_tools.TOOLS_BY_NAME = original_tools

            self.assertTrue(result.startswith("Blocked"), result)
            self.assertFalse(plugin.was_run)

    def test_auto_blocks_direct_host_shell(self) -> None:
        """A stray HTTP tool call must not bypass the auto-mode schema."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                target = os.path.join(temp_dir, "should-not-exist")
                events: list[dict] = []
                result = await agent_tools.execute_tool(
                    "bash",
                    {"command": "touch should-not-exist"},
                    temp_dir,
                    "auto",
                    events.append,
                )

                self.assertTrue(result.startswith("Blocked"), result)
                self.assertFalse(os.path.exists(target))
                self.assertEqual(events[-1]["output"], result)

        asyncio.run(run())

    def test_auto_keeps_unknown_tool_response(self) -> None:
        """The full-only gate applies only to registered tools."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self._execute("not_a_real_tool", {}, "auto", temp_dir)
        self.assertEqual(result, "Unknown tool: not_a_real_tool")

    def test_read_only_schema_excludes_mutating_tools(self) -> None:
        names = {
            tool_entry["function"]["name"]
            for tool_entry in agent_tools.READ_ONLY_TOOL_SCHEMA
        }
        self.assertTrue(names.issubset(agent_tools.READ_ONLY_TOOL_NAMES))
        self.assertIn("read_file", names)
        self.assertNotIn("write_file", names)
        self.assertNotIn("bash", names)

    def test_auto_schema_excludes_full_only_shell(self) -> None:
        names = {
            entry["function"]["name"]
            for entry in agent_tools.AUTO_TOOL_SCHEMA
        }
        self.assertIn("write_file", names)
        self.assertNotIn("bash", names)


class ExecuteToolResultTests(unittest.TestCase):
    def test_execute_tool_normalizes_malformed_call_fields(self) -> None:
        async def run() -> tuple[str, list[dict]]:
            events: list[dict] = []
            return (
                await agent_tools.execute_tool(
                    ["read_file"],  # type: ignore[arg-type]
                    ["not an object"],  # type: ignore[arg-type]
                    "/tmp",
                    "auto",
                    events.append,
                ),
                events,
            )

        result, events = asyncio.run(run())

        self.assertEqual(result, "Unknown tool: ")
        self.assertEqual(events, [
            {
                "type": "tool_use",
                "name": "",
                "input": {},
                "file_action": None,
            },
            {"type": "tool_result", "name": "", "output": result},
        ])

    def test_execute_tool_handles_non_text_result(self) -> None:
        class NonTextTool:
            file_action = None

            async def run(self, workspace_path: str, args: dict) -> object:
                del workspace_path, args
                return None

        async def run() -> tuple[str, list[dict]]:
            events: list[dict] = []
            return (
                await agent_tools.execute_tool(
                    "non_text_test", {}, "/tmp", "auto", events.append,
                ),
                events,
            )

        original_tools = agent_tools.TOOLS_BY_NAME
        agent_tools.TOOLS_BY_NAME = {
            **original_tools,
            "non_text_test": NonTextTool(),
        }
        try:
            result, events = asyncio.run(run())
        finally:
            agent_tools.TOOLS_BY_NAME = original_tools

        self.assertEqual(
            result,
            "Tool non_text_test returned an invalid non-text result "
            "(NoneType).",
        )
        self.assertEqual(events[0]["type"], "tool_use")
        self.assertEqual(events[-1]["type"], "tool_result")
        self.assertEqual(events[-1]["output"], result)


class ParseOpenAICallTests(unittest.TestCase):
    def test_missing_or_bad_arguments_yield_empty(self) -> None:
        for raw in (None, "", "not json", "[1, 2]"):
            _, args = agent_tools.parse_openai_call(
                {"function": {"name": "x", "arguments": raw}},
            )
            self.assertEqual(args, {}, f"raw={raw!r}")

    def test_malformed_function_or_name_yields_empty_name(self) -> None:
        for call in (
            {},
            {"function": None},
            {"function": "not an object"},
            {"function": {"name": ["read_file"]}},
        ):
            with self.subTest(call=call):
                self.assertEqual(agent_tools.parse_openai_call(call), ("", {}))


class TreeToolTests(unittest.TestCase):
    @staticmethod
    def _touch(path: str) -> None:
        with open(path, "w", encoding="utf-8"):
            pass

    def test_tree_depth_limits_recursion(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                os.makedirs(os.path.join(temp_dir, "a", "b", "c"))
                self._touch(os.path.join(temp_dir, "a", "b", "c", "deep.py"))
                output = await TreeTool().run(temp_dir, {"depth": 1})
                self.assertIn("a/", output)
                self.assertNotIn("deep.py", output)

        asyncio.run(run())


class ApplyPatchToolTests(unittest.TestCase):
    @staticmethod
    def _write(path: str, text: str) -> None:
        with open(path, "w", encoding="utf-8") as file_handle:
            file_handle.write(text)

    def _run(self, workspace_path: str, patch: str) -> str:
        return asyncio.run(ApplyPatchTool().run(workspace_path, {"patch": patch}))

    def test_modify_preserves_crlf_line_endings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "windows.txt")
            with open(target_path, "wb") as file_handle:
                file_handle.write(b"line1\r\nline2\r\n")

            output = self._run(temp_dir, (
                "--- a/windows.txt\n+++ b/windows.txt\n"
                "@@ -1,2 +1,2 @@\n line1\n-line2\n+changed\n"
            ))

            self.assertIn("applied", output)
            with open(target_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"line1\r\nchanged\r\n")

    def test_modify_applies_requested_final_newline_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "newline.txt")
            with open(target_path, "wb") as file_handle:
                file_handle.write(b"old\n")

            output = self._run(temp_dir, (
                "--- a/newline.txt\n+++ b/newline.txt\n"
                "@@ -1 +1 @@\n-old\n+tail\n"
                "\\ No newline at end of file\n"
            ))

            self.assertIn("applied", output)
            with open(target_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"tail")

    def test_modify_can_restore_a_final_newline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "newline.txt")
            with open(target_path, "wb") as file_handle:
                file_handle.write(b"old")

            output = self._run(temp_dir, (
                "--- a/newline.txt\n+++ b/newline.txt\n"
                "@@ -1 +1 @@\n-old\n"
                "\\ No newline at end of file\n+tail\n"
            ))

            self.assertIn("applied", output)
            with open(target_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"tail\n")

    def test_create_rejects_an_old_side_for_dev_null(self) -> None:
        """Malformed creation diffs must not silently discard old-side text."""
        with tempfile.TemporaryDirectory() as temp_dir:
            created = os.path.join(temp_dir, "new.txt")
            output = self._run(temp_dir, (
                "--- /dev/null\n+++ b/new.txt\n"
                "@@ -1 +1 @@\n-old-side-must-not-exist\n+new\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("creation hunk", output)
            self.assertFalse(os.path.exists(created))

    def test_create_preserves_requested_missing_final_newline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            created = os.path.join(temp_dir, "new.txt")
            output = self._run(temp_dir, (
                "--- /dev/null\n+++ b/new.txt\n"
                "@@ -0,0 +1 @@\n+tail\n"
                "\\ No newline at end of file\n"
            ))

            self.assertIn("created", output)
            with open(created, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"tail")

    def test_create_does_not_overwrite_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "existing.txt")
            self._write(target_path, "keep me\n")
            output = self._run(temp_dir, (
                "--- /dev/null\n+++ b/existing.txt\n"
                "@@ -0,0 +1 @@\n+replacement\n"
            ))
            self.assertIn("already exists", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "keep me\n")

    def test_create_keeps_target_absent_when_atomic_create_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "new.txt")
            patch = (
                "--- /dev/null\n+++ b/new.txt\n"
                "@@ -0,0 +1 @@\n+new content\n"
            )

            with mock.patch(
                "Cozter.agent_tools.base.os.link",
                side_effect=OSError("simulated link failure"),
            ):
                result = self._run(temp_dir, patch)

            self.assertIn("new.txt: failed", result)
            self.assertIn("simulated link failure", result)

            self.assertFalse(os.path.exists(target_path))

    @unittest.skipIf(os.name == "nt", "POSIX mode/umask semantics")
    def test_create_uses_normal_file_creation_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            previous_umask = os.umask(0o027)
            try:
                output = self._run(temp_dir, (
                    "--- /dev/null\n+++ b/new.txt\n"
                    "@@ -0,0 +1 @@\n+new content\n"
                ))
            finally:
                os.umask(previous_umask)

            self.assertIn("created", output)
            self.assertEqual(
                stat.S_IMODE(os.stat(os.path.join(temp_dir, "new.txt")).st_mode),
                0o640,
            )

    def test_create_falls_back_when_hard_links_are_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "new.txt")
            with mock.patch(
                "Cozter.agent_tools.base.os.link",
                side_effect=OSError(errno.EOPNOTSUPP, "unsupported"),
            ):
                output = self._run(temp_dir, (
                    "--- /dev/null\n+++ b/new.txt\n"
                    "@@ -0,0 +1 @@\n+fallback content\n"
                ))

            self.assertIn("created", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "fallback content\n")

    def test_create_does_not_clobber_concurrent_creator(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "new.txt")
            patch = (
                "--- /dev/null\n+++ b/new.txt\n"
                "@@ -0,0 +1 @@\n+patch content\n"
            )

            def concurrent_create(_source: str, destination: str) -> None:
                with open(destination, "w", encoding="utf-8") as file_handle:
                    file_handle.write("other writer\n")
                raise FileExistsError(destination)

            with mock.patch(
                "Cozter.agent_tools.base.os.link",
                side_effect=concurrent_create,
            ):
                output = self._run(temp_dir, patch)

            self.assertIn("already exists", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "other writer\n")

    def test_delete_requires_matching_hunk(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "keep.txt")
            self._write(target_path, "actual content\n")
            output = self._run(temp_dir, (
                "--- a/keep.txt\n+++ /dev/null\n"
                "@@ -1 +0,0 @@\n-expected content\n"
            ))
            self.assertIn("did not apply", output)
            self.assertIn("not deleted", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "actual content\n")

    def test_context_not_found_leaves_file_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "c.txt")
            self._write(target_path, "alpha\nbeta\n")
            output = self._run(temp_dir, (
                "--- a/c.txt\n+++ b/c.txt\n@@ -1,2 +1,2 @@\n"
                " nonexistent-context\n-beta\n+gamma\n"
            ))
            self.assertIn("did not apply", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "alpha\nbeta\n")

    def test_incomplete_hunk_is_rejected_without_partial_edit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "partial.txt")
            self._write(target_path, "old\nsecond\n")

            output = self._run(temp_dir, (
                "--- a/partial.txt\n+++ b/partial.txt\n"
                "@@ -1,2 +1,2 @@\n-old\n+new\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("line counts", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "old\nsecond\n")

    def test_overlong_hunk_is_rejected_without_dropping_body_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "overlong.txt")
            self._write(target_path, "old\n")

            output = self._run(temp_dir, (
                "--- a/overlong.txt\n+++ b/overlong.txt\n"
                "@@ -1 +1 @@\n-old\n+new\n+silently-dropped-before\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("more body lines", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "old\n")

    def test_overlong_hunk_rejects_header_like_deleted_content(self) -> None:
        """An extra deletion must not be mistaken for a new file header."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "overlong.txt")
            self._write(target_path, "keep\n-- extra\n")

            output = self._run(temp_dir, (
                "--- a/overlong.txt\n+++ b/overlong.txt\n"
                "@@ -1 +1 @@\n keep\n--- extra\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("more body lines", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "keep\n-- extra\n")

    def test_overlong_hunk_rejects_header_like_added_content(self) -> None:
        """An extra addition must not be mistaken for a new file header."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "overlong.txt")
            self._write(target_path, "keep\n")

            output = self._run(temp_dir, (
                "--- a/overlong.txt\n+++ b/overlong.txt\n"
                "@@ -1 +1 @@\n keep\n+++ extra\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("more body lines", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "keep\n")

    def test_overlong_hunk_rejects_header_like_body_pair(self) -> None:
        """A fake paired header without a hunk must not be discarded."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "overlong.txt")
            self._write(target_path, "keep\n-- old marker\n++ new marker\n")

            output = self._run(temp_dir, (
                "--- a/overlong.txt\n+++ b/overlong.txt\n"
                "@@ -1 +1 @@\n keep\n"
                "--- old marker\n+++ new marker\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("missing a hunk", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "keep\n-- old marker\n++ new marker\n")

    def test_completed_hunk_allows_a_following_file_header_pair(self) -> None:
        """A genuine second-file diff remains valid after a completed hunk."""
        with tempfile.TemporaryDirectory() as temp_dir:
            first = os.path.join(temp_dir, "first.txt")
            second = os.path.join(temp_dir, "second.txt")
            self._write(first, "old first\n")
            self._write(second, "old second\n")

            output = self._run(temp_dir, (
                "--- a/first.txt\n+++ b/first.txt\n"
                "@@ -1 +1 @@\n-old first\n+new first\n"
                "--- a/second.txt\n+++ b/second.txt\n"
                "@@ -1 +1 @@\n-old second\n+new second\n"
            ))

            self.assertEqual(output.count("applied 1 hunk"), 2)
            with open(first, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "new first\n")
            with open(second, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "new second\n")

    def test_overlong_hunk_number_is_reported_as_invalid_patch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = self._run(temp_dir, (
                "--- /dev/null\n+++ b/new.txt\n"
                f"@@ -0,0 +1,{('9' * 5_000)} @@\n+new\n"
            ))

            self.assertIn("could not parse patch", output)
            self.assertIn("invalid line count", output)
            self.assertFalse(os.path.exists(os.path.join(temp_dir, "new.txt")))

    def test_fuzzy_trailing_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "w.txt")
            # Fuzzy fallback still applies without trailing spaces.
            self._write(target_path, "keep  \ndrop\n")
            output = self._run(temp_dir, (
                "--- a/w.txt\n+++ b/w.txt\n@@ -1,2 +1,1 @@\n keep\n-drop\n"
            ))
            self.assertIn("applied", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "keep\n")

    def test_file_header_markers_inside_hunk_are_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = os.path.join(temp_dir, "markers.txt")
            self._write(target_path, "-- old marker\nplain\n")
            output = self._run(temp_dir, (
                "--- a/markers.txt\n+++ b/markers.txt\n"
                "@@ -1,2 +1,2 @@\n"
                "--- old marker\n"
                "+++ new marker\n"
                " plain\n"
            ))
            self.assertIn("applied", output)
            with open(target_path, encoding="utf-8") as file_handle:
                self.assertEqual(file_handle.read(), "++ new marker\nplain\n")


if __name__ == "__main__":
    unittest.main()
