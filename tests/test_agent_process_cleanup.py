"""Regression tests for backend-process cleanup in the agent runtime."""

import asyncio
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

from Cozter import process_launch
from Cozter import agent, session, utils
from Cozter.backends_agent import base as backend_base
from Cozter.backends_agent.base import ChatEvent, append_detached_task
from Cozter.backends_bot.base import _InjectQueue
from Cozter.tests.helpers import (
    create_python_script_process,
    kill_process,
    process_is_running,
    wait_for_process_exit,
)


class _StreamingBackend:
    name = "cleanup-test"
    executable = sys.executable
    supports_typed_plugins = True

    def __init__(self) -> None:
        self.process: asyncio.subprocess.Process | None = None
        self.cleaned = False

    async def launch(self, *_args, **_kwargs) -> asyncio.subprocess.Process:
        script = (
            "import json, time\n"
            "print(json.dumps({'type': 'message'}), flush=True)\n"
            "time.sleep(60)\n"
        )
        self.process = await create_python_script_process(script)
        return self.process

    async def cleanup_process(self, _process: asyncio.subprocess.Process) -> None:
        self.cleaned = True

    @staticmethod
    def parse_event(_event: dict, result) -> None:
        result.events.append(ChatEvent(kind="text", content="streamed"))


class AgentProcessCleanupTests(unittest.TestCase):
    def test_nonzero_exit_after_a_reply_retains_reply_and_records_failure(self) -> None:
        async def run() -> None:
            class PartialBackend:
                name = "partial-exit"

                async def launch(self, *_args, **_kwargs):
                    script = (
                        "import json, sys\n"
                        "print(json.dumps({'text': 'Completed the first step.'}), flush=True)\n"
                        "print('provider connection lost', file=sys.stderr)\n"
                        "sys.exit(7)\n"
                    )
                    return await process_launch.create_captured_subprocess(
                        [sys.executable, "-c", script],
                    )

                @staticmethod
                def parse_event(event, result):
                    backend_base.append_text_result(result, event["text"])

            result, restarting = await agent._drive_backend(
                PartialBackend(), "/work", "prompt", None, "auto", effort=0,
            )
            self.assertFalse(restarting)
            self.assertEqual(result.text, "Completed the first step.")
            self.assertIn("exited with code 7", result.error)
            self.assertIn("provider connection lost", result.error)
            self.assertEqual([event.content for event in result.events], [result.text])

        asyncio.run(run())

    def test_captured_subprocess_closes_stdin_and_captures_output(self) -> None:
        async def run() -> None:
            script = (
                "import sys\n"
                "print('stdin-closed=' + str(sys.stdin.read() == ''))\n"
                "print('stderr-output', file=sys.stderr)\n"
            )
            process = await process_launch.create_captured_subprocess(
                [sys.executable, "-c", script],
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=5)
            self.assertEqual(stdout.decode().replace("\r\n", "\n"), "stdin-closed=True\n")
            self.assertEqual(stderr.decode().replace("\r\n", "\n"), "stderr-output\n")

        asyncio.run(run())

    class _BrokenBackend:
        name = "broken"
        executable = "broken-cli"

        async def launch(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("stdin closed during startup")

    def test_backend_launch_failure_becomes_a_user_facing_result(self) -> None:
        result, restarting = asyncio.run(agent._drive_backend(
            self._BrokenBackend(), "/work", "prompt", None, "auto", effort=0,
        ))

        self.assertFalse(restarting)
        self.assertIn("broken could not start", result.text)
        self.assertIn("stdin closed during startup", result.text)

    def test_launch_failure_honors_pending_and_terminal_injects(self) -> None:
        class DelayedBrokenBackend(self._BrokenBackend):
            def __init__(self) -> None:
                self.started = asyncio.Event()
                self.release = asyncio.Event()

            async def launch(self, *args, **kwargs):
                del args, kwargs
                self.started.set()
                await self.release.wait()
                raise RuntimeError("stdin closed during startup")

        async def run() -> None:
            pending_queue = _InjectQueue(maxsize=2)
            pending_backend = DelayedBrokenBackend()
            injected: list[str] = []
            drive = asyncio.create_task(agent._drive_backend(
                pending_backend, "/work", "prompt", None, "auto", effort=0,
                inject_queue=pending_queue,
                injected=injected,
                close_inject_on_completion=True,
            ))
            await asyncio.wait_for(pending_backend.started.wait(), timeout=1)
            self.assertEqual(
                pending_queue.put_if_active("also check the tests"),
                "accepted",
            )
            pending_backend.release.set()
            _result, restarting = await asyncio.wait_for(drive, timeout=1)

            self.assertTrue(restarting)
            self.assertEqual(injected, ["also check the tests"])
            self.assertEqual(pending_queue.put_if_active("one more"), "accepted")

            terminal_queue = _InjectQueue(maxsize=1)
            _result, restarting = await agent._drive_backend(
                self._BrokenBackend(), "/work", "prompt", None, "auto", effort=0,
                inject_queue=terminal_queue,
                injected=[],
                close_inject_on_completion=True,
            )

            self.assertFalse(restarting)
            self.assertEqual(
                terminal_queue.put_if_active("too late"), "finished",
            )

        asyncio.run(run())

    def test_backend_startup_rejection_preserves_exit_status_and_stderr(self) -> None:
        async def run() -> None:
            script = (
                "import os,sys\n"
                "os.close(0)\n"
                "print('backend configuration rejected', file=sys.stderr)\n"
                "sys.exit(2)\n"
            )
            process = await asyncio.wait_for(
                process_launch.create_prompt_subprocess(
                    [sys.executable, "-c", script], "x" * (1024 * 1024),
                ), timeout=5,
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=5)
            self.assertEqual(process.returncode, 2)
            self.assertEqual(stdout, b"")
            self.assertEqual(stderr.decode().strip(), "backend configuration rejected")

        asyncio.run(run())

    def test_failed_prompt_reaper_closes_unread_pipes(self) -> None:
        """A failed prompt path owns no readers, so it must close both pipes."""
        async def run() -> None:
            process = mock.Mock()
            process.returncode = None
            with (
                mock.patch.object(
                    process_launch, "kill_and_wait", new_callable=mock.AsyncMock,
                ) as kill_and_wait,
                mock.patch.object(process_launch, "close_subprocess_pipe") as close,
            ):
                await process_launch.reap_failed_subprocess(process)

            kill_and_wait.assert_awaited_once_with(process)
            self.assertEqual(
                close.call_args_list,
                [mock.call(process, 1), mock.call(process, 2)],
            )

        asyncio.run(run())

    def test_event_callback_failure_reaps_backend_process(self) -> None:
        async def run() -> None:
            backend = _StreamingBackend()

            async def fail_callback(_event: ChatEvent) -> None:
                raise RuntimeError("delivery failed")

            with tempfile.TemporaryDirectory() as temp_dir:
                data = session.create_session(temp_dir)
                with mock.patch.object(
                    agent.backends_agent, "get_backend", return_value=backend,
                ), self.assertRaisesRegex(RuntimeError, "delivery failed"):
                    await agent.run(
                        "hello",
                        temp_dir,
                        1,
                        on_event=fail_callback,
                        backend_name=backend.name,
                        session_id=data["id"],
                    )

            assert backend.process is not None
            self.assertTrue(backend.cleaned)
            try:
                self.assertIsNotNone(backend.process.returncode)
            finally:
                if backend.process.returncode is None:
                    backend.process.kill()
                    await backend.process.wait()

        asyncio.run(run())

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_exited_parent_with_inherited_pipes_is_reaped(self) -> None:
        """A child retaining stdout/stderr must not strand the agent turn."""
        async def run() -> tuple[object, bool, int]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "child.pid")

                class ExitedParentBackend:
                    name = "exited-parent"

                    async def launch(self, *_args, **_kwargs):
                        script = (
                            "import json, subprocess, sys\n"
                            "child = subprocess.Popen(\n"
                            "    [sys.executable, '-c', "
                            "'import time; time.sleep(30)']\n"
                            ")\n"
                            f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                            "print(json.dumps({'type': 'message'}), flush=True)\n"
                        )
                        return await process_launch.create_captured_subprocess(
                            [sys.executable, "-c", script],
                            start_new_session=True,
                        )

                    @staticmethod
                    def parse_event(_event: dict, result) -> None:
                        result.events.append(ChatEvent(kind="text", content="ok"))

                completed = False
                try:
                    result, restarting = await asyncio.wait_for(
                        agent._drive_backend(
                            ExitedParentBackend(), temp_dir, "prompt", None,
                            "auto", effort=0,
                        ),
                        timeout=2,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return result, restarting, child_pid
                finally:
                    # Clean up child PID if the test fails early.
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        _result, restarting, child_pid = asyncio.run(run())
        try:
            self.assertFalse(restarting)

            self.assertTrue(
                wait_for_process_exit(child_pid),
                f"child process {child_pid} survived its exited parent",
            )
        finally:
            kill_process(child_pid)

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_exited_parent_json_flood_is_bounded_and_reaped(self) -> None:
        """A child cannot keep a completed turn alive with valid JSON."""
        async def run() -> tuple[bool, int]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "flood-child.pid")
                child_script = (
                    "import json\n"
                    "while True:\n"
                    "    print(json.dumps({'type': 'message'}), flush=True)\n"
                )

                class FloodBackend:
                    name = "json-flood"

                    async def launch(self, *_args, **_kwargs):
                        script = (
                            "import json, subprocess, sys\n"
                            "child = subprocess.Popen(\n"
                            f"    [sys.executable, '-c', {child_script!r}]\n"
                            ")\n"
                            f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                            "print(json.dumps({'type': 'message'}), flush=True)\n"
                        )
                        return await process_launch.create_captured_subprocess(
                            [sys.executable, "-c", script],
                            start_new_session=True,
                        )

                    @staticmethod
                    def parse_event(_event: dict, _result) -> None:
                        return

                completed = False
                try:
                    _result, restarting = await asyncio.wait_for(
                        agent._drive_backend(
                            FloodBackend(), temp_dir, "prompt", None,
                            "auto", effort=0,
                        ),
                        timeout=2,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return restarting, child_pid
                finally:
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        restarting, child_pid = asyncio.run(run())
        try:
            self.assertFalse(restarting)
            self.assertTrue(
                wait_for_process_exit(child_pid),
                f"JSON-flood child {child_pid} survived stream cleanup",
            )
        finally:
            kill_process(child_pid)

    def test_exited_parent_keeps_finite_buffered_events(self) -> None:
        """Slow event delivery must not discard an ordinary final backlog."""
        async def run() -> list[str]:
            class BufferedBackend:
                name = "buffered-events"

                async def launch(self, *_args, **_kwargs):
                    script = (
                        "import json\n"
                        "for number in range(10):\n"
                        "    print(json.dumps({'type': 'message', "
                        "'number': number}), flush=True)\n"
                    )
                    return await process_launch.create_captured_subprocess(
                        [sys.executable, "-c", script],
                        start_new_session=os.name != "nt",
                    )

                @staticmethod
                def parse_event(event: dict, result) -> None:
                    result.events.append(ChatEvent(
                        kind="text", content=str(event["number"]),
                    ))

            async def slow_delivery(_event: ChatEvent) -> None:
                # The parent exits mid-sequence; its lines stay buffered.
                await asyncio.sleep(0.12)

            result, restarting = await asyncio.wait_for(
                agent._drive_backend(
                    BufferedBackend(), "/work", "prompt", None, "auto",
                    effort=0, on_event=slow_delivery,
                ),
                timeout=3,
            )
            self.assertFalse(restarting)
            return [event.content for event in result.events]

        self.assertEqual(
            asyncio.run(run()), [str(number) for number in range(10)],
        )

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_recognized_detached_task_with_inherited_pipes_is_preserved(
        self,
    ) -> None:
        """A recognized ``claude --bg`` child survives bounded pipe cleanup."""
        async def run() -> tuple[object, bool, int, float]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "detached-child.pid")

                class DetachedTaskBackend:
                    name = "claude"

                    async def launch(self, *_args, **_kwargs):
                        script = (
                            "import json, subprocess, sys\n"
                            "child = subprocess.Popen(\n"
                            "    [sys.executable, '-c', "
                            "'import time; time.sleep(30)']\n"
                            ")\n"
                            f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                            "print(json.dumps({'type': 'detached'}), flush=True)\n"
                        )
                        return await process_launch.create_captured_subprocess(
                            [sys.executable, "-c", script],
                            start_new_session=True,
                        )

                    @staticmethod
                    def parse_event(event: dict, result) -> None:
                        if event.get("type") == "detached":
                            append_detached_task(result, "claude", "task-123")

                completed = False
                try:
                    started = time.monotonic()
                    result, restarting = await asyncio.wait_for(
                        agent._drive_backend(
                            DetachedTaskBackend(), temp_dir, "prompt", None,
                            "auto", effort=0,
                        ),
                        timeout=3.5,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return (
                        result,
                        restarting,
                        child_pid,
                        time.monotonic() - started,
                    )
                finally:
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        result, restarting, child_pid, elapsed = asyncio.run(run())
        try:
            self.assertFalse(restarting)
            self.assertEqual(
                [(task.backend_name, task.task_id) for task in result.detached_tasks],
                [("claude", "task-123")],
            )
            self.assertLess(elapsed, 3.5)
            self.assertTrue(
                process_is_running(child_pid),
                "recognized detached task was killed during stream cleanup",
            )
        finally:
            kill_process(child_pid)

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_exited_parent_with_closed_pipes_is_reaped(self) -> None:
        """A same-group child cannot evade teardown by closing its pipes."""
        async def run() -> tuple[bool, int]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "child.pid")

                class ClosedPipeChildBackend:
                    name = "closed-pipe-child"

                    async def launch(self, *_args, **_kwargs):
                        script = (
                            "import json, subprocess, sys\n"
                            "child = subprocess.Popen(\n"
                            "    [sys.executable, '-c', "
                            "'import time; time.sleep(30)'], "
                            "stdout=subprocess.DEVNULL, "
                            "stderr=subprocess.DEVNULL\n"
                            ")\n"
                            f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                            "print(json.dumps({'type': 'message'}), flush=True)\n"
                        )
                        return await process_launch.create_captured_subprocess(
                            [sys.executable, "-c", script],
                            start_new_session=True,
                        )

                    @staticmethod
                    def parse_event(_event: dict, result) -> None:
                        result.events.append(ChatEvent(kind="text", content="ok"))

                completed = False
                try:
                    _result, restarting = await asyncio.wait_for(
                        agent._drive_backend(
                            ClosedPipeChildBackend(), temp_dir, "prompt", None,
                            "auto", effort=0,
                        ),
                        timeout=2,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return restarting, child_pid
                finally:
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        restarting, child_pid = asyncio.run(run())
        try:
            self.assertFalse(restarting)

            self.assertTrue(
                wait_for_process_exit(child_pid),
                f"closed-pipe child {child_pid} survived normal cleanup",
            )
        finally:
            kill_process(child_pid)

    @unittest.skipIf(os.name == "nt", "POSIX process group behavior")
    def test_internal_drain_reaps_exited_parent_with_inherited_pipes(self) -> None:
        async def run() -> tuple[str, int]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "child.pid")
                script = (
                    "import json, subprocess, sys\n"
                    "child = subprocess.Popen(\n"
                    "    [sys.executable, '-c', "
                    "'import time; time.sleep(30)'], "
                    "stdout=subprocess.DEVNULL\n"
                    ")\n"
                    f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                    "print(json.dumps({'text': 'summary'}), flush=True)\n"
                )
                process = await process_launch.create_captured_subprocess(
                    [sys.executable, "-c", script],
                    start_new_session=True,
                )

                class _DrainErrorBackend:
                    @staticmethod
                    def extract_agent_text(event: dict) -> str:
                        return event.get("text", "")

                completed = False
                try:
                    text = await asyncio.wait_for(
                        utils.drain_llm_subprocess(
                            process, _DrainErrorBackend(), "internal test",
                        ),
                        timeout=2,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return text, child_pid
                finally:
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        text, child_pid = asyncio.run(run())
        try:
            self.assertEqual(text, "summary")

            self.assertTrue(
                wait_for_process_exit(child_pid),
                f"child process {child_pid} survived internal drain cleanup",
            )
        finally:
            kill_process(child_pid)

    @unittest.skipIf(os.name == "nt", "POSIX setsid behavior")
    def test_detached_stderr_child_cannot_hang_turn_cleanup(self) -> None:
        """A descendant outside the owned group must not hold /stop forever."""
        async def run() -> tuple[float, int]:
            with tempfile.TemporaryDirectory() as temp_dir:
                pid_path = os.path.join(temp_dir, "detached-child.pid")

                class DetachedStderrBackend:
                    name = "detached-stderr"

                    async def launch(self, *_args, **_kwargs):
                        script = (
                            "import json, os, subprocess, sys\n"
                            "child = subprocess.Popen(\n"
                            "    [sys.executable, '-c', "
                            "'import time; time.sleep(4)'], "
                            "stdout=subprocess.DEVNULL, preexec_fn=os.setsid\n"
                            ")\n"
                            f"open({pid_path!r}, 'w').write(str(child.pid))\n"
                            "print(json.dumps({'type': 'message'}), flush=True)\n"
                        )
                        return await process_launch.create_captured_subprocess(
                            [sys.executable, "-c", script],
                            start_new_session=True,
                        )

                    @staticmethod
                    def parse_event(_event: dict, result) -> None:
                        result.events.append(ChatEvent(kind="text", content="ok"))

                completed = False
                try:
                    started = time.monotonic()
                    await asyncio.wait_for(
                        agent._drive_backend(
                            DetachedStderrBackend(), temp_dir, "prompt", None,
                            "auto", effort=0,
                        ),
                        timeout=2.5,
                    )
                    with open(pid_path, encoding="utf-8") as file_handle:
                        child_pid = int(file_handle.read())
                    completed = True
                    return time.monotonic() - started, child_pid
                finally:
                    if not completed and os.path.exists(pid_path):
                        with open(pid_path, encoding="utf-8") as file_handle:
                            child_pid = int(file_handle.read())
                        kill_process(child_pid)

        elapsed, child_pid = asyncio.run(run())
        try:
            self.assertLess(elapsed, 2.5)
        finally:
            kill_process(child_pid)


if __name__ == "__main__":
    unittest.main()
