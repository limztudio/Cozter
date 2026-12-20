"""Backend regressions found while reviewing launch and attachment ownership."""

import asyncio
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

from Cozter.backends_agent import claude_code, copilot, grok, _openai_agent as openai_agent
from Cozter import process_launch
from Cozter import utils
from Cozter.tests.helpers import OfflineHttpBackend


_FIXTURE_PYTHON = getattr(sys, "_base_executable", None) or sys.executable


class HttpAttachmentMarkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_uppercase_attachment_marker_reaches_http_payload(self):
        prompt = "[Photo ATTACHMENT SAVED TO: photo.png]"
        parts = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": "fixture"}}]
        with (
            mock.patch.object(openai_agent, "_vision_parts_for_prompt", return_value=parts) as prepare,
            mock.patch.object(openai_agent, "_stream_completion", return_value=("done", "", [])) as stream,
        ):
            await OfflineHttpBackend()._run_agent(mock.Mock(), ".", prompt, "model", "deny", False, 0)
        prepare.assert_called_once_with(prompt, ".")
        self.assertEqual(stream.await_args.args[1]["messages"][1]["content"], parts)


class CapturedLaunchCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_temporary_resource_creation_removes_completed_resource(self):
        for module, backend, creator, directory in (
            (grok, grok.GrokBackend(), "_write_prompt_file", False),
            (copilot, copilot.CopilotBackend(), "_create_isolated_copilot_home", True),
        ):
            with self.subTest(backend=backend.name), tempfile.TemporaryDirectory() as root:
                started, release = threading.Event(), threading.Event()
                path = os.path.join(root, "temporary")

                def create(*args, **kwargs):
                    started.set()
                    if not release.wait(5):
                        raise TimeoutError("creation did not resume")
                    if directory:
                        os.mkdir(path)
                    else:
                        with open(path, "w", encoding="utf-8") as handle:
                            handle.write("private prompt")
                    return path

                with mock.patch.object(module, creator, side_effect=create):
                    task = asyncio.create_task(backend.launch(root, "prompt", None, "deny", compaction=True))
                    try:
                        self.assertTrue(await asyncio.to_thread(started.wait, 3))
                        task.cancel()
                        await asyncio.sleep(0)
                        release.set()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                        self.assertFalse(os.path.exists(path))
                    finally:
                        release.set()
                        await asyncio.gather(task, return_exceptions=True)

    async def test_cancelled_captured_creation_reaps_process_before_return(self):
        original = process_launch.create_piped_subprocess
        started, release = asyncio.Event(), asyncio.Event()
        processes = []

        async def delayed_creation(*args, **kwargs):
            process = await original(*args, **kwargs)
            processes.append(process)
            started.set()
            await release.wait()
            return process

        with mock.patch.object(process_launch, "create_piped_subprocess", side_effect=delayed_creation):
            launch = asyncio.create_task(process_launch.create_captured_subprocess(
                [_FIXTURE_PYTHON, "-B", "-c", "import time; time.sleep(120)"],
            ))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                launch.cancel()
                await asyncio.sleep(0)
                launch.cancel()
                await asyncio.sleep(0)
                self.assertFalse(launch.done())
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(launch, timeout=5)
                self.assertIsNotNone(processes[0].returncode)
            finally:
                release.set()
                if not launch.done():
                    launch.cancel()
                await asyncio.gather(launch, return_exceptions=True)
                for process in processes:
                    if process.returncode is None:
                        await utils.kill_and_wait(process)
                    utils.close_subprocess_pipe(process, 1)
                    utils.close_subprocess_pipe(process, 2)

    async def test_claude_startup_cancel_uses_launcher_only_cleanup(self):
        started, release = asyncio.Event(), asyncio.Event()
        process = mock.Mock(returncode=0)

        async def delayed_creation(*args, **kwargs):
            started.set()
            await release.wait()
            return process

        with (
            mock.patch.object(process_launch, "create_piped_subprocess", side_effect=delayed_creation),
            mock.patch.object(claude_code, "_stop_claude_command_launcher", new=mock.AsyncMock()) as stop,
            mock.patch.object(process_launch, "reap_failed_subprocess", new=mock.AsyncMock()) as reap_tree,
        ):
            launch = asyncio.create_task(claude_code._run_claude_command(["fixture"], cwd="."))
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
                launch.cancel()
                await asyncio.sleep(0)
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(launch, timeout=1)
            finally:
                release.set()
                if not launch.done():
                    launch.cancel()
                await asyncio.gather(launch, return_exceptions=True)
        stop.assert_awaited_once_with(process)
        reap_tree.assert_not_awaited()

    async def test_grok_cancelled_creation_keeps_prompt_until_process_is_reaped(self):
        original = process_launch.create_piped_subprocess
        started, release = asyncio.Event(), asyncio.Event()
        processes, prompt_paths = [], []

        async def delayed_creation(command, **kwargs):
            prompt_paths.append(command[command.index("--prompt-file") + 1])
            process = await original(
                [_FIXTURE_PYTHON, "-B", "-c", "import time; time.sleep(120)"], **kwargs,
            )
            processes.append(process)
            started.set()
            await release.wait()
            return process

        with tempfile.TemporaryDirectory() as workspace, mock.patch.object(
            process_launch, "create_piped_subprocess", side_effect=delayed_creation,
        ):
            launch = asyncio.create_task(grok.GrokBackend().launch(workspace, "fixture", None, "deny"))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                launch.cancel()
                await asyncio.sleep(0)
                self.assertTrue(os.path.exists(prompt_paths[0]))
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(launch, timeout=5)
                self.assertIsNotNone(processes[0].returncode)
                self.assertFalse(os.path.exists(prompt_paths[0]))
            finally:
                release.set()
                if not launch.done():
                    launch.cancel()
                await asyncio.gather(launch, return_exceptions=True)
                for process in processes:
                    if process.returncode is None:
                        await utils.kill_and_wait(process)
                    utils.close_subprocess_pipe(process, 1)
                    utils.close_subprocess_pipe(process, 2)


if __name__ == "__main__":
    unittest.main()
