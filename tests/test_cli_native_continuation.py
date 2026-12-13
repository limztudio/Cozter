"""Native CLI continuity is exact, execution-scoped and entirely offline."""

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from Cozter import execution_state
from Cozter.backends_agent import claude_code, codex, copilot, grok
from Cozter.backends_agent.base import AgentResult, NativeSessionUnavailableError
from Cozter.utils import kill_and_wait


_SESSION_ID = "01a126fa-e54a-7753-8078-3e31ff8fc962"
_OTHER_SESSION_ID = "f53ba06b-a880-4e59-93ea-bd623b0b922b"
_CASES = (
    (codex, codex.CodexBackend, "gpt-6.1-sol"),
    (claude_code, claude_code.ClaudeCodeBackend, "opus"),
    (copilot, copilot.CopilotBackend, "fixture-model"),
    (grok, grok.GrokBackend, "grok-4.7"),
)


class NativeCliContinuationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.workspace_path = self.enterContext(tempfile.TemporaryDirectory())
        self.account_home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, {"COPILOT_HOME": self.account_home}))

    @asynccontextmanager
    async def scope(self, backend, model, *, job="job", worker="worker", approval="full", effort=100):
        async with execution_state.execution_scope(self.workspace_path, job, "synthetic offline task"):
            with execution_state.worker_scope(worker):
                async with execution_state.backend_scope(backend.name, model, approval, effort) as record:
                    yield record

    async def launch(self, module, backend, model, *, compaction=False, approval="full", effort=100):
        factory = "create_captured_subprocess" if module is grok else "create_prompt_subprocess"
        process = mock.Mock()
        with (
            mock.patch.object(module, "executable_command", return_value=[backend.name]),
            mock.patch.object(module, factory, mock.AsyncMock(return_value=process)) as create,
        ):
            await backend.launch(self.workspace_path, "portable evidence and remaining scope", model, approval,
                                 compaction=compaction, effort=effort)
        return list(create.await_args.args[0]), create.await_args, process

    def started_event(self, module, native_id):
        if module is codex:
            return {"type": "thread.started", "thread_id": native_id}
        if module is copilot:
            return {"type": "session.start", "data": {"sessionId": native_id}}
        return {"type": "system", "subtype": "init", "session_id": native_id}

    def error_event(self, module, message):
        if module is claude_code:
            return {"type": "result", "subtype": "error_during_execution", "is_error": True,
                    "result": message}
        if module is copilot:
            return {"type": "session.error", "data": {"message": message}}
        return {"type": "error", "message": message}

    async def confirm_native(self, module, backend, record, native_id=_SESSION_ID):
        if module is copilot:
            native_id = record.get("native_candidate_session_id")
            # Use the CLI save folder layout, not real user home.
            (record.directory / "copilot-home" / "session-state" / native_id).mkdir(parents=True)
        backend.parse_event(self.started_event(module, native_id), AgentResult())
        await record.flush()
        self.assertEqual(record.get("native_session_id"), native_id)
        return native_id

    async def test_no_execution_context_preserves_private_stateless_launches(self):
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                command, _, process = await self.launch(module, backend, model)
                self.assertNotIn("--resume", command)
                self.assertNotIn("resume", command)
                if module is codex:
                    self.assertIn("--ephemeral", command)
                if module is claude_code:
                    self.assertIn("--no-session-persistence", command)
                await backend.cleanup_process(process)

    async def test_all_four_capture_confirmed_ids_and_resume_after_execution_reload(self):
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model, job=backend.name) as record:
                    command, call, process = await self.launch(module, backend, model)
                    self.assertNotIn("--ephemeral", command)
                    self.assertNotIn("--no-session-persistence", command)
                    self.assertNotIn("--resume", command)
                    native_id = await self.confirm_native(module, backend, record)
                    home = call.kwargs.get("env", {}).get("COPILOT_HOME")
                    await backend.cleanup_process(process)
                    if module is copilot:
                        self.assertTrue(Path(home).is_dir())
                        self.assertEqual(record.get("native_home"), "copilot-home")
                # Fresh Execution objects still load the saved native ID.
                async with self.scope(backend, model, job=backend.name) as record:
                    self.assertEqual(record.get("native_session_id"), native_id)
                    command, call, process = await self.launch(module, backend, model)
                    flag = "resume" if module is codex else "--resume"
                    self.assertEqual(command[command.index(flag) + 1], native_id)
                    self.assertFalse(any(argument in ("--last", "--continue", "-c") for argument in command
                                         if module is not codex))
                    self.assertNotIn("--fork-session", command)
                    self.assertNotIn("--restore-code", command)
                    self.assertNotIn("--ephemeral", command)
                    if module is copilot:
                        self.assertEqual(call.kwargs["env"]["COPILOT_HOME"], home)
                        self.assertIn("--sync-session=off", command)
                        self.assertNotIn("--session-id", command)
                    await backend.cleanup_process(process)

    async def test_compaction_ignores_an_outer_execution_record(self):
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id=_SESSION_ID)
                    snapshot = record.get("native_session_id")
                    command, _, process = await self.launch(module, backend, model, compaction=True,
                                                     approval="deny")
                    self.assertNotIn("--resume", command)
                    self.assertNotIn("resume", command)
                    self.assertNotIn(_SESSION_ID, command)
                    self.assertEqual(record.get("native_session_id"), snapshot)
                    if module is codex:
                        self.assertIn("--ephemeral", command)
                    if module is claude_code:
                        self.assertIn("--no-session-persistence", command)
                    await backend.cleanup_process(process)

    async def test_current_model_permission_effort_options_survive_resume(self):
        expected = {
            "codex": ("--dangerously-bypass-approvals-and-sandbox", "model_reasoning_effort=ultra"),
            "claude_code": ("--dangerously-skip-permissions", "max"),
            "copilot": ("--yolo", "max"),
            "grok": ("--always-approve", "xhigh"),
        }
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id=_SESSION_ID)
                    if module is copilot:
                        (record.directory / "copilot-home" / "session-state" / _SESSION_ID).mkdir(parents=True)
                    command, _, process = await self.launch(module, backend, model)
                    self.assertIn(model, command)
                    for value in expected[backend.name]:
                        self.assertIn(value, command)
                    if module is codex:
                        self.assertLess(command.index("-C"), command.index("resume"))
                        self.assertLess(command.index(expected[backend.name][0]), command.index("resume"))
                    await backend.cleanup_process(process)

    async def test_ids_cannot_be_names_prefixes_paths_flags_or_cross_worker_events(self):
        bad = (None, True, 1, "--last", "previous", "../../session", _SESSION_ID[:8], _SESSION_ID + "\n", [], {})
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id=_SESSION_ID)
                    for value in bad:
                        backend.parse_event(self.started_event(module, value), AgentResult())
                    backend.parse_event(self.started_event(module, _OTHER_SESSION_ID), AgentResult())
                    self.assertEqual(record.get("native_session_id"), _SESSION_ID)

    async def test_invalid_persisted_id_is_cleared_before_a_fresh_launch(self):
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id="--last")
                    command, _, process = await self.launch(module, backend, model)
                    self.assertNotIn("--last", command)
                    self.assertNotIn("resume", command)
                    self.assertNotIn("--resume", command)
                    self.assertIsNone(record.get("native_session_id"))
                    await backend.cleanup_process(process)

    async def test_copilot_unconfirmed_candidate_never_becomes_a_resume_target(self):
        backend = copilot.CopilotBackend()
        async with self.scope(backend, "fixture-model") as record:
            first, _, process = await self.launch(copilot, backend, "fixture-model")
            candidate = first[first.index("--session-id") + 1]
            backend.parse_event(self.started_event(copilot, _OTHER_SESSION_ID), AgentResult())
            self.assertIsNone(record.get("native_session_id"))
            await backend.cleanup_process(process)
        async with self.scope(backend, "fixture-model") as record:
            second, _, process = await self.launch(copilot, backend, "fixture-model")
            self.assertNotIn("--resume", second)
            self.assertNotEqual(second[second.index("--session-id") + 1], candidate)
            await backend.cleanup_process(process)

    async def test_copilot_missing_owned_native_state_requests_bootstrap_before_process_launch(self):
        backend = copilot.CopilotBackend()
        async with self.scope(backend, "fixture-model") as record:
            await record.save(native_session_id=_SESSION_ID)
            with (
                mock.patch.object(copilot, "create_prompt_subprocess", new=mock.AsyncMock()) as create,
                mock.patch.object(copilot, "executable_command") as executable,
            ):
                with self.assertRaises(NativeSessionUnavailableError) as raised:
                    await backend.launch(
                        self.workspace_path, "incremental guidance only", "fixture-model", "full", effort=100,
                    )
                create.assert_not_awaited()
                executable.assert_not_called()
            self.assertEqual(raised.exception.backend_name, backend.name)
            self.assertEqual(raised.exception.native_session_id, _SESSION_ID)
            self.assertIsNone(record.get("native_session_id"))
            self.assertEqual(record.get("native_unavailable_session_id"), _SESSION_ID)
            self.assertTrue(record.get("native_resume_unavailable"))
            self.assertFalse(record.get("native_resume_attempted"))
            self.assertFalse(record.get("native_tools_started"))

            command, _, process = await self.launch(copilot, backend, "fixture-model")
            self.assertNotIn("--resume", command)
            self.assertIn("--session-id", command)
            self.assertIn("fixture-model", command)
            self.assertIn("--yolo", command)
            self.assertIn("max", command)
            self.assertIsNone(record.get("native_session_id"))
            self.assertEqual(record.get("native_unavailable_session_id"), _SESSION_ID)
            await backend.cleanup_process(process)

    async def test_copilot_private_home_rejects_links_outside_execution_state(self):
        backend = copilot.CopilotBackend()
        async with self.scope(backend, "fixture-model") as record:
            home = record.directory / "copilot-home"
            home.mkdir()
            target = Path(self.account_home) / "other-session-state"
            target.mkdir()
            try:
                (home / "session-state").symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")
            with self.assertRaisesRegex(RuntimeError, "inside its execution home"):
                await self.launch(copilot, backend, "fixture-model")
            self.assertEqual(list(target.iterdir()), [])

    async def test_exact_missing_session_flag_is_only_set_before_native_activity(self):
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id=_SESSION_ID, native_resume_attempted=True,
                                      native_tools_started=False)
                    # Wrong IDs or provider errors allow no fresh run.
                    for message in (f"No session found with ID: {_OTHER_SESSION_ID}",
                                    f"Tool said: No session found with ID: {_SESSION_ID}",
                                    "Provider unavailable", "Authentication failed"):
                        backend.parse_event(self.error_event(module, message), AgentResult())
                        self.assertFalse(record.get("native_resume_unavailable"))
                    backend.parse_event(self.error_event(module, f"No session found with ID: {_SESSION_ID}"),
                                        AgentResult())
                    self.assertTrue(record.get("native_resume_unavailable"))
                    self.assertIsNone(record.get("native_session_id"))
                    for provider_missing in (
                        f"Error: thread/resume: thread/resume failed: no rollout found for thread id {_SESSION_ID} (code -32600)",
                        f"no rollout found for conversation id {_SESSION_ID}",
                        f"Error: No session, task, or name matched '{_SESSION_ID}'.",
                        f"No conversation found with session ID: {_SESSION_ID}",
                        f'warning: conversation "{_SESSION_ID}" not found',
                    ):
                        await record.save(native_session_id=_SESSION_ID, native_resume_attempted=True,
                                          native_resume_unavailable=False, native_tools_started=False)
                        backend.parse_event(self.error_event(module, provider_missing), AgentResult())
                        self.assertTrue(record.get("native_resume_unavailable"))
                        self.assertIsNone(record.get("native_session_id"))
                    await record.save(native_session_id=_SESSION_ID, native_resume_attempted=True,
                                      native_resume_unavailable=False, native_tools_started=False)
                    activity = ({"type": "turn.started"} if module is codex else
                                {"type": "assistant.message", "data": {"content": "started"}}
                                if module is copilot else
                                {"type": "assistant", "message": {"content": []}})
                    backend.parse_event(activity, AgentResult())
                    backend.parse_event(self.error_event(module, f"No session found with ID: {_SESSION_ID}"),
                                        AgentResult())
                    self.assertFalse(record.get("native_resume_unavailable"))
                    self.assertEqual(record.get("native_session_id"), _SESSION_ID)

    async def test_resumed_cli_processes_remain_owned_and_cancellable(self):
        script = "import json,sys,time; print(json.dumps(sys.argv[1:]),flush=True); time.sleep(3600)"
        for module, backend_class, model in _CASES:
            with self.subTest(backend=backend_class.name):
                backend = backend_class()
                async with self.scope(backend, model) as record:
                    await record.save(native_session_id=_SESSION_ID)
                    if module is copilot:
                        (record.directory / "copilot-home" / "session-state" / _SESSION_ID).mkdir(parents=True)
                    launched = asyncio.Event()
                    processes = []

                    async def worker():
                        process = await backend.launch(self.workspace_path, "offline test", model, "full", effort=100)
                        processes.append(process)
                        try:
                            args = json.loads(await process.stdout.readline())
                            flag = "resume" if module is codex else "--resume"
                            self.assertEqual(args[args.index(flag) + 1], _SESSION_ID)
                            launched.set()
                            await process.wait()
                        finally:
                            await kill_and_wait(process)
                            await backend.cleanup_process(process)

                    with mock.patch.object(module, "executable_command",
                                           return_value=[sys.executable, "-c", script]):
                        task = asyncio.create_task(worker())
                        try:
                            await asyncio.wait_for(launched.wait(), 5)
                            task.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await asyncio.wait_for(task, 5)
                        finally:
                            if not task.done():
                                task.cancel()
                                await asyncio.gather(task, return_exceptions=True)
                    self.assertIsNotNone(processes[0].returncode)
                    self.assertEqual(record.get("native_session_id"), _SESSION_ID)
