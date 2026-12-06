"""An unfinished request keeps its place until its full scope is complete."""

import asyncio
import os
import tempfile
import unittest
from unittest import mock

from Cozter.tests.helpers import persist_queue_entry

from Cozter import agent, execution_state, session, workspace
from Cozter.backends_agent.base import AgentResult, ChatEvent
from Cozter.tests.test_reply_delivery import ReplyDeliveryBot


class JobContinuationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(workspace, "CONFIG_DIR", self.temp_dir))
        self.enterContext(mock.patch.object(
            workspace, "get_run_config",
            return_value=("flexible", "", "", "full", "meta"),
        ))
        self.enterContext(mock.patch.object(agent, "_run_post_turn_maintenance", mock.AsyncMock()))
        self.bot = ReplyDeliveryBot(self.temp_dir, fail_final=False)
        self.session_id = session.create_session(self.temp_dir, name="Original job")["id"]

    async def asyncTearDown(self):
        await agent._wait_for_pending_session_writes(self.temp_dir)
        await asyncio.sleep(0)

    async def enqueue(self, text, *, ephemeral=False, bot=None):
        bot = bot or self.bot
        entry_id = await persist_queue_entry(bot, "u1", text, "chat", ephemeral=ephemeral)
        bot._ensure_message_queue("u1").put_nowait((text, "chat", entry_id, ephemeral))
        return entry_id

    def final(self, text="Full original request completed", *, session_id=None):
        return AgentResult(
            text=text, session_id=session_id or self.session_id,
            events=[ChatEvent(kind="text", content=text)],
        )

    def partial(self, *, reason="worker_budget", session_id=None):
        return AgentResult(
            text="PARTIAL: repair completed; release remains unfinished",
            error="Worker allowance exhausted.",
            continue_instruction="Verify all targets, then commit and push the completed work",
            continuation_reason=reason,
            continuation_checkpoint={
                "request": "Repair every source and verify, commit, and push all work",
                "pending": ["Verify every source", "Commit and push the completed work"],
                "reports": [{"instruction": "Repair every source", "report": "All repairs are retained"}],
                "latest_draft": "Repair completed; release remains unfinished",
                "truncated": False,
            },
            session_id=session_id or self.session_id,
        )

    async def test_worker_exhaustion_gets_fresh_attempt_before_next_job(self):
        """Exercise worker exhaustion with a real saved continuation before later work."""
        original = "Repair every source and verify, commit, and push all work"
        later = "Start an unrelated scheduled optimization"
        await self.enqueue(original)
        await self.enqueue(later, ephemeral=True)
        calls = []
        budgets = []

        async def implementation(turn, prompt, workspace_path, *_args, **kwargs):
            calls.append((prompt, workspace_path, kwargs.get("session_id")))
            budgets.append(agent._TURN_BUDGET.get())
            turn.session_id = kwargs.get("session_id") or self.session_id
            if len(calls) == 1:
                budget = agent._TURN_BUDGET.get()
                budget.pending = ["Verify every source", "Commit and push the completed work"]
                budget.reports = [("Repair every source", "All repairs are retained")]
                raise agent._TurnBudgetExhaustedError("worker allowance reached")
            if prompt == later:
                return self.final("Later task completed", session_id=turn.session_id)
            return self.final(session_id=turn.session_id)

        with mock.patch.object(agent, "_run_turn_impl", implementation):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0], original)
        self.assertIn(original, calls[1][0])
        self.assertIn("Verify every source", calls[1][0])
        self.assertIn("Commit and push the completed work", calls[1][0])
        self.assertIn("All repairs are retained", calls[1][0])
        self.assertEqual(calls[1][2], self.session_id)
        self.assertEqual(calls[2][0], later)
        self.assertIsNot(budgets[0], budgets[1])
        self.assertFalse(hasattr(budgets[1], "deadline"))
        self.assertLess(self.bot.sent.index("Full original request completed"),
                        self.bot.sent.index("Later task completed"))
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_judge_continuations_finish_before_next_job(self):
        await self.enqueue("Finish the entire original request")
        await self.enqueue("Later request")
        attempts = 5
        calls = []
        budgets = []

        async def run(prompt, _workspace_path, **_kwargs):
            calls.append(prompt)
            budgets.append(agent._TURN_BUDGET.get())
            if len(calls) <= attempts:
                return AgentResult(text="Completed one more target", session_id=self.session_id,
                                   continue_instruction="Finish the targets still remaining")
            return self.final("Later completed" if prompt == "Later request" else "Entire scope completed")

        with mock.patch.object(agent, "run", run):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), attempts + 2)
        self.assertTrue(all("Finish the entire original request" in prompt for prompt in calls[:-1]))
        self.assertEqual(calls[-1], "Later request")
        self.assertEqual(len({id(budget) for budget in budgets}), len(budgets))
        self.assertIn("Entire scope completed", self.bot.sent)
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_update_checkpoint_survives_restart_with_scheduled_session_and_workspace(self):
        original = "Repair every source and verify, commit, and push all work"
        entry = await self.enqueue(original, ephemeral=True)
        await self.enqueue("Later request")
        first_calls = []
        artifact = os.path.join(self.temp_dir, "retained.txt")
        with open(artifact, "w", encoding="utf-8") as stream:
            stream.write("Retained repair evidence")

        async def pause_for_update(prompt, workspace_path, **kwargs):
            first_calls.append((prompt, workspace_path, kwargs["session_id"]))
            self.bot._update_restart_pending = True
            result = self.partial(session_id=kwargs["session_id"])
            result.events.append(ChatEvent(kind="attachment", content=artifact))
            result.usage = {"input_tokens": 3}
            return result

        with mock.patch.object(agent, "run", pause_for_update):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(first_calls), 1)
        scheduled_session_id = first_calls[0][2]
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["workspace_path"], self.temp_dir)
        self.assertEqual(saved["session_id"], scheduled_session_id)
        self.assertEqual(saved["request"], original)
        self.assertEqual(saved["attempts"], 1)
        self.assertIsNotNone(session.load_session(self.temp_dir, scheduled_session_id))
        self.assertEqual([item["text"] for item in self.bot._read_queue_file()["u1"]],
                         [original, "Later request"])

        switched_workspace = self.enterContext(tempfile.TemporaryDirectory())
        restarted = ReplyDeliveryBot(switched_workspace, fail_final=False)
        resumed_calls = []

        async def finish_after_restart(prompt, workspace_path, **kwargs):
            resumed_calls.append((prompt, workspace_path, kwargs.get("session_id")))
            result = self.final("Later completed" if prompt == "Later request" else "Original completed",
                                session_id=kwargs.get("session_id") or self.session_id)
            result.usage = {"input_tokens": 7}
            return result

        with (mock.patch.object(restarted, "_start_queue_drain"),
              mock.patch.object(agent, "run", finish_after_restart),
              mock.patch.object(restarted, "_stage_reply_delivery",
                                wraps=restarted._stage_reply_delivery) as stage):
            await restarted.restore_queues()
            await asyncio.wait_for(restarted._drain_message_queue("u1"), timeout=2)

        self.assertEqual(resumed_calls[0][1:], (self.temp_dir, scheduled_session_id))
        self.assertIn(original, resumed_calls[0][0])
        self.assertIn("All repairs are retained", resumed_calls[0][0])
        self.assertIn("Commit and push the completed work", resumed_calls[0][0])
        self.assertEqual(resumed_calls[1][0:2], ("Later request", switched_workspace))
        completed = stage.await_args_list[0].args[4]
        self.assertEqual(completed.usage, {"input_tokens": 10})
        self.assertEqual([event.content for event in completed.events if event.kind == "attachment"],
                         [artifact])
        self.assertIsNone(session.load_session(self.temp_dir, scheduled_session_id))
        self.assertEqual(restarted._read_queue_file(), {})

    async def test_shutdown_keeps_scheduled_session_and_completed_checkpoint(self):
        original = "Repair every source and verify, commit, and push all work"
        entry = await self.enqueue(original, ephemeral=True)
        await self.enqueue("Later request")
        first_calls = []

        async def interrupted(prompt, workspace_path, **kwargs):
            first_calls.append((prompt, workspace_path, kwargs["session_id"]))
            if len(first_calls) == 1:
                return self.partial(reason="worker_budget", session_id=kwargs["session_id"])
            raise asyncio.CancelledError

        with mock.patch.object(agent, "run", interrupted):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(first_calls), 2)
        scheduled_session_id = first_calls[0][2]
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["session_id"], scheduled_session_id)
        self.assertEqual(saved["checkpoint"]["pending"],
                         ["Verify every source", "Commit and push the completed work"])
        self.assertIsNotNone(session.load_session(self.temp_dir, scheduled_session_id))
        self.assertEqual(len(self.bot._read_queue_file()["u1"]), 2)

        restarted = ReplyDeliveryBot(self.temp_dir, fail_final=False)
        calls = []

        async def resumed(prompt, workspace_path, **kwargs):
            calls.append((prompt, workspace_path, kwargs.get("session_id")))
            return self.final(session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(restarted, "_start_queue_drain"),
              mock.patch.object(agent, "run", resumed)):
            await restarted.restore_queues()
            await asyncio.wait_for(restarted._drain_message_queue("u1"), timeout=2)

        self.assertEqual(calls[0][1:], (self.temp_dir, scheduled_session_id))
        self.assertIn("All repairs are retained", calls[0][0])
        self.assertEqual(calls[1][0], "Later request")
        self.assertIsNone(session.load_session(self.temp_dir, scheduled_session_id))
        self.assertEqual(restarted._read_queue_file(), {})

    async def test_unexpected_provider_exception_pauses_current_job(self):
        original = "Complete the full repair and verification"
        entry = await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        with mock.patch.object(agent, "run", mock.AsyncMock(side_effect=OSError("connection reset"))) as run:
            with self.assertLogs("Cozter.backends_bot.base", level="ERROR"):
                await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)
            run.assert_awaited_once()

        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["request"], original)
        self.assertEqual([item["text"] for item in self.bot._read_queue_file()["u1"]],
                         [original, "Later scheduled task"])

    async def test_provider_error_blocks_later_jobs_and_plain_reply_resumes_original(self):
        original = "Finish all requested repairs and release verification"
        entry = await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        with mock.patch.object(agent, "run", mock.AsyncMock(return_value=AgentResult(
            text="Authentication is unavailable", error="invalid API key", session_id=self.session_id,
        ))) as first:
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)
            first.assert_awaited_once()

        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["request"], original)
        self.assertEqual([item["text"] for item in self.bot._read_queue_file()["u1"]],
                         [original, "Later scheduled task"])

        restarted = ReplyDeliveryBot(self.temp_dir, fail_final=False)
        with (mock.patch.object(restarted, "_start_queue_drain"),
              mock.patch.object(agent, "run", mock.AsyncMock()) as run):
            await restarted.restore_queues()
            await restarted._drain_message_queue("u1")
            run.assert_not_awaited()

        calls = []

        async def resume(prompt, _workspace_path, **kwargs):
            calls.append((prompt, kwargs.get("session_id")))
            return self.final("Later completed" if prompt == "Later scheduled task" else "Original completed",
                              session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(agent, "run", resume),
              mock.patch.object(restarted, "_start_queue_drain")):
            await asyncio.wait_for(restarted._dispatch_ai(
                restarted.make_context("u1", "chat"), "Credentials repaired; continue the original request",
            ), timeout=2)
            await asyncio.wait_for(restarted._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), 2)
        self.assertIn(original, calls[0][0])
        self.assertIn("Credentials repaired", calls[0][0])
        self.assertEqual(calls[0][1], self.session_id)
        self.assertEqual(calls[1][0], "Later scheduled task")
        self.assertEqual(restarted._read_queue_file(), {})

    async def test_await_keeps_current_job_ahead_of_scheduled_backlog(self):
        original = "Finish release after choosing its target"
        entry = await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        question = AgentResult(
            text="Which target should I release? [[await]]", session_id=self.session_id,
            events=[ChatEvent(kind="text", content="Which target should I release? [[await]]")],
        )
        with mock.patch.object(agent, "run", mock.AsyncMock(return_value=question)) as run:
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)
            run.assert_awaited_once()

        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual([item["text"] for item in self.bot._read_queue_file()["u1"]],
                         [original, "Later scheduled task"])
        calls = []

        async def finish(prompt, _workspace_path, **kwargs):
            calls.append(prompt)
            return self.final(session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(agent, "run", finish),
              mock.patch.object(self.bot, "_start_queue_drain")):
            await asyncio.wait_for(self.bot._dispatch_ai(
                self.bot.make_context("u1", "chat"), "Use the staging target",
            ), timeout=2)
            await self.bot._drain_message_queue("u1")

        self.assertEqual(len(calls), 2)
        self.assertIn(original, calls[0])
        self.assertIn("Use the staging target", calls[0])
        self.assertEqual(calls[1], "Later scheduled task")
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_stop_discards_paused_job_and_checkpoint_cannot_resurrect_it(self):
        entry = await self.enqueue("Original unfinished job")
        await self.enqueue("Later job")
        with mock.patch.object(agent, "run", mock.AsyncMock(return_value=AgentResult(
            text="Provider unavailable", error="service unavailable", session_id=self.session_id,
        ))):
            await self.bot._drain_message_queue("u1")
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")

        await self.bot.cmd_stop(self.bot.make_context("u1", "chat", command="stop"))
        self.assertEqual(self.bot._read_queue_file(), {})
        self.assertTrue(self.bot._message_queues["u1"].empty())
        self.assertNotIn("u1", self.bot._awaiting_answer)
        self.assertIn("Cancelled.", self.bot.sent)
        self.assertFalse(await self.bot._save_job_checkpoint("u1", entry, saved))
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_stop_cleans_up_retained_paused_scheduled_session(self):
        entry = await self.enqueue("Unfinished scheduled repair", ephemeral=True)
        await self.enqueue("Later request")

        async def unavailable(_prompt, _workspace_path, **kwargs):
            return AgentResult(text="Provider unavailable", error="service unavailable",
                               session_id=kwargs["session_id"])

        with mock.patch.object(agent, "run", unavailable):
            await self.bot._drain_message_queue("u1")

        saved = await self.bot._load_job_checkpoint("u1", entry)
        scheduled_session_id = saved["session_id"]
        self.assertEqual(saved["state"], "paused")
        self.assertIsNotNone(session.load_session(self.temp_dir, scheduled_session_id))
        await self.bot.cmd_stop(self.bot.make_context("u1", "chat", command="stop"))
        self.assertEqual(self.bot._read_queue_file(), {})
        self.assertIsNone(session.load_session(self.temp_dir, scheduled_session_id))

    async def test_unverified_done_claim_keeps_current_job_and_never_stages_final_reply(self):
        original = "Repair all sources, verify all targets, then release"
        entry = await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        result = self.final("DONE: every requested obligation is complete")
        result.completion_verified = False

        with (mock.patch.object(agent, "run", mock.AsyncMock(return_value=result)) as run,
              mock.patch.object(self.bot, "_stage_reply_delivery",
                                wraps=self.bot._stage_reply_delivery) as stage):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        run.assert_awaited_once()
        stage.assert_not_awaited()
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["request"], original)
        self.assertEqual([item["text"] for item in self.bot._read_queue_file()["u1"]],
                         [original, "Later scheduled task"])
        self.assertEqual(await self.bot._list_reply_delivery_records(), [])
        self.assertTrue(any("Completion could not be verified" in text for text in self.bot.sent))

    async def test_different_chat_cannot_bypass_the_users_paused_job(self):
        original = "Finish the original repair and full verification"
        entry = await self.enqueue(original)
        with mock.patch.object(agent, "run", mock.AsyncMock(return_value=AgentResult(
            text="Provider unavailable", error="service unavailable", session_id=self.session_id,
        ))):
            await self.bot._drain_message_queue("u1")

        self.assertTrue(self.bot.authorized("u1", "other-chat"))
        incoming = "Start a different job in this other chat"
        with mock.patch.object(agent, "run", mock.AsyncMock(return_value=self.final())) as run:
            await asyncio.wait_for(self.bot._dispatch_ai(
                self.bot.make_context("u1", "other-chat"), incoming,
            ), timeout=2)
            await asyncio.sleep(0)

        run.assert_not_awaited()
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["request"], original)
        entries = self.bot._read_queue_file()["u1"]
        self.assertEqual([item["text"] for item in entries], [original, incoming])
        self.assertEqual(entries[0]["chat_id"], "chat")
        self.assertEqual(entries[1]["chat_id"], "other-chat")

    async def test_guidance_during_blocked_pause_notice_resumes_without_another_message(self):
        await self._assert_guidance_during_blocked_notice_resumes()

    async def test_provider_exception_guidance_during_blocked_notice_resumes_without_another_message(self):
        with self.assertLogs("Cozter.backends_bot.base", level="ERROR"):
            await self._assert_guidance_during_blocked_notice_resumes(provider_exception=True)

    async def _assert_guidance_during_blocked_notice_resumes(self, *, provider_exception=False):
        """A wake-up while the old drain owns the lock must not strand the job."""
        original = "Finish the original repairs and release verification"
        await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        notice_started = asyncio.Event()
        notice_release = asyncio.Event()
        kicked_drain_finished = asyncio.Event()
        real_send = self.bot.send_text
        real_drain = self.bot._drain_message_queue
        calls = []
        drain_calls = 0

        async def blocked_notice(chat_id, text, *, rich=False):
            if ("The current job is still unfinished" in text
                    or "Current job remains unfinished" in text):
                notice_started.set()
                await notice_release.wait()
            await real_send(chat_id, text, rich=rich)

        async def observe_drain(user_id):
            nonlocal drain_calls
            drain_calls += 1
            number = drain_calls
            try:
                await real_drain(user_id)
            finally:
                if number == 2:
                    kicked_drain_finished.set()

        async def run(prompt, _workspace_path, **kwargs):
            calls.append(prompt)
            if len(calls) == 1:
                if provider_exception:
                    raise RuntimeError("provider disconnected")
                return AgentResult(text="Provider unavailable", error="service unavailable",
                                   session_id=self.session_id)
            return self.final(session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(agent, "run", run),
              mock.patch.object(self.bot, "send_text", blocked_notice),
              mock.patch.object(self.bot, "_drain_message_queue", observe_drain)):
            original_drain = asyncio.create_task(self.bot._drain_message_queue("u1"))
            try:
                await asyncio.wait_for(notice_started.wait(), timeout=2)
                self.assertTrue(self.bot._ensure_task_lock("u1").locked())
                await asyncio.wait_for(self.bot._dispatch_ai(
                    self.bot.make_context("u1", "chat"), "Provider repaired; continue the full original job",
                ), timeout=2)
                # The automatically kicked drain returned because the old
                # attempt still owns the lock. No manual second drain follows.
                await asyncio.wait_for(kicked_drain_finished.wait(), timeout=2)
                self.assertEqual(calls, [original])
                self.assertFalse(original_drain.done())
                notice_release.set()
                await asyncio.wait_for(original_drain, timeout=2)
            finally:
                notice_release.set()
                if not original_drain.done():
                    original_drain.cancel()
                await asyncio.gather(original_drain, return_exceptions=True)

        self.assertEqual(len(calls), 3)
        self.assertIn(original, calls[1])
        self.assertIn("Provider repaired", calls[1])
        self.assertEqual(calls[2], "Later scheduled task")
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_worker_evidence_accumulates_across_attempts_without_nested_resume_requests(self):
        original = "Repair every target and verify both artifacts, then commit and push"
        entry = await self.enqueue(original)
        await self.enqueue("Later scheduled task", ephemeral=True)
        first_evidence = "First artifact evidence: first.json contains all repaired target IDs"
        second_evidence = "Second artifact evidence: second.json records every successful verification"
        calls = []
        snapshots = []

        async def run(prompt, _workspace_path, **_kwargs):
            calls.append(prompt)
            if len(calls) <= 2:
                result = self.partial(reason="worker_budget")
                result.continuation_checkpoint.update({
                    # The agent receives the generated resume prompt on the
                    # second attempt; saving it recursively would multiply
                    # scope and evidence on every attempt.
                    "request": prompt,
                    "reports": [{
                        "instruction": "Repair first artifact" if len(calls) == 1 else "Verify second artifact",
                        "report": first_evidence if len(calls) == 1 else second_evidence,
                    }],
                    "pending": ["Commit and push both verified artifacts"],
                })
                return result
            if len(calls) == 3:
                snapshots.append(await self.bot._load_job_checkpoint("u1", entry))
            return self.final("Later completed" if prompt == "Later scheduled task" else "Original completed")

        with mock.patch.object(agent, "run", run):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), 4)
        self.assertIn(first_evidence, calls[1])
        self.assertIn(first_evidence, calls[2])
        self.assertIn(second_evidence, calls[2])
        self.assertEqual(calls[2].count(original), 1)
        self.assertEqual(calls[2].count("[Resume the SAME unfinished job"), 1)
        self.assertEqual(snapshots[0]["request"], original)
        self.assertNotIn("request", snapshots[0]["checkpoint"])
        self.assertEqual([row["report"] for row in snapshots[0]["checkpoint"]["reports"]],
                         [first_evidence, second_evidence])
        self.assertEqual(calls[3], "Later scheduled task")
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_interactive_session_is_checkpointed_before_worker_actions_and_recovers_after_cancel(self):
        original = "Finish the original repair and full verification"
        entry = await self.enqueue(original)
        await self.enqueue("Later request")
        snapshots = []
        worker_actions = []

        async def interrupted(_prompt, _workspace_path, **kwargs):
            await kwargs["on_session"](self.session_id)
            snapshots.append((await self.bot._load_job_checkpoint("u1", entry), list(worker_actions)))
            worker_actions.append("worker began applying retained repairs")
            raise asyncio.CancelledError

        with mock.patch.object(agent, "run", interrupted):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0][0]["session_id"], self.session_id)
        self.assertEqual(snapshots[0][0]["workspace_path"], self.temp_dir)
        self.assertEqual(snapshots[0][1], [])
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["session_id"], self.session_id)
        self.assertEqual(saved["request"], original)
        self.assertEqual(saved["state"], "running")
        self.assertEqual([row["text"] for row in self.bot._read_queue_file()["u1"]],
                         [original, "Later request"])

        switched_workspace = self.enterContext(tempfile.TemporaryDirectory())
        restarted = ReplyDeliveryBot(switched_workspace, fail_final=False)
        resumed = []

        async def finish(prompt, workspace_path, **kwargs):
            resumed.append((prompt, workspace_path, kwargs.get("session_id")))
            return self.final(session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(restarted, "_start_queue_drain"),
              mock.patch.object(agent, "run", finish)):
            await restarted.restore_queues()
            await asyncio.wait_for(restarted._drain_message_queue("u1"), timeout=2)

        self.assertEqual(resumed[0], (original, self.temp_dir, self.session_id))
        self.assertEqual(resumed[1][0:2], ("Later request", switched_workspace))
        self.assertEqual(restarted._read_queue_file(), {})

    async def test_large_worker_checkpoints_keep_evidence_usable_in_next_attempt(self):
        original = "Repair every source and verify all retained artifacts, then release"
        entry = await self.enqueue(original)
        await self.enqueue("Later request")
        first_evidence = "First artifact evidence: repaired-targets.json lists all repaired source IDs"
        second_evidence = "Second artifact evidence: verified-targets.json records every successful check"
        calls = []
        snapshots = []

        async def run(prompt, _workspace_path, **_kwargs):
            calls.append(prompt)
            if len(calls) <= 2:
                result = self.partial(reason="worker_budget")
                result.continuation_checkpoint.update({
                    "request": prompt,
                    "reports": [{
                        "instruction": "Repair sources" if len(calls) == 1 else "Verify sources",
                        "report": (first_evidence if len(calls) == 1 else second_evidence)
                                  + "\nDetailed provider verification evidence. " * 1550,
                    }],
                    "pending": ["Commit and push all verified work"],
                })
                return result
            if len(calls) == 3:
                snapshots.append(await self.bot._load_job_checkpoint("u1", entry))
            return self.final("Later completed" if prompt == "Later request" else "Original completed")

        with mock.patch.object(agent, "run", run):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), 4)
        self.assertIn(first_evidence, calls[2])
        self.assertIn(second_evidence, calls[2])
        self.assertIn("Commit and push all verified work", calls[2])
        checkpoint = snapshots[0]["checkpoint"]
        self.assertTrue(checkpoint["truncated"])
        retained = "\n".join(row["report"] for row in checkpoint["reports"])
        self.assertIn(first_evidence, retained)
        self.assertIn(second_evidence, retained)
        self.assertIn("verify its artifacts", retained)
        self.assertEqual(calls[3], "Later request")
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_scheduled_missing_workspace_pauses_and_resumes_after_origin_is_restored(self):
        original = "Finish scheduled repairs and all release verification"
        entry = await self.enqueue(original, ephemeral=True)
        origin = os.path.join(self.temp_dir, "temporarily-unavailable-origin")
        await self.bot._save_job_checkpoint("u1", entry, {"workspace_path": origin})
        await self.enqueue("Later request")
        with (mock.patch.object(self.bot, "_current_workspace_for_turn", mock.AsyncMock(return_value=None)),
              mock.patch.object(agent, "run", mock.AsyncMock()) as run):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        run.assert_not_awaited()
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["request"], original)
        self.assertEqual([row["text"] for row in self.bot._read_queue_file()["u1"]],
                         [original, "Later request"])

        reopened_workspace = self.enterContext(tempfile.TemporaryDirectory())
        self.bot.workspace_path = reopened_workspace
        os.mkdir(origin)
        calls = []

        async def resumed(prompt, workspace_path, **kwargs):
            calls.append((prompt, workspace_path, kwargs.get("session_id")))
            return self.final(session_id=kwargs.get("session_id") or self.session_id)

        with (mock.patch.object(agent, "run", resumed),
              mock.patch.object(self.bot, "_start_queue_drain")):
            await asyncio.wait_for(self.bot._dispatch_ai(
                self.bot.make_context("u1", "chat"), "Origin restored; continue the full scheduled job",
            ), timeout=2)
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(len(calls), 2)
        self.assertIn(original, calls[0][0])
        self.assertIn("Origin restored", calls[0][0])
        self.assertEqual(calls[0][1], origin)
        self.assertIsNotNone(calls[0][2])
        self.assertEqual(calls[1][0:2], ("Later request", reopened_workspace))
        self.assertIsNone(session.load_session(origin, calls[0][2]))
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_missing_scheduled_session_keeps_its_pin_until_restored(self):
        original = "Finish a scheduled job with retained progress"
        entry = await self.enqueue(original, ephemeral=True)
        saved_session = session.create_session(self.temp_dir, name="Scheduled job")
        session_id = saved_session["id"]
        await self.bot._save_job_checkpoint("u1", entry, {
            "workspace_path": self.temp_dir, "session_id": session_id, "request": original,
        })
        os.unlink(session._session_path(self.temp_dir, session_id))

        with (mock.patch.object(agent, "run", mock.AsyncMock()) as run,
              mock.patch.object(session, "create_session") as create):
            with self.assertLogs("Cozter.backends_bot.base", level="ERROR"):
                await self.bot._drain_message_queue("u1")
            run.assert_not_awaited()
            create.assert_not_called()

        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "paused")
        self.assertEqual(saved["session_id"], session_id)
        self.assertIn("missing or unreadable", saved["instruction"])

        session.save_session(self.temp_dir, session_id, saved_session)
        with (mock.patch.object(agent, "run", mock.AsyncMock(return_value=self.final(session_id=session_id))) as run,
              mock.patch.object(self.bot, "_start_queue_drain")):
            await self.bot._dispatch_ai(self.bot.make_context("u1", "chat"), "Session restored")
            await self.bot._drain_message_queue("u1")
        run.assert_awaited_once()
        self.assertEqual(run.call_args.kwargs["session_id"], session_id)
        self.assertIsNone(session.load_session(self.temp_dir, session_id))
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_pausing_scheduled_worker_preserves_native_generation_for_resume(self):
        original = "Finish in the same scheduled session"
        entry = await self.enqueue(original, ephemeral=True)
        started = asyncio.Event()
        attempted = []

        async def run(prompt, workspace_path, *, session_id, execution_id, **_kwargs):
            async with execution_state.execution_scope(workspace_path, execution_id, prompt):
                execution_state.bind_conversation(session_id)
                async with execution_state.backend_scope("codex", "chosen", "full", 0, native=True) as state:
                    attempted.append((session_id, state.path))
                    if started.is_set():
                        return self.final(session_id=session_id)
                    await state.save(native_session_id="abc12345-1234-1234-1234-123456789abc")
                    started.set()
                    await asyncio.Future()

        with (mock.patch.object(agent, "run", run), mock.patch.object(self.bot, "_start_queue_drain")):
            drain = asyncio.create_task(self.bot._drain_message_queue("u1"))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
                await self.bot.cmd_pause(self.bot.make_context("u1", "chat", command="pause"))
                await asyncio.wait_for(drain, timeout=2)
                session_id, native_path = attempted[0]
                saved = await self.bot._load_job_checkpoint("u1", entry)
                self.assertEqual(saved["session_id"], session_id)
                self.assertIsNotNone(session.load_session(self.temp_dir, session_id))
                self.assertTrue(native_path.is_file())

                self.assertTrue(self.bot._resume_manual_pause("u1"))
                await self.bot._drain_message_queue("u1")
            finally:
                if not drain.done():
                    drain.cancel()
                    await asyncio.gather(drain, return_exceptions=True)

        self.assertEqual(attempted, [(session_id, native_path), (session_id, native_path)])
        self.assertFalse(native_path.exists())
        self.assertIsNone(session.load_session(self.temp_dir, session_id))
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_scheduled_session_survives_failed_completion_write(self):
        entry = await self.enqueue("Finish scheduled work", ephemeral=True)
        write_queue = self.bot._write_queue_file

        def fail_completion(data):
            if not data:
                raise OSError("queue disk unavailable")
            write_queue(data)

        async def finish(_prompt, _workspace_path, *, session_id, **_kwargs):
            return self.final(session_id=session_id)

        with (mock.patch.object(agent, "run", mock.AsyncMock(side_effect=finish)) as run,
              mock.patch.object(self.bot, "_start_queue_drain")):
            with (mock.patch.object(self.bot, "_write_queue_file", side_effect=fail_completion),
                  self.assertLogs("Cozter.backends_bot.base", level="WARNING")):
                with self.assertRaisesRegex(OSError, "queue disk unavailable"):
                    await self.bot._drain_message_queue("u1")

            saved = await self.bot._load_job_checkpoint("u1", entry)
            session_id = saved["session_id"]
            self.assertIsNotNone(session.load_session(self.temp_dir, session_id))
            self.assertNotIn("Full original request completed", self.bot.sent)
            await self.bot._check_reply_deliveries()

        run.assert_awaited_once()
        self.assertIsNone(session.load_session(self.temp_dir, session_id))
        self.assertEqual(self.bot._read_queue_file(), {})
        self.assertIn("Full original request completed", self.bot.sent)

    async def test_outer_continuations_announce_once_per_stretch(self):
        original = "Finish every target module across all steps"
        await self.enqueue(original)
        attempt = 0

        async def run_turn(_prompt, _workspace_path, *, session_id=None, **_kwargs):
            nonlocal attempt
            attempt += 1
            if attempt < 5:
                result = self.partial(reason="judge_limit", session_id=session_id)
                result.continue_instruction = f"Finish remaining target step {attempt}"
                result.text = f"PARTIAL: finished step {attempt}"
                return result
            return self.final(session_id=session_id)

        with mock.patch.object(agent, "run", side_effect=run_turn):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(attempt, 5)
        notices = [
            text for text in self.bot.sent
            if text == "Saved progress; continuing the current job before starting any later queued job."
        ]
        self.assertEqual(len(notices), 1)
        self.assertIn("Full original request completed", self.bot.sent)
        self.assertEqual(self.bot._read_queue_file(), {})

    async def test_outer_repeat_stall_pauses_after_limit_and_resets_on_guidance(self):
        original = "Repair stalled task"
        entry = await self.enqueue(original)
        calls = 0
        stalled = self.partial(reason="judge_limit")

        async def run_turn(_prompt, _workspace_path, *, session_id=None, **_kwargs):
            nonlocal calls
            calls += 1
            if calls <= 8:
                return AgentResult(
                    text=stalled.text,
                    error=stalled.error,
                    continue_instruction=stalled.continue_instruction,
                    continuation_reason=stalled.continuation_reason,
                    continuation_checkpoint=dict(stalled.continuation_checkpoint or {}),
                    session_id=session_id or self.session_id,
                )
            return self.final(session_id=session_id)

        with mock.patch.object(agent, "run", side_effect=run_turn):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)
            saved = await self.bot._load_job_checkpoint("u1", entry)
            self.assertEqual(calls, 8)
            self.assertEqual(saved["state"], "paused")
            self.assertEqual(saved["stall_count"], 7)
            self.assertIn("u1", self.bot._paused_jobs)
            self.assertTrue(any("without new progress" in text for text in self.bot.sent))

            with mock.patch.object(self.bot, "_start_queue_drain"):
                resumed = await self.bot._resume_paused_job("u1", "chat", "Skip the failing mirror", 0)
            self.assertTrue(resumed)
            saved_after = await self.bot._load_job_checkpoint("u1", entry)
            self.assertNotIn("stall_count", saved_after)
            self.assertNotIn("stall_signature", saved_after)
            self.assertNotIn("continued_status_sent", saved_after)
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(calls, 9)
        self.assertEqual(self.bot._read_queue_file(), {})
        self.assertIn("Full original request completed", self.bot.sent)

    async def test_outer_continuation_limit_pauses_varying_judge_limit_loops_and_resets_on_guidance(self):
        original = "Finish varying loop task"
        entry = await self.enqueue(original)
        calls = 0

        async def run_turn(_prompt, _workspace_path, *, session_id=None, **_kwargs):
            nonlocal calls
            calls += 1
            if calls <= 8:
                result = self.partial(reason="judge_limit", session_id=session_id)
                result.text = f"PARTIAL variation {calls}"
                result.continue_instruction = f"Varying remainder {calls}"
                result.events = [ChatEvent(kind="tool", content=f"$ check {calls}")]
                return result
            return self.final(session_id=session_id)

        with mock.patch.object(agent, "run", side_effect=run_turn):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)
            saved = await self.bot._load_job_checkpoint("u1", entry)
            self.assertEqual(calls, 8)
            self.assertEqual(saved["state"], "paused")
            self.assertEqual(saved["stall_count"], 0)
            self.assertEqual(saved["continuation_count"], 8)
            self.assertTrue(any("without completing" in text for text in self.bot.sent))

            with mock.patch.object(self.bot, "_start_queue_drain"):
                resumed = await self.bot._resume_paused_job("u1", "chat", "Focus on final check", 0)
            self.assertTrue(resumed)
            saved_after = await self.bot._load_job_checkpoint("u1", entry)
            self.assertNotIn("continuation_count", saved_after)
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(calls, 9)
        self.assertEqual(self.bot._read_queue_file(), {})
        self.assertIn("Full original request completed", self.bot.sent)

    async def test_update_handoff_pending_yields_active_continuation_without_closing_gate(self):
        original = "Continue after yielding for update"
        entry = await self.enqueue(original)
        calls = 0

        async def run_turn(_prompt, _workspace_path, *, session_id=None, **_kwargs):
            nonlocal calls
            calls += 1
            self.bot._update_handoff_pending = True
            return self.partial(reason="judge_limit", session_id=session_id)

        with mock.patch.object(agent, "run", side_effect=run_turn):
            await asyncio.wait_for(self.bot._drain_message_queue("u1"), timeout=2)

        self.assertEqual(calls, 1)
        self.assertFalse(self.bot._update_restart_pending)
        saved = await self.bot._load_job_checkpoint("u1", entry)
        self.assertEqual(saved["state"], "running")
        self.assertFalse(any("Saved progress; continuing" in text for text in self.bot.sent))


if __name__ == "__main__":
    unittest.main()
