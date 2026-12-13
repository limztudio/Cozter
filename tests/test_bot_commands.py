"""Tests for bot command handlers, driven through a capturing fake bot.

Exercises the real BotPlatform command logic (validation + state mutation
+ replies) without any chat platform: a concrete subclass captures
send_text, and each handler runs under asyncio.run against a temp
workspace. The global workspace-state file is redirected to the tempdir.
"""

import asyncio
from datetime import datetime
import os
import tempfile
import unittest
from unittest import mock

from Cozter import schedules, workspace
from Cozter.backends_bot.base import BotContext, QueueCapacityError
from Cozter.tests.helpers import OfflineBot


class _CommandBot(OfflineBot):
    def __init__(self) -> None:
        super().__init__(["u1"])
        self.replies: list[str] = []
        self.ai_texts: list[str] = []

    @property
    def platform_id(self) -> str:
        return "test:cmd"

    async def send_text(self, chat_id: str, text: str, *, rich: bool = False):
        self.replies.append(text)
        return None

    async def _ai_chat(self, context: BotContext) -> None:
        self.ai_texts.append(context.text)


class BotCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.workspace_path = self._temp_dir.name
        self._original_state = workspace.WORKSPACE_STATE_PATH
        workspace.WORKSPACE_STATE_PATH = os.path.join(self.workspace_path, "state.json")
        self.bot = _CommandBot()
        self.enterContext(mock.patch.object(workspace, "CONFIG_DIR", self.workspace_path))
        self.user_id = "u1"
        workspace.select_workspace(self.user_id, self.workspace_path, self.bot.platform_id)

    def tearDown(self) -> None:
        workspace.WORKSPACE_STATE_PATH = self._original_state
        self._temp_dir.cleanup()

    def _context(self, text: str = "", args: str = "") -> BotContext:
        return self.bot.make_context(
            self.user_id,
            "c1",
            text=text,
            args=args,
        )

    def _last(self) -> str:
        return self.bot.replies[-1]

    def _run(self, coroutine) -> None:
        asyncio.run(coroutine)

    def test_changed_capacity_is_enforced_at_next_admission_without_resizing_cache(self) -> None:
        async def run() -> None:
            self.bot.max_queue_size = 1
            original = self.bot._ensure_message_queue(self.user_id)
            await self.bot._admit_queue_entry(self.user_id, "first", "c1", 0)
            with self.assertRaises(QueueCapacityError):
                await self.bot._admit_queue_entry(self.user_id, "deferred", "c1", 0)
            self.bot.max_queue_size = 2
            await self.bot._admit_queue_entry(self.user_id, "second", "c1", 0)
            self.assertIs(self.bot._ensure_message_queue(self.user_id), original)
            self.assertEqual(original.maxsize, 0)
            self.assertEqual([row[0] for row in (original.get_nowait(), original.get_nowait())],
                             ["first", "second"])
            self.assertEqual([row["text"] for row in self.bot._read_queue_file()[self.user_id]],
                             ["first", "second"])

        self._run(run())

    def test_unknown_backslash_text_remains_chat_input(self) -> None:
        text = r"\newcommand is LaTeX, not a Cozter command"
        self._run(self.bot.dispatch_text(self._context(text=text)))

        self.assertEqual(self.bot.ai_texts, [text])

    def test_effort_rejects_overlong_numeric_input(self) -> None:
        self._run(self.bot._receive_effort(self._context(text="9" * 5_000)))
        self.assertIn("Not a number", self._last())

    def test_numeric_commands_reject_overlong_decimal_input(self) -> None:
        too_long = "9" * 5_000

        for handler in (
            self.bot.cmd_compact,
            self.bot.cmd_context,
            self.bot.cmd_colony,
        ):
            with self.subTest(handler=handler.__name__):
                self._run(handler(self._context(args=too_long)))
                self.assertEqual(self._last(), "Error: number is too large.")

    def test_reserve_wizard_saves_monthly_dates_and_keeps_them_during_retries(self) -> None:
        self._run(self.bot.cmd_reserve(self._context()))
        self._run(self.bot.dispatch_text(self._context(text="31,1,15,1")))
        self.assertIn("Monthly: 31, 1, 15", self._last())
        self.assertIn("Enter time", self._last())

        self._run(self.bot.dispatch_text(self._context(text="25:00")))
        self.assertIn("Invalid time", self._last())
        self._run(self.bot.dispatch_text(self._context(text="09:30")))
        self._run(self.bot._pending_input[self.user_id](self._context(text="   ")))
        self.assertIn("Command cannot be empty", self._last())
        self._run(self.bot.dispatch_text(self._context(text="monthly report")))

        entries = schedules.list_schedules(self.workspace_path, self.user_id)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["days"], [31, 1, 15])
        self.assertEqual(entries[0]["time"], "09:30")
        self.assertEqual(entries[0]["command"], "monthly report")
        self.assertIn("Days: Monthly: 31, 1, 15", self._last())

    def test_reserve_wizard_rejects_invalid_days_without_saving_a_partial_rule(self) -> None:
        self._run(self.bot.cmd_reserve(self._context()))
        for text in ("0", "32", "mon,32", "15,nope"):
            with self.subTest(text=text):
                self._run(self.bot.dispatch_text(self._context(text=text)))
                self.assertIn("Could not parse days", self._last())
                self.assertIn("dates 1-31 for monthly", self._last())
                self.assertEqual(schedules.list_schedules(self.workspace_path, self.user_id), [])

        self._run(self.bot.dispatch_text(self._context(text="all")))
        self.assertIn("Days: Daily", self._last())
        self.assertIn("Enter time", self._last())

    def test_schedule_picker_lists_and_deletes_only_this_platforms_entries(self):
        for schedule_id, platform_id in (
            ("foreign", "another:bot"), ("own", self.bot.platform_id),
            ("unscoped", None), ("empty", ""),
        ):
            record = {
                "id": schedule_id, "days": ["mon"], "time": "09:00", "command": schedule_id,
            }
            if platform_id is not None:
                record["platform_id"] = platform_id
            schedules.add_schedule(self.workspace_path, self.user_id, record)

        self._run(self.bot.cmd_schedules(self._context()))
        for hidden in ("foreign", "unscoped", "empty"):
            self.assertNotIn(hidden, self._last())
        self._run(self.bot._receive_schedules(self._context(text="1")))
        self.assertEqual(
            [item["id"] for item in schedules.list_schedules(self.workspace_path, self.user_id)],
            ["foreign", "unscoped", "empty"],
        )

    def test_scheduler_rechecks_edited_time_after_waiting_for_workspace_lock(self) -> None:
        async def run(updated_time: str, expected_slot: str | None) -> None:
            schedules._save_all(self.workspace_path, {self.user_id: [{
                "id": "edited", "platform_id": self.bot.platform_id, "days": list(schedules.DAY_ABBREVIATIONS),
                "time": "08:30", "created": "2026-10-12T08:00:00",
                "chat_id": "c1", "command": "run",
            }]})
            lock = asyncio.Lock()
            await lock.acquire()
            with (
                mock.patch.object(workspace, "get_lock", return_value=lock),
                mock.patch("Cozter.backends_bot.base.datetime") as clock,
                mock.patch.object(self.bot, "_admit_schedule", new=mock.AsyncMock(return_value=None)) as fire,
            ):
                clock.now.return_value = datetime(2026, 10, 12, 9, 0)
                tick = asyncio.create_task(self.bot._scheduler_tick())
                try:
                    await asyncio.sleep(0)
                    self.assertFalse(tick.done())
                    current = schedules._load_all(self.workspace_path)
                    current[self.user_id][0]["time"] = updated_time
                    schedules._save_all(self.workspace_path, current)
                    lock.release()
                    await asyncio.wait_for(tick, timeout=1)
                finally:
                    if lock.locked():
                        lock.release()
                    if not tick.done():
                        tick.cancel()
                        await asyncio.gather(tick, return_exceptions=True)
                if expected_slot is None:
                    fire.assert_not_awaited()
                    self.assertNotIn("last_fired", schedules.list_schedules(self.workspace_path, self.user_id)[0])
                else:
                    fire.assert_awaited_once()
                    self.assertEqual(fire.await_args.kwargs["schedule_slot"], expected_slot)

        for updated_time, expected_slot in (
            ("10:00", None),
            ("08:45", "2026-10-12T08:45:00"),
        ):
            with self.subTest(updated_time=updated_time):
                self._run(run(updated_time, expected_slot))

    def test_invalid_model_choices_reprompt_without_crashing(self) -> None:
        cases = (
            (
                self.bot._receive_model(self._context(text="missing")),
                "get_available_models",
            ),
            (
                self.bot._receive_summary_model(self._context(text="missing")),
                "get_available_summary_models",
            ),
            (
                self.bot._receive_flexible_model(
                    self._context(text="missing"), tier="high",
                ),
                "get_available_flexible_models",
            ),
        )

        for handler, fetcher in cases:
            with self.subTest(fetcher=fetcher), mock.patch.object(
                workspace, fetcher, return_value=["known-model"],
            ):
                self._run(handler)
                self.assertIn("Unknown model: missing", self._last())
                self.assertIn(self.user_id, self.bot._pending_input)

    def test_colony_handles_non_positive_interval_safely(self) -> None:
        with mock.patch.object(workspace, "get_colony_interval", return_value=0):
            self._run(self.bot.cmd_colony(self._context()))
        self.assertIn("Compactions since last pass: 0/0", self._last())
        self.assertIn("Compactions until next pass: 0", self._last())


if __name__ == "__main__":
    unittest.main()
