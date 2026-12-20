"""Regression coverage for session auto-titling."""

import asyncio
import tempfile
import unittest
from unittest import mock

from Cozter import session, titling, workspace


class AutoTitlingTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_date_name_is_not_replaced_by_auto_title(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path:
            data = session.create_session(workspace_path)
            session.set_session_name(workspace_path, data["id"], "Session 2026-1-123")
            self.assertFalse(session.set_session_name(
                workspace_path, data["id"], "New title", only_if_default=True,
            ))
            self.assertEqual(session.load_session(workspace_path, data["id"])["name"], "Session 2026-1-123")

    async def test_oversized_summary_keeps_title_prompt_bounded_and_recent(
        self,
    ) -> None:
        data = {
            "summary": "old context " + ("x" * titling.TITLE_CONTEXT_CHARS),
            "messages": [
                {"role": "user", "content": "recent user context"},
                {"role": "assistant", "content": "recent assistant context"},
            ],
        }

        with (
            mock.patch.object(
                titling.backends_agent,
                "get_backend",
                return_value=mock.sentinel.backend,
            ),
            mock.patch.object(
                titling,
                "run_internal_backend",
                new=mock.AsyncMock(return_value="Recent Context Title"),
            ) as run_title,
        ):
            title = await titling.generate(
                "/workspace", "session", "model", backend_name="test",
                preloaded_data=data,
            )

        self.assertEqual(title, "Recent Context Title")
        prompt = run_title.await_args.args[2]
        self.assertLessEqual(len(prompt), titling.TITLE_CONTEXT_CHARS)
        self.assertIn("older summary omitted", prompt)
        self.assertIn("Recent messages:\nUser: recent user context", prompt)
        self.assertIn("Assistant: recent assistant context", prompt)

    async def test_stale_auto_title_does_not_overwrite_newer_session_name(
        self,
    ) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed_title(*_args, **_kwargs) -> str:
            started.set()
            await release.wait()
            return "Stale Auto Title"

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "assistant", "content": "Initial reply",
            }])

            with mock.patch.object(titling, "generate", side_effect=delayed_title):
                task = asyncio.create_task(titling.maybe_auto_title(
                    workspace_path, data["id"], "model", backend_name="codex",
                ))
                await asyncio.wait_for(started.wait(), timeout=1)

                # Rename the session mid-call like a user rename.
                async with workspace.get_lock(workspace_path):
                    await asyncio.to_thread(
                        session.set_session_name, workspace_path, data["id"], "Compaction Title",
                    )

                release.set()
                await task

            latest = session.load_session(workspace_path, data["id"])
            assert latest is not None
            self.assertEqual(latest["name"], "Compaction Title")


class CleanTitleTests(unittest.TestCase):
    def test_long_title_clipped_with_visible_marker_in_budget(self) -> None:
        title = titling.clean_title("word " * 40)
        assert title is not None
        self.assertIn("… [clipped]", title)
        self.assertLessEqual(len(title), titling.TITLE_MAX_CHARS)

class TruncationBudgetTests(unittest.TestCase):
    def test_colony_session_name_clip_never_exceeds_name_space(self) -> None:
        from Cozter import colony as colony_module

        long_name = "n" * 5_000
        for budget in (5, 20, 60, 500, 3_000):
            block, complete = colony_module._session_block_with_coverage(
                "sid123", long_name, [], budget,
            )
            self.assertEqual(complete, bool(block))
            self.assertLessEqual(len(block), budget + len("[/SESSION]\n") + 1)
            if block:
                self.assertIn("…", block)
                self.assertNotIn("… [name clipped]… [name clipped]", block)

    def test_router_preview_never_exceeds_preview_chars(self) -> None:
        from Cozter import router as router_module

        long_prompt = "p" * 2_000
        body = router_module._build_router_prompt(long_prompt, [], 0)
        user_section = body.split("Existing sessions")[0]
        self.assertIn("…", user_section)
        self.assertLessEqual(
            len(user_section),
            len("User message:\n")
            + router_module.ROUTER_PROMPT_PREVIEW_CHARS + 2,
        )


if __name__ == "__main__":
    unittest.main()
