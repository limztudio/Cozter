"""Concurrency coverage for automatic session compaction."""

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from Cozter import colony, compaction, session, workspace


class CompactionAndColonyTests(unittest.IsolatedAsyncioTestCase):
    async def _consolidation_prompt(self, workspace_path: str, output: str) -> str:
        """Apply a mocked consolidation and return its captured input."""
        with mock.patch.object(
            colony, "run_internal_backend", new=mock.AsyncMock(return_value=output),
        ) as run_consolidate:
            applied = await colony.consolidate(
                workspace_path, "model", backend_name="codex",
            )
        self.assertTrue(applied)
        return run_consolidate.await_args.args[2]

    async def test_compaction_does_not_overwrite_history_or_memory_edited_mid_call(self):
        for changed_field in ("messages", "summary", "long_term"):
            with self.subTest(changed_field=changed_field), tempfile.TemporaryDirectory() as workspace_path:
                data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
                data["messages"] = [
                    {"role": "user", "content": f"original {index}"}
                    for index in range(6)
                ]
                data["long_term"] = ["Original fact."]
                await asyncio.to_thread(session.save_session, workspace_path, data["id"], data)
                started, release = asyncio.Event(), asyncio.Event()

                async def delayed_compact(*_args, **_kwargs):
                    started.set()
                    await release.wait()
                    return "s" * 100, ["Stale fact."], None, 6

                with (
                    mock.patch.object(workspace, "get_compact_interval", return_value=1),
                    mock.patch.object(compaction, "compact_session", side_effect=delayed_compact),
                    mock.patch.object(colony, "bump_compact_count") as bump,
                    mock.patch.object(colony, "maybe_trigger"),
                ):
                    compacting = asyncio.create_task(compaction.maybe_compact(workspace_path, data["id"]))
                    try:
                        await asyncio.wait_for(started.wait(), timeout=1)
                        latest = session.load_session(workspace_path, data["id"])
                        if changed_field == "messages":
                            latest["messages"][0]["content"] = "Edited unsummarized content."
                        elif changed_field == "summary":
                            latest["summary"] = "Newer summary."
                        else:
                            latest["long_term"] = ["Newer fact."]
                        await asyncio.to_thread(session.save_session, workspace_path, data["id"], latest)
                        release.set()
                        await compacting
                        self.assertEqual(session.load_session(workspace_path, data["id"]), latest)
                        bump.assert_not_called()
                    finally:
                        release.set()
                        await asyncio.gather(compacting, return_exceptions=True)

    async def test_known_capacity_below_threshold_does_not_use_message_fallback(self) -> None:
        backend = SimpleNamespace(context_window_tokens=lambda _model: 1_000_000)
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": "tiny message"} for _ in range(12)
            ])
            with (
                mock.patch.object(compaction.config, "get_model_context_window", return_value=None),
                mock.patch.object(compaction.backends_agent, "get_backend", return_value=backend),
                mock.patch.object(compaction.workspace_module, "get_compact_interval", return_value=1),
                mock.patch.object(compaction, "compact_session", new=mock.AsyncMock()) as compact,
            ):
                await compaction.maybe_compact(workspace_path, data["id"], context_targets=(("known", "model"),))
            compact.assert_not_awaited()
            self.assertEqual(len(session.load_session(workspace_path, data["id"])["messages"]), 12)

    async def test_compaction_preserves_long_term_items_omitted_from_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            original = ["Unseen stable fact.", "x" * compaction.MAX_SUMMARY_CHARS]
            data["long_term"] = original
            data["messages"] = [{"role": "user", "content": "hello"} for _ in range(6)]
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], data)
            output = "[SUMMARY]" + "s" * 100 + "[/SUMMARY][LONG_TERM]- New fact.[/LONG_TERM]"
            with (
                mock.patch.object(compaction.workspace_module, "get_compact_interval", return_value=1),
                mock.patch.object(compaction, "run_internal_backend", new=mock.AsyncMock(return_value=output)) as summarize,
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(workspace_path, data["id"], backend_name="codex")
            saved = session.load_session(workspace_path, data["id"])
            self.assertEqual(saved["long_term"], [*original, "New fact."])
            self.assertNotIn(original[0], summarize.await_args.args[2])

    async def test_colony_partial_session_preserves_unseen_local_and_shared_facts(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            original = ["x" * colony.CONSOLIDATE_MAX_INPUT_CHARS * 2, "Unseen local fact."]
            data["long_term"] = original
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], data)
            await asyncio.to_thread(colony.set_items, workspace_path, ["Shared fact with unseen evidence."])
            output = f"[COLONY][/COLONY][SESSION:{data['id']}]\n- New local fact.\n[/SESSION]"
            with mock.patch.object(colony, "run_internal_backend", new=mock.AsyncMock(return_value=output)):
                self.assertTrue(await colony.consolidate(workspace_path, backend_name="codex"))
            self.assertEqual(colony.get_items(workspace_path), ["Shared fact with unseen evidence."])
            self.assertEqual(session.load_session(workspace_path, data["id"])["long_term"], [*original, "New local fact."])

    def test_oversized_prefix_keeps_exact_unseen_suffix_with_tight_budget(self) -> None:
        data = {"messages": [{"role": "user", "content": "0123456789" * 30}]}
        with mock.patch.object(compaction, "_compaction_message_budget", return_value=20):
            original, shown = compaction._oversized_first_message_prefix(data)
        line = compaction._take_oldest_message_lines(data["messages"], 20)[0]
        prefix = line[len("User: "):-1]
        self.assertEqual(original[:shown], prefix)

    async def test_oversized_role_label_cannot_discard_unseen_message_content(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            original = {"role": "r" * compaction.MAX_SUMMARY_CHARS, "content": "Unseen body"}
            data["messages"] = [original]
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], data)
            with (
                mock.patch.object(compaction.workspace_module, "get_compact_interval", return_value=1),
                mock.patch.object(compaction, "compact_session", new=mock.AsyncMock()) as compact,
                self.assertLogs(compaction.logger, level="WARNING"),
            ):
                await compaction.maybe_compact(workspace_path, data["id"], backend_name="codex")
            compact.assert_not_awaited()
            self.assertEqual(session.load_session(workspace_path, data["id"])["messages"], [original])

    async def test_stale_compaction_title_does_not_overwrite_manual_rename(
        self,
    ) -> None:
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed_compact(*_args, **_kwargs):
            started.set()
            await release.wait()
            return ("x" * 100, [], "Stale Compaction Title", 6)

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path)
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": f"message-{index}"}
                for index in range(6)
            ])
            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=delayed_compact,
                ),
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                task = asyncio.create_task(compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                ))
                await asyncio.wait_for(started.wait(), timeout=1)

                async with workspace.get_lock(workspace_path):
                    await asyncio.to_thread(session.set_session_name,
                        workspace_path, data["id"], "Manual Session Name",
                    )

                release.set()
                await task

            latest = session.load_session(workspace_path, data["id"])
            assert latest is not None
            self.assertEqual(latest["name"], "Manual Session Name")

    async def test_short_cover_still_trims_at_least_one_message(self) -> None:
        async def short_cover(*_args, **_kwargs):
            return ("x" * 100, [], None, 3)

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            messages = [
                {"role": "user", "content": f"message-{index}"}
                for index in range(8)
            ]
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], messages)
            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval",
                    return_value=1,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=short_cover,
                ),
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                )

            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            self.assertEqual(
                [entry["content"] for entry in saved["messages"]],
                [entry["content"] for entry in messages[1:]],
            )
            self.assertEqual(saved["compacted_count"], 1)

    async def test_same_session_compacts_only_once_at_a_time(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def slow_compact(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return ("x" * 100, [], None, 6)

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "user", "content": "hello",
            }])
            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=slow_compact,
                ),
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                first = asyncio.create_task(compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                ))
                await asyncio.wait_for(started.wait(), timeout=1)
                await compaction.maybe_compact(
                    os.path.join(workspace_path, "."),
                    data["id"], "model", backend_name="backend",
                )
                self.assertEqual(calls, 1)

                release.set()
                await first

                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                )
                self.assertEqual(calls, 2)

    async def test_colony_waits_for_a_running_compaction(self) -> None:
        compaction_started = asyncio.Event()
        release_compaction = asyncio.Event()
        colony_started = asyncio.Event()

        async def slow_compact(*_args, **_kwargs):
            compaction_started.set()
            await release_compaction.wait()
            return ("x" * 100, [], None, 6)

        async def fake_consolidate(*_args, **_kwargs) -> bool:
            colony_started.set()
            return False

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "user", "content": "hello",
            }])
            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=slow_compact,
                ),
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
                mock.patch.object(
                    colony, "_consolidate_inner", side_effect=fake_consolidate,
                ),
            ):
                compact_task = asyncio.create_task(compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                ))
                await asyncio.wait_for(compaction_started.wait(), timeout=1)
                colony_task = asyncio.create_task(colony.consolidate(
                    workspace_path, "model", backend_name="backend",
                ))
                await asyncio.sleep(0)
                self.assertFalse(colony_started.is_set())

                release_compaction.set()
                await compact_task
                await asyncio.wait_for(colony_started.wait(), timeout=1)
                await colony_task

    async def test_compaction_waits_for_a_running_colony_pass(self) -> None:
        colony_started = asyncio.Event()
        release_colony = asyncio.Event()
        compaction_started = asyncio.Event()
        release_compaction = asyncio.Event()

        async def slow_consolidate(*_args, **_kwargs) -> bool:
            colony_started.set()
            await release_colony.wait()
            return False

        async def slow_compact(*_args, **_kwargs):
            compaction_started.set()
            await release_compaction.wait()
            return ("x" * 100, [], None, 6)

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "user", "content": "hello",
            }])
            with (
                mock.patch.object(
                    colony, "_consolidate_inner", side_effect=slow_consolidate,
                ),
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=slow_compact,
                ),
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                colony_task = asyncio.create_task(colony.consolidate(
                    workspace_path, "model", backend_name="backend",
                ))
                await asyncio.wait_for(colony_started.wait(), timeout=1)
                compact_task = asyncio.create_task(compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="backend",
                ))
                await asyncio.sleep(0)
                self.assertFalse(compaction_started.is_set())

                release_colony.set()
                await colony_task
                await asyncio.wait_for(compaction_started.wait(), timeout=1)
                release_compaction.set()
                await compact_task

    async def test_known_context_window_compacts_before_message_interval(
        self,
    ) -> None:
        """A known capacity drives compaction even below /compact's fallback."""
        async def fake_compact(*_args, **_kwargs):
            return ("s" * 100, [], None, 6)

        backend = SimpleNamespace(
            context_window_tokens=lambda _model: 500,
        )
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": "x" * 120}
                for _ in range(6)
            ])
            with (
                mock.patch.object(
                    compaction.config,
                    "get_model_context_window",
                    return_value=None,
                ),
                mock.patch.object(
                    compaction.backends_agent, "get_backend", return_value=backend,
                ),
                mock.patch.object(
                    compaction.workspace_module,
                    "get_compact_interval",
                    return_value=99,
                ),
                mock.patch.object(
                    compaction, "compact_session", side_effect=fake_compact,
                ) as compact,
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(
                    workspace_path,
                    data["id"],
                    "summary-model",
                    backend_name="summary",
                    context_targets=(("known", "model"),),
                )

            compact.assert_awaited_once()
            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            self.assertEqual(len(saved["messages"]), 5)

    async def test_unknown_context_window_keeps_message_interval_fallback(
        self,
    ) -> None:
        backend = SimpleNamespace(context_window_tokens=lambda _model: None)
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": "x" * 120}
                for _ in range(6)
            ])
            with (
                mock.patch.object(
                    compaction.config,
                    "get_model_context_window",
                    return_value=None,
                ),
                mock.patch.object(
                    compaction.backends_agent, "get_backend", return_value=backend,
                ),
                mock.patch.object(
                    compaction.workspace_module,
                    "get_compact_interval",
                    return_value=7,
                ),
                mock.patch.object(compaction, "compact_session") as compact,
            ):
                await compaction.maybe_compact(
                    workspace_path,
                    data["id"],
                    "summary-model",
                    backend_name="summary",
                    context_targets=(("unknown", "model"),),
                )

            compact.assert_not_awaited()

    async def test_context_window_uses_backend_default_for_implicit_model(
        self,
    ) -> None:
        backend = SimpleNamespace(
            default_model="default-model",
            context_window_tokens=lambda _model: None,
        )
        with (
            mock.patch.object(
                compaction.backends_agent, "get_backend", return_value=backend,
            ),
            mock.patch.object(
                compaction.config,
                "get_model_context_window",
                return_value=12_345,
            ) as configured,
        ):
            window = compaction._context_window_tokens((("known", None),))

        self.assertEqual(window, 12_345)
        configured.assert_called_once_with("known", "default-model")

    async def test_known_context_window_also_respects_history_budget(self) -> None:
        """/context remains a guard before raw history would be truncated."""
        backend = SimpleNamespace(
            context_window_tokens=lambda _model: 1_000_000,
        )
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": "x" * 600},
                {"role": "assistant", "content": "y" * 600},
            ])
            loaded = session.load_session(workspace_path, data["id"])
            assert loaded is not None
            with (
                mock.patch.object(
                    compaction.config,
                    "get_model_context_window",
                    return_value=None,
                ),
                mock.patch.object(
                    compaction.backends_agent, "get_backend", return_value=backend,
                ),
                mock.patch.object(
                    compaction.workspace_module,
                    "get_history_budget",
                    return_value=1_000,
                ),
            ):
                window = compaction._context_window_tokens((("known", "model"),))
                assert window is not None
                trigger = compaction._context_trigger(loaded, workspace_path, window)

        assert trigger is not None
        self.assertEqual(trigger[0], "history_chars")

    async def test_oversized_history_keeps_messages_not_sent_to_summary(self) -> None:
        """A budgeted compaction may trim only the prefix it actually saw."""
        async def fake_summary(*_args, **_kwargs) -> str:
            return "[SUMMARY]\n" + ("s" * 100) + "\n[/SUMMARY]"

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            messages = [
                {
                    "role": "user",
                    "content": f"message-{index}:" + ("x" * 2_000),
                }
                for index in range(10)
            ]
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], messages)
            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(compaction, "MAX_SUMMARY_CHARS", 17_000),
                mock.patch.object(
                    compaction, "run_internal_backend", side_effect=fake_summary,
                ) as run_summary,
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="codex",
                )

            prompt = run_summary.await_args.args[2]
            expected_lines = compaction._take_oldest_message_lines(
                messages,
                17_000 - len(compaction.SUMMARY_PROMPT) - 200
                - len("Conversation to summarize:"),
            )
            covered_count = len(expected_lines)
            self.assertGreater(covered_count, compaction.KEEP_RECENT_AFTER_COMPACT)
            self.assertLess(covered_count, len(messages))
            self.assertIn("message-0:", prompt)
            self.assertIn(f"message-{covered_count - 1}:", prompt)
            self.assertNotIn(f"message-{covered_count}:", prompt)

            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            retained = saved["messages"]
            self.assertEqual(
                [entry["content"] for entry in retained],
                [entry["content"] for entry in messages[
                    covered_count - compaction.KEEP_RECENT_AFTER_COMPACT:
                ]],
            )
            self.assertEqual(
                saved["compacted_count"],
                covered_count - compaction.KEEP_RECENT_AFTER_COMPACT,
            )

    async def test_oversized_first_message_builds_a_bounded_prompt(self) -> None:
        """Direct compaction still presents a marked bounded prefix."""
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "user",
                "content": "x" * (compaction.MAX_SUMMARY_CHARS + 1),
            }])
            with (
                mock.patch.object(
                    compaction.backends_agent,
                    "get_backend",
                    return_value=SimpleNamespace(name="test"),
                ),
                mock.patch.object(
                    compaction,
                    "run_internal_backend",
                    new=mock.AsyncMock(return_value="[SUMMARY]\nbrief\n[/SUMMARY]"),
                ) as run_summary,
            ):
                _summary, _long_term, _title, covered = await compaction.compact_session(
                    workspace_path, data["id"], "model", backend_name="test",
                )

            self.assertEqual(covered, 1)
            prompt = run_summary.await_args.args[2]
            self.assertIn("…", prompt)
            self.assertLess(len(prompt), compaction.MAX_SUMMARY_CHARS)

    async def test_oversized_first_message_makes_lossless_progress(self) -> None:
        """Applied compaction retains every unseen oversized-message suffix."""
        async def fake_summary(*_args, **_kwargs) -> str:
            return "[SUMMARY]\n" + ("s" * 100) + "\n[/SUMMARY]"

        original = (
            "begin:" + ("x" * (compaction.MAX_SUMMARY_CHARS * 2))
            + ":UNSEEN_TAIL"
        )
        later_messages = [
            {"role": "assistant", "content": f"later-{index}"}
            for index in range(8)
        ]
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": original},
                *later_messages,
            ])
            with (
                mock.patch.object(
                    compaction.workspace_module,
                    "get_compact_interval",
                    return_value=1,
                ),
                mock.patch.object(
                    compaction.backends_agent,
                    "get_backend",
                    return_value=SimpleNamespace(name="test"),
                ),
                mock.patch.object(
                    compaction,
                    "run_internal_backend",
                    side_effect=fake_summary,
                ) as run_summary,
                mock.patch.object(
                    compaction.colony,
                    "bump_compact_count",
                    return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="test",
                )
                first_prompt = run_summary.await_args_list[0].args[2]
                first_prefix = first_prompt.split(
                    "Conversation to summarize:\nUser: ", 1,
                )[1][:-len(compaction._OVERSIZED_MESSAGE_MARKER)]
                self.assertTrue(
                    first_prompt.endswith(compaction._OVERSIZED_MESSAGE_MARKER)
                )
                self.assertTrue(original.startswith(first_prefix))

                saved = session.load_session(workspace_path, data["id"])
                assert saved is not None
                self.assertEqual(saved["summary"], "s" * 100)
                self.assertEqual(saved["compacted_count"], 0)
                self.assertEqual(
                    saved["messages"][0]["content"],
                    original[len(first_prefix):],
                )
                self.assertTrue(
                    saved["messages"][0]["content"].endswith("UNSEEN_TAIL"),
                )
                self.assertEqual(saved["messages"][1:], later_messages)

                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="test",
                )
                second_prompt = run_summary.await_args_list[1].args[2]
                second_prefix = second_prompt.split(
                    "Conversation to summarize:\nUser: ", 1,
                )[1][:-len(compaction._OVERSIZED_MESSAGE_MARKER)]
                self.assertTrue(
                    second_prompt.endswith(
                        compaction._OVERSIZED_MESSAGE_MARKER
                    )
                )

            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            self.assertEqual(saved["compacted_count"], 0)
            self.assertEqual(
                saved["messages"][0]["content"],
                original[len(first_prefix) + len(second_prefix):],
            )
            self.assertTrue(
                saved["messages"][0]["content"].endswith("UNSEEN_TAIL"),
            )
            self.assertEqual(saved["messages"][1:], later_messages)

    async def test_oversized_message_keeps_concurrently_appended_turn(self) -> None:
        """Replacing an oversized prefix must preserve a foreground append."""
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed_summary(*_args, **_kwargs) -> str:
            started.set()
            await release.wait()
            return "[SUMMARY]\n" + ("s" * 100) + "\n[/SUMMARY]"

        original = "x" * (compaction.MAX_SUMMARY_CHARS * 2) + "UNSEEN"
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                "role": "user", "content": original,
            }])
            with (
                mock.patch.object(
                    compaction.workspace_module,
                    "get_compact_interval",
                    return_value=1,
                ),
                mock.patch.object(
                    compaction.backends_agent,
                    "get_backend",
                    return_value=SimpleNamespace(name="test"),
                ),
                mock.patch.object(
                    compaction,
                    "run_internal_backend",
                    side_effect=delayed_summary,
                ),
                mock.patch.object(
                    compaction.colony,
                    "bump_compact_count",
                    return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                task = asyncio.create_task(compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="test",
                ))
                await asyncio.wait_for(started.wait(), timeout=1)
                async with workspace.get_lock(workspace_path):
                    await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [{
                        "role": "assistant", "content": "appended while waiting",
                    }])
                release.set()
                await task

            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            self.assertTrue(saved["messages"][0]["content"].endswith("UNSEEN"))
            self.assertEqual(saved["messages"][-1], {
                "role": "assistant", "content": "appended while waiting",
            })
            self.assertEqual(saved["compacted_count"], 0)

    async def test_oversized_previous_summary_shrinks_without_losing_unseen_text(self) -> None:
        """Oversized summary input can shrink while unseen evidence survives."""
        async def fake_summary(*_args, **_kwargs) -> str:
            return "[SUMMARY]\n" + ("s" * 100) + "\n[/SUMMARY]"

        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Manual")
            await asyncio.to_thread(session.append_messages, workspace_path, data["id"], [
                {"role": "user", "content": f"message-{index}"}
                for index in range(6)
            ])
            saved = session.load_session(workspace_path, data["id"])
            assert saved is not None
            saved["summary"] = "old-summary " + (
                "x" * compaction.MAX_SUMMARY_CHARS
            )
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], saved)

            with (
                mock.patch.object(
                    compaction.workspace_module, "get_compact_interval", return_value=1,
                ),
                mock.patch.object(
                    compaction, "run_internal_backend", side_effect=fake_summary,
                ) as run_summary,
                mock.patch.object(
                    compaction.colony, "bump_compact_count", return_value=1,
                ),
                mock.patch.object(compaction.colony, "maybe_trigger"),
            ):
                await compaction.maybe_compact(
                    workspace_path, data["id"], "model", backend_name="codex",
                )

            prompt = run_summary.await_args.args[2]
            self.assertIn("previous summary truncated", prompt)
            self.assertIn("PARTIAL + remainder", prompt)
            self.assertLess(len(prompt), compaction.MAX_SUMMARY_CHARS)
            compacted = session.load_session(workspace_path, data["id"])
            assert compacted is not None
            _shown, omitted = compaction._previous_summary_with_omission(saved["summary"])
            self.assertIn(omitted, compacted["summary"])
            self.assertTrue(compacted["summary"].endswith("s" * 100))
            self.assertLess(len(compacted["summary"]), len(saved["summary"]))
            self.assertEqual(len(compacted["messages"]), 5)

    async def test_colony_can_retire_items_when_sessions_are_empty(self) -> None:
        """Empty session memory is still evidence for a colony reconciliation."""
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Retired Topic")
            await asyncio.to_thread(colony.set_items, workspace_path, ["A stale shared fact."])
            output = (
                "[COLONY]\n[/COLONY]\n\n"
                f"[SESSION:{data['id']}]\n[/SESSION]"
            )
            prompt = await self._consolidation_prompt(workspace_path, output)
            self.assertIn(f"[SESSION:{data['id']}]", prompt)
            self.assertEqual(colony.get_items(workspace_path), [])

    async def test_colony_oversized_existing_state_still_includes_sessions(self) -> None:
        """Existing memory cannot consume the whole consolidation budget."""
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Current Topic")
            loaded = session.load_session(workspace_path, data["id"])
            assert loaded is not None
            loaded["long_term"] = ["Current session evidence."]
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], loaded)
            await asyncio.to_thread(colony.set_items,
                workspace_path,
                ["x" * (colony.CONSOLIDATE_MAX_INPUT_CHARS * 2)],
            )
            output = (
                "[COLONY]\n- Rewritten shared fact.\n[/COLONY]\n\n"
                f"[SESSION:{data['id']}]\n- Current session evidence.\n[/SESSION]"
            )
            prompt = await self._consolidation_prompt(workspace_path, output)
            self.assertIn(f"[SESSION:{data['id']}]", prompt)
            self.assertLess(
                len(prompt),
                len(colony.CONSOLIDATE_PROMPT) + colony.CONSOLIDATE_MAX_INPUT_CHARS + 10,
            )

    async def test_colony_is_cleared_when_no_sessions_remain(self) -> None:
        """Deleted sessions must not leave stale workspace memory behind."""
        with tempfile.TemporaryDirectory() as workspace_path:
            await asyncio.to_thread(colony.set_items, workspace_path, ["A stale shared fact."])
            with mock.patch.object(
                colony, "run_internal_backend", new=mock.AsyncMock(),
            ) as run_consolidate:
                applied = await colony.consolidate(
                    workspace_path, "model", backend_name="codex",
                )

            self.assertTrue(applied)
            run_consolidate.assert_not_awaited()
            self.assertEqual(colony.get_items(workspace_path), [])

    async def test_colony_truncation_marks_preview_and_partial(self) -> None:
        """Budget-clipped colony input must read as a preview, not full coverage."""
        with tempfile.TemporaryDirectory() as workspace_path:
            data = await asyncio.to_thread(session.create_session, workspace_path, name="Topic")
            loaded = session.load_session(workspace_path, data["id"])
            assert loaded is not None
            loaded["long_term"] = ["kept evidence " + ("y" * 200)] * 30
            await asyncio.to_thread(session.save_session, workspace_path, data["id"], loaded)
            await asyncio.to_thread(colony.set_items,
                workspace_path, ["x" * (colony.CONSOLIDATE_MAX_INPUT_CHARS * 2)],
            )
            output = (
                "[COLONY]\n- Rewritten.\n[/COLONY]\n\n"
                f"[SESSION:{data['id']}]\n- kept.\n[/SESSION]"
            )
            with mock.patch.object(
                colony, "run_internal_backend", new=mock.AsyncMock(
                    return_value=output,
                ),
            ) as run_consolidate:
                applied = await colony.consolidate(
                    workspace_path, "model", backend_name="codex",
                )
            self.assertTrue(applied)
            prompt = run_consolidate.await_args.args[2]
            self.assertIn("PARTIAL + remainder", prompt)
            self.assertIn("preview, not full coverage", prompt)

    async def test_compaction_long_term_clipping_keeps_partial_honesty(
        self,
    ) -> None:
        """Clipped rewrite lists tell the model to carry the rest forward."""
        parts = compaction._compaction_prompt_parts(
            None, [f"item-{index} " + ("z" * 1_000) for index in range(30)],
        )
        joined = "\n".join(parts)
        self.assertIn("older long-term items omitted", joined)
        self.assertIn("carry the rest forward unchanged", joined)


if __name__ == "__main__":
    unittest.main()
