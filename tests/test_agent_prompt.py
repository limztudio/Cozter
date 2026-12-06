"""Tests for agent._build_contextual_prompt's configurable budget.

The context block (colony + memory + summary + recent messages) is trimmed
to a character budget, dropping the oldest recent messages first. A larger
budget must keep more history; the user's new message is always present.
"""

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from Cozter import agent, compaction, session, workspace


def _messages(message_count: int) -> list[dict]:
    return [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"message number {index} " + "x" * 100,
        }
        for index in range(message_count)
    ]


class ContextBudgetTests(unittest.TestCase):
    def test_compaction_and_agent_share_context_block_rendering(self) -> None:
        data = {
            "summary": "A concise summary",
            "long_term": ["Remember this"],
            "messages": [{"role": "user", "content": "hello"}],
        }
        colony = ["Shared note"]

        expected = "\n".join(session.format_context_blocks(data, colony))
        prompt = agent._build_contextual_prompt(
            "NEW MESSAGE", data, colony, budget=100_000,
        )

        self.assertEqual(
            compaction._session_context_text(data, colony), expected,
        )
        self.assertTrue(prompt.startswith(expected + "\n"))

    def test_larger_budget_keeps_more_history(self) -> None:
        data = {"summary": "", "long_term": [], "messages": _messages(50)}

        large_budget_prompt = agent._build_contextual_prompt(
            "NEW MESSAGE", dict(data), budget=1_000_000,
        )
        small_budget_prompt = agent._build_contextual_prompt(
            "NEW MESSAGE", dict(data), budget=3_000,
        )

        self.assertIn("NEW MESSAGE", large_budget_prompt)
        self.assertIn("NEW MESSAGE", small_budget_prompt)
        self.assertLess(len(small_budget_prompt), len(large_budget_prompt))
        self.assertIn("message number 49", large_budget_prompt)
        self.assertIn("message number 49", small_budget_prompt)
        self.assertIn("message number 0", large_budget_prompt)
        self.assertNotIn("message number 0 ", small_budget_prompt)

    def test_durable_memory_cannot_exceed_history_budget(self) -> None:
        """Large persisted blocks are clipped instead of crowding out the cap."""
        data = {
            "summary": "summary-marker " + ("s" * 6_000),
            "long_term": ["long-term-marker " + ("l" * 3_000)],
            "messages": _messages(10),
        }
        colony = ["colony-marker " + ("c" * 3_000)]

        output = agent._build_contextual_prompt(
            "NEW MESSAGE", data, colony, budget=3_000,
        )

        self.assertLessEqual(len(output), 3_000)
        self.assertIn("NEW MESSAGE", output)
        self.assertIn("[Colony]", output)
        self.assertIn("[Long-term Memory]", output)
        self.assertIn("[Session Summary]", output)
        self.assertIn("… [truncated to fit budget;", output)

    def test_dropped_list_items_say_partial_not_silent(self) -> None:
        """take_recent_lines drops are marked; the model must not see full coverage."""
        data = {
            "summary": "",
            "long_term": [f"item-{index} " + ("x" * 200) for index in range(20)],
            "messages": [],
        }
        output = agent._build_contextual_prompt(
            "NEW MESSAGE", data, [], budget=1_500,
        )
        self.assertLessEqual(len(output), 1_500)
        self.assertIn("NEW MESSAGE", output)
        self.assertIn("[Long-term Memory]", output)
        self.assertIn("older items omitted", output)
        self.assertIn("PARTIAL + remainder", output)

    def test_continuation_overhead_does_not_exceed_history_budget(self) -> None:
        """Drop saved context when its wrapper would overflow a fitting prompt."""
        prompt = "p" * 1_993

        output = agent._build_contextual_prompt(
            prompt, {"summary": "existing", "long_term": [], "messages": []},
            budget=2_000,
        )

        self.assertEqual(output, prompt)
        self.assertLessEqual(len(output), 2_000)


class PromptPolicyTests(unittest.TestCase):
    def test_relevant_memory_survives_a_tight_budget(self) -> None:
        data = {
            "summary": "",
            "long_term": [
                "unrelated hobby note",
                "TARGETWORD deployment facts",
            ],
            "messages": [],
        }
        output = agent._build_contextual_prompt(
            "TARGETWORD question", data, ["unrelated shared"],
            budget=2_000,
        )
        self.assertIn("TARGETWORD deployment facts", output)

    def test_scheduled_turn_is_autonomous(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace.set_interaction_style(temp_dir, "collaborative")

            self.assertTrue(
                agent._is_collaborative_turn(
                    temp_dir, is_scheduled=False,
                ),
            )
            self.assertFalse(
                agent._is_collaborative_turn(
                    temp_dir, is_scheduled=True,
                ),
            )


class BackendVerificationPromptTests(unittest.TestCase):
    def test_retired_backend_cannot_replace_any_saved_agent_selection(self) -> None:
        from Cozter.backends_agent import get_backend

        with tempfile.TemporaryDirectory() as temp_dir:
            workspace.set_backend_name(temp_dir, "antigravity_cli")
            workspace.set_summary_backend_name(temp_dir, "codex")
            for tier in workspace.FLEXIBLE_TIERS:
                workspace.set_flexible_backend_name(temp_dir, tier, "antigravity_cli")
            settings = Path(temp_dir) / ".cozter" / "settings.json"
            before = settings.read_bytes()
            selections = [
                lambda: get_backend("gemini_cli"),
                lambda: workspace.set_backend_name(temp_dir, "gemini_cli"),
                lambda: workspace.set_summary_backend_name(temp_dir, "gemini_cli"),
                *(lambda tier=tier: workspace.set_flexible_backend_name(temp_dir, tier, "gemini_cli")
                  for tier in workspace.FLEXIBLE_TIERS),
            ]
            for select in selections:
                with self.assertRaises(ValueError):
                    select()
                self.assertEqual(settings.read_bytes(), before)
            self.assertEqual(workspace.get_backend_name(temp_dir), "antigravity_cli")
            self.assertTrue(all(backend == "antigravity_cli" for backend, _model in
                                workspace.get_flexible_run_config(temp_dir).values()))

            stale = {"backend": "gemini_cli", "summary_backend": "gemini_cli",
                     "gemini_cli_model": "retired-chat-model",
                     "gemini_cli_summary_model": "retired-summary-model"}
            for tier in workspace.FLEXIBLE_TIERS:
                stale[f"flexible_{tier}_backend"] = "gemini_cli"
                stale[f"gemini_cli_flexible_{tier}_model"] = "retired-tier-model"
            settings.write_text(json.dumps(stale), encoding="utf-8")
            before = settings.read_bytes()
            chat, model, summary_model, _permission, summary = workspace.get_run_config(temp_dir)
            self.assertEqual(chat, workspace.DEFAULT_BACKEND)
            self.assertEqual(model, get_backend(chat).default_model)
            self.assertEqual(summary, workspace.DEFAULT_SUMMARY_BACKEND)
            self.assertEqual(summary_model, get_backend(summary).default_summary_model)
            for tier, (backend, model) in workspace.get_flexible_run_config(temp_dir).items():
                self.assertEqual(backend, workspace.DEFAULT_FLEXIBLE_BACKEND)
                self.assertEqual(model, get_backend(backend).tier_model(tier))
            self.assertEqual(settings.read_bytes(), before)

    def test_every_selectable_agent_gets_verify_with_evidence(self) -> None:
        from Cozter.backends_agent import AVAILABLE_BACKENDS, get_backend

        self.assertEqual(
            sorted(AVAILABLE_BACKENDS),
            sorted([
                "flexible", "codex", "copilot", "claude_code",
                "grok", "antigravity_cli", "llama", "meta", "zai",
            ]),
        )
        for name in AVAILABLE_BACKENDS:
            backend = get_backend(name)
            for collaborative in (True, False):
                prompt = agent._build_backend_prompt(
                    backend, "make sure the project builds clean",
                    collaborative=collaborative,
                    allow_detached_requests=False,
                )
                self.assertIn(
                    "Verify-with-evidence", prompt, msg=f"agent={name}",
                )
                self.assertIn("exit codes", prompt, msg=f"agent={name}")
                self.assertIn(
                    "PARTIAL + remainder", prompt, msg=f"agent={name}",
                )


class CompactionTargetTests(unittest.TestCase):
    def test_flexible_targets_include_summary_and_every_tier(self) -> None:
        backend = SimpleNamespace(name=agent.flexible.BACKEND_NAME)
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            agent.workspace_module,
            "get_flexible_run_config",
            return_value={
                "low": ("llama", "small"),
                "mid": ("codex", "medium"),
                "high": ("zai", "large"),
            },
        ):
            targets = agent._compaction_context_targets(
                temp_dir,
                backend,
                None,
                "claude_code",
                "summary-model",
            )

        self.assertEqual(targets, (
            ("claude_code", "summary-model"),
            ("llama", "small"),
            ("codex", "medium"),
            ("zai", "large"),
        ))


class SessionResolutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_last_session_is_reused_without_routing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            existing = session.create_session(temp_dir, name="Existing")
            session.set_last_session(temp_dir, "user", existing["id"])
            with (
                mock.patch.object(agent.router, "select_or_create_session") as route,
                mock.patch.object(session, "set_last_session") as persist_pointer,
            ):
                session_id, data = await agent._resolve_or_create_user_session(
                    "continue work", temp_dir, "user", "summary-model", "codex",
                )

        self.assertEqual(session_id, existing["id"])
        self.assertEqual(data["id"], existing["id"])
        route.assert_not_called()
        persist_pointer.assert_not_called()

    async def test_missing_session_routes_and_persists_the_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            routed = session.create_session(temp_dir, name="Routed")
            session.set_last_session(temp_dir, "user", "missing-session")
            with mock.patch.object(
                agent.router,
                "select_or_create_session",
                new=mock.AsyncMock(return_value=(routed["id"], routed)),
            ) as route:
                session_id, data = await agent._resolve_or_create_user_session(
                    "new work", temp_dir, "user", "summary-model", "claude_code",
                )

            self.assertEqual(session.get_last_session(temp_dir, "user"), routed["id"])

        self.assertEqual(session_id, routed["id"])
        self.assertEqual(data, routed)
        route.assert_awaited_once_with(
            "new work", temp_dir, "summary-model", backend_name="claude_code",
        )

    async def test_router_does_not_overwrite_newer_selected_session(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            routed = session.create_session(temp_dir, name="Routed")
            self.assertIsNone(session.get_last_session(temp_dir, "user"))
            entered_router = asyncio.Event()
            release_router = asyncio.Event()

            async def blocked_router(*_args, **_kwargs):
                entered_router.set()
                await release_router.wait()
                return routed["id"], routed

            with mock.patch.object(
                agent.router,
                "select_or_create_session",
                new=mock.AsyncMock(side_effect=blocked_router),
            ) as route:
                resolve_task = asyncio.create_task(
                    agent._resolve_or_create_user_session(
                        "new work", temp_dir, "user", "summary-model", "codex",
                    ),
                )
                await asyncio.wait_for(entered_router.wait(), timeout=1)

                newer = session.create_session(temp_dir, name="Newer choice")
                session.set_last_session(temp_dir, "user", newer["id"])
                release_router.set()
                session_id, data = await resolve_task

            self.assertEqual(session_id, routed["id"])
            self.assertEqual(data, routed)
            self.assertEqual(session.get_last_session(temp_dir, "user"), newer["id"])
            route.assert_awaited_once_with(
                "new work", temp_dir, "summary-model", backend_name="codex",
            )


class DetachedTaskRequestTests(unittest.TestCase):
    def test_consuming_marker_keeps_it_out_of_session_and_chat_events(self) -> None:
        result = agent.AgentResult()
        result.events.append(agent.ChatEvent(
            kind="text",
            content="Starting it.\n[[background: Run checks.]]",
        ))
        result.text = "Starting it.\n[[background: Run checks.]]"

        agent._consume_detached_task_requests(result)

        self.assertEqual(result.text, "Starting it.")
        self.assertEqual(result.events[0].content, "Starting it.")
        self.assertEqual(
            [request.prompt for request in result.detached_task_requests],
            ["Run checks."],
        )

    def test_only_detached_backends_receive_the_marker_protocol(self) -> None:
        class _DetachedCapableBackend:
            supports_typed_plugins = True
            supports_plugin_prelude = False
            supports_detached_tasks = True

        class _ForegroundOnlyBackend:
            supports_typed_plugins = True
            supports_plugin_prelude = False
            supports_detached_tasks = False

        detached_prompt = agent._build_backend_prompt(
            _DetachedCapableBackend(), "do work", collaborative=True,
        )
        foreground_prompt = agent._build_backend_prompt(
            _ForegroundOnlyBackend(), "do work", collaborative=True,
        )

        self.assertIn("[[background: <task>]]", detached_prompt)
        self.assertNotIn("[[background: <task>]]", foreground_prompt)


class SessionResponseTests(unittest.TestCase):
    """[[await]] is a control marker the bot consumes, not conversation."""

    def _result(self, *texts: str) -> agent.AgentResult:
        result = agent.AgentResult()
        for text in texts:
            result.events.append(agent.ChatEvent(kind="text", content=text))
            result.text = text
        return result

    def test_await_marker_is_not_logged_to_session_history(self) -> None:
        # Logged markers would replay as assistant text.
        with tempfile.TemporaryDirectory() as temp_dir:
            saved = agent._format_session_response(
                self._result("Which retry path?\n\n[[await]]"), temp_dir,
            )
        self.assertEqual(saved, "Which retry path?")

    def test_a_text_event_that_is_only_a_marker_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            saved = agent._format_session_response(
                self._result("Done.", "[[await]]"), temp_dir,
            )
        self.assertEqual(saved, "Done.")

    def test_a_marker_only_reply_is_not_logged(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            saved = agent._format_session_response(
                self._result("[[await]]"), temp_dir,
            )
        self.assertEqual(saved, "")

    def test_cross_drive_attachment_paths_do_not_drop_the_turn(self) -> None:
        result = self._result("saved")
        result.events.append(agent.ChatEvent(
            kind="attachment", content="report.png",
        ))
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(
                agent.os.path, "relpath", side_effect=ValueError("cross-drive"),
            ),
        ):
            saved = agent._format_session_response(result, temp_dir)
        self.assertIn("saved", saved)
        self.assertIn("[Attachment: report.png]", saved)

    def test_symlinked_workspace_keeps_clean_relative_attachment_path(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            real_workspace = Path(root, "real")
            linked_workspace = Path(root, "link")
            real_workspace.mkdir()
            try:
                linked_workspace.symlink_to(real_workspace, target_is_directory=True)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")
            (real_workspace / "report.png").write_bytes(b"png")
            result = self._result("saved")
            result.events.append(agent.ChatEvent(kind="attachment", content="report.png"))
            saved = agent._format_session_response(result, str(linked_workspace))
            self.assertIn("[Attachment: report.png]", saved)


class FormatUsageTests(unittest.TestCase):
    def test_none_and_empty_return_none(self) -> None:
        self.assertIsNone(agent.format_usage(None))
        self.assertIsNone(agent.format_usage({}))
        self.assertIsNone(agent.format_usage("not a dict"))

    def test_oversized_provider_counter_does_not_break_valid_usage(self) -> None:
        footer = agent.format_usage({
            "input_tokens": 10 ** 400, "output_tokens": 28,
            "total_cost_usd": 0.0123,
        })
        self.assertIsNotNone(footer)
        self.assertNotIn(" in", footer)
        self.assertIn("28 out", footer)
        self.assertIn("$0.0123", footer)

    def test_nonfinite_provider_cost_is_ignored(self) -> None:
        for invalid in (float("inf"), float("-inf"), float("nan"), 10 ** 400):
            with self.subTest(cost=repr(invalid)):
                self.assertIsNone(agent.format_usage({"total_cost_usd": invalid}))

    def test_bad_continuation_usage_cannot_poison_accounting(self) -> None:
        totals = {"input_tokens": 10, "total_cost_usd": 0.25}
        agent._accumulate_usage(totals, {
            "input_tokens": 10 ** 400, "output_tokens": 28,
            "total_cost_usd": float("inf"),
        })
        self.assertEqual(totals, {
            "input_tokens": 10, "output_tokens": 28, "total_cost_usd": 0.25,
        })
        totals["total_cost_usd"] = 1e308
        agent._accumulate_usage(totals, {"total_cost_usd": 1e308})
        self.assertEqual(totals["total_cost_usd"], 1e308)


class PromptTruncationDisclosureTests(unittest.TestCase):
    def test_planner_omission_marker_forces_coverage(self) -> None:
        history = "history line\n" * 2_000
        request = "the actual user request"
        output = agent._planner_context(history + request, request)
        self.assertLessEqual(len(output), agent._PLANNER_CONTEXT_CAP)
        self.assertIn(request, output)
        self.assertIn("every item/rule", output)


if __name__ == "__main__":
    unittest.main()
