"""Explicit independent inspections preserve legacy serial plans and prompts."""

import unittest

from Cozter import config, flexible
from Cozter.tests.helpers import temporary_config


class ParallelReadPlanTests(unittest.TestCase):
    def test_only_explicit_leading_marker_enables_both_execution_flags(self) -> None:
        plan = flexible.parse_plan(
            "[PLAN]\n"
            "1. [low] [parallel-read] inspect transport logs\n"
            "2. [mid] [PARALLEL-READ] inspect parser boundaries\n"
            "3. [high] repair related findings and verify\n"
            "[/PLAN]", "inspect and repair",
        )
        self.assertEqual(
            [(task.tier, task.instruction, task.read_only, task.independent)
             for task in plan.subtasks],
            [("low", "inspect transport logs", True, True),
             ("mid", "inspect parser boundaries", True, True),
             ("high", "repair related findings and verify", False, False)],
        )

    def test_execution_marker_does_not_duplicate_scope_and_first_seen_role_wins(self) -> None:
        for first, second, marked in (
            ("[parallel-read] inspect logs", "inspect logs", True),
            ("inspect logs", "[parallel-read] inspect logs", False),
        ):
            with self.subTest(first=first):
                plan = flexible.parse_plan(
                    f"1. [mid] {first}\n2. [mid] {second}\n3. [high] apply the fix",
                    "inspect logs and repair",
                )
                self.assertEqual(len(plan.subtasks), 2)
                self.assertEqual(plan.subtasks[0], flexible.Subtask(
                    "mid", "inspect logs", read_only=marked, independent=marked,
                ))
                self.assertEqual(plan.subtasks[1], flexible.Subtask("high", "apply the fix"))

    def test_marker_tolerates_bullets_and_spaces_without_relaxing_its_meaning(self) -> None:
        plan = flexible.parse_plan(
            "- [low] [ parallel-read ] inspect logs\n"
            "* [mid] [parallel] inspect settings\n"
            "3) [high] explain the [parallel-read] marker", "request",
        )
        self.assertTrue(plan.subtasks[0].read_only)
        self.assertTrue(plan.subtasks[0].independent)
        self.assertEqual(plan.subtasks[0].instruction, "inspect logs")
        self.assertFalse(plan.subtasks[1].read_only)
        self.assertFalse(plan.subtasks[1].independent)
        self.assertEqual(plan.subtasks[1].instruction, "[parallel] inspect settings")
        self.assertFalse(plan.subtasks[2].read_only)
        self.assertFalse(plan.subtasks[2].independent)

    def test_empty_marked_task_is_skipped_and_cannot_become_an_empty_worker(self) -> None:
        plan = flexible.parse_plan(
            "1. [low] [parallel-read]\n2. [mid] complete the request", "request",
        )
        self.assertEqual(plan.subtasks, (flexible.Subtask("mid", "complete the request"),))
        fallback = flexible.parse_plan("1. [low] [parallel-read]", "original request")
        self.assertEqual(fallback.subtasks, (flexible.Subtask("low", "original request"),))

    def test_followups_cannot_opt_themselves_into_concurrent_inspection(self) -> None:
        followups = flexible.parse_followups(
            "[followup:low] [parallel-read] inspect missing transport evidence\n"
            "[followup:low] inspect missing transport evidence\n"
            "[followup:high] apply the remaining fix",
        )
        self.assertEqual(followups, [
            flexible.Subtask("low", "inspect missing transport evidence"),
            flexible.Subtask("high", "apply the remaining fix"),
        ])


class ParallelReadPromptTests(unittest.TestCase):
    def test_read_only_restrictions_do_not_depend_on_independence_flag(self) -> None:
        serial_reader = flexible.Plan("inspect", (
            flexible.Subtask("low", "inspect a dependency", read_only=True),
        ))
        prompt = "\n".join(flexible.build_subtask_sections("request", serial_reader, 0, []).values())
        self.assertIn("Inspection only:", prompt)
        self.assertNotIn("run canonical build/test", prompt)


class FlexibleParallelConfigTests(unittest.TestCase):
    def test_invalid_values_cannot_expand_concurrency_beyond_four(self) -> None:
        for value in (0, -1, 5, 100, True, False, "4", 2.0, None, [], {}):
            with self.subTest(value=value), temporary_config({"flexible_max_parallel_workers": value}):
                self.assertEqual(config.get_flexible_max_parallel_workers(), 3)
