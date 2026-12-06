"""An early specialist advises one durable owner without another planning turn."""

import asyncio
from collections import Counter
import json
import unittest
from unittest import mock

from Cozter import agent, execution_state
from Cozter.backends_agent.base import AgentResult, record_completed_work
from Cozter.tests import test_flexible_tier_leases as lease_fixture


def owner_plan(*, tier="low", specialists=None):
    questions = specialists if specialists is not None else [
        {"tier": "high", "reason": "Resolve the design ambiguity before implementation",
         "task": "Inspect the cache/registry invariant and recommend a design without edits or execution"},
    ]
    return (
        "[SPECIALISTS]\n" + json.dumps(questions) + "\n[/SPECIALISTS]\n"
        f"[OWNER]\ntier: {tier}\nreason: Keep implementation and verification with one owner\n"
        "task: Implement and verify the complete original cache task\n[/OWNER]"
    )


class FlexibleOwnerRuntimeTests(unittest.IsolatedAsyncioTestCase):
    internal = lease_fixture.FlexibleTierLeaseTests.internal
    invoke = lease_fixture.FlexibleTierLeaseTests.invoke

    async def asyncSetUp(self):
        await lease_fixture.FlexibleTierLeaseTests.asyncSetUp(self)
        self.plan = owner_plan()

    async def test_early_specialist_runs_before_first_owner_without_throwaway_owner_call(self):
        calls = []
        roles = []

        async def drive(backend, _workspace_path, prompt, _model, approval, *, effort, **_kwargs):
            calls.append((backend.name, approval, effort))
            roles.append((await execution_state.record("owner-role-probe")).key)
            if backend.name == "meta":
                return AgentResult(text="Initial specialist finding: registry owns the cache key.",
                                   usage={"input_tokens": 3}), False
            self.assertIn("complete original cache task", prompt)
            self.assertIn("registry owns the cache key", prompt)
            return AgentResult(text="Original task implemented and verified.", usage={"input_tokens": 5}), False

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(calls, [("meta", "confirm", 100), ("llama", "full", 10)])
        self.assertNotEqual(roles[0], roles[1])
        self.assertEqual(result.usage, {"input_tokens": 8})
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 8})
        self.assertEqual(len(self.record.get("queue")), 1)
        self.assertEqual(self.record.get("cursor"), 1)
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_initial_specialist_cancellation_resumes_before_any_owner_starts(self):
        calls = Counter()
        order = []

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            calls[backend.name] += 1
            order.append(backend.name)
            if backend.name == "meta":
                if calls["meta"] == 1:
                    raise asyncio.CancelledError
                return AgentResult(text="Resumed initial specialist: cache lifetime is registry-bound."), False
            self.assertIn("cache lifetime is registry-bound", prompt)
            return AgentResult(text="Original cache task completed using the retained decision."), False

        with self.assertRaises(asyncio.CancelledError):
            await self.invoke(drive)
        self.assertEqual(order, ["meta"])
        self.assertEqual(self.record.get("cursor"), 0)
        self.assertEqual(len(self.record.get("tier_leases")["0"]), 1)

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(order, ["meta", "meta", "llama"])
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_completed_initial_specialist_is_not_repeated_after_owner_cancellation(self):
        calls = Counter()

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            calls[backend.name] += 1
            if backend.name == "meta":
                return AgentResult(text="Completed initial decision: preserve registry ownership.",
                                   usage={"input_tokens": 3}), False
            self.assertIn("preserve registry ownership", prompt)
            if calls["llama"] == 1:
                raise asyncio.CancelledError
            return AgentResult(text="Original owner implementation verified.", usage={"input_tokens": 5}), False

        with self.assertRaises(asyncio.CancelledError):
            await self.invoke(drive)
        self.assertIn("preserve registry ownership", str(self.record.get("tier_leases")))

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(calls, {"meta": 1, "llama": 2})
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 8})
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_owner_native_prerequisite_returns_all_new_usage_and_resume_does_not_rebill_helper(self):
        self.tiers["low"] = ("codex", "gpt-6.1-sol")
        calls = Counter()

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            calls[backend.name] += 1
            if backend.name == "meta":
                return AgentResult(text="Initial advisory evidence remains valid.",
                                   usage={"input_tokens": 3}), False
            self.assertIn("Initial advisory evidence remains valid", prompt)
            if calls["codex"] == 1:
                return AgentResult(text="PARTIAL: native prerequisite needs recovery.",
                                   usage={"input_tokens": 5}, continuation_reason="prerequisite"), False
            return AgentResult(text="Original native owner completed the retained task.",
                               usage={"input_tokens": 2}), False

        first, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertEqual(first.continuation_reason, "prerequisite")
        self.assertEqual(first.usage, {"input_tokens": 8})
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 8})
        self.assertEqual(self.record.get("cursor"), 0)
        self.assertEqual(self.record.get("tier_leases")["0"][0]["state"], "complete")

        resumed, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(resumed.error)
        self.assertEqual(calls, {"meta": 1, "codex": 2})
        self.assertEqual(resumed.usage, {"input_tokens": 2})
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 10})
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_distinct_supported_specialists_overlap_and_finish_before_owner(self):
        self.plan = owner_plan(specialists=[
            {"tier": "mid", "reason": "Inspect the understood migration boundary", "task": "Read the migration metadata"},
            {"tier": "high", "reason": "Resolve the coupled invariant", "task": "Analyze existing cache ownership"},
        ])
        started = set()
        finished = set()
        both = asyncio.Event()

        async def drive(backend, *_args, **_kwargs):
            if backend.name != "llama":
                started.add(backend.name)
                if len(started) == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), 2)
                finished.add(backend.name)
                return AgentResult(text=f"Specialist {backend.name} findings retained."), False
            self.assertEqual(finished, {"zai", "meta"})
            return AgentResult(text="Original owner completed implementation and verification."), False

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_parallel_initial_consultation_reuses_saved_sibling_after_other_is_cancelled(self):
        self.plan = owner_plan(specialists=[
            {"tier": "mid", "reason": "Inspect migration metadata", "task": "Read the migration metadata"},
            {"tier": "high", "reason": "Resolve the coupled invariant", "task": "Analyze cache ownership"},
        ])
        calls = Counter()
        saved_fast_helper = asyncio.Event()
        original_save = execution_state.ExecutionRecord.save

        async def save(record, **values):
            await original_save(record, **values)
            if any(item["tier"] == "mid" and item["state"] == "complete"
                   for item in values.get("tier_leases", {}).get("0", [])):
                saved_fast_helper.set()

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            calls[backend.name] += 1
            if backend.name == "zai":
                return AgentResult(text="Saved migration finding: retain version three.",
                                   usage={"input_tokens": 3}), False
            if backend.name == "meta":
                await asyncio.wait_for(saved_fast_helper.wait(), 2)
                if calls["meta"] == 1:
                    raise asyncio.CancelledError
                return AgentResult(text="Resumed invariant finding: registry owns cache lifetime.",
                                   usage={"input_tokens": 5}), False
            self.assertIn("retain version three", prompt)
            self.assertIn("registry owns cache lifetime", prompt)
            return AgentResult(text="Original owner implemented and verified both findings.",
                               usage={"input_tokens": 7}), False

        with mock.patch.object(execution_state.ExecutionRecord, "save", save):
            with self.assertRaises(asyncio.CancelledError):
                await self.invoke(drive)
            self.assertEqual(calls, {"zai": 1, "meta": 1})
            self.assertEqual(self.record.get("cursor"), 0)
            self.assertEqual([item["state"] for item in self.record.get("tier_leases")["0"]],
                             ["complete", "pending"])

            result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(calls, {"zai": 1, "meta": 2, "llama": 1})
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 15})
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_owner_followup_stays_with_same_cursor_model_and_scope(self):
        calls = []

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            calls.append(backend.name)
            if backend.name == "meta":
                return AgentResult(text="Initial specialist decision retained."), False
            if calls.count("llama") == 1:
                return AgentResult(text=(
                    "Initial cache repair verified.\n"
                    "[followup:high] Verify the newly discovered dependent cache export\n"
                )), False
            self.assertIn("newly discovered dependent cache export", prompt)
            return AgentResult(text="Original cache task and dependent export verified."), False

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(calls, ["meta", "llama", "llama"])
        self.assertEqual([row["tier"] for row in self.record.get("queue")], ["low"])
        self.assertEqual(self.record.get("cursor"), 1)
        self.assertIn("newly discovered dependent cache export", str(self.record.get("owner_obligations")))
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_large_followup_report_pages_all_scope_and_resumes_after_page_cancellation(self):
        self.plan = owner_plan(specialists=[])
        instructions = [
            f"OWNER-SCOPE-{number:03d} Inspect source/{number:03d}/cache.cpp and verify the registry contract "
            + "against the retained original requirements and the exact generated export references. " * 3
            + f"END-SCOPE-{number:03d}"
            for number in range(55)
        ]
        report = "Earlier verified build evidence. " * 250 + "\n" + "\n".join(
            f"[followup:high] {instruction}" for instruction in instructions
        )
        completed = set()
        pages = []
        roles = []
        interrupted = False

        async def drive(backend, _workspace_path, prompt, model, approval, *, effort, **_kwargs):
            nonlocal interrupted
            roles.append((backend.name, model, approval, effort,
                          (await execution_state.record("paged-owner-role-probe")).key))
            if len(roles) == 1:
                return AgentResult(text=report, usage={"input_tokens": 3}), False
            saved = await execution_state.current_execution().record({"record": "flexible_plan", "worker": "main"})
            rows = saved.get("owner_obligations")["0"]
            self.assertEqual([row["instruction"] for row in rows], instructions)
            self.assertEqual({row["instruction"] for row in rows if row["resolved"]}, completed)
            selected = [instruction for instruction in instructions if instruction in prompt]
            self.assertTrue(selected)
            self.assertTrue(completed.isdisjoint(selected))
            self.assertLess(sum(len(instruction) for instruction in selected), agent._OWNER_OBLIGATION_CHARS)
            if pages and not interrupted:
                interrupted = True
                raise asyncio.CancelledError
            pages.append(selected)
            completed.update(selected)
            return AgentResult(text=f"Verified the supplied source page {len(pages)}.",
                               usage={"input_tokens": 2}), False

        with self.assertRaises(asyncio.CancelledError):
            await self.invoke(drive)
        self.assertEqual(len(pages), 1)
        self.assertLess(len(completed), len(instructions))
        self.assertEqual(self.record.get("cursor"), 0)
        saved_ids = [row["id"] for row in self.record.get("owner_obligations")["0"]]
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 5})

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertFalse(result.error)
        self.assertEqual(completed, set(instructions))
        self.assertGreater(len(pages), 1)
        rows = self.record.get("owner_obligations")["0"]
        self.assertEqual([row["id"] for row in rows], saved_ids)
        self.assertTrue(all(row["resolved"] for row in rows))
        self.assertEqual(self.record.get("cursor"), 1)
        self.assertEqual(len(set(roles)), 1)
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 3 + 2 * len(pages)})
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_initial_consultations_share_the_three_request_helper_bound(self):
        self.plan = owner_plan(specialists=[
            {"tier": "mid", "reason": "Inspect migration metadata", "task": "Read the current migration metadata"},
            {"tier": "high", "reason": "Resolve the design decision", "task": "Analyze the existing invariant"},
        ])
        calls = Counter()

        async def drive(backend, *_args, **_kwargs):
            calls[backend.name] += 1
            if backend.name == "llama":
                return AgentResult(text=lease_fixture.lease("high", f"later-question-{calls['llama']}")), False
            return AgentResult(text="Read-only specialist findings retained."), False

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertTrue(result.error)
        self.assertFalse(result.completion_verified)
        self.assertEqual(calls, {"zai": 1, "meta": 2, "llama": 2})
        self.assertEqual(self.record.get("cursor"), 0)
        self.assertEqual(self.record.get("lease_rounds")["0"], 3)
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_repeat_limit_reports_unfinished_scope_and_latest_evidence_on_cached_resume(self):
        self.plan = owner_plan(specialists=[])
        calls = []
        roles = []
        hints = ("high", "mid", "low", "high")
        repeated = "Verify dependent cache export"
        other_pending = "Check the generated workspace registration"
        earlier_report = "The first build could not locate the registry fixture."
        latest_report = "The rebuild passed, but the generated export still points to the old registry entry."

        async def drive(backend, _workspace_path, prompt, *_args, **_kwargs):
            self.assertEqual(backend.name, "llama")
            roles.append((await execution_state.record("repeated-owner-role-probe")).key)
            calls.append(prompt)
            if len(calls) == 2:
                self.assertIn(repeated, prompt)
            if len(calls) == len(hints):
                text = f"{latest_report}\n[followup:high] {repeated}\n[followup:mid] {other_pending}"
            else:
                text = f"{earlier_report}\n[followup:{hints[len(calls) - 1]}] {repeated}"
            return AgentResult(text=text, usage={"input_tokens": 2}), False

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertIn("repeatedly returned unresolved obligations", result.error)
        self.assertIn("Unfinished work", result.text)
        self.assertIn(repeated, result.text)
        self.assertIn(other_pending, result.text)
        self.assertIn("Latest owner report", result.text)
        self.assertIn(latest_report, result.text)
        self.assertNotIn(earlier_report, result.text)
        self.assertNotIn("[followup:", result.text)
        self.assertFalse(result.completion_verified)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(set(roles)), 1)
        self.assertEqual(self.record.get("cursor"), 0)
        obligations = self.record.get("owner_obligations")["0"]
        self.assertEqual(
            [(row["instruction"], row["repeats"], row["resolved"]) for row in obligations],
            [(repeated, 3, False), (other_pending, 0, False)],
        )
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 8})

        worker_outputs = self.record.get("worker_outputs")
        worker_outputs["0"]["terminal_text"] = (
            "PARTIAL: The same owner returned the same unfinished scope after three supplied continuations "
            "without resolving it or requesting specialist help. Its evidence and obligations are saved.\n"
            "The current task and its dependent work remain unfinished."
        )
        await self.record.save(worker_outputs=worker_outputs)
        resumed, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertEqual(resumed.error, result.error)
        self.assertEqual(resumed.text, result.text)
        self.assertFalse(resumed.completion_verified)
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.record.get("usage_processed_audit"), {"input_tokens": 8})
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_distinct_completed_reads_keep_owner_working_until_evidence_stops_changing(self):
        self.plan = owner_plan(specialists=[])
        remaining = "Finish the full source coverage review and repeat it without findings"
        inspected = (
            "core/cache.cpp:1-120",
            "core/cache.cpp:121-240",
            "core/cache_export.cpp:1-150",
            "tests/cache_export_test.cpp:1-160",
        )
        reports = iter([
            *((target, f"Reviewed {target}; no edits needed.") for target in inspected),
            (inspected[-1], "Rechecked the existing cache export test reads."),
            None,  # Interrupt before the next result is available.
            (inspected[-1], "The existing test evidence still covers the same file range."),
            (inspected[-1], "The earlier test inspection still holds. No new range was reviewed."),
        ])
        calls = []
        completed_reads = set()

        async def drive(backend, _workspace_path, prompt, model, approval, *, effort, **_kwargs):
            role = (await execution_state.record("repeated-owner-read-role-probe")).key
            calls.append((backend.name, model, approval, effort, role))
            if len(calls) == 2:
                self.assertIn(remaining, prompt)
            evidence = next(reports)
            if evidence is None:
                raise asyncio.CancelledError
            target, report = evidence
            result = AgentResult(text=f"{report}\n[followup:low] {remaining}", usage={"input_tokens": 2})
            record_completed_work(result, "read_files", target)
            completed_reads.update(result.completed_work)
            return result, False

        with self.assertRaises(asyncio.CancelledError):
            await self.invoke(drive)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(completed_reads), 4)
        self.assertCountEqual(self.record.get("owner_completed_work"), completed_reads)
        self.assertEqual(self.record.get("owner_obligations")["0"][0]["repeats"], 1)
        self.assertEqual(self.record.get("cursor"), 0)

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertIn("repeatedly returned unresolved obligations", result.error)
        self.assertIn(remaining, result.text)
        self.assertIn("No new range was reviewed.", result.text)
        self.assertFalse(result.completion_verified)
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(set(calls)), 1)
        self.assertEqual(self.record.get("owner_obligations")["0"][0]["repeats"], 3)
        self.assertCountEqual(self.record.get("owner_completed_work"), completed_reads)

        cached, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertEqual((cached.error, cached.text), (result.error, result.text))
        self.assertEqual(len(calls), 8)
        self.assertEqual(self.record.get("owner_obligations")["0"][0]["repeats"], 3)
        self.assertCountEqual(self.record.get("owner_completed_work"), completed_reads)
        self.assertEqual(self.record.get("cursor"), 0)
        self.assertEqual(self.internal_labels, ["Flexible planner"])

    async def test_owner_followup_cap_stops_churn_with_changing_work_and_rewritten_followups(self):
        self.plan = owner_plan(specialists=[])
        calls = 0
        interrupted = False

        async def drive(*_args, **_kwargs):
            nonlocal calls, interrupted
            calls += 1
            if calls == 5 and not interrupted:
                interrupted = True
                raise asyncio.CancelledError
            result = AgentResult(
                text=f"Partial step {calls}\n[followup:low] Rewritten next item {calls}",
                usage={"input_tokens": 1},
            )
            record_completed_work(result, "command", f"step-{calls}")
            return result, False

        with self.assertRaises(asyncio.CancelledError):
            await self.invoke(drive)
        self.assertEqual(self.record.get("owner_followup_rounds")["0"], 4)

        result, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertEqual(result.error, agent._OWNER_FOLLOWUP_ERROR)
        self.assertFalse(result.completion_verified)
        self.assertEqual(calls, 2 + agent._OWNER_FOLLOWUP_LIMIT)
        self.assertIn("exceeded 8 follow-up continuations", result.text)
        self.assertNotIn("[followup:", result.text)

        cached, restarting = await self.invoke(drive)

        self.assertFalse(restarting)
        self.assertEqual((cached.error, cached.text), (result.error, result.text))
        self.assertEqual(calls, 2 + agent._OWNER_FOLLOWUP_LIMIT)
