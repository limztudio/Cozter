"""Unavailable required prerequisites remain unfinished for automatic recovery."""

import unittest

from Cozter import flexible


class BlockedJudgeVerdictTests(unittest.TestCase):
    def test_required_desktop_prerequisite_is_blocked_and_unverified(self):
        missing = (
            "Required interactive desktop checks remain: 301 tests skipped because "
            "the S4U scheduled task runs in Session 0 without a visible desktop."
        )
        next_instruction = "Run the task in the logged-on user's interactive desktop session."
        verdict = flexible.parse_judge(
            f"[VERDICT]\nBLOCKED\n[/VERDICT]\n[MISSING]\n{missing}\n[/MISSING]\n"
            f"[NEXT]\n{next_instruction}\n[/NEXT]\n"
        )
        self.assertTrue(verdict.blocked)
        self.assertFalse(verdict.should_continue)
        self.assertFalse(verdict.verified)
        self.assertEqual(verdict.missing, missing)
        self.assertEqual(verdict.next_instruction, next_instruction)

    def test_missing_authentication_prerequisite_can_omit_next_block(self):
        missing = "The explicitly requested provider deployment requires credentials absent from this environment."
        verdict = flexible.parse_judge(
            f"[VERDICT] blocked [/VERDICT]\n[MISSING] {missing} [/MISSING]"
        )
        self.assertTrue(verdict.blocked)
        self.assertFalse(verdict.should_continue)
        self.assertFalse(verdict.verified)
        self.assertEqual(verdict.missing, missing)
        self.assertEqual(verdict.next_instruction, "")

    def test_blocked_requires_nonempty_missing_prerequisite(self):
        for body in ("", "[MISSING][/MISSING]", "[MISSING] \n\t [/MISSING]",
                     "[NEXT]Log on to the desktop[/NEXT]"):
            with self.subTest(body=body):
                verdict = flexible.parse_judge("[VERDICT]BLOCKED[/VERDICT]\n" + body)
                self.assertFalse(verdict.blocked)
                self.assertFalse(verdict.should_continue)
                self.assertFalse(verdict.verified)

    def test_malformed_decisions_do_not_infer_an_external_blocker(self):
        for raw in (None, "", "BLOCKED: no desktop", "[VERDICT]UNKNOWN[/VERDICT]",
                    "[MISSING]No desktop[/MISSING]", "[VERDICT]CONTINUE[/VERDICT]"):
            with self.subTest(raw=raw):
                verdict = flexible.parse_judge(raw)
                self.assertFalse(verdict.blocked)
                self.assertFalse(verdict.should_continue)
                self.assertFalse(verdict.verified)

