"""Missing needed steps stay unfinished so recovery can retry them."""

import unittest

from Cozter import flexible


class BlockedJudgeVerdictTests(unittest.TestCase):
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

