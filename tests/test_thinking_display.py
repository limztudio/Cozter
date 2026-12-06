"""Tests for the live 'Thinking...' preview composition.

During a turn the bot streams recent tool activity plus the latest answer
text into an editable status message. _compose_thinking_display builds that
string; it must keep the newest tool lines and the tail of long text.
"""

import unittest

from Cozter.backends_bot.base import BotPlatform


class ThinkingDisplayTests(unittest.TestCase):
    def test_keeps_only_last_five_tool_lines(self) -> None:
        lines = [f"» step {step}" for step in range(8)]
        output = BotPlatform._compose_thinking_display(lines, "")
        self.assertIn("» step 7", output)
        self.assertNotIn("» step 0", output)
        self.assertIn("… [3 older update(s) omitted — preview only]", output)

    def test_truncates_long_text_keeping_tail(self) -> None:
        long_text = "HEAD" + "b" * 1000 + "TAIL"
        output = BotPlatform._compose_thinking_display([], long_text)
        self.assertIn("TAIL", output)
        self.assertNotIn("HEAD", output)
        self.assertIn("… [preview]", output)
        self.assertLessEqual(len(output), 720)

    def test_short_id_clip_has_visible_marker(self) -> None:
        from Cozter.backends_bot.signal import _short_id
        clipped = _short_id("x" * 40)
        self.assertIn("…", clipped)
        self.assertLessEqual(len(clipped), 12)
        self.assertEqual(_short_id("short"), "short")


if __name__ == "__main__":
    unittest.main()
