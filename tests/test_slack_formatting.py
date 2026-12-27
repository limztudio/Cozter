"""Slack native-Markdown block rendering tests."""

import unittest
from types import SimpleNamespace

from Cozter.backends_bot.base import MessageHandle
from Cozter.backends_bot.slack import (
    SlackBot,
    _SLACK_MARKDOWN_LIMIT,
    _slack_retry_delay,
    _split_slack_markdown,
)
from slack_sdk.errors import SlackApiError
from slack_sdk.web.async_slack_response import AsyncSlackResponse


class _RecordingSlackClient:
    def __init__(self) -> None:
        self.posts: list[dict] = []
        self.updates: list[dict] = []

    async def chat_postMessage(self, **kwargs):
        self.posts.append(kwargs)
        return {"ts": f"{len(self.posts)}.0"}

    async def chat_update(self, **kwargs):
        self.updates.append(kwargs)


class _MarkdownRejectingClient(_RecordingSlackClient):
    def rejection(self) -> SlackApiError:
        response = AsyncSlackResponse(
            client=None, http_verb="POST", api_url="https://slack.com/api/chat.postMessage",
            req_args={}, data={"ok": False, "error": "invalid_blocks"}, headers={}, status_code=400,
        )
        return SlackApiError("Markdown blocks are unavailable", response)

    async def chat_postMessage(self, **kwargs):
        if "blocks" in kwargs:
            raise self.rejection()
        return await super().chat_postMessage(**kwargs)

    async def chat_update(self, **kwargs):
        if "blocks" in kwargs:
            raise self.rejection()
        await super().chat_update(**kwargs)


class SlackFormattingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.client = _RecordingSlackClient()
        self.bot = SlackBot("bot-token", "app-token", ["C1"])
        self.bot.app = SimpleNamespace(client=self.client)

    def test_split_before_inline_fence_keeps_original_text_and_limit(self) -> None:
        source = "x" * 100 + "```python\n" + "y" * 100
        chunks = _split_slack_markdown(source, limit=100)
        self.assertEqual("".join(chunks), source)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertFalse(chunks[1].startswith("```"))

    def test_split_after_fence_looking_prefix_keeps_original_text_and_limit(self) -> None:
        source = "```" + "x" * 97 + "```" + "y" * 100
        chunks = _split_slack_markdown(source, limit=100)
        self.assertEqual("".join(chunks), source)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))

    def test_long_opener_and_different_later_marker_remain_balanced(self) -> None:
        opener = "```" + "python" * 10
        source = opener + "\n" + "code\n" * 50 + "```\n" + "~" * 40 + "\nx\n" + "~" * 40 + "\n"
        chunks = _split_slack_markdown(source, limit=100)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertTrue(any(chunk.startswith(opener + "\n") for chunk in chunks))
        self.assertTrue(any(chunk.startswith(opener + "\ncode") for chunk in chunks[1:]))
        self.assertTrue(all(chunk.count("```") % 2 == 0 for chunk in chunks))

    def test_cr_fence_events_are_not_split_between_chunks(self) -> None:
        source = "```\r" + "x" * 8 + "\r```\r" + "y" * 30
        chunks = _split_slack_markdown(source, limit=20)
        self.assertTrue(all(len(chunk) <= 20 for chunk in chunks))
        self.assertTrue(all(chunk.count("```") % 2 == 0 for chunk in chunks))

    def test_code_line_fragment_cannot_become_a_closing_fence(self) -> None:
        source = "```\n" + "x" * 92 + "```\nsecret\n```\n"
        chunks = _split_slack_markdown(source, limit=100)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        for chunk in chunks:
            if "secret" in chunk:
                self.assertNotIn("```\n```\nsecret", chunk)

    async def test_sdk_response_rejections_propagate_for_posts_and_edits(self):
        self.client = _MarkdownRejectingClient()
        self.bot.app = SimpleNamespace(client=self.client)
        with self.assertRaises(SlackApiError):
            await self.bot.send_text("C1", "# Title", rich=True)
        with self.assertRaises(SlackApiError):
            await self.bot.edit_text(MessageHandle("C1", "10.0"), "# Working", rich=True)
        self.assertEqual(self.client.posts, [])
        self.assertEqual(self.client.updates, [])

    def test_long_markdown_is_split_with_fences_balanced(self) -> None:
        source = "```python\n" + ("print('x')\n" * 1_500) + "```\n"

        chunks = _split_slack_markdown(source, limit=1_000)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1_000 for chunk in chunks))
        self.assertTrue(all(chunk.count("```") % 2 == 0 for chunk in chunks))
        self.assertTrue(chunks[0].startswith("```python\n"))
        self.assertTrue(chunks[1].startswith("```python\n"))
        self.assertLessEqual(max(map(len, chunks)), _SLACK_MARKDOWN_LIMIT)

    def test_long_markdown_preserves_nonstandard_fence_markers(self) -> None:
        source = (
            "````python\n"
            "```not-a-close\n"
            + ("print('x')\n" * 100)
            + "````\n"
        )

        chunks = _split_slack_markdown(source, limit=250)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))
        self.assertTrue(all(chunk.count("````") == 2 for chunk in chunks))
        self.assertTrue(chunks[1].startswith("````python\n"))

    def test_long_markdown_preserves_tilde_fences(self) -> None:
        source = "~~~python\n" + ("print('x')\n" * 100) + "~~~\n"

        chunks = _split_slack_markdown(source, limit=250)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))
        self.assertTrue(all(chunk.count("~~~") == 2 for chunk in chunks))
        self.assertTrue(chunks[1].startswith("~~~python\n"))

    def test_long_unclosed_fence_is_closed_in_final_chunk(self) -> None:
        source = "```python\n" + ("print('x')\n" * 100)

        chunks = _split_slack_markdown(source, limit=250)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))
        self.assertTrue(chunks[-1].endswith("```"))

    def test_oversized_fence_opener_still_sends_bounded_chunks(self) -> None:
        source = "```" + ("python " * 100)

        chunks = _split_slack_markdown(source, limit=100)

        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))

    def test_inline_triple_backtick_line_does_not_open_split_fence(self) -> None:
        source = "```inline```\n" + ("plain text line\n" * 40)

        chunks = _split_slack_markdown(source, limit=250)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))
        self.assertEqual("".join(chunks), source)


class SlackRetryDelayTests(unittest.TestCase):
    def _throttled(self, headers: dict) -> float | None:
        response = SimpleNamespace(
            data={"error": "ratelimited"}, headers=headers,
        )
        return _slack_retry_delay(SlackApiError("ratelimited", response))

    def test_bool_retry_after_is_rejected(self) -> None:
        self.assertIsNone(self._throttled({"Retry-After": True}))
        self.assertIsNone(self._throttled({"Retry-After": False}))
        self.assertEqual(self._throttled({"Retry-After": "2"}), 2.5)


class TelegramRetryDelayTests(unittest.TestCase):
    def test_bool_retry_after_is_rejected(self) -> None:
        from Cozter.backends_bot.telegram import _telegram_retry_delay

        class _TelegramThrottleError(Exception):
            def __init__(self, value: object) -> None:
                super().__init__("throttled")
                self.retry_after = value

        self.assertIsNone(_telegram_retry_delay(_TelegramThrottleError(True)))
        self.assertIsNone(_telegram_retry_delay(_TelegramThrottleError(False)))
        self.assertEqual(_telegram_retry_delay(_TelegramThrottleError(3)), 3.5)

    def test_openai_retry_after_rejects_bool(self) -> None:
        from Cozter.backends_agent._openai_agent import _parse_retry_after

        self.assertIsNone(_parse_retry_after(True))  # type: ignore[arg-type]
        self.assertIsNone(_parse_retry_after(False))  # type: ignore[arg-type]
        self.assertEqual(_parse_retry_after("2"), 2.0)


if __name__ == "__main__":
    unittest.main()
