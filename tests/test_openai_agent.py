"""Tests for the shared OpenAI-compatible loop's transient-failure retry.

The streaming/retry client lives in backends_agent._openai_agent and is
used by both the llama and zai backends. A completion is safe to retry
because tool side effects only run after _stream_completion returns, so
dropped connections / read timeouts / HTTP 429 / 5xx are retried with
backoff. These tests stub the single-attempt request so no real server is
contacted.
"""

import asyncio
import copy
import inspect
import json
import unittest
from unittest import mock

from Cozter import skills
from Cozter.backends_agent._http_process import HttpAgentProcess
from Cozter.backends_agent import _openai_agent as openai_agent
from Cozter.backends_agent.base import AgentResult
from Cozter.tests.helpers import EventCaptureProcess


class OpenAIBackoffTests(unittest.TestCase):
    def test_backoff_honors_retry_after_and_caps(self) -> None:
        self.assertEqual(openai_agent._backoff_delay(1, 3.0), 3.0)
        self.assertEqual(openai_agent._backoff_delay(9, 100.0), 10.0)
        self.assertGreaterEqual(openai_agent._backoff_delay(3), openai_agent._backoff_delay(1))
        self.assertLessEqual(openai_agent._backoff_delay(20), 10.0 * 1.25)


class HttpAgentProcessCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_before_driver_starts_closes_coroutine_and_stdout(self) -> None:
        async def body() -> None:
            self.fail("a cancelled launch must not run")

        coroutine = body()
        process = HttpAgentProcess("test")
        process.start(coroutine)
        process.kill()
        self.assertEqual(await process.wait(), 130)
        self.assertEqual(process.returncode, 130)
        self.assertEqual(inspect.getcoroutinestate(coroutine), inspect.CORO_CLOSED)
        self.assertEqual(await asyncio.wait_for(process.stdout.read(), timeout=1), b"")


class OpenAIRetryLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._original_once = openai_agent._stream_once
        self._original_delay = openai_agent._backoff_delay

        def _no_delay(*args, **kwargs) -> float:
            return 0.0

        openai_agent._backoff_delay = _no_delay

    def tearDown(self) -> None:
        openai_agent._stream_once = self._original_once
        openai_agent._backoff_delay = self._original_delay

    def _run(self, once) -> tuple:
        openai_agent._stream_once = once
        return asyncio.run(openai_agent._stream_completion(
            "http://x/chat/completions", {}, {}, 2, "test",
        ))

    def test_retries_then_succeeds(self) -> None:
        calls = {"count": 0}

        async def once(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] < 3:
                raise openai_agent._RetryableError("boom")
            return "ok", "", []

        self.assertEqual(self._run(once), ("ok", "", []))
        self.assertEqual(calls["count"], 3)

    def test_retry_discards_partial_reasoning_from_failed_stream(self) -> None:
        failed = FakeSseResponse([
            b'data: {"choices":[{"delta":{"reasoning_content":"old"}}]}\n\n',
        ])
        succeeded = FakeSseResponse([
            b'data: {"choices":[{"delta":{"reasoning_content":"new"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
            b'data: [DONE]\n\n',
        ])
        with (
            mock.patch.object(
                openai_agent.aiohttp,
                "ClientSession",
                side_effect=[FakeSseSession(failed), FakeSseSession(succeeded)],
            ),
            mock.patch.object(openai_agent, "_backoff_delay", return_value=0.0),
        ):
            result = asyncio.run(openai_agent._stream_completion(
                "http://x/chat/completions", {}, {}, 1, "test",
            ))

        self.assertEqual(result, ("answer", "new", []))

    def test_gives_up_after_max_retries(self) -> None:
        calls = {"count": 0}

        async def once(*args, **kwargs):
            calls["count"] += 1
            raise openai_agent._RetryableError("always fails")

        with self.assertRaises(RuntimeError):
            self._run(once)
        self.assertEqual(calls["count"], 3)

    def test_exhausted_transport_retry_surfaces_translated_error(self) -> None:
        async def once(*args, **kwargs):
            try:
                raise TimeoutError("read timed out")
            except TimeoutError as exc:
                raise openai_agent._RetryableError("provider timed out") from exc

        with self.assertRaisesRegex(RuntimeError, r"test request timed out"):
            self._run(once)

    def test_sse_null_error_field_does_not_abort_valid_stream(self) -> None:
        response = FakeSseResponse([
            b'data: {"choices":[{"delta":{"content":"ok"}}],"error":null}\n\n',
            b'data: [DONE]\n\n',
        ])
        with mock.patch.object(
            openai_agent.aiohttp, "ClientSession", side_effect=[FakeSseSession(response)],
        ):
            result = asyncio.run(openai_agent._stream_completion(
                "http://x/chat/completions", {}, {}, 0, "test",
            ))
        self.assertEqual(result, ("ok", "", []))


class _SseContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_any(self):
        while self._chunks:
            yield self._chunks.pop(0)

    async def read(self, size: int = -1) -> bytes:
        if size < 0:
            data = b"".join(self._chunks)
            self._chunks.clear()
            return data
        parts = []
        while self._chunks and size > 0:
            chunk = self._chunks.pop(0)
            parts.append(chunk[:size])
            if len(chunk) > size:
                self._chunks.insert(0, chunk[size:])
            size -= len(parts[-1])
        return b"".join(parts)


class _ReadableContent(_SseContent):
    """Minimal response body stub that records bounded read requests."""

    def __init__(self, chunks: list[bytes]) -> None:
        super().__init__(chunks)
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if not self._chunks:
            return b""
        chunk = self._chunks[0]
        if size < 0 or len(chunk) <= size:
            self._chunks.pop(0)
            return chunk
        self._chunks[0] = chunk[size:]
        return chunk[:size]


class FakeSseResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self.status = 200
        self.headers: dict[str, str] = {}
        self.content = _SseContent(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    async def text(self) -> str:
        return ""


class FakeSseSession:
    def __init__(self, response: FakeSseResponse) -> None:
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        return None

    def post(self, *args, **kwargs) -> FakeSseResponse:
        return self._response


class OpenAIStreamShapeTests(unittest.TestCase):
    def test_sse_line_cap_aborts_instead_of_accepting_following_events(self) -> None:
        async def collect() -> None:
            content = _SseContent([b"x" * 2048, b"\nvalid\n"])
            with (
                mock.patch.object(openai_agent, "_MAX_SSE_LINE_BYTES", 1024),
                self.assertRaisesRegex(openai_agent._SseEventTooLargeError, "SSE line exceeded"),
            ):
                _ = [line async for line in openai_agent._iter_sse_lines(content)]

        asyncio.run(collect())

    def test_oversized_argument_delta_never_returns_pending_tool_call(self) -> None:
        events = [
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"name": "write_file", "arguments": "{}"},
            }]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": "x" * 1_000},
            }]}}]},
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_SSE_LINE_BYTES", 200),
            self.assertRaisesRegex(openai_agent._RetryableError, "SSE line exceeded"),
        ):
            self._stream(events)

    def test_stream_once_runs_without_wall_clock_timeout(self) -> None:
        captured: list[object] = []

        class _RecordingSseSession(FakeSseSession):
            def post(self, *args, **kwargs):
                captured.append(kwargs.get("timeout"))
                return super().post(*args, **kwargs)

        response = FakeSseResponse([
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            b'data: [DONE]\n\n',
        ])
        with mock.patch.object(
            openai_agent.aiohttp, "ClientSession", return_value=_RecordingSseSession(response),
        ):
            text, _, _ = asyncio.run(openai_agent._stream_once(
                "http://x/chat/completions", {}, {}, "test",
            ))
        self.assertEqual(text, "ok")
        timeout = captured[0]
        self.assertIsNone(timeout.total)
        self.assertIsNone(timeout.sock_read)
        self.assertEqual(timeout.sock_connect, 30)
        self.assertEqual(timeout.connect, 30)

    def _stream(
        self, events: list[object], *, include_done: bool = True,
    ) -> tuple[str, str, list[dict]]:
        lines = [
            f"data: {json.dumps(event)}\n\n".encode()
            for event in events
        ]
        if include_done:
            lines.append(b"data: [DONE]\n\n")
        response = FakeSseResponse([b"".join(lines)])
        session = FakeSseSession(response)
        with mock.patch.object(openai_agent.aiohttp, "ClientSession", return_value=session):
            return asyncio.run(openai_agent._stream_once(
                "http://x/chat/completions", {}, {}, "test",
            ))

    def test_malformed_sse_shapes_are_ignored_without_losing_valid_deltas(
        self,
    ) -> None:
        text, reasoning, tool_calls = self._stream([
            [],
            "not a completion object",
            {"choices": None},
            {"choices": {}},
            {"choices": [None]},
            {"choices": [{"delta": None}]},
            {"choices": [{"delta": "not an object"}]},
            {
                "choices": [{
                    "delta": {
                        "content": "Hello",
                        "tool_calls": {"not": "a list"},
                    },
                }],
            },
            {
                "choices": [{
                    "delta": {
                        "content": " world",
                        "tool_calls": [
                            None,
                            "not an object",
                            {"index": "not an integer"},
                            {"index": -1},
                            {"index": 0, "function": "not an object"},
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"x.txt"}',
                                },
                            },
                        ],
                    },
                }],
            },
        ])

        self.assertEqual(text, "Hello world")
        self.assertEqual(reasoning, "")
        self.assertEqual(tool_calls, [{
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": '{"path":"x.txt"}',
            },
        }])

    def test_reasoning_deltas_are_retained_separately_and_in_order(
        self,
    ) -> None:
        text, reasoning, tool_calls = self._stream([
            {"choices": [{"delta": {"reasoning_content": "inspect "}}]},
            {
                "choices": [{
                    "delta": {
                        "content": "Checking ",
                        "tool_calls": [{
                            "index": 0,
                            "id": "call-1",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":',
                            },
                        }],
                    },
                }],
            },
            {"choices": [{"delta": {"reasoning_content": "the file"}}]},
            {
                "choices": [{
                    "delta": {
                        "content": "now.",
                        "tool_calls": [{
                            "index": 0,
                            "function": {"arguments": '"x.txt"}'},
                        }],
                    },
                }],
            },
        ])

        self.assertEqual(text, "Checking now.")
        self.assertEqual(reasoning, "inspect the file")
        self.assertEqual(tool_calls, [{
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": '{"path":"x.txt"}',
            },
        }])

    def test_sse_error_message_is_bounded(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._stream([{"error": "x" * 2_000}])

        self.assertLessEqual(len(str(raised.exception)), 535)

    def test_sse_error_preserves_messages_within_the_preview_cap(self) -> None:
        for length in (489, 490, 500):
            message = "x" * length
            with self.subTest(length=length), self.assertRaises(RuntimeError) as raised:
                self._stream([{"error": {"message": message}}])
            self.assertEqual(str(raised.exception), f"test stream error: {message}")

    def test_http_errors_preserve_bodies_within_the_preview_cap(self) -> None:
        async def stream(status: int, body: str) -> None:
            response = FakeSseResponse([])
            response.status = status
            response.content = _ReadableContent([body.encode()])
            with mock.patch.object(
                openai_agent.aiohttp, "ClientSession", return_value=FakeSseSession(response),
            ), self.assertRaises(RuntimeError) as raised:
                await openai_agent._stream_once("http://x/chat/completions", {}, {}, "test")
            self.assertEqual(str(raised.exception), f"test returned HTTP {status}: {body}")

        for status, lengths in ((400, (489, 490, 500)), (429, (189, 190, 200))):
            for length in lengths:
                with self.subTest(status=status, length=length):
                    asyncio.run(stream(status, "x" * length))

    def test_http_error_body_read_is_bounded(self) -> None:
        async def stream() -> None:
            content = _ReadableContent([
                b"x" * (openai_agent._MAX_HTTP_ERROR_BODY_BYTES * 2),
            ])
            response = FakeSseResponse([])
            response.status = 400
            response.content = content
            session = FakeSseSession(response)
            with mock.patch.object(
                openai_agent.aiohttp, "ClientSession", return_value=session,
            ), self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                await openai_agent._stream_once(
                    "http://x/chat/completions", {}, {}, "test",
                )
            self.assertEqual(
                content.read_sizes, [openai_agent._MAX_HTTP_ERROR_BODY_BYTES],
            )
            self.assertEqual(
                len(content._chunks[0]), openai_agent._MAX_HTTP_ERROR_BODY_BYTES,
            )

        asyncio.run(stream())

    def test_eof_without_completion_marker_is_retryable(self) -> None:
        with self.assertRaisesRegex(
            openai_agent._RetryableError, "before a completion marker",
        ):
            self._stream([
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call-1",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"x.txt"',
                                },
                            }],
                        },
                    }],
                },
            ], include_done=False)

    def test_error_finish_reason_never_returns_partial_tool_call(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "response was incomplete"):
            self._stream([
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call-1",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"x.txt"',
                                },
                            }],
                        },
                        "finish_reason": "model_context_window_exceeded",
                    }],
                },
            ])

    def test_content_filter_never_returns_pending_tool_calls(self) -> None:
        tool_delta = {"tool_calls": [{
            "index": 0,
            "id": "call-1",
            "function": {
                "name": "write_file",
                "arguments": '{"path":"x.txt","content":"partial"}',
            },
        }]}
        # A filter can terminate either alongside the last delta or after
        # earlier arguments. Valid JSON alone does not prove completion.
        for same_event in (False, True):
            with self.subTest(same_event=same_event):
                events = [] if same_event else [{
                    "choices": [{"delta": tool_delta}],
                }]
                events.append({"choices": [{
                    "delta": tool_delta if same_event else {},
                    "finish_reason": "content_filter",
                }]})
                with self.assertRaisesRegex(
                    RuntimeError, "content_filter while a tool call was pending",
                ) as raised:
                    self._stream(events)
                # Filtering is deterministic; do not automatically retry it.
                self.assertNotIsInstance(raised.exception, openai_agent._RetryableError)

    def test_content_filter_keeps_text_without_tool_calls(self) -> None:
        text, reasoning, tool_calls = self._stream([{"choices": [{
            "delta": {"content": "available text"},
            "finish_reason": "content_filter",
        }]}])
        self.assertEqual((text, reasoning, tool_calls), ("available text", "", []))

    def test_content_filter_with_oversized_terminal_delta_is_not_retryable(self) -> None:
        for field in ("content", "reasoning_content", "tool_calls"):
            delta = {field: "oversized"} if field != "tool_calls" else {
                "tool_calls": [{"index": 0, "function": {
                    "name": "write_file", "arguments": '{"path":"x.txt"}',
                }}],
            }
            with (
                self.subTest(field=field),
                mock.patch.object(openai_agent, "_MAX_COMPLETION_TEXT_BYTES", 8),
                mock.patch.object(openai_agent, "_MAX_COMPLETION_REASONING_BYTES", 8),
                mock.patch.object(openai_agent, "_MAX_TOOL_ARGUMENT_BYTES", 8),
                self.assertRaisesRegex(RuntimeError, "content_filter") as raised,
            ):
                self._stream([{"choices": [{
                    "delta": delta, "finish_reason": "content_filter",
                }]}])
            self.assertNotIsInstance(raised.exception, openai_agent._RetryableError)

    def test_multiline_sse_data_event_is_decoded_once(self) -> None:
        async def stream() -> tuple[str, str, list[dict]]:
            content = _SseContent([
                b'data: {"choices":\n'
                b'data: [{"delta":{"content":"hello"}}]}\n\n'
                b'data: [DONE]\n\n',
            ])
            response = FakeSseResponse([])
            response.content = content
            session = FakeSseSession(response)
            with mock.patch.object(
                openai_agent.aiohttp, "ClientSession", return_value=session,
            ):
                return await openai_agent._stream_once(
                    "http://x/chat/completions", {}, {}, "test",
                )

        text, reasoning, tool_calls = asyncio.run(stream())
        self.assertEqual(text, "hello")
        self.assertEqual(reasoning, "")
        self.assertEqual(tool_calls, [])

    def test_multiline_sse_event_has_an_aggregate_size_cap(self) -> None:
        async def collect() -> None:
            content = _SseContent([
                b"data: abc\n"
                b"data: def\n\n",
            ])
            with (
                mock.patch.object(openai_agent, "_MAX_SSE_EVENT_BYTES", 5),
                self.assertRaisesRegex(
                    openai_agent._SseEventTooLargeError, "event exceeded",
                ),
            ):
                _ = [event async for event in openai_agent._iter_sse_events(content)]

        asyncio.run(collect())

    def test_completion_text_has_an_aggregate_size_cap(self) -> None:
        events = [
            {"choices": [{"delta": {"content": "abcd"}}]},
            {"choices": [{"delta": {"content": "efgh"}}]},
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_COMPLETION_TEXT_BYTES", 7),
            self.assertRaisesRegex(
                openai_agent._RetryableError, "completion text exceeded",
            ),
        ):
            self._stream(events)

    def test_completion_reasoning_has_an_aggregate_size_cap(self) -> None:
        events = [
            {"choices": [{"delta": {"reasoning_content": "abcd"}}]},
            {"choices": [{"delta": {"reasoning_content": "efgh"}}]},
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_COMPLETION_REASONING_BYTES", 7),
            self.assertRaisesRegex(
                openai_agent._RetryableError, "completion reasoning exceeded",
            ),
        ):
            self._stream(events)

    def test_tool_argument_and_completion_buffer_caps_are_enforced(self) -> None:
        argument_events = [
            {
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "name": "read_file",
                                "arguments": "abcd",
                            },
                        }],
                    },
                }],
            },
            {
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {"arguments": "efgh"},
                        }],
                    },
                }],
            },
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_TOOL_ARGUMENT_BYTES", 7),
            self.assertRaisesRegex(
                openai_agent._RetryableError, "tool-call arguments exceeded",
            ),
        ):
            self._stream(argument_events)

        buffer_events = [
            {"choices": [{"delta": {"content": "abc"}}]},
            {
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": {
                                "name": "read_file",
                                "arguments": "defg",
                            },
                        }],
                    },
                }],
            },
        ]
        reasoning_buffer_events = [
            {"choices": [{"delta": {"content": "abc"}}]},
            {"choices": [{"delta": {"reasoning_content": "defg"}}]},
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_COMPLETION_TEXT_BYTES", 10),
            mock.patch.object(openai_agent, "_MAX_COMPLETION_REASONING_BYTES", 10),
            mock.patch.object(openai_agent, "_MAX_TOOL_ARGUMENT_BYTES", 10),
            mock.patch.object(openai_agent, "_MAX_COMPLETION_BUFFER_BYTES", 6),
        ):
            for source, events in (
                ("tool arguments", buffer_events),
                ("reasoning", reasoning_buffer_events),
            ):
                with (
                    self.subTest(source=source),
                    self.assertRaisesRegex(
                        openai_agent._RetryableError, "completion buffers exceeded",
                    ),
                ):
                    self._stream(events)

    def test_tool_call_identifier_fields_are_bounded(self) -> None:
        cases = (
            (
                "_MAX_TOOL_CALL_ID_CHARS",
                {
                    "id": "over",
                    "function": {"name": "read_file"},
                },
                "tool-call id exceeded",
            ),
            (
                "_MAX_TOOL_NAME_CHARS",
                {
                    "function": {"name": "over"},
                },
                "tool-call name exceeded",
            ),
        )
        for setting, tool_call, message in cases:
            with self.subTest(setting=setting), mock.patch.object(
                openai_agent, setting, 3,
            ), self.assertRaisesRegex(openai_agent._RetryableError, message):
                self._stream([{
                    "choices": [{"delta": {
                        "tool_calls": [{"index": 0, **tool_call}],
                    }}],
                }])

    def test_completion_tool_call_count_is_bounded(self) -> None:
        events = [
            {
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": attempt,
                            "function": {"name": "read_file"},
                        }],
                    },
                }],
            }
            for attempt in range(3)
        ]
        with (
            mock.patch.object(openai_agent, "_MAX_TOOL_CALLS_PER_COMPLETION", 2),
            self.assertRaisesRegex(
                openai_agent._RetryableError, "completion exceeded 2 tool calls",
            ),
        ):
            self._stream(events)

    def test_malformed_tool_call_delta_is_a_no_op(self) -> None:
        buffers: dict[int, dict[str, object]] = {}
        malformed_deltas: tuple[object, ...] = (
            None, "bad", [], {"index": True}, {"index": "0"},
        )
        for delta in malformed_deltas:
            openai_agent._merge_tool_call(buffers, delta)
        self.assertEqual(buffers, {})


class _ToolLimitBackend(openai_agent.OpenAIChatBackend):
    name = "limit-test"

    def __init__(self, *, auto_continue: bool) -> None:
        self.auto_continue = auto_continue

    def _chat_endpoint(self) -> str:
        return "http://x/chat/completions"

    def _auth_headers(self) -> dict[str, str]:
        return {}

    def _request_model(self, model: str | None) -> str:
        return model or "model"

    def _max_agent_turns(self) -> int:
        return 1

    def _auto_continue_after_tool_limit(self) -> bool:
        return self.auto_continue


class _ToolStreamingBackend(_ToolLimitBackend):
    def _tool_request_fields(self, _model: str | None) -> dict[str, object]:
        return {"tool_stream": True}


class _NoToolBackend(_ToolLimitBackend):
    def _supports_tools_for_model(self, _model: str | None) -> bool:
        return False


class _ReasoningToolBackend(_ToolLimitBackend):
    def _preserve_reasoning_content(self, _model: str | None) -> bool:
        return True

    def _preserved_reasoning_request_fields(
        self,
        _model: str | None,
        _effort_fields: dict,
    ) -> dict[str, object]:
        return {"thinking": {"type": "enabled", "clear_thinking": False}}


def make_tool_call(call_id: str, path: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": json.dumps({"path": path}),
        },
    }


async def _execute_ok(name, _args, _workspace_path, _approval, _emit):
    return f"{name} ok"


def _run_tool_fixture(stream, execute_tool, backend=None) -> EventCaptureProcess:
    openai_agent._stream_completion = stream
    openai_agent.tools.execute_tool = execute_tool
    process = EventCaptureProcess()
    if backend is None:
        backend = _ToolLimitBackend(auto_continue=False)
    asyncio.run(backend._run_agent(
        process, "/tmp", "work", None, "auto", False, 0,
    ))
    return process


class OpenAIToolLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_stream = openai_agent._stream_completion
        self._orig_execute = openai_agent.tools.execute_tool

    def tearDown(self) -> None:
        openai_agent._stream_completion = self._orig_stream
        openai_agent.tools.execute_tool = self._orig_execute

    def test_auto_continue_keeps_tools_enabled_after_limit(self) -> None:
        calls: list[dict] = []

        async def stream(*args, **kwargs):
            payload = args[1]
            calls.append(copy.deepcopy(payload))
            if len(calls) <= 2:
                return "", "", [make_tool_call(f"call-{len(calls)}", "x.txt")]
            return "done", "", []

        async def execute_tool(name, args, workspace_path, approval, emit):
            emit({"type": "tool_use", "name": name, "input": args})
            return f"{name} ok"

        process = _run_tool_fixture(stream, execute_tool, _ToolLimitBackend(auto_continue=True))

        self.assertEqual(len(calls), 3)
        self.assertTrue(all("tools" in payload for payload in calls))
        self.assertIn(
            "Segment limit reached",
            calls[1]["messages"][-1]["content"],
        )
        self.assertEqual(
            [event for event in process.events if event.get("type") == "assistant_text"],
            [{"type": "assistant_text", "text": "done"}],
        )

    def test_non_continuing_backend_still_uses_no_tools_fallback(self) -> None:
        calls: list[dict] = []

        async def stream(*args, **kwargs):
            payload = args[1]
            calls.append(copy.deepcopy(payload))
            if len(calls) == 1:
                return "", "", [make_tool_call("call-1", "x.txt")]
            return "", "", []

        process = _run_tool_fixture(stream, _execute_ok)

        self.assertEqual(len(calls), 2)
        self.assertIn("tools", calls[0])
        self.assertNotIn("tools", calls[1])
        self.assertTrue(any(
            event.get("type") == "error"
            and "exceeded 1 tool-call turns" in event.get("message", "")
            for event in process.events
        ))

    def test_segment_cap_preserves_final_report_and_marks_terminal_budget(self) -> None:
        calls = []

        async def stream(*args, **kwargs):
            payload = args[1]
            calls.append(copy.deepcopy(payload))
            if "tools" in payload:
                return "", "", [make_tool_call(f"call-{len(calls)}", f"file-{len(calls)}.txt")]
            return "Repair completed; final verification remains.", "", []

        openai_agent._stream_completion = stream
        openai_agent.tools.execute_tool = mock.AsyncMock(return_value="read evidence")
        backend = _ToolLimitBackend(auto_continue=True)
        with mock.patch.object(backend, "_max_segments", return_value=2):
            process = EventCaptureProcess()
            asyncio.run(backend._run_agent(
                process, "/tmp", "work", None, "full", False, 100,
            ))
        result = AgentResult()
        for event in process.events:
            backend.parse_event(event, result)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("tools", calls[-1])
        self.assertIn("Repair completed", result.text)
        self.assertIn("Tool budget exhausted after 2 tool rounds", result.error)

    def test_tool_request_fields_apply_only_to_tool_turns(self) -> None:
        calls: list[dict] = []

        async def stream(*args, **kwargs):
            payload = args[1]
            calls.append(copy.deepcopy(payload))
            if len(calls) == 1:
                return "", "", [make_tool_call("call-1", "x.txt")]
            return "done", "", []

        _run_tool_fixture(stream, _execute_ok, _ToolStreamingBackend(auto_continue=False))

        self.assertEqual(calls[0]["tool_stream"], True)
        self.assertNotIn("tool_stream", calls[1])

    def test_model_without_function_support_receives_a_chat_only_turn(self) -> None:
        calls: list[dict] = []

        async def stream(*args, **kwargs):
            calls.append(copy.deepcopy(args[1]))
            return "done", "", []

        openai_agent._stream_completion = stream
        process = EventCaptureProcess()
        asyncio.run(_NoToolBackend(auto_continue=False)._run_agent(
            process, "/tmp", "work", None, "auto", False, 0,
        ))

        self.assertEqual(len(calls), 1)
        self.assertNotIn("tools", calls[0])
        self.assertNotIn("tool_choice", calls[0])
        self.assertEqual(
            [event["text"] for event in process.events
             if event.get("type") == "assistant_text"],
            ["done"],
        )

    def test_preserved_reasoning_is_replayed_only_for_opt_in_backends(
        self,
    ) -> None:
        calls: list[dict] = []

        async def stream(*args, **kwargs):
            calls.append(copy.deepcopy(args[1]))
            if len(calls) == 1:
                return (
                    "Checking the file.",
                    "Need inspect the file before answering.",
                    [make_tool_call("call-1", "x.txt")],
                )
            return "Done.", "", []

        async def execute_tool(name, args, workspace_path, approval, emit):
            return f"{name} result"

        process = _run_tool_fixture(stream, execute_tool, _ReasoningToolBackend(auto_continue=False))

        self.assertEqual(calls[0]["thinking"], {
            "type": "enabled", "clear_thinking": False,
        })
        self.assertEqual(calls[1]["thinking"], {
            "type": "enabled", "clear_thinking": False,
        })
        assistant_message = calls[1]["messages"][-3]
        self.assertEqual(assistant_message, {
            "role": "assistant",
            "content": "Checking the file.",
            "reasoning_content": "Need inspect the file before answering.",
            "tool_calls": [make_tool_call("call-1", "x.txt")],
        })
        self.assertEqual(calls[1]["messages"][-2], {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "read_file",
            "content": "read_file result",
        })
        self.assertEqual(
            [event["text"] for event in process.events
             if event.get("type") == "assistant_text"],
            ["Checking the file.", "Done."],
        )

    def test_message_budget_stops_before_oversized_tool_turn(self) -> None:
        calls: list[dict] = []
        executed = False

        async def stream(*args, **kwargs):
            calls.append(copy.deepcopy(args[1]))
            return "x" * 10_000, "", [make_tool_call("call-1", "x.txt")]

        async def execute_tool(name, args, workspace_path, approval, emit):
            nonlocal executed
            executed = True
            return "unexpected"

        openai_agent._stream_completion = stream
        openai_agent.tools.execute_tool = execute_tool

        process = EventCaptureProcess()
        with (
            mock.patch.object(openai_agent, "_MAX_AGENT_MESSAGE_BYTES", 9_000),
            mock.patch.object(skills, "current_catalog", return_value=skills.SkillCatalog("/tmp", (), ())),
        ):
            asyncio.run(_ToolLimitBackend(auto_continue=False)._run_agent(
                process, "/tmp", "work", None, "auto", False, 0,
            ))

        self.assertEqual(len(calls), 1)
        self.assertFalse(executed)
        self.assertTrue(any(
            event.get("type") == "error"
            and "conversation exceeded" in event.get("message", "")
            for event in process.events
        ))


class OpenAIRepeatedToolCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self._original_stream = openai_agent._stream_completion
        self._original_execute = openai_agent.tools.execute_tool

    def tearDown(self) -> None:
        openai_agent._stream_completion = self._original_stream
        openai_agent.tools.execute_tool = self._original_execute

    def test_repeat_skipped_without_execution(self) -> None:
        payloads: list[dict] = []
        execution_count = 0

        async def stream(*args, **kwargs):
            payloads.append(copy.deepcopy(args[1]))
            if len(payloads) == 1:
                duplicate_call = make_tool_call("c-base", "x.txt")
                batch = []
                for attempt in range(4):
                    call_item = copy.deepcopy(duplicate_call)
                    call_item["id"] = f"c{attempt}"
                    batch.append(call_item)
                return "", "", batch
            return "done", "", []

        async def execute_tool(name, args, workspace_path, approval, emit):
            nonlocal execution_count
            execution_count += 1
            return f"{name} ok"

        _run_tool_fixture(stream, execute_tool)

        self.assertEqual(execution_count, 3)
        tool_messages = [
            message for message in payloads[1]["messages"] if message.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 4)
        self.assertIn("Skipped", tool_messages[3].get("content", ""))


class OpenAIToolPermissionTests(unittest.TestCase):
    def test_tool_schema_fails_closed_for_unknown_permission(self) -> None:
        self.assertIsNone(openai_agent._tools_for_approval("unexpected", False))


if __name__ == "__main__":
    unittest.main()
