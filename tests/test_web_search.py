from __future__ import annotations

import asyncio
import unittest
from contextlib import asynccontextmanager
from unittest import mock

from Cozter.agent_tools.builtin import web_search
from Cozter.agent_tools.builtin.web_search import WebSearchTool
from Cozter.tests.helpers import BytesContent

_HTML_BODY = """
<div class="results">
  <div class="result results_links">
    <a rel="nofollow" class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=x"
       >First <b>Result</b></a>
  </div>
  <a class="result__a" href="https://direct.example.com/b">Second Result</a>
  <a class="result__a"
     href="//duckduckgo.com/y.js?ad_domain=ads.example.com&amp;ad_provider=p"
     >Sponsored Result</a>
</div>
"""

_LITE_BODY = """
<table>
  <tr><td>1.</td><td>
    <a rel="nofollow"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Flite.example%2Fone">Lite
    One</a>
  </td></tr>
  <tr><td>2.</td><td>
    <a rel="nofollow" href="https://plain.example/two">Lite Two</a>
  </td></tr>
</table>
<a href="//lite.duckduckgo.com/lite/">Home</a>
"""


class _WebSearchResponse:
    charset = "utf-8"

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.content = BytesContent(body)


class _FakeNet:
    """Queue of fake HTTP results in order (exceptions or (status, body))."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.urls: list[str] = []

    def __call__(self, url: str, *,
                 allow_redirects: bool = True,
                 timeout: object = None):
        del timeout, allow_redirects
        self.urls.append(url)
        outcome = self.outcomes.pop(0)
        return self._enter(outcome)

    @asynccontextmanager
    async def _enter(self, outcome: object):
        if isinstance(outcome, Exception):
            raise outcome
        status, body = outcome  # type: ignore[misc]
        yield _WebSearchResponse(status, body)


def _run_search(net: _FakeNet, **args: str) -> str:
    async def execute() -> str:
        with mock.patch.object(
            web_search, "open_http_response", net,
        ), mock.patch.object(web_search, "_RETRY_DELAY_SECONDS", 0):
            return await WebSearchTool().run(".", args)

    return asyncio.run(execute())


class WebSearchToolTests(unittest.TestCase):
    def test_capped_page_with_fewer_results_discloses_incomplete_fetch(self) -> None:
        net = _FakeNet((200, _LITE_BODY.encode()), (200, _LITE_BODY.encode()))
        with mock.patch.object(web_search, "read_bounded_text", mock.AsyncMock(return_value=(_LITE_BODY, True))):
            result = _run_search(net, query="anything")
        self.assertIn("fetch capped", result)
        self.assertNotIn("showing first 5", result)

    def test_parser_skips_navigation_and_non_web_links(self) -> None:
        body = (
            '<a href="/lite/?q=other">Next</a>'
            '<a href="#top">Top</a>'
            '<a href="javascript:void(0)">Menu</a>'
            '<a href="mailto:user@example.com">Contact</a>'
            '<a href="https://valid.example/result">Result</a>'
        )
        self.assertEqual(
            web_search._parse_results(body, 5),
            ["1. Result\n   https://valid.example/result"],
        )

    def test_parser_matches_duckduckgo_hosts_at_domain_boundaries(self) -> None:
        body = (
            '<a href="https://duckduckgo.com/">Home</a>'
            '<a href="https://lite.duckduckgo.com/">Lite</a>'
            '<a href="https://duckduckgo.com./">Trailing dot</a>'
            '<a href="https://myduckduckgo.com/">External</a>'
            '<a href="//other.example/result">Relative protocol</a>'
        )
        self.assertEqual(
            web_search._parse_results(body, 5),
            [
                "1. External\n   https://myduckduckgo.com/",
                "2. Relative protocol\n   https://other.example/result",
            ],
        )

    def test_falls_back_to_lite_endpoint(self) -> None:
        net = _FakeNet(
            (200, b"<html><body></body></html>"),
            (200, b"<html><body></body></html>"),
            (200, _LITE_BODY.encode()),
            (200, _LITE_BODY.encode()),
        )
        result = _run_search(net, query="anything")
        self.assertIn("1. Lite One", result)
        self.assertIn("https://lite.example/one", result)
        self.assertIn("2. Lite Two", result)
        self.assertTrue(
            any(
                url.startswith("https://lite.duckduckgo.com")
                for url in net.urls
            ),
        )
        self.assertNotIn("Home", result)

    def test_retries_same_endpoint_before_moving_on(self) -> None:
        calls: list[str] = []

        @asynccontextmanager
        async def flaky_frontend(url: str):
            calls.append(url)
            if url.startswith("https://html.duckduckgo.com"):
                html_calls = sum("html.duckduckgo.com" in call for call in calls)
                yield _WebSearchResponse(503, b"") if html_calls == 1 else _WebSearchResponse(200, _HTML_BODY.encode())
            else:
                yield _WebSearchResponse(503, b"")

        result = _run_search(flaky_frontend, query="anything")
        self.assertIn("First Result", result)
        html_urls = [url for url in calls if "html.duckduckgo.com" in url]
        self.assertEqual(len(html_urls), 2)
        self.assertEqual(html_urls[0], html_urls[1])

    def test_healthy_frontend_finishes_without_waiting_for_stalled_sibling(self) -> None:
        async def run() -> None:
            stalled = asyncio.Event()
            closed = asyncio.Event()

            @asynccontextmanager
            async def frontend(url: str):
                if "html.duckduckgo.com" in url:
                    stalled.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        closed.set()
                else:
                    await stalled.wait()
                yield _WebSearchResponse(200, _LITE_BODY.encode())

            with mock.patch.object(web_search, "open_http_response", frontend):
                result = await asyncio.wait_for(
                    WebSearchTool().run(".", {"query": "anything"}), timeout=1,
                )
            self.assertIn("Lite One", result)
            self.assertTrue(closed.is_set(), "stalled HTTP context was not closed")

        asyncio.run(run())

    def test_all_attempts_failing_reports_each_host_once(self) -> None:
        net = _FakeNet(
            OSError("down"),
            OSError("down"),
            OSError("down"),
            OSError("down"),
        )
        result = _run_search(net, query="anything")
        self.assertTrue(result.startswith("Search failed:"))
        self.assertEqual(result.count("down"), 2)

    def test_empty_pages_with_200_report_uncertain_results(self) -> None:
        net = _FakeNet(
            (200, b"<html><body></body></html>"),
            (200, b"<html><body></body></html>"),
            (200, b""),
            (200, b""),
        )
        result = _run_search(net, query="anything")
        self.assertIn("no parseable results", result)
        self.assertIn("incomplete", result)

    def test_max_results_bounds_output(self) -> None:
        body = _HTML_BODY.replace(
            'href="https://direct.example.com/b"',
            'href="https://direct.example.com/c"',
        ) + '<a class="result__a" href="https://d.example/d">Third</a>'
        net = _FakeNet((200, body.encode()))
        result = _run_search(net, query="anything", max_results="2")
        self.assertIn("2. ", result)
        self.assertNotIn("3. ", result)
        self.assertIn("showing first 2 result(s)", result)
        self.assertIn("PARTIAL + remainder", result)
        self.assertIn("never treat this preview", result)

    def test_scan_cap_footnote_marks_preview_and_partial(self) -> None:
        anchors = "".join(
            f'<a href="//duckduckgo.com/nope{link_index}">x</a>' for link_index in range(250)
        )
        net = _FakeNet((200, anchors.encode()))
        result = _run_search(net, query="anything")
        self.assertIn("parser scan capped", result)
        self.assertIn("PARTIAL + remainder", result)

    def test_capped_empty_frontend_does_not_hide_other_frontend_results(self) -> None:
        anchors = "".join(
            f'<a href="//duckduckgo.com/nope{i}">x</a>' for i in range(250)
        ).encode()

        @asynccontextmanager
        async def frontend(url: str):
            if "html.duckduckgo.com" in url:
                yield _WebSearchResponse(200, anchors)
            else:
                await asyncio.sleep(0.05)
                yield _WebSearchResponse(200, _LITE_BODY.encode())

        result = _run_search(frontend, query="anything")
        self.assertIn("Lite One", result)


if __name__ == "__main__":
    unittest.main()
