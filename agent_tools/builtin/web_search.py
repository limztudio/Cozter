"""web_search: scrape DuckDuckGo HTML results for the model."""

from __future__ import annotations

import asyncio
import html
import urllib.parse

from ..html_scan import iter_anchor_contents

from ..base import (
    AgentTool,
    coerce_int_arg,
    html_to_text,
    object_parameters,
    open_http_response,
    read_bounded_text,
    require_nonempty_string_arg,
    summarize_arg,
)


_SEARCH_ENDPOINTS = (
    "https://html.duckduckgo.com/html/?{qs}",
    "https://lite.duckduckgo.com/lite/?{qs}",
)
# Empty 200s are common: try each twice.
_ATTEMPTS_PER_ENDPOINT = 2
_RETRY_DELAY_SECONDS = 0.5

_MAX_ANCHORS_SCANNED = 200
# Sponsored markers live on /l/; results lack them.
_ADVERTISEMENT_PARAMS = frozenset({"ad_provider", "ad_domain", "ad_tool"})
_DUCKDUCKGO_HOST_SUFFIX = "duckduckgo.com"


class WebSearchTool(AgentTool):
    name = "web_search"
    description = "Web search for current info."
    parameters = object_parameters(
        {
            "query": {"type": "string"},
            "max_results": {
                "type": "integer",
                "description": "max 10.",
            },
        },
        ["query"],
    )

    async def run(self, workspace_path: str, args: dict) -> str:
        del workspace_path
        query, error = require_nonempty_string_arg(args, "query", strip=True)
        if error:
            return error

        max_results = coerce_int_arg(
            args.get("max_results", 5),
            default=5,
            minimum=1,
            maximum=10,
        )

        encoded = urllib.parse.urlencode({"q": query})

        async def _try_endpoint(
            template: str,
        ) -> tuple[list[str], list[str], bool]:
            """Try one search endpoint up to twice and return (lines, failures, saw_page)."""
            url = template.format(qs=encoded)
            host = urllib.parse.urlsplit(url).netloc
            local_failures: list[str] = []
            saw_local_page = False
            for attempt in range(_ATTEMPTS_PER_ENDPOINT):
                try:
                    async with open_http_response(url) as response:
                        if response.status != 200:
                            local_failures.append(
                                f"{host}: HTTP {response.status}",
                            )
                        else:
                            body, search_capped = await read_bounded_text(
                                response,
                            )
                            saw_local_page = True
                            results = await asyncio.to_thread(_parse_results, body, max_results)
                            if results and not (
                                len(results) == 1 and results[0].startswith("(…parser")
                            ):
                                if search_capped:
                                    results.append("(fetch capped at 5 MB — results may be incomplete)")
                                return results, local_failures, True
                            detail = results[0] if results else "no results parsed"
                            local_failures.append(f"{host}: {detail}")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    local_failures.append(f"{host}: {exc}")
                if attempt + 1 < _ATTEMPTS_PER_ENDPOINT:
                    await asyncio.sleep(_RETRY_DELAY_SECONDS)
            return [], local_failures, saw_local_page

        tasks = [
            asyncio.create_task(_try_endpoint(endpoint))
            for endpoint in _SEARCH_ENDPOINTS
        ]
        failures: list[str] = []
        saw_page = False
        try:
            # A ready frontend ends the wait; close the rest.
            for completed in asyncio.as_completed(tasks):
                results, endpoint_failures, page = await completed
                failures.extend(endpoint_failures)
                saw_page = saw_page or page
                if results:
                    if sum(line[:1].isdigit() for line in results) >= max_results:
                        results.append(
                            "(showing first"
                            f" {max_results} result(s); raise"
                            " max_results up to 10 for more;"
                            " never treat this preview as full"
                            " coverage; say PARTIAL + remainder"
                            " when coverage is unclear)"
                        )
                    return "\n".join(results)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if saw_page:
            return (
                "Search returned no parseable results; results may be incomplete: "
                + "; ".join(dict.fromkeys(failures))
            )
        return "Search failed: " + "; ".join(dict.fromkeys(failures))

    def summarize(self, args: dict) -> str:
        return summarize_arg("web_search", args, "query")


def _parse_results(body: str, max_results: int) -> list[str]:
    """Extract numbered result lines from DuckDuckGo html or lite markup."""
    results: list[str] = []
    seen: set[str] = set()
    scan_capped = False
    for index, (href, contents) in enumerate(iter_anchor_contents(body)):
        if index >= _MAX_ANCHORS_SCANNED:
            scan_capped = True
            break
        raw_href = html.unescape(href)
        if _should_filter_result_url(raw_href):
            continue
        title = html_to_text(contents)
        if not title:
            continue
        url = _unwrap_duckduckgo_url(raw_href)
        if not url or url in seen:
            continue
        seen.add(url)
        results.append(f"{len(results) + 1}. {title}\n   {url}")
        if len(results) >= max_results:
            break
    if scan_capped and len(results) < max_results:
        results.append(
            "(…parser scan capped at 200 anchors — further page links"
            " omitted; narrow the query; never treat this preview as full"
            " coverage; say PARTIAL + remainder when coverage is unclear)"
        )
    return results


def _should_filter_result_url(raw_href: str) -> bool:
    """Filter sponsored, internal, and invalid result URLs."""
    try:
        parsed = urllib.parse.urlsplit(raw_href)
        query = urllib.parse.parse_qs(parsed.query)
    except ValueError:
        return True
    if _ADVERTISEMENT_PARAMS.intersection(query):
        return True
    if parsed.scheme == "" and parsed.netloc == "" and parsed.path == "":
        return True
    uddg = query.get("uddg")
    target = uddg[0] if uddg else ""
    if not isinstance(target, str) or not target:
        target = raw_href
    try:
        target_url = urllib.parse.urlsplit(target)
        target_host = (target_url.hostname or "").lower().rstrip(".")
    except ValueError:
        return True
    if not target_host or target_url.scheme not in ("", "http", "https"):
        return True
    return (
        target_host == _DUCKDUCKGO_HOST_SUFFIX
        or target_host.endswith("." + _DUCKDUCKGO_HOST_SUFFIX)
    )


def _unwrap_duckduckgo_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    query_params = urllib.parse.parse_qs(parsed.query)
    unwrapped = query_params.get("uddg")
    if unwrapped:
        first = unwrapped[0]
        url = first if isinstance(first, str) and first else url
    return "https:" + url if url.startswith("//") else url
