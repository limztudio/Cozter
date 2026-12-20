"""Move blocking mutations off the loop without abandoning their ownership."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from functools import partial
from typing import ParamSpec, TypeVar


_WorkerParams = ParamSpec("_WorkerParams")
_WorkerResult = TypeVar("_WorkerResult")


async def run_owned_worker(
    operation: Callable[_WorkerParams, _WorkerResult],
    *args: _WorkerParams.args,
    **kwargs: _WorkerParams.kwargs,
) -> _WorkerResult:
    """Run *operation* in a worker thread and wait for it to finish even on cancel."""
    caller = asyncio.current_task()
    if caller is not None and caller.cancelling():
        raise asyncio.CancelledError
    worker = asyncio.get_running_loop().run_in_executor(
        None, copy_context().run, partial(operation, *args, **kwargs),
    )
    try:
        await asyncio.wait((worker,))
        return worker.result()
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.wait((worker,))
            except asyncio.CancelledError:
                continue
        try:
            worker.result()
        except BaseException:
            # Ignore late worker errors so cancel still wins.
            pass
        raise


class OwnedWorkerMixin:
    async def run(self, workspace_path: str, args: dict) -> str:
        return await run_owned_worker(self._run_sync, workspace_path, args)

    def _run_sync(self, workspace_path: str, args: dict) -> str:
        raise NotImplementedError
