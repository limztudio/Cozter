"""Backend registry entry for the flexible meta-agent (intercepted in agent.py)."""

import asyncio

from ..flexible import BACKEND_NAME, TIERS
from .base import AgentResult, Backend


class FlexibleBackend(Backend):
    name = BACKEND_NAME
    executable = "flexible"

    # No model of its own; /model picker points at tier commands.
    available_models = ()
    default_model = ""
    default_summary_model = ""
    effort_levels = ()
    supports_internal_calls = False

    def health_check(self) -> tuple[bool, str]:
        """Always ready: the tiers' own health is what actually matters."""
        return True, f"meta-agent (routes to its {'/'.join(TIERS)} agents)"

    async def launch(
        self,
        workspace_path: str,
        prompt: str,
        model: str | None,
        approval: str,
        *,
        compaction: bool = False,
        effort: int = 0,
    ) -> asyncio.subprocess.Process:
        raise RuntimeError(
            "the flexible agent is orchestrated by agent.py and never"
            " launched as a subprocess"
        )

    def parse_event(self, event: dict, result: AgentResult) -> None:
        return None

    def extract_agent_text(self, event: dict) -> str | None:
        return None
