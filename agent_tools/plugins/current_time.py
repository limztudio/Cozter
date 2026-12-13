"""Plugin: return the current date/time, optionally in a given timezone."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from ..base import AgentTool


class CurrentTimeTool(AgentTool):
    parallel_safe = True
    name = "current_time"
    description = "Current date/time (ISO 8601)."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "timezone": {"type": "string"},
        },
    }

    async def run(self, workspace_path: str, args: dict) -> str:
        del workspace_path
        timezone_name = args.get("timezone")
        if timezone_name:
            if not isinstance(timezone_name, str):
                return f"Invalid timezone {timezone_name!r}: must be a string"
            normalized = timezone_name.strip()
            if not normalized:
                return datetime.now().isoformat()
            try:
                if normalized.upper() == "UTC":
                    return datetime.now(UTC).isoformat()
                from zoneinfo import ZoneInfo
                return datetime.now(ZoneInfo(normalized)).isoformat()
            except Exception as exc:
                return f"Invalid timezone {timezone_name!r}: {exc}"
        return datetime.now().isoformat()


if __name__ == "__main__":
    CurrentTimeTool.run_as_script()
