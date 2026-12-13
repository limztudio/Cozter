"""Agent backend adapters (CLIs, HTTP loops, and the flexible meta-agent)."""

from .base import Backend
from .antigravity_cli import AntigravityCliBackend
from .claude_code import ClaudeCodeBackend
from .codex import CodexBackend
from .copilot import CopilotBackend
from .flexible import FlexibleBackend
from .grok import GrokBackend
from .llama import LlamaBackend
from .meta import MetaModelApiBackend
from .zai import ZaiBackend

_DIRECT: dict[str, Backend] = {
    "codex": CodexBackend(),
    "copilot": CopilotBackend(),
    "claude_code": ClaudeCodeBackend(),
    "grok": GrokBackend(),
    "antigravity_cli": AntigravityCliBackend(),
    "llama": LlamaBackend(),
    "meta": MetaModelApiBackend(),
    "zai": ZaiBackend(),
}

FLEXIBLE_BACKEND = FlexibleBackend.name

_BACKENDS: dict[str, Backend] = {
    **_DIRECT,
    FLEXIBLE_BACKEND: FlexibleBackend(),
}

# Direct backends only; flexible routes through them.
DIRECT_BACKENDS = list(_DIRECT.keys())
SUMMARY_BACKENDS = [name for name, backend in _DIRECT.items() if backend.supports_internal_calls]

# Keep flexible first so /agent gives it slot 0.
AVAILABLE_BACKENDS = [FLEXIBLE_BACKEND, *_DIRECT]

DEFAULT_BACKEND = FLEXIBLE_BACKEND
# Fallback when flexible can't fill a role (summary agent, own tiers).
DEFAULT_DIRECT_BACKEND = "codex"


def get_backend(name: str | None) -> Backend:
    """Return the Backend for *name*, falling back to the default."""
    if not name:
        return _BACKENDS[DEFAULT_BACKEND]
    backend = _BACKENDS.get(name)
    if backend is None:
        raise ValueError(
            f"Unknown backend: {name}. "
            f"Available: {', '.join(AVAILABLE_BACKENDS)}"
        )
    return backend


__all__ = [
    "AVAILABLE_BACKENDS",
    "DEFAULT_BACKEND",
    "DEFAULT_DIRECT_BACKEND",
    "DIRECT_BACKENDS",
    "SUMMARY_BACKENDS",
    "FLEXIBLE_BACKEND",
    "Backend",
    "AntigravityCliBackend",
    "ClaudeCodeBackend",
    "CodexBackend",
    "CopilotBackend",
    "FlexibleBackend",
    "GrokBackend",
    "LlamaBackend",
    "MetaModelApiBackend",
    "ZaiBackend",
    "get_backend",
]
