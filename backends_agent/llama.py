"""llama-server backend: local OpenAI-compatible chat loop (no auth)."""

from __future__ import annotations

import logging

from .. import config as config_module
from ._openai_agent import CachedOpenAIChatBackend, fetch_model_ids

logger = logging.getLogger(__name__)


class LlamaBackend(CachedOpenAIChatBackend):
    name = "llama"
    executable = "llama-server"
    default_model = "auto"
    default_summary_model = "auto"

    def _models_url(self) -> str:
        return config_module.get_llama_server_url().rstrip("/") + "/v1/models"

    def _model_catalog_key(self) -> object:
        return self._models_url()

    def _fetch_models(self) -> tuple[str, ...]:
        url = self._models_url()
        try:
            return fetch_model_ids(url, timeout=2.0) or ("auto",)
        except Exception as exc:
            logger.debug(
                "Could not query %s for models (%s); using 'auto'",
                url, exc,
            )
            return ("auto",)

    def health_check(self) -> tuple[bool, str]:
        url = self._models_url()
        try:
            ids = fetch_model_ids(url, timeout=2.0)
        except Exception as exc:
            return False, f"server unreachable at {url}: {exc}"
        if ids:
            return True, f"server up at {url} ({len(ids)} model(s))"
        return True, f"server up at {url} (no models listed)"

    def _chat_endpoint(self) -> str:
        return config_module.get_llama_server_url().rstrip("/") + "/v1/chat/completions"

    def _request_model(self, model: str | None) -> str | None:
        # Omit "auto" so the server picks the model.
        return None if not model or model == "auto" else model

    def _max_agent_turns(self) -> int:
        return config_module.get_llama_max_agent_turns()

    def _tool_repeat_limit(self) -> int:
        return config_module.get_llama_tool_repeat_limit()

    def _max_retries(self) -> int:
        return config_module.get_llama_max_retries()
