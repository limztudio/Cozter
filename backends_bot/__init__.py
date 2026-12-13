"""Chat-platform adapters (Telegram, Slack, Signal, CLI)."""

from .base import BotPlatform
from ..utils import normalize_string_list
from ..config import (
    DEFAULT_MAX_UPLOAD_BYTES,
    DEFAULT_MESSAGE_QUEUE_SIZE,
    DEFAULT_RECENT_WORKSPACE_LIMIT,
)


def create_platforms(config: dict) -> list[BotPlatform]:
    """Build configured BotPlatform instances from validated config."""
    telegram_bot_tokens = normalize_string_list(
        config.get("telegram_bot_tokens"), allow_scalar=True, strip=False, skip_blank=True,
    )
    slack_bot_token = config.get("slack_bot_token") or ""
    if not isinstance(slack_bot_token, str):
        slack_bot_token = ""
    signal_groups = normalize_string_list(
        config.get("signal_group_urls"), allow_scalar=True, strip=False, skip_blank=True,
    )
    signal_socket = config.get("signal_jsonrpc_socket") or ""
    if not isinstance(signal_socket, str):
        signal_socket = ""
    recent_limit = config.get(
        "recent_workspace_limit", DEFAULT_RECENT_WORKSPACE_LIMIT,
    )
    queue_size = config.get("message_queue_size", DEFAULT_MESSAGE_QUEUE_SIZE)
    max_upload_bytes = config.get(
        "max_upload_bytes", DEFAULT_MAX_UPLOAD_BYTES,
    )

    bots: list[BotPlatform] = []

    if telegram_bot_tokens:
        # Import lazily so optional platform deps stay optional.
        from .telegram import TelegramBot
        raw_ids = config.get("user_ids") or []
        if isinstance(raw_ids, (str, int)) and not isinstance(raw_ids, bool):
            raw_ids = [raw_ids]
        if not isinstance(raw_ids, list):
            raw_ids = []
        user_ids = [
            str(raw_id) for raw_id in raw_ids
            if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool)
        ]
        bots.extend(
            TelegramBot(
                token, user_ids,
                recent_limit=recent_limit,
                max_queue_size=queue_size,
                max_upload_bytes=max_upload_bytes,
            )
            for token in telegram_bot_tokens
        )

    if slack_bot_token.strip():
        from .slack import SlackBot
        channel_ids = normalize_string_list(
            config.get("slack_channel_ids"), allow_scalar=True, strip=False, skip_blank=True,
        )
        bots.append(
            SlackBot(
                slack_bot_token,
                config.get("slack_app_token") or "",
                channel_ids,
                recent_limit=recent_limit,
                max_queue_size=queue_size,
                max_upload_bytes=max_upload_bytes,
            ),
        )

    if signal_groups or signal_socket:
        from .signal import SignalBot
        bots.append(
            SignalBot(
                signal_groups,
                recent_limit=recent_limit,
                max_queue_size=queue_size,
                max_upload_bytes=max_upload_bytes,
                jsonrpc_socket=signal_socket,
                account=config.get("signal_account", ""),
                own_device_id=config.get("signal_own_device_id"),
            ),
        )

    if not bots:
        raise ValueError(
            "config has no Telegram, Slack, or Signal platform set"
            " (normally caught by config.load_config)."
        )
    return bots


__all__ = ["BotPlatform", "create_platforms"]
