import asyncio
import contextlib
import io
import json
import os
import stat
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

from Cozter import agent, colony, config, router, schedules, session, workspace
from Cozter import titling
from Cozter.agent_tools.builtin import web_search as web_search_module
from Cozter.backends_agent.base import ChatEvent
from Cozter.backends_bot.base import BotPlatform, ensure_upload_dir
from Cozter.tests.helpers import OfflineBot, persist_queue_entry, temporary_config


class QueueRestoreBot(OfflineBot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.drained_users: list[str] = []

    @property
    def platform_id(self) -> str:
        return "test:queue"

    async def _drain_message_queue(self, user_id: str) -> None:
        self.drained_users.append(user_id)


class QueueDrainBot(OfflineBot):
    def __init__(self) -> None:
        super().__init__(["u1"], max_queue_size=5)
        self.ran: list[tuple[str, str]] = []

    @property
    def platform_id(self) -> str:
        return "test:queue"

    async def _run_turn(
        self, user_id: str, chat_id: str, text: str,
        *, session_id: str | None = None,
        queue_entry_id: str | None = None,
    ) -> None:
        self.ran.append(("chat", text))

    async def _run_ephemeral_turn(
        self, user_id: str, chat_id: str, text: str,
        *, queue_entry_id: str | None = None,
    ) -> None:
        self.ran.append(("scheduled", text))


class WorkspaceStateFallbackTests(unittest.TestCase):
    def test_invalid_workspace_settings_fall_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "settings.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "backend": "missing",
                    "summary_backend": "flexible",
                    "permission": "bad",
                    "codex_model": 123,
                    "codex_summary_model": "",
                }, file_handle)

            self.assertEqual(workspace.get_backend_name(temp_dir), "flexible")
            self.assertEqual(workspace.get_summary_backend_name(temp_dir), "codex")
            self.assertEqual(workspace.get_permission(temp_dir), "auto")

            backend, model, summary_model, permission, summary_backend = (
                workspace.get_run_config(temp_dir)
            )
            self.assertEqual(backend, "flexible")
            self.assertEqual(model, "")
            self.assertEqual(summary_model, "gpt-6-luna")
            self.assertEqual(permission, "auto")
            self.assertEqual(summary_backend, "codex")

    def test_invalid_model_falls_back_to_backend_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "settings.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "backend": "codex",
                    "codex_model": 123,
                    "codex_summary_model": "",
                }, file_handle)

            self.assertEqual(workspace.get_model(temp_dir), "gpt-6.1-sol")
            self.assertEqual(workspace.get_summary_model(temp_dir), "gpt-6-luna")

    def test_workspace_index_ignores_non_object_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "workspaces.json")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump([], file_handle)

            old_path = workspace.WORKSPACE_STATE_PATH
            workspace.WORKSPACE_STATE_PATH = path
            try:
                with self.assertLogs(workspace.logger, level="WARNING"):
                    self.assertIsNone(workspace.get_current("u1", "bot"))
                    self.assertEqual(workspace.get_recent("u1"), [])
            finally:
                workspace.WORKSPACE_STATE_PATH = old_path

    def test_workspace_selection_canonicalizes_path_and_recents(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "workspaces.json")
            workspace_dir = os.path.join(temp_dir, "workspace")
            os.mkdir(workspace_dir)
            old_path = workspace.WORKSPACE_STATE_PATH
            old_cwd = os.getcwd()
            workspace.WORKSPACE_STATE_PATH = path
            try:
                os.chdir(temp_dir)
                workspace.select_workspace("u1", "workspace", "bot")
                workspace.select_workspace("u1", "workspace/.", "bot")
                canonical = workspace.canonicalize_workspace_path(workspace_dir)
                self.assertEqual(workspace.get_current("u1", "bot"), canonical)
                self.assertEqual(workspace.get_recent("u1"), [canonical])
            finally:
                os.chdir(old_cwd)
                workspace.WORKSPACE_STATE_PATH = old_path

    def test_iter_current_workspaces_ignores_malformed_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "workspaces.json")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({
                    "u1": "not-object",
                    "u2": {"current": "not-object"},
                    "u3": {"current": {"bot": "/tmp/ws"}},
                    "u4": {"current": {"bot": ""}},
                }, file_handle)

            old_path = workspace.WORKSPACE_STATE_PATH
            workspace.WORKSPACE_STATE_PATH = path
            try:
                self.assertEqual(
                    workspace.iter_current_workspaces("bot"),
                    [("u3", workspace.canonicalize_workspace_path("/tmp/ws"))],
                )
            finally:
                workspace.WORKSPACE_STATE_PATH = old_path

    def test_set_permission_rejects_unknown_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, self.assertRaises(
            ValueError,
        ):
            workspace.set_permission(temp_dir, "maybe")

    def test_max_permission_parsing(self) -> None:
        with temporary_config({"max_permission": "auto"}) as path:
            self.assertEqual(config.get_max_permission(), "auto")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({"max_permission": " deny "}, file_handle)
            self.assertEqual(config.get_max_permission(), "deny")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({"max_permission": "nonsense"}, file_handle)
            self.assertEqual(config.get_max_permission(), "deny")

    def test_null_permission_ceiling_fails_closed_but_missing_uses_default(self) -> None:
        with temporary_config({"max_permission": None}):
            self.assertEqual(config.get_max_permission(), "deny")
            with tempfile.TemporaryDirectory() as workspace_path:
                self.assertEqual(workspace.get_permission(workspace_path), "deny")
        with temporary_config({}):
            self.assertEqual(config.get_max_permission(), "auto")

    def test_failed_workspace_selection_does_not_mutate_cached_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.object(
            workspace, "WORKSPACE_STATE_PATH", os.path.join(temp_dir, "state.json"),
        ):
            first = os.path.join(temp_dir, "first")
            canonical_first = workspace.canonicalize_workspace_path(first)
            workspace.select_workspace("user", first, "bot")
            with (
                mock.patch.object(
                    workspace, "save_json_object", side_effect=OSError("disk full"),
                ),
                self.assertRaises(OSError),
            ):
                workspace.select_workspace("user", os.path.join(temp_dir, "second"), "bot")
            self.assertEqual(workspace.get_current("user", "bot"), canonical_first)
            self.assertEqual(workspace.get_recent("user"), [canonical_first])

    def test_workspace_cache_is_scoped_to_its_state_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = [os.path.join(temp_dir, name) for name in ("first.json", "second.json")]
            for path, user_id in zip(paths, ("first", "second")):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump({user_id: {"current": {"bot": temp_dir}}}, handle)
            with mock.patch.object(workspace, "stat_mtime_size", return_value=(1, 1)):
                for path, user_id in zip(paths, ("first", "second")):
                    with mock.patch.object(workspace, "WORKSPACE_STATE_PATH", path):
                        self.assertEqual(
                            workspace.iter_current_workspaces("bot"),
                            [(user_id, workspace.canonicalize_workspace_path(temp_dir))],
                        )
    def test_invalid_max_permission_blocks_daemon_start(self) -> None:
        with (
            temporary_config({
            "telegram_bot_tokens": ["token"],
            "user_ids": [1],
            "max_permission": "nonsense",
        }), contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as exited,
        ):
            config.load_config()
        self.assertEqual(exited.exception.code, 1)

    def test_non_utf8_config_blocks_daemon_start_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "config.json")
            with open(path, "wb") as file_handle:
                file_handle.write(b"\xff")
            old_path = config.CONFIG_PATH
            config.CONFIG_PATH = path
            try:
                with (
                    contextlib.redirect_stdout(io.StringIO()) as output,
                    self.assertRaises(SystemExit) as exited,
                ):
                    config.load_config()
            finally:
                config.CONFIG_PATH = old_path

        self.assertEqual(exited.exception.code, 1)
        self.assertIn("corrupted or unreadable", output.getvalue())

    def test_workspace_state_paths_reject_symlink_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path, \
                tempfile.TemporaryDirectory() as outside:
            try:
                os.symlink(
                    outside, os.path.join(workspace_path, ".cozter"),
                    target_is_directory=True,
                )
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")

            with self.assertRaisesRegex(ValueError, "escapes the workspace"):
                workspace.ensure_cozter_dir(workspace_path)
            with self.assertRaisesRegex(ValueError, "escapes the workspace"):
                workspace.set_permission(workspace_path, "deny")
            self.assertEqual(os.listdir(outside), [])

    def test_workspace_state_paths_reject_nested_symlink_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path, \
                tempfile.TemporaryDirectory() as outside:
            state_dir = os.path.join(workspace_path, ".cozter")
            os.makedirs(state_dir)
            try:
                os.symlink(
                    outside, os.path.join(state_dir, "sessions"),
                    target_is_directory=True,
                )
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")

            with self.assertRaisesRegex(ValueError, "escapes the workspace"):
                session.create_session(workspace_path)
            self.assertEqual(os.listdir(outside), [])

    def test_workspace_state_paths_reject_component_traversal(self) -> None:
        """A state path must stay below .cozter, not merely the workspace."""
        with tempfile.TemporaryDirectory() as workspace_path:
            for component in (".", "..", "../settings.json", "a/b", "a\\b"):
                with self.subTest(component=component), self.assertRaisesRegex(
                    ValueError, "invalid workspace",
                ):
                    workspace.workspace_state_path(workspace_path, component)

    def test_workspace_upload_path_rejects_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path, \
                tempfile.TemporaryDirectory() as outside:
            state_dir = os.path.join(workspace_path, ".cozter")
            os.makedirs(state_dir)
            try:
                os.symlink(
                    outside, os.path.join(state_dir, "uploads"),
                    target_is_directory=True,
                )
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")

            with self.assertRaisesRegex(ValueError, "escapes the workspace"):
                ensure_upload_dir(workspace_path)
            self.assertEqual(os.listdir(outside), [])

    @unittest.skipIf(os.name == "nt", "POSIX mode bits are not Windows ACLs")
    def test_new_config_is_created_owner_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = os.path.join(temp_dir, "config")
            path = os.path.join(config_dir, "config.json")
            old_path = config.CONFIG_PATH
            config.CONFIG_PATH = path
            try:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as exited,
                ):
                    config.load_config()
                self.assertEqual(exited.exception.code, 0)
                self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
                self.assertEqual(
                    stat.S_IMODE(os.stat(config_dir).st_mode), 0o700,
                )
            finally:
                config.CONFIG_PATH = old_path

    @unittest.skipIf(os.name == "nt", "POSIX mode bits are not Windows ACLs")
    def test_existing_config_permissions_are_tightened(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dir = os.path.join(temp_dir, "config")
            path = os.path.join(config_dir, "config.json")
            os.makedirs(config_dir, mode=0o755)
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({
                    "telegram_bot_tokens": ["token"],
                    "user_ids": [1],
                }, file_handle)
            os.chmod(config_dir, 0o755)
            os.chmod(path, 0o644)
            old_path = config.CONFIG_PATH
            config.CONFIG_PATH = path
            try:
                config.load_config()
                self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
                self.assertEqual(
                    stat.S_IMODE(os.stat(config_dir).st_mode), 0o700,
                )
            finally:
                config.CONFIG_PATH = old_path

    def test_permission_ceiling_clamps_and_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            def _auto_ceiling() -> str:
                return "auto"

            original_get_max_permission = config.get_max_permission
            config.get_max_permission = _auto_ceiling
            try:
                with self.assertRaises(ValueError):
                    workspace.set_permission(temp_dir, "full")
                workspace.set_permission(temp_dir, "auto")
                self.assertEqual(workspace.get_permission(temp_dir), "auto")
                with open(
                    os.path.join(temp_dir, ".cozter", "settings.json"),
                    "w",
                    encoding="utf-8",
                ) as file_handle:
                    json.dump({"permission": "full"}, file_handle)
                self.assertEqual(workspace.get_permission(temp_dir), "auto")
            finally:
                config.get_max_permission = original_get_max_permission

    def test_interaction_style_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertEqual(
                workspace.get_interaction_style(temp_dir), "collaborative",
            )
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "settings.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"style": "chatty"}, file_handle)
            self.assertEqual(
                workspace.get_interaction_style(temp_dir), "collaborative",
            )

    def test_set_interaction_style_round_trips_and_rejects_unknown(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace.set_interaction_style(temp_dir, "autonomous")
            self.assertEqual(
                workspace.get_interaction_style(temp_dir), "autonomous",
            )
            with self.assertRaises(ValueError):
                workspace.set_interaction_style(temp_dir, "verbose")

    def test_extra_models_parsing_tolerates_malformed(self) -> None:
        with temporary_config({
            "extra_models": {
                "codex": ["private-codex-model", "", 123],
                "copilot": "not-a-list",
            },
        }):
            self.assertEqual(
                config.get_extra_models("codex"),
                ["private-codex-model"],
            )
            self.assertEqual(config.get_extra_models("copilot"), [])
            self.assertEqual(config.get_extra_models("missing"), [])

    def test_extra_models_missing_or_non_object_returns_empty(self) -> None:
        old = config.CONFIG_PATH
        config.CONFIG_PATH = "/nonexistent/config.json"
        try:
            self.assertEqual(config.get_extra_models("codex"), [])
        finally:
            config.CONFIG_PATH = old
        with temporary_config({"extra_models": ["oops"]}):
            self.assertEqual(config.get_extra_models("codex"), [])

    def test_model_context_windows_validate_and_prefer_exact_model(self) -> None:
        with temporary_config({
            "model_context_windows": {
                "llama": {
                    "qwen3-coder": 32_768,
                    "*": 16_384,
                    "invalid-bool": True,
                    "invalid-zero": 0,
                },
            },
        }):
            self.assertEqual(
                config.get_model_context_window("llama", "qwen3-coder"),
                32_768,
            )
            self.assertEqual(
                config.get_model_context_window("llama", "other-model"),
                16_384,
            )
            self.assertEqual(
                config.get_model_context_window("llama", "invalid-bool"),
                16_384,
            )
            self.assertEqual(
                config.get_model_context_window("llama", "invalid-zero"),
                16_384,
            )
            self.assertIsNone(
                config.get_model_context_window("unknown", "model"),
            )

    def test_history_budget_falls_back_and_enforces_floor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertEqual(
                workspace.get_history_budget(temp_dir),
                workspace.DEFAULT_HISTORY_BUDGET,
            )
            with self.assertRaises(ValueError) as raised:
                workspace.set_history_budget(
                    temp_dir, workspace.MIN_HISTORY_BUDGET - 1,
                )
            self.assertEqual(
                str(raised.exception),
                f"history_budget must be >= {workspace.MIN_HISTORY_BUDGET}",
            )
            workspace.set_history_budget(temp_dir, 8_000)
            self.assertEqual(workspace.get_history_budget(temp_dir), 8_000)
            with open(
                os.path.join(temp_dir, ".cozter", "settings.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"history_budget": "lots"}, file_handle)
            self.assertEqual(
                workspace.get_history_budget(temp_dir),
                workspace.DEFAULT_HISTORY_BUDGET,
            )

    def test_interval_setters_enforce_positive_floors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cases = [
                (
                    workspace.set_colony_interval,
                    workspace.get_colony_interval,
                    workspace.DEFAULT_COLONY_INTERVAL,
                    "colony_interval",
                ),
                (
                    workspace.set_compact_interval,
                    workspace.get_compact_interval,
                    workspace.DEFAULT_COMPACT_INTERVAL,
                    "compact_interval",
                ),
            ]
            for setter, getter, default, key in cases:
                with self.subTest(key=key):
                    self.assertEqual(getter(temp_dir), default)
                    with self.assertRaises(ValueError) as raised:
                        setter(temp_dir, 0)
                    self.assertEqual(
                        str(raised.exception), f"{key} must be >= 1",
                    )
                    setter(temp_dir, 7)
                    self.assertEqual(getter(temp_dir), 7)

    def test_positive_int_settings_coerce_numeric_strings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cases = [
                (
                    workspace.get_colony_interval,
                    workspace.DEFAULT_COLONY_INTERVAL,
                    "colony_interval",
                ),
                (
                    workspace.get_compact_interval,
                    workspace.DEFAULT_COMPACT_INTERVAL,
                    "compact_interval",
                ),
                (
                    workspace.get_history_budget,
                    workspace.DEFAULT_HISTORY_BUDGET,
                    "history_budget",
                ),
            ]
            for getter, default, key in cases:
                with self.subTest(key=key):
                    os.makedirs(os.path.join(temp_dir, ".cozter"), exist_ok=True)
                    with open(
                        os.path.join(temp_dir, ".cozter", "settings.json"),
                        "w",
                        encoding="utf-8",
                    ) as file_handle:
                        json.dump({key: "7"}, file_handle)
                    self.assertEqual(getter(temp_dir), 7)
                    with open(
                        os.path.join(temp_dir, ".cozter", "settings.json"),
                        "w",
                        encoding="utf-8",
                    ) as file_handle:
                        json.dump({key: "lots"}, file_handle)
                    self.assertEqual(getter(temp_dir), default)

    def test_caches_survive_same_size_rewrites_in_one_mtime_tick(self) -> None:
        """Same-size rewrites must not serve stale config/settings caches.

        Coarse filesystems can stamp identical mtime+size on two different
        contents; the content digest must still notice the change.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"), exist_ok=True)
            settings_path = os.path.join(temp_dir, ".cozter", "settings.json")
            with open(settings_path, "w", encoding="utf-8") as file_handle:
                json.dump({"history_budget": 8_000}, file_handle)
            self.assertEqual(workspace.get_history_budget(temp_dir), 8_000)
            with open(settings_path, "w", encoding="utf-8") as file_handle:
                json.dump({"history_budget": 9_000}, file_handle)
            # Simulate a coarse filesystem: same size, same mtime tick.
            stamp = os.stat(settings_path)
            cached = workspace._SETTINGS_CACHE.get(settings_path)
            self.assertIsNotNone(cached)
            assert cached is not None
            os.utime(settings_path, ns=(cached[0] or 0, cached[0] or 0))
            self.assertEqual(
                os.stat(settings_path).st_size, stamp.st_size,
            )
            self.assertEqual(workspace.get_history_budget(temp_dir), 9_000)

            with temporary_config({"max_permission": "auto"}) as config_path:
                self.assertEqual(config.get_max_permission(), "auto")
                with open(config_path, "w", encoding="utf-8") as file_handle:
                    json.dump({"max_permission": "full"}, file_handle)
                # Simulate a coarse filesystem: same size, same mtime tick.
                assert config._config_cache_mtime_ns is not None
                os.utime(
                    config_path,
                    ns=(
                        config._config_cache_mtime_ns,
                        config._config_cache_mtime_ns,
                    ),
                )
                self.assertEqual(config.get_max_permission(), "full")

    def test_available_models_appends_extras_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            workspace.set_backend_name(temp_dir, "codex")

            def _fake_extras(name: str) -> list[str]:
                if name == "codex":
                    return ["private-codex-model", "base-model"]
                return []

            with (
                mock.patch.object(
                    workspace.backends_agent,
                    "get_backend",
                    return_value=SimpleNamespace(
                        available_models=("base-model",),
                    ),
                ),
                mock.patch.object(config, "get_extra_models", _fake_extras),
            ):
                models = workspace.get_available_models(temp_dir)

            self.assertEqual(models[0], "base-model")
            self.assertIn("private-codex-model", models)
            self.assertEqual(models.count("base-model"), 1)

    def test_authoritative_catalog_does_not_append_unverified_extras(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            workspace.set_backend_name(temp_dir, "copilot")

            with (
                mock.patch.object(
                    workspace.backends_agent,
                    "get_backend",
                    return_value=SimpleNamespace(
                        available_models=("auto", "company-allowed"),
                        allow_unverified_extra_models=False,
                    ),
                ),
                mock.patch.object(
                    config,
                    "get_extra_models",
                    return_value=["company-allowed", "blocked-model"],
                ),
            ):
                self.assertEqual(
                    workspace.get_available_models(temp_dir),
                    ["auto", "company-allowed"],
                )

    def test_available_models_uses_workspace_scoped_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            workspace.set_backend_name(temp_dir, "copilot")
            catalog = mock.Mock(return_value=("auto", "project-allowed"))
            backend = SimpleNamespace(
                available_models=("auto",),
                available_models_for_workspace=catalog,
                allow_unverified_extra_models=False,
            )

            with mock.patch.object(
                workspace.backends_agent, "get_backend", return_value=backend,
            ):
                self.assertEqual(
                    workspace.get_available_models(temp_dir),
                    ["auto", "project-allowed"],
                )

            catalog.assert_called_once_with(temp_dir)

    def test_configured_model_uses_workspace_scoped_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            workspace.set_backend_name(temp_dir, "copilot")
            workspace.set_model(temp_dir, "blocked-model")
            resolver = mock.Mock(return_value="auto")
            backend = SimpleNamespace(
                default_model="auto",
                default_summary_model="auto",
                tier_models={},
                resolve_configured_model=mock.Mock(return_value="blocked-model"),
                resolve_configured_model_for_workspace=resolver,
            )

            with mock.patch.object(
                workspace.backends_agent, "get_backend", return_value=backend,
            ):
                self.assertEqual(workspace.get_model(temp_dir), "auto")

            resolver.assert_called_once_with("blocked-model", temp_dir)


class ColonyStateFallbackTests(unittest.TestCase):
    def test_colony_state_normalizes_missing_or_invalid_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "colony.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"items": "not-list", "compact_count": True}, file_handle)

            self.assertEqual(colony.get_items(temp_dir), [])
            self.assertEqual(colony.get_compact_count(temp_dir), 0)
            self.assertEqual(colony.bump_compact_count(temp_dir), 1)

    def test_colony_load_caps_like_set_items_newest_wins(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "colony.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "items": [f"i{item_index}" for item_index in range(150)],
                    "compact_count": 0,
                }, file_handle)
            items = colony.get_items(temp_dir)
            self.assertEqual(len(items), colony.COLONY_CAP)
            self.assertEqual(items[0], "i50")
            self.assertEqual(items[-1], "i149")


class ConfigFallbackTests(unittest.TestCase):
    def test_boolean_config_values_do_not_count_as_positive_ints(self) -> None:
        with temporary_config({"llama_max_agent_turns": True}):
            self.assertEqual(config.get_llama_max_agent_turns(), 60)

    def test_zai_base_url_requires_https(self) -> None:
        with temporary_config({
            "zai_base_url": "http://insecure.example/api/paas/v4",
        }):
            self.assertEqual(
                config.get_zai_base_url(),
                "https://api.z.ai/api/paas/v4",
            )

    def test_non_object_config_exits_with_clear_error(self) -> None:
        with temporary_config([]):
            output = io.StringIO()
            with (
                self.assertRaises(SystemExit) as raised,
                contextlib.redirect_stdout(output),
            ):
                config.load_config()

            self.assertEqual(raised.exception.code, 1)
            self.assertIn("must contain a JSON object", output.getvalue())

    def test_runtime_getters_reject_non_object_config(self) -> None:
        with temporary_config([]), self.assertRaisesRegex(
            ValueError, "JSON object",
        ):
            config.get_llama_max_agent_turns()

    def test_load_config_normalizes_directly_consumed_positive_ints(
        self,
    ) -> None:
        with temporary_config({
            "telegram_bot_tokens": ["token"],
            "user_ids": [123],
            "update_check_interval": "fast",
            "recent_workspace_limit": True,
            "message_queue_size": 0,
        }):
            loaded = config.load_config()

        self.assertEqual(
            loaded["update_check_interval"],
            config.DEFAULT_UPDATE_CHECK_INTERVAL,
        )
        self.assertEqual(
            loaded["recent_workspace_limit"],
            config.DEFAULT_RECENT_WORKSPACE_LIMIT,
        )
        self.assertEqual(
            loaded["message_queue_size"],
            config.DEFAULT_MESSAGE_QUEUE_SIZE,
        )


class RuntimeHardeningConfigTests(unittest.TestCase):
    """Defaults, overrides, and malformed-value fallback for the
    update-idle/dump-traceback config getters added by the
    runtime-hardening work."""

    def test_dump_traceback_interval_allows_zero_but_rejects_negative(self) -> None:
        with temporary_config({"dump_traceback_interval": 30}):
            self.assertEqual(config.get_dump_traceback_interval(), 30)

        with temporary_config({"dump_traceback_interval": 0}):
            self.assertEqual(config.get_dump_traceback_interval(), 0)

        with temporary_config({"dump_traceback_interval": -5}):
            self.assertEqual(config.get_dump_traceback_interval(), 0)

    def test_positive_getters_reject_zero_and_non_ints(self) -> None:
        for key, getter, default in [
            ("update_idle_timeout", config.get_update_idle_timeout, 1200),
        ]:
            for bad in (0, -1, True, "forever", None):
                with temporary_config({key: bad}):
                    self.assertEqual(getter(), default, f"{key}={bad!r}")


class ScheduleParserTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep scheduler tick writes out of real user config.
        config_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.object(workspace, "CONFIG_DIR", config_dir))

    def test_parse_days_handles_case_and_spaces(self) -> None:
        self.assertEqual(
            schedules.parse_days(" Mon, WED, 5 "),
            ["mon", "wed", 5],
        )

    def test_schedule_parsers_ignore_malformed_values(self) -> None:
        self.assertEqual(schedules.parse_days(["mon"]), [])
        self.assertEqual(schedules.parse_days("9" * 5_000), [])
        self.assertIsNone(schedules.parse_time("9" * 5_000 + ":00"))
        self.assertIsNone(schedules.parse_time(930))
        self.assertIsNone(schedules.parse_iso(930))

    def test_parse_iso_normalizes_offset_timestamps_for_scheduler(self) -> None:
        parsed = schedules.parse_iso("2026-01-05T10:00:00+00:00")

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertIsNone(parsed.tzinfo)

    def test_parse_iso_ignores_offset_values_that_overflow_local_time(self) -> None:
        # Timezone-dependent: force the exceptional branch explicitly.
        parsed = SimpleNamespace(
            tzinfo=object(),
            utcoffset=lambda: 0,
            astimezone=mock.Mock(side_effect=OverflowError),
        )
        fake_datetime = SimpleNamespace(fromisoformat=lambda _value: parsed)
        with mock.patch.object(schedules, "datetime", fake_datetime):
            self.assertIsNone(schedules.parse_iso("2026-01-05T10:00:00+00:00"))

    def test_most_recent_slot_ignores_malformed_schedule_fields(self) -> None:
        now = datetime(2026, 1, 5, 10, 0)

        self.assertIsNone(
            schedules.most_recent_slot(
                {"days": "mon", "time": "09:00"}, now,
            ),
        )
        self.assertIsNone(
            schedules.most_recent_slot(
                {"days": ["mon"], "time": 900}, now,
            ),
        )
        self.assertEqual(
            schedules.most_recent_slot(
                {"days": ["mon", 7], "time": "09:00"}, now,
            ),
            datetime(2026, 1, 5, 9, 0),
        )

    def test_schedule_store_ignores_malformed_user_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            path = os.path.join(temp_dir, ".cozter", "schedules.json")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({
                    "u1": "not-list",
                    "u2": [{"id": "ok"}, "not-object"],
                    "u3": {"id": "not-list"},
                }, file_handle)

            self.assertEqual(schedules.list_schedules(temp_dir, "u1"), [])
            self.assertEqual(schedules.list_schedules(temp_dir, "u2"), [{"id": "ok"}])

            schedules.add_schedule(temp_dir, "u1", {"id": "new"})
            self.assertEqual(schedules.list_schedules(temp_dir, "u1"), [{"id": "new"}])

    def test_schedule_mutations_skip_non_dict_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            path = os.path.join(temp_dir, ".cozter", "schedules.json")
            with open(path, "w", encoding="utf-8") as file_handle:
                json.dump({"u1": ["not-object", {"id": "a"}]}, file_handle)

            claimed = schedules.update_schedule_fired(
                temp_dir, "u1", "a", "2026-01-01T00:00:00",
            )
            self.assertEqual(claimed, {
                "id": "a", "last_fired": "2026-01-01T00:00:00",
            })
            self.assertIsNone(schedules.update_schedule_fired(
                temp_dir, "u1", "missing", "2026-01-01T00:00:00",
            ))
            self.assertEqual(
                schedules.list_schedules(temp_dir, "u1"),
                [{"id": "a", "last_fired": "2026-01-01T00:00:00"}],
            )
            self.assertTrue(schedules.remove_schedule(temp_dir, "u1", "a"))
            self.assertEqual(schedules.list_schedules(temp_dir, "u1"), [])

    def test_scheduler_skips_schedule_without_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace_path = os.path.join(temp_dir, "ws")
            os.makedirs(os.path.join(workspace_path, ".cozter"))
            with open(
                os.path.join(workspace_path, ".cozter", "schedules.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "u1": [{
                        "days": list(schedules.DAY_ABBREV),
                        "time": "00:00",
                        "command": "run",
                        "created": "2000-01-01T00:00:00",
                        "chat_id": "u1",
                        "user_id": "u1",
                "platform_id": "test:queue",
                    }],
                }, file_handle)

            old_path = workspace.WORKSPACE_STATE_PATH
            workspace.WORKSPACE_STATE_PATH = os.path.join(
                temp_dir, "workspaces.json",
            )
            try:
                workspace.select_workspace("u1", workspace_path, "test:queue")
                bot = QueueRestoreBot(["u1"])
                asyncio.run(bot._scheduler_tick())
                self.assertEqual(bot.drained_users, [])
            finally:
                workspace.WORKSPACE_STATE_PATH = old_path

    def test_scheduler_sorts_malformed_created_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace_path = os.path.join(temp_dir, "ws")
            os.makedirs(os.path.join(workspace_path, ".cozter"))
            with open(
                os.path.join(workspace_path, ".cozter", "schedules.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "u1": [
                        {
                            "id": "numeric-created",
                            "days": list(schedules.DAY_ABBREV),
                            "time": "00:00",
                            "created": 0,
                            "chat_id": "u1",
                            "user_id": "u1",
                            "platform_id": "test:queue",
                        },
                        {
                            "id": "string-created",
                            "days": list(schedules.DAY_ABBREV),
                            "time": "00:00",
                            "created": "2000-01-01T00:00:00",
                            "chat_id": "u1",
                            "user_id": "u1",
                            "platform_id": "test:queue",
                        },
                    ],
                }, file_handle)

            old_path = workspace.WORKSPACE_STATE_PATH
            workspace.WORKSPACE_STATE_PATH = os.path.join(
                temp_dir, "workspaces.json",
            )
            try:
                workspace.select_workspace("u1", workspace_path, "test:queue")
                bot = QueueRestoreBot(["u1"])
                with mock.patch.object(
                    bot, "_admit_schedule", new=mock.AsyncMock(return_value=None),
                ) as fire:
                    asyncio.run(bot._scheduler_tick())
                self.assertEqual(fire.await_count, 2)
                self.assertEqual(
                    [call.args[1]["id"] for call in fire.await_args_list],
                    ["numeric-created", "string-created"],
                )
            finally:
                workspace.WORKSPACE_STATE_PATH = old_path

    def test_scheduler_skips_schedule_cancelled_after_snapshot(self) -> None:
        """A stale due snapshot must not run a schedule that no longer exists."""
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace_path = os.path.join(temp_dir, "ws")
            os.makedirs(os.path.join(workspace_path, ".cozter"))
            schedule = {
                "id": "cancelled",
                "days": list(schedules.DAY_ABBREV),
                "time": "00:00",
                "command": "must-not-run",
                "created": "2000-01-01T00:00:00",
                "chat_id": "u1",
                "user_id": "u1",
                "platform_id": "test:queue",
            }
            schedules.add_schedule(workspace_path, "u1", schedule)

            old_path = workspace.WORKSPACE_STATE_PATH
            workspace.WORKSPACE_STATE_PATH = os.path.join(
                temp_dir, "workspaces.json",
            )
            try:
                workspace.select_workspace("u1", workspace_path, "test:queue")
                bot = QueueRestoreBot(["u1"])
                original_read = bot._platform_schedules
                reads = 0

                def cancel_before_recheck(*args, **kwargs):
                    nonlocal reads
                    reads += 1
                    if reads == 2:
                        schedules.remove_schedule(workspace_path, "u1", "cancelled")
                    return original_read(*args, **kwargs)

                with (
                    mock.patch.object(
                        bot, "_platform_schedules", side_effect=cancel_before_recheck,
                    ),
                    mock.patch.object(
                        bot, "_admit_schedule", new=mock.AsyncMock(),
                    ) as fire,
                ):
                    asyncio.run(bot._scheduler_tick())
                fire.assert_not_awaited()
                self.assertEqual(reads, 2)
                self.assertEqual(schedules.list_schedules(workspace_path, "u1"), [])
            finally:
                workspace.WORKSPACE_STATE_PATH = old_path


class SessionStateFallbackTests(unittest.TestCase):
    def test_non_utf8_session_is_ignored_during_load_and_listing(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path:
            good = session.create_session(workspace_path)
            with open(session._session_path(workspace_path, "damaged"), "wb") as handle:
                handle.write(b"\xff")
            with self.assertLogs(session.logger, level="WARNING"):
                self.assertIsNone(session.load_session(workspace_path, "damaged"))
            self.assertEqual([entry["id"] for entry in session.list_sessions(workspace_path)], [good["id"]])

    def test_session_file_symlink_cannot_expose_external_state(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_path, tempfile.TemporaryDirectory() as outside:
            os.makedirs(os.path.join(workspace_path, ".cozter", "sessions"))
            external = os.path.join(outside, "secret.json")
            original = {"id": "escape", "messages": [{"role": "user", "content": "secret"}]}
            with open(external, "w", encoding="utf-8") as handle:
                json.dump(original, handle)
            link = os.path.join(workspace_path, ".cozter", "sessions", "escape.json")
            try:
                os.symlink(external, link)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"file symlinks unavailable: {exc}")
            with self.assertLogs(session.logger, level="WARNING"):
                self.assertIsNone(session.load_session(workspace_path, "escape"))
                self.assertEqual(session.list_sessions(workspace_path), [])
                self.assertFalse(session.delete_session(workspace_path, "escape"))
            with self.assertRaises(ValueError):
                session.save_session(workspace_path, "escape", {"id": "escape"})
            with open(external, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), original)
            self.assertFalse(session._is_safe_session_id("session:stream"))

    def test_session_loader_normalizes_malformed_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sessions_dir = os.path.join(temp_dir, ".cozter", "sessions")
            os.makedirs(sessions_dir)
            with open(
                os.path.join(sessions_dir, "abc123.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({
                    "id": "abc123",
                    "name": 7,
                    "created": 8,
                    "messages": [
                        {"role": 4, "content": 123},
                        "not-object",
                    ],
                    "summary": ["bad"],
                    "long_term": ["keep", 5, ""],
                    "compacted_count": True,
                }, file_handle)

            loaded = session.load_session(temp_dir, "abc123")
            self.assertIsNotNone(loaded)
            if loaded is None:
                self.fail("session should load after normalization")
            self.assertEqual(loaded["name"], "abc123")
            self.assertEqual(loaded["created"], "")
            self.assertEqual(loaded["messages"], [
                {"role": "?", "content": "123"},
            ])
            self.assertIsNone(loaded["summary"])
            self.assertEqual(loaded["long_term"], ["keep"])
            self.assertEqual(loaded["compacted_count"], 0)
            self.assertEqual(session.list_sessions(temp_dir), [{
                "id": "abc123",
                "name": "abc123",
                "created": "",
                "message_count": 1,
            }])

    def test_session_listing_ignores_missing_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sessions_dir = os.path.join(temp_dir, ".cozter", "sessions")
            os.makedirs(sessions_dir)
            with open(
                os.path.join(sessions_dir, "missing-id.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"messages": []}, file_handle)

            with self.assertLogs(session.logger, level="WARNING"):
                self.assertEqual(session.list_sessions(temp_dir), [])

    def test_session_state_rejects_unsafe_and_mismatched_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sessions_dir = os.path.join(temp_dir, ".cozter", "sessions")
            os.makedirs(sessions_dir)
            with open(
                os.path.join(temp_dir, "outside.json"), "w", encoding="utf-8",
            ) as file_handle:
                json.dump({"id": "outside", "messages": []}, file_handle)
            with open(
                os.path.join(sessions_dir, "mismatch.json"), "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"id": "another", "messages": []}, file_handle)

            # A corrupted pointer must not traverse out of sessions/.
            session.set_last_session(temp_dir, "user", "safe-id")
            session.set_last_session(temp_dir, "user", "../../outside")
            session.set_last_session(temp_dir, "user", "   ")
            self.assertEqual(session.get_last_session(temp_dir, "user"), "safe-id")
            self.assertIsNone(session.load_session(temp_dir, "../../outside"))
            self.assertFalse(session._is_safe_session_id("   "))
            self.assertFalse(session._is_safe_session_id(""))

            # Listing must preserve the file-name/id invariant.
            self.assertEqual(session.list_sessions(temp_dir), [])

    def test_session_helpers_tolerate_bad_runtime_shapes(self) -> None:
        self.assertEqual(
            session.total_message_count({
                "compacted_count": "bad",
                "messages": "bad",
            }),
            0,
        )
        self.assertEqual(
            session.format_message_line({"role": 4, "content": 123}),
            "?: 123",
        )

    def test_set_summary_clamps_negative_keep_recent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data = session.create_session(temp_dir)
            session.append_messages(
                temp_dir, data["id"],
                [{"role": "user", "content": str(index)} for index in range(5)],
            )
            session.set_summary(temp_dir, data["id"], "s", keep_recent=-3, summarized_count=5)
            loaded = session.load_session(temp_dir, data["id"])
            assert loaded is not None
            self.assertEqual(loaded["messages"], [])
            self.assertEqual(loaded["compacted_count"], 5)


class QueueStateFallbackTests(unittest.TestCase):
    def test_queue_entry_selection_and_promotion_preserve_order(self) -> None:
        message_queue = asyncio.Queue()
        first = ("first", "chat", "first-id", False)
        scheduled = ("scheduled", "chat", "scheduled-id", True)
        last = ("last", "chat", "last-id", False)
        for entry in (first, scheduled, last):
            message_queue.put_nowait(entry)

        self.assertEqual(
            BotPlatform._pop_next_queue_entry(message_queue, ephemeral_only=True),
            scheduled,
        )
        BotPlatform._promote_queue_entry(message_queue, "last-id")
        self.assertEqual(message_queue.get_nowait(), last)
        self.assertEqual(message_queue.get_nowait(), first)

    def test_queue_predicates_skip_malformed_entries(self) -> None:
        message_queue = asyncio.Queue()
        message_queue.put_nowait(("normal", "chat", "normal-id", False))
        message_queue.put_nowait(("short",))
        message_queue.put_nowait(("sched", "chat", "sched-id", True))
        # Well-formed entries resolve; malformed shapes neither match nor crash.
        self.assertTrue(BotPlatform._has_pending_normal_entries(message_queue))
        self.assertEqual(
            BotPlatform._pop_next_queue_entry(message_queue, ephemeral_only=True),
            ("sched", "chat", "sched-id", True),
        )
        self.assertEqual(message_queue.qsize(), 2)
        BotPlatform._promote_queue_entry(message_queue, "normal-id")
        self.assertEqual(
            message_queue.get_nowait(), ("normal", "chat", "normal-id", False),
        )

    def test_platform_state_paths_share_safe_platform_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            old_config_dir = workspace.CONFIG_DIR
            workspace.CONFIG_DIR = temp_dir
            try:
                bot = QueueRestoreBot(["u1"])
                self.assertEqual(
                    os.path.basename(bot._queue_file_path()),
                    "queue_test_queue.sqlite3",
                )
                self.assertEqual(
                    os.path.basename(bot._detached_tasks_file_path()),
                    "detached_tasks_test_queue.json",
                )
            finally:
                workspace.CONFIG_DIR = old_config_dir

    def test_queue_entries_filters_malformed_values(self) -> None:
        self.assertEqual(BotPlatform._queue_entries("not-list"), [])
        self.assertEqual(
            BotPlatform._queue_entries([{"id": "ok"}, "not-object"]),
            [{"id": "ok"}],
        )

    def test_restore_queues_keeps_entries_over_default_capacity(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueRestoreBot(["u1"], max_queue_size=1)
                    existing_queue = bot._ensure_message_queue("u1")
                    existing_queue.put_nowait((
                        "already queued", "chat", "existing-id", False,
                    ))
                    bot._write_queue_file({
                            "u1": [
                                {
                                    "id": "first-id",
                                    "text": "first",
                                    "chat_id": "chat",
                                },
                                {
                                    "id": "second-id",
                                    "text": "second",
                                    "chat_id": "chat",
                                    "ephemeral": True,
                                },
                            ],
                        })

                    await bot.restore_queues()
                    await asyncio.sleep(0)

                    queue = bot._message_queues["u1"]
                    self.assertEqual(queue.qsize(), 3)
                    self.assertEqual(
                        queue.get_nowait(),
                        ("already queued", "chat", "existing-id", False),
                    )
                    self.assertEqual(
                        queue.get_nowait(),
                        ("first", "chat", "first-id", False),
                    )
                    self.assertEqual(
                        queue.get_nowait(),
                        ("second", "chat", "second-id", True),
                    )
                    self.assertEqual(bot.drained_users, ["u1"])
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_restore_queues_requires_boolean_ephemeral_flag(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueRestoreBot(["u1"])
                    bot._write_queue_file({
                            "u1": [{
                                "id": "entry-id",
                                "text": "ordinary message",
                                "chat_id": "chat",
                                "ephemeral": "false",
                            }],
                        })

                    await bot.restore_queues()
                    await asyncio.sleep(0)

                    self.assertEqual(
                        bot._message_queues["u1"].get_nowait(),
                        ("ordinary message", "chat", "entry-id", False),
                    )
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_awaiting_answer_does_not_block_scheduled_entries(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueDrainBot()
                    message_queue = bot._ensure_message_queue("u1")
                    message_queue.put_nowait((
                        "chat waits", "chat", "chat-id", False,
                    ))
                    message_queue.put_nowait((
                        "scheduled runs", "chat", "sched-id", True,
                    ))
                    message_queue.put_nowait((
                        "chat still waits", "chat", "chat-2-id", False,
                    ))
                    bot._awaiting_answer.add("u1")

                    await bot._drain_message_queue("u1")

                    self.assertEqual(
                        bot.ran, [("scheduled", "scheduled runs")],
                    )
                    self.assertIn("u1", bot._awaiting_answer)
                    self.assertEqual(message_queue.qsize(), 2)
                    self.assertEqual(
                        message_queue.get_nowait(),
                        ("chat waits", "chat", "chat-id", False),
                    )
                    self.assertEqual(
                        message_queue.get_nowait(),
                        ("chat still waits", "chat", "chat-2-id", False),
                    )
                    self.assertFalse(bot._ensure_task_lock("u1").locked())
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_answer_while_lock_held_resumes_paused_queue(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueDrainBot()
                    message_queue = bot._ensure_message_queue("u1")
                    old_id = await persist_queue_entry(bot,
                        "u1", "old queued", "chat",
                    )
                    message_queue.put_nowait(("old queued", "chat", old_id, False))
                    lock = bot._ensure_task_lock("u1")
                    await lock.acquire()
                    bot._awaiting_answer.add("u1")
                    context = bot.make_context("u1", "chat", text="answer")

                    await bot._dispatch_ai(context, "answer")
                    await asyncio.sleep(0)

                    self.assertNotIn("u1", bot._awaiting_answer)
                    self.assertEqual(message_queue.qsize(), 2)
                    first = message_queue.get_nowait()
                    second = message_queue.get_nowait()
                    self.assertEqual(first[0], "answer")
                    self.assertEqual(second[0], "old queued")
                    message_queue.put_nowait(first)
                    message_queue.put_nowait(second)

                    lock.release()
                    await bot._drain_message_queue("u1")

                    self.assertEqual(
                        bot.ran,
                        [("chat", "answer"), ("chat", "old queued")],
                    )
                    self.assertFalse(bot._ensure_task_lock("u1").locked())
                finally:
                    if bot._ensure_task_lock("u1").locked():
                        bot._ensure_task_lock("u1").release()
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_answer_during_update_restart_resumes_paused_queue(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueDrainBot()
                    message_queue = bot._ensure_message_queue("u1")
                    old_id = await persist_queue_entry(bot,
                        "u1", "old queued", "chat",
                    )
                    message_queue.put_nowait(("old queued", "chat", old_id, False))
                    bot._awaiting_answer.add("u1")
                    bot._update_restart_pending = True
                    context = bot.make_context("u1", "chat", text="answer")

                    await bot._dispatch_ai(context, "answer")

                    self.assertNotIn("u1", bot._awaiting_answer)
                    self.assertEqual(message_queue.qsize(), 2)
                    first = message_queue.get_nowait()
                    second = message_queue.get_nowait()
                    self.assertEqual(first[0], "answer")
                    self.assertEqual(second[0], "old queued")
                    persisted = bot._read_queue_file()["u1"]
                    self.assertEqual(
                        [entry["text"] for entry in persisted],
                        ["answer", "old queued"],
                    )
                    message_queue.put_nowait(first)
                    message_queue.put_nowait(second)

                    bot._update_restart_pending = False
                    await bot._drain_message_queue("u1")

                    self.assertEqual(
                        bot.ran,
                        [("chat", "answer"), ("chat", "old queued")],
                    )
                    self.assertFalse(bot._ensure_task_lock("u1").locked())
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_direct_dispatch_queues_when_update_starts_during_persist(
        self,
    ) -> None:
        """A prompt persisted before an update must not begin a new turn."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                dispatch_task: asyncio.Task | None = None
                queue_file_lock_held = False
                try:
                    bot = QueueDrainBot()
                    entered_persist = asyncio.Event()
                    original_persist = bot._admit_queue_entry

                    async def persist_after_signal(*args, **kwargs):
                        entered_persist.set()
                        return await original_persist(*args, **kwargs)

                    await bot._queue_file_lock.acquire()
                    queue_file_lock_held = True
                    with mock.patch.object(
                        bot,
                        "_admit_queue_entry",
                        side_effect=persist_after_signal,
                    ):
                        dispatch_task = asyncio.create_task(
                            bot._dispatch_ai(
                                bot.make_context("u1", "chat", text="race"),
                                "race",
                            ),
                        )
                        await asyncio.wait_for(entered_persist.wait(), timeout=1)
                        self.assertFalse(dispatch_task.done())

                        bot._update_restart_pending = True
                        bot._queue_file_lock.release()
                        queue_file_lock_held = False
                        await dispatch_task

                    self.assertEqual(bot.ran, [])
                    queued = bot._message_queues["u1"].get_nowait()
                    self.assertEqual(queued[:2], ("race", "chat"))
                    self.assertFalse(queued[3])
                    persisted = bot._read_queue_file()["u1"]
                    self.assertEqual([entry["text"] for entry in persisted], ["race"])
                    self.assertEqual(persisted[0]["id"], queued[2])
                finally:
                    if queue_file_lock_held:
                        bot._queue_file_lock.release()
                    if dispatch_task is not None and not dispatch_task.done():
                        dispatch_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await dispatch_task
                    workspace.CONFIG_DIR = old_config_dir

        asyncio.run(run())

    def test_stop_discards_direct_dispatch_waiting_for_turn_lock(self) -> None:
        """A second pre-stop direct dispatch must not run after the first."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                first_task: asyncio.Task | None = None
                second_task: asyncio.Task | None = None
                queue_file_lock_held = False
                try:
                    bot = _GatedDrainBot()
                    original_persist = bot._admit_queue_entry
                    first_entered_persist = asyncio.Event()

                    async def persist_after_signal(*args, **kwargs):
                        first_entered_persist.set()
                        return await original_persist(*args, **kwargs)

                    # Both pass the lock check; the first then holds the barrier.
                    await bot._queue_file_lock.acquire()
                    queue_file_lock_held = True
                    with mock.patch.object(
                        bot,
                        "_admit_queue_entry",
                        side_effect=persist_after_signal,
                    ):
                        first_task = asyncio.create_task(
                            bot._dispatch_ai(bot.make_context("u1", "chat", text="first"), "first"),
                        )
                        await asyncio.wait_for(
                            first_entered_persist.wait(), timeout=1,
                        )
                        second_task = asyncio.create_task(
                            bot._dispatch_ai(bot.make_context("u1", "chat", text="second"), "second"),
                        )
                        await asyncio.sleep(0)
                        bot._queue_file_lock.release()
                        queue_file_lock_held = False

                        await asyncio.wait_for(bot.entered.wait(), timeout=2)
                        self.assertEqual(bot.ran, ["first"])

                        await bot.cmd_stop(bot.make_context("u1", "chat"))
                        await first_task
                        await asyncio.wait_for(second_task, timeout=2)
                        self.assertTrue(second_task.done())
                        self.assertEqual(bot.ran, ["first"])
                        self.assertEqual(bot._read_queue_file(), {})
                finally:
                    if queue_file_lock_held:
                        bot._queue_file_lock.release()
                    await _finish_queue_test(
                        bot, old_config_dir, first_task, second_task,
                    )

        asyncio.run(run())

    def test_stop_clears_queued_dispatch_holding_admission_barrier(self) -> None:
        """A pre-stop queued write is cleared after its admission commits."""
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                first_task: asyncio.Task | None = None
                second_task: asyncio.Task | None = None
                try:
                    bot = _GatedDrainBot()
                    first_task = asyncio.create_task(
                        bot._dispatch_ai(bot.make_context("u1", "chat", text="first"), "first"),
                    )
                    await asyncio.wait_for(bot.entered.wait(), timeout=2)
                    self.assertEqual(bot.ran, ["first"])

                    original_persist = bot._admit_queue_entry
                    second_entered_persist = asyncio.Event()
                    release_second_persist = asyncio.Event()

                    async def pause_second_persist(*args, **kwargs):
                        if args[1] == "second":
                            second_entered_persist.set()
                            await release_second_persist.wait()
                        return await original_persist(*args, **kwargs)

                    with mock.patch.object(
                        bot,
                        "_admit_queue_entry",
                        side_effect=pause_second_persist,
                    ):
                        second_task = asyncio.create_task(
                            bot._dispatch_ai(
                                bot.make_context("u1", "chat", text="second"), "second",
                            ),
                        )
                        await asyncio.wait_for(
                            second_entered_persist.wait(), timeout=1,
                        )

                        # /stop yields to the barrier before exit.
                        stop_task = asyncio.create_task(
                            bot.cmd_stop(bot.make_context("u1", "chat")),
                        )
                        await first_task
                        self.assertFalse(stop_task.done())
                        release_second_persist.set()
                        await stop_task
                        await second_task

                    self.assertEqual(bot.ran, ["first"])
                    self.assertTrue(bot._message_queues["u1"].empty())
                    self.assertEqual(bot._read_queue_file(), {})
                finally:
                    await _finish_queue_test(
                        bot, old_config_dir, first_task, second_task,
                    )

        asyncio.run(run())

    def test_stop_clears_paused_queue_without_running_turn(self) -> None:
        async def run(pause: str) -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = QueueDrainBot()
                    message_queue = bot._ensure_message_queue("u1")
                    entry_id = await persist_queue_entry(bot,
                        "u1", "queued work", "chat",
                    )
                    message_queue.put_nowait(("queued work", "chat", entry_id, False))
                    if pause == "await":
                        bot._awaiting_answer.add("u1")
                    else:
                        bot._update_restart_pending = True

                    await bot.cmd_stop(bot.make_context("u1", "chat"))

                    self.assertNotIn("u1", bot._awaiting_answer)
                    self.assertTrue(message_queue.empty())
                    self.assertNotIn("u1", bot._read_queue_file())
                    await asyncio.sleep(0)
                    self.assertEqual(bot.ran, [])
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        for pause in ("await", "update restart"):
            with self.subTest(pause=pause):
                asyncio.run(run(pause))


class _GatedDrainBot(OfflineBot):
    """Bot whose _run_turn blocks on a gate, simulating a mid-reply turn.

    When ``await_on_finish`` is set, a finished turn arms the ``[[await]]``
    pause via the real ``_send_result`` path, exactly as a collaborative
    reply ending in the marker would.
    """

    def __init__(self) -> None:
        super().__init__(["u1"], max_queue_size=5)
        self.ran: list[str] = []
        self.gate: asyncio.Event = asyncio.Event()
        self.entered = asyncio.Event()
        self.second_entered = asyncio.Event()
        self.await_on_finish: bool = False

    @property
    def platform_id(self) -> str:
        return "test:queue"

    async def _run_turn(
        self, user_id: str, chat_id: str, text: str,
        *, session_id: str | None = None,
        queue_entry_id: str | None = None,
    ) -> None:
        self.ran.append(text)
        self.entered.set()
        if len(self.ran) == 2:
            self.second_entered.set()
        await self.gate.wait()
        if self.await_on_finish and session_id is None:
            result = agent.AgentResult()
            result.events.append(
                ChatEvent(kind="text", content="Which path?\n\n[[await]]"),
            )
            result.text = "Which path?\n\n[[await]]"
            await self._send_result(
                chat_id, workspace.get_current(user_id, self.platform_id) or "",
                result, user_id=user_id,
            )


async def _finish_queue_test(bot, old_config_dir, *tasks) -> None:
    bot.gate.set()
    for task in tasks:
        if task is not None and not task.done():
            task.cancel()
    await asyncio.gather(
        *(task for task in tasks if task is not None), return_exceptions=True,
    )
    workspace.CONFIG_DIR = old_config_dir


class MessageDrainedAfterTurnTests(unittest.TestCase):
    """Regression: a message queued during a turn must pop afterwards.

    Previously a turn that ended in ``[[await]]`` armed the answer pause
    even when a message was already queued, stranding it forever: the
    queue would never pop once the agent finished replying.
    """

    def _run(self, coroutine):
        return asyncio.run(coroutine)

    async def _assert_queued_turn_drains(self, bot: _GatedDrainBot) -> None:
        first_turn_task = asyncio.create_task(
            bot._dispatch_ai(bot.make_context("u1", "chat", text="first"), "first"),
        )
        await asyncio.wait_for(bot.entered.wait(), timeout=2)
        await bot._dispatch_ai(bot.make_context("u1", "chat", text="second"), "second")
        self.assertEqual(bot.ran, ["first"])
        bot.gate.set()
        await first_turn_task
        await asyncio.wait_for(bot.second_entered.wait(), timeout=2)
        drain = bot._running_tasks.get("u1")
        if drain is not None:
            await asyncio.wait_for(drain, timeout=2)
        self.assertEqual(bot.ran, ["first", "second"])

    def test_second_message_drains_after_plain_turn(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = _GatedDrainBot()
                    await self._assert_queued_turn_drains(bot)
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        self._run(run())

    def test_second_message_drains_after_await_turn(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                old_config_dir = workspace.CONFIG_DIR
                workspace.CONFIG_DIR = temp_dir
                try:
                    bot = _GatedDrainBot()
                    bot.await_on_finish = True
                    # Sent before the question; must not park behind the later pause.
                    await self._assert_queued_turn_drains(bot)
                finally:
                    workspace.CONFIG_DIR = old_config_dir

        self._run(run())


class RuntimeInputValidationTests(unittest.TestCase):
    def test_queue_predicates_require_strict_bool_flags(self) -> None:
        message_queue = asyncio.Queue()
        message_queue.put_nowait(("t", "c", "id-1", 1))
        message_queue.put_nowait(("t", "c", "id-2", 0))
        self.assertFalse(BotPlatform._has_pending_normal_entries(message_queue))
        self.assertIsNone(
            BotPlatform._pop_next_queue_entry(message_queue, ephemeral_only=True),
        )
        self.assertEqual(message_queue.qsize(), 2)

    def test_router_session_block_rejects_junk_id(self) -> None:
        self.assertEqual(router._build_session_block({"id": 123}), "")

    def test_colony_bump_never_goes_negative(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".cozter"))
            with open(
                os.path.join(temp_dir, ".cozter", "colony.json"),
                "w",
                encoding="utf-8",
            ) as file_handle:
                json.dump({"items": [], "compact_count": -5}, file_handle)
            self.assertEqual(colony.bump_compact_count(temp_dir), 1)

    def test_duckduckgo_empty_redirect_is_retained_and_internal_url_is_filtered(self) -> None:
        self.assertEqual(
            web_search_module._ddg_unwrap_url("https://example.com/?uddg="),
            "https://example.com/?uddg=",
        )
        self.assertEqual(
            web_search_module._should_filter_result_url("https://html.duckduckgo.com/html/?q=x"),
            True,
        )

    def test_titling_guard_skips_non_list_messages(self) -> None:
        async def run() -> None:
            with tempfile.TemporaryDirectory() as temp_dir:
                data = session.create_session(temp_dir)
                data["messages"] = "not-a-list"  # type: ignore[assignment]
                session.save_session(temp_dir, data["id"], data)
                with mock.patch.object(
                    titling, "generate", return_value="Some Title",
                ) as generate_title:
                    await titling.maybe_auto_title(
                        temp_dir, data["id"], None, backend_name=None,
                    )
                    generate_title.assert_not_called()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
