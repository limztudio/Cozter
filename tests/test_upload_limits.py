"""Regression coverage for bounded chat-platform attachments."""

import asyncio
import base64
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from Cozter import config, workspace
from Cozter.backends_bot.base import (
    AttachmentInfo,
    BotContext,
    _INLINE_SIZE_LIMIT,
    UploadTooLargeError,
    reserve_upload_path,
    upload_limit_message,
    write_bytes_atomically,
)
from Cozter.backends_bot.signal import SignalBot, SignalCliError
from Cozter.backends_bot.slack import SlackBot, _download_private
from Cozter.backends_bot.telegram import (
    TelegramBot,
    _download_telegram_file,
)
from Cozter.tests.helpers import temporary_config


class _OversizeDownloadStream:
    async def iter_chunked(self, _size):
        yield b"abc"
        yield b"d"


class _OversizeDownloadResponse:
    content_length = None
    content = _OversizeDownloadStream()

    def raise_for_status(self) -> None:
        return None


class _OversizeDownloadRequest:
    async def __aenter__(self):
        return _OversizeDownloadResponse()

    async def __aexit__(self, *_args):
        return None


class _OversizeDownloadSession:
    def __init__(self):
        self.request_kwargs: dict[str, object] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def get(self, _url, **kwargs):
        self.request_kwargs = kwargs
        return _OversizeDownloadRequest()


class UploadLimitConfigTests(unittest.TestCase):
    def test_loader_normalizes_an_invalid_platform_limit(self) -> None:
        with temporary_config({
            "telegram_bot_tokens": ["token"],
            "user_ids": [123],
            "max_upload_bytes": 0,
        }):
            loaded = config.load_config()

        self.assertEqual(
            loaded["max_upload_bytes"], config.DEFAULT_MAX_UPLOAD_BYTES,
        )


class UploadLimitPlatformTests(unittest.IsolatedAsyncioTestCase):
    async def _assert_cancelled_local_copy_cleans_upload(self, transfer) -> None:
        """A cancelled import must settle its writer before removing its path."""
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        real_replace = os.replace

        def blocked_replace(source, destination):
            started.set()
            try:
                if not release.wait(5):
                    raise TimeoutError("test did not release attachment writer")
                real_replace(source, destination)
            finally:
                finished.set()

        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "source.bin")
            upload_dir = os.path.join(temp_dir, "uploads")
            os.mkdir(upload_dir)
            with open(source, "wb") as file_handle:
                file_handle.write(b"attachment")
            with mock.patch(
                "Cozter.backends_bot.base.os.replace", side_effect=blocked_replace,
            ):
                task = asyncio.create_task(transfer(source, upload_dir))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    task.cancel()
                    await asyncio.sleep(0.01)
                    self.assertFalse(task.done())
                finally:
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertTrue(await asyncio.to_thread(finished.wait, 2))
            self.assertEqual(os.listdir(upload_dir), [])

    async def test_cancelled_signal_local_copy_removes_completed_writer(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"], jsonrpc_socket="/tmp/signal.sock",
        )

        async def transfer(source, upload_dir):
            await bot._materialize_attachment(
                {"path": source, "filename": "local.bin"},
                "group", upload_dir, "",
            )

        await self._assert_cancelled_local_copy_cleans_upload(transfer)

    async def test_cancelled_telegram_local_copy_removes_completed_writer(self) -> None:
        async def transfer(source, upload_dir):
            with reserve_upload_path(upload_dir, "local.bin") as destination:
                await _download_telegram_file(
                    SimpleNamespace(file_path=source), destination, 100,
                )

        await self._assert_cancelled_local_copy_cleans_upload(transfer)

    async def test_outbound_uploads_are_checked_before_platform_io(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "large.bin")
            with open(path, "wb") as file_handle:
                file_handle.write(b"four")

            bots = [
                TelegramBot("token", ["user"], max_upload_bytes=3),
                SlackBot("bot-token", "app-token", ["C1"], max_upload_bytes=3),
                SignalBot(
                    ["https://signal.group/#test"],
                    jsonrpc_socket="/tmp/signal.sock",
                    max_upload_bytes=3,
                ),
            ]
            for bot in bots:
                with self.subTest(
                    platform=type(bot).__name__,
                ), self.assertRaises(UploadTooLargeError):
                    await bot.send_file("chat", path)

    async def test_text_attachment_reads_only_inline_limit_plus_one(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"], jsonrpc_socket="/tmp/signal.sock",
        )
        bot._require_workspace = mock.AsyncMock(return_value="/workspace")
        bot._dispatch_ai = mock.AsyncMock()
        attachment = AttachmentInfo(
            local_path="/workspace/large.txt",
            filename="large.txt",
            kind="document",
        )
        context = BotContext(
            user_id="u1",
            chat_id="chat",
            text="",
            command=None,
            args="",
            attachment=attachment,
            platform=bot,
        )
        opened = mock.mock_open(
            read_data="x" * (_INLINE_SIZE_LIMIT + 1),
        )

        with mock.patch("builtins.open", opened):
            await bot._ai_file(context)

        opened.assert_called_once_with(
            attachment.local_path, encoding="utf-8", errors="replace",
        )
        opened.return_value.read.assert_called_once_with(_INLINE_SIZE_LIMIT + 1)
        prompt = bot._dispatch_ai.await_args.args[1]
        self.assertIn("over 50,000 chars", prompt)
        self.assertNotIn("[File contents", prompt)

    async def test_photo_attachment_reports_verified_dimensions(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"], jsonrpc_socket="/tmp/signal.sock",
        )
        with tempfile.TemporaryDirectory() as workspace_path:
            png = (
                base64.b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
                    "QVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                )
            )
            upload_dir = os.path.join(workspace_path, ".cozter", "uploads")
            os.makedirs(upload_dir)
            local_path = os.path.join(upload_dir, "photo.png")
            with open(local_path, "wb") as file_handle:
                file_handle.write(png)
            bot._require_workspace = mock.AsyncMock(return_value=workspace_path)
            bot._dispatch_ai = mock.AsyncMock()
            attachment = AttachmentInfo(
                local_path=local_path,
                filename="photo.png",
                kind="photo",
                caption="What is this",
            )
            context = BotContext(
                user_id="u1",
                chat_id="chat",
                text="",
                command=None,
                args="",
                attachment=attachment,
                platform=bot,
            )
            await bot._ai_file(context)
            prompt = bot._dispatch_ai.await_args.args[1]
            self.assertIn("What is this", prompt)
            self.assertIn("[Photo attachment saved to:", prompt)
            self.assertIn("1x1 PNG", prompt)

    def test_vision_parts_attach_image_bytes(self) -> None:
        from Cozter.backends_agent._openai_agent import (
            _vision_parts_for_prompt,
        )
        with tempfile.TemporaryDirectory() as workspace_path:
            png = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlE"
                "QVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
            )
            relative_path = os.path.join(".cozter", "uploads", "photo.png")
            local_path = os.path.join(workspace_path, relative_path)
            os.makedirs(os.path.dirname(local_path))
            with open(local_path, "wb") as file_handle:
                file_handle.write(png)
            prompt = f"What is this\n[Photo attachment saved to: {relative_path}]"
            parts = _vision_parts_for_prompt(prompt, workspace_path)
            assert parts is not None
            self.assertEqual(parts[0], {"type": "text", "text": prompt})
            self.assertEqual(parts[1]["type"], "image_url")
            url = parts[1]["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            self.assertEqual(
                base64.b64decode(url.split(",", 1)[1]), png,
            )

    def test_vision_parts_escape_stays_text_only(self) -> None:
        from Cozter.backends_agent._openai_agent import (
            _vision_parts_for_prompt,
        )
        with tempfile.TemporaryDirectory() as workspace_path:
            prompt = "x\n[Photo attachment saved to: ../../etc/passwd]"
            self.assertIsNone(_vision_parts_for_prompt(prompt, workspace_path))
            self.assertIsNone(_vision_parts_for_prompt("hello", workspace_path))

    async def test_telegram_rejects_metadata_before_requesting_file(self) -> None:
        bot = TelegramBot("token", ["1"], max_upload_bytes=3)
        bot.app = SimpleNamespace(bot=SimpleNamespace(id=99))
        bot.send_text = mock.AsyncMock(return_value=None)
        media = SimpleNamespace(
            file_name="large.bin",
            file_id="file-id",
            file_size=4,
            get_file=mock.AsyncMock(),
        )
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=1, full_name="Test User"),
            effective_chat=SimpleNamespace(id=10),
            message=SimpleNamespace(
                document=media,
                photo=None,
                audio=None,
                video=None,
                voice=None,
                video_note=None,
                caption="",
            ),
        )

        with tempfile.TemporaryDirectory() as workspace_path, mock.patch(
            "Cozter.backends_bot.telegram.workspace.get_current",
            return_value=workspace_path,
        ):
            await bot._on_file(update, None)

        media.get_file.assert_not_awaited()
        bot.send_text.assert_awaited_once_with(
            "10", upload_limit_message(3), rich=False,
        )

    async def test_telegram_command_caption_keeps_pause_before_media_checks(self) -> None:
        for caption in (r"\start", r"\START@Cozter", "/start"):
            with self.subTest(caption=caption):
                bot = TelegramBot("token", ["1"], max_upload_bytes=3)
                bot.app = SimpleNamespace(bot=SimpleNamespace(id=99))
                bot.send_text = mock.AsyncMock(return_value=None)
                bot._manually_paused.add("1")
                media = SimpleNamespace(
                    file_name="large.bin", file_id="file-id", file_size=4,
                    get_file=mock.AsyncMock(),
                )
                update = SimpleNamespace(
                    effective_user=SimpleNamespace(id=1, full_name="Test User"),
                    effective_chat=SimpleNamespace(id=10),
                    message=SimpleNamespace(
                        document=media, photo=None, audio=None, video=None,
                        voice=None, video_note=None, caption=caption,
                    ),
                )
                with mock.patch.object(bot, "dispatch_file") as files:
                    await bot._on_file(update, None)
                files.assert_not_awaited()
                media.get_file.assert_not_awaited()
                self.assertTrue(bot._holds_queue("1"))
                bot.send_text.assert_awaited_once_with("10", "Cozter bot is running.", rich=False)

    async def test_telegram_unknown_size_uses_bounded_downloader(
        self,
    ) -> None:
        bot = TelegramBot("token", ["1"], max_upload_bytes=3)
        bot.app = SimpleNamespace(bot=SimpleNamespace(id=99))
        bot.send_text = mock.AsyncMock(return_value=None)

        class DownloadedFile:
            file_id = "file-id"

        media = SimpleNamespace(
            file_name="large.bin",
            file_id="file-id",
            file_size=None,
            get_file=mock.AsyncMock(return_value=DownloadedFile()),
        )
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=1, full_name="Test User"),
            effective_chat=SimpleNamespace(id=10),
            message=SimpleNamespace(
                document=media,
                photo=None,
                audio=None,
                video=None,
                voice=None,
                video_note=None,
                caption="",
            ),
        )

        with tempfile.TemporaryDirectory() as workspace_path, mock.patch(
            "Cozter.backends_bot.telegram.workspace.get_current",
            return_value=workspace_path,
        ), mock.patch(
            "Cozter.backends_bot.telegram._download_telegram_file",
            new=mock.AsyncMock(side_effect=UploadTooLargeError(3)),
        ) as download:
            await bot._on_file(update, None)
            self.assertFalse(os.path.exists(
                os.path.join(workspace_path, ".cozter", "uploads", "large.bin"),
            ))

        download.assert_awaited_once()

        bot.send_text.assert_awaited_once_with(
            "10", upload_limit_message(3), rich=False,
        )

    async def test_telegram_stream_limit_removes_partial_download(self) -> None:
        telegram_file = SimpleNamespace(file_path="https://files.example/large")
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = os.path.join(temp_dir, "large.bin")
            download_session = _OversizeDownloadSession()
            with mock.patch(
                "Cozter.backends_bot.base.aiohttp.ClientSession",
                return_value=download_session,
            ), self.assertRaises(UploadTooLargeError):
                await _download_telegram_file(telegram_file, destination, 3)

            self.assertEqual(download_session.request_kwargs, {"headers": None})
            self.assertFalse(os.path.exists(destination))
            self.assertEqual(os.listdir(temp_dir), [])

    async def test_slack_metadata_rejection_skips_private_download(self) -> None:
        bot = SlackBot("bot-token", "app-token", ["C1"], max_upload_bytes=3)
        bot._bot_user_id = "B1"
        bot.send_text = mock.AsyncMock(return_value=None)

        with tempfile.TemporaryDirectory() as workspace_path, mock.patch(
            "Cozter.backends_bot.base.workspace.get_current",
            return_value=workspace_path,
        ), mock.patch(
            "Cozter.backends_bot.slack._download_private",
            new=mock.AsyncMock(),
        ) as download:
            await bot._handle_files(
                {"user": "U1", "channel": "C1"},
                [{
                    "id": "F1",
                    "name": "large.bin",
                    "size": 4,
                    "url_private_download": "https://files.example/large",
                }],
                "",
            )

        download.assert_not_awaited()
        bot.send_text.assert_awaited_once_with(
            "C1",
            f"Not downloading large.bin: {upload_limit_message(3)}",
            rich=False,
        )

    async def test_slack_stream_limit_removes_partial_download(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = os.path.join(temp_dir, "large.bin")
            download_session = _OversizeDownloadSession()
            with mock.patch(
                "Cozter.backends_bot.base.aiohttp.ClientSession",
                return_value=download_session,
            ), self.assertRaises(UploadTooLargeError):
                await _download_private(
                    "https://files.example/large",
                    "bot-token",
                    destination,
                    max_upload_bytes=3,
                )

            self.assertEqual(download_session.request_kwargs, {
                "headers": {"Authorization": "Bearer bot-token"},
            })
            self.assertFalse(os.path.exists(destination))
            self.assertEqual(os.listdir(temp_dir), [])

    async def test_signal_local_and_base64_attachments_are_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "signal-source.bin")
            upload_dir = os.path.join(temp_dir, "uploads")
            os.mkdir(upload_dir)
            with open(source, "wb") as file_handle:
                file_handle.write(b"four")

            bot = SignalBot(
                ["https://signal.group/#test"],
                jsonrpc_socket="/tmp/signal.sock",
                max_upload_bytes=3,
            )
            with self.assertRaises(UploadTooLargeError):
                await bot._materialize_attachment(
                    {"path": source, "filename": "local.bin"},
                    "group",
                    upload_dir,
                    "",
                )
            self.assertFalse(os.path.exists(os.path.join(upload_dir, "local.bin")))

            bot._rpc_request = mock.AsyncMock(
                return_value=base64.b64encode(b"four").decode(),
            )
            with self.assertRaises(UploadTooLargeError):
                await bot._materialize_attachment(
                    {"id": "remote", "filename": "remote.bin"},
                    "group",
                    upload_dir,
                    "",
                )
            self.assertFalse(os.path.exists(os.path.join(upload_dir, "remote.bin")))

    async def test_signal_attachment_storage_writes_complete_files(self) -> None:
        """Both shared atomic writers preserve valid Signal attachments."""
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "signal-source.bin")
            upload_dir = os.path.join(temp_dir, "uploads")
            os.mkdir(upload_dir)
            with open(source, "wb") as file_handle:
                file_handle.write(b"abc")

            bot = SignalBot(
                ["https://signal.group/#test"],
                jsonrpc_socket="/tmp/signal.sock",
                max_upload_bytes=3,
            )
            local = await bot._materialize_attachment(
                {"path": source, "filename": "local.bin"},
                "group",
                upload_dir,
                "",
            )
            assert local is not None
            with open(local.local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"abc")

            bot._rpc_request = mock.AsyncMock(
                return_value=base64.b64encode(b"xyz").decode(),
            )
            remote = await bot._materialize_attachment(
                {"id": "remote", "filename": "remote.bin"},
                "group",
                upload_dir,
                "",
            )
            assert remote is not None
            with open(remote.local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"xyz")

    async def test_upload_path_reservation_keeps_same_names_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as upload_dir:
            with (
                reserve_upload_path(upload_dir, "report.txt") as first,
                reserve_upload_path(upload_dir, "report.txt") as second,
            ):
                write_bytes_atomically(first, b"first")
                write_bytes_atomically(second, b"second")

            self.assertEqual(os.path.basename(first), "report.txt")
            self.assertEqual(os.path.basename(second), "report (2).txt")
            with open(first, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"first")
            with open(second, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"second")

    async def test_upload_path_reservation_is_removed_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as upload_dir:
            with (
                self.assertRaisesRegex(RuntimeError, "download failed"),
                reserve_upload_path(upload_dir, "report.txt"),
            ):
                raise RuntimeError("download failed")

            self.assertEqual(os.listdir(upload_dir), [])

    async def test_slack_same_name_attachments_keep_original_names(self) -> None:
        bot = SlackBot("bot-token", "app-token", ["C1"])
        bot._bot_user_id = "B1"
        attachments = []

        async def fake_download(
            url: str,
            _token: str,
            local_path: str,
            *,
            max_upload_bytes: int,
        ) -> None:
            self.assertGreater(max_upload_bytes, 0)
            write_bytes_atomically(local_path, url.encode())

        bot.dispatch_file = mock.AsyncMock(
            side_effect=lambda context: attachments.append(context.attachment),
        )
        files = [
            {
                "id": "F1",
                "name": "report.txt",
                "url_private_download": "https://files.example/first",
            },
            {
                "id": "F2",
                "name": "report.txt",
                "url_private_download": "https://files.example/second",
            },
        ]

        with tempfile.TemporaryDirectory() as workspace_path, mock.patch(
            "Cozter.backends_bot.base.workspace.get_current",
            return_value=workspace_path,
        ), mock.patch(
            "Cozter.backends_bot.slack._download_private",
            side_effect=fake_download,
        ):
            await bot._handle_files(
                {"user": "U1", "channel": "C1"}, files, "",
            )
            with open(attachments[0].local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"https://files.example/first")
            with open(attachments[1].local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"https://files.example/second")

        self.assertEqual([attachment.filename for attachment in attachments], [
            "report.txt", "report.txt",
        ])
        self.assertNotEqual(
            attachments[0].local_path, attachments[1].local_path,
        )

    async def test_telegram_same_name_attachments_keep_original_names(
        self,
    ) -> None:
        bot = TelegramBot("token", ["1"])
        bot.app = SimpleNamespace(bot=SimpleNamespace(id=99))
        attachments = []

        def update_for(file_id: str):
            media = SimpleNamespace(
                file_name="report.txt",
                file_id=file_id,
                file_size=3,
                get_file=mock.AsyncMock(
                    return_value=SimpleNamespace(file_id=file_id),
                ),
            )
            return SimpleNamespace(
                effective_user=SimpleNamespace(id=1, full_name="Test User"),
                effective_chat=SimpleNamespace(id=10),
                message=SimpleNamespace(
                    document=media,
                    photo=None,
                    audio=None,
                    video=None,
                    voice=None,
                    video_note=None,
                    caption="",
                ),
            )

        async def fake_download(
            tg_file: object, local_path: str, _max_upload_bytes: int,
        ) -> None:
            write_bytes_atomically(
                local_path,
                str(cast(Any, tg_file).file_id).encode(),
            )

        bot.dispatch_file = mock.AsyncMock(
            side_effect=lambda context: attachments.append(context.attachment),
        )
        with tempfile.TemporaryDirectory() as workspace_path, mock.patch(
            "Cozter.backends_bot.telegram.workspace.get_current",
            return_value=workspace_path,
        ), mock.patch(
            "Cozter.backends_bot.telegram._download_telegram_file",
            side_effect=fake_download,
        ):
            await bot._on_file(update_for("first"), None)
            await bot._on_file(update_for("second"), None)
            with open(attachments[0].local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"first")
            with open(attachments[1].local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"second")

        self.assertEqual([attachment.filename for attachment in attachments], [
            "report.txt", "report.txt",
        ])
        self.assertNotEqual(
            attachments[0].local_path, attachments[1].local_path,
        )

    async def test_signal_same_name_attachments_keep_original_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_one = os.path.join(temp_dir, "source-one.txt")
            source_two = os.path.join(temp_dir, "source-two.txt")
            upload_dir = os.path.join(temp_dir, "uploads")
            os.mkdir(upload_dir)
            with open(source_one, "wb") as file_handle:
                file_handle.write(b"first")
            with open(source_two, "wb") as file_handle:
                file_handle.write(b"second")

            bot = SignalBot(
                ["https://signal.group/#test"],
                jsonrpc_socket="/tmp/signal.sock",
            )
            first = await bot._materialize_attachment(
                {"path": source_one, "filename": "report.txt"},
                "group", upload_dir, "",
            )
            second = await bot._materialize_attachment(
                {"path": source_two, "filename": "report.txt"},
                "group", upload_dir, "",
            )

            assert first is not None
            assert second is not None
            self.assertEqual(first.filename, "report.txt")
            self.assertEqual(second.filename, "report.txt")
            self.assertNotEqual(first.local_path, second.local_path)
            with open(first.local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"first")
            with open(second.local_path, "rb") as file_handle:
                self.assertEqual(file_handle.read(), b"second")


class AttachmentThrottleRetryTests(unittest.IsolatedAsyncioTestCase):
    """Outbound throttles wait-and-retry instead of failing the attach."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.enterContext(mock.patch.object(workspace, "CONFIG_DIR", temporary.name))

    async def test_signal_retry_after_sleeps_then_succeeds(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"],
            jsonrpc_socket="/tmp/signal.sock",
        )
        self.addAsyncCleanup(bot._flush_outbound_journal)
        bot._group_ids = {"group"}
        bot._rpc_request = mock.AsyncMock(side_effect=[
            SignalCliError(
                "Failed to send message: RetryLaterException: "
                "Retry after 4 seconds (AttachmentInvalidException)",
            ),
            {"timestamp": "123"},
        ])
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        with mock.patch(
            "Cozter.backends_bot.signal.asyncio.sleep",
            side_effect=fake_sleep,
        ):
            await bot.send_file("group", __file__)
        self.assertEqual(bot._rpc_request.await_count, 2)
        self.assertEqual(len(sleeps), 2)
        # sleeps[0] is Retry-After; sleeps[1] is inter-send pacing.
        self.assertGreaterEqual(sleeps[0], 4.0)

    async def test_signal_non_throttle_error_fails_fast(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"],
            jsonrpc_socket="/tmp/signal.sock",
        )
        self.addAsyncCleanup(bot._flush_outbound_journal)
        bot._group_ids = {"group"}
        bot._rpc_request = mock.AsyncMock(
            side_effect=SignalCliError("socket is not ready"),
        )
        with mock.patch(
            "Cozter.backends_bot.signal.asyncio.sleep",
            new=mock.AsyncMock(),
        ) as sleep_mock, self.assertRaises(SignalCliError):
            await bot.send_file("group", __file__)
        self.assertEqual(bot._rpc_request.await_count, 1)
        sleep_mock.assert_not_awaited()

    async def test_signal_sends_are_serialized_with_pacing(self) -> None:
        bot = SignalBot(
            ["https://signal.group/#test"],
            jsonrpc_socket="/tmp/signal.sock",
        )
        self.addAsyncCleanup(bot._flush_outbound_journal)
        bot._group_ids = {"group"}
        bot._rpc_request = mock.AsyncMock(return_value={"timestamp": "1"})
        with mock.patch(
            "Cozter.backends_bot.signal.asyncio.sleep",
            new=mock.AsyncMock(),
        ) as sleep_mock:
            await bot.send_file("group", __file__)
            await bot.send_file("group", __file__)
        self.assertEqual(bot._rpc_request.await_count, 2)
        self.assertGreaterEqual(sleep_mock.await_count, 1)

    async def test_telegram_retry_after_sleeps_then_succeeds(self) -> None:
        from telegram.error import RetryAfter

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "photo.png")
            with open(path, "wb") as file_handle:
                file_handle.write(b"fake-png-bytes")
            bot = TelegramBot("token", ["user"])
            sent: list[str] = []

            async def fake_photo(*, chat_id: str, photo, filename: str):
                sent.append(filename)
                if len(sent) == 1:
                    raise RetryAfter(4)
                return SimpleNamespace(message_id=7)

            bot.app = SimpleNamespace(bot=SimpleNamespace(send_photo=fake_photo))
            sleeps: list[float] = []

            async def fake_sleep(delay: float) -> None:
                sleeps.append(delay)

            with mock.patch(
                "Cozter.backends_bot.telegram.asyncio.sleep",
                side_effect=fake_sleep,
            ):
                await bot.send_file("chat", path)
        self.assertEqual(sent, ["photo.png", "photo.png"])
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 4.0)

    async def test_slack_ratelimited_sleeps_then_succeeds(self) -> None:
        from slack_sdk.errors import SlackApiError

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "report.txt")
            with open(path, "wb") as file_handle:
                file_handle.write(b"data")
            bot = SlackBot("bot-token", "app-token", ["C1"])
            response = SimpleNamespace(
                data={"ok": True},
                headers={"Retry-After": "3"},
            )
            calls: list[str] = []

            async def fake_upload(**kwargs):
                calls.append(kwargs["filename"])
                if len(calls) == 1:
                    raise SlackApiError("ratelimited", response)
                return {"ts": "123.456"}

            bot.app = SimpleNamespace(
                client=SimpleNamespace(files_upload_v2=fake_upload),
            )
            sleeps: list[float] = []

            async def fake_sleep(delay: float) -> None:
                sleeps.append(delay)

            with mock.patch(
                "Cozter.backends_bot.slack.asyncio.sleep",
                side_effect=fake_sleep,
            ):
                await bot.send_file("C1", path)
        self.assertEqual(calls, ["report.txt", "report.txt"])
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 3.0)

    async def test_slack_non_throttle_error_fails_fast(self) -> None:
        from slack_sdk.errors import SlackApiError

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "report.txt")
            with open(path, "wb") as file_handle:
                file_handle.write(b"data")
            bot = SlackBot("bot-token", "app-token", ["C1"])
            response = SimpleNamespace(
                data={"error": "channel_not_found"},
                headers={},
            )

            async def fake_upload(**kwargs):
                raise SlackApiError("channel_not_found", response)

            bot.app = SimpleNamespace(
                client=SimpleNamespace(files_upload_v2=fake_upload),
            )
            with mock.patch(
                "Cozter.backends_bot.slack.asyncio.sleep",
                new=mock.AsyncMock(),
            ) as sleep_mock, self.assertRaises(SlackApiError):
                await bot.send_file("C1", path)
        sleep_mock.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
