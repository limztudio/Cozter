"""A parent delta needs matching HTTP history or a complete bootstrap."""

import copy
import hashlib
import tempfile
import unittest
from unittest import mock

from Cozter.backends_agent import _openai_agent as openai_agent
from Cozter.tests.helpers import OfflineHttpBackend, OfflineRecord


class _MutableEndpointBackend(OfflineHttpBackend):
    supports_vision = True
    endpoint = "https://first.invalid/chat/completions"

    def _chat_endpoint(self):
        return self.endpoint


class HttpLeaseBootstrapTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.workspace_path = self.enterContext(tempfile.TemporaryDirectory())
        self.record = OfflineRecord()
        self.requests = []
        self.backend = _MutableEndpointBackend()
        self.enterContext(mock.patch.object(openai_agent, "current_run", return_value=self.record))
        self.enterContext(mock.patch.object(openai_agent, "_system_prompt", return_value="Current policy"))
        self.enterContext(mock.patch.object(openai_agent, "_tools_for_approval", return_value=None))
        self.enterContext(mock.patch.object(openai_agent, "_stream_completion", side_effect=self.stream))

    async def stream(self, _endpoint, payload, *_args, **_kwargs):
        self.assertIsNone(openai_agent._HTTP_CONTINUATION_BOOTSTRAP.get())
        self.requests.append(copy.deepcopy(payload))
        return "Segment finished.", "", []

    async def run_segment(self, prompt, *, bootstrap=None, model="model-a", approval="full"):
        with openai_agent.http_continuation_scope(bootstrap):
            process = await self.backend.launch(self.workspace_path, prompt, model, approval)
            self.assertEqual(await process.wait(), 0)
        self.assertIsNone(openai_agent._HTTP_CONTINUATION_BOOTSTRAP.get())
        return self.requests[-1]["messages"]

    async def test_matching_parent_history_appends_only_new_helper_result(self):
        original = "ORIGINAL-PARENT-REQUEST"
        await self.run_segment(original)
        first = await self.run_segment("HELPER-A-DELTA", bootstrap="BOOTSTRAP-WITH-ORIGINAL-AND-A")
        self.assertEqual([row["content"] for row in first if row["role"] == "user"],
                         [original, "HELPER-A-DELTA"])
        second = await self.run_segment("HELPER-B-DELTA", bootstrap="BOOTSTRAP-WITH-ORIGINAL-A-AND-B")
        self.assertEqual([row["content"] for row in second if row["role"] == "user"],
                         [original, "HELPER-A-DELTA", "HELPER-B-DELTA"])
        self.assertEqual(self.record.values["http_prompt_digest"], hashlib.sha256(b"HELPER-B-DELTA").hexdigest())

    async def test_identity_changes_bootstrap_original_scope_and_vision(self):
        for changed in ("endpoint", "model", "approval"):
            with self.subTest(changed=changed):
                self.record.values.clear()
                self.backend.endpoint = "https://first.invalid/chat/completions"
                await self.run_segment("OLD-PARENT-REQUEST")
                options = {}
                if changed == "endpoint":
                    self.backend.endpoint = "https://second.invalid/chat/completions"
                elif changed == "model":
                    options["model"] = "model-b"
                else:
                    options["approval"] = "confirm"
                bootstrap = "ORIGINAL-SCOPE + HELPER-RESULT; attachment saved to: bootstrap.png"
                content = [{"type": "text", "text": bootstrap},
                           {"type": "image_url", "image_url": {"url": "data:image/png;base64,fixture"}}]
                with mock.patch.object(openai_agent, "_vision_parts_for_prompt", return_value=content) as vision:
                    messages = await self.run_segment("HELPER-ONLY-DELTA", bootstrap=bootstrap, **options)
                vision.assert_called_once_with(bootstrap, self.workspace_path)
                self.assertEqual([row["content"] for row in messages if row["role"] == "user"], [content])
                self.assertEqual(self.record.values["http_prompt_digest"],
                                 hashlib.sha256(bootstrap.encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
