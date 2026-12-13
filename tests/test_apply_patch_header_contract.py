"""Patches require complete, valid hunk headers with line counts."""

from pathlib import Path
import tempfile
import unittest

from Cozter.agent_tools.builtin.apply_patch import ApplyPatchTool


class ApplyPatchHeaderContractTests(unittest.TestCase):
    def test_bare_and_malformed_headers_are_rejected_before_any_file_changes(self):
        headers = ("@@", "@@ context", "@@ -x +1 @@", "@@ -1 +1",
                   "@@ -1 +1 @@junk", "@@ -0,1 +1,1 @@", "@@ -1,1 +0,1 @@")
        with tempfile.TemporaryDirectory() as workspace:
            first, second = Path(workspace, "first.txt"), Path(workspace, "second.txt")
            for header in headers:
                with self.subTest(header=header):
                    first.write_text("first old\n", encoding="utf-8")
                    second.write_text("second old\n", encoding="utf-8")
                    patch = (
                        "--- a/first.txt\n+++ b/first.txt\n@@ -1 +1 @@\n-first old\n+first new\n"
                        f"--- a/second.txt\n+++ b/second.txt\n{header}\n-second old\n+second new\n"
                    )
                    output = ApplyPatchTool()._run_sync(workspace, {"patch": patch})
                    self.assertIn("could not parse patch", output)
                    self.assertEqual(first.read_text(encoding="utf-8"), "first old\n")
                    self.assertEqual(second.read_text(encoding="utf-8"), "second old\n")


if __name__ == "__main__":
    unittest.main()
