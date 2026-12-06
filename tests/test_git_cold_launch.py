"""Git CLI startup shares process ownership without loading provider adapters."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from Cozter import process_launch


class GitColdImportTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("git"), "Git is required for the local fixture")
    def test_real_status_stays_cold_and_keeps_unicode_output(self):
        package_parent = str(Path(__file__).resolve().parents[2])
        inherited_pythonpath = os.environ.get("PYTHONPATH", "")
        # GitLab CI symlinks the checkout to a `Cozter` dir on PYTHONPATH;
        # replacing it would hide the package from child processes.
        pythonpath = os.pathsep.join(
            entry for entry in (package_parent, inherited_pythonpath) if entry
        )
        environment = os.environ.copy() | {
            "PYTHONPATH": pythonpath,
            "PYTHONIOENCODING": "utf-8",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        }
        source = textwrap.dedent("""
            import runpy
            import sys
            sys.argv[:] = ['-m', '{"action":"status"}']
            runpy.run_module('Cozter.agent_tools.plugins.git_info', run_name='__main__')
            assert 'aiohttp' not in sys.modules
            assert not any(name.startswith('Cozter.backends_agent') for name in sys.modules)
        """)
        with tempfile.TemporaryDirectory() as workspace:
            subprocess.run(
                ["git", "init", "--quiet", "--initial-branch=fixture", workspace],
                env=environment, capture_output=True, check=True, timeout=10,
            )
            Path(workspace, "untracked-한글.txt").write_text("synthetic fixture\n", encoding="utf-8")
            child = subprocess.run(
                [sys.executable, "-B", "-c", source], cwd=workspace, env=environment,
                capture_output=True, timeout=10,
            )
        self.assertEqual(child.returncode, 0, child.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(child.stderr, b"")
        self.assertEqual(child.stdout.decode("utf-8").splitlines(),
                         ["## No commits yet on fixture", "?? untracked-한글.txt"])


class SharedProcessLaunchTests(unittest.IsolatedAsyncioTestCase):
    async def test_cleanup_closes_exited_managed_group_pipes(self):
        process = mock.Mock(returncode=0)
        with (
            mock.patch.object(process_launch, "has_managed_process_group", return_value=True) as has_group,
            mock.patch.object(process_launch, "kill_and_wait", new=mock.AsyncMock()) as kill,
            mock.patch.object(process_launch, "close_subprocess_pipe") as close_pipe,
        ):
            await process_launch.reap_failed_subprocess(process)
        has_group.assert_called_once_with(process)
        kill.assert_awaited_once_with(process)
        self.assertEqual(close_pipe.call_args_list, [mock.call(process, 1), mock.call(process, 2)])

    async def test_shared_default_cleanup_closes_both_pipes_after_group_kill_failure(self):
        process = mock.Mock(returncode=0)
        with (
            mock.patch.object(process_launch, "has_managed_process_group", return_value=True) as has_group,
            mock.patch.object(process_launch, "kill_and_wait", new=mock.AsyncMock(
                side_effect=RuntimeError("synthetic cleanup failure"),
            )) as kill,
            mock.patch.object(process_launch, "close_subprocess_pipe") as close_pipe,
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic cleanup failure"):
                await process_launch.reap_failed_subprocess(process)
        has_group.assert_called_once_with(process)
        kill.assert_awaited_once_with(process)
        self.assertEqual(close_pipe.call_args_list, [mock.call(process, 1), mock.call(process, 2)])


if __name__ == "__main__":
    unittest.main()
