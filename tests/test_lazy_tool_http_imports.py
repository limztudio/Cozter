"""Cold CLI imports retain the full tool surface without loading HTTP eagerly."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


class LazyToolHttpImportTests(unittest.TestCase):
    def run_fresh(self, source, *, check_empty_stderr: bool = False):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            entry for entry in (str(Path(__file__).resolve().parents[2]),
                                environment.get("PYTHONPATH", "")) if entry
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", textwrap.dedent(source)],
                cwd=directory, env=environment, capture_output=True, text=True, encoding="utf-8",
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        if check_empty_stderr:
            self.assertEqual(result.stderr, "")
        return result.stdout

    def test_cli_mode_keeps_all_builtins_schemas_dispatch_and_permissions(self):
        self.run_fresh("""
            import asyncio
            import pathlib
            import sys
            sys.argv[0] = '-m'
            from Cozter import agent_tools as tools
            expected = ('apply_patch', 'tree', 'bash', 'copy_file', 'delete_file',
                        'edit_file', 'glob', 'grep', 'list_dir', 'list_skills', 'make_dir',
                        'move_file', 'multi_edit', 'read_file', 'read_files', 'read_skill',
                        'web_fetch', 'web_search', 'write_file')
            assert tuple(tools.TOOLS_BY_NAME) == expected
            assert [row['function'] for row in tools.TOOL_SCHEMA] == [tool.schema for tool in tools._TOOLS]
            assert not any(tool.is_plugin for tool in tools._TOOLS)
            assert 'aiohttp' not in sys.modules
            pathlib.Path('fixture.txt').write_text('synthetic evidence', encoding='utf-8')
            async def run():
                result = await tools.execute_tool('read_file', {'path': 'fixture.txt'}, '.', 'confirm', lambda event: None)
                assert 'synthetic evidence' in result
                result = await tools.execute_tool('write_file', {'path': 'blocked.txt', 'content': 'x'}, '.', 'confirm', lambda event: None)
                assert not pathlib.Path('blocked.txt').exists()
                assert isinstance(result, str)
            asyncio.run(run())
            assert 'aiohttp' not in sys.modules
        """)

    def test_skill_command_help_stays_cold_and_does_not_create_workspace_state(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            entry for entry in (str(Path(__file__).resolve().parents[2]),
                                environment.get("PYTHONPATH", "")) if entry
        )
        for name in ("list_skills", "read_skill"):
            with self.subTest(tool=name):
                output = self.run_fresh(f"""
                    import pathlib
                    import runpy
                    import sys
                    sys.argv[:] = ['-m', '--help']
                    runpy.run_module('Cozter.agent_tools.builtin.{name}', run_name='__main__')
                    assert not pathlib.Path('.cozter').exists()
                    assert 'aiohttp' not in sys.modules
                    assert 'Cozter.skills' not in sys.modules
                    assert 'Cozter.agent_tools.builtin.bash' not in sys.modules
                """, check_empty_stderr=True)
                self.assertEqual(json.loads(output)["name"], name)
                with tempfile.TemporaryDirectory() as directory:
                    direct = subprocess.run(
                        [sys.executable, "-B", "-m", f"Cozter.agent_tools.builtin.{name}", "--help"],
                        cwd=directory, env=environment, capture_output=True, text=True,
                        encoding="utf-8", timeout=10,
                    )
                self.assertEqual(direct.returncode, 0, direct.stderr)
                self.assertEqual(direct.stderr, "")
                self.assertEqual(json.loads(direct.stdout)["name"], name)

    def test_skill_command_list_and_read_preserve_unicode(self):
        for name in ("list_skills", "read_skill"):
            with self.subTest(tool=name):
                arguments = {} if name == "list_skills" else {"name": "unicode"}
                output = self.run_fresh(f"""
                    import json
                    import pathlib
                    import runpy
                    import sys
                    sys.argv[0] = '-m'
                    from Cozter import skills
                    skills._native_roots = lambda workspace: []
                    root = pathlib.Path('.cozter', 'skills')
                    root.mkdir(parents=True)
                    (root / '지침.md').write_text(
                        '---\\nname: unicode\\ndescription: 한글 안내\\n---\\n지침 본문', encoding='utf-8')
                    sys.argv[:] = ['-m', json.dumps({arguments!r})]
                    runpy.run_module('Cozter.agent_tools.builtin.{name}', run_name='__main__')
                """)
                decoded = json.loads(output)
                if name == "read_skill":
                    self.assertIn("지침 본문", decoded["content"])
                else:
                    self.assertEqual(decoded["skills"][0]["description"], "한글 안내")

    def test_plugin_help_keeps_required_imports_and_calculator_execution_stays_cold(self):
        for plugin in ('calculator', 'current_time', 'git_info', 'git_ops', 'git_sync', 'memory', 'notes'):
            with self.subTest(plugin=plugin):
                output = self.run_fresh(f"""
                    import runpy
                    import sys
                    sys.argv[:] = ['-m', '--help']
                    runpy.run_module('Cozter.agent_tools.plugins.{plugin}', run_name='__main__')
                    # Git helpers share the lightweight process launcher and
                    # do not initialize the provider registry or HTTP stack.
                    assert 'aiohttp' not in sys.modules
                """)
                self.assertEqual(json.loads(output)["name"], plugin)
        output = self.run_fresh("""
            import runpy
            import sys
            sys.argv[:] = ['-m', '{"expression":"1+1"}']
            runpy.run_module('Cozter.agent_tools.plugins.calculator', run_name='__main__')
            assert 'aiohttp' not in sys.modules
        """)
        self.assertEqual(output.strip(), "2")

    def test_unused_worker_pool_and_url_validation_need_no_http_import(self):
        self.run_fresh("""
            import asyncio
            import sys
            sys.argv[0] = '-m'
            from Cozter.agent_tools import base
            assert base.validate_public_url('https://example.com/path') is None
            assert base.validate_public_url('http://127.0.0.1/private') is not None
            async def run():
                async with base.public_http_pool_scope():
                    assert base._PUBLIC_HTTP_POOL.get()._connector is None
            asyncio.run(run())
            assert 'aiohttp' not in sys.modules
            assert {'aiohttp', 'AbstractResolver', 'DefaultResolver', 'PublicResolver'}.isdisjoint(dir(base))
            assert 'aiohttp' not in sys.modules
            assert not hasattr(base, 'not_an_http_export')
        """)

    def test_annotations_and_current_http_exports_are_the_real_stable_types(self):
        self.run_fresh("""
            from concurrent.futures import ThreadPoolExecutor
            from collections.abc import AsyncIterator
            import inspect
            import sys
            import threading
            import typing
            sys.argv[0] = '-m'
            from Cozter.agent_tools import base, _http_types
            from Cozter.agent_tools.builtin import web_fetch
            assert 'aiohttp' not in sys.modules
            barrier = threading.Barrier(8)
            def first_use(index):
                barrier.wait()
                return _http_types.PublicResolver, _http_types.aiohttp
            with ThreadPoolExecutor(max_workers=8) as workers:
                values = list(workers.map(first_use, range(8)))
            assert all(
                all(first is second for first, second in zip(value, values[0]))
                for value in values
            )
            import aiohttp
            from aiohttp.abc import AbstractResolver
            from aiohttp.resolver import DefaultResolver
            from Cozter.agent_tools._public_resolver import PublicResolver, AbstractResolver as ResolverBase, DefaultResolver as ResolverDefault
            assert _http_types.aiohttp is aiohttp
            assert ResolverBase is AbstractResolver
            assert ResolverDefault is DefaultResolver
            assert _http_types.PublicResolver is PublicResolver
            assert issubclass(PublicResolver, AbstractResolver)
            assert not inspect.isabstract(PublicResolver)
            assert typing.get_type_hints(base.read_bounded_text)['response'] is aiohttp.ClientResponse
            assert typing.get_type_hints(base.open_http_response)['return'] == AsyncIterator[aiohttp.ClientResponse]
            assert typing.get_type_hints(base.open_public_http_session)['return'] == AsyncIterator[aiohttp.ClientSession]
            assert typing.get_type_hints(base._PublicHttpPool.connector)['return'] is aiohttp.TCPConnector
            assert typing.get_type_hints(web_fetch._fetch_following_redirects)['session'] is aiohttp.ClientSession
            namespace = {}
            exec('from Cozter.agent_tools.base import *', namespace)
            for name in ('AgentTool', 'NonPublicAddressError'):
                assert namespace[name] is getattr(base, name)
            assert {'aiohttp', 'AbstractResolver', 'DefaultResolver', 'PublicResolver'}.isdisjoint(namespace)
        """)

    def test_type_introspection_itself_can_be_the_first_http_use(self):
        self.run_fresh("""
            import sys
            import typing
            sys.argv[0] = '-m'
            from Cozter.agent_tools import base
            assert 'aiohttp' not in sys.modules
            namespace = {}
            exec('from Cozter.agent_tools.base import *', namespace)
            assert 'aiohttp' not in sys.modules
            assert {'aiohttp', 'AbstractResolver', 'DefaultResolver', 'PublicResolver'}.isdisjoint(namespace)
            hint = typing.get_type_hints(base.read_bounded_text)['response']
            import aiohttp
            assert hint is aiohttp.ClientResponse
        """)
