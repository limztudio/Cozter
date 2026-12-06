"""Antigravity CLI skills share fresh files through its documented native roots."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from Cozter import skills


class AntigravitySkillSharingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace_path = self.root / "workspace"
        self.workspace_path.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.enterContext(mock.patch.object(skills.Path, "home", return_value=self.home))
        self.enterContext(mock.patch.dict(os.environ, {
            "CODEX_HOME": "", "CLAUDE_CONFIG_DIR": "", "COPILOT_HOME": "", "GROK_HOME": "",
            "COPILOT_SKILLS_DIRS": "",
        }))

    def write(self, path, name, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\nname: {name}\ndescription: Stable native skill metadata\n---\n{body}", encoding="utf-8")
        return path

    async def test_cli_global_root_stays_distinct_from_app_ide_and_unverified_plugin_directories(self):
        personal = self.write(self.home / ".gemini/antigravity-cli/skills/review/SKILL.md",
                              "CLI review", "Actual Antigravity CLI workflow")
        project = self.write(self.workspace_path / ".agents/skills/project/SKILL.md", "Project review", "Project workflow")
        self.write(self.home / ".gemini/config/skills/app-only/SKILL.md", "App procedure", "App and IDE location")
        self.write(self.home / ".gemini/antigravity-cli/plugins/unverified/skills/hidden/SKILL.md",
                   "Inactive plugin", "Directory existence does not establish plugin activation")
        self.write(self.home / ".gemini/skills/unrelated/SKILL.md", "Other native user", "Unrelated user workflow")
        self.write(self.workspace_path / ".gemini/skills/unrelated/SKILL.md", "Other native project", "Unrelated project workflow")

        catalog = skills.discover(str(self.workspace_path))

        self.assertEqual({entry.path for entry in catalog.entries}, {personal.resolve(), project.resolve()})
        self.assertEqual({entry.source for entry in catalog.entries},
                         {"native-user:antigravity-cli", "native-project:agents"})
        self.assertEqual(catalog.warnings, ())

    async def test_native_reference_only_edits_refresh_with_stable_catalog_and_bridge(self):
        native = self.write(self.home / ".gemini/antigravity-cli/skills/review/SKILL.md",
                            "Native review", "Read references/checks.md before every review")
        reference = native.parent / "references/checks.md"
        reference.parent.mkdir()
        reference.write_text("Before checks", encoding="utf-8")
        self.write(self.workspace_path / ".cozter/skills/procedure.md", "Workspace procedure", "Stable procedure")
        async with skills.scope(str(self.workspace_path)) as initial:
            entry = next(item for item in initial.entries if item.path == native.resolve())
            before = json.loads(skills.read_skill(str(self.workspace_path), entry.id, resource="references/checks.md"))
            revision = skills._catalog_revision(initial)
            manifest = self.workspace_path / ".cozter/skill_bridges.json"
            original_manifest = manifest.read_bytes()
            bridges = {relative: (self.workspace_path / relative).read_bytes()
                       for relative in json.loads(original_manifest)["files"]}
            stamp = reference.stat()
            reference.write_text("Latest checks", encoding="utf-8")
            os.utime(reference, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

            refreshed = await skills.refresh(str(self.workspace_path))

            self.assertIs(skills.current_catalog(str(self.workspace_path)), refreshed)
            self.assertEqual(skills._catalog_revision(refreshed), revision)
            self.assertEqual(next(item for item in refreshed.entries if item.id == entry.id).revision,
                             entry.revision)
            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertTrue(all((self.workspace_path / relative).read_bytes() == body for relative, body in bridges.items()))
            current = json.loads(skills.read_skill(str(self.workspace_path), entry.id, resource="references/checks.md"))
            self.assertEqual(current["content"], "Latest checks")
            self.assertNotEqual(current["revision"], before["revision"])
            pinned = json.loads(skills.read_skill(str(self.workspace_path), entry.id, resource="references/checks.md",
                                                 revision=before["revision"]))
            self.assertIn("revision changed", pinned["error"])
            reference.unlink()
            missing = json.loads(skills.read_skill(str(self.workspace_path), entry.id, resource="references/checks.md"))
            self.assertIn("Skill unavailable", missing["error"])

    async def test_all_five_cli_native_roots_and_copilot_settings_skill_directories_are_discovered(self):
        extra_copilot = self.root / "copilot-custom-skills"
        files = {
            "native-user:antigravity-cli": self.write(
                self.home / ".gemini/antigravity-cli/skills/agy-skill/SKILL.md", "Agy user", "Agy body",
            ),
            "native-user:codex": self.write(
                self.home / ".codex/skills/codex-skill/SKILL.md", "Codex user", "Codex body",
            ),
            "native-user:claude": self.write(
                self.home / ".claude/skills/claude-skill/SKILL.md", "Claude user", "Claude body",
            ),
            "native-user:copilot": self.write(
                self.home / ".copilot/skills/copilot-skill/SKILL.md", "Copilot user", "Copilot body",
            ),
            "native-user:copilot-extra": self.write(
                extra_copilot / "copilot-added/SKILL.md", "Copilot settings skill", "Added via copilot skill add",
            ),
            "native-user:grok": self.write(
                self.home / ".grok/skills/grok-skill/SKILL.md", "Grok user", "Grok body",
            ),
            "native-project:agents": self.write(
                self.workspace_path / ".agents/skills/proj-agents/SKILL.md", "Project agents", "Shared project skill",
            ),
            "native-project:claude": self.write(
                self.workspace_path / ".claude/skills/proj-claude/SKILL.md", "Project claude", "Claude project skill",
            ),
            "native-project:github": self.write(
                self.workspace_path / ".github/skills/proj-github/SKILL.md", "Project github", "Copilot github skill",
            ),
            "native-project:grok": self.write(
                self.workspace_path / ".grok/skills/proj-grok/SKILL.md", "Project grok", "Grok project skill",
            ),
        }
        (self.home / ".copilot/settings.json").write_text(
            json.dumps({"skillDirectories": [str(extra_copilot)]}),
            encoding="utf-8",
        )

        catalog = skills.discover(str(self.workspace_path))

        self.assertEqual({entry.source: entry.path for entry in catalog.entries},
                         {source: path.resolve() for source, path in files.items()})
        self.assertEqual(catalog.warnings, ())
