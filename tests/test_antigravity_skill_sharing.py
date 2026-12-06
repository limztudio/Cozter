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

    async def test_resumed_scope_refreshes_native_body_references_and_owned_portable_bridge(self):
        native = self.write(self.home / ".gemini/antigravity-cli/skills/review/SKILL.md",
                            "Native review", "Old native instructions")
        reference = native.parent / "checks.md"
        reference.write_text("Old native checks", encoding="utf-8")
        source = self.write(self.workspace_path / ".cozter/skills/procedure.md", "Cozter procedure", "Old workspace procedure")
        foreign = self.write(self.workspace_path / ".agents/skills/foreign/SKILL.md", "Foreign native", "Preserve native edits")
        async with skills.scope(str(self.workspace_path)) as initial:
            first = next(entry for entry in initial.entries if entry.path == native.resolve())
            native.write_text(native.read_text(encoding="utf-8").replace("Old native", "New native"), encoding="utf-8")
            reference.write_text("New native checks", encoding="utf-8")
            source.write_text(source.read_text(encoding="utf-8").replace("Old workspace", "New workspace"), encoding="utf-8")

            refreshed = await skills.refresh(str(self.workspace_path))

            current = next(entry for entry in refreshed.entries if entry.id == first.id)
            self.assertNotEqual(current.revision, first.revision)
            self.assertIn("New native instructions", json.loads(skills.read_skill(str(self.workspace_path), first.id))["content"])
            self.assertEqual(json.loads(skills.read_skill(str(self.workspace_path), first.id, resource="checks.md"))["content"],
                             "New native checks")
            self.assertIn("worker starting or resuming", skills.catalog_prompt(refreshed, cli=True))
            manifest = json.loads((self.workspace_path / ".cozter/skill_bridges.json").read_text(encoding="utf-8"))
            native_exports = [relative for relative in manifest["files"] if relative.startswith(".agents/")]
            self.assertEqual(len(native_exports), 1)
            bridge = (self.workspace_path / native_exports[0]).read_text(encoding="utf-8")
            flat = next(entry for entry in refreshed.entries if entry.path == source.resolve())
            self.assertIn(flat.revision, bridge)
            self.assertIn(json.dumps(str(skills._canonical(source)), ensure_ascii=False), bridge)
            self.assertEqual(foreign.read_text(encoding="utf-8").split("---\n")[-1], "Preserve native edits")
        self.assertEqual(len(skills.discover(str(self.workspace_path)).entries), 3)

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
