import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if os.name == "nt":
    import _winapi


MODULE_PATH = Path(__file__).resolve().parents[1] / "skills.py"
SPEC = importlib.util.spec_from_file_location("qwen_skill_prompt_skills_test", MODULE_PATH)
skills = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = skills
SPEC.loader.exec_module(skills)


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.home = self.root / "home"
        self.bundled = self.root / "bundled"
        self.home.mkdir()
        self.bundled.mkdir()
        self.home_patch = patch.object(skills.Path, "home", return_value=self.home)
        self.root_patch = patch.object(skills, "SKILL_ROOT", self.bundled)
        self.home_patch.start()
        self.root_patch.start()

    def tearDown(self):
        self.home_patch.stop()
        self.root_patch.stop()
        self.temporary.cleanup()

    def write_skill(self, root, name, text):
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "SKILL.md"
        path.write_text(text, encoding="utf-8")
        return path

    def test_discovery_prioritizes_agents_and_reads_yaml_description(self):
        self.write_skill(self.home / ".codex" / "skills", "portrait", "# 旧版本\n\n旧说明")
        path = self.write_skill(self.home / ".agents" / "skills", "portrait", "---\ndescription: >\n  脸模、服装与姿势\n  共同生成提示词\n---\n# 正文")
        catalog = skills.discover_skills()
        self.assertEqual(list(catalog), ["portrait"])
        self.assertEqual(catalog["portrait"].path, path)
        self.assertEqual(catalog["portrait"].description, "脸模、服装与姿势 共同生成提示词")
        self.assertEqual(skills.skill_options(), ["none", "auto", "portrait"])

    def test_extra_directory_and_description_fallback(self):
        extra = self.root / "extra"
        self.write_skill(extra, "中文技能", "# 标题\n\n第一段说明。\n跨行继续。\n\n第二段")
        catalog = skills.discover_skills(str(extra))
        self.assertEqual(catalog["中文技能"].description, "第一段说明。 跨行继续。")
        with self.assertRaisesRegex(ValueError, "目录不存在"):
            skills.discover_skills(str(self.root / "missing"))

    def test_load_keeps_full_utf8_body_and_references_are_optional(self):
        body = "# 中文技能\n" + "保留全部正文。" * 1000
        path = self.write_skill(self.bundled, "full", body)
        references = path.parent / "references" / "nested"
        references.mkdir(parents=True)
        (references / "规则.md").write_text("参考：不得混淆人物身份。", encoding="utf-8")
        (references / "示例.json").write_text(json.dumps({"prompt": "人物"}, ensure_ascii=False), encoding="utf-8")
        (references / "run.py").write_text("禁止执行脚本", encoding="utf-8")
        spec = skills.discover_skills()["full"]
        simple = skills.load_skill(spec)
        self.assertIn(body, simple)
        self.assertNotIn("参考：", simple)
        full = skills.load_skill(spec, True)
        self.assertIn("references/nested/规则.md", full)
        self.assertIn("不得混淆人物身份", full)
        self.assertIn("示例.json", full)
        self.assertNotIn("禁止执行脚本", full)

    def test_description_is_bounded_but_skill_text_is_not(self):
        body = "提示词" * 1000
        self.write_skill(self.bundled, "long", body)
        spec = skills.discover_skills()["long"]
        self.assertEqual(len(spec.description), 400)
        self.assertIn(body, skills.load_skill(spec))

    def test_invalid_yaml_and_non_utf8_are_explicit_errors(self):
        path = self.write_skill(self.bundled, "bad", "---\ndescription: [错误\n---\n正文")
        with self.assertRaisesRegex(ValueError, "YAML"):
            skills.discover_skills()
        path.write_bytes(b"\xff\xfe\x00")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            skills.discover_skills()

    def test_router_accepts_exact_json_and_rejects_unknown_or_embedded_json(self):
        path = self.write_skill(self.bundled, "portrait", "人物提示词")
        catalog = {"portrait": skills.SkillSpec("portrait", path, "人物")}
        self.assertEqual(skills.routing_selection('{"skill":"portrait"}', catalog), "portrait")
        self.assertEqual(skills.routing_selection('```json\n{"skill": "none"}\n```', catalog), "none")
        for text in ['{"skill":"missing"}', '{"skill":"auto"}', '{"skill":1}', '[]', '我选择 {"skill":"portrait"}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                skills.routing_selection(text, catalog)

    def test_fixed_skill_fingerprint_tracks_mtime_and_ignores_other_skills(self):
        selected = self.write_skill(self.bundled, "portrait", "人物提示词")
        other = self.write_skill(self.bundled, "other", "其它提示词")
        original = skills.skill_fingerprint("portrait", False)
        self.assertEqual(skills.skill_fingerprint("portrait", False), original)
        other.write_text("改动无关技能", encoding="utf-8")
        self.assertEqual(skills.skill_fingerprint("portrait", False), original)
        stat = selected.stat()
        os.utime(selected, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        self.assertNotEqual(skills.skill_fingerprint("portrait", False), original)

    def test_auto_fingerprint_tracks_skill_creation_deletion_and_extra_root(self):
        self.write_skill(self.bundled, "portrait", "人物提示词")
        original = skills.skill_fingerprint("auto", False)
        added = self.write_skill(self.bundled, "new", "新增技能")
        self.assertNotEqual(skills.skill_fingerprint("auto", False), original)
        added.unlink()
        self.assertEqual(skills.skill_fingerprint("auto", False), original)
        extra = self.root / "extra"
        self.write_skill(extra, "external", "附加技能")
        self.assertNotEqual(skills.skill_fingerprint("auto", False, str(extra)), original)

    def test_fingerprint_reads_references_only_when_enabled_and_ignores_scripts(self):
        path = self.write_skill(self.bundled, "portrait", "人物提示词")
        references = path.parent / "references"
        references.mkdir()
        reference = references / "rules.md"
        reference.write_text("旧规则", encoding="utf-8")
        without_references = skills.skill_fingerprint("portrait", False)
        with_references = skills.skill_fingerprint("portrait", True)
        reference.write_text("新的规则与要求", encoding="utf-8")
        self.assertEqual(skills.skill_fingerprint("portrait", False), without_references)
        self.assertNotEqual(skills.skill_fingerprint("portrait", True), with_references)
        current = skills.skill_fingerprint("portrait", True)
        (references / "run.py").write_text("无关脚本", encoding="utf-8")
        self.assertEqual(skills.skill_fingerprint("portrait", True), current)
        added = references / "new.txt"
        added.write_text("新增参考", encoding="utf-8")
        self.assertNotEqual(skills.skill_fingerprint("portrait", True), current)
        added.unlink()
        self.assertEqual(skills.skill_fingerprint("portrait", True), current)

    def test_none_fingerprint_does_not_scan_skills_or_references(self):
        with patch.object(skills, "discover_skills", side_effect=AssertionError("不应扫描技能目录")):
            self.assertEqual(skills.skill_fingerprint("none", True), ())

    def test_deleted_fixed_skill_is_reported_instead_of_using_cached_rules(self):
        path = self.write_skill(self.bundled, "portrait", "人物提示词")
        skills.skill_fingerprint("portrait", False)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Skill 不存在"):
            skills.skill_fingerprint("portrait", False)

    def make_symlink(self, source, target, directory=False):
        try:
            os.symlink(source, target, target_is_directory=directory)
        except OSError as error:
            if directory and os.name == "nt":
                _winapi.CreateJunction(str(source), str(target))
                return
            self.skipTest(f"当前系统不允许创建测试符号链接：{error}")

    def test_discovery_rejects_skill_directory_escape(self):
        outside = self.root / "outside"
        self.write_skill(outside, "external", "外部内容")
        self.make_symlink(outside / "external", self.bundled / "escape", True)
        with self.assertLogs(skills.LOGGER, level="WARNING") as logs:
            self.assertEqual(skills.discover_skills(), {})
        self.assertIn("越界", "".join(logs.output))

    def test_reference_directory_escape_is_rejected(self):
        path = self.write_skill(self.bundled, "safe", "正常技能")
        outside = self.root / "external-references"
        outside.mkdir()
        (outside / "private.txt").write_text("不得越界读取", encoding="utf-8")
        self.make_symlink(outside, path.parent / "references", True)
        spec = skills.discover_skills()["safe"]
        with self.assertRaisesRegex(ValueError, "越出"):
            skills.load_skill(spec, True)
        with self.assertRaisesRegex(ValueError, "越出"):
            skills.skill_fingerprint("safe", True)

    def test_reference_directory_cycle_is_rejected(self):
        path = self.write_skill(self.bundled, "safe", "正常技能")
        references = path.parent / "references"
        references.mkdir()
        self.make_symlink(references, references / "loop", True)
        spec = skills.discover_skills()["safe"]
        with self.assertRaisesRegex(ValueError, "循环"):
            skills.load_skill(spec, True)

    def test_reference_file_escape_is_rejected(self):
        path = self.write_skill(self.bundled, "safe", "正常技能")
        outside = self.root / "private.txt"
        outside.write_text("不得越界读取", encoding="utf-8")
        references = path.parent / "references"
        references.mkdir()
        self.make_symlink(outside, references / "escape.txt")
        spec = skills.discover_skills()["safe"]
        with self.assertRaisesRegex(ValueError, "越出"):
            skills.load_skill(spec, True)

    def test_skill_file_escape_is_rejected(self):
        outside = self.root / "outside.md"
        outside.write_text("不得越界读取", encoding="utf-8")
        directory = self.bundled / "escape"
        directory.mkdir()
        self.make_symlink(outside, directory / "SKILL.md")
        with self.assertLogs(skills.LOGGER, level="WARNING") as logs:
            self.assertEqual(skills.discover_skills(), {})
        self.assertIn("越界", "".join(logs.output))


if __name__ == "__main__":
    unittest.main()
