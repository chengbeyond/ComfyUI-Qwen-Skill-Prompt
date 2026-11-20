from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


SKILL_ROOT = Path(__file__).resolve().parent / "skills"
REFERENCE_SUFFIXES = {".md", ".txt", ".yaml", ".yml", ".json"}
LOGGER = logging.getLogger("ComfyUI.QwenSkillPrompt.skills")


@dataclass(frozen=True)
class SkillSpec:
    key: str
    path: Path
    description: str


@dataclass(frozen=True)
class SkillSelection:
    selected: str
    catalog: dict[str, SkillSpec]
    include_references: bool
    instructions: str


def _contained(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Skill 路径越出允许目录：{path}")
    return resolved


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"无法读取 UTF-8 Skill 文件：{path}；{error}") from error


def _description(text: str, key: str) -> str:
    body = text
    match = re.match(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", text, re.DOTALL)
    if match:
        try:
            metadata = yaml.safe_load(match.group(1))
        except yaml.YAMLError as error:
            raise ValueError(f"Skill {key} 的 YAML 元数据格式错误：{error}") from error
        if isinstance(metadata, dict):
            description = metadata.get("description")
            if isinstance(description, str) and description.strip():
                return " ".join(description.split())[:400]
        body = text[match.end():]
    paragraphs = re.split(r"\n\s*\n", body.strip())
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        if lines:
            return " ".join(lines)[:400]
    return key


def discover_skills(extra_root: str = "") -> dict[str, SkillSpec]:
    roots = [SKILL_ROOT, Path.home() / ".agents" / "skills", Path.home() / ".codex" / "skills"]
    if extra_root.strip():
        extra = Path(extra_root.strip()).expanduser()
        if not extra.is_dir():
            raise ValueError(f"附加 Skill 目录不存在：{extra}")
        roots.append(extra)
    catalog = {}
    for directory in roots:
        if not directory.is_dir():
            continue
        root = directory.resolve()
        for child in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
            if child.name.startswith(".") or not child.is_dir():
                continue
            skill_file = child / "SKILL.md"
            if not skill_file.is_file():
                continue
            try:
                skill_dir = _contained(child, root)
                path = _contained(skill_file, skill_dir)
            except ValueError as error:
                LOGGER.warning("跳过越界 Skill：%s", error)
                continue
            key = child.name
            if key in {"none", "auto"}:
                raise ValueError(f"Skill 目录名 {key} 已保留，请重命名目录：{child}")
            if key not in catalog:
                catalog[key] = SkillSpec(key, path, _description(_read_text(path), key))
    return catalog


def skill_options() -> list[str]:
    return ["none", "auto", *sorted(discover_skills(), key=str.casefold)]


def _reference_files(directory: Path, root: Path, ancestors: frozenset[Path] = frozenset()):
    resolved = _contained(directory, root)
    if resolved in ancestors:
        raise ValueError(f"Skill 引用目录包含循环符号链接：{directory}")
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        _contained(path, root)
        if path.is_dir():
            yield from _reference_files(path, root, ancestors | {resolved})
        elif path.is_file() and path.suffix.lower() in REFERENCE_SUFFIXES:
            yield path


def load_skill(spec: SkillSpec, include_references: bool = False) -> str:
    root = spec.path.parent
    path = _contained(spec.path, root)
    sections = [f"<skill name={json.dumps(spec.key, ensure_ascii=False)}>\n{_read_text(path)}\n</skill>"]
    references = root / "references"
    if include_references and references.exists():
        if not _contained(references, root).is_dir():
            raise ValueError(f"Skill references 必须是目录：{references}")
        for reference in _reference_files(references, root):
            name = reference.relative_to(root).as_posix()
            sections.append(f"<skill_reference path={json.dumps(name, ensure_ascii=False)}>\n{_read_text(reference)}\n</skill_reference>")
    return "\n\n".join(sections)


def skill_fingerprint(skill_name: str, include_references: bool, extra_root: str = "") -> tuple:
    if skill_name == "none":
        return ()
    catalog = discover_skills(extra_root)
    if skill_name != "auto" and skill_name not in catalog:
        raise ValueError(f"Skill 不存在：{skill_name}。请检查技能目录并刷新节点列表。")
    selected = sorted(catalog) if skill_name == "auto" else [skill_name]
    fingerprints = []
    for key in selected:
        spec = catalog[key]
        paths = [spec.path]
        references = spec.path.parent / "references"
        if include_references and references.exists():
            if not _contained(references, spec.path.parent).is_dir():
                raise ValueError(f"Skill references 必须是目录：{references}")
            paths.extend(_reference_files(references, spec.path.parent))
        for path in paths:
            stat = path.stat()
            fingerprints.append((key, str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(fingerprints)


def routing_selection(text: str, catalog: dict[str, SkillSpec]) -> str:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("自动 Skill 选择必须返回 JSON，例如 {\"skill\":\"none\"}。") from error
    selected = result.get("skill") if isinstance(result, dict) else None
    if not isinstance(selected, str) or (selected != "none" and selected not in catalog):
        raise ValueError(f"模型返回了无效的 Skill 选择：{selected!r}。")
    return selected
