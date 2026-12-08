# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Skills: user-provided or bundled ``SKILL.md`` packages installed per session.

Codex discovers ``<workspace>/.agents/skills/<name>/SKILL.md`` and offers
name + description to the model, which loads a skill when it decides it is
relevant. The harness only has to put the right files in place before the
codex process starts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n?(.*)\Z", re.S)
MAX_SKILL_BYTES = 5 * 1024 * 1024
BUNDLED_DIR = Path(__file__).resolve().parent / "skills_library"
# Default locations, searched by resolve_skills(user=True) / (project=True);
# earlier directories win on duplicate names.
USER_SKILL_DIRS: tuple[Path, ...] = (BUNDLED_DIR, Path("~/.codex/skills"))
PROJECT_SKILL_DIRS: tuple[Path, ...] = (Path(".codex/skills"), Path(".agents/skills"))


class SkillError(ValueError):
    pass


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", text.strip().lower()).strip("-_")
    slug = slug[:64] or "skill"
    if not SKILL_NAME_RE.match(slug):
        slug = "s-" + slug[:62]
    return slug


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Return ``(metadata, body)``; metadata is empty when there is no front matter."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        meta[key.strip()] = value
    return meta, match.group(2)


def _first_prose_line(body: str) -> str:
    for line in body.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped and not stripped.startswith(("---", "|", "```")):
            return stripped[:200]
    return ""


#: Where a skill came from: passed in, shipped with codex-island, or found in the user's or project's skill dirs.
SkillSource = Literal["provided", "bundled", "user", "project"]


@dataclass(frozen=True, slots=True)
class SkillSpec:
    name: str
    description: str
    content: str  # full SKILL.md text including front matter
    extra_files: tuple[tuple[str, bytes], ...] = field(default=())  # (relative path, data)
    source: SkillSource = "provided"

    @classmethod
    def from_text(cls, content: str, *, default_name: str, source: SkillSource = "provided") -> SkillSpec:
        meta, body = parse_frontmatter(content)
        name = meta.get("name") or default_name
        if not SKILL_NAME_RE.match(name):
            name = slugify(name)
        description = meta.get("description") or _first_prose_line(body) or f"Skill {name}"
        if not meta or meta.get("name") != name or "description" not in meta:
            content = f"---\nname: {name}\ndescription: {_yaml_quote(description)}\n---\n\n{body.lstrip()}"
        return cls(name=name, description=description, content=content, source=source)

    @classmethod
    def from_path(cls, path: Path, *, source: SkillSource = "provided") -> SkillSpec:
        path = Path(path).expanduser()
        if path.is_dir():
            skill_md = path / "SKILL.md"
            if not skill_md.is_file():
                raise SkillError(f"skill directory {path} has no SKILL.md")
            spec = cls.from_text(skill_md.read_text(), default_name=slugify(path.name), source=source)
            extras: list[tuple[str, bytes]] = []
            total = 0
            for file in sorted(p for p in path.rglob("*") if p.is_file()):
                rel = file.relative_to(path)
                if rel == Path("SKILL.md") or any(part.startswith(".") for part in rel.parts):
                    continue
                data = file.read_bytes()
                total += len(data)
                if total > MAX_SKILL_BYTES:
                    raise SkillError(f"skill {path} exceeds {MAX_SKILL_BYTES} bytes")
                extras.append((rel.as_posix(), data))
            return SkillSpec(spec.name, spec.description, spec.content, tuple(extras), source)
        if path.is_file():
            if path.stat().st_size > MAX_SKILL_BYTES:
                raise SkillError(f"skill file {path} exceeds {MAX_SKILL_BYTES} bytes")
            default = slugify(path.stem if path.name != "SKILL.md" else path.parent.name)
            return cls.from_text(path.read_text(), default_name=default, source=source)
        raise SkillError(f"skill path does not exist: {path}")

    def install(self, skills_root: Path) -> Path:
        target_dir = skills_root / self.name
        target_dir.mkdir(parents=True, exist_ok=True)
        skill_md = target_dir / "SKILL.md"
        skill_md.write_text(self.content)
        for rel, data in self.extra_files:
            dest = (target_dir / rel).resolve()
            if not dest.is_relative_to(target_dir.resolve()):
                raise SkillError(f"skill {self.name} contains an escaping path {rel!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return skill_md


def _yaml_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def scan_skills(path: Path, *, source: SkillSource = "provided") -> list[SkillSpec]:
    """Skills at ``path``: a SKILL.md file or a single skill directory yields one spec;
    any other directory is a collection, yielding every ``*/SKILL.md`` and loose ``*.md`` in it
    (a collection holding only a ``skills/`` subdirectory, like ``.codex/``, is scanned there)."""
    path = Path(path).expanduser()
    if path.is_dir() and not (path / "SKILL.md").is_file():
        specs = [
            SkillSpec.from_path(child, source=source)
            for child in sorted(path.iterdir())
            if (child.is_dir() and (child / "SKILL.md").is_file())
            or (
                child.is_file()
                and child.suffix == ".md"
                and not child.name.startswith(".")
                and child.stem.lower() != "readme"
            )
        ]
        if not specs and (path / "skills").is_dir():
            return scan_skills(path / "skills", source=source)
        if not specs:
            raise SkillError(f"no skills found in directory {path}")
        return specs
    return [SkillSpec.from_path(path, source=source)]


def skills_in_dirs(directories: Iterable[Path], *, source: SkillSource) -> list[SkillSpec]:
    """Every skill found in the given directories that exist; first directory wins a name."""
    specs: list[SkillSpec] = []
    seen: set[str] = set()
    for directory in directories:
        directory = directory.expanduser()
        if not directory.is_dir():
            continue
        for child in sorted(directory.iterdir()):
            if not (child.is_dir() and (child / "SKILL.md").is_file()):
                continue
            spec = SkillSpec.from_path(child, source="bundled" if directory == BUNDLED_DIR else source)
            if spec.name not in seen:
                seen.add(spec.name)
                specs.append(spec)
    return specs


def resolve_skills(
    provided_paths: Iterable[Path] = (),
    *,
    user: bool = False,
    project: bool = False,
    provided_specs: Iterable[SkillSpec] = (),
) -> list[SkillSpec]:
    """Explicitly provided skills (duplicate names raise), then with ``user`` / ``project``
    every skill from USER_SKILL_DIRS / PROJECT_SKILL_DIRS whose name is not already taken."""
    specs: list[SkillSpec] = []
    seen: set[str] = set()
    provided = [s for p in provided_paths for s in scan_skills(p)] + list(provided_specs)
    for spec in provided:
        if spec.name in seen:
            raise SkillError(f"duplicate skill name {spec.name!r}")
        seen.add(spec.name)
        specs.append(spec)

    for enabled, dirs, source in (
        (user, USER_SKILL_DIRS, "user"),
        (project, PROJECT_SKILL_DIRS, "project"),
    ):
        if enabled:
            for spec in skills_in_dirs(dirs, source=source):  # type: ignore
                if spec.name not in seen:
                    seen.add(spec.name)
                    specs.append(spec)
    return specs


def install_skills(specs: Iterable[SkillSpec], skills_root: Path) -> list[Path]:
    skills_root.mkdir(parents=True, exist_ok=True)
    return [spec.install(skills_root) for spec in specs]
