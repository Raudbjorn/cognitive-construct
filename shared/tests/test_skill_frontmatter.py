"""Guard: every ``*/SKILL.md`` frontmatter must satisfy the ``SkillMetadata`` contract.

``shared.validators.SkillMetadata.parse_md`` is the in-repo consumer of SKILL.md
frontmatter. Nothing in the test suite used to exercise it against the shipped
skill manifests, so an invalid YAML line (or a ``dependencies`` value of the wrong
shape) could reach ``main`` unnoticed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from shared.validators import SkillMetadata

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SKILL_FILES = sorted(_REPO_ROOT.glob("*/SKILL.md"))


def test_repo_contains_skill_manifests() -> None:
    assert _SKILL_FILES, "expected at least one */SKILL.md at the repo root"


@pytest.mark.parametrize("skill_md", _SKILL_FILES, ids=lambda p: p.parent.name)
def test_skill_frontmatter_parses_and_matches_directory(skill_md: Path) -> None:
    meta = SkillMetadata.parse_md(skill_md.read_text(encoding="utf-8"))
    assert meta.name == skill_md.parent.name
    assert meta.description
    assert meta.version
    assert meta.dependencies is None or all(isinstance(d, str) for d in meta.dependencies)
