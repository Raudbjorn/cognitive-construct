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
# An empty parameter set aborts the whole suite at collection time, so fall back
# to a single sentinel that skips instead (e.g. when running against an
# installed package where the markdown manifests are not distributed).
_CASES = _SKILL_FILES or [None]
_EXPECTED_SKILL_DIRS = {"encyclopedia", "inland-empire", "rhetoric", "volition"}


def test_repo_contains_skill_manifests() -> None:
    if not _SKILL_FILES:
        pytest.skip("no */SKILL.md manifests found (running against an installed package?)")
    assert _EXPECTED_SKILL_DIRS <= {p.parent.name for p in _SKILL_FILES}


@pytest.mark.parametrize(
    "skill_md",
    _CASES,
    ids=lambda p: p.parent.name if p is not None else "no-skill-manifests",
)
def test_skill_frontmatter_parses_and_matches_directory(skill_md: Path | None) -> None:
    if skill_md is None:
        pytest.skip("no */SKILL.md found (running against an installed package?)")
    meta = SkillMetadata.parse_md(skill_md.read_text(encoding="utf-8"))
    assert meta.name == skill_md.parent.name
    assert meta.description
    assert meta.version
    assert meta.dependencies is None or all(isinstance(d, str) for d in meta.dependencies)
    assert meta.optional_dependencies is None or all(
        isinstance(d, str) for d in meta.optional_dependencies
    )
