"""Registry consistency: one source of truth, and it must agree with reality.

``shared/registry.py`` is the single machine-readable skill registry. These tests
fail if any parallel registry, the behavioural allowlist, the fail-closed
publisher, or the packaging surfaces drift away from it.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pydantic
import pytest

from shared import config_check, membrane, registry
from shared.events import EventType, create_event
from shared.state_store import StateStore, publish_event
from shared.validators import MessageType, SkillMessage

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_skill_sets_agree() -> None:
    skills = set(registry.SKILLS)
    assert skills == set(membrane.SKILL_MEMBRANES) - {registry.SYSTEM_SKILL}
    assert skills == set(config_check.SKILL_PROVIDER_VARS)
    assert skills == set(config_check.DEFAULT_CAPABILITY)
    assert skills == set(registry.CORE_CAPABILITY)
    assert skills == set(registry.ICONS)
    assert skills == set(registry.DISPLAY_NAMES)


@pytest.mark.parametrize("skill", registry.SKILLS)
def test_allowlist_accepts_registered_skill(skill: str) -> None:
    message = SkillMessage(
        source_skill=skill,
        target_skill=registry.SYSTEM_SKILL,
        message_type=MessageType.EVENT,
    )
    assert message.source_skill == skill


def test_allowlist_rejects_unknown_skill() -> None:
    with pytest.raises(pydantic.ValidationError):
        SkillMessage(
            source_skill="not-a-skill",
            target_skill=registry.SYSTEM_SKILL,
            message_type=MessageType.EVENT,
        )


def test_publish_rejects_skill_without_membrane(tmp_path: Path) -> None:
    event = create_event(
        event_type=EventType.ACTION_COMPLETED,
        source_skill="not-a-skill",
        payload={},
    )
    assert publish_event(event, store=StateStore(tmp_path / "state.db")) is False


def test_publish_accepts_system_feedback(tmp_path: Path) -> None:
    event = create_event(
        event_type=EventType.FEEDBACK_USEFUL,
        source_skill=registry.SYSTEM_SKILL,
        payload={},
    )
    assert publish_event(event, store=StateStore(tmp_path / "state.db")) is True


def test_pyproject_testpaths_cover_every_skill() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    testpaths = data["tool"]["pytest"]["ini_options"]["testpaths"]
    for skill in registry.SKILLS:
        assert any(entry == skill or entry.startswith(f"{skill}/") for entry in testpaths), skill


def test_marketplace_plugins_match_registry() -> None:
    data = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert {plugin["name"] for plugin in data["plugins"]} == set(registry.SKILLS)


def test_jekyll_config_excludes_every_skill_scripts_dir() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "_config.yml").read_text(encoding="utf-8").splitlines()
    ]
    for skill in registry.SKILLS:
        assert f"- {skill}/scripts/" in lines, skill


def test_neutral_arm_a_leak_pattern_covers_every_skill() -> None:
    text = (REPO_ROOT / "docs" / "benchmark" / "decisive" / "run_neutral_arm_a.sh").read_text(
        encoding="utf-8"
    )
    match = re.search(r"^LEAK_PAT='([^']*)'", text, re.MULTILINE)
    assert match, "LEAK_PAT assignment not found"
    for skill in registry.SKILLS:
        assert skill in match.group(1), skill
