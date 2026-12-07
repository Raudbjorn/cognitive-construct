"""Opt-in SKILL.md Prototype Miner for Volition (AnyS1 — arXiv:2611.23751v1).

Scans sibling ``*/SKILL.md`` files across the Cognitive Construct repository
to derive enumerable System-1 ``IntentPrototype`` entries directly from skill
frontmatter and command headings rather than hardcoding every capability.

Enabled via ``VOLITION_MINE_SKILLS=1`` or called directly in tests/tooling.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    from .classify import IntentPrototype
except ImportError:
    from classify import IntentPrototype

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)
_FIELD_RE = re.compile(r"^(name|description):\s*(.+)$", re.MULTILINE)
_COMMAND_HEADING_RE = re.compile(r"^###\s+`?([a-zA-Z0-9_\-]+)", re.MULTILINE)
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "your",
    "use", "using", "via", "more", "than", "when", "skill", "tool", "command",
})


def _extract_keywords(name: str, description: str, commands: list[str]) -> tuple[str, ...]:
    tokens = re.findall(r"[a-z][a-z0-9_\-]{2,}", f"{name} {description} {' '.join(commands)}".lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    return tuple(seen[:12])


def mine_skill_prototypes(repo_root: Path | None = None) -> tuple[IntentPrototype, ...]:
    """Parse sibling ``*/SKILL.md`` documents into ``IntentPrototype`` objects."""
    root = repo_root or Path(__file__).resolve().parent.parent.parent
    prototypes: list[IntentPrototype] = []

    for skill_md in sorted(root.glob("*/SKILL.md")):
        if skill_md.parent.name == "volition":
            continue
        try:
            text = skill_md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        fm_match = _FRONTMATTER_RE.match(text)
        if not fm_match:
            continue
        fields = dict(_FIELD_RE.findall(fm_match.group(1)))
        name = fields.get("name", skill_md.parent.name).strip().strip("\"'")
        description = fields.get("description", "").strip().strip("\"'")
        commands = _COMMAND_HEADING_RE.findall(text)[:8]

        if not name or not description:
            continue

        handler_id = f"skill:{name}"
        proto_text = description
        if commands:
            proto_text = f"{description} Commands: {', '.join(commands)}"

        prototypes.append(
            IntentPrototype(
                handler=handler_id,
                prototype_text=proto_text,
                keywords=_extract_keywords(name, description, commands),
                risk_level="LOW",
                fallback_chain=("llm_call",),
                requires_confirmation=False,
            )
        )

    return tuple(prototypes)
