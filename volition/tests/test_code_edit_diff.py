"""Tests for the deterministic docstring diff preview in `volition.py`.

The preview must be a minimal, applicable patch: it may only touch the
located symbol's docstring, it must carry absolute line numbers in its hunk
header, and the result must still parse as Python.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

_scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
_repo_root = _scripts_dir.parent.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

sys.modules.setdefault("volition", type(sys)("volition"))
sys.modules["volition"].__path__ = [str(_scripts_dir.parent)]
sys.modules.setdefault("volition.scripts", type(sys)("volition.scripts"))
sys.modules["volition.scripts"].__path__ = [str(_scripts_dir)]


def _load(name: str, filename: str):
    fqn = f"volition.scripts.{name}"
    if fqn in sys.modules:
        return sys.modules[fqn]
    spec = importlib.util.spec_from_file_location(fqn, _scripts_dir / filename)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "volition.scripts"
    sys.modules[fqn] = mod
    spec.loader.exec_module(mod)
    return mod


_volition = _load("volition", "volition.py")
_docstring_diff = _volition._docstring_diff
_docstring_new_lines = _volition._docstring_new_lines

SAMPLE = '''"""Module docstring."""


class Thing:
    """Original class docstring."""

    def method(self) -> int:
        return 1


class NoDoc:
    def method(self) -> int:
        return 2


def top_level(x: int) -> int:
    return x
'''


def _location(lines: list[str], needle: str) -> dict:
    """Locate a definition the way the production locator does.

    `_locate_symbol_in_project` returns the AST node's real span, so the
    fixture must do the same rather than inventing one.
    """
    tree = ast.parse("\n".join(lines))
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == needle:
                return {
                    "file": "m.py",
                    "start_line": node.lineno,
                    "end_line": getattr(node, "end_lineno", node.lineno),
                    "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                }
    raise AssertionError(f"{needle} not found")


def _docstring_line(lines: list[str]) -> int:
    """1-based line number of the class docstring in SAMPLE."""
    for i, line in enumerate(lines):
        if "Original class docstring" in line:
            return i + 1
    raise AssertionError("docstring not found")


def _apply_unified_diff(original: list[str], diff: str) -> list[str]:
    """Apply a unified diff to `original` (stdlib only).

    Raises AssertionError if the hunk does not line up, which is exactly the
    failure mode a hunk header with relative line numbers produces.
    """
    out: list[str] = []
    idx = 0
    lines = diff.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("@@"):
            i += 1
            continue
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        assert m, f"malformed hunk header: {line}"
        start = int(m.group(1)) - 1
        assert 0 <= start <= len(original), f"hunk start {start} out of range"
        out.extend(original[idx:start])
        idx = start
        i += 1
        while i < len(lines) and not lines[i].startswith("@@"):
            body = lines[i]
            if body.startswith(" "):
                assert idx < len(original) and original[idx] == body[1:], (
                    f"context mismatch at line {idx + 1}: "
                    f"{original[idx]!r} != {body[1:]!r}"
                )
                out.append(body[1:])
                idx += 1
            elif body.startswith("-"):
                assert idx < len(original) and original[idx] == body[1:], (
                    f"removal mismatch at line {idx + 1}: "
                    f"{original[idx]!r} != {body[1:]!r}"
                )
                idx += 1
            elif body.startswith("+"):
                out.append(body[1:])
            i += 1
    out.extend(original[idx:])
    return out


class TestDocstringDiff:
    def test_replaces_an_existing_docstring_only(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        new_lines = _docstring_new_lines(lines, loc, "New class docstring")
        assert new_lines is not None
        changed = [(a, b) for a, b in zip(lines, new_lines) if a != b]
        assert changed == [
            ('    """Original class docstring."""', '    """New class docstring"""')
        ]
        assert len(new_lines) == len(lines)

    def test_result_still_parses_as_python(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        new_lines = _docstring_new_lines(lines, loc, "New class docstring")
        assert new_lines is not None
        ast.parse("\n".join(new_lines))

    def test_inserts_a_docstring_when_the_symbol_has_none(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "NoDoc")
        new_lines = _docstring_new_lines(lines, loc, "Fresh docstring")
        assert new_lines is not None
        assert '    """Fresh docstring"""' in new_lines
        # Inserted directly below the class header, above the first statement.
        idx = new_lines.index('    """Fresh docstring"""')
        assert new_lines[idx - 1].startswith("class NoDoc:")
        assert new_lines[idx + 1].strip().startswith("def method")
        ast.parse("\n".join(new_lines))

    def test_diff_header_carries_absolute_line_numbers(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        diff = _docstring_diff(lines, loc, "New class docstring", "m.py")
        assert diff is not None
        header = [ln for ln in diff.splitlines() if ln.startswith("@@")]
        assert len(header) == 1
        m = re.match(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@", header[0])
        assert m, header[0]
        start, count = int(m.group(1)), int(m.group(2))
        # Absolute: the hunk's first line is a real line of the file, and the
        # changed docstring line falls inside the hunk's line range.
        doc_line = _docstring_line(lines)
        assert start >= 1
        assert start <= doc_line <= start + count - 1
        assert start == max(1, doc_line - 3)

    def test_diff_touches_only_the_docstring_line(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        diff = _docstring_diff(lines, loc, "New class docstring", "m.py")
        assert diff is not None
        removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
        added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        assert removed == ['-    """Original class docstring."""']
        assert added == ['+    """New class docstring"""']

    def test_diff_matches_the_lines_it_reports(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        new_lines = _docstring_new_lines(lines, loc, "New class docstring")
        diff = _docstring_diff(lines, loc, "New class docstring", "m.py")
        assert new_lines is not None and diff is not None
        expected = "\n".join(
            difflib.unified_diff(
                lines, new_lines, fromfile="a/m.py", tofile="b/m.py", lineterm=""
            )
        )
        assert diff == expected

    def test_diff_applies_cleanly_to_the_original(self) -> None:
        """The patch must apply — a hunk with relative line numbers does not."""
        lines = SAMPLE.splitlines()
        loc = _location(lines, "Thing")
        new_lines = _docstring_new_lines(lines, loc, "New class docstring")
        diff = _docstring_diff(lines, loc, "New class docstring", "m.py")
        assert new_lines is not None and diff is not None
        applied = _apply_unified_diff(lines, diff)
        assert applied == new_lines
        ast.parse("\n".join(applied))

    def test_diff_applies_cleanly_when_the_symbol_has_no_docstring(self) -> None:
        lines = SAMPLE.splitlines()
        loc = _location(lines, "NoDoc")
        new_lines = _docstring_new_lines(lines, loc, "Fresh docstring")
        diff = _docstring_diff(lines, loc, "Fresh docstring", "m.py")
        assert new_lines is not None and diff is not None
        applied = _apply_unified_diff(lines, diff)
        assert applied == new_lines
        ast.parse("\n".join(applied))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
