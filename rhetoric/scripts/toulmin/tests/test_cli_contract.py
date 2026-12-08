"""Tests for rhetoric CLI script invocation and uniform JSON error contract."""

from __future__ import annotations

import asyncio
import json
import runpy
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
_CLI_PATH = _SCRIPTS_DIR / "toulmin" / "cli.py"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from toulmin.cli import run_plan, run_validate  # noqa: E402
from toulmin.decompose import ProviderConfig  # noqa: E402
from toulmin.engine import EngineError  # noqa: E402


class TestUniformJsonErrorContract:
    def test_plan_no_provider_emits_json_on_stdout_and_exits_78(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        args = Namespace(
            intent="PostgreSQL 16 improves performance",
            provider=None,
            model=None,
            json=False,
        )
        with patch("toulmin.cli.resolve_provider", return_value=None), pytest.raises(SystemExit) as exc:
            asyncio.run(run_plan(args))

        assert exc.value.code == 78
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert payload["command"] == "plan"
        assert payload["code"] == 78
        assert payload["error"] == "configuration_required"
        assert payload["skill"] == "rhetoric"

    def test_plan_engine_error_emits_json_on_stdout_and_exits_2(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        args = Namespace(
            intent="Test claim",
            provider=None,
            model=None,
            no_bridge=True,
            contradict=[],
            support=[],
            auto_crossref=False,
            audience_position="unknown",
            knowledge_level="unknown",
            pushbacks=0,
            agreements=0,
            questions=0,
            json=False,
        )
        fake_provider = ProviderConfig(
            name="openai",
            api_base="https://api.openai.com",
            api_key="dummy",
            model="gpt-4o-mini",
        )
        err = EngineError(stage="decomposition", message="transport error", details="timeout")
        with (
            patch("toulmin.cli.resolve_provider", return_value=fake_provider),
            patch("toulmin.cli.RhetoricEngine.plan", return_value=err),
            pytest.raises(SystemExit) as exc,
        ):
            asyncio.run(run_plan(args))
        assert exc.value.code == 2
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert payload["command"] == "plan"
        assert payload["code"] == 2
        assert payload["stage"] == "decomposition"

    def test_validate_missing_file_emits_json_on_stdout_and_exits_2(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = tmp_path / "does_not_exist.json"
        args = Namespace(file=str(missing), contradict=[], json=False)
        with pytest.raises(SystemExit) as exc:
            run_validate(args)

        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert payload["command"] == "validate"
        assert payload["code"] == 2
        assert "File not found" in payload["message"]

    def test_validate_malformed_graph_emits_json_on_stdout_and_exits_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text('{"claim": {"text": "missing fields"}}', encoding="utf-8")
        args = Namespace(file=str(bad), contradict=[], json=False)
        with pytest.raises(SystemExit) as exc:
            run_validate(args)

        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert captured.err == ""
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert payload["command"] == "validate"
        assert payload["code"] == 1
        assert "Invalid graph file" in payload["message"]

    def test_cli_py_runs_directly_as_script_without_pythonpath(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Executing toulmin/cli.py directly as __main__ must succeed without PYTHONPATH."""
        monkeypatch.setattr(sys, "argv", [str(_CLI_PATH), "demo", "--json"])
        # Remove rhetoric/scripts from sys.path AND purge cached toulmin* modules
        # from sys.modules so imports must resolve via the script's own bootstrap.
        clean_path = [p for p in sys.path if Path(p).resolve() != _SCRIPTS_DIR.resolve()]
        monkeypatch.setattr(sys, "path", clean_path)
        saved_toulmin = {
            k: v for k, v in sys.modules.items() if k == "toulmin" or k.startswith("toulmin.")
        }
        for k in list(saved_toulmin):
            sys.modules.pop(k, None)

        try:
            runpy.run_path(str(_CLI_PATH), run_name="__main__")
        finally:
            for k in [m for m in sys.modules if m == "toulmin" or m.startswith("toulmin.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved_toulmin)

        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["status"] == "success"
        assert payload["command"] == "demo"
        assert len(payload["results"]) >= 5
