"""Tests for the pure-Python grounded (defended) extension of Rhetoric Pass 2.

An unaddressed critical/significant rebuttal defeats the claim; a rebuttal
answered with an actual response does not. No LLM calls. Pure deterministic
logic.
"""

from __future__ import annotations

from toulmin.models import (
    ArgumentGraph,
    Backing,
    BackingSource,
    Claim,
    ClaimScope,
    Confidence,
    DataSource,
    DataStrength,
    Datum,
    FlagSeverity,
    InferenceType,
    Qualifier,
    Rebuttal,
    RebuttalSeverity,
    Warrant,
)
from toulmin.validate import compute_grounded_extension, validate


def _graph(rebuttals: list[Rebuttal]) -> ArgumentGraph:
    return ArgumentGraph(
        claim=Claim(text="Test claim", scope=ClaimScope.GENERAL, confidence=Confidence.PROBABLE),
        data=[Datum(text="Evidence", source=DataSource.ENCYCLOPEDIA, strength=DataStrength.STRONG)],
        warrant=Warrant(text="Test warrant", inference_type=InferenceType.INDUCTIVE),
        backing=Backing(text="Backing", source=BackingSource.EMPIRICAL_RESEARCH),
        qualifier=Qualifier(text="probably", strength=Confidence.PROBABLE),
        rebuttals=rebuttals,
    )


def _flags(rebuttals: list[Rebuttal]):
    return [f for f in validate(_graph(rebuttals)).flags
            if f.type == "claim_defeated_in_grounded_extension"]


class TestComputeGroundedExtension:
    def test_unattacked_argument_is_defended(self) -> None:
        assert compute_grounded_extension({"claim"}, set()) == {"claim"}

    def test_unanswered_attack_defeats(self) -> None:
        grounded = compute_grounded_extension({"claim", "r1"}, {("r1", "claim")})
        assert "claim" not in grounded

    def test_answered_attack_does_not_defeat(self) -> None:
        grounded = compute_grounded_extension(
            {"claim", "r1", "resp:r1"}, {("r1", "claim"), ("resp:r1", "r1")},
        )
        assert "claim" in grounded


class TestRebuttalGrounding:
    def test_unaddressed_critical_rebuttal_defeats_claim(self) -> None:
        flags = _flags([Rebuttal(text="Fatal flaw", severity=RebuttalSeverity.CRITICAL)])
        assert len(flags) == 1
        assert flags[0].severity == FlagSeverity.CRITICAL
        assert flags[0].location == "rebuttals"

    def test_addressed_critical_rebuttal_clears_flag(self) -> None:
        flags = _flags([
            Rebuttal(
                text="Fatal flaw",
                severity=RebuttalSeverity.CRITICAL,
                addressed=True,
                response="Mitigated by X",
            )
        ])
        assert flags == []

    def test_unaddressed_significant_rebuttal_is_warning(self) -> None:
        flags = _flags([Rebuttal(text="Concern", severity=RebuttalSeverity.SIGNIFICANT)])
        assert len(flags) == 1
        assert flags[0].severity == FlagSeverity.WARNING

    def test_minor_rebuttal_never_defeats(self) -> None:
        flags = _flags([Rebuttal(text="Trivial", severity=RebuttalSeverity.MINOR)])
        assert flags == []

    def test_no_rebuttals_never_defeats(self) -> None:
        assert _flags([]) == []

    def test_addressed_without_response_still_defeats(self) -> None:
        """Flagging a rebuttal as addressed without answering it is not an answer."""
        flags = _flags([
            Rebuttal(
                text="Fatal flaw",
                severity=RebuttalSeverity.CRITICAL,
                addressed=True,
                response="   ",
            )
        ])
        assert len(flags) == 1
