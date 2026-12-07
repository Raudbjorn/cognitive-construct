"""Four-pass symbolic validation engine for Toulmin argument graphs.

This is the irreducible core of the Rhetoric skill — the thing an LLM
cannot do internally. Pure functions, no LLM calls, deterministic output.

Pass 1: Structural completeness (are all required nodes present?)
Pass 2: Inferential type validation (is each reasoning step sound?)
Pass 3: Cross-reference integrity (does the argument ignore known evidence?)
Pass 4: Qualifier calibration (does claim strength match evidence strength?)
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from toulmin.models import (
    Confidence,
    DataStrength,
    Flag,
    FlagCategory,
    FlagSeverity,
    InferenceType,
    QualifierCalibration,
    RebuttalSeverity,
    StructuralCompleteness,
    ValidationResult,
    ValidationStatus,
)

if TYPE_CHECKING:
    from toulmin.models import ArgumentGraph

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known deductive forms (pattern matching on formalization strings)
# ---------------------------------------------------------------------------

# These regex patterns match common logical form annotations.
# The formalization field is free-text, so we look for structural markers.

_VALID_DEDUCTIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Match both orderings: "A, A→B ⊢ B" and "A→B, A ⊢ B"
    ("modus_ponens", re.compile(r"^A,\s*A\s*→\s*B\s*⊢\s*B$|^A\s*→\s*B,\s*A\s*⊢\s*B$")),
    ("modus_tollens", re.compile(r"^¬B,\s*A\s*→\s*B\s*⊢\s*¬A$|^A\s*→\s*B,\s*¬B\s*⊢\s*¬A$")),
    ("hypothetical_syllogism", re.compile(r"^A\s*→\s*B,\s*B\s*→\s*C\s*⊢\s*A\s*→\s*C$")),
    ("disjunctive_syllogism", re.compile(r"^A\s*∨\s*B,\s*¬A\s*⊢\s*B$|^A\s*∨\s*B,\s*¬B\s*⊢\s*A$")),
]

_INVALID_DEDUCTIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("affirming_consequent", re.compile(r"^B,\s*A\s*→\s*B\s*⊢\s*A$|^A\s*→\s*B,\s*B\s*⊢\s*A$")),
    ("denying_antecedent", re.compile(r"^¬A,\s*A\s*→\s*B\s*⊢\s*¬B$|^A\s*→\s*B,\s*¬A\s*⊢\s*¬B$")),
]

_LOGIC_ATOM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _canonicalize_formalization(raw: str) -> str:
    """Normalize ASCII/Unicode logical operators and alpha-rename atoms to A/B/C.

    Examples:
        "P -> Q, P |- Q"              -> "A → B, A ⊢ B"
        "Linux -> SSH, SSH |- Linux"  -> "A → B, B ⊢ A"
        "~B, A => B |- !A"            -> "¬B, A → B ⊢ ¬A"
    """
    text = raw.strip()
    # Normalize operators
    text = text.replace("=>", "→").replace("->", "→")
    text = text.replace("|-", "⊢").replace("therefore", "⊢")
    text = re.sub(r"[~!]", "¬", text)
    text = re.sub(r"\s+(?:or|\|)\s+", " ∨ ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*∨\s*", " ∨ ", text)
    text = re.sub(r"\s*→\s*", " → ", text)
    text = re.sub(r"\s*⊢\s*", " ⊢ ", text)
    text = re.sub(r"¬\s+", "¬", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    text = " ".join(text.split())

    # Alpha-rename proposition identifiers based on implication/disjunction order
    # Prefer assigning antecedent of A → B to A and consequent to B so both
    # "B, A→B ⊢ A" and "SSH, Linux→SSH ⊢ Linux" canonicalize consistently.
    atoms_in_order: list[str] = []
    imp_match = re.search(r"([A-Za-z][A-Za-z0-9_]*)\s*→\s*([A-Za-z][A-Za-z0-9_]*)", text)
    if imp_match:
        for atom in (imp_match.group(1), imp_match.group(2)):
            if atom not in atoms_in_order:
                atoms_in_order.append(atom)
    for m in _LOGIC_ATOM_RE.finditer(text):
        atom = m.group(0)
        if atom not in atoms_in_order:
            atoms_in_order.append(atom)

    canonical_names = ["A", "B", "C", "D", "E"]
    mapping = {
        atom: canonical_names[i]
        for i, atom in enumerate(atoms_in_order[: len(canonical_names)])
    }
    if not mapping:
        return text

    return _LOGIC_ATOM_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)

# ---------------------------------------------------------------------------
# Inductive heuristics
# ---------------------------------------------------------------------------

# Keywords that suggest universal/unhedged claims
_UNIVERSAL_MARKERS = re.compile(
    r"\b(all|every|always|never|none|no one|everyone|everything)\b",
    re.IGNORECASE,
)

# Keywords that suggest anecdotal evidence
_ANECDOTAL_MARKERS = re.compile(
    r"\b(blog post|tweet|anecdote|one person|I heard|someone said|a friend)\b",
    re.IGNORECASE,
)

# Keywords suggesting temporal-causal confusion
_TEMPORAL_CAUSAL_MARKERS = re.compile(
    r"\b(after|since|following|then|subsequently|led to|caused)\b",
    re.IGNORECASE,
)

# Sample size extraction (crude but functional for PoC)
_SAMPLE_SIZE_PATTERN = re.compile(r"n\s*=\s*(\d+)|(\d+)\s*(users?|people|respondents|surveyed)")


def _extract_sample_size(text: str) -> int | None:
    """Try to extract a numeric sample size from evidence text."""
    match = _SAMPLE_SIZE_PATTERN.search(text)
    if not match:
        return None
    # n=X form or "X users" form
    return int(match.group(1) or match.group(2))


# ---------------------------------------------------------------------------
# Evidence strength → recommended confidence mapping
# ---------------------------------------------------------------------------

_EVIDENCE_CONFIDENCE_MAP: dict[tuple[InferenceType, DataStrength], Confidence] = {
    # Deductive — if valid, strength comes from form, not data
    (InferenceType.DEDUCTIVE, DataStrength.STRONG): Confidence.CERTAIN,
    (InferenceType.DEDUCTIVE, DataStrength.MODERATE): Confidence.CERTAIN,
    (InferenceType.DEDUCTIVE, DataStrength.WEAK): Confidence.PROBABLE,
    (InferenceType.DEDUCTIVE, DataStrength.ANECDOTAL): Confidence.PLAUSIBLE,
    # Inductive
    (InferenceType.INDUCTIVE, DataStrength.STRONG): Confidence.PROBABLE,
    (InferenceType.INDUCTIVE, DataStrength.MODERATE): Confidence.PLAUSIBLE,
    (InferenceType.INDUCTIVE, DataStrength.WEAK): Confidence.POSSIBLE,
    (InferenceType.INDUCTIVE, DataStrength.ANECDOTAL): Confidence.SPECULATIVE,
    # Abductive
    (InferenceType.ABDUCTIVE, DataStrength.STRONG): Confidence.PLAUSIBLE,
    (InferenceType.ABDUCTIVE, DataStrength.MODERATE): Confidence.PLAUSIBLE,
    (InferenceType.ABDUCTIVE, DataStrength.WEAK): Confidence.POSSIBLE,
    (InferenceType.ABDUCTIVE, DataStrength.ANECDOTAL): Confidence.SPECULATIVE,
    # Analogical — inherently weaker
    (InferenceType.ANALOGICAL, DataStrength.STRONG): Confidence.PLAUSIBLE,
    (InferenceType.ANALOGICAL, DataStrength.MODERATE): Confidence.POSSIBLE,
    (InferenceType.ANALOGICAL, DataStrength.WEAK): Confidence.SPECULATIVE,
    (InferenceType.ANALOGICAL, DataStrength.ANECDOTAL): Confidence.SPECULATIVE,
}


def _recommended_confidence(inference_type: InferenceType, evidence: DataStrength) -> Confidence:
    """Map (inference_type, weakest_evidence) → maximum justified confidence."""
    return _EVIDENCE_CONFIDENCE_MAP.get(
        (inference_type, evidence),
        Confidence.SPECULATIVE,  # fallback: assume weakest
    )


# ---------------------------------------------------------------------------
# Pass 1: Structural completeness
# ---------------------------------------------------------------------------


def _pass_structural(graph: ArgumentGraph) -> tuple[StructuralCompleteness, list[Flag]]:
    """Check that all required and recommended nodes exist."""
    flags: list[Flag] = []
    sc = StructuralCompleteness()

    # Required nodes
    sc.has_claim = bool(graph.claim and graph.claim.text.strip())
    sc.has_data = bool(graph.data and all(d.text.strip() for d in graph.data))
    sc.has_warrant = bool(graph.warrant and graph.warrant.text.strip())

    for field, present in [("claim", sc.has_claim), ("data", sc.has_data), ("warrant", sc.has_warrant)]:
        if not present:
            sc.missing.append(field)
            flags.append(Flag(
                type="missing_required",
                severity=FlagSeverity.CRITICAL,
                location=field,
                description=f"Required node '{field}' is missing or empty",
                remediation=f"Provide a valid {field} before the argument can be validated",
                category=FlagCategory.STRUCTURAL,
            ))

    # Recommended nodes
    sc.has_backing = graph.backing is not None and bool(graph.backing.text.strip())
    sc.has_qualifier = graph.qualifier is not None and bool(graph.qualifier.text.strip())
    sc.has_rebuttals = bool(graph.rebuttals)

    if not sc.has_backing:
        sc.missing.append("backing")
        flags.append(Flag(
            type="missing_backing",
            severity=FlagSeverity.WARNING,
            location="backing",
            description="Warrant has no backing — the bridge is unsupported",
            remediation="Add evidence or authority that supports the warrant itself",
            category=FlagCategory.STRUCTURAL,
        ))

    if not sc.has_qualifier:
        sc.missing.append("qualifier")
        flags.append(Flag(
            type="missing_qualifier",
            severity=FlagSeverity.WARNING,
            location="qualifier",
            description="Claim has no qualifier — strength is unstated",
            remediation="Add a qualifier indicating how strongly the claim should be stated",
            category=FlagCategory.STRUCTURAL,
        ))

    if not sc.has_rebuttals:
        sc.missing.append("rebuttals")
        flags.append(Flag(
            type="missing_rebuttals",
            severity=FlagSeverity.WARNING,
            location="rebuttals",
            description="No counterarguments considered",
            remediation="Address at least one potential objection to strengthen the argument",
            category=FlagCategory.STRUCTURAL,
        ))

    # Implicit warrant is higher risk
    if sc.has_warrant and not graph.warrant.explicit:
        flags.append(Flag(
            type="implicit_warrant",
            severity=FlagSeverity.WARNING,
            location="warrant",
            description="Warrant is implicit (reconstructed, not stated) — higher risk of invalid bridge",
            remediation="Consider making the warrant explicit to reduce ambiguity",
            category=FlagCategory.STRUCTURAL,
        ))

    return sc, flags


# ---------------------------------------------------------------------------
# Pass 2: Inferential type validation
# ---------------------------------------------------------------------------


def _pass_inferential(graph: ArgumentGraph) -> list[Flag]:
    """Validate the warrant's inferential step based on its type."""
    flags: list[Flag] = []
    w = graph.warrant

    if w.inference_type == InferenceType.DEDUCTIVE:
        flags.extend(_validate_deductive(graph))
    elif w.inference_type == InferenceType.INDUCTIVE:
        flags.extend(_validate_inductive(graph))
    elif w.inference_type == InferenceType.ABDUCTIVE:
        flags.extend(_validate_abductive(graph))
    elif w.inference_type == InferenceType.ANALOGICAL:
        flags.extend(_validate_analogical(graph))

    flags.extend(_validate_rebuttal_grounding(graph))

    return flags


def compute_grounded_extension(
    arguments: set[str],
    attacks: set[tuple[str, str]],
) -> set[str]:
    """Compute the defended set of an argumentation framework (pure stdlib).

    An argument is *defended* when every argument attacking it is itself
    attacked by an already-defended argument. This is the two-level defence
    operator: it is deliberately stricter than Dung's textbook grounded
    extension (where only direct attackers matter), so that a rebuttal which
    has been answered stops counting against the claim while an unanswered
    one still defeats it.
    """
    attackers: dict[str, set[str]] = {a: set() for a in arguments}
    for src, dst in attacks:
        if src in arguments and dst in arguments:
            attackers[dst].add(src)

    accepted: set[str] = set()
    while True:
        nxt = {
            a for a in arguments
            if all(any(d in accepted for d in attackers[b]) for b in attackers[a])
        }
        if nxt == accepted:
            return accepted
        accepted = nxt


def _validate_rebuttal_grounding(graph: ArgumentGraph) -> list[Flag]:
    """Flag a claim defeated by unanswered critical/significant rebuttals.

    Only rebuttals that carry real weight (CRITICAL or SIGNIFICANT) are
    modelled. A rebuttal that was addressed with an actual response defends
    the claim; one that was left unanswered defeats it.
    """
    arguments: set[str] = {"claim"}
    attacks: set[tuple[str, str]] = set()
    unanswered: list[str] = []

    for reb in graph.rebuttals:
        if reb.severity not in (RebuttalSeverity.CRITICAL, RebuttalSeverity.SIGNIFICANT):
            continue
        arguments.add(reb.id)
        attacks.add((reb.id, "claim"))
        if reb.addressed and (reb.response or "").strip():
            response_id = f"resp:{reb.id}"
            arguments.add(response_id)
            attacks.add((response_id, reb.id))
        else:
            unanswered.append(reb.id)

    if not unanswered:
        return []

    grounded = compute_grounded_extension(arguments, attacks)
    if "claim" in grounded:
        return []

    is_critical = any(
        r.severity == RebuttalSeverity.CRITICAL and r.id in unanswered
        for r in graph.rebuttals
    )
    return [
        Flag(
            type="claim_defeated_in_grounded_extension",
            severity=FlagSeverity.CRITICAL if is_critical else FlagSeverity.WARNING,
            location="rebuttals",
            description=(
                f"Claim is defeated in the grounded extension by unaddressed "
                f"rebuttal(s): {', '.join(unanswered)}"
            ),
            remediation="Address or refute each critical/significant rebuttal with an explicit response",
            category=FlagCategory.INTEGRITY,
        )
    ]


def _validate_deductive(graph: ArgumentGraph) -> list[Flag]:
    """Check deductive arguments against known valid/invalid syllogistic forms."""
    flags: list[Flag] = []
    formalization = graph.warrant.formalization or ""

    if not formalization.strip():
        flags.append(Flag(
            type="missing_formalization",
            severity=FlagSeverity.WARNING,
            location="warrant.formalization",
            description="Deductive warrant has no logical formalization — cannot verify form",
            remediation="Provide a logical form (e.g. 'A, A→B ⊢ B') for mechanical verification",
            category=FlagCategory.DEDUCTIVE,
        ))
        return flags

    canonical = _canonicalize_formalization(formalization)

    # Check invalid forms first (they're more dangerous to miss)
    for name, pattern in _INVALID_DEDUCTIVE_PATTERNS:
        if pattern.search(canonical):
            flags.append(Flag(
                type=name,
                severity=FlagSeverity.CRITICAL,
                location="warrant",
                description=f"Deductive form matches known fallacy: {name}",
                remediation=f"This is a formal fallacy ({name}). The conclusion does not follow from the premises.",
                category=FlagCategory.DEDUCTIVE,
            ))
            return flags  # early return: one formal fallacy is enough

    # Check valid forms
    for name, pattern in _VALID_DEDUCTIVE_PATTERNS:
        if pattern.search(canonical):
            logger.info("Deductive form validated as %s", name)
            return flags  # valid, no flags

    # No pattern matched
    flags.append(Flag(
        type="unrecognized_deductive_form",
        severity=FlagSeverity.WARNING,
        location="warrant",
        description=f"Deductive form '{formalization}' not recognized — verify manually",
        remediation="Ensure the logical form follows a valid syllogistic pattern",
        category=FlagCategory.DEDUCTIVE,
    ))

    return flags


def _validate_inductive(graph: ArgumentGraph) -> list[Flag]:
    """Check inductive arguments for known failure modes."""
    flags: list[Flag] = []
    claim_text = graph.claim.text.lower()
    claim_scope = graph.claim.scope

    for datum in graph.data:
        text = datum.text

        # Hasty generalization: small sample + broad claim
        sample_size = _extract_sample_size(text)
        if sample_size is not None and sample_size < 30 and claim_scope.value in ("universal", "general"):
            flags.append(Flag(
                type="hasty_generalization",
                severity=FlagSeverity.CRITICAL,
                location=datum.id,
                description=f"Sample size n={sample_size} is too small for {claim_scope.value} claim",
                remediation="Either narrow claim scope to 'particular' or strengthen evidence (n≥30 for general claims)",
                category=FlagCategory.INDUCTIVE,
            ))
        # Also flag when evidence is anecdotal/weak with broad claims, even without
        # an extractable sample size
        elif (
            sample_size is None
            and datum.strength.rank <= DataStrength.WEAK.rank
            and claim_scope.value in ("universal", "general")
        ):
            flags.append(Flag(
                type="hasty_generalization",
                severity=FlagSeverity.CRITICAL,
                location=datum.id,
                description=f"{datum.strength.value.title()} evidence cannot support a {claim_scope.value} claim",
                remediation="Either narrow claim scope to 'particular' or provide systematic evidence",
                category=FlagCategory.INDUCTIVE,
            ))

        # Anecdotal evidence + strong claim
        if datum.strength.value == "anecdotal" and _UNIVERSAL_MARKERS.search(claim_text):
            flags.append(Flag(
                type="anecdotal_overclaim",
                severity=FlagSeverity.CRITICAL,
                location=datum.id,
                description="Universal claim based on anecdotal evidence",
                remediation="Downgrade claim scope or replace anecdotal evidence with systematic data",
                category=FlagCategory.INDUCTIVE,
            ))

        # Check for selection/survivorship bias signals
        if _ANECDOTAL_MARKERS.search(text) and datum.strength.value != "anecdotal":
            flags.append(Flag(
                type="misclassified_evidence",
                severity=FlagSeverity.WARNING,
                location=datum.id,
                description="Evidence text contains anecdotal markers but is classified as stronger",
                remediation=f"Consider reclassifying evidence strength from '{datum.strength.value}' to 'anecdotal'",
                category=FlagCategory.INDUCTIVE,
            ))

    # Temporal-causal confusion in warrant
    warrant_text = graph.warrant.text.lower()
    if _TEMPORAL_CAUSAL_MARKERS.search(warrant_text) and "cause" in claim_text:
        flags.append(Flag(
            type="false_cause",
            severity=FlagSeverity.WARNING,
            location="warrant",
            description="Warrant uses temporal language for a causal claim — post hoc risk",
            remediation="Provide a mechanism or controlled evidence, not just temporal sequence",
            category=FlagCategory.INDUCTIVE,
        ))

    return flags


def _validate_abductive(graph: ArgumentGraph) -> list[Flag]:
    """Check abductive arguments for explanatory completeness."""
    flags: list[Flag] = []

    # Single explanation: no alternative hypotheses considered
    has_alternative_rebuttal = any(
        "alternative" in r.text.lower() or "other explanation" in r.text.lower()
        for r in graph.rebuttals
    )
    if not has_alternative_rebuttal:
        flags.append(Flag(
            type="single_explanation",
            severity=FlagSeverity.WARNING,
            location="rebuttals",
            description="Abductive argument considers no alternative explanations",
            remediation="Address at least one competing hypothesis in rebuttals",
            category=FlagCategory.ABDUCTIVE,
        ))

    return flags


def _validate_analogical(graph: ArgumentGraph) -> list[Flag]:
    """Check analogical arguments for structural vs surface similarity."""
    flags: list[Flag] = []

    # Surface similarity markers in warrant
    surface_markers = re.compile(
        r"\b(looks? like|similar to|reminds? me of|resembles?)\b",
        re.IGNORECASE,
    )
    structural_markers = re.compile(
        r"\b(functions? as|same mechanism|structurally|operates? like|same role)\b",
        re.IGNORECASE,
    )

    warrant_text = graph.warrant.text
    has_surface = bool(surface_markers.search(warrant_text))
    has_structural = bool(structural_markers.search(warrant_text))

    if has_surface and not has_structural:
        flags.append(Flag(
            type="surface_analogy",
            severity=FlagSeverity.WARNING,
            location="warrant",
            description="Analogical warrant references surface similarity without structural mapping",
            remediation="Identify the causal/functional relationship that is shared, not just appearance",
            category=FlagCategory.ANALOGICAL,
        ))

    return flags


# ---------------------------------------------------------------------------
# Pass 3: Cross-reference integrity
# ---------------------------------------------------------------------------


_XREF_STOPWORDS = frozenset({
    "the", "and", "for", "are", "but", "not", "with", "that", "this", "from",
    "have", "has", "was", "were", "can", "will", "more", "than", "into", "about",
})


def _evidence_matches(evidence: str, candidate_texts: list[str]) -> bool:
    """Check whether evidence is addressed by any candidate text.

    Uses exact substring match first, then Model2Vec cosine similarity (>= 0.62)
    when available, and falls back to salient-token overlap (>= 0.45).
    """
    ev_lower = evidence.lower().strip()
    if not ev_lower or not candidate_texts:
        return False

    for cand in candidate_texts:
        if ev_lower in cand.lower():
            return True

    # Semantic similarity via shared.embeddings (Model2Vec) if available
    try:
        from shared.embeddings import cosine_similarity, encode

        vecs = encode([evidence, *candidate_texts])
        if vecs is not None:
            sims = cosine_similarity(vecs[0], vecs[1:])
            if float(sims.max()) >= 0.62:
                return True
    except Exception:
        pass

    # Salient token overlap fallback (handles paraphrases without model2vec)
    ev_tokens = {
        w for w in re.findall(r"[a-z0-9]+", ev_lower)
        if len(w) >= 4 and w not in _XREF_STOPWORDS
    }
    if not ev_tokens:
        return False

    for cand in candidate_texts:
        cand_tokens = {
            w for w in re.findall(r"[a-z0-9]+", cand.lower())
            if len(w) >= 4 and w not in _XREF_STOPWORDS
        }
        overlap = len(ev_tokens & cand_tokens) / len(ev_tokens)
        if overlap >= 0.45:
            return True

    return False


def _pass_crossref(
    graph: ArgumentGraph,
    known_contradictions: list[str] | None = None,
    known_support: list[str] | None = None,
) -> list[Flag]:
    """Check the argument against externally-known evidence."""
    flags: list[Flag] = []

    rebuttal_texts = [
        f"{r.text} {r.response or ''}".strip() for r in graph.rebuttals
    ]
    data_texts = [d.text for d in graph.data]

    for contradiction in (known_contradictions or []):
        if not _evidence_matches(contradiction, rebuttal_texts):
            flags.append(Flag(
                type="incomplete_rebuttal",
                severity=FlagSeverity.CRITICAL,
                location="rebuttals",
                description=f"Known contradicting evidence not addressed: '{contradiction[:80]}...'",
                remediation="Add a rebuttal that addresses this contradicting evidence",
                category=FlagCategory.INTEGRITY,
            ))

    for support in (known_support or []):
        if not _evidence_matches(support, data_texts):
            flags.append(Flag(
                type="unused_support",
                severity=FlagSeverity.INFO,
                location="data",
                description=f"Additional supporting evidence available: '{support[:80]}...'",
                remediation="Consider including this evidence to strengthen the argument",
                category=FlagCategory.INTEGRITY,
            ))

    return flags


# ---------------------------------------------------------------------------
# Pass 4: Qualifier calibration
# ---------------------------------------------------------------------------


def _pass_calibration(graph: ArgumentGraph) -> tuple[QualifierCalibration | None, list[Flag]]:
    """Ensure claim strength matches evidence strength."""
    flags: list[Flag] = []

    if not graph.qualifier:
        return None, flags

    # Weakest evidence determines the chain's strength
    weakest = min(graph.data, key=lambda d: d.strength.rank)
    recommended = _recommended_confidence(graph.warrant.inference_type, weakest.strength)
    current = graph.qualifier.strength

    cal = QualifierCalibration(
        current=current,
        recommended=recommended,
        calibrated=False,
    )

    if current > recommended:
        gap = current.rank - recommended.rank
        severity = FlagSeverity.CRITICAL if gap >= 2 else FlagSeverity.WARNING
        flags.append(Flag(
            type="overclaim",
            severity=severity,
            location="qualifier",
            description=(
                f"Qualifier '{current.value}' is stronger than evidence supports "
                f"(recommended: '{recommended.value}')"
            ),
            remediation=f"Adjust qualifier from '{current.value}' to '{recommended.value}'",
            category=FlagCategory.CALIBRATION,
        ))
    elif current < recommended and (recommended.rank - current.rank) >= 2:
        flags.append(Flag(
            type="underclaim",
            severity=FlagSeverity.INFO,
            location="qualifier",
            description=(
                f"Qualifier '{current.value}' is weaker than evidence supports "
                f"(evidence justifies '{recommended.value}')"
            ),
            remediation=f"Evidence supports upgrading qualifier to '{recommended.value}'",
            category=FlagCategory.CALIBRATION,
        ))
    else:
        cal.calibrated = True

    return cal, flags


# ---------------------------------------------------------------------------
# The full validation pipeline
# ---------------------------------------------------------------------------


def validate(
    graph: ArgumentGraph,
    *,
    known_contradictions: list[str] | None = None,
    known_support: list[str] | None = None,
) -> ValidationResult:
    """Run all four validation passes on an argument graph.

    Returns a deterministic ValidationResult for the same input.
    This function is pure — no side effects, no LLM calls.
    """
    all_flags: list[Flag] = []

    # Pass 1: Structural completeness
    structural, struct_flags = _pass_structural(graph)
    all_flags.extend(struct_flags)

    # If structurally incomplete (missing required nodes), stop early
    has_critical_structural = any(
        f.severity == FlagSeverity.CRITICAL for f in struct_flags
    )
    if has_critical_structural:
        return ValidationResult(
            graph_id=graph.id,
            status=ValidationStatus.INVALID,
            structural=structural,
            flags=all_flags,
        )

    # Pass 2: Inferential type validation
    inf_flags = _pass_inferential(graph)
    all_flags.extend(inf_flags)

    # Pass 3: Cross-reference integrity
    xref_flags = _pass_crossref(graph, known_contradictions, known_support)
    all_flags.extend(xref_flags)

    # Pass 4: Qualifier calibration
    calibration, cal_flags = _pass_calibration(graph)
    all_flags.extend(cal_flags)

    # Determine overall status
    has_critical = any(f.severity == FlagSeverity.CRITICAL for f in all_flags)
    has_invalid_deductive = any(f.type in ("affirming_consequent", "denying_antecedent") for f in all_flags)
    has_warnings = any(f.severity == FlagSeverity.WARNING for f in all_flags)

    if has_invalid_deductive:
        status = ValidationStatus.INVALID
    elif has_critical or has_warnings:
        status = ValidationStatus.FLAGGED
    else:
        status = ValidationStatus.VALID

    result = ValidationResult(
        graph_id=graph.id,
        status=status,
        structural=structural,
        flags=all_flags,
        qualifier_calibration=calibration,
    )

    logger.info(
        "Validation complete: graph=%s status=%s flags=%d critical=%d",
        graph.id,
        status.value,
        len(all_flags),
        len(result.critical_flags),
    )

    return result
