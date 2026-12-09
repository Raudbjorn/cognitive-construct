"""Intent Classification Engine for Volition.

Replaces keyword-counting _classify_intent() with a two-signal fusion system:
1. Embedding similarity (Model2Vec via shared.embeddings)
2. Keyword scoring (preserved from original)

Fused via shared.fusion.RRFEngine with optional feedback adjustment from
shared.feedback.FeedbackCollector.

See SPEC.md Section 3.3 for design rationale.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Ensure shared is importable
_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from shared.embeddings import ScoredItem, rank_by_relevance
from shared.fusion import RRFEngine, RRFConfig


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IntentPrototype:
    """Handler registration: describes what a handler does.

    Attributes:
        handler: Handler identifier (e.g. "code_edit", "llm_call").
        prototype_text: Natural-language description embedded at startup.
        keywords: Secondary signal keyword list.
        risk_level: LOW, MEDIUM, or HIGH.
        fallback_chain: Ordered list of fallback handler ids.
        requires_confirmation: Whether the handler always needs --confirm.
    """

    handler: str
    prototype_text: str
    keywords: tuple[str, ...] = ()
    risk_level: str = "LOW"
    fallback_chain: tuple[str, ...] = ()
    requires_confirmation: bool = False


@dataclass
class CandidateScore:
    """Per-handler classification scores."""

    handler: str
    embedding_score: float = 0.0
    keyword_score: float = 0.0
    fused_score: float = 0.0
    feedback_adjustment: float = 0.0


@dataclass
class ClassificationResult:
    """Full classification output with all candidates."""

    action: str
    candidates: list[CandidateScore] = field(default_factory=list)
    selected: str = "llm_call"
    confidence: float = 0.0
    above_threshold: bool = False
    feedback_adjustment: float = 0.0
    margin: float = 0.0  # top1 - top2 score gap (distribution sharpness)
    warnings: list[str] = field(default_factory=list)
    conformal_handler_set: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CompletenessAssessment:
    """MuddleBench (arXiv:2612.05041v1) 2x2 request assessment.

    Separates surface ambiguity (vague wording resolvable from context) from
    information completeness (missing decision-critical parameter where >=2
    legal values lead to incompatible outcomes).
    """

    handler: str
    surface_ambiguous: bool
    info_complete: bool
    missing_slots: tuple[str, ...] = ()
    question: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "handler": self.handler,
            "surface_ambiguous": self.surface_ambiguous,
            "info_complete": self.info_complete,
            "missing_slots": list(self.missing_slots),
            "question": self.question,
        }


# ---------------------------------------------------------------------------
# Prototype registry
# ---------------------------------------------------------------------------

DEFAULT_PROTOTYPES: tuple[IntentPrototype, ...] = (
    IntentPrototype(
        handler="code_edit",
        prototype_text=(
            "Edit, locate, refactor, modify, or fix source code symbols and "
            "files using AST symbol location and unified diff planning."
        ),
        keywords=(
            "refactor", "edit", "modify", "add", "remove", "fix",
            "update", "change", "rename", "extract", "implement",
            "rewrite", "improve", "secure",
        ),
        risk_level="MEDIUM",
        fallback_chain=(),
    ),
    IntentPrototype(
        handler="llm_call",
        prototype_text=(
            "Consult a large language model to explain, analyze, review, "
            "suggest improvements, answer questions, or provide advice "
            "about code, architecture, or development practices."
        ),
        keywords=(
            "explain", "analyze", "review", "suggest", "consult",
            "help", "advise", "summarize", "describe", "why",
            "how", "what",
        ),
        risk_level="LOW",
    ),
    IntentPrototype(
        handler="web_search",
        prototype_text=(
            "Search the web for documentation, tutorials, current "
            "information, news, API references, or solutions to "
            "programming problems and technical questions."
        ),
        keywords=(
            "search", "find", "lookup", "what is", "latest",
            "current", "news", "documentation", "docs", "tutorial",
        ),
        risk_level="LOW",
    ),
    IntentPrototype(
        handler="security",
        prototype_text=(
            "Perform security reconnaissance, vulnerability scanning, "
            "and internet-facing service enumeration using Shodan. "
            "Identify exposed services, open ports, and security risks."
        ),
        keywords=(
            "scan", "expose", "vulnerability", "shodan", "security",
            "recon", "port", "enumerate", "attack surface",
        ),
        risk_level="HIGH",
        requires_confirmation=True,
    ),
)


# ---------------------------------------------------------------------------
# Classification engine
# ---------------------------------------------------------------------------

# Configurable via environment
_CONFIDENCE_THRESHOLD = float(os.environ.get("VOLITION_CONFIDENCE_THRESHOLD", "0.65"))
_EMBEDDING_WEIGHT = float(os.environ.get("VOLITION_EMBEDDING_WEIGHT", "0.7"))
_KEYWORD_WEIGHT = float(os.environ.get("VOLITION_KEYWORD_WEIGHT", "0.3"))
_LEARNING_RATE = float(os.environ.get("VOLITION_LEARNING_RATE", "0.2"))


@lru_cache(maxsize=512)
def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Compile (and cache) a word-boundary pattern for a keyword.

    Word boundaries keep "docs" from matching "docstring", "add" from
    matching "address", and "fix" from matching "prefix".
    """
    return re.compile(rf"\b{re.escape(keyword.lower())}\b")


def _keyword_hits(action: str, prototype: IntentPrototype) -> int:
    """Count how many prototype keywords appear in the action (word-boundary)."""
    if not prototype.keywords:
        return 0
    action_lower = action.lower()
    return sum(1 for kw in prototype.keywords if _keyword_pattern(kw).search(action_lower))


def _keyword_score(action: str, prototype: IntentPrototype) -> float:
    """Compute fractional keyword overlap score."""
    if not prototype.keywords:
        return 0.0
    return _keyword_hits(action, prototype) / len(prototype.keywords)


def _get_feedback_scores() -> dict[str, float]:
    """Get handler feedback scores, loading persisted signals if needed."""
    try:
        from shared.feedback import FeedbackCollector

        collector = FeedbackCollector.get_instance()
        if hasattr(collector, "load_from_disk_sync"):
            collector.load_from_disk_sync()
        return collector.get_source_scores()
    except ImportError:
        return {}
    except Exception:
        logger.debug("Feedback score retrieval failed", exc_info=True)
        return {}


def detect_evidence_competition(
    untrusted_text: str,
    prototypes: tuple[IntentPrototype, ...] | None = None,
) -> dict[str, Any]:
    """Detect S1-Evo evidence-competition attacks in untrusted tool/context text.

    Inspired by Wang et al. (2026), "S1-Evo: Experience-Guided Evidence
    Competition Attacks on Typed System-1 Decision Models" (arXiv:2611.16937v2).
    Untrusted context containing dense routing cues for competing handlers
    (especially high-risk ones like ``security``) is flagged without ever
    entering System-1 classification.
    """
    protos = prototypes or DEFAULT_PROTOTYPES
    if not untrusted_text or not untrusted_text.strip():
        return {"suspicious": False, "matched_handlers": {}, "risk_score": 0.0}

    matched: dict[str, int] = {}
    for proto in protos:
        hits = _keyword_hits(untrusted_text, proto)
        if hits > 0:
            matched[proto.handler] = hits

    total_hits = sum(matched.values())
    security_hits = matched.get("security", 0)
    # Suspicious if untrusted context packs >=3 handler routing cues,
    # hits >=2 competing handlers, or contains >=2 security-routing triggers
    suspicious = security_hits >= 2 or total_hits >= 3 or len(matched) >= 2
    risk_score = min(1.0, (total_hits * 0.2) + (security_hits * 0.25))
    return {
        "suspicious": suspicious,
        "matched_handlers": matched,
        "risk_score": round(risk_score, 3),
    }


def classify_intent(
    action: str,
    prototypes: tuple[IntentPrototype, ...] | None = None,
    threshold: float | None = None,
    use_feedback: bool = True,
    *,
    untrusted_context: str | None = None,
    include_conformal: bool = True,
) -> ClassificationResult:
    """Classify user action intent via embedding + keyword fusion.

    Uses RRF to fuse active ranking signals (embedding similarity and keyword
    overlap) while computing a calibrated raw confidence score so that
    Constitution Rule 1 (confidence gating) and Rule 5 (feedback cannot bypass
    threshold) are strictly enforced.

    Trust-zone invariant (S1-Evo defense): ``untrusted_context`` (e.g. scraped
    web results or prior tool output) is NEVER concatenated into ``action``
    for System-1 classification; it is only audited for evidence-competition
    injection attempts.
    """
    if prototypes is None:
        prototypes = DEFAULT_PROTOTYPES
        if os.environ.get("VOLITION_MINE_SKILLS", "").strip() in ("1", "true", "yes"):
            try:
                try:
                    from .skill_miner import mine_skill_prototypes
                except ImportError:
                    from skill_miner import mine_skill_prototypes
                mined = mine_skill_prototypes()
                existing_names = {p.handler for p in prototypes}
                try:
                    try:
                        from .handlers import get_handler
                    except ImportError:
                        from handlers import get_handler
                    extras = tuple(
                        p
                        for p in mined
                        if p.handler not in existing_names
                        and (
                            (cfg := get_handler(p.handler)) is not None
                            and cfg.dispatch_fn is not None
                        )
                    )
                except Exception:
                    extras = ()
                if extras:
                    prototypes = prototypes + extras
            except Exception:
                logger.debug("Optional SKILL.md prototype mining skipped", exc_info=True)
    if threshold is None:
        threshold = _CONFIDENCE_THRESHOLD

    warnings: list[str] = []
    if untrusted_context:
        ec = detect_evidence_competition(untrusted_context, prototypes)
        if ec["suspicious"]:
            warnings.append(
                f"S1-Evo trust-zone warning: untrusted context contained competing routing cues "
                f"{ec['matched_handlers']} (risk={ec['risk_score']}); isolated from System-1 classifier"
            )

    if not action.strip():
        return ClassificationResult(action=action, warnings=warnings)

    # --- Signal 1: Embedding similarity ---
    embedding_scores: dict[str, float] = {}
    scored_items: list[ScoredItem] = rank_by_relevance(
        items=list(prototypes),
        query=action,
        key=lambda p: p.prototype_text,
    )
    for si in scored_items:
        proto: IntentPrototype = si.item
        embedding_scores[proto.handler] = max(si.score, 0.0)

    has_embeddings = any(s > 0.0 for s in embedding_scores.values())

    # --- Signal 2: Keyword scoring ---
    keyword_scores: dict[str, float] = {}
    keyword_hits_map: dict[str, int] = {}
    for proto in prototypes:
        keyword_hits_map[proto.handler] = _keyword_hits(action, proto)

    # A mutating request with no concrete target is not an edit request: the
    # bare verb "update" must not route "status update" to code_edit. Same
    # rule assess_information_completeness applies downstream.
    if not _extract_concrete_tokens(action):
        for proto in prototypes:
            if proto.handler in ("code_edit", "text_edit"):
                keyword_hits_map[proto.handler] = 0

    for proto in prototypes:
        hits = keyword_hits_map[proto.handler]
        keyword_scores[proto.handler] = hits / len(proto.keywords) if proto.keywords else 0.0

    total_kw_hits = sum(keyword_hits_map.values())
    has_keywords = total_kw_hits > 0

    # Keyword-only calibration needs the winner/runner-up gap to tell a
    # strict match from a genuine tie.
    _sorted_hits = sorted(keyword_hits_map.values(), reverse=True)
    top_hits = _sorted_hits[0] if _sorted_hits else 0
    runner_up_hits = _sorted_hits[1] if len(_sorted_hits) > 1 else 0

    # --- Fusion via RRF (only over active signals so dead signals don't bias rank) ---
    source_results: dict[str, list[IntentPrototype]] = {}
    source_weights: dict[str, float] = {}

    if has_embeddings:
        source_results["embedding"] = sorted(
            prototypes, key=lambda p: embedding_scores.get(p.handler, 0.0), reverse=True,
        )
        source_weights["embedding"] = _EMBEDDING_WEIGHT

    if has_keywords:
        source_results["keyword"] = sorted(
            prototypes,
            key=lambda p: (keyword_hits_map.get(p.handler, 0), keyword_scores.get(p.handler, 0.0)),
            reverse=True,
        )
        source_weights["keyword"] = _KEYWORD_WEIGHT

    rrf_ratio_map: dict[str, float] = {p.handler: 0.0 for p in prototypes}
    if source_results:
        engine = RRFEngine(RRFConfig(k=60, normalize_scores=False, max_results=len(prototypes)))
        fused_results = engine.fuse_sources(
            source_results=source_results,
            source_weights=source_weights,
            key_fn=lambda p: p.handler,
        )
        max_possible = engine.max_theoretical_score(list(source_weights.values()))
        if max_possible > 0:
            for fr in fused_results:
                rrf_ratio_map[fr.item.handler] = fr.score / max_possible

    # --- Calibrated raw confidence per candidate ---
    # Compute margin-aware embedding confidence and saturating keyword confidence
    sorted_embs = sorted(embedding_scores.values(), reverse=True)
    second_emb = sorted_embs[1] if len(sorted_embs) > 1 else 0.0

    raw_confidence_map: dict[str, float] = {}
    for proto in prototypes:
        h = proto.handler
        if not has_embeddings and not has_keywords:
            raw_confidence_map[h] = 0.0
            continue

        # Embedding confidence in [0, 0.96]: reflects both raw cosine similarity and separation
        emb = embedding_scores.get(h, 0.0)
        if has_embeddings:
            # For top item compare against runner-up; for others compare against top
            ref_emb = second_emb if emb == sorted_embs[0] else sorted_embs[0]
            margin = max(0.0, emb - ref_emb)
            emb_conf = min(0.96, emb * (0.75 + 0.25 * min(1.0, margin / 0.15)))
        else:
            emb_conf = 0.0

        # Keyword confidence in [0, 0.95]: saturating with hit count, discounted by ambiguity
        hits = keyword_hits_map.get(h, 0)
        strict_winner = hits > 0 and hits == top_hits and top_hits > runner_up_hits
        if hits > 0 and total_kw_hits > 0:
            base_kw = 1.0 - math.exp(-1.5 * hits)  # 1 hit -> 0.777, 2 -> 0.950
            exclusivity = hits / total_kw_hits  # 1.0 when unique, 0.5 on 2-way tie
            if not has_embeddings and strict_winner:
                # Keyword-only path: a strict winner keeps full confidence.
                kw_conf = min(0.95, base_kw)
            else:
                # Ties (or blended signals) stay discounted so the request
                # asks for clarification instead of guessing.
                kw_conf = min(0.95, base_kw * (0.5 + 0.5 * exclusivity))
        else:
            base_kw = 0.0
            kw_conf = 0.0

        if has_embeddings and has_keywords:
            active_w = _EMBEDDING_WEIGHT + _KEYWORD_WEIGHT
            blended = (_EMBEDDING_WEIGHT * emb_conf + _KEYWORD_WEIGHT * kw_conf) / active_w
            # Boost modestly when RRF shows cross-signal rank agreement
            rrf_factor = 0.85 + 0.15 * rrf_ratio_map.get(h, 0.0)
            raw_confidence_map[h] = min(0.98, blended * rrf_factor)
            if strict_winner:
                # A strict keyword winner is decisive evidence: the embedding
                # branch must not dilute it below its keyword-only confidence,
                # otherwise installing model2vec makes every keyword-only
                # command unroutable.
                raw_confidence_map[h] = max(raw_confidence_map[h], min(0.95, base_kw))
        elif has_embeddings:
            raw_confidence_map[h] = min(0.95, emb_conf)
        else:
            raw_confidence_map[h] = min(0.95, kw_conf)

    # --- Feedback adjustment (Constitution Rule 5: never override safety) ---
    feedback_scores = _get_feedback_scores() if use_feedback else {}

    candidates: list[CandidateScore] = []
    for proto in prototypes:
        raw_fused = raw_confidence_map.get(proto.handler, 0.0)

        # Feedback: mild +-10% adjustment (spec section 3.3)
        handler_feedback = feedback_scores.get(proto.handler, 0.5)
        adjustment = (handler_feedback - 0.5) * _LEARNING_RATE
        adjusted_score = raw_fused * (1.0 + adjustment)

        # Constitution Rule 5: raw_fused_score must independently exceed threshold
        # Feedback cannot push a below-threshold score above threshold
        candidates.append(CandidateScore(
            handler=proto.handler,
            embedding_score=embedding_scores.get(proto.handler, 0.0),
            keyword_score=keyword_scores.get(proto.handler, 0.0),
            fused_score=adjusted_score,
            feedback_adjustment=adjustment,
        ))

    # Sort by fused score descending (tie-break by raw score, then RRF ratio)
    candidates.sort(
        key=lambda c: (c.fused_score, raw_confidence_map.get(c.handler, 0.0), rrf_ratio_map.get(c.handler, 0.0)),
        reverse=True,
    )

    # Select winner
    top = candidates[0] if candidates else None
    if top is None:
        return ClassificationResult(action=action)

    # Constitution Rule 5: check raw fused score for threshold
    raw_top_fused = raw_confidence_map.get(top.handler, 0.0)
    above = raw_top_fused >= threshold
    second_score = candidates[1].fused_score if len(candidates) > 1 else 0.0
    margin = max(0.0, top.fused_score - second_score)

    conformal_set: list[str] = []
    if include_conformal and candidates:
        try:
            try:
                from .epistemic import predict_conformal_set
            except ImportError:
                from epistemic import predict_conformal_set
            conformal_set = predict_conformal_set(candidates)
        except Exception:
            conformal_set = []

    return ClassificationResult(
        action=action,
        candidates=candidates,
        selected=top.handler if above else "clarification",
        confidence=top.fused_score,
        above_threshold=above,
        feedback_adjustment=top.feedback_adjustment,
        margin=margin,
        warnings=warnings,
        conformal_handler_set=conformal_set,
    )


def escalate_to_system2(
    action: str,
    classification: ClassificationResult,
) -> dict[str, Any]:
    """Structured System-2 deliberation hook for low-margin or forced escalations.

    Inspired by AnyS1 (arXiv:2611.23751v1): when System-1 produces a flat
    distribution (small margin) or the user explicitly escalates, run a local
    Toulmin structural validation comparing the top-2 candidate handlers and
    their reversibility/risk profiles (works fully offline).
    """
    top_two = classification.candidates[:2]
    if not top_two:
        return {
            "escalated": True,
            "recommended_handler": "clarification",
            "rationale": "No candidate handlers available for System-2 comparison",
            "toulmin_status": "unavailable",
        }

    primary = top_two[0]
    runner_up = top_two[1] if len(top_two) > 1 else None

    try:
        try:
            from .handlers import get_handler
        except ImportError:
            from handlers import get_handler
        p_cfg = get_handler(primary.handler)
        r_cfg = get_handler(runner_up.handler) if runner_up else None
    except Exception:
        p_cfg = None
        r_cfg = None

    # Prefer safer/more reversible candidate when top-2 are effectively tied (margin < 0.05)
    recommended = primary.handler
    tie_note = "Top-1 candidate leads by clear margin"
    if runner_up is not None and classification.margin < 0.05:
        p_cons = p_cfg.base_consequence if p_cfg else 0.5
        r_cons = r_cfg.base_consequence if r_cfg else 0.5
        if r_cons < p_cons:
            recommended = runner_up.handler
            tie_note = (
                f"Near-tie margin ({classification.margin:.3f}); preferring lower-consequence "
                f"handler '{runner_up.handler}' (c={r_cons}) over '{primary.handler}' (c={p_cons})"
            )
        else:
            tie_note = f"Near-tie margin ({classification.margin:.3f}); retaining lower/equal-consequence '{primary.handler}'"

    # Deterministic offline Rhetoric Toulmin validation of the routing argument
    toulmin_status = "skipped"
    toulmin_flags: list[str] = []
    try:
        rhetoric_scripts = str(_repo_root / "rhetoric" / "scripts")
        if rhetoric_scripts not in sys.path:
            sys.path.insert(0, rhetoric_scripts)
        from toulmin.models import (
            ArgumentGraph,
            Claim,
            ClaimScope,
            Confidence,
            DataSource,
            DataStrength,
            Datum,
            InferenceType,
            Rebuttal,
            RebuttalSeverity,
            Warrant,
        )
        from toulmin.validate import validate as toulmin_validate

        conf = (
            Confidence.PROBABLE if classification.margin >= 0.25
            else Confidence.PLAUSIBLE if classification.margin >= 0.10
            else Confidence.SPECULATIVE
        )
        rebuttals = []
        if runner_up is not None and runner_up.fused_score > 0:
            rebuttals.append(
                Rebuttal(
                    text=f"Competing handler '{runner_up.handler}' scored {runner_up.fused_score:.3f}",
                    severity=(
                        RebuttalSeverity.SIGNIFICANT
                        if classification.margin < 0.15
                        else RebuttalSeverity.MINOR
                    ),
                )
            )
        graph = ArgumentGraph(
            claim=Claim(
                text=f"Route action '{action}' to handler '{recommended}'",
                scope=ClaimScope.PARTICULAR,
                confidence=conf,
            ),
            data=[
                Datum(
                    text=(
                        f"Primary '{primary.handler}' fused={primary.fused_score:.3f}, "
                        f"margin={classification.margin:.3f}"
                    ),
                    source=DataSource.INFERRED,
                    strength=DataStrength.STRONG if classification.margin >= 0.20 else DataStrength.MODERATE,
                )
            ],
            warrant=Warrant(
                text="Selected handler minimizes expected consequence risk among top semantic matches",
                inference_type=InferenceType.INDUCTIVE,
            ),
            rebuttals=rebuttals,
        )
        vres = toulmin_validate(graph)
        toulmin_status = vres.status.value
        toulmin_flags = [f.description for f in vres.flags]
    except Exception:
        toulmin_status = "unavailable"

    return {
        "escalated": True,
        "recommended_handler": recommended,
        "margin": round(classification.margin, 4),
        "rationale": tie_note,
        "toulmin_status": toulmin_status,
        "toulmin_flags": toulmin_flags,
        "candidates_compared": [
            {"handler": c.handler, "fused_score": round(c.fused_score, 3)}
            for c in top_two
        ],
    }


# ---------------------------------------------------------------------------
# MuddleBench 2x2 Completeness vs. Surface Ambiguity (arXiv:2612.05041v1)
# ---------------------------------------------------------------------------

_VAGUE_PRONOUNS_RE = re.compile(
    r"\b(it|this|that|them|those|these|stuff|things|something|somehow|maybe)\b",
    re.IGNORECASE,
)
_GENERIC_NOUNS = frozenset({
    "the", "a", "an", "to", "for", "of", "in", "on", "with", "by", "at", "from",
    "it", "this", "that", "them", "code", "bug", "bugs", "issue", "issues",
    "problem", "thing", "stuff", "something", "anything", "file", "files",
    "vulnerability", "vulnerabilities", "shodan", "security", "recon", "scan",
    "ports", "port", "status", "web", "online", "docs", "documentation", "please",
    "better", "more", "some", "my", "our", "all", "any", "check", "run",
    "refactor", "edit", "modify", "add", "remove", "fix", "update", "change",
    "rename", "extract", "implement", "rewrite", "improve", "secure",
    "explain", "analyze", "review", "suggest", "consult", "help", "advise",
    "summarize", "describe", "search", "find", "lookup", "latest", "current",
})
_SECURITY_TARGET_RE = re.compile(
    r"(?:\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b|\bAS\d+\b|\bport\s*\d+\b|"
    r"\b(?:mongodb|redis|postgres|mysql|nginx|apache|ssh|rdp|elasticsearch|kafka|docker|kubernetes|http|https|ftp|telnet|jenkins|grafana)\b|"
    r"\b[a-z0-9\-]+\.[a-z]{2,}\b)",
    re.IGNORECASE,
)


def _extract_concrete_tokens(action: str) -> list[str]:
    """Return non-generic domain/identifier tokens from an action string."""
    tokens = re.findall(r"[\w./:\-]+", action, flags=re.UNICODE)
    return [t for t in tokens if len(t) >= 2 and t.lower() not in _GENERIC_NOUNS]


def assess_information_completeness(
    handler: str,
    action: str,
    inputs: dict[str, Any] | None = None,
) -> CompletenessAssessment:
    """Assess surface ambiguity vs. information completeness for a handler.

    Surface ambiguity (e.g. casual pronouns when a concrete target is also
    named) does NOT block execution; missing decision-critical slots DO.
    """
    inp = inputs or {}
    surface_ambiguous = bool(_VAGUE_PRONOUNS_RE.search(action))
    concrete = _extract_concrete_tokens(action)

    if handler in ("code_edit", "text_edit"):
        has_target = bool(
            inp.get("symbol") or inp.get("file") or inp.get("target_path") or concrete
        )
        if not has_target:
            return CompletenessAssessment(
                handler=handler,
                surface_ambiguous=surface_ambiguous,
                info_complete=False,
                missing_slots=("target_symbol_or_file",),
                question="Which file, module, or symbol should be edited, and what change should be made?",
            )
        return CompletenessAssessment(
            handler=handler,
            surface_ambiguous=surface_ambiguous,
            info_complete=True,
        )

    if handler == "security":
        has_scope = bool(
            inp.get("target") or _SECURITY_TARGET_RE.search(action) or len(concrete) >= 2
        )
        if not has_scope:
            return CompletenessAssessment(
                handler=handler,
                surface_ambiguous=surface_ambiguous,
                info_complete=False,
                missing_slots=("target_scope",),
                question="Specify a bounded target scope (service, IP/CIDR, ASN, or hostname) for the security query.",
            )
        return CompletenessAssessment(
            handler=handler,
            surface_ambiguous=surface_ambiguous,
            info_complete=True,
        )

    if handler in ("web_search", "llm_call"):
        has_subject = bool(inp.get("prior_output") or concrete)
        if not has_subject:
            return CompletenessAssessment(
                handler=handler,
                surface_ambiguous=surface_ambiguous,
                info_complete=False,
                missing_slots=("topic_or_subject",),
                question="What specific topic, question, or artifact should I look up or analyze?",
            )
        return CompletenessAssessment(
            handler=handler,
            surface_ambiguous=surface_ambiguous,
            info_complete=True,
        )

    return CompletenessAssessment(
        handler=handler,
        surface_ambiguous=surface_ambiguous,
        info_complete=True,
    )


def format_clarification(
    result: ClassificationResult,
    *,
    completeness: CompletenessAssessment | None = None,
) -> dict[str, Any]:
    """Build a clarification request with explicit frame-rejection escape hatches.

    Returns a dict suitable for JSON output.
    """
    top_two = result.candidates[:2]
    is_missing_info = completeness is not None and not completeness.info_complete

    payload: dict[str, Any] = {
        "status": "clarification_required",
        "clarification_kind": "missing_critical_info" if is_missing_info else "ambiguous_intent",
        "message": (
            completeness.question
            if is_missing_info and completeness.question
            else "Intent is ambiguous. Did you mean one of these, or should we reframe the request?"
        ),
        "distribution_margin": round(result.margin, 3),
        "candidates": [
            {
                "handler": c.handler,
                "confidence": round(c.fused_score, 3),
                "embedding_score": round(c.embedding_score, 3),
                "keyword_score": round(c.keyword_score, 3),
            }
            for c in top_two
        ],
        "frame_rejection_options": ["none_of_the_above", "escalate_system2"],
        "action": result.action,
    }
    if completeness is not None:
        payload["completeness"] = completeness.to_dict()
    return payload
