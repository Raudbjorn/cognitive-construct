"""Shared utilities for Cognitive Construct skills.

Uses PEP 562 lazy attribute loading so importing lightweight submodules
(e.g. ``from shared.result import Result`` or ``from shared.vocabulary import Vocabulary``)
does not eagerly import the heavy dependencies of modules it never touches.
``shared/validators.py`` imports ``pydantic`` at module scope and
``shared/associative.py`` imports ``numpy``, so any name routing to those
modules still pays for them.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # Errors
    "ErrorCode": ("shared.errors", "ErrorCode"),
    "SkillError": ("shared.errors", "SkillError"),
    "sanitize_error": ("shared.errors", "sanitize_error"),
    "format_error_response": ("shared.errors", "format_error_response"),
    # Validators / Message Schema
    "SkillMessage": ("shared.validators", "SkillMessage"),
    "SkillMetadata": ("shared.validators", "SkillMetadata"),
    "MessageType": ("shared.validators", "MessageType"),
    "SkillMessageBus": ("shared.validators", "SkillMessageBus"),
    "get_message_bus": ("shared.validators", "get_message_bus"),
    # Synergies
    "rhetoric_request_context": ("shared.synergies", "rhetoric_request_context"),
    "volition_log_action": ("shared.synergies", "volition_log_action"),
    "encyclopedia_cache_result": ("shared.synergies", "encyclopedia_cache_result"),
    "register_all_synergies": ("shared.synergies", "register_all_synergies"),
    "unregister_all_synergies": ("shared.synergies", "unregister_all_synergies"),
    "get_synergy_status": ("shared.synergies", "get_synergy_status"),
    "ContextLookupResult": ("shared.synergies", "ContextLookupResult"),
    "ActionLogEntry": ("shared.synergies", "ActionLogEntry"),
    # Feature Flags
    "FEATURE_FLAGS": ("shared.feature_flags", "FEATURE_FLAGS"),
    "get_flag": ("shared.feature_flags", "get_flag"),
    "set_flag": ("shared.feature_flags", "set_flag"),
    "get_all_flags": ("shared.feature_flags", "get_all_flags"),
    "get_enabled_search_providers": ("shared.feature_flags", "get_enabled_search_providers"),
    "get_enabled_llm_providers": ("shared.feature_flags", "get_enabled_llm_providers"),
    "is_synergy_enabled": ("shared.feature_flags", "is_synergy_enabled"),
    # Events
    "Event": ("shared.events", "Event"),
    "EventType": ("shared.events", "EventType"),
    "EventFilter": ("shared.events", "EventFilter"),
    "EventValidationError": ("shared.events", "EventValidationError"),
    "StateSnapshot": ("shared.events", "StateSnapshot"),
    "create_event": ("shared.events", "create_event"),
    # Membranes
    "Membrane": ("shared.membrane", "Membrane"),
    "AbsorbRule": ("shared.membrane", "AbsorbRule"),
    "EmitSchema": ("shared.membrane", "EmitSchema"),
    "Priority": ("shared.membrane", "Priority"),
    "RateLimits": ("shared.membrane", "RateLimits"),
    "get_membrane": ("shared.membrane", "get_membrane"),
    "register_membrane": ("shared.membrane", "register_membrane"),
    "SKILL_MEMBRANES": ("shared.membrane", "SKILL_MEMBRANES"),
    # Feedback
    "FeedbackSignal": ("shared.feedback", "FeedbackSignal"),
    "FeedbackSummary": ("shared.feedback", "FeedbackSummary"),
    "FeedbackCollector": ("shared.feedback", "FeedbackCollector"),
    "SignalType": ("shared.feedback", "SignalType"),
    "record_feedback": ("shared.feedback", "record_feedback"),
    "get_source_effectiveness": ("shared.feedback", "get_source_effectiveness"),
    "get_recommended_sources": ("shared.feedback", "get_recommended_sources"),
    # Embeddings
    "compress_results": ("shared.embeddings", "compress_results"),
    "rank_by_relevance": ("shared.embeddings", "rank_by_relevance"),
    "deduplicate_by_similarity": ("shared.embeddings", "deduplicate_by_similarity"),
    "summarize_for_context": ("shared.embeddings", "summarize_for_context"),
    "encode": ("shared.embeddings", "encode"),
    "ScoredItem": ("shared.embeddings", "ScoredItem"),
    # Associative Field Engine
    "compute_associative_field": ("shared.associative", "compute_associative_field"),
    "render_impression": ("shared.associative", "render_impression"),
    "AssociativeNode": ("shared.associative", "AssociativeNode"),
    "AssociativeEdge": ("shared.associative", "AssociativeEdge"),
    "BridgePath": ("shared.associative", "BridgePath"),
    "AssociativeCluster": ("shared.associative", "AssociativeCluster"),
    "AssociativeFieldResult": ("shared.associative", "AssociativeFieldResult"),
    # Config Check
    "check_skill_config": ("shared.config_check", "check_skill_config"),
    "require_skill_config": ("shared.config_check", "require_skill_config"),
    "get_all_skills_status": ("shared.config_check", "get_all_skills_status"),
    "ConfigStatus": ("shared.config_check", "ConfigStatus"),
    "EX_CONFIG": ("shared.config_check", "EX_CONFIG"),
    # Result type
    "Result": ("shared.result", "Result"),
    "Ok": ("shared.result", "Ok"),
    "Err": ("shared.result", "Err"),
    # State store
    "StateStore": ("shared.state_store", "StateStore"),
    "publish_event": ("shared.state_store", "publish_event"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
