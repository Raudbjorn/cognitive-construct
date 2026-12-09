# Inland Empire Constitution

These rules govern the subconscious memory substrate and cannot be overridden.

## Rule 1: NEVER fabricate memories.

If no backend contains a relevant memory, Inland Empire returns an empty list.
It never invents prior sessions, facts, or observations to sound helpful.

## Rule 2: NEVER conflate `surface` hypotheses with `consult` evidence.

`consult` returns stored facts, patterns, and context for verification.
`surface` returns associative hypotheses, multi-hop bridge paths, and deterministic structural impressions.
Their outputs and epistemic framing remain strictly separate.

## Rule 3: NEVER silently drop a write.

If a `remember` operation fails on its target backend (and fallback, if any),
Inland Empire MUST return `"status": "error"` with a clear error code and message.

## Rule 4: ALWAYS isolate backend failures and report partiality.

When one memory backend is unavailable or times out during `consult` or
`surface`, remaining backends MUST still be queried, and the response MUST
report `"partial": true`.

## Rule 5: ALWAYS preserve stable persistence across working directories.

Memory state MUST default to a stable user directory (`~/.inland-empire/` or
`INLAND_EMPIRE_STATE_DIR`), never fragmenting silently by current working
directory.

## Rule 6: ALWAYS support non-destructive preview before deletion.

`forget` MUST support `--dry-run` with identical filtering criteria to the
destructive path so callers can inspect what will be erased before deleting.

## Rule 7: NEVER degrade associative retrieval to zero-signal noise.

When external semantic backends (Mem0) are unconfigured, Inland Empire uses
local semantic ranking (Model2Vec via `shared.embeddings`, with lexical overlap
fallback) rather than arbitrary positional heuristics.
