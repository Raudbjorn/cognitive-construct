# Inland Empire Technical Specification (v2.2.0)

## 1. Purpose

Inland Empire is the persistent subconscious memory layer of the Cognitive
Construct. It unifies three storage tiers behind a single CLI interface:

- **Graph (`fact`, fallback `pattern`)**: LibSQL / local stdlib `sqlite3` fallback
  (`~/.inland-empire/memory-tool.db`) storing entities, observations, and
  `associated_with` / `relates_to` edges.
- **Semantic (`pattern`)**: Optional hosted Mem0 (`MEM0_API_KEY`) for cloud
  semantic memory; transparently falls back to Graph when unconfigured.
- **Session (`context`)**: Append-only JSONL (`~/.inland-empire/session_memory.jsonl`)
  for transient, timestamped session notes.
- **Voice Layer (Layer 2)**: Optional Mercury diffusion LLM (`INCEPTION_API_KEY`)
  that produces oblique, impressionistic readings over surfaced associations.

## 2. Core Pipeline

1. **Configuration & Persistence**: Loads `inland-empire/.env.local` and repo
   root `.env.local` via `os.environ.setdefault`. Defaults state storage to
   `~/.inland-empire/` (`INLAND_EMPIRE_STATE_DIR` override).
2. **`remember "<text>" [--type ...] [--relates-to <entity>]`**: Auto-classifies
   content (`context` → `pattern` → `fact`), persists to target backend, links
   related graph entities, and emits `memory.<type>.stored` to `shared.state_store`.
3. **`consult "<query>" [--depth shallow|deep] [--type ...]`**: Queries all
   applicable backends concurrently via `asyncio.gather`, deduplicates, ranks
   via `shared.embeddings` (Model2Vec) with lexical overlap fallback, and emits
   `memory.consulted`.
4. **`surface "<context>" [--no-voice]`**: Combines keyword fan-out with recent
   graph/session memories, ranks semantically against context, assigns
   score-calibrated `high` / `medium` / `low` relevance tiers, and optionally
   invokes `VoiceLayer`.
5. **`forget [query] [--type ...] [--before <dur>] [--dry-run]`**: Supports
   AND-filtered removal across backends and non-destructive dry-run previews.
6. **`stats`**: Reports per-backend health, storage mode, and voice status.

## 3. Degradation Hierarchy

- Hosted Mem0 unavailable → patterns route to Graph automatically.
- `libsql_experimental` not installed → local `file:` DB falls back to stdlib `sqlite3` (WAL mode).
- `model2vec` not installed → local ranking falls back to lexical overlap scoring.
- `INCEPTION_API_KEY` unset → `voice` returns `null` without failing `surface`.
