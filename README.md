# Cognitive Construct Knowledge Base

Archive of subsystems removed from [cognitive-construct](https://github.com/Raudbjorn/cognitive-construct) during architectural evolution.

## Contents

### `rhetoric-old/`

Components removed from the **Rhetoric** skill when it was refocused from "general reasoning engine" to "Toulmin argumentation engine" (v4.0.0).

#### `rhetoric-old/ai-counsel/`

**Multi-model dialectical deliberation engine.** Models adopt proponent/opponent/synthesizer roles and argue across rounds toward consensus. Features convergence detection, decision graph memory, structured argument format, and HTTP adapters for OpenAI, Anthropic, OpenRouter, and Ollama.

- 577 passing unit tests at time of archival
- Independent system with no dependency on Toulmin validation
- **Why removed:** Dialectic (truth through debate) is a fundamentally different discipline from rhetoric (structured argumentation). ai-counsel was occupying the `rhetoric/` namespace without being rhetorical. It may return as its own top-level skill (`counsel/` or `dialectic/`) if the project needs multi-model deliberation again.

#### `rhetoric-old/rejected/`

Earlier subsystems removed before the Toulmin integration:

- **`sequentialthinking_py/`** — Python client for the sequential-thinking MCP server. Replaced by direct MCP tool calls.
- **`vibecheck_py/`** — Python client for the vibe-check MCP server (pattern detection, constitution management). Replaced by direct MCP tool calls.
- **`references/constitution.md`** — Original constitution, superseded by `rhetoric/constitution.md` (spec §4 rules).
- **`references/reflection_template.md`** — Unused reflection template.
