# Standalone Local-Core & Conceptual Hardening Plan

## Context

Upgrade `/home/svnbjrn/dev/cognitive-construct` (`HEAD 319f646d04310d8ca3fc19da9120223ab644ce93`, branch `new-pathways`, baseline `588 D / 39 M / 17 ??`, `pytest` `423 passed, 5 skipped`, `ruff --select F811,F821` `1 error`) so all four skills (`volition`, `rhetoric`, `encyclopedia`, `inland-empire`) deliver real standalone offline utility with zero API keys, zero MCP servers, and zero external CLI dependencies, while demoting irreducibly external services (web search, Shodan, hosted LLMs) to explicitly degraded optional adapters. Grounded in `/home/svnbjrn/.omp/agent/artifacts/cognitive-construct-research.md` (sha256 `beb20c882ce9f0da134351188099f493985ef902eca377e2caf64d12bee8c915`), its companion `.verification.md` (`5181b3d6…`), and `/home/svnbjrn/Downloads/volition-research`:

- **Scope:** Workhorse standalone fixes + Encyclopedia SQLite FTS5 (`bm25()`) local corpus (stdlib-only; replace broken `cgcli`/SurrealDB & `gitingest` HTML scraper) + Rhetoric post-Mercury provider order & pure-Python Dung grounded-semantics Pass 2 + Volition offline `code_edit` (locate + deterministic `difflib` preview, never mutating files on disk), unified provider/gate registries, fail-closed preflight/membrane, sandboxed `VOLITION_DIR`, null-baseline/prompt-variant `self_model.py` calibration, and deletion of 5 dormant `shared/` modules.

---

## Approach

Execute steps **0 → 8** in order. Every step leaves a working tree with all existing tests passing (updating pinned assertions only where behavior deliberately changes).

### Step 0 — Baseline anchor verification & F821 lint fix
*Dependencies:* none (gates Steps 1–8 because concurrent edits have occurred on `new-pathways`).

1. Verify working-tree anchors before editing by hashing `shared/state_store.py` (`1e741d88`), `shared/config_check.py` (`9a7a53d0`), `volition/scripts/volition.py` (`495a7d57`), `volition/scripts/classify.py` (`0b9f06b9`), `volition/scripts/executor.py` (`8e2899aa`), `volition/scripts/preflight.py` (`ded843fe`), `encyclopedia/scripts/encyclopedia.py` (`a7cabf2a`), `inland-empire/scripts/inland_empire.py` (`970b248b`), `rhetoric/scripts/toulmin/validate.py` (`583e3868`). Re-read any file whose hash moved before patching.
2. In `volition/scripts/volition.py`:
   - Import `TYPE_CHECKING` from `typing` (line 30) and add:
     ```python
     if TYPE_CHECKING:
         from .classify import ClassificationResult
     ```
     resolving the sole remaining `ruff --select F811,F821` error (`volition.py:311` `F821 Undefined name 'ClassificationResult'`).

### Step 1 — Make `model2vec` a base dependency with fail-safe offline loading & visible degradation
*Dependencies:* Step 0.

1. In `pyproject.toml`:
   - Move `"model2vec>=0.12.1"` from `[project.optional-dependencies].embeddings` into `[project.dependencies]` (`lines 6-10`).
   - Remove the now-redundant `embeddings` key under `[project.optional-dependencies]` (`lines 13-15`).
2. In `shared/embeddings.py`:
   - Update module docstring (`line 4`) from `~8MB model` to `~30MB F32 static model (29,528×256)` to reflect actual `minishlab/potion-base-8M` weights (`30,236,760` B).
   - Add `EMBEDDING_MODEL_PATH_ENV = "COGNITIVE_CONSTRUCT_EMBEDDING_MODEL_PATH"`.
   - In `_get_model()` (`lines 46-58`):
     - Resolve `local_dir = os.environ.get(EMBEDDING_MODEL_PATH_ENV)`. If set and `Path(local_dir).expanduser().exists()`, load `StaticModel.from_pretrained(str(Path(local_dir).expanduser()))` (zero HF Hub network calls).
     - Otherwise call `StaticModel.from_pretrained(DEFAULT_EMBEDDING_MODEL, force_download=False)` (overrides `model2vec` 0.12.1's default `force_download=True` so cached weights short-circuit immediately without hitting Hugging Face).
     - Broaden `except ImportError:` to catch `(ImportError, OSError, Exception)` — log a single `logger.warning(...)` and return `None` instead of crashing the CLI with an uncaught `OSError` when `model2vec` is installed on an offline host with an empty cache.
   - Add helper `is_embedding_model_available() -> bool` returning `_get_model() is not None` so callers can detect semantic degradation without re-encoding.
3. In `inland-empire/scripts/inland_empire.py`:
   - In `InlandEmpire.surface()` (`lines 1237-1275`), check `shared.embeddings.is_embedding_model_available()` (guarded by `try/except ImportError`). When unavailable, set `partial = True` and include `"degraded_reasons": ["model2vec_unavailable"]` inside `result` (omit or emit `[]` when healthy) so `surface` never reports `"partial": false` alongside degraded lexical fallback.

### Step 2 — Unify provider registries, scope config gates per command/handler, and emit JSON errors to `stdout`
*Dependencies:* Step 0 (independent of Step 1).

1. In `shared/config_check.py`:
   - Replace the global shared `VAR_GROUPS["llm"]` / `VAR_GROUPS["search"]` check with **per-skill, per-command provider env tuples** derived from each backend's real runtime requirements (no equivalent shared mapping exists):
     ```python
     SKILL_PROVIDER_VARS: dict[str, dict[str, tuple[str, ...]]] = {
         "volition": {
             "code_edit": (),  # local stdlib AST, zero keys
             "llm_call": (
                 "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY",
                 "GEMINI_API_KEY", "XAI_API_KEY", "MISTRAL_API_KEY",
             ),
             "web_search": ("OPENAI_API_KEY",),
             "security": ("SHODAN_API_KEY",),
         },
         "encyclopedia": {
             "local_corpus": (),  # local SQLite FTS5, zero keys
             "search": ("EXA_API_KEY", "PERPLEXITY_API_KEY", "KAGI_API_KEY", "SEARXNG_URL"),
             "context7": ("CONTEXT7_API_KEY",),
         },
         "rhetoric": {
             "validate": (),
             "demo": (),
             "plan": (
                 "OPENAI_API_KEY", "OPENROUTER_API_KEY",
                 "DEEPSEEK_API_KEY", "OLLAMA_URL", "INCEPTION_API_KEY",
             ),
         },
         "inland-empire": {
             "default": (),
         },
     }
     ```
   - Update `VAR_GROUPS`: replace `"GOOGLE_CLOUD_API_KEY": "llm"` with `"GEMINI_API_KEY": "llm"`, remove `"TAVILY_API_KEY"`, `"BRAVE_API_KEY"`, `"SERPER_API_KEY"` (unimplemented in repo), and remove `"INCEPTION_API_KEY"`, `"OPENROUTER_API_KEY"`, `"TOGETHER_API_KEY"` from Volition's LLM requirements by resolving `check_skill_config` through `SKILL_PROVIDER_VARS` whenever a `capability` / `required_any` is supplied.
   - Extend `check_skill_config(skill_name: str, *, capability: str | None = None, required_any: tuple[str, ...] | None = None) -> ConfigStatus`:
     - If `required_any is None` and `capability is not None`, look up `SKILL_PROVIDER_VARS.get(skill_name, {}).get(capability)`.
     - If resolved `required_any == ()`, immediately return `ConfigStatus(skill=skill_name, ready=True, configured=[], missing=[], message="")`.
     - If resolved `required_any` is non-empty, check `get_env_value(v, skill_name)` for each var in `required_any`; ready iff ≥1 is configured; otherwise `missing = [f"(need at least one of: {', '.join(required_any)})"]`.
     - Keep legacy fallback path when both `capability` and `required_any` are `None`, using `SKILL_PROVIDER_VARS[skill_name]` defaults (`llm_call` for `volition`, `search` for `encyclopedia`, `plan` for `rhetoric`).
   - In `require_skill_config(skill_name, exit_on_error=True, output_format="text", *, capability=None, required_any=None)`:
     - Pass `capability` / `required_any` through to `check_skill_config`.
     - When `output_format == "json"` (`lines 265-274`), print JSON to **`sys.stdout`** (not `sys.stderr`) with `"status": "error"`, `"code": EX_CONFIG` alongside existing fields so every CLI's JSON contract is uniform on `stdout`. Keep text/Rich output on `sys.stderr`.
2. In `volition/scripts/volition.py`:
   - In `main()` (`lines 1211-1217`): replace blanket `require_skill_config("volition", output_format="json")` with per-service capability checks:
     - `args.command == "query" and args.service == "llm"` → `require_skill_config("volition", output_format="json", capability="llm_call")`
     - `args.command == "query" and args.service == "web"` → `require_skill_config("volition", output_format="json", capability="web_search")`
   - In `cmd_act()` (`lines 877-887`): check config per unique `step.handler` in `plan.steps` via `check_skill_config("volition", capability=step.handler)`. When all steps are `code_edit`, `cfg_status.ready` is `True` with **zero keys**. If any step handler is not ready, return `{"status": "error", "code": 78, "message": cfg_status.message, "handler": step.handler}`.
3. In `scripts/setup.py`:
   - Rename `GOOGLE_CLOUD_API_KEY` (`line 310`) to `GEMINI_API_KEY` (matching `cross_llm_mcp/config.py:27` and `volition.py:1088`), and delete the dead `TAVILY_API_KEY`, `BRAVE_API_KEY`, `SERPER_API_KEY` `ConfigVar` entries (`lines 179-208`).
4. In `encyclopedia/scripts/encyclopedia.py`:
   - In `Credentials.is_source_available("context7")` (`lines 439-441`): return `(bool(self.context7_key), None if self.context7_key else "missing_credentials")` (aligning with `context7client/client.py:141-152` which hard-requires `CONTEXT7_API_KEY`).
   - In `execute_search()` (`lines 1287-1447`): move the `creds.validate()` check **after** the `if dry_run:` return (and skip `creds.validate()` whenever `"local_corpus"` is in `target_sources` or `sources == ["local_corpus"]`), so `encyclopedia.py search "python asyncio" --dry-run` exits `0` offline with `"status": "dry_run"` and zero network calls.
   - In `main()` (`lines 1923-1932`): gate `search` on `require_skill_config("encyclopedia", output_format="json", capability="search")` ONLY when `not args.dry_run` AND `--sources` is not `"local_corpus"` AND `StateStore.get_instance().list_local_roots()` is empty (after Step 7 adds `local_corpus`).

### Step 3 — Fix Volition offline classification, eliminate double-classify, wire AST `code_edit` + `difflib`, and sandbox `VOLITION_DIR`
*Dependencies:* Steps 1 & 2.

1. **Word-boundary keyword matching & keyword-only tie calibration** (`volition/scripts/classify.py`):
   - Pre-compile word-boundary patterns per keyword: `re.compile(rf"\b{re.escape(kw.lower())}\b")` in `_keyword_hits()` (`lines 185-190`) so `"docs"` never matches `"docstring"`, `"add"` never matches `"address"`, `"fix"` never matches `"prefix"`. Multi-word phrases (`"what is"`, `"attack surface"`) also match cleanly with `\b...\b`.
   - In `classify_intent()` (`lines 379-396`): when `not has_embeddings` (keyword-only degraded path), compute `top_hits = max(keyword_hits_map.values())` and `runner_up_hits = sorted(keyword_hits_map.values(), reverse=True)[1]`:
     - If `hits > 0` and `hits == top_hits` and `top_hits > runner_up_hits` (strict winner on word-boundary hits), set `kw_conf = min(0.95, 1.0 - math.exp(-1.5 * hits))` (`1 hit → 0.777`, `≥2 → 0.950`, clearing the `0.65` gate).
     - If tied (`top_hits == runner_up_hits`), retain the `exclusivity` discount `base_kw * (0.5 + 0.5 * exclusivity)` so genuine ties remain below `0.65` and request clarification.
   - Update `DEFAULT_PROTOTYPES` (`lines 114-129`): rewrite `code_edit.prototype_text` to `"Edit, locate, refactor, modify, or fix source code symbols and files using AST symbol location and unified diff planning."` and change `fallback_chain=("text_edit",)` → `fallback_chain=()`.
2. **Remove no-op `text_edit` alias** (`volition/scripts/handlers.py`, `volition/scripts/volition.py`, `volition/tests/test_planner.py`):
   - In `handlers.py:73-88`: set `code_edit.fallback_chain=[]` and remove the duplicate `register_handler(HandlerConfig(name="text_edit", ...))` block.
   - In `volition.py:1017-1023`: remove `("text_edit", _dispatch_code_edit)` from `_wire_handler_dispatch()`.
   - Update `volition/tests/test_planner.py:195` (`assert plan.steps[0].fallback_chain == []`). (Keep custom test fixtures in `test_classify.py`, `test_executor.py`, `test_preflight.py`, `test_recovery.py` that explicitly register a mock `"text_edit"` handler to test generic fallback mechanics.)
3. **Eliminate double classification** (`volition/scripts/planner.py`, `volition/scripts/volition.py`):
   - Extend `build_plan(action: str, prototypes=None, threshold=None, *, classification: ClassificationResult | None = None) -> ActionPlan` (`planner.py:317-335`). When `len(sub_actions) == 1` and `classification is not None`, pass `classification` directly to `build_single_step_plan(action, classification, prototypes)` without calling `classify_intent(action)` again.
   - In `volition.py:783`, pass `classification=classification` to `build_plan(action, classification=classification)`.
4. **Wire pipeline `code_edit` to local AST locator + deterministic `difflib` preview** (`volition/scripts/volition.py`):
   - Add helper `_extract_symbol_from_action(action: str, project: str = ".") -> str | None` (no equivalent exists): extract candidate identifiers from `action` in order (backticked `` `Class.method` `` / `` `symbol` ``, dotted `A.b`, snake_case with `_`, CamelCase token) and return the first candidate for which `_locate_symbol_in_project(cand, project)` returns a non-`None` location.
   - Update `_handle_code_edit(symbol, change, project=".", fallback=False, *, replacement: str | None = None)` (`lines 403-463`):
     - When `replacement is not None`, compute a deterministic unified diff via stdlib `difflib.unified_diff(orig_lines, new_lines, fromfile=f"a/{location['file']}", tofile=f"b/{location['file']}", lineterm="")` over the located symbol range and set `suggestion = "\n".join(diff)` (no LLM needed).
     - Always emit `"mode": "locate_only"` alongside `"applied": False` in `ActionResult.data` (never mutates files on disk).
   - Rewrite `_dispatch_code_edit(action: str, inputs: dict[str, Any]) -> dict[str, Any]` (`lines 987-995`) to call `_handle_code_edit(...)` using `inputs.get("symbol") or _extract_symbol_from_action(action, project)` instead of `_handle_llm_call`. If no symbol is found in the workspace, return `{"status": "error", "code": ExitCode.RESOURCE_NOT_FOUND, "message": f"No matching symbol located in workspace for: {action}", "mode": "locate_only", "applied": False}` (zero network call).
   - Also add optional `--replacement` flag on `volition.py edit` (`lines 1152-1156`) passed through to `cmd_edit` / `_handle_code_edit` for deterministic local diff generation.
5. **Sandbox `VOLITION_DIR` via `COGNITIVE_CONSTRUCT_STATE_DIR`** (`volition/scripts/volition.py:46-49,146-147`, `volition/scripts/executor.py:36-46`):
   - Mirror `volition/scripts/self_model.py:37-46` (`default_self_model_dir()`): keep `_DEFAULT_VOLITION_DIR = Path.home() / ".volition"` and module variable `VOLITION_DIR = _DEFAULT_VOLITION_DIR`.
   - Add `_resolve_volition_dir() -> Path`:
     1. If `VOLITION_DIR != _DEFAULT_VOLITION_DIR` (honors existing `patch.object(_emod, "VOLITION_DIR", tmp_path)` tests in `volition/tests/test_executor.py`), return `VOLITION_DIR`.
     2. Else if `os.environ.get("COGNITIVE_CONSTRUCT_STATE_DIR")`, return `Path(os.environ["COGNITIVE_CONSTRUCT_STATE_DIR"]).expanduser()`.
     3. Else return `VOLITION_DIR`.
   - Resolve `audit.log`, `shodan_audit.jsonl`, and `rate_limits.json` via `_resolve_volition_dir() / <filename>` inside `_ensure_volition_dir()` / `_audit_log()` / rate-limit helpers rather than module-import-time `AUDIT_LOG` constants.

### Step 4 — Close fail-open safety holes in Volition preflight & membrane enforcement
*Dependencies:* Step 3.

1. In `volition/scripts/preflight.py`:
   - In `pass_risk_assessment()` (`lines 269-270`, Rhetoric validation block): replace `except Exception: pass` with:
     ```python
     except Exception as exc:
         flags.append(PreflightFlag(
             type="preflight_internal_error",
             severity="CRITICAL",
             step_id=step.step_id,
             description=f"Rhetoric preflight validation failed internally: {exc}",
             remediation="Inspect Rhetoric validator/import error before executing high-risk step",
         ))
     ```
   - In `pass_commitment_coherence()` (`lines 382-383`): replace `except Exception: pass` with appending `PreflightFlag(type="preflight_internal_error", severity="CRITICAL", step_id="plan", description=f"Commitment store check failed internally: {exc}", remediation="Verify StateStore readability and permissions before executing")` so an unwritable or corrupt store fails **closed** instead of silently passing.
2. In `volition/scripts/executor.py`:
   - In `_emit_event()` (`lines 87-104`): return `bool` (`True` when `publish_event(...)` returns `True` or when `shared.state_store` is genuinely absent via `ImportError`; `False` when `publish_event(...)` returns `False` due to membrane rejection or raises an unexpected exception).
   - At the callsite in `execute_plan()`: when `_emit_event(...)` returns `False` for an execution event, mark the step outcome `status="error"`, `output_summary="Blocked by volition membrane policy"`, and `data["membrane_rejected"] = True` (never silently swallow a membrane refusal).

### Step 5 — Add null-baseline, prompt-variant spread, and prior-to-mention calibration to `volition/scripts/self_model.py`
*Dependencies:* Step 3 (uses fixed `classify_intent`).

1. In `volition/scripts/self_model.py` (reusing `classify.classify_intent` and `StateStore.get_handler_telemetry`; no equivalent calibration helpers exist):
   - Define fixed deterministic control tuples:
     - `_NULL_CONTROL_ACTIONS: tuple[str, ...]` (10 non-action utterances: `"hello there"`, `"the sky is blue"`, `"thank you"`, `"good morning"`, `"12345"`, `"meeting at 3pm"`, `"status update"`, `"noted"`, `"coffee break"`, `"weather is nice"`).
     - `_PROMPT_VARIANT_SETS: dict[str, tuple[str, ...]]` (3 paraphrases each for `code_edit`, `llm_call`, `web_search`, `security`).
   - Add `evaluate_null_baseline(threshold: float | None = None) -> dict[str, Any]`: calls `classify_intent(text, threshold=threshold, use_feedback=False)` for each null control; returns `{"trials": 10, "false_positives": int, "false_positive_rate": float, "max_null_score": float, "threshold": float}`.
   - Add `evaluate_prompt_variant_spread() -> dict[str, Any]`: calls `classify_intent(text, use_feedback=False)` per variant set; returns per-handler `{"expected": handler, "agreement_rate": float, "min_confidence": float, "max_confidence": float, "spread": float}`.
   - Add `check_prior_to_mention(plan: ActionPlan, outcomes: list[ActionOutcome], *, recorded_at: str | None = None) -> dict[str, Any]`: verifies every executed step in `outcomes` matches a pre-existing `plan.steps` entry and (when timestamps are supplied) that `recorded_at <= outcome_updated_at`, returning `{"ordered": bool, "violations": list[str]}`.
   - Extend `SelfModelSnapshot` with `null_baseline: dict[str, Any] = field(default_factory=dict)` and `prompt_variant_spread: dict[str, Any] = field(default_factory=dict)` (included in `to_dict()`), populate them inside `build_self_model()`, and render `## Null Baseline & Calibration Audit` and `## Prompt-Variant Robustness` sections in `render_iam_markdown()`.

### Step 6 — Replace dying Mercury (`2026-12-28` wind-down / `mercury-small` 404) and add pure-Python Dung grounded semantics to Rhetoric Pass 2
*Dependencies:* Step 0 (independent of Steps 1–5).

1. **Rhetoric decomposition provider order** (`rhetoric/scripts/toulmin/decompose.py`):
   - In `resolve_provider()` (`line 133`): reorder default search list from `["inception", "openai", "openrouter", "deepseek", "ollama"]` to `["openai", "openrouter", "deepseek", "ollama", "inception"]`.
   - When `"inception"` is selected, log `logger.warning("Inception Mercury API winds down on 2026-12-28; configure OPENAI_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, or OLLAMA_URL.")`.
   - In `decompose()` (`lines 173-175`): change default `api_base="https://api.openai.com"`, `model="gpt-4o-mini"`.
2. **Inland Empire VoiceLayer off `mercury-small`** (`inland-empire/scripts/inland_empire.py`):
   - Replace hardcoded `VOICE_BASE_URL = "https://api.inceptionlabs.ai/v1"` and `VOICE_MODEL = "mercury-small"` (`lines 57-58`) with env-driven resolution:
     - `INLAND_EMPIRE_VOICE_BASE_URL` (default `https://api.openai.com/v1`, or `{OLLAMA_URL}/v1` when `OLLAMA_URL` is set and no cloud key is set),
     - `INLAND_EMPIRE_VOICE_MODEL` (default `gpt-4o-mini`, or `OLLAMA_MODEL`/`llama3.2` when using Ollama),
     - `INLAND_EMPIRE_VOICE_API_KEY` (falling back to `OPENAI_API_KEY`, or `"ollama"` when `OLLAMA_URL` is set).
   - Remove the nonexistent `"mercury-small"` literal completely. When no voice credential/Ollama URL is configured, `VoiceLayer.available` is `False` and `surface()` performs **zero** network I/O and returns `"voice": None`.
3. **Pure-Python Dung grounded-semantics check in Rhetoric Pass 2** (`rhetoric/scripts/toulmin/validate.py`):
   - Add pure stdlib `compute_grounded_extension(arguments: set[str], attacks: set[tuple[str, str]]) -> set[str]` (no external deps; least fixed point of Dung's characteristic function):
     ```python
     def compute_grounded_extension(
         arguments: set[str],
         attacks: set[tuple[str, str]],
     ) -> set[str]:
         """Compute the unique grounded extension of a Dung argumentation framework."""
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
     ```
   - Add `_validate_rebuttal_grounding(graph: ArgumentGraph) -> list[Flag]` called from `_pass_inferential(graph)` (`lines 259-273`):
     - Build `arguments = {"claim"}`, `attacks: set[tuple[str, str]] = set()`.
     - For each `reb` in `graph.rebuttals` with `reb.severity in (RebuttalSeverity.CRITICAL, RebuttalSeverity.SIGNIFICANT)`:
       - Add `reb.id` to `arguments` and `(reb.id, "claim")` to `attacks`.
       - If `reb.addressed` and `(reb.response or "").strip()`: add `f"resp:{reb.id}"` to `arguments` and `(f"resp:{reb.id}", reb.id)` to `attacks`.
     - Compute `grounded = compute_grounded_extension(arguments, attacks)`.
     - If `"claim" not in grounded`: emit `Flag(type="claim_defeated_in_grounded_extension", severity=FlagSeverity.CRITICAL if any(r.severity == RebuttalSeverity.CRITICAL and not (r.addressed and (r.response or "").strip()) for r in graph.rebuttals) else FlagSeverity.WARNING, location="rebuttals", description=f"Claim is defeated in the grounded extension by unaddressed rebuttal(s): {defeating_ids}", remediation="Address or refute each critical/significant rebuttal with an explicit response", category=FlagCategory.INTEGRITY)`.
   - Verify no existing `rhetoric/scripts/toulmin/tests/` break: arguments with addressed rebuttals (or `MINOR` rebuttals only, or no rebuttals) keep `"claim" in grounded` and emit zero new flags.

### Step 7 — Build stdlib SQLite FTS5 (`bm25()`) local retrieval in `StateStore`, Encyclopedia `local_corpus`, and Inland Empire; remove broken `gitingest` HTML scraper & `cgcli` SurrealDB path
*Dependencies:* Steps 1 & 2.

1. **FTS5 local corpus schema & helpers** (`shared/state_store.py`):
   - In `_init_schema()` (`lines 69-182`), append `CREATE TABLE IF NOT EXISTS` / `CREATE VIRTUAL TABLE IF NOT EXISTS` DDL (new tables only — never bare `ALTER` on existing tables):
     - `local_documents (path TEXT PRIMARY KEY, root TEXT NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL, sha256 TEXT NOT NULL, indexed_at TEXT NOT NULL)`
     - `local_documents_fts USING fts5(path, title, content, content='local_documents', content_rowid='rowid', tokenize='porter unicode61')`
     - Three SQLite triggers (`local_documents_ai`, `local_documents_ad`, `local_documents_au`) keeping `local_documents_fts` automatically synchronized on insert/delete/update (zero index drift).
   - Add `StateStore` methods:
     - `_sanitize_fts_query(query: str) -> str`: tokenize with `re.findall(r"[A-Za-z0-9_]+", query)`, quote each token (`f'"{tok}"'`), join with `" OR "` (returns `""` if no tokens, preventing `sqlite3.OperationalError` on punctuation/operators).
     - `upsert_local_document(root: str, path: str, kind: str, title: str, content: str, sha256: str) -> None`
     - `delete_local_root(root: str) -> int`
     - `list_local_roots() -> list[dict[str, Any]]` (returns `[{"root": ..., "documents": int, "last_indexed_at": str}]`)
     - `search_local_documents(query: str, *, limit: int = 10, root: str | None = None) -> list[dict[str, Any]]`: queries `local_documents_fts` joining `local_documents` on `rowid`, ordered by `bm25(local_documents_fts) ASC` (more negative = better match), returning `path`, `root`, `kind`, `title`, `snippet` (`snippet(local_documents_fts, 2, '[', ']', '…', 24)`), `bm25_score`, `indexed_at`. Empty/non-token query returns `[]`.
2. **Encyclopedia `local_corpus` backend & removal of `gitingest` + `cgcli`** (`encyclopedia/scripts/encyclopedia.py`, `encyclopedia/resources/source_config.json`):
   - Add `local_corpus` to `KNOWN_SOURCES`, `load_source_config()` (`lines 132-148`), and `encyclopedia/resources/source_config.json` with `priority: 95` and top routing priority for `code_context` and `repository` (and available as an explicit `--sources local_corpus` on any query type).
   - Add `index_local_directory(path: Path, *, force: bool = False) -> dict[str, Any]` walking `.py`, `.md`, `.ts`, `.tsx`, `.js`, `.rs`, `.go`, `.json`, `.toml`, `.yaml`, `.yml` (skipping `.git`, `node_modules`, `__pycache__`, `.venv`, `venv`, `target`, `dist`, `.ruff_cache`, `.pytest_cache`; cap individual file read at 256 KB; for `.py` files prepend extracted `ast` top-level class/function names so symbol queries rank strongly). Store via `StateStore.get_instance().upsert_local_document(...)`.
   - Rewire CLI `encyclopedia.py index <path>`, `index-list`, and `index-delete <path>` (`lines 1763-1832`) onto `index_local_directory`, `list_local_roots`, and `delete_local_root` — works 100% offline with zero external packages.
   - Add `query_local_corpus(query: str, limit: int = 10, root: str | None = None) -> list[SearchResult]` using `StateStore.get_instance().search_local_documents(...)` and wire it into `execute_search()` (`lines 1458-1483`) with `source="local_corpus"`.
   - Rewire `execute_code(repo_path, query, depth)` (`lines 1664-1696`): if `Path(repo_path).exists()`, index/search it via `local_corpus` (zero network); if it is a remote `owner/repo` string with no local checkout, return `{"status": "error", "code": ErrorCode.NOT_FOUND.value, "message": f"Local path not found: {repo_path}. Clone locally and run 'encyclopedia.py index <path>' (remote gitingest HTML scraping removed)."}`.
   - **Clean cutover deletions**:
     - Remove `query_git_ingest()` (`lines 1213-1252`), `_get_codegraph_client()` (`lines 1751-1760`), `_fulltext_search`, `_vector_search`, `_rerank_candidates`, `query_codegraph`, and all `"mcp_git_ingest"` / `"codegraph"` entries in `encyclopedia.py` and `encyclopedia/resources/source_config.json`.
     - Delete `encyclopedia/scripts/cgcli/` and its 3 dead test files: `encyclopedia/tests/test_codegraph_embeddings.py`, `encyclopedia/tests/test_hybrid_search.py`, `encyclopedia/tests/test_query_expansion.py`.
3. **Inland Empire SQLite FTS5 upgrade** (`inland-empire/scripts/memory_libsql/client.py`):
   - In `initialize()` (`lines 145-182`), create `observations_fts USING fts5(entity_name, content, content='observations', content_rowid='id', tokenize='porter unicode61')` + `AFTER INSERT/DELETE/UPDATE` triggers (guarded in `try/except sqlite3.OperationalError` for remote `libsql` compatibility).
   - In `search_entities()` (`lines 391-444`), query `observations_fts` (`ORDER BY bm25(observations_fts) ASC`) unioned with entity-name FTS/prefix matches first, falling back to existing `LIKE` only when the sanitized FTS5 query has no tokens or `observations_fts` is unavailable.

### Step 8 — Delete the 5 dormant `shared/` modules and prune `shared/__init__.py`
*Dependencies:* Step 0 (do last so no new step accidentally imports them).

1. Confirm zero live imports with `grep -rnE "shared\.(mcp_client|credentials|session|response|context)\b" --include="*.py" .` (must match only `shared/__init__.py` and the files themselves).
2. Delete the 5 files:
   - `shared/mcp_client.py` (makes "zero subprocess / MCP spawning" structural)
   - `shared/credentials.py`
   - `shared/session.py`
   - `shared/response.py`
   - `shared/context.py`
3. Remove their 19 entries from `shared/__init__.py:_EXPORTS` (`lines 15-21`, `28-33`, `40-45`).

---

## Critical files & anchors

- `shared/config_check.py` (`SKILL_REQUIREMENTS`, `VAR_GROUPS`, `check_skill_config`, `require_skill_config`) — central source of truth for per-skill/per-capability gates and `stdout` JSON error contract.
- `volition/scripts/volition.py` (`VOLITION_DIR` `:46-49`, `_handle_code_edit` `:403-463`, `cmd_act` `:635-935`, `_wire_handler_dispatch` `:970-1027`, `main` `:1203-1315`) — wires offline AST `code_edit`, per-handler gates, single classification, and `COGNITIVE_CONSTRUCT_STATE_DIR` sandboxing.
- `volition/scripts/classify.py` (`DEFAULT_PROTOTYPES` `:114-171`, `_keyword_hits` `:185-190`, `classify_intent` `:251-446`) — word-boundary matching and keyword-only tie calibration.
- `shared/state_store.py` (`_init_schema` `:69-182`) — shared SQLite WAL substrate gaining trigger-synced FTS5 `local_documents` / `local_documents_fts`.
- `rhetoric/scripts/toulmin/validate.py` (`_pass_inferential` `:259-273`, `validate` `:607-676`) — pure-local 4-pass engine gaining Dung grounded-semantics rebuttal checking.

---

## Verification

Run ALL checks from `/home/svnbjrn/dev/cognitive-construct` with a **fully sanitized environment** (every `*_API_KEY`/`*_KEY`/`*_TOKEN`/`*_SECRET` unset, `HOME=/tmp/cc-verify-home`, `COGNITIVE_CONSTRUCT_STATE_DIR=/tmp/cc-verify-home/state`, `INLAND_EMPIRE_STATE_DIR=/tmp/cc-verify-home/ie`, `HTTPS_PROXY=http://127.0.0.1:9`) so zero network calls succeed and real `$HOME` is untouched:

1. **Static & test suite** (after Step 8, and after each step):
   ```sh
   ruff check --no-cache --select F811,F821 shared volition encyclopedia inland-empire rhetoric
   # Expected: 0 errors (down from 1)
   HOME=/tmp/cc-verify-home COGNITIVE_CONSTRUCT_STATE_DIR=/tmp/cc-verify-home/state \
     python3 -m pytest -q
   # Expected: all tests pass (existing + new), 0 writes to real ~/.volition/audit.log
   ```
2. **Step 1 (`model2vec` offline + Inland Empire visible degradation)**:
   - With `model2vec` installed & `HTTPS_PROXY=http://127.0.0.1:9`: `python3 -c "from shared.embeddings import encode; print(encode(['hello']).shape)"` → prints `(1, 256)` with zero network.
   - With `model2vec` absent (or monkeypatched `OSError`): `shared.embeddings.encode(['hello'])` returns `None` (no traceback); `inland_empire.py surface "kubernetes scaling"` returns `"partial": true` and `"degraded_reasons": ["model2vec_unavailable"]`.
3. **Steps 2 & 3 (Volition offline pipeline + provider registry + AST `code_edit` + `VOLITION_DIR` sandbox)**:
   - Zero keys, `HTTPS_PROXY=http://127.0.0.1:9`:
     - `python3 volition/scripts/volition.py act "add a docstring to classify_intent" --dry-run` → exit `0`, `handler == "code_edit"`, `confidence >= 0.65` (single `"Embedding model unavailable"` warning if `model2vec` absent — proving double-classify is gone).
     - `python3 volition/scripts/volition.py act "refactor StateStore"` → exit `0`, `status == "success"`, `outcomes[0].handler == "code_edit"`, locates `shared/state_store.py`, `"mode": "locate_only"`, `"applied": false`, zero HTTP calls.
     - `python3 volition/scripts/volition.py query llm "hi"` → exit `78` with valid JSON on **`stdout`**.
     - `GEMINI_API_KEY=dummy python3 volition/scripts/volition.py query llm "hi"` → does **not** exit `78` (reaches provider).
     - `INCEPTION_API_KEY=dummy python3 volition/scripts/volition.py query llm "hi"` → exits `78` (no longer falsely passes Volition's gate).
     - `DEEPSEEK_API_KEY=dummy python3 volition/scripts/volition.py query web "hi"` → exits `78` (gated specifically on `OPENAI_API_KEY`).
   - Confirm `~/.volition/audit.log` mtime/size on real `$HOME` did **not** change during the entire verification run.
4. **Step 4 (Fail-closed preflight & membrane)**:
   - Unit test monkeypatching `toulmin.validate.validate` to raise `RuntimeError` → `preflight_validate` returns `has_critical == True` with `preflight_internal_error`.
   - Unit test pointing `CommitmentStore` at an unwritable path / raising `sqlite3.OperationalError` → `pass_commitment_coherence` emits CRITICAL `preflight_internal_error`.
   - Unit test monkeypatching `publish_event` to return `False` → `execute_plan` marks step `status == "error"` with `data["membrane_rejected"] is True`.
5. **Step 5 (`self_model.py` null baseline & prompt-variant spread)**:
   - Zero keys: `python3 volition/scripts/volition.py self-model --json` → exit `0`, JSON contains `self_model.null_baseline.false_positive_rate == 0.0` (10 trials) and `self_model.prompt_variant_spread` with all 4 handlers; Markdown output includes `## Null Baseline & Calibration Audit` and `## Prompt-Variant Robustness`.
6. **Step 6 (Mercury replacement & Dung grounded semantics)**:
   - `grep -rn "mercury-small" --include="*.py" .` → **0 hits**.
   - Zero keys: `python3 inland-empire/scripts/inland_empire.py surface "deployment"` → exit `0`, `"voice": null`, zero outbound connections.
   - Unit test on `toulmin/validate.py`: synthetic `ArgumentGraph` with an unaddressed `RebuttalSeverity.CRITICAL` rebuttal emits CRITICAL `claim_defeated_in_grounded_extension`; setting `addressed=True, response="Mitigated by X"` restores `"claim" in grounded` and clears the flag.
7. **Step 7 (Encyclopedia FTS5 local corpus + `--dry-run` + `gitingest`/`cgcli` removal)**:
   - Zero keys, `HTTPS_PROXY=http://127.0.0.1:9`:
     - `python3 encyclopedia/scripts/encyclopedia.py search "python asyncio" --dry-run` → exit `0`, `"status": "dry_run"`.
     - `python3 encyclopedia/scripts/encyclopedia.py index .` → exit `0`, returns indexed document count > 0.
     - `python3 encyclopedia/scripts/encyclopedia.py index-list` → exit `0`, lists repo root.
     - `python3 encyclopedia/scripts/encyclopedia.py search "PRAGMA journal_mode WAL" --sources local_corpus` → exit `0`, returns `shared/state_store.py` ranked by `bm25()` with `source == "local_corpus"`.
     - `python3 encyclopedia/scripts/encyclopedia.py code "owner/nonexistent-repo" "what is it"` → exit `!= 0`, `"status": "error"` (never HTML + `"status": "success"`).
   - `ls encyclopedia/scripts/cgcli 2>/dev/null` → absent.
8. **Step 8 (Zero subprocess / dormant module deletion)**:
   - `grep -rn --include="*.py" -E "subprocess|os\.system|Popen|shutil\.which|ClientSession" shared volition encyclopedia inland-empire rhetoric` → **0 hits**.
   - `python3 -c "import shared; [getattr(shared, n) for n in shared.__all__]"` → exits `0` with all exported symbols resolvable.

---

## Assumptions & contingencies

- **User-selected scope boundaries:** (1) Workhorse + Encyclopedia local corpus (`workhorse_plus_local_corpus`); (2) Volition `code_edit`/`edit` is locate + deterministic `difflib` preview only (`applied: false`, `"mode": "locate_only"`, never mutating files on disk); (3) stdlib SQLite FTS5 (`bm25()`) only for local retrieval, removing broken `cgcli`/SurrealDB; (4) move Rhetoric `plan` default off Inception/Mercury and add pure-Python Dung grounded semantics to `toulmin/validate.py` Pass 2.
- **Contingency — concurrent edits move anchors before execution:** If Step 0 finds any anchor SHA changed since `07:58:35Z` (`shared/state_store.py` `1e741d88`, `volition.py` `495a7d57`, `classify.py` `0b9f06b9`, `executor.py` `8e2899aa`), re-read the changed file in full and adapt line anchors without overwriting concurrent additions (`recovery.py`, `self_model.py`, `skill_miner.py`, `fact_ledger`).
- **Contingency — `model2vec` not installed in the execution venv:** Every CLI and test in Steps 2–8 MUST pass both *with* `model2vec` absent (triggering Step 1's clean fallback + Step 3's word-boundary keyword path) and *with* `model2vec` installed (using the cached `minishlab/potion-base-8M` snapshot offline via `force_download=False`).
- **Contingency — existing `test_executor.py` / `test_classify.py` assertions on `code_edit` or `text_edit`:** Only update assertions that pin `DEFAULT_PROTOTYPES`'s old `code_edit.fallback_chain == ["text_edit"]` (`test_planner.py:195`) or the old LLM-proxied `_dispatch_code_edit` behavior; keep all generic fallback-chain tests intact by preserving `HandlerConfig.fallback_chain` support.
