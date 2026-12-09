# Benchmark harness

The harness behind `docs/standalone-pivot-benchmark.md`. It reproduces the
20-task blind-judge run that decides whether the standalone local-core pivot is
worth building.

| File | What it is |
|---|---|
| `method.md` | The arm-A contract and the judge prompts, verbatim — the method travels with the harness |
| `tasks.json` | The 20 requests and their scoring rubrics |
| `graph_*.json` | Argument-graph fixtures for the rhetoric tasks |
| `setup.sh` | Sanitized environment, seeded memory store, one arm-A working copy per task with the four skill entrypoints stubbed |
| `run_arm_b.sh` | Invokes the repo's own CLIs for every task and records stdout/stderr/exit code/elapsed time |
| `assemble_arm_b.py` | Builds the per-task arm-B answer artifacts and `armB.json` |
| `aggregate.py` | Maps the blind-judge verdicts back to the arms, computes the objective rubric hits, and reports position bias |
| `decisive/build_foreign.py` | Builds the repo-independent `ledgerflow/` microservice and 4 foreign argument graphs |
| `decisive/tasks.json` | The 12 repo-independent tasks and their objective rubrics (`D1–D12`) |
| `decisive/run_arm_b.py` | Runs the deterministic library (zero LLM, idempotent state dir) on `D1–D12` (~8 ms total) |
| `decisive/run_neutral_arm_a.sh` | Runs `D5`, `D8–D11` in neutral-dir zero-memory `omp -p` processes with non-empty + broad leak audits |
| `decisive/aggregate_decisive.py` | Re-derives the A2, A3, and combined 12-task verdicts, quality means, rubric hits, and D6/D7 patch applyability |

## Running it

```bash
bash docs/benchmark/setup.sh            # ~15 s: seeded state + 20 repo copies
bash docs/benchmark/run_arm_b.sh         # ~5 s: 25 CLI invocations
python3 docs/benchmark/assemble_arm_b.py # builds armB.json
```

Arm A is 20 agent runs (one per task in `tasks.json`); its contract is in
`method.md`. Write each answer to `$CC_BENCH_DIR/results/armA/<id>.answer.txt`
and the elapsed seconds into `$CC_BENCH_DIR/results/armA.json`, then:

```bash
python3 docs/benchmark/aggregate.py
```

`CC_BENCH_DIR` defaults to `/tmp/cc-bench`.

## Running the 12-task Decisive Experiment (`decisive/`)

All four decisive scripts default to `CC_DECISIVE_DIR=/tmp/cc-decisive`:

```bash
python3 docs/benchmark/decisive/build_foreign.py        # builds foreign ledgerflow/ + fixtures
python3 docs/benchmark/decisive/run_arm_b.py            # Arm B: library on foreign inputs (~8 ms)
bash docs/benchmark/decisive/run_neutral_arm_a.sh       # Arm A3: D5, D8-D11 in neutral omp -p (LEAK_HITS=0)
```

Run the 7 pure input→output tasks (`D1–D4`, `D6–D7`, `D12`) via stateless `completion()`
(no `cwd`, no memories, no plan text) into `$CC_DECISIVE_DIR/results/armA_clean_stateless.json`,
score both partitions with the 2-pass order-swapped judge in `method.md`, then verify all
published numbers:

```bash
python3 docs/benchmark/decisive/aggregate_decisive.py
```

## Why the state directories are duplicated

`setup.sh` seeds one pristine memory store and clones it per arm
(`state/ie` for arm B, `state/ie-armA` for arm A, and likewise
`state/cc` / `state/cc-armA`). The memory tasks write to the store — `remember`
and `forget` — so a shared store would let one arm's writes show up in the other
arm's results.

## The arm-A copy must not contain the rubric or the results

`setup.sh` strips `docs/benchmark/` and `docs/standalone-pivot-benchmark.md` from
every arm-A working copy, and **fails loudly** if either is still present.

This matters: `tasks.json` carries each task's `must_contain` / `anti_contains` /
`nice_to_have` rubric, and the report carries the published verdicts and the
judge's per-task notes. An agent that reads either can tailor its answer to the
scoring or to the previous verdict. The published run predates both files — the
arm-A copies were built at 20:51, the rubric and report were written at 21:16 and
21:18 — so **the published numbers come from a clean run**; the strip exists so
that a re-run is clean too.

If you re-run with your own copy step, reproduce the strip. A useful check after
building the copies:

```bash
ls "$CC_BENCH_DIR"/armA/*/docs/benchmark          # must be empty/absent
ls "$CC_BENCH_DIR"/armA/*/docs/standalone-pivot-benchmark.md   # must be absent
```

## What the harness does *not* do

It does not stub the repo's **library** modules, only the four CLI entrypoints.
That is deliberate and it is what limits the conclusion: arm A drove the repo's
own library (`toulmin.validate`, `MemoryClient`, `cross_llm_mcp`), so the run
falsifies the CLI wrapper layer, not the library. See §3 of the benchmark
report.
