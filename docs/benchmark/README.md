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

## Why the state directories are duplicated

`setup.sh` seeds one pristine memory store and clones it per arm
(`state/ie` for arm B, `state/ie-armA` for arm A, and likewise
`state/cc` / `state/cc-armA`). The memory tasks write to the store — `remember`
and `forget` — so a shared store would let one arm's writes show up in the other
arm's results.

## What the harness does *not* do

It does not stub the repo's **library** modules, only the four CLI entrypoints.
That is deliberate and it is what limits the conclusion: arm A drove the repo's
own library (`toulmin.validate`, `MemoryClient`, `cross_llm_mcp`), so the run
falsifies the CLI wrapper layer, not the library. See §3 of the benchmark
report.
