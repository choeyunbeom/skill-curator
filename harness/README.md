# harness

The curation pipeline for the thesis *Safe Automated Curation of Append-Only Skill
Libraries in Self-Evolving LLM Agents*. GenericAgent (GA) is used only as a skill
generator and is never modified; all curation lives here (the flat-harness design).

## Layout

```
modules/            # the pipeline (see module ↔ proposal mapping below)
skill_library/
  raw/              # immutable, append-only corpus GA produced (the maintenance-OFF library)
  curated/          # working copy curation operates on (raw is never mutated)
  archived/         # skills moved out by lifecycle (archived != deleted, recoverable)
configs/experiment.yaml   # pinned params (model, seeds, k, tolerances) — matches the proposal
logs/               # per-run JSON (E5 results, decision logs)
tests/              # unit + determinism tests (run with the GA venv, see below)
collect_corpus.py   # E1 driver: runs GA headlessly and harvests skills into raw/
run_experiment.py   # orchestrator: accumulate → curate → evaluate (ON/OFF, ≥3 seeds)
```

## Running

Everything must run under the GA virtualenv, because the evaluator reuses GA's own LLM
session layer (`llmcore.fast_ask`) and the sandbox needs GA's pandas/numpy:

```bash
GA=../GenericAgent/.venv/bin/python
export DABENCH_DIR=../InfiAgent/examples/DA-Agent   # optional; this is the default

# tests (60 pass, 9 skip with the DABench clone present;
#        45 pass, 24 skip on a bare checkout — nothing fails for a missing asset)
$GA -m pytest

# smoke: ~10 tasks, 1 seed, end-to-end (curate → ON/OFF eval → regret)
$GA run_experiment.py --smoke

# full run: 257 DABench tasks × ON/OFF × seeds [0,1,2]
$GA run_experiment.py
```

## Pipeline (what `run_experiment.py` does)

1. **accumulate** — load `raw/` skills. `raw/` stays immutable (it is the uncurated OFF
   baseline); curation runs over a fresh copy in `curated/`.
2. **curate** — dedup (E2) → health (E3) → lifecycle (E3). Removed skills (merged
   duplicates, deprecated/archived) are registered with the regret tracker (E4).
3. **evaluate** — maintenance ON (curated library) vs OFF (raw library) on InfiAgent-DABench.
   Each task is solved with a two-turn code-interpreter loop: the LLM writes pandas code,
   it runs in the sandbox, its real output is fed back, and the `@answer[value]` token is
   scored with DABench's closed-form `eval_closed_form` (exact / float tol 1e-6). Then the
   task stream is replayed against the curated library to measure deletion regret (E4).

## Module ↔ proposal mapping

| File | Goal | Role |
|---|---|---|
| `skill_model.py` | — | Shared data model (Skill, HealthRecord, ...) |
| `dedup_engine.py` | E2 | Behavioural-equivalence dedup (no embeddings) |
| `health_monitor.py` | E3 | Failure rate / staleness / orphan index entries |
| `lifecycle_manager.py` | E3 | active → stale → deprecated → archived |
| `regret_tracker.py` | E4 | Deletion regret (the differentiating metric) |
| `retrieval.py` | E5 | Local top-k skill retrieval (lexical, no embeddings) |
| `code_executor.py` | E5 | Sandboxed execution of LLM-generated solver code |
| `evaluator.py` | E5 | maintenance ON/OFF DABench evaluation |
| `sandbox.py` | — | Isolated skill execution |
| `run_experiment.py` | — | accumulate → curate → evaluate orchestration |

## Core principles (do not drift)

- **Never modify GA internals** — curation is fully external.
- **No embedding pre-filter** — dedup uses behavioural fingerprint bucketing only.
- **No synthetic degradation** — staleness comes from organic drift.
- **archived ≠ deleted** — archived skills are moved, recoverable.
- **Deterministic transitions** — same seed/config ⇒ same curation decision. (The eval LLM
  call is the one non-deterministic step: the Gemini OpenAI-compatible endpoint ignores
  `seed`, so temperature is pinned to 0 for near-determinism and the seed is recorded as
  the run label.)
- **Sandbox errors are caught, never crash the run.**
