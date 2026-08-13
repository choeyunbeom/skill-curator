# skill-curator — behaviour-aware deduplication and regret-aware pruning for append-only skill libraries

Self-evolving LLM agents write skills to a library and never take anything out. The library
grows monotonically, so duplicates accumulate, skills silently rot as the data they were
written against drifts, and every retrieval slot spent on a dead skill is prompt budget spent
on nothing. Deleting is the risky part: remove the one skill that was a task's only solver and
you have made the agent worse, invisibly.

This repository is the research harness for an MSc dissertation on doing that deletion safely.
It curates a real, LLM-generated skill corpus in three stages and measures what the curation
cost:

- **Behavioural deduplication** — two skills are duplicates when they *behave* identically on a
  battery of executed probes, not when their text or embeddings look similar. Paraphrased code
  and near-identical code are treated the same way: by running them.
- **Two-axis health** — *removal* is decided by whether a skill is runnable on the schema it
  will actually face at evaluation time. *Staleness* (worked before, broken under drift) is a
  separate diagnosis that flags without removing.
- **Deletion-regret accounting** — every removal is replayed against the task stream with a
  behavioural solver oracle, so the cost of pruning is measured rather than assumed.

Everything runs outside the skill-generating agent. The generator is treated as a black box and
is never modified (the *flat-harness* design), so the curation layer is portable to any agent
that persists skills as files.

## Headline result

Curating an 8-skill corpus down to 3, evaluated on InfiAgent-DABench (257 closed-form tasks ×
3 seeds, `gemini-2.5-flash-lite`, temperature 0, k=5, lexical retrieval, no embeddings):

| | curated (ON, \|3\|) | append-only (OFF, \|8\|) |
|---|---|---|
| Task success | 45.8 ± 1.5 % | 47.5 ± 1.0 % |
| hit@k | 91.8 % | 97.7 % |
| Tokens / task | **1687** | 2013 |
| Library size | **3** | 8 |
| Deletion regret | **0.0 %** (5 removals) | — |

Read as: **a 62 % smaller and 16 % cheaper library with no measured success cost and zero
deletion regret.** The success intervals overlap by 0.8 pp at n=3, which is low power — this is
*no measured difference*, not a demonstration of equivalence. The hit@k drop is real, and it is
**dead coverage**: on the 10 tasks the curated run failed with nothing relevant retrieved, none
of the 5 removed skills can solve the task either. They were padding retrieval slots.

Latency is deliberately not claimed in either direction: it is dominated by API round-trips,
and the per-seed direction is inconsistent.

Full numbers, per-module ablation and the caveats: **[docs/RESULTS.md](docs/RESULTS.md)**.

## The finding that matters most

Health must be judged on the data the skill will face **at deployment time**, not on the data
it was authored against.

An early version of the health monitor judged skills against the drifted CSVs. That kept a
skill written for the drifted schema (`charges_usd`), which then entered the retrieved context
for original-schema tasks and contaminated the prompt — while solve-level deletion regret
reported nothing, because the skill had not been *deleted*. Judging health on the evaluation
world instead removed that skill, and the residual contamination went to 0/34.

Two things follow. Safe curation requires the health-reference data to match deployment data.
And deletion regret, measured at solve level, is blind to the harm a *retained* skill does by
occupying context. See [docs/RESULTS.md](docs/RESULTS.md#disjoint-data-worlds).

## Run the curation decision in 10 seconds

No API key, no LLM call, no benchmark clone, no data to download — the curation pipeline is fully
deterministic and falls back to synthetic in-memory probes when no CSVs are present:

```bash
pip install -r requirements.txt
cd harness && python run_experiment.py --curate-only
```

You get the full decision report: which skills merged into which (with the probe outputs that
proved behavioural equivalence), which failed health on the evaluation schema, the lifecycle
transitions, and the removals registered for regret replay — ending in `8 -> 3 (-62%)` with
`t3/t4/t5` surviving. Same seed and config always produce the same decisions.

```bash
cd harness && python -m pytest      # 45 passed, 24 skipped on a bare clone
```

The 24 skips are the tests that need external inputs — the benchmark clone, the generator's venv,
or drifted CSVs. With the benchmark clone in place: 60 passed, 9 skipped. Nothing fails for want
of an asset.

## Reproducing the full evaluation

The evaluation arm needs two external repositories, cloned as siblings of `harness/`:

```
skill-curator/
├── harness/          # this repo
├── InfiAgent/        # git clone https://github.com/InfiAgent/InfiAgent  (DABench tasks + scorer)
└── GenericAgent/     # the skill-generating agent (provides the LLM session layer)
```

Both locations are overridable: `DABENCH_DIR` and `GA_DIR`. Input data is yours to supply — no
datasets are redistributed here; see [DATA_LICENSES.md](DATA_LICENSES.md) for what goes where and
what the reported experiments used.

```bash
export DABENCH_DIR=/path/to/InfiAgent/examples/DA-Agent
GA=../GenericAgent/.venv/bin/python

$GA run_experiment.py --smoke        # ~10 tasks, 1 seed, end-to-end
$GA run_experiment.py                # 257 tasks × ON/OFF × seeds [0,1,2]
$GA run_ablation.py --seeds 0,1,2    # per-module ablation
python make_results_table.py logs/e5_run_20260716_005839.json
python make_figures.py               # needs matplotlib
```

Why the generator's venv: the evaluator deliberately reuses the generator's own LLM session
layer instead of opening a second client, so corpus generation and evaluation cannot drift onto
different models — the proposal forbids mixing them. That is also why `llmcore` is not in
`requirements.txt`; it is not a PyPI package. No API key is ever read from this repository.

## Layout

```
harness/
  modules/
    dedup_engine.py       behavioural-equivalence dedup (executed probes, no embeddings)
    health_monitor.py     failure rate, staleness, orphaned index entries
    lifecycle_manager.py  active -> stale -> deprecated -> archived
    regret_tracker.py     deletion regret with a behavioural solver oracle
    retrieval.py          lexical top-k retrieval
    code_executor.py      sandboxed execution of LLM-written solver code
    evaluator.py          maintenance ON/OFF benchmark evaluation
    sandbox.py            isolated skill execution
    task_stream.py        health probes: eval-world vs drift-world data
    skill_model.py        shared types (Skill, HealthRecord, MergeCandidate, Metrics)
  skill_library/
    raw/                  the append-only corpus, immutable — the maintenance-OFF baseline
    curated/              working copy curation operates on
    archived/             removed skills (moved, recoverable — archived is not deleted)
    drift_data/           organically drifted CSVs the corpus was partly authored against
  run_experiment.py       accumulate -> curate -> evaluate
  run_ablation.py         per-module ablation
  collect_corpus.py       drives the generator headlessly to harvest the corpus
  analyze_*.py            non-determinism, prompt-contamination and dead-coverage analyses
  make_figures.py         figures  ·  make_results_table.py  results tables
  configs/experiment.yaml pinned model, seeds, k, thresholds
  logs/                   the run logs every number in docs/RESULTS.md is read from
  tests/                  unit + determinism tests
docs/                     RESULTS.md, architecture.md, reproducibility.md, figures/
```

## Design rules the code holds to

- **The generator is never modified.** Curation is entirely external to it.
- **No embedding or text pre-filter in dedup.** A similarity pre-filter would reinstate exactly
  the blind spot behavioural equivalence exists to remove; blocking is done with behavioural
  fingerprint bucketing.
- **No synthetic degradation.** Skills are never edited to make them look stale. Staleness
  arises organically: upstream data changes, the skill stays as written.
- **`archived` ≠ deleted.** Removed skills are moved to `archived/` and remain recoverable.
- **Deterministic transitions.** Same seed and config ⇒ identical curation decisions, enforced
  by per-module tests. The one non-deterministic step is the LLM scoring call, which is
  measured rather than hidden: see [docs/reproducibility.md](docs/reproducibility.md).
- **Sandbox failures never crash a run.** A skill that raises is a health signal, not an outage.

## Honest limitations

- **Deletion regret 0 % rests on 5 removed skills.** The result is structural rather than lucky
  — a merged duplicate is regret-free by construction, three of the removals cannot execute at
  all, and one raises `KeyError` on the evaluation schema — but 5 removals is a thin base for
  the headline safety metric. The untested case is a runnable, non-duplicate skill pruned on
  health thresholds; this corpus does not contain one.
- **n=3 seeds.** Enough for confidence intervals, not enough to establish equivalence.
- **Success cannot improve here, for a structural reason.** The benchmark evaluates on the
  original schema while drift lives in separate CSVs, so drift never degrades the append-only
  baseline and curation has no lost performance to recover. This bounds what the success metric
  can show; it is discussed in [docs/RESULTS.md](docs/RESULTS.md#why-success-cannot-improve).
- **Dependency drift is not implemented.** Schema drift is; version-level drift (e.g. APIs
  removed in pandas 3.0) is designed but not exercised by this corpus.
- **8 skills is a small corpus,** deliberately real (LLM-generated, not authored) rather than
  large.

## Provenance and licences

- Code: MIT ([LICENSE](LICENSE)).
- Skill files under `harness/skill_library/` are **verbatim generator output**, kept byte-for-byte
  including the absolute paths in their comments. They are experimental data; editing them would
  invalidate the corpus.
- **No datasets are redistributed.** The harness runs on whatever data your library's skills
  reference. Benchmark data (InfiAgent-DABench) is CC BY-NC 4.0 and must be cloned separately; its
  scoring code is Apache 2.0. Full provenance for what the experiments used, and what the code
  expects where: [DATA_LICENSES.md](DATA_LICENSES.md).

## Status

Experiments are complete; the dissertation (MSc Data Science & AI, University of Liverpool) is
in write-up. This repository is the code and log artifact — the numbers here are read from
`harness/logs/`, and the write-up itself is not included.
