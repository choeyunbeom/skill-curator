# Data: what the harness expects, and what the experiments used

**No datasets are redistributed in this repository.** The harness is data-agnostic — it runs
whatever CSVs the skills in your library actually reference — so inputs are supplied by whoever
runs it. This file records provenance and licences for the data the dissertation experiments
used, so those runs can be reconstructed and so the licence position is explicit.

## What you need to supply

| Purpose | What | Where the code looks |
|---|---|---|
| Benchmark evaluation (ON/OFF success, hit@k, tokens) | InfiAgent-DABench `da-dev` questions, labels and tables | `$DABENCH_DIR`, else `../InfiAgent/examples/DA-Agent` relative to `harness/` |
| Health probes on real data | the original-schema CSVs your skills were written against | `harness/modules/task_stream.py` (`eval_data_map`) |
| Staleness diagnosis | drifted versions of those CSVs | `harness/skill_library/drift_data/` (`harness/make_drift_data.py` regenerates them) |
| Skill-generating agent | the generator repo, for its LLM session layer | `$GA_DIR`, else `../GenericAgent` |

Nothing is required for `python run_experiment.py --curate-only`: with no CSVs present, health
probes fall back to canonical synthetic probes generated in memory, and the curation decision is
still fully deterministic.

## What the experiments used

| Dataset | Source | Licence | Used for |
|---|---|---|---|
| InfiAgent-DABench tables (`insurance.csv`, `titanic.csv`, …) | [InfiAgent-DABench](https://arxiv.org/abs/2401.05507) | **CC BY-NC 4.0** (data) — non-commercial, academic use; cite the paper | primary evaluation, health probes |
| DABench scoring code (`eval_closed_form.py`) | same repo | Apache 2.0 (code) | closed-form answer scoring |
| `products-*.csv` | [datablist/sample-csv-files](https://github.com/datablist/sample-csv-files) | **no explicit licence** (public sample-data repo; values generated with Python Faker, so no real persons or entities) | corpus tasks, dedup probes |
| drifted CSVs (`*_drift.csv`) | derived from the two above by renaming column headers only (`harness/make_drift_data.py`) | inherits the source licence | organic staleness / staleness diagnosis |

The `products-*.csv` licence position — a public sample-data repository with no stated licence —
is one reason nothing is redistributed here.

## On "organic" drift

Drift is applied to **data**, never to skills. `make_drift_data.py` renames column headers only
and leaves every row byte-identical, following documented real-world drift patterns (case
convention change, unit made explicit in the name, word→abbreviation rename). Skills are never
edited to look stale; they break — or don't — exactly as written. The rename maps are written
next to the outputs as `drift_rename_map.json` for provenance.
