# Results

Every number below is read from a log file in `harness/logs/`, cited per table. Regenerate with
`python harness/make_results_table.py <log>` and `python harness/run_ablation.py`.

## Setup

| | |
|---|---|
| Benchmark | InfiAgent-DABench, 257 tasks, closed-form scoring (`eval_closed_form`, exact / 1e-6 tolerance) |
| Model | `gemini-2.5-flash-lite`, temperature 0 |
| Seeds | [0, 1, 2] |
| Retrieval | lexical, k=5, no embeddings |
| Curation | 8 → 3 skills. Removed: t6 (merged duplicate), t9 (unrunnable on the eval schema), t2/t7/t8 (born broken). Survivors: t3, t4, t5 |

Curation is deterministic: same seed + config ⇒ identical decisions. The LLM scoring layer is
not, and its noise floor is measured — see [reproducibility.md](reproducibility.md).

## Main result — maintenance ON (curated, |3|) vs OFF (append-only, |8|)

Log: `harness/logs/e5_run_20260716_005839.json`. 95 % t-CI, df=2, t=4.303.

| Metric | ON (\|3\|) | OFF (\|8\|) |
|---|---|---|
| Task success (%) | 45.8 ± 1.5 [44.3, 47.3] | 47.5 ± 1.0 [46.5, 48.4] |
| — per seed | 45.1 / 45.9 / 46.3 | 47.1 / 47.5 / 47.9 |
| hit@k (%) — primary retrieval metric | 91.8 | 97.7 |
| hit@k, outcome-gated (%) | 90.1 | 95.6 |
| precision@k (%) — size-biased, see below | 56.3 | 80.9 |
| precision@k, outcome-gated (%) | 54.4 | 78.9 |
| Tokens / task | 1687 | 2013 |
| Latency / task (s) | 3.02 ± 0.24 | 2.87 ± 0.34 |
| Library size | 3 | 8 |
| **Deletion regret** | **0.0 %** (5 removed) | — |

**Success: no measured difference.** The nominal 1.7 pp gap favours OFF, but the intervals
overlap by 0.8 pp and n=3 is low power. This supports *no measured harm from curation*; it does
not establish equivalence, and it is not claimed to.

**Tokens: −16 %, the robust effect.** Measured over all 257 tasks × 3 seeds, a direct
consequence of fewer skills entering the prompt context. Library size: −62 %.

**Latency: no claim, either direction.** ON [2.78, 3.26] vs OFF [2.53, 3.22] overlap heavily and
the per-seed direction is inconsistent (ON 2.99/3.13/2.95, OFF 3.03/2.77/2.82). Latency here is
dominated by network round-trips to the API rather than prompt length, so the token saving does
not surface as a latency change.

### Retrieval: the hit@k gap is dead coverage

hit@k falls by 5.8 pp raw and 5.5 pp outcome-gated. The gap surviving outcome gating means it is
a genuine coverage loss, not the padding artefact that deflates precision@k. What was lost was
coverage that could never have paid off:

> On the 10 tasks where the curated run failed with no relevant skill retrieved, **none of the 5
> removed skills solves the task** — verified by executing them against the task with the
> deletion-regret behavioural solver. Deletion regret is 0.

So the correct reading is: *a small drop in dead coverage was traded for a 62 % smaller and 16 %
cheaper library at no measured success cost.* Coverage was not maintained; what was given up was
worthless.

**Why precision@k is reported but not used as the primary metric.** With |lib| < k, the smaller
library's top-k is padded with irrelevant slots, so precision@k structurally penalises exactly
the outcome curation is meant to produce. hit@k is size-fair. Separately, relevance here is
lexical: skills enter the prompt as context rather than being retrieved and invoked, so
"invoked in a successful solution" is not observable in this design.

## Per-module ablation

Logs: `harness/logs/ablation_20260716_141232.json` + `harness/logs/dedup_moreseeds_20260717_124432.json`.

| Condition | \|lib\| | Success (95 % CI) | hit@k | Tokens |
|---|---|---|---|---|
| none (append-only) | 8 | 47.5 ± 1.0 (n=3) | 97.7 | 2013 |
| dedup only | 7 | 43.0 ± 4.7 (n=6) † | 97.7 | 1867 |
| health only | 4 | 44.4 ± 1.0 (n=3) | 92.2 | 1856 |
| full (dedup + health) | 3 | 45.8 ± 1.5 (n=3) | 91.8 | 1687 |

- **Dedup is lossless compression.** It merges a behavioural duplicate (8→7, −146 tokens) with
  hit@k unmoved at 97.7 %.
- **Health is hygiene.** It removes skills that cannot run on the evaluation schema (8→4),
  trading a 5.5 pp hit@k drop — the dead coverage above — for a further −157 tokens.
- **Read module contribution from the deterministic metrics** (size, hit@k, tokens), and treat
  ablation success as a stability check only. Removing a single skill perturbs the prompt on up
  to 31 % of tasks (t6 is retrieved on 81/257), which under the ~15 % flip floor makes
  ablation-level success noise-dominated.

† **Disclosure: dedup-only ran 6 seeds, not 3.** Seed 0 came in as a low outlier (0.370), so
three confirmatory seeds were added; they converge on the append-only baseline
(0.463 / 0.459 / 0.479). All six are reported and the wide ±4.7 interval is kept. The extra
seeds were run to *check* an anomaly, not to select a result.

## Disjoint data worlds

The load-bearing methodological finding. Health has to be judged on the data a skill will face
at evaluation time, not the data it was written against.

Judging health against the *drifted* CSVs kept skill t9, which was authored for the drifted
schema (`charges_usd`). t9 then entered the retrieved context on original-schema insurance tasks
and contaminated the prompt (tasks 26/27), while solve-level deletion regret reported nothing —
t9 had been *retained*, not deleted, and regret only looks at removals. Re-anchoring health on
the evaluation-world schema removed t9 and drove the residual contamination to 0/34.

Two consequences:

1. **Safe curation requires health-reference data to match deployment data.** A skill can be
   perfectly healthy in the world it was born in and actively harmful in the world it is used in.
2. **Solve-level deletion regret has a blind spot:** the contextual harm done by a skill that is
   *kept*. Regret measures the cost of removal; nothing in it measures the cost of retention.

This also motivates the **two-axis health** split. *Removal* is decided by runnability on the
evaluation-world schema. *Staleness* — worked on the original data, broken under drift — is a
diagnosis that flags a skill without removing it. Without the split there is no coherent answer
to "why is a `SyntaxError` classified as staleness?".

## Why success cannot improve here

The evaluation cannot show a success gain from curation, for a structural reason worth stating
plainly rather than burying: DABench evaluates on the **original** schema, while the drift lives
in separate CSVs the benchmark never touches. Drift therefore never degrades the append-only
baseline, so there is no lost performance for curation to recover. The measurable payoff is
confined to cost (tokens, library size) and safety (regret) — which is what the tables report.

A design where the same data both drifts and is evaluated on would let curation show a success
gain; that is a different experiment, and the disjointness above is precisely the thing that
makes it hard to build honestly.

## Deletion regret: 0 % is structural, not luck

Per removed skill:

| Removed | Why it cannot be a unique solver |
|---|---|
| t6 | merged into a behaviourally equivalent survivor — regret-free by construction |
| t2, t7, t8 | cannot execute at all, so can never solve any task |
| t9 | raises `KeyError` on the evaluation schema |

The residual risk is therefore not "we got lucky at n=5". It is the case this corpus never
presents: **a runnable, non-duplicate skill pruned on health thresholds.** Growing the corpus to
12–15 skills to exercise that case is the clearest next step.

## Non-determinism floor

At temperature 0 the same task flips outcome across identical runs on **39/257 = 15.2 %** of
tasks (50/257 = 19.5 % at temperature 1). Flip rate rises with difficulty: easy 28.1 % < medium
37.2 % < hard 41.2 %. The curation pipeline itself is fully deterministic; the endpoint ignores
`seed`. Details and the temperature-0 bug that surfaced this: [reproducibility.md](reproducibility.md).

## Figures

| | |
|---|---|
| [Architecture](figures/fig_3_1_architecture_mpl.png) | the flat-harness pipeline; the generator sits outside the boundary |
| [Library size](figures/fig_4_1_library_size.png) | 8 → 3 (−62 %) |
| [Tokens](figures/fig_4_2_tokens.png) | 2013 → 1687 (−16 %) |
| [Ablation](figures/fig_4_3_ablation.png) | per-module, deterministic metrics only (no CIs shown) |
| [Success CIs](figures/fig_4_4_success_ci.png) | overlapping intervals — no measured difference |

Regenerate: `python harness/make_figures.py` (requires matplotlib). Latency is deliberately not
plotted, since no claim is made about it.
