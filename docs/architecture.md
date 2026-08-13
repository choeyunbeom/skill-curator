# Architecture

![the flat-harness curation pipeline](figures/fig_3_1_architecture_mpl.png)

## The flat-harness boundary

The skill-generating agent is treated as a black box. The harness never inspects or modifies how
skills are produced — only the library they land in. Everything on the curation side reads and
writes files, so the same pipeline applies to any agent that persists skills as scripts.

Practically that means one hard rule: **the generator's source is never edited.** Where its
behaviour needed changing (pinning temperature, capping output tokens, retrying error bodies
returned as HTTP 200), the harness wraps it from outside instead.

## The pipeline

```
raw/  (append-only, immutable)
  │
  ├─ accumulate ─────────► load skills; raw/ is never mutated, it *is* the maintenance-OFF baseline
  │
  ├─ dedup (behavioural) ─► execute every skill on a probe battery, bucket by output fingerprint
  │                          identical behaviour ⇒ merge; survivor kept, duplicate archived
  │
  ├─ health (two axes) ───► REMOVAL: is the skill runnable on the eval-world schema?
  │                          STALENESS: did it work before and break under drift? (diagnosis only)
  │
  ├─ lifecycle ───────────► active → stale → deprecated → archived (thresholded, deterministic)
  │
  └─ regret replay ───────► for every removal, could it have solved a task no survivor solves?
                             answered by executing it, not by inspecting its text
       │
       ▼
curated/  ───► evaluated against raw/ on the benchmark: success, hit@k, tokens, latency, size
```

`archived/` is a move, not a delete. Every removal stays on disk and recoverable, which is what
makes an aggressive curation policy defensible in the first place.

## Behavioural deduplication (`modules/dedup_engine.py`)

Two skills are duplicates when they *behave* the same, established by running them:

1. Build a probe battery for the skill's domain (edge cases: negatively correlated columns, flat
   columns, many small groups, …).
2. Run each skill in the sandbox on every probe and canonicalise the outputs (floats rounded to 6
   decimals).
3. Hash the canonical output vector into a **behavioural fingerprint** and bucket by it.
4. Same bucket ⇒ merge, keeping one representative; the merge evidence (which probes produced
   identical output) is recorded on the `MergeCandidate` as an audit trail.

Bucketing is what keeps this affordable: fingerprints give O(n) grouping instead of O(n²)
pairwise comparison.

**No embedding or lexical pre-filter, deliberately.** A similarity pre-filter would only ever
compare candidates that already look alike, which reinstates precisely the blind spot behavioural
equivalence exists to remove — paraphrased or independently written code that computes the same
thing. Skipping the pre-filter is why one merge in the reported corpus is found at all.

## Two-axis health (`modules/health_monitor.py`, `modules/task_stream.py`)

Conflating "this skill is broken" with "the world moved under this skill" makes the removal policy
incoherent. They are separated:

| Axis | Question | Consequence |
|---|---|---|
| **Removal** | Is the skill runnable on the schema it will face at evaluation time? | removes |
| **Staleness** | Did it once work on the original data and break under drift? | flags only, never removes |

Health probes therefore come from `eval_data_map` — the **evaluation world's** data — while
staleness diagnosis uses `drift_data_map`. Getting this backwards is the failure documented in
[RESULTS.md](RESULTS.md#disjoint-data-worlds): judging health on the drift world retains a skill
that then contaminates the prompt in the eval world, and solve-level regret cannot see it.

The split also answers the question the single-axis version cannot: *why is a `SyntaxError`
classified as staleness?* It isn't. A syntax error is unrunnable — removal. Staleness is a
diagnosis about a skill that used to work.

Health also scans for **orphans**: entries in the generator's skill index pointing at files that
no longer exist. That is a real dangling-pointer bug in the generator, detected from outside it.

## Deletion regret (`modules/regret_tracker.py`)

Every removal is registered with the reason it was removed, then replayed: for each task in the
stream, could a removed skill have solved a task that no surviving skill solves? The oracle is
behavioural — the candidate skill is executed against the task's data — not a text-similarity
judgement about whether it looks relevant.

Its blind spot is stated rather than hidden: regret measures the cost of **removal** only.
Nothing in it measures the cost of **retention** — a kept skill occupying a retrieval slot and
polluting context. That gap is what the disjoint-worlds finding exposes.

## Retrieval and evaluation (`modules/retrieval.py`, `modules/evaluator.py`)

Retrieval is lexical top-k over skill text, with no embeddings, so retrieval quality cannot
silently do the curation's work. Skills enter the prompt as **context** rather than being called
as tools, which is why relevance is defined lexically and `hit@k` — not `precision@k` — is the
primary retrieval metric: with a library smaller than k, top-k is padded with irrelevant slots
and precision@k penalises the smaller library by construction.

Each task is solved with a two-turn code-interpreter loop: the model writes pandas code, the
sandbox runs it, the real output is fed back, and the `@answer[value]` token is scored by the
benchmark's own closed-form checker (exact match / 1e-6 float tolerance). The evaluator reuses the
generator's LLM session layer so corpus generation and evaluation cannot drift onto different
models.

## Sandbox (`modules/sandbox.py`, `modules/code_executor.py`)

Skills and model-written solver code run in a subprocess with a timeout, and every failure is
captured as a health signal. A skill that raises is data, not an outage — no exception from a
skill or from the LLM is allowed to kill a multi-hour run.
