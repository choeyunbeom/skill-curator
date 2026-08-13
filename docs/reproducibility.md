# Reproducibility

The honest one-line version: **the curation pipeline is exactly reproducible; the LLM scoring
layer is not, and its noise floor is measured rather than assumed away.**

## Curation: exact

Same seed + same config ⇒ identical curation decisions. Dedup, health, lifecycle and regret are
deterministic functions of the library and the probe data, and each module has a determinism test
(`harness/tests/`). Behavioural fingerprints round floats to 6 decimals (`configs/experiment.yaml`)
so trivial float noise cannot split a bucket.

Verify with no external assets, no API key, no network:

```bash
cd harness && python run_experiment.py --curate-only
```

Every run prints the same merge decisions, the same health verdicts, the same lifecycle
transitions and `8 -> 3 (-62%)`.

## LLM scoring: a measured ~15 % flip floor

The evaluator calls `gemini-2.5-flash-lite` through an OpenAI-compatible endpoint. That endpoint
**ignores a `seed` field**, so no RNG can be pinned; the strongest available lever is
`temperature = 0`. It is not enough.

Two identical runs (seed 0, maintenance ON, temperature 0, all 257 tasks) disagree on:

| | flip rate |
|---|---|
| temperature 0 | **39 / 257 = 15.2 %** |
| temperature 1 | 50 / 257 = 19.5 % |

Log: `harness/logs/flip_analysis_seed0_temp0.json`, produced by `harness/analyze_flips.py`.
Run A scored 92 correct, run B 103 — an 11-task swing between byte-identical inputs.

Flips are **not** uniform sampling noise. Measured among tasks solved at least once, instability
rises with difficulty: easy 28.1 % < medium 37.2 % < hard 41.2 %. Multi-step computations give
the endpoint more places to diverge. Raw per-level rates look like the opposite (easy 19.5 %,
medium 18.4 %, hard 8.0 %) only because most hard tasks fail in both runs and therefore cannot
flip.

Consequence for reading the results: the 3-seed success standard deviation sits *on top of* this
floor. That is a further reason the 1.7 pp ON/OFF success gap in
[RESULTS.md](RESULTS.md#main-result--maintenance-on-curated-3-vs-off-append-only-8) is not
treated as a signal.

## The temperature bug — kept in the record

For part of the experimental period the evaluator ran at **temperature 1 while the config and
documentation both said 0**. The generator's LLM config left temperature unset, and the session
layer defaults it to 1; the harness had been trusting the config file instead of setting the
value on the session.

Fix: build the session explicitly and pin both `temperature` and `max_tokens` on it before every
call (`_load_ga_llm` in `harness/modules/evaluator.py`). Pinning `max_tokens` mattered
independently — the native OpenAI-compatible path sends no output cap at all, and one uncapped
solve once streamed 19k+ tokens without stopping, stalling a full run for ~6.6 hours.

This is recorded rather than quietly fixed because it is the reason the temp=0 flip floor was
measured at all, and because "the config says 0" turned out not to be evidence that the request
was sent with 0.

## Transient errors that look like answers

The endpoint intermittently returns **HTTP 200 with an error body** (`"status": "UNAVAILABLE"`,
`RESOURCE_EXHAUSTED`, "experiencing high demand"). Retry logic gated on `status_code >= 400`
passes those straight through as the model's answer, and the task is scored wrong — which
silently depressed an early smoke run.

`_ask_with_retry` in `harness/modules/evaluator.py` detects error bodies by content and retries
with exponential backoff, capped, and returns the last reply if attempts are exhausted so a
persistent outage scores tasks wrong instead of crashing a multi-hour run. Determinism is
unaffected: a successful reply is returned unchanged; only transient error bodies are retried.

## Pinned configuration

`harness/configs/experiment.yaml` holds the model, seeds `[0,1,2]`, `retrieval_k`, the lifecycle
thresholds and the dedup float rounding. No API key is read from this repository at any point —
credentials live in the generator's own config.
