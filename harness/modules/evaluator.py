"""
E5: maintenance ON vs OFF evaluation on InfiAgent-DABench.

How a task is solved (decision 2026-07-04): the GA/LLM (gemini-2.5-flash-lite, the SAME
model as corpus generation — proposal forbids mixing) solves each DABench task with the
top-k retrieved library skills injected into its prompt as context. We reuse GA's own LLM
session layer (`llmcore.fast_ask` via config `native_oai_config`) so GA is used as-is and
never modified (flat-harness design decision).

  maintenance ON  -> curated library skills in context
  maintenance OFF -> raw append-only library skills in context (duplicates + broken skills)

Scoring is DABench's deterministic closed-form check: extract `@answer_name[value]` from the
model response and compare to the label with exact match / float tolerance 1e-6
(`eval_closed_form.is_equal`). We report task success, retrieval precision@k, token/latency
cost, and library size. >=3 seeds per condition for CIs.

Reproducibility note: the OpenAI-compatible Gemini endpoint does not honour a `seed` field,
so true determinism is not available. We pin temperature=0 for near-determinism and record
the seed as the run label (it varies the retrieval/prompt only where seeded). This limit is
documented in the WORKLOG.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from code_executor import ExecResult, extract_code, run_code
from retrieval import LexicalRetriever
from skill_model import Metrics, Skill

# --- DABench assets (paths resolved lazily so imports don't require them) ----------------
# Both clones default to siblings of harness/ and can be relocated with $DABENCH_DIR / $GA_DIR.
_HARNESS = Path(__file__).resolve().parent.parent
_THESIS = _HARNESS.parent
_GA_DIR = Path(os.environ.get("GA_DIR", _THESIS / "GenericAgent"))
_DABENCH = Path(os.environ.get("DABENCH_DIR", _THESIS / "InfiAgent" / "examples" / "DA-Agent"))


def _load_ga_llm(cfg_name: str = "native_oai_config", temperature: float = 0.0,
                 max_tokens: int = 2048):
    """Return an `ask(prompt)->str` that reuses GA's LLM session layer AS-IS but PINS the
    temperature AND max_tokens (reproducibility + safety). GA's `fast_ask` uses whatever the
    mykey config carries — and `native_oai_config` leaves BOTH unset. temperature unset ->
    llmcore defaults it to 1 (stochastic); **max_tokens unset -> the NativeOAISession/_openai_stream
    path sends NO output cap at all** (unlike the Claude/legacy paths, which default to 8192).
    With no cap, gemini-2.5-flash-lite can run away on some DABench tasks (observed 2026-07-15:
    a single solve streamed 19k+ tokens and never stopped, stalling a full run for 6.6h). We
    build the session via `resolve_session` and set both explicitly, then call `raw_ask` (a
    fresh session per call, like fast_ask, so there is no history bleed between tasks). 2048
    tokens is ample for a DABench answer (short pandas + an @answer line). GA source unmodified.

    Requires running under the GA venv so `llmcore`/`mykey` import."""
    if str(_GA_DIR) not in sys.path:
        sys.path.insert(0, str(_GA_DIR))
    try:
        from llmcore import resolve_session, reload_mykeys  # type: ignore
    except Exception as e:  # pragma: no cover - env-dependent
        raise RuntimeError(
            f"Cannot import GA llmcore ({e}). Run the evaluator with the GA venv: "
            f"GenericAgent/.venv/bin/python harness/run_experiment.py"
        ) from e
    reload_mykeys()

    def ask(prompt: str) -> str:
        sess = resolve_session(cfg_name)
        if sess is None:
            raise RuntimeError(f"resolve_session returned None for {cfg_name!r}")
        sess.temperature = temperature   # pin it — do NOT rely on the mykey default (=1)
        sess.max_tokens = max_tokens     # pin an output cap — native_oai path sends none otherwise
        return _ask_with_retry(
            lambda: "".join(sess.raw_ask([{"role": "user", "content": prompt}]))
        )

    return ask


# Gemini's OpenAI-compat endpoint intermittently returns HTTP 200 with an ERROR BODY
# ("status": "UNAVAILABLE" / "high demand", or RESOURCE_EXHAUSTED) instead of a >=400 status.
# GA's own retry (_stream_with_retry) is gated on r.status_code >= 400, so a 200+error-body
# passes straight through as the "answer" and the task is scored WRONG — this is the 503 noise
# that swamped the drift smoke (hit ON 5/10 vs OFF 2/10, 2026-07-15). We retry it here, in our
# wrapper (GA is never edited, CLAUDE.md), with exponential backoff. Determinism is unaffected:
# a successful reply is returned unchanged; only transient error bodies are retried away.
_TRANSIENT_SIGNALS = (
    '"status": "unavailable"', "status\": \"unavailable",
    "high demand", "experiencing high demand",
    "resource_exhausted", "rate limit", "ratelimit",
    "overloaded", "try again later", "temporarily unavailable",
    "!!!error: http 429", "!!!error: http 500", "!!!error: http 502",
    "!!!error: http 503", "!!!error: http 504", "!!!error: http 529",
)


def _looks_transient(reply: str | None) -> bool:
    """True if a reply is actually a transient upstream error body (200+error), not an answer."""
    if not reply:
        return True  # empty reply from a streamed error -> treat as transient, retry
    low = reply.lower()
    return any(sig in low for sig in _TRANSIENT_SIGNALS)


def _ask_with_retry(call, max_attempts: int = 6, base_delay: float = 2.0,
                    max_delay: float = 45.0) -> str:
    """Call the LLM; if the reply is a transient error body (see above), back off and retry.
    Exponential backoff capped at max_delay. Returns the last reply after the final attempt
    (so a persistent failure still scores the task wrong rather than crashing the run —
    proposal: sandbox/LLM errors are caught, never crash)."""
    import time as _t
    reply = ""
    for attempt in range(max_attempts):
        raised = False
        try:
            reply = call()
        except Exception as e:  # network hiccup mid-stream: always retryable
            reply = f"!!!Error: {type(e).__name__}: {e}"
            raised = True
        if not raised and not _looks_transient(reply):
            return reply
        if attempt < max_attempts - 1:
            delay = min(base_delay * (2 ** attempt), max_delay)
            print(f"[eval retry] transient LLM reply, backoff {delay:.1f}s "
                  f"({attempt + 1}/{max_attempts})")
            _t.sleep(delay)
    return reply  # exhausted — return the (still-transient) reply; task scores wrong


def _read_jsonl(path: Path) -> list[dict]:
    import json
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


@dataclass
class DABenchTask:
    id: int
    question: str
    constraints: str
    answer_format: str
    file_name: str
    labels: dict  # answer_name -> expected value (string)


def load_dabench_tasks(dabench_dir: Path | None = None, limit: int | None = None) -> list[DABenchTask]:
    """Load DABench da-dev tasks (question + label + required output format)."""
    dab = Path(dabench_dir) if dabench_dir else _DABENCH
    questions = _read_jsonl(dab / "data" / "da-dev-questions.jsonl")
    labels_raw = _read_jsonl(dab / "data" / "da-dev-labels.jsonl")
    labels_by_id = {
        lab["id"]: {a[0]: a[1] for a in lab["common_answers"]} for lab in labels_raw
    }
    tasks = []
    for q in questions:
        tasks.append(DABenchTask(
            id=q["id"],
            question=q["question"],
            constraints=q.get("constraints", ""),
            answer_format=q.get("format", ""),
            file_name=q["file_name"],
            labels=labels_by_id.get(q["id"], {}),
        ))
    tasks.sort(key=lambda t: t.id)
    return tasks[:limit] if limit else tasks


def _skill_context(retrieved, max_chars: int = 1200) -> str:
    """Format retrieved skills as prompt context. Injects each skill's source (skills are
    pure functions; SOPs absent in this corpus). Truncates long skills to keep prompts small."""
    if not retrieved:
        return "(no relevant skills in the library)"
    blocks = []
    for i, r in enumerate(retrieved, 1):
        try:
            src = r.skill.source_code.strip()
        except OSError:
            src = "(source unavailable)"
        if len(src) > max_chars:
            src = src[:max_chars] + "\n# ... (truncated)"
        blocks.append(f"### Skill {i}: {r.skill.script_path.stem}\n```python\n{src}\n```")
    return "\n\n".join(blocks)


def _build_code_prompt(task: DABenchTask, retrieved, table_path: Path) -> str:
    """Turn-1 prompt: ask the LLM to WRITE pandas code that prints the answer. DABench is a
    code-interpreter benchmark — the LLM must run code, not guess numbers."""
    return (
        "You are a data-analysis agent. Write a SINGLE self-contained Python (pandas) "
        "script that loads the CSV, computes the answer, and PRINTS it clearly.\n\n"
        f"CSV file path: {table_path}\n\n"
        f"Task: {task.question}\n"
        f"Constraints: {task.constraints}\n"
        f"Required answer format: {task.answer_format}\n\n"
        "You may reuse or adapt these library skills generated on earlier tasks "
        "(read the CSV yourself; column names may differ):\n"
        f"{_skill_context(retrieved)}\n\n"
        "Reply with ONLY one ```python code block. The script must print the computed "
        "value(s) so they can be read back."
    )


def _build_answer_prompt(task: DABenchTask, code: str, exec_result: ExecResult) -> str:
    """Turn-2 prompt: give the LLM the real execution output and ask for the @answer token."""
    return (
        f"Task: {task.question}\n"
        f"Required answer format: {task.answer_format}\n\n"
        "Your code was executed. Its output was:\n"
        f"---\n{exec_result.as_feedback()}\n---\n\n"
        "Using ONLY this output, reply with the required answer token(s) and nothing else, "
        "e.g. @answer_name[value]. Round exactly as the constraints require."
    )


# Chars ≈ 4/token; a reply whose length is within this fraction of max_tokens*4 AND carries no
# @answer token is treated as a max_tokens TRUNCATION (a runaway capped mid-generation), which
# we track separately so a max_tokens artefact can't masquerade as an ON/OFF success difference.
_TRUNC_CHAR_FRACTION = 0.9


def _looks_truncated(reply: str | None, max_tokens: int = 2048) -> bool:
    """True if a reply is long enough to have hit the output cap and has no @answer token."""
    if not reply:
        return False
    if "@" in reply and "]" in reply:  # very likely carries an @answer token -> not a cut-off
        return False
    return len(reply) >= _TRUNC_CHAR_FRACTION * max_tokens * 4


def _solve_task(task: DABenchTask, retrieved, table_path: Path, ask, python: str | None):
    """Two-turn code-interpreter solve: write code -> run in sandbox -> read output ->
    emit @answer token.

    Returns (final_response, char_cost, truncated) where char_cost is the total characters the
    LLM saw + produced across BOTH turns (all prompts + all replies) — the honest token proxy
    (includes retrieved-skill context, so it reflects library size); chars/4 ≈ tokens, ON/OFF
    use the same proxy. `truncated` flags a reply that hit the max_tokens cap without an
    @answer (a capped runaway), tracked so the cap can't disguise itself as a success effect."""
    code_prompt = _build_code_prompt(task, retrieved, table_path)
    code_reply = ask(code_prompt)
    cost = len(code_prompt) + len(code_reply or "")
    code = extract_code(code_reply)
    if not code:
        # No code produced — fall back to whatever the model said (may contain @answer).
        return code_reply, cost, _looks_truncated(code_reply)
    exec_result = run_code(code, python=python)
    answer_prompt = _build_answer_prompt(task, code, exec_result)
    answer = ask(answer_prompt)
    cost += len(answer_prompt) + len(answer or "")
    # Truncation can happen on EITHER turn: a capped turn-1 (no extractable code path won't
    # reach here) or a capped turn-2 answer. Flag if the final answer looks cut off.
    return answer, cost, _looks_truncated(answer)


def _score(response: str, labels: dict) -> bool:
    """DABench closed-form scoring: extract @answer_name[value], compare with is_equal."""
    if str(_DABENCH) not in sys.path:
        sys.path.insert(0, str(_DABENCH))
    from eval_closed_form import extract_format, is_equal  # type: ignore

    names, values = extract_format(response or "")
    predicted = dict(zip(names, values))
    if not labels:
        return False
    return all(is_equal(predicted.get(name), expected) for name, expected in labels.items())


@dataclass
class BenchmarkResult:
    metrics: Metrics
    per_task: list[dict] = field(default_factory=list)  # for the dashboard / regret replay


def run_benchmark(
    library: list[Skill],
    maintenance: bool,
    seed: int,
    dabench_dir: Path | None = None,
    k: int = 5,
    limit: int | None = None,
    ask=None,
    sandbox_python: str | None = None,
) -> BenchmarkResult:
    """Solve DABench tasks with `library` skills retrieved into the LLM prompt, score with
    DABench closed-form eval, and aggregate Metrics.

    maintenance=True  => library is the curated set; False => raw append-only set.
    `ask` is injectable (defaults to GA's fast_ask) so tests can stub the LLM.
    """
    dab = Path(dabench_dir) if dabench_dir else _DABENCH
    tables_dir = dab / "data" / "da-dev-tables"
    tasks = load_dabench_tasks(dab, limit=limit)
    retriever = LexicalRetriever(library)
    if ask is None:
        ask = _load_ga_llm()   # pins temperature=0 (do not rely on the mykey default of 1)

    successes = 0
    total_latency = 0.0
    total_tokens = 0
    retrieval_hits = 0
    retrieval_total = 0
    outcome_hits = 0
    outcome_total = 0
    hit_at_k = 0
    hit_total = 0
    hit_outcome_at_k = 0
    hit_outcome_total = 0
    per_task: list[dict] = []

    for task in tasks:
        retrieved = retriever.retrieve(f"{task.question} {task.constraints}", k=k)
        table_path = tables_dir / task.file_name

        t0 = time.time()
        try:
            response, char_cost, truncated = _solve_task(
                task, retrieved, table_path, ask, sandbox_python)
        except Exception as e:  # never crash the run (proposal): a failed call = wrong answer
            response, char_cost, truncated = f"!!!Error: {type(e).__name__}: {e}", 0, False
        latency = time.time() - t0
        total_latency += latency
        # Token proxy: total chars over ALL prompts+replies (both turns), /4 ≈ tokens. Unlike
        # the old response-only whitespace count, this INCLUDES the retrieved-skill context in
        # the prompt, so it reflects library size (the cost the proposal asks us to report).
        total_tokens += char_cost / 4.0

        correct = _score(response, task.labels)
        successes += int(correct)

        # Retrieval quality. Skills enter the solve as PROMPT CONTEXT (not invoked by name),
        # so "invoked" is not observable from the response. Relevance = non-zero lexical
        # overlap with the task (retriever score > 0). We report two views:
        #   - hit@k (PRIMARY): did top-k contain ANY relevant skill? (1/0 per task). This is
        #     library-size-fair: a small curated lib isn't penalised for having fewer slots
        #     to fill, so it measures whether curation PRESERVES retrieval ability.
        #   - precision@k (secondary, standard): fraction of the k returned that are relevant.
        #     A small library is structurally penalised here — with |lib| < k, the top-k is
        #     padded with score=0 skills, lowering precision even when curation is good. We
        #     report it for completeness and analyse the artefact in the write-up.
        #   - precision@k (outcome-gated): the stricter variant, counted only on solved tasks.
        relevant = [r for r in retrieved if r.score > 0]
        if retrieved:
            retrieval_total += len(retrieved)
            retrieval_hits += len(relevant)
            hit_total += 1
            if relevant:
                hit_at_k += 1
            if correct:
                outcome_total += len(retrieved)
                outcome_hits += len(relevant)
                # Outcome-gated hit@k: of the tasks the agent SOLVED, was a relevant skill in
                # the top-k? This ignores the "phantom hits" a broken skill (t2/t7) racks up by
                # lexical match — a broken skill can't be in a solved task's credit, so removing
                # it doesn't lower this metric. It's the fair read of "does curation preserve
                # retrieval that MATTERS" (vs raw hit@k, which counts broken-skill matches too).
                hit_outcome_total += 1
                if relevant:
                    hit_outcome_at_k += 1

        per_task.append({
            "task_id": task.id,
            "file": task.file_name,
            "correct": correct,
            "latency": round(latency, 3),
            "retrieved": [r.skill.skill_id for r in retrieved],
            "relevant_retrieved": [r.skill.skill_id for r in relevant],
            "response_tail": (response or "")[-160:],
            "truncated": truncated,
        })

    n = len(tasks) or 1
    metrics = Metrics(
        task_success_rate=successes / n,
        retrieval_hit_at_k=(hit_at_k / hit_total) if hit_total else 0.0,
        retrieval_hit_outcome=(hit_outcome_at_k / hit_outcome_total) if hit_outcome_total else 0.0,
        retrieval_precision_at_k=(retrieval_hits / retrieval_total) if retrieval_total else 0.0,
        retrieval_precision_outcome=(outcome_hits / outcome_total) if outcome_total else 0.0,
        tokens_per_task=total_tokens / n,
        latency_per_task=total_latency / n,
        library_size=len(library),
    )
    return BenchmarkResult(metrics=metrics, per_task=per_task)


def compute_retrieval_precision(library: list[Skill], tasks, k: int = 5) -> float:
    """precision@k on the local curated library (proposal §6, NOT GA's remote API).

    Static variant: for each task, the fraction of the top-k retrieved skills that share
    the task's data file with the skill's origin — a proxy for relevance without running
    the LLM. The stricter outcome-based variant is computed inside `run_benchmark`.
    """
    retriever = LexicalRetriever(library)
    if not tasks:
        return 0.0
    hits = 0
    total = 0
    for task in tasks:
        q = getattr(task, "question", "") + " " + getattr(task, "constraints", "")
        retrieved = retriever.retrieve(q, k=k)
        for r in retrieved:
            total += 1
            if r.score > 0:
                hits += 1
    return hits / total if total else 0.0
