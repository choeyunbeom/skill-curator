"""
Tests for the E5 evaluator: DABench loading, closed-form scoring, the two-turn
code-interpreter solve loop, and lexical retrieval.

The LLM is stubbed (injected `ask`) so these run offline and deterministically. The code
the stub emits is executed for real in the sandbox, exercising the write-code -> run ->
read-output -> answer loop end to end. Real-LLM behaviour is validated by the smoke run in
run_experiment.py (see WORKLOG).
"""
from __future__ import annotations

import re
import os
import pytest
import sys
from pathlib import Path

MODULES = Path(__file__).resolve().parents[1] / "modules"
sys.path.insert(0, str(MODULES))

from code_executor import extract_code, run_code  # noqa: E402
from evaluator import (  # noqa: E402
    DABenchTask, _score, compute_retrieval_precision, load_dabench_tasks, run_benchmark,
)
from retrieval import LexicalRetriever  # noqa: E402
from skill_model import Skill  # noqa: E402

_DABENCH = Path(os.environ.get("DABENCH_DIR",
                               Path(__file__).resolve().parents[2] / "InfiAgent" / "examples" / "DA-Agent"))

# Closed-form scoring delegates to DABench's own `eval_closed_form.py`, so any test that
# scores an answer needs the InfiAgent clone. Skip (don't fail) when it is absent.
requires_dabench = pytest.mark.skipif(
    not (_DABENCH / "eval_closed_form.py").exists(),
    reason="InfiAgent-DABench clone not present (set $DABENCH_DIR) — see README",
)


def _skill(tmp_path: Path, name: str, body: str) -> Skill:
    p = tmp_path / name
    p.write_text(body)
    return Skill.from_script(p)


# --- closed-form scoring -----------------------------------------------------------------

@requires_dabench
def test_score_exact_and_float_tolerance():
    assert _score("answer is @mean_fare[34.65]", {"mean_fare": "34.65"}) is True
    assert _score("@mean_fare[34.650000001]", {"mean_fare": "34.65"}) is True  # 1e-6 tol
    assert _score("@mean_fare[99.0]", {"mean_fare": "34.65"}) is False


@requires_dabench
def test_score_multi_answer_requires_all():
    labels = {"a": "1.0", "b": "2.0"}
    assert _score("@a[1.0] @b[2.0]", labels) is True
    assert _score("@a[1.0] @b[9.9]", labels) is False  # one wrong -> whole task wrong


@requires_dabench
def test_score_empty_labels_is_false():
    assert _score("@x[1]", {}) is False


# --- code extraction + execution ---------------------------------------------------------

def test_extract_code_takes_last_python_block():
    text = "```python\nx=1\n```\nthen\n```python\nprint(42)\n```"
    assert extract_code(text).strip() == "print(42)"


def test_run_code_captures_stdout_and_errors():
    ok = run_code("print(2+2)")
    assert ok.ok and ok.stdout.strip() == "4"
    bad = run_code("raise ValueError('boom')")
    assert not bad.ok and "boom" in bad.stderr


# --- retrieval ---------------------------------------------------------------------------

def test_retrieval_ranks_relevant_skill_first_and_is_deterministic(tmp_path):
    corr = _skill(tmp_path, "corr.py",
                  "def f(p):\n import pandas as pd\n return pd.read_csv(p)['age'].corr(pd.read_csv(p)['charges'])\n")
    grp = _skill(tmp_path, "group.py",
                 "def g(p):\n import pandas as pd\n return pd.read_csv(p).groupby('brand')['price'].mean()\n")
    r = LexicalRetriever([grp, corr])
    top = r.retrieve("correlation between age and charges", k=2)
    assert top[0].skill.skill_id == corr.skill_id
    # deterministic: same query -> same order
    assert [x.skill.skill_id for x in r.retrieve("correlation between age and charges", k=2)] \
        == [x.skill.skill_id for x in top]


# --- two-turn solve loop (stubbed LLM, real execution) -----------------------------------

@requires_dabench
def test_run_benchmark_two_turn_loop_scores_correct(tmp_path):
    # run_benchmark loads tasks from dabench_dir/data/*.jsonl and CSVs from da-dev-tables/,
    # so build a self-contained mini-DABench under tmp.
    import json
    data = tmp_path / "data"
    tables = data / "da-dev-tables"
    tables.mkdir(parents=True)
    (tables / "d.csv").write_text("Fare\n10\n20\n30\n")  # mean = 20.0
    (data / "da-dev-questions.jsonl").write_text(json.dumps({
        "id": 0, "question": "mean Fare", "constraints": "round to 2dp",
        "format": "@mean_fare[value]", "file_name": "d.csv", "concepts": [],
    }) + "\n")
    (data / "da-dev-labels.jsonl").write_text(json.dumps({
        "id": 0, "common_answers": [["mean_fare", "20.0"]],
    }) + "\n")

    def stub_ask(prompt: str) -> str:
        if "Write a SINGLE" in prompt:
            csv = tables / "d.csv"
            return f"```python\nimport pandas as pd\nprint(round(pd.read_csv(r'{csv}')['Fare'].mean(),2))\n```"
        m = re.search(r"---\n(.*?)\n---", prompt, re.DOTALL)
        return f"@mean_fare[{m.group(1).strip()}]"

    res = run_benchmark([], maintenance=True, seed=0, dabench_dir=tmp_path,
                        k=3, limit=1, ask=stub_ask)
    assert res.metrics.task_success_rate == 1.0
    assert res.per_task[0]["correct"] is True


@requires_dabench
def test_retrieval_precision_is_nonzero_when_a_relevant_skill_is_retrieved(tmp_path):
    """Regression: precision@k must reflect lexical relevance (score>0), not name-echo in
    the response (skills enter as prompt context, never invoked by name — that made the
    metric structurally 0)."""
    import json
    data = tmp_path / "data"
    tables = data / "da-dev-tables"
    tables.mkdir(parents=True)
    (tables / "d.csv").write_text("age,charges\n1,10\n2,20\n3,30\n")
    (data / "da-dev-questions.jsonl").write_text(json.dumps({
        "id": 0, "question": "correlation between age and charges", "constraints": "",
        "format": "@r[value]", "file_name": "d.csv", "concepts": [],
    }) + "\n")
    (data / "da-dev-labels.jsonl").write_text(json.dumps({
        "id": 0, "common_answers": [["r", "1.0"]],
    }) + "\n")
    corr = _skill(tmp_path, "corr.py",
                  "def f(p):\n import pandas as pd\n d=pd.read_csv(p)\n return d['age'].corr(d['charges'])\n")

    res = run_benchmark([corr], maintenance=True, seed=0, dabench_dir=tmp_path,
                        k=3, limit=1, ask=lambda p: "@r[1.0]")
    # The one library skill shares tokens (age/charges/correlation) with the task -> relevant.
    assert res.metrics.retrieval_precision_at_k > 0.0
    # hit@k must be 1.0: the top-k contained a relevant skill for this task.
    assert res.metrics.retrieval_hit_at_k == 1.0


@requires_dabench
def test_hit_at_k_is_size_fair(tmp_path):
    """hit@k must be 1.0 whenever the top-k contains the one relevant skill, regardless of
    how many irrelevant skills also sit in the top-k — so it does not penalise a library
    just for its size (unlike standard precision@k, which we keep as a secondary metric and
    analyse as an artefact in the write-up)."""
    import json
    data = tmp_path / "data"
    tables = data / "da-dev-tables"
    tables.mkdir(parents=True)
    (tables / "d.csv").write_text("age,charges\n1,10\n2,20\n3,30\n")
    (data / "da-dev-questions.jsonl").write_text(json.dumps({
        "id": 0, "question": "correlation between age and charges", "constraints": "",
        "format": "@r[value]", "file_name": "d.csv", "concepts": [],
    }) + "\n")
    (data / "da-dev-labels.jsonl").write_text(json.dumps({
        "id": 0, "common_answers": [["r", "1.0"]],
    }) + "\n")

    corr = _skill(tmp_path, "corr.py",
                  "def f(p):\n import pandas as pd\n d=pd.read_csv(p)\n return d['age'].corr(d['charges'])\n")
    # Same relevant skill, but padded with irrelevant skills that fill the top-k slots.
    pads = [_skill(tmp_path, f"pad{i}.py", f"def g{i}(p):\n return {i}\n") for i in range(4)]

    lean = run_benchmark([corr], maintenance=True, seed=0, dabench_dir=tmp_path,
                         k=5, limit=1, ask=lambda p: "@r[1.0]")
    padded = run_benchmark([corr, *pads], maintenance=False, seed=0, dabench_dir=tmp_path,
                           k=5, limit=1, ask=lambda p: "@r[1.0]")

    # hit@k is 1.0 for both — the relevant skill is retrieved either way.
    assert lean.metrics.retrieval_hit_at_k == 1.0
    assert padded.metrics.retrieval_hit_at_k == 1.0
    # precision@k differs because the padded library's top-k carries 4 irrelevant slots.
    assert lean.metrics.retrieval_precision_at_k != padded.metrics.retrieval_precision_at_k


# --- DABench asset loading (skipped if the local clone is absent) -------------------------

def test_load_dabench_tasks_when_present():
    if not (_DABENCH / "data" / "da-dev-questions.jsonl").exists():
        return  # asset not present in this environment; smoke run covers it
    tasks = load_dabench_tasks(_DABENCH, limit=3)
    assert len(tasks) == 3
    assert tasks[0].labels  # first task has a ground-truth label
    assert compute_retrieval_precision([], tasks) == 0.0  # empty library -> no hits
