"""
Tests for regret_tracker (E4): behavioural deletion regret.

Regret accrues only when a removed skill was genuinely needed later AND no surviving skill
can solve that task. The key safety property: merging a duplicate is regret-free as long as
the kept representative still solves the tasks the removed one would have.

The behavioural oracle `solves(skill, task)` is injected, so these tests exercise the regret
logic directly (the real oracle — run in sandbox, compare to DABench ground truth — arrives
with E5).
"""
from __future__ import annotations

import sys
from pathlib import Path

MODULES = Path(__file__).resolve().parents[1] / "modules"
sys.path.insert(0, str(MODULES))

from regret_tracker import register_removed, replay_task_stream  # noqa: E402
from skill_model import Skill  # noqa: E402


def _skill(tmp_path: Path, name: str) -> Skill:
    p = tmp_path / name
    p.write_text(f"# {name}\n")
    return Skill.from_script(p)


# The oracle: a task is a set of skill_ids that can solve it. solves() = membership.
def _oracle(task):
    def solves(skill, t):
        return skill.skill_id in t
    return solves


def test_no_regret_when_survivor_solves(tmp_path):
    """Merge case: removed skill is needed, but the kept representative solves the task."""
    keep = _skill(tmp_path, "keep.py")
    removed = _skill(tmp_path, "dup.py")
    store = []
    register_removed(removed, "merged", store)

    # task can be solved by BOTH keep and removed (behavioural duplicates).
    tasks = [{keep.skill_id, removed.skill_id}]
    rep = replay_task_stream(store, survivors=[keep], task_stream=tasks, solves=_oracle(None))

    assert rep.total_removed == 1
    assert rep.regret_count == 0          # safe removal
    assert rep.regret_rate == 0.0


def test_regret_when_no_survivor_solves(tmp_path):
    """Prune case: removed skill is the only thing that could solve a later task."""
    survivor = _skill(tmp_path, "other.py")
    removed = _skill(tmp_path, "unique.py")
    store = []
    register_removed(removed, "deprecated", store)

    # task solvable ONLY by the removed skill.
    tasks = [{removed.skill_id}]
    rep = replay_task_stream(store, survivors=[survivor], task_stream=tasks, solves=_oracle(None))

    assert rep.regret_count == 1
    assert rep.regret_rate == 1.0
    assert rep.regret_events[0]["skill_id"] == removed.skill_id
    assert rep.regret_events[0]["reason"] == "deprecated"


def test_removed_skill_counted_once(tmp_path):
    """A removed skill needed by several tasks is one regret instance, not many."""
    survivor = _skill(tmp_path, "s.py")
    removed = _skill(tmp_path, "u.py")
    store = []
    register_removed(removed, "pruned", store)

    tasks = [{removed.skill_id}, {removed.skill_id}, {removed.skill_id}]
    rep = replay_task_stream(store, survivors=[survivor], task_stream=tasks, solves=_oracle(None))
    assert rep.regret_count == 1


def test_cost_weighted_regret(tmp_path):
    removed = _skill(tmp_path, "c.py")
    store = []
    register_removed(removed, "pruned", store)
    tasks = [{removed.skill_id}]
    rep = replay_task_stream(store, survivors=[], task_stream=tasks,
                             solves=_oracle(None), recovery_cost=lambda s: 2.5)
    assert rep.regret_count == 1
    assert rep.cost_weighted_regret == 2.5


def test_replay_is_deterministic(tmp_path):
    survivor = _skill(tmp_path, "s.py")
    removed = _skill(tmp_path, "u.py")
    store = []
    register_removed(removed, "pruned", store)
    tasks = [{removed.skill_id}, {survivor.skill_id}]
    r1 = replay_task_stream(store, [survivor], tasks, _oracle(None))
    r2 = replay_task_stream(store, [survivor], tasks, _oracle(None))
    assert (r1.regret_count, r1.regret_rate) == (r2.regret_count, r2.regret_rate)
    assert [e["skill_id"] for e in r1.regret_events] == [e["skill_id"] for e in r2.regret_events]
