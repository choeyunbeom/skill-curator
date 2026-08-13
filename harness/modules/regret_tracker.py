"""
E4: deletion regret — the thesis's differentiating metric (neither SkillOps nor MemSkill
measures deletion safety).

Definition (proposal §6): the proportion of skills removed by curation (pruned / merged /
archived) that a later task actually needed. Measured by replaying the task stream against
the CURATED library and recording every occasion a removed skill would otherwise have been
required.

Judgement is BEHAVIOURAL (consistent with the no-text-similarity thesis), not retrieval-by-
text: a removed skill `s` is "needed" by task `t` iff
  (1) running `s` on `t`'s data produces `t`'s correct answer (s solves t), AND
  (2) NO surviving skill in the curated library solves `t`
      (if a survivor — e.g. the merge representative — solves t, the removal was safe).
So a merge whose kept representative still solves the task yields ZERO regret; regret only
accrues when a genuinely irreplaceable skill was dropped.

A cost-weighted variant adds the recovery cost (regenerating the skill) per regret event.
Target: low single-digit %.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from skill_model import Skill


@dataclass
class RegretReport:
    total_removed: int = 0
    regret_count: int = 0                # removed skills that a later task needed
    regret_events: list[dict] = field(default_factory=list)  # per-event log (dashboard)
    cost_weighted_regret: float = 0.0    # sum of recovery costs over regret events

    @property
    def regret_rate(self) -> float:
        return self.regret_count / self.total_removed if self.total_removed else 0.0


def register_removed(skill: Skill, reason: str, store: list) -> None:
    """Called whenever dedup/lifecycle removes a skill. Records it (with the reason) so it
    can be replayed. `store` is a list of (skill, reason) tuples."""
    store.append((skill, reason))


# A "solver" tells us whether a given skill solves a given task. It encapsulates running the
# skill on the task's data in the sandbox and comparing to the task's ground truth. Kept
# injectable so E4 is testable now and plugs into the real DABench scorer (E5) later.
Solver = Callable[[Skill, object], bool]   # (skill, task) -> solves?


def replay_task_stream(removed, survivors: list, task_stream: list,
                       solves: Solver, recovery_cost: Callable[[Skill], float] | None = None,
                       ) -> RegretReport:
    """Replay the task stream and count deletion regret.

    Args:
      removed: list of (Skill, reason) that curation removed (from register_removed).
      survivors: skills kept in the curated library.
      task_stream: the tasks to replay (opaque; passed straight to `solves`).
      solves: behavioural oracle — solves(skill, task) is True iff the skill produces the
              task's correct answer.
      recovery_cost: optional cost(skill) for the cost-weighted variant.

    A removed skill is counted at most once (the first task that needed it). Regret only
    accrues when NO survivor solves that task.
    """
    removed_skills = [s for s, _ in removed]
    reason_of = {s.skill_id: r for s, r in removed}
    report = RegretReport(total_removed=len(removed_skills))
    already = set()  # removed skill_ids already counted as regret

    for task in task_stream:
        # If any surviving skill solves this task, its removal was safe -> no regret here.
        if any(solves(surv, task) for surv in survivors):
            continue
        for s in removed_skills:
            if s.skill_id in already:
                continue
            if solves(s, task):
                already.add(s.skill_id)
                report.regret_count += 1
                cost = recovery_cost(s) if recovery_cost else 0.0
                report.cost_weighted_regret += cost
                report.regret_events.append({
                    "skill_id": s.skill_id,
                    "reason": reason_of.get(s.skill_id, ""),
                    "task": repr(task)[:200],
                    "recovery_cost": cost,
                })
    return report
