"""
E3: lifecycle state machine. active -> stale -> deprecated -> archived.
Built on top of dedup + health (dependency). Archived is NOT deletion — the skill is moved
to archived/ and remains recoverable.

Transitions are deterministic (same inputs => same decision, for reproducibility tests).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from skill_model import HealthRecord, LifecycleState, Skill


@dataclass
class LifecycleConfig:
    """Transition thresholds. Tunable; defaults mirror configs/experiment.yaml."""
    stale_unused_days: float = 14.0
    deprecate_failure_rate: float = 0.5
    archive_deprecated_days: float = 7.0


@dataclass
class UsageStats:
    last_used_at: float | None
    use_count: int
    days_since_use: float
    has_replacement: bool  # whether a replacement skill exists (archive precondition)


def transition(skill: Skill, health: HealthRecord, usage: UsageStats,
               cfg: LifecycleConfig) -> LifecycleState:
    """Current state + signals -> next state. Deterministic. One step only.

    Two SEPARATE axes drive removal vs the staleness label (kept distinct on purpose — see
    WORKLOG 2026-07-15; a SyntaxError is NOT "staleness"):

      REMOVAL axis (health on the EVAL-world / original schema):
        active -> deprecated:   failure rate over threshold — the skill CANNOT RUN on the
                                data the benchmark evaluates on. Covers born-broken
                                (SyntaxError, fails everywhere) AND schema-mismatch (e.g. t9
                                reading `unit_price` -> KeyError on the original table). This
                                is library hygiene: an unrunnable-at-eval skill is removed
                                regardless of why it is unrunnable.
      STALENESS axis (diagnosis / §3 evidence, does NOT by itself remove a skill):
        active -> stale:        a staleness exception (worked on original, broke under drift)
                                OR unused past threshold. A stale-but-still-runnable skill is
                                NOT deprecated by that alone — it must also fail the eval-world
                                health check to be removed.
      stale -> deprecated:      failure rate over threshold (same eval-world check).
      deprecated -> archived:   deprecated long enough AND a replacement exists.
    """
    state = skill.lifecycle_state

    if state == LifecycleState.ACTIVE:
        # REMOVAL axis first: unrunnable on the eval-world schema -> straight to deprecated,
        # independent of the staleness label (born-broken has no staleness exception).
        if health.failure_rate >= cfg.deprecate_failure_rate:
            return LifecycleState.DEPRECATED
        # STALENESS axis: flag (but don't remove) a skill that broke under drift or is idle.
        if usage.days_since_use > cfg.stale_unused_days or health.staleness_exceptions:
            return LifecycleState.STALE
        return LifecycleState.ACTIVE

    if state == LifecycleState.STALE:
        if health.failure_rate >= cfg.deprecate_failure_rate:
            return LifecycleState.DEPRECATED
        return LifecycleState.STALE

    if state == LifecycleState.DEPRECATED:
        if usage.days_since_use > cfg.archive_deprecated_days and usage.has_replacement:
            return LifecycleState.ARCHIVED
        return LifecycleState.DEPRECATED

    return state  # ARCHIVED is terminal


def settle(skill: Skill, health: HealthRecord, usage: UsageStats,
           cfg: LifecycleConfig) -> LifecycleState:
    """Apply `transition` repeatedly until the state stops changing, so a single call can
    move e.g. active -> stale -> deprecated in one curation pass. Deterministic and
    guaranteed to terminate (the state ordering only moves forward)."""
    seen = set()
    state = skill.lifecycle_state
    while state not in seen:
        seen.add(state)
        skill.lifecycle_state = state
        nxt = transition(skill, health, usage, cfg)
        if nxt == state:
            break
        state = nxt
    skill.lifecycle_state = state
    return state


@dataclass
class TransitionReport:
    """Outcome of applying transitions across the library."""
    changed: dict = field(default_factory=dict)   # skill_id -> (from_state, to_state)
    archived: list = field(default_factory=list)  # skills moved to archived/
    removed: list = field(default_factory=list)   # skills no longer active (deprecated+archived)


def apply_transitions(skills, health_map: dict, usage_map: dict, cfg: LifecycleConfig,
                      archived_dir: Path) -> TransitionReport:
    """Apply the state machine to every skill, move archived skills' files to archived_dir,
    and report changes. Deterministic given the same inputs.

    health_map / usage_map are keyed by skill_id. Skills that end up deprecated or archived
    are collected in `removed` so the caller can register them with regret_tracker.
    Archived != deleted: the file is MOVED (recoverable), not removed.
    """
    archived_dir = Path(archived_dir)
    archived_dir.mkdir(parents=True, exist_ok=True)
    report = TransitionReport()

    # Sort for deterministic processing order.
    for skill in sorted(skills, key=lambda s: s.skill_id):
        before = skill.lifecycle_state
        health = health_map.get(skill.skill_id, HealthRecord())
        usage = usage_map.get(skill.skill_id)
        if usage is None:
            continue  # no usage info -> leave untouched
        after = settle(skill, health, usage, cfg)

        if after != before:
            report.changed[skill.skill_id] = (before.value, after.value)

        if after == LifecycleState.ARCHIVED and skill.script_path.exists():
            dst = archived_dir / skill.script_path.name
            shutil.move(str(skill.script_path), str(dst))
            skill.script_path = dst
            report.archived.append(skill)

        if after in (LifecycleState.DEPRECATED, LifecycleState.ARCHIVED):
            report.removed.append(skill)

    return report
