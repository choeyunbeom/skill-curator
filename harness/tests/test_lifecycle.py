"""
Tests for lifecycle_manager (E3): the active -> stale -> deprecated -> archived state
machine, its multi-step `settle`, and `apply_transitions` (file moves + reporting).

Covers determinism (same inputs => same decisions) and the "archived != deleted" invariant
(the file is moved to archived/, not removed).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODULES = Path(__file__).resolve().parents[1] / "modules"
sys.path.insert(0, str(MODULES))

from lifecycle_manager import (  # noqa: E402
    LifecycleConfig, UsageStats, transition, settle, apply_transitions,
)
from skill_model import HealthRecord, LifecycleState, Skill  # noqa: E402


CFG = LifecycleConfig()


def _skill(tmp_path: Path, name="s.py", state=LifecycleState.ACTIVE) -> Skill:
    p = tmp_path / name
    p.write_text("x = 1\n")
    sk = Skill.from_script(p)
    sk.lifecycle_state = state
    return sk


def _usage(days_since_use=0.0, has_replacement=False) -> UsageStats:
    return UsageStats(last_used_at=None, use_count=0,
                      days_since_use=days_since_use, has_replacement=has_replacement)


# ---- single-step transition ------------------------------------------------

def test_active_stays_active_when_healthy(tmp_path):
    sk = _skill(tmp_path)
    assert transition(sk, HealthRecord(), _usage(days_since_use=1.0), CFG) == LifecycleState.ACTIVE


def test_active_to_stale_when_unused(tmp_path):
    sk = _skill(tmp_path)
    assert transition(sk, HealthRecord(), _usage(days_since_use=30.0), CFG) == LifecycleState.STALE


def test_active_to_stale_on_staleness_exception(tmp_path):
    sk = _skill(tmp_path)
    h = HealthRecord(staleness_exceptions=["KeyError: 'age'"])
    assert transition(sk, h, _usage(days_since_use=0.0), CFG) == LifecycleState.STALE


def test_stale_to_deprecated_on_high_failure_rate(tmp_path):
    sk = _skill(tmp_path, state=LifecycleState.STALE)
    h = HealthRecord(runs=4, failures=4)  # rate 1.0
    assert transition(sk, h, _usage(), CFG) == LifecycleState.DEPRECATED


def test_deprecated_to_archived_needs_replacement(tmp_path):
    sk = _skill(tmp_path, state=LifecycleState.DEPRECATED)
    # long-deprecated but no replacement -> stays deprecated
    assert transition(sk, HealthRecord(), _usage(days_since_use=30.0, has_replacement=False), CFG) \
        == LifecycleState.DEPRECATED
    # with a replacement -> archived
    assert transition(sk, HealthRecord(), _usage(days_since_use=30.0, has_replacement=True), CFG) \
        == LifecycleState.ARCHIVED


# ---- multi-step settle -----------------------------------------------------

def test_settle_cascades_active_to_deprecated(tmp_path):
    """A badly-broken, unused skill should fall active -> stale -> deprecated in one pass."""
    sk = _skill(tmp_path)
    h = HealthRecord(runs=4, failures=4, staleness_exceptions=["KeyError"])
    assert settle(sk, h, _usage(days_since_use=30.0), CFG) == LifecycleState.DEPRECATED


def test_settle_is_deterministic(tmp_path):
    sk1 = _skill(tmp_path, name="a.py")
    sk2 = _skill(tmp_path, name="b.py")
    h = HealthRecord(runs=2, failures=2, staleness_exceptions=["KeyError"])
    u = _usage(days_since_use=30.0, has_replacement=True)
    assert settle(sk1, h, u, CFG) == settle(sk2, h, u, CFG)


# ---- apply_transitions (file moves + report) -------------------------------

def test_apply_archives_and_moves_file(tmp_path):
    curated = tmp_path / "curated"
    curated.mkdir()
    archived = tmp_path / "archived"

    sk = _skill(curated, name="dead.py", state=LifecycleState.DEPRECATED)
    health_map = {sk.skill_id: HealthRecord()}
    usage_map = {sk.skill_id: _usage(days_since_use=30.0, has_replacement=True)}

    report = apply_transitions([sk], health_map, usage_map, CFG, archived)

    assert sk.lifecycle_state == LifecycleState.ARCHIVED
    assert sk in report.archived
    # archived != deleted: file moved, still recoverable
    assert not (curated / "dead.py").exists()
    assert (archived / "dead.py").exists()
    assert sk.script_path == archived / "dead.py"


def test_apply_is_deterministic(tmp_path):
    def build(sub):
        d = tmp_path / sub
        d.mkdir()
        sk = _skill(d, name="s.py")
        return sk, {sk.skill_id: HealthRecord(runs=2, failures=2, staleness_exceptions=["KeyError"])}, \
            {sk.skill_id: _usage(days_since_use=30.0)}

    s1, h1, u1 = build("a")
    s2, h2, u2 = build("b")
    r1 = apply_transitions([s1], h1, u1, CFG, tmp_path / "arc_a")
    r2 = apply_transitions([s2], h2, u2, CFG, tmp_path / "arc_b")
    assert s1.lifecycle_state == s2.lifecycle_state
    assert list(r1.changed.values()) == list(r2.changed.values())
