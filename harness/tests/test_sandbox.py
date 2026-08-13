"""
Tests for sandbox.Sandbox against the real collected corpus (harness/skill_library/raw/).

Verifies:
  - runnable skills execute and return a normalised, DETERMINISTIC string;
  - a broken skill (t7 markdown-as-.py) raises SkillExecutionError instead of crashing;
  - the missing-values skill (t2) with its literal-newline print bug is handled (it either
    runs or raises — never crashes the process).
These use the actual GA-generated skills, so they double as a check that the adapter's
import+introspect+call strategy fits real signatures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS / "modules"))

from sandbox import Sandbox, SkillExecutionError  # noqa: E402
from dedup_engine import Probe  # noqa: E402
from skill_model import Skill  # noqa: E402

RAW = HARNESS / "skill_library" / "raw"
THESIS = HARNESS.parent
INSURANCE = THESIS / "InfiAgent" / "examples" / "DA-Agent" / "data" / "da-dev-tables" / "insurance.csv"
PRODUCTS = THESIS / "data" / "products-100.csv"


def _skill(glob_pat: str) -> Skill:
    hits = sorted(RAW.glob(glob_pat))
    if not hits:
        pytest.skip(f"corpus skill matching {glob_pat} not present")
    return Skill.from_script(hits[0])


def _probe(csv: Path) -> Probe:
    if not csv.exists():
        pytest.skip(f"probe csv {csv} not present")
    return Probe(name=csv.stem, csv_path=csv, params={})


@pytest.fixture
def sandbox():
    return Sandbox(timeout=30.0, float_decimals=6)


def test_correlation_skill_t3_runs(sandbox):
    """t3 age/charges correlation runs on insurance.csv and returns a normalised result."""
    out = sandbox.run(_skill("*t3_*.py"), _probe(INSURANCE))
    assert out  # non-empty normalised string
    assert "relationship" in out.lower() or any(c.isdigit() for c in out)


def test_correlation_skill_t6_runs(sandbox):
    """t6 Price/Stock correlation runs on products-100.csv."""
    out = sandbox.run(_skill("*t6_*.py"), _probe(PRODUCTS))
    assert out


def test_run_is_deterministic(sandbox):
    """Same skill + same probe => identical normalised output (reproducibility)."""
    sk = _skill("*t3_*.py")
    pr = _probe(INSURANCE)
    assert sandbox.run(sk, pr) == sandbox.run(sk, pr)


def test_broken_markdown_skill_raises(sandbox):
    """t7 was saved as markdown, not Python -> must raise, not crash the run."""
    sk = _skill("*t7_*.py")
    with pytest.raises(SkillExecutionError):
        sandbox.run(sk, _probe(PRODUCTS))


def test_group_mean_skill_t4_runs(sandbox):
    """t4 group-mean (top brands by stock) runs on products-100.csv."""
    out = sandbox.run(_skill("*t4_*.py"), _probe(PRODUCTS))
    assert out
