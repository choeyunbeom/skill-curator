"""
Tests for dedup_engine (E2) against the real collected corpus.

The corpus contains one genuine behavioural-equivalence pair — t3
(analyze_age_charges_correlation) and t6 (analyze_price_stock_correlation): different
names/columns/thresholds, same behaviour (corr of two numeric columns + a label). The
canonical probe uses aliased columns sharing identical values so both skills read the same
data despite hard-coding different column names.

Checks:
  - t3 and t6 land in the SAME fingerprint bucket and become a merge candidate (positive);
  - behaviourally different skills (missing-values, outlier, group-mean) do NOT merge with
    them (no false positives);
  - a broken skill (t7) gets no fingerprint and survives dedup untouched (health's job);
  - the pipeline is deterministic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS / "modules"))

from dedup_engine import (  # noqa: E402
    build_canonical_probes, build_extended_probes, bucket_by_behaviour,
    compute_fingerprint, deduplicate,
)
from sandbox import Sandbox  # noqa: E402
from skill_model import Skill  # noqa: E402

RAW = HARNESS / "skill_library" / "raw"


def _load_corpus() -> dict[str, Skill]:
    """Map a short tag (t2..t7) -> Skill for the collected corpus."""
    skills = {}
    for p in sorted(RAW.glob("*.py")):
        # filenames look like <ts>_t3_C_corr_...
        tag = p.name.split("_")[1]
        skills[tag] = Skill.from_script(p)
    return skills


@pytest.fixture(scope="module")
def corpus():
    c = _load_corpus()
    if not {"t3", "t6"} <= set(c):
        pytest.skip("correlation pair (t3,t6) not present in corpus")
    return c


@pytest.fixture
def sandbox():
    return Sandbox(timeout=30.0, float_decimals=6)


def test_correlation_pair_shares_bucket(corpus, sandbox):
    """t3 and t6 must fingerprint identically (same behaviour on aliased probes)."""
    probes = build_canonical_probes()
    fp3 = compute_fingerprint(corpus["t3"], probes, sandbox)
    fp6 = compute_fingerprint(corpus["t6"], probes, sandbox)
    assert fp3 is not None and fp6 is not None
    assert fp3 == fp6, "correlation skills should be behaviourally equivalent"


def test_different_behaviours_do_not_share_bucket(corpus, sandbox):
    """Missing-values / outlier / group-mean must NOT collide with the correlation pair."""
    probes = build_canonical_probes()
    fp_corr = compute_fingerprint(corpus["t3"], probes, sandbox)
    for tag in ("t4", "t5"):
        if tag not in corpus:
            continue
        fp = compute_fingerprint(corpus[tag], probes, sandbox)
        if fp is not None:
            assert fp != fp_corr, f"{tag} must not be equivalent to the correlation pair"


def test_deduplicate_merges_correlation_pair(corpus, sandbox):
    """Full pipeline: exactly the t3/t6 pair should form one merge candidate."""
    skills = list(corpus.values())
    survivors, candidates = deduplicate(skills, sandbox, min_pass=2)

    merged_ids = {s.skill_id for c in candidates for s in c.remove}
    corr_ids = {corpus["t3"].skill_id, corpus["t6"].skill_id}
    # one of the correlation pair is removed (merged into the other)
    assert len(merged_ids & corr_ids) == 1
    # survivors keep exactly one representative of the pair
    surv_ids = {s.skill_id for s in survivors}
    assert len(surv_ids & corr_ids) == 1
    # nothing outside the correlation pair was merged away
    assert merged_ids <= corr_ids


def test_broken_skill_survives_dedup(corpus, sandbox):
    """t7 (markdown-as-.py) gets no fingerprint and is not merged (health handles it)."""
    if "t7" not in corpus:
        pytest.skip("broken skill t7 not present")
    probes = build_canonical_probes()
    assert compute_fingerprint(corpus["t7"], probes, sandbox) is None
    survivors, _ = deduplicate(list(corpus.values()), sandbox)
    assert corpus["t7"].skill_id in {s.skill_id for s in survivors}


def test_deduplicate_deterministic(corpus, sandbox):
    """Same corpus + same config => same merge decision (reproducibility)."""
    s1, c1 = deduplicate(list(corpus.values()), sandbox, min_pass=2)
    s2, c2 = deduplicate(list(corpus.values()), sandbox, min_pass=2)
    assert {s.skill_id for s in s1} == {s.skill_id for s in s2}
    assert [(c.keep.skill_id, sorted(x.skill_id for x in c.remove)) for c in c1] == \
           [(c.keep.skill_id, sorted(x.skill_id for x in c.remove)) for c in c2]
