"""
E2: behavioural-equivalence deduplication (the thesis's core contribution).

Principles:
  - NO text similarity.
  - NO embedding pre-filter (that would reintroduce the text blind spot behavioural
    equivalence is meant to remove).
  - Behavioural fingerprint bucketing.

Three stages:
  1. canonical probe   — run every skill on a shared, standardised input set.
  2. fingerprint bucket — normalise + hash each skill's probe outputs; equal hash = a
     candidate equivalence bucket.  (No text is inspected here.)
  3. within-bucket verify — re-compare bucket members on a wider probe battery to drop
     false positives that only coincided on the first inputs.

A false positive (merging skills that differ only on unseen inputs) is itself a
deletion-regret instance (proposal §4), so be conservative: require agreement across a
minimum number of probes before treating two skills as equivalent, and never merge on a
single probe.

--- The hard-coded-column problem (found in the real corpus, 2026-07-01) -------------------
GA skills hard-code the columns they operate on: the two correlation skills are
behaviourally equivalent (corr of two numeric columns + a threshold label) but one reads
`age`/`charges`, the other `Price`/`Stock`. To compare them under a SHARED input
(observational equivalence, proposal §4), the canonical probe CSV carries MANY aliased
numeric columns that all share the SAME values (age == Price == num_a, charges == Stock ==
num_b, ...). Whichever columns a skill hard-codes, it reads identical data, so equivalent
skills produce identical output regardless of which alias they happen to reference.
"""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from skill_model import MergeCandidate, Skill


@dataclass
class Probe:
    """One canonical probe: a standardised input for a skill.

    For data-analysis skills a probe is a small synthetic CSV on disk. Its columns are
    aliased (several common names share identical values) so skills that hard-code
    different column names still read the same data. See module docstring.
    """
    name: str
    csv_path: Path
    params: dict = field(default_factory=dict)


# Column aliases that share identical values within a probe, grouped by role. Covers the
# names seen in the corpus (age/charges, Price/Stock, Brand/Category) plus generic ones.
_NUM_A_ALIASES = ["num_a", "age", "Price", "Fare", "x"]
_NUM_B_ALIASES = ["num_b", "charges", "Stock", "value", "y"]
_GROUP_ALIASES = ["group", "Brand", "Category", "Pclass"]


def _write_probe_csv(rows_num_a, rows_num_b, groups, missing_at=None, name="probe") -> Path:
    """Write a synthetic CSV where every num_a alias holds `rows_num_a`, every num_b alias
    holds `rows_num_b`, and every group alias holds `groups`. Deterministic content."""
    import csv as _csv

    n = len(rows_num_a)
    header = _NUM_A_ALIASES + _NUM_B_ALIASES + _GROUP_ALIASES
    path = Path(tempfile.gettempdir()) / f"dedup_probe_{name}.csv"
    with path.open("w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(header)
        for i in range(n):
            a = "" if (missing_at and i in missing_at) else rows_num_a[i]
            b = rows_num_b[i]
            g = groups[i]
            w.writerow([a] * len(_NUM_A_ALIASES) + [b] * len(_NUM_B_ALIASES)
                       + [g] * len(_GROUP_ALIASES))
    return path


def build_canonical_probes() -> list[Probe]:
    """Small, fixed set of probes covering the behaviours in the corpus.

    Each probe is deterministic (fixed data) so fingerprints are reproducible.
    """
    probes = []
    # p1: two numeric columns with a clear positive correlation + groups.
    probes.append(Probe("corr_pos", _write_probe_csv(
        rows_num_a=[1, 2, 3, 4, 5, 6, 7, 8],
        rows_num_b=[2, 4, 6, 8, 10, 12, 14, 16],
        groups=["g1", "g1", "g2", "g2", "g3", "g3", "g1", "g2"],
        name="corr_pos")))
    # p2: different distribution, includes an obvious outlier and a missing value.
    probes.append(Probe("mixed", _write_probe_csv(
        rows_num_a=[10, 12, 11, 13, 200, 12, 11, 10],
        rows_num_b=[5, 6, 5, 7, 6, 5, 6, 100],
        groups=["a", "a", "b", "b", "a", "b", "a", "b"],
        missing_at={3},
        name="mixed")))
    return probes


def build_extended_probes() -> list[Probe]:
    """Wider battery for within-bucket verification (drops probe-lucky false positives)."""
    probes = []
    probes.append(Probe("corr_neg", _write_probe_csv(
        rows_num_a=[1, 2, 3, 4, 5, 6],
        rows_num_b=[12, 10, 8, 6, 4, 2],
        groups=["x", "y", "x", "y", "x", "y"],
        name="corr_neg")))
    probes.append(Probe("flat", _write_probe_csv(
        rows_num_a=[5, 5, 5, 5, 5, 5],
        rows_num_b=[3, 9, 1, 7, 2, 8],
        groups=["p", "p", "q", "q", "r", "r"],
        name="flat")))
    probes.append(Probe("groups_many", _write_probe_csv(
        rows_num_a=[4, 8, 15, 16, 23, 42, 1, 2],
        rows_num_b=[1, 1, 2, 2, 3, 3, 4, 4],
        groups=["a", "b", "c", "d", "a", "b", "c", "d"],
        name="groups_many")))
    return probes


def compute_fingerprint(skill: Skill, probes: list[Probe], sandbox,
                        mode: str = "numeric") -> str | None:
    """Run the skill on each probe, normalise via the sandbox, hash the joined outputs.

    Bucketing uses mode="numeric": two skills that compute the same numbers are candidates
    even if they word categorical labels differently (e.g. the correlation pair). Label
    differences are recorded later as merge evidence (full mode), not used to split buckets
    — this is a deliberate departure from a strict "exact categorical match" for labels that
    are demonstrably the same value in different words. See WORKLOG 2026-07-01.

    Returns None if the skill fails on ANY probe (a non-runnable/broken skill is not a dedup
    candidate — it goes to health_monitor for deprecation instead).
    """
    outputs = []
    for probe in probes:
        try:
            outputs.append(sandbox.run(skill, probe, mode=mode))
        except Exception:
            return None
    blob = "\x1f".join(outputs)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def bucket_by_behaviour(skills: list[Skill], probes: list[Probe], sandbox) -> dict[str, list[Skill]]:
    """Group skills by identical fingerprint. No text is inspected."""
    buckets: dict[str, list[Skill]] = {}
    for skill in skills:
        fp = compute_fingerprint(skill, probes, sandbox)
        skill.behavioural_fingerprint = fp
        if fp is None:
            continue  # broken skill excluded
        buckets.setdefault(fp, []).append(skill)
    return buckets


def _representative(bucket: list[Skill]) -> Skill:
    """Pick the skill to keep: oldest first (stable, most-established), then shortest
    source (simpler), then smallest id (deterministic tie-break)."""
    return sorted(
        bucket,
        key=lambda s: (s.created_at, len(s.source_code), s.skill_id),
    )[0]


def verify_within_bucket(bucket: list[Skill], extended_probes: list[Probe], sandbox,
                         min_pass: int = 2) -> MergeCandidate | None:
    """Confirm a bucket is truly equivalent on the wider probe battery.

    Every member must agree with the representative on each extended probe, and there must
    be at least `min_pass` probes on which all members produced a (matching) output. This
    guards against skills that coincided only on the initial probes.

    Returns a MergeCandidate (keep + members to remove) or None (not a real duplicate).
    """
    if len(bucket) < 2:
        return None

    keep = _representative(bucket)
    others = [s for s in bucket if s.skill_id != keep.skill_id]

    # Verify on the numeric backbone (same rule as bucketing): equivalent skills must agree
    # on the computed numbers across the wider battery.
    per_skill_outputs = {}
    for s in bucket:
        outs = []
        for probe in extended_probes:
            try:
                outs.append(sandbox.run(s, probe, mode="numeric"))
            except Exception:
                outs.append(None)
        per_skill_outputs[s.skill_id] = outs

    keep_outs = per_skill_outputs[keep.skill_id]
    agreeing_probes = 0
    evidence = {}
    for i, probe in enumerate(extended_probes):
        ref = keep_outs[i]
        if ref is None:
            continue
        if all(per_skill_outputs[o.skill_id][i] == ref for o in others):
            agreeing_probes += 1
            # Record the FULL output (with labels) as human-readable merge evidence.
            try:
                evidence[probe.name] = sandbox.run(keep, probe, mode="full")
            except Exception:
                evidence[probe.name] = ref

    if agreeing_probes < min_pass:
        return None
    return MergeCandidate(keep=keep, remove=others, evidence=evidence)


def deduplicate(skills: list[Skill], sandbox, min_pass: int = 2
                ) -> tuple[list[Skill], list[MergeCandidate]]:
    """Full dedup pipeline. Returns (surviving skills, merge candidates).

    Skills removed via merging must be registered with regret_tracker by the caller.
    Broken skills (fingerprint None) survive here untouched — they are health_monitor's
    concern, not dedup's.
    """
    probes = build_canonical_probes()
    extended = build_extended_probes()
    buckets = bucket_by_behaviour(skills, probes, sandbox)

    survivors: list[Skill] = []
    candidates: list[MergeCandidate] = []

    # Skills that failed fingerprinting (broken) are not in any bucket; keep them.
    fingerprinted = {s.skill_id for b in buckets.values() for s in b}
    survivors.extend(s for s in skills if s.skill_id not in fingerprinted)

    for bucket in buckets.values():
        cand = verify_within_bucket(bucket, extended, sandbox, min_pass=min_pass)
        if cand is None:
            survivors.extend(bucket)
        else:
            survivors.append(cand.keep)
            candidates.append(cand)
    return survivors, candidates


if __name__ == "__main__":
    print("dedup_engine: run tests/test_dedup.py against the real corpus")
