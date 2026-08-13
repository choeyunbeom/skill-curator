"""
Skill data model — the core types shared across the whole harness.

A GA skill = a markdown SOP (`*_sop.md`) plus its paired `.py` script. GA sometimes emits
the script with no SOP (observed during corpus collection), so `sop_path` is Optional.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class LifecycleState(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


@dataclass
class HealthRecord:
    """E3: health-signal tracking."""
    runs: int = 0
    failures: int = 0
    last_success_at: float | None = None
    staleness_exceptions: list[str] = field(default_factory=list)  # which drift broke it
    is_orphan: bool = False  # in the L1 index but the file is gone (GA dangling-pointer bug)

    @property
    def failure_rate(self) -> float:
        return self.failures / self.runs if self.runs else 0.0


@dataclass
class Skill:
    """The unit of curation. Moves raw/ -> curated/ -> archived/ as its state changes."""
    skill_id: str
    script_path: Path
    source_task: str = ""
    sop_path: Path | None = None
    created_at: float = field(default_factory=time.time)
    lifecycle_state: LifecycleState = LifecycleState.ACTIVE
    behavioural_fingerprint: str | None = None  # for E2 dedup
    health: HealthRecord = field(default_factory=HealthRecord)

    @staticmethod
    def make_id(script_path: Path) -> str:
        """Stable identifier from a hash of the file contents: same content = same id."""
        content = script_path.read_bytes()
        return hashlib.sha256(content).hexdigest()[:16]

    @classmethod
    def from_script(cls, script_path: Path, source_task: str = "") -> "Skill":
        script_path = Path(script_path)
        sop = script_path.with_name(script_path.stem + "_sop.md")
        return cls(
            skill_id=cls.make_id(script_path),
            script_path=script_path,
            source_task=source_task,
            sop_path=sop if sop.exists() else None,
        )

    @property
    def source_code(self) -> str:
        return self.script_path.read_text(encoding="utf-8", errors="replace")


@dataclass
class MergeCandidate:
    """E2: a pair/cluster of skills judged behaviourally equivalent."""
    keep: Skill                  # the surviving representative
    remove: list[Skill]          # skills removed by the merge
    evidence: dict               # which probes produced identical output (audit trail)


@dataclass
class Metrics:
    """E5: evaluation results."""
    task_success_rate: float = 0.0       # PRIMARY
    retrieval_hit_at_k: float = 0.0              # PRIMARY retrieval: any relevant in top-k (size-fair)
    retrieval_hit_outcome: float = 0.0           # hit@k on solved tasks (ignores broken-skill phantom hits)
    retrieval_precision_at_k: float = 0.0        # secondary: fraction of top-k that are relevant
    retrieval_precision_outcome: float = 0.0     # stricter: precision gated on task success
    tokens_per_task: float = 0.0
    latency_per_task: float = 0.0
    library_size: int = 0
    deletion_regret: float = 0.0
