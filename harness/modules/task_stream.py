"""
Health inputs (E3), two purposes, kept separate:

  1. CURATION health  -> `build_curation_probes`: run each skill on the ORIGINAL-schema CSV
     of its domain — the data the E5 benchmark ACTUALLY evaluates on. A skill that breaks
     on the original schema (e.g. the drift-adapted t9 reading `unit_price` -> KeyError on
     the original `Price`/`charges` tables) is correctly flagged for removal. This is what
     decides deprecation, so curation targets the world the benchmark scores in.

  2. STALENESS DIAGNOSIS (§5 reporting only) -> `build_staleness_diagnosis`: run a skill on
     BOTH its original CSV and its drifted CSV and report the transition. A skill that is
     OK-on-original but FAILS-on-drift is *organically stale* (once worked, broke under real
     schema drift) — distinct from born-broken (fails everywhere) and from schema-mismatch
     (t9: fails on original because it was authored for the drift schema). This evidences
     the proposal §3 "organic staleness" pillar WITHOUT feeding the curation decision.

Why NOT curate on the drifted CSV (the previous 2026-07-05 wiring, now reversed 2026-07-15):
the E1 drift lives in SEPARATE CSVs the E5 benchmark never runs on. Judging health on the
drift CSV kept the drift-adapted twin (t9) and dropped the original-schema twins (t3/t5),
so on the ORIGINAL-schema insurance.csv the LLM copied t9's `charges_usd` -> KeyError -> the
curated (ON) library REFUSED tasks 26/27 while raw (OFF) answered. Curation must judge on the
data the skill will actually face at eval time. See WORKLOG 2026-07-15 (reproduction + this
reversal).

Neither path ever modifies a skill; only which real CSV it runs on differs — staleness stays
organic (no synthetic degradation). The aliased dedup probes
(dedup_engine.build_canonical_probes) remain E2-only: they carry every column name at once, so
they are blind to schema and cannot decide health here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Domain detection: which real dataset a skill consumes, inferred from the
# column names it reads. Covers pre- AND post-drift names so a skill wired to
# either schema version is still routed to its domain's CURRENT CSV.
# --------------------------------------------------------------------------- #
_DOMAIN_COLUMN_SIGNALS = {
    # insurance: age/charges (original) -> Age/charges_usd (drifted)
    "insurance": ("charges", "charges_usd", "'age'", '"age"', "insurance"),
    # products: Price/Stock/Brand (original) -> unit_price/stock_qty/brand_name (drifted)
    "products": ("price", "unit_price", "stock", "stock_qty", "brand", "brand_name"),
    # titanic: Fare/Pclass (no drift version collected)
    "titanic": ("fare", "pclass", "survived"),
}


@dataclass(frozen=True)
class TaskStreamProbe:
    """A health input: the current-schema CSV for one domain. Duck-types the dedup Probe
    (the sandbox only reads `.csv_path`)."""
    name: str
    csv_path: Path


def _detect_domain(skill) -> str | None:
    """Infer which dataset a skill targets from the column names in its source. Returns the
    domain key, or None if no domain signal is found (e.g. GA emitted only a doc stub)."""
    try:
        src = Path(skill.script_path).read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return None
    # Score each domain by how many of its signals appear; pick the strongest.
    best, best_score = None, 0
    for domain, signals in _DOMAIN_COLUMN_SIGNALS.items():
        score = sum(1 for s in signals if s.lower() in src)
        if score > best_score:
            best, best_score = domain, score
    return best if best_score > 0 else None


def eval_data_map(base_dir: Path, dabench_dir: Path) -> dict[str, Path]:
    """Domain -> the ORIGINAL-schema CSV the E5 benchmark evaluates on. This is the reference
    for the CURATION health decision (a skill must work on the data it will actually face).

    base_dir     : harness/ root (holds data/ via its parent).
    dabench_dir  : InfiAgent DA-Agent dir (holds data/da-dev-tables/).
    """
    tables = Path(dabench_dir) / "data" / "da-dev-tables"
    products_orig = Path(base_dir).parent / "data" / "products-100.csv"
    return {
        "insurance": tables / "insurance.csv",       # original schema: age/charges
        "products": products_orig,                    # original schema: Price/Stock/Brand
        "titanic": tables / "titanic.csv",
    }


def drift_data_map(base_dir: Path, dabench_dir: Path) -> dict[str, Path]:
    """Domain -> the DRIFTED CSV (post schema drift), used ONLY for staleness diagnosis
    (§5 reporting), never for the curation decision. Titanic has no drift version collected."""
    drift = Path(base_dir) / "skill_library" / "drift_data"
    return {
        "insurance": drift / "insurance_drift.csv",
        "products": drift / "products-100_drift.csv",
        # titanic: no drift collected -> omitted (no transition to report)
    }


def build_curation_probes(skill, base_dir: Path, dabench_dir: Path) -> list[TaskStreamProbe]:
    """CURATION health inputs for one skill: the ORIGINAL-schema CSV of its domain (the data
    the benchmark evaluates on). Empty list when the domain is undetectable or its CSV is
    missing — the caller then falls back to the canonical probes so the skill is still run."""
    domain = _detect_domain(skill)
    if domain is None:
        return []
    csv = eval_data_map(base_dir, dabench_dir).get(domain)
    if csv is None or not Path(csv).exists():
        return []
    return [TaskStreamProbe(name=f"eval_{domain}", csv_path=Path(csv))]


def build_staleness_diagnosis(skill, base_dir: Path, dabench_dir: Path):
    """Staleness DIAGNOSIS (§5 reporting only, not a curation input): return
    (original_probe, drift_probe) for the skill's domain so a caller can run the skill on
    both and classify the transition:
        OK-original & FAIL-drift  -> organically STALE (once worked, broke under drift)
        FAIL-original             -> schema-mismatch / born-broken (not a drift-staleness case)
    Returns (None, None) when the domain is undetectable or has no drift version."""
    domain = _detect_domain(skill)
    if domain is None:
        return None, None
    orig = eval_data_map(base_dir, dabench_dir).get(domain)
    drift = drift_data_map(base_dir, dabench_dir).get(domain)
    if not orig or not Path(orig).exists() or not drift or not Path(drift).exists():
        return None, None
    return (TaskStreamProbe(name=f"orig_{domain}", csv_path=Path(orig)),
            TaskStreamProbe(name=f"drift_{domain}", csv_path=Path(drift)))
