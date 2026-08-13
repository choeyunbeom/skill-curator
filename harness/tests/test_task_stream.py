"""
Tests for task_stream (E3 health inputs), eval-world health semantics (reversed 2026-07-15).

Curation health runs each skill on the ORIGINAL-schema CSV the E5 benchmark evaluates on
(`build_curation_probes`), so a skill authored for the drift schema (t9 -> KeyError on the
original) is removed while an original-healthy skill (t3/t5) survives. Staleness under drift
is a SEPARATE diagnosis (`build_staleness_diagnosis`), not a curation input.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "modules"
sys.path.insert(0, str(MODULES))

from skill_model import Skill  # noqa: E402
from sandbox import Sandbox  # noqa: E402
from health_monitor import evaluate_health  # noqa: E402
from task_stream import (  # noqa: E402
    _detect_domain, build_curation_probes, build_staleness_diagnosis,
    eval_data_map, drift_data_map,
)

RAW = ROOT / "skill_library" / "raw"
DABENCH = Path(os.environ.get("DABENCH_DIR",
                              ROOT.parent / "InfiAgent" / "examples" / "DA-Agent"))

# Health probes execute skills against the real DABench tables. Without the clone there is
# nothing to run them on, so the whole module is skipped rather than failed.
pytestmark = pytest.mark.skipif(
    not (DABENCH / "data" / "da-dev-tables" / "insurance.csv").exists(),
    reason="InfiAgent-DABench clone not present (set $DABENCH_DIR) — see README",
)

# The drifted CSVs are experiment inputs, not shipped with the repo: regenerate them with
# `python make_drift_data.py` once the source tables are in place. Tests that need the drift
# world skip until then.
DRIFT = ROOT / "skill_library" / "drift_data"
requires_drift_data = pytest.mark.skipif(
    not (DRIFT / "insurance_drift.csv").exists() or not (DRIFT / "products-100_drift.csv").exists(),
    reason="drift CSVs absent — run make_drift_data.py (see DATA_LICENSES.md)",
)


def _skill(glob: str) -> Skill:
    matches = sorted(RAW.glob(glob))
    assert matches, f"no raw skill matching {glob}"
    return Skill.from_script(matches[0])


# ---- domain routing --------------------------------------------------------

@pytest.mark.parametrize("glob,expected", [
    ("*t3_*age_charges*.py", "insurance"),
    ("*t4_*top_brands*.py", "products"),
    ("*t5_*price_outliers*.py", "products"),
    ("*t6_*correlation*.py", "products"),
    ("*t9_*outlier_drift*.py", "products"),
])
def test_domain_detection(glob, expected):
    assert _detect_domain(_skill(glob)) == expected


def test_eval_data_map_points_at_ORIGINAL_schema():
    m = eval_data_map(ROOT, DABENCH)
    assert m["insurance"].name == "insurance.csv"        # original age/charges
    assert m["products"].name == "products-100.csv"      # original Price/Stock/Brand
    assert m["titanic"].name == "titanic.csv"


def test_drift_data_map_points_at_drifted_schema():
    m = drift_data_map(ROOT, DABENCH)
    assert m["insurance"].name == "insurance_drift.csv"
    assert m["products"].name == "products-100_drift.csv"


def test_curation_probe_is_deterministic_and_original():
    s = _skill("*t3_*age_charges*.py")
    a = build_curation_probes(s, ROOT, DABENCH)
    b = build_curation_probes(s, ROOT, DABENCH)
    assert [p.csv_path for p in a] == [p.csv_path for p in b]
    assert len(a) == 1 and a[0].csv_path.name == "insurance.csv"


def test_undetectable_skill_returns_no_probe(tmp_path):
    # A schema-agnostic / doc-only stub has no domain signal -> empty list, so the caller
    # falls back to canonical probes instead of silently skipping the skill.
    stub = tmp_path / "generic.py"
    stub.write_text("import pandas as pd\n\ndef run(p):\n    return pd.read_csv(p).shape\n")
    assert _detect_domain(Skill.from_script(stub)) is None
    assert build_curation_probes(Skill.from_script(stub), ROOT, DABENCH) == []


# ---- the CURATION decision (original-schema health) ------------------------

@requires_drift_data
def test_curation_health_removes_drift_adapted_skill_keeps_original():
    """On the ORIGINAL-schema CSV the benchmark uses: t9 (drift-adapted `unit_price`) FAILS
    (KeyError) and must be flagged for removal; t3/t5 (original schema) PASS and survive."""
    sandbox = Sandbox(float_decimals=6)

    t9 = _skill("*t9_*outlier_drift*.py")
    h9 = evaluate_health(t9, build_curation_probes(t9, ROOT, DABENCH), sandbox)
    assert h9.failure_rate == 1.0, "t9 must fail on the original schema (KeyError unit_price)"

    t3 = _skill("*t3_*age_charges*.py")
    h3 = evaluate_health(t3, build_curation_probes(t3, ROOT, DABENCH), sandbox)
    assert h3.failure_rate == 0.0, "t3 must pass on the original insurance schema"

    t5 = _skill("*t5_*price_outliers*.py")
    h5 = evaluate_health(t5, build_curation_probes(t5, ROOT, DABENCH), sandbox)
    assert h5.failure_rate == 0.0, "t5 must pass on the original products schema"


# ---- staleness DIAGNOSIS (separate axis, §3 evidence, not a removal input) --

@requires_drift_data
def test_staleness_diagnosis_pair_is_original_then_drift():
    s = _skill("*t3_*age_charges*.py")
    orig, drift = build_staleness_diagnosis(s, ROOT, DABENCH)
    assert orig is not None and drift is not None
    assert orig.csv_path.name == "insurance.csv"
    assert drift.csv_path.name == "insurance_drift.csv"


@requires_drift_data
def test_t3_is_organically_stale_OK_original_FAIL_drift():
    """t3 evidences organic staleness: works on the original schema, breaks under drift.
    This is a DIAGNOSIS signal (§3), NOT a removal trigger — t3 survives curation because it
    is healthy on the eval-world (original) data."""
    sandbox = Sandbox(float_decimals=6)
    t3 = _skill("*t3_*age_charges*.py")
    orig, drift = build_staleness_diagnosis(t3, ROOT, DABENCH)

    h_orig = evaluate_health(t3, [orig], sandbox)
    assert h_orig.failure_rate == 0.0, "t3 healthy on original (once-worked)"

    t3.health.__init__()  # reset the shared health record for the second run
    h_drift = evaluate_health(t3, [drift], sandbox)
    assert h_drift.failure_rate == 1.0, "t3 breaks under drift (now-stale)"
