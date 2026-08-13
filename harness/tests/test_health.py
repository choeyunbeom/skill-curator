"""
Tests for health_monitor (E3).

For now this covers scan_orphans, which detects dangling L1-index pointers:
entries the GA L1 index (global_mem_insight.txt) registers as L3 skills but whose
backing file does not exist under memory/. This is a real GA bug observed during
exploration: csv_analysis_skill.py is indexed as L3 but actually lives in temp/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

MODULES = Path(__file__).resolve().parents[1] / "modules"
sys.path.insert(0, str(MODULES))

from health_monitor import scan_orphans  # noqa: E402


# ---- helpers ---------------------------------------------------------------

INDEX_TEMPLATE = """# [Global Memory Insight]
L0(META-SOP): memory_management_sop
L2: currently empty
{l3}
L4: L4_raw_sessions/ historical sessions
"""


def _write_index(tmp_path: Path, l3_body: str) -> Path:
    p = tmp_path / "global_mem_insight.txt"
    p.write_text(INDEX_TEMPLATE.format(l3=l3_body), encoding="utf-8")
    return p


def _make_lib(tmp_path: Path, names: list[str], sub: str = "memory") -> Path:
    lib = tmp_path / sub
    lib.mkdir(parents=True)
    for n in names:
        if n.endswith("/"):
            (lib / n[:-1]).mkdir()
        else:
            (lib / n).write_text("x", encoding="utf-8")
    return lib


# ---- tests -----------------------------------------------------------------

def test_orphan_detected_when_file_missing(tmp_path):
    """An L3 entry with no backing file in memory/ is an orphan."""
    index = _write_index(tmp_path, "L3: csv_analysis_skill.py(CSV analysis)")
    lib = _make_lib(tmp_path, [])  # empty memory/
    assert scan_orphans(index, lib) == ["csv_analysis_skill.py"]


def test_present_py_is_not_orphan(tmp_path):
    index = _write_index(tmp_path, "L3: ui_detect.py")
    lib = _make_lib(tmp_path, ["ui_detect.py"])
    assert scan_orphans(index, lib) == []


def test_description_in_parens_is_stripped(tmp_path):
    index = _write_index(tmp_path, "L3: memory_cleanup_sop(memory cleanup)")
    lib = _make_lib(tmp_path, ["memory_cleanup_sop.md"])  # extensionless name -> .md
    assert scan_orphans(index, lib) == []


def test_extensionless_name_matches_md(tmp_path):
    """SOP entries are listed without an extension but exist as .md."""
    index = _write_index(tmp_path, "L3: plan_sop | subagent")
    lib = _make_lib(tmp_path, ["plan_sop.md", "subagent.md"])
    assert scan_orphans(index, lib) == []


def test_directory_entry_is_not_orphan(tmp_path):
    """skill_search / review_sop exist as directories, not files."""
    index = _write_index(tmp_path, "L3: skill_search | review_sop")
    lib = _make_lib(tmp_path, ["skill_search/", "review_sop/"])
    assert scan_orphans(index, lib) == []


def test_multi_line_l3_continuation(tmp_path):
    """The L3 block can wrap onto a following line that starts with '|'."""
    l3 = ("L3: skill_search | csv_analysis_skill.py(CSV analysis)\n"
          "| procmem_scanner | adb_ui.py")
    index = _write_index(tmp_path, l3)
    lib = _make_lib(tmp_path, ["skill_search/", "procmem_scanner.py", "adb_ui.py"])
    # only csv_analysis_skill.py is missing
    assert scan_orphans(index, lib) == ["csv_analysis_skill.py"]


def test_plus_py_entry_present(tmp_path):
    """'foo_sop+.py' needs the SOP (foo_sop.md) AND the script (foo.py); the script
    drops the '_sop' suffix, matching the real 'ljqCtrl_sop+.py' entry."""
    index = _write_index(tmp_path, "L3: ljqCtrl_sop+.py")
    lib = _make_lib(tmp_path, ["ljqCtrl_sop.md", "ljqCtrl.py"])
    assert scan_orphans(index, lib) == []


def test_plus_py_entry_orphan_when_script_missing(tmp_path):
    """SOP present but script absent -> still an orphan."""
    index = _write_index(tmp_path, "L3: ljqCtrl_sop+.py")
    lib = _make_lib(tmp_path, ["ljqCtrl_sop.md"])  # no ljqCtrl.py
    assert scan_orphans(index, lib) == ["ljqCtrl_sop+.py"]


def test_real_ga_index_flags_only_csv_skill():
    """Regression against the real GA index: csv_analysis_skill.py is the one orphan."""
    ga = Path(os.environ.get("GA_DIR",
                             Path(__file__).resolve().parents[2] / "GenericAgent"))
    index = ga / "memory" / "global_mem_insight.txt"
    lib = ga / "memory"
    if not index.exists():
        pytest.skip("GA index not present in this environment")
    orphans = scan_orphans(index, lib)
    assert "csv_analysis_skill.py" in orphans
    # everything else in the index is backed by a real file/dir
    assert orphans == ["csv_analysis_skill.py"]


# ---- evaluate_health (failure rate / staleness on the real corpus) ----------

from health_monitor import evaluate_health, _looks_like_drift  # noqa: E402
from sandbox import Sandbox  # noqa: E402
from dedup_engine import build_canonical_probes  # noqa: E402
from skill_model import Skill  # noqa: E402

RAW = Path("/Users/choeyunbeom/Desktop/thesis/harness/skill_library/raw")


def _corpus_skill(tag: str) -> Skill:
    hits = sorted(RAW.glob(f"*_{tag}_*.py"))
    if not hits:
        pytest.skip(f"corpus skill {tag} not present")
    return Skill.from_script(hits[0])


@pytest.fixture
def sandbox():
    return Sandbox(timeout=30.0, float_decimals=6)


def test_broken_skill_has_full_failure_rate(sandbox):
    """A born-broken skill (t7 markdown-as-.py) fails on every probe."""
    rec = evaluate_health(_corpus_skill("t7"), build_canonical_probes(), sandbox)
    assert rec.runs > 0
    assert rec.failure_rate == 1.0


def test_working_skill_has_zero_failure_rate(sandbox):
    """A runnable skill (t3 correlation) succeeds on every probe."""
    rec = evaluate_health(_corpus_skill("t3"), build_canonical_probes(), sandbox)
    assert rec.failure_rate == 0.0
    assert rec.last_success_at is not None


def test_health_failure_counts_are_deterministic(sandbox):
    """Same skill + same probes => same runs/failures/staleness (reproducibility).
    (last_success_at is a wall-clock timestamp and is intentionally excluded.)"""
    probes = build_canonical_probes()
    r1 = evaluate_health(_corpus_skill("t7"), probes, sandbox)
    r2 = evaluate_health(_corpus_skill("t7"), probes, sandbox)
    assert (r1.runs, r1.failures, r1.staleness_exceptions) == \
           (r2.runs, r2.failures, r2.staleness_exceptions)


def test_syntaxerror_is_not_drift():
    """Born-broken (SyntaxError) is a failure, not staleness/drift."""
    assert _looks_like_drift("SyntaxError: invalid syntax") is False


# ---- schema-drift detection (E1 organic drift + silent-failure hardening) ----

from health_monitor import _output_error_signal  # noqa: E402

DRIFT = Path("/Users/choeyunbeom/Desktop/thesis/harness/skill_library/drift_data")


class _CsvProbe:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)


def test_hard_drift_failure_is_detected_as_staleness(sandbox):
    """t3 hard-codes df['age']; on drifted insurance (age->Age) it raises KeyError, which is
    a failure AND classified as schema drift (staleness)."""
    if not (DRIFT / "insurance_drift.csv").exists():
        pytest.skip("drift data not generated (run make_drift_data.py)")
    s = _corpus_skill("t3")
    rec = evaluate_health(s, [_CsvProbe(DRIFT / "insurance_drift.csv")], sandbox)
    assert rec.failures == 1
    assert any("KeyError" in e or "age" in e for e in rec.staleness_exceptions)


def test_silent_drift_failure_is_caught(sandbox):
    """t5 defensively catches its own error and prints it instead of raising. Under drift
    (Price->unit_price) the sandbox call 'succeeds' but the skill printed an error and did no
    work — the hardened health_monitor must still count this as a (staleness) failure."""
    if not (DRIFT / "products-100_drift.csv").exists():
        pytest.skip("drift data not generated (run make_drift_data.py)")
    s = _corpus_skill("t5")
    rec = evaluate_health(s, [_CsvProbe(DRIFT / "products-100_drift.csv")], sandbox)
    assert rec.failures == 1
    assert rec.staleness_exceptions  # classified as drift via the printed "must contain" signal


def test_empty_result_is_not_a_false_failure():
    """A legitimately empty output with no printed error is NOT a failure (guards against the
    silent-failure detector misreading 'no outliers found' as a break)."""
    assert _output_error_signal("[]") is None
    assert _output_error_signal("None\nSTDOUT:") is None
    assert _output_error_signal("None\nSTDOUT:Error: CSV must contain a 'Price' column.") is not None


def test_missing_column_is_drift():
    """A KeyError on a missing column IS a schema-drift signal."""
    assert _looks_like_drift("KeyError: 'age'") is True
    assert _looks_like_drift("ModuleNotFoundError: No module named 'foo'") is True
