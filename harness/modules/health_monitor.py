"""
E3: health signals — failure rate / staleness exceptions / orphan index entries.

Staleness is produced *organically*: real schema/dependency drift is injected into
the task stream so old skills break naturally (proposal §5). No synthetic degradation
(that would reintroduce the circularity problem).
"""
from __future__ import annotations

import re
from pathlib import Path

from skill_model import HealthRecord, Skill


def evaluate_health(skill: Skill, probes, sandbox) -> HealthRecord:
    """Run the skill in the sandbox across several inputs; record failure rate,
    last success, and staleness.

    Runtime errors are caught, never crash the run (proposal). Errors that look like
    schema/dependency drift are recorded as staleness exceptions.
    """
    rec = skill.health
    for probe in probes:
        rec.runs += 1
        try:
            out = sandbox.run(skill, probe)
        except Exception as e:
            # Hard failure: the skill raised (e.g. t3's KeyError on drifted columns).
            rec.failures += 1
            msg = str(e)
            if _looks_like_drift(msg):
                rec.staleness_exceptions.append(msg[:200])
            continue
        # SILENT failure: some skills defensively catch their own error, print it, and
        # return None/empty instead of raising (e.g. t5 wraps its body in try/except and
        # prints "Error: CSV must contain 'Price'" under drift). The sandbox call "succeeds"
        # but the skill did NOT do its job — a silent staleness that execution-by-exception
        # alone misses. Detect it by inspecting the captured output for an error signal.
        err = _output_error_signal(out)
        if err:
            rec.failures += 1
            if _looks_like_drift(err):
                rec.staleness_exceptions.append(err[:200])
        else:
            import time
            rec.last_success_at = time.time()
    return rec


# Signals a skill prints when it swallows its own error (returns None/empty instead of raising).
# Kept conservative so a legitimately empty result (e.g. "no outliers" -> empty DataFrame with
# no printed error) is NOT misread as a failure.
_ERROR_PRINT_SIGNALS = (
    "error:", "must contain", "not found", "was not found",
    "traceback", "an unexpected error",
)


def _output_error_signal(out: str) -> str | None:
    """Return the offending line if the skill's captured output shows a swallowed error,
    else None. Only the STDOUT portion is inspected (that's where defensive skills print)."""
    if not out:
        return None
    low = out.lower()
    for sig in _ERROR_PRINT_SIGNALS:
        if sig in low:
            # Return the first line carrying the signal (for staleness classification).
            for line in out.splitlines():
                if sig in line.lower():
                    return line.strip()
            return sig
    return None


def _looks_like_drift(error_msg: str) -> bool:
    """Classify KeyError (missing column), ModuleNotFound (dependency),
    AttributeError (API change), and column-missing print messages as schema/dependency
    drift signals."""
    drift_signals = [
        "KeyError", "columns", "column", "ModuleNotFoundError",
        "AttributeError", "no attribute", "must contain", "not found",
    ]
    return any(s in error_msg for s in drift_signals)


# --------------------------------------------------------------------------- #
# Orphan index scan
# --------------------------------------------------------------------------- #
#
# The GA L1 index (global_mem_insight.txt) lists L3 skills on one logical line that
# may wrap onto following lines beginning with '|'. Each token looks like:
#
#     name | name.py | name(description) | name_sop+.py
#
# An entry is an *orphan* when none of its expected backing artifacts exist under
# memory/. Matching rules, derived from the real GA index:
#   - 'name.py' / 'name.md'  -> file must exist verbatim.
#   - 'name' (no extension)  -> file 'name', 'name.md', or 'name.py', OR dir 'name'.
#   - 'foo_sop+.py'          -> GA shorthand for "the SOP and its script both exist":
#                               requires the SOP 'foo_sop(.md)' AND the script 'foo.py'
#                               (note the script drops the '_sop' suffix, as seen with
#                                'ljqCtrl_sop+.py' -> ljqCtrl_sop.md + ljqCtrl.py).
# The '(description)' suffix is metadata and is stripped before matching.

_DESC_RE = re.compile(r"\([^)]*\)")


def _extract_l3_entries(index_text: str) -> list[str]:
    """Pull the L3 block (possibly multi-line) from the index and return cleaned
    entry names, in index order, deduplicated."""
    lines = index_text.splitlines()
    block: list[str] = []
    capturing = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("L3:"):
            capturing = True
            block.append(stripped[len("L3:"):])
            continue
        if capturing:
            # Continuation lines for the L3 block start with '|'.
            if stripped.startswith("|"):
                block.append(stripped)
            else:
                break
    raw = " ".join(block)

    entries: list[str] = []
    seen: set[str] = set()
    for tok in raw.split("|"):
        name = _DESC_RE.sub("", tok).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        entries.append(name)
    return entries


def _entry_satisfied(name: str, library_dir: Path) -> bool:
    """True if the index entry is backed by a real artifact under library_dir."""
    if name.endswith("+.py"):
        # Shorthand: both the SOP and its script must exist. The SOP keeps its name
        # (e.g. ljqCtrl_sop -> ljqCtrl_sop.md); the script drops a trailing '_sop'
        # (e.g. ljqCtrl_sop -> ljqCtrl.py).
        sop_base = name[: -len("+.py")]
        script_base = sop_base[: -len("_sop")] if sop_base.endswith("_sop") else sop_base
        sop_ok = (library_dir / f"{sop_base}.md").exists() or (library_dir / sop_base).exists()
        py_ok = (library_dir / f"{script_base}.py").exists()
        return sop_ok and py_ok

    if "." in name:  # explicit extension (e.g. ui_detect.py, foo.md)
        return (library_dir / name).exists()

    # Extensionless name: accept the bare name, a .md/.py sibling, or a directory.
    candidates = [name, f"{name}.md", f"{name}.py"]
    return any((library_dir / c).exists() for c in candidates)


def scan_orphans(index_path: Path, library_dir: Path) -> list[str]:
    """Detect L1-index L3 entries whose backing file is missing under library_dir.

    This is GA's real dangling-pointer bug (an L3 entry pointing at a file that lives
    in temp/, not memory/). Reported as a lightweight third operation alongside
    merge/prune. Returns orphan entry names in index order.
    """
    index_path = Path(index_path)
    library_dir = Path(library_dir)
    entries = _extract_l3_entries(index_path.read_text(encoding="utf-8", errors="replace"))
    return [e for e in entries if not _entry_satisfied(e, library_dir)]
