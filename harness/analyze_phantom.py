"""
Phantom-hit decomposition of the ON-vs-OFF success gap (E5).

At temp=0 the raw (OFF) library shows a raw success lead over the curated (ON) library,
concentrated in seed 2. This script tests whether that lead is REAL (OFF retrieved a valid
skill that curation removed) or a PHANTOM (OFF's only extra relevant skills are the
born-broken t2/t7, which are pure prompt text — they can't execute, so they cannot actually
solve a task; the LLM won by its own code and the broken skill just happened to sit in the
OFF prompt).

For each seed, among tasks where OFF is correct and ON is wrong, we split:
  - genuine loss: OFF retrieved a VALID skill ON lacked (here only t6, which dedup merged
    into t3) — a real curation cost.
  - phantom: OFF's only raw-only relevant skills were BROKEN (t2/t7) or the skills were
    shared with ON — i.e. LLM non-determinism, not a skill advantage.

We then report the phantom-corrected gap (genuine OFF wins vs ON wins) per seed.

Run under the GA venv:
    GenericAgent/.venv/bin/python harness/analyze_phantom.py logs/e5_run_<stamp>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS / "modules"))

from run_experiment import accumulate  # noqa: E402
from sandbox import Sandbox, SkillExecutionError  # noqa: E402
from dedup_engine import build_canonical_probes  # noqa: E402


def _broken_skill_tags(id2stem) -> set[str]:
    """Tags (t2..t7) whose skill fails to execute — determined by running them, not hard-coded."""
    raw = accumulate(HARNESS / "skill_library" / "raw")
    sb = Sandbox()
    probe = build_canonical_probes()[0]
    broken = set()
    for s in raw:
        try:
            sb.run(s, probe)
        except SkillExecutionError:
            broken.add(id2stem[s.skill_id])
    return broken


def main():
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(
        (HARNESS / "logs").glob("e5_run_*.json"))[-1]
    d = json.loads(log_path.read_text())

    raw = accumulate(HARNESS / "skill_library" / "raw")
    id2stem = {s.skill_id: s.script_path.stem.split("_")[1] for s in raw}
    all_tags = set(id2stem.values())

    # Curated survivors = tags present in the ON per-task retrieved sets (t3/t4/t5).
    on_runs, off_runs = d["per_task_on"], d["per_task_off"]
    curated_tags = set()
    for run in on_runs:
        for p in run:
            for sid in p.get("retrieved", []):
                curated_tags.add(id2stem.get(sid, "?"))
    curated_tags &= all_tags
    raw_only_tags = all_tags - curated_tags               # t2/t6/t7
    broken = _broken_skill_tags(id2stem)                  # t2/t7
    valid_raw_only = raw_only_tags - broken               # t6

    print(f"log: {log_path.name}")
    print(f"curated (survivor) tags: {sorted(curated_tags)}")
    print(f"raw-only tags: {sorted(raw_only_tags)}  | broken: {sorted(broken)}  | "
          f"valid-raw-only: {sorted(valid_raw_only)}")
    print()

    seeds = d["config"]["seeds"]
    tot_off_raw = tot_on = tot_genuine = 0
    for i, seed in enumerate(seeds):
        on = {p["task_id"]: p for p in on_runs[i]}
        off = {p["task_id"]: p for p in off_runs[i]}
        common = sorted(set(on) & set(off))
        off_wins = [t for t in common if off[t]["correct"] and not on[t]["correct"]]
        on_wins = [t for t in common if on[t]["correct"] and not off[t]["correct"]]

        genuine = 0
        for t in off_wins:
            on_rel = {id2stem.get(s, "?") for s in on[t].get("relevant_retrieved", [])}
            off_rel = {id2stem.get(s, "?") for s in off[t].get("relevant_retrieved", [])}
            if (off_rel - on_rel) & valid_raw_only:
                genuine += 1
        phantom = len(off_wins) - genuine
        print(f"seed {seed}: OFF-win {len(off_wins)} (genuine {genuine} / phantom {phantom})  "
              f"ON-win {len(on_wins)}  | raw gap OFF+{len(off_wins)-len(on_wins)}  "
              f"phantom-corrected {'ON+' if len(on_wins)>genuine else 'OFF+'}{abs(genuine-len(on_wins))}")
        tot_off_raw += len(off_wins); tot_on += len(on_wins); tot_genuine += genuine

    print()
    print(f"TOTAL over {len(seeds)} seeds: OFF-win {tot_off_raw} (genuine {tot_genuine} / "
          f"phantom {tot_off_raw-tot_genuine}), ON-win {tot_on}")
    print(f"  raw gap:              OFF+{tot_off_raw-tot_on}")
    print(f"  phantom-corrected:    {'ON+' if tot_on>tot_genuine else 'OFF+'}{abs(tot_genuine-tot_on)}")
    print()
    print("Interpretation: if the phantom-corrected gap collapses (or flips to ON), OFF's raw")
    print("success lead is mostly born-broken-skill phantom context = LLM noise, and curation")
    print("did NOT cost real skills — an E3 (health/lifecycle) win, not a retrieval regression.")


if __name__ == "__main__":
    main()
