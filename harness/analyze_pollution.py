"""
Prompt-pollution decomposition of the ON-vs-OFF success gap on the DRIFT corpus (E5, C framing).

Successor to `analyze_phantom.py` (which was written for the pre-drift 6-skill corpus and used
a 2-way genuine/phantom split). The drift corpus removes a HETEROGENEOUS set — born-broken
skills, a merged duplicate, AND drift-deprecated skills — so an honest read needs THREE
categories for every task where OFF is correct and ON is wrong (an "OFF-win"), classified by
what OFF retrieved that ON did NOT:

  1. phantom            — OFF's extra relevant skill(s) are BORN-BROKEN (can't execute anywhere,
                          e.g. t2/t7/t8 SyntaxError/doc-only). Pure prompt pollution: the skill
                          could not have solved the task, so OFF's win is LLM non-determinism,
                          not a skill advantage. Curation removing it is free.
  2. redundant-removal  — OFF's extra skill is a MERGED DUPLICATE (e.g. t6) whose behaviour is
                          preserved by a surviving twin in ON. Not a real loss.
  3. drift-deprec. SUSPECT — OFF's extra relevant skill is a DRIFT-DEPRECATED skill (t3/t4/t5).
                          Flagged as a *suspect* potential cost, NOT a confirmed one: lexical
                          retrieval of a removed skill is NOT proof it caused the win (the same
                          retrieval≠contribution gap as phantom). e.g. t5 (products z-score) can
                          be lexically retrieved on an unrelated stock-normality task while the
                          real reason OFF won is ON hitting a ModuleNotFoundError. The DEFINITIVE
                          real-cost verdict is E4 deletion-regret (it RUNS the removed skill and
                          checks it solves where no survivor does). This view only surfaces
                          suspects to reconcile against E4's regret_rate (target ~0%); a suspect
                          with regret 0 is a retrieval coincidence, not a lost capability.

The removal reason for each skill is recomputed deterministically via run_experiment.curate
(seed-free), not hard-coded, so this stays correct if the corpus changes.

Run under the GA venv:
    GenericAgent/.venv/bin/python harness/analyze_pollution.py logs/e5_run_<stamp>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS / "modules"))

from run_experiment import _load_config, _stage_working_copy, curate  # noqa: E402
from sandbox import Sandbox  # noqa: E402


def _removal_reasons() -> dict[str, str]:
    """tag -> removal category, recomputed from a real curation pass (deterministic).
    Categories: 'born_broken', 'merged_duplicate', 'drift_deprecated'. Survivors are absent."""
    cfg = _load_config(HARNESS / "configs" / "experiment.yaml")
    dabench = Path(cfg["paths"]["dabench_dir"])
    sandbox = Sandbox(float_decimals=cfg.get("dedup", {}).get("float_round_decimals", 6))

    curated_dir = HARNESS / "skill_library" / "curated"
    archived_dir = HARNESS / "skill_library" / "archived"
    work = _stage_working_copy(HARNESS / "skill_library" / "raw", curated_dir)
    store: list = []
    _, info = curate(work, sandbox, store, cfg, archived_dir,
                     dabench_dir=dabench, base_dir=HARNESS)

    def tag(skill) -> str:
        return skill.script_path.stem.split("_")[1]

    # health_map tells us WHY each removed skill went: a staleness exception => drift;
    # otherwise a born-broken execution failure. Merge is recorded via the regret reason.
    health = info["health_map"]
    reasons: dict[str, str] = {}
    for skill, reason in store:
        t = tag(skill)
        if reason == "merged_duplicate":
            reasons[t] = "merged_duplicate"
        else:  # deprecated_or_archived: split drift vs born-broken by the health record
            rec = health.get(skill.skill_id)
            reasons[t] = ("drift_deprecated" if rec and rec.staleness_exceptions
                          else "born_broken")
    return reasons


def main():
    log_path = (Path(sys.argv[1]) if len(sys.argv) > 1
                else sorted((HARNESS / "logs").glob("e5_run_*.json"))[-1])
    d = json.loads(log_path.read_text())

    from run_experiment import accumulate
    raw = accumulate(HARNESS / "skill_library" / "raw")
    id2stem = {s.skill_id: s.script_path.stem.split("_")[1] for s in raw}

    reasons = _removal_reasons()
    born_broken = {t for t, r in reasons.items() if r == "born_broken"}
    merged = {t for t, r in reasons.items() if r == "merged_duplicate"}
    drift_dep = {t for t, r in reasons.items() if r == "drift_deprecated"}

    print(f"log: {log_path.name}")
    print(f"removed skills by reason:")
    print(f"  born_broken     : {sorted(born_broken)}")
    print(f"  merged_duplicate: {sorted(merged)}")
    print(f"  drift_deprecated: {sorted(drift_dep)}")
    print()

    on_runs, off_runs = d["per_task_on"], d["per_task_off"]
    seeds = d["config"]["seeds"]

    tot = {"off_win": 0, "on_win": 0, "phantom": 0, "redundant": 0, "drift_cost": 0}
    for i, seed in enumerate(seeds):
        on = {p["task_id"]: p for p in on_runs[i]}
        off = {p["task_id"]: p for p in off_runs[i]}
        common = sorted(set(on) & set(off))
        off_wins = [t for t in common if off[t]["correct"] and not on[t]["correct"]]
        on_wins = [t for t in common if on[t]["correct"] and not off[t]["correct"]]

        c = {"phantom": 0, "redundant": 0, "drift_cost": 0}
        for t in off_wins:
            on_rel = {id2stem.get(s, "?") for s in on[t].get("relevant_retrieved", [])}
            off_rel = {id2stem.get(s, "?") for s in off[t].get("relevant_retrieved", [])}
            extra = off_rel - on_rel  # what OFF had that ON lacked
            if extra & drift_dep:
                c["drift_cost"] += 1          # SUSPECT only — confirm/deny via E4 regret
            elif extra & merged:
                c["redundant"] += 1           # covered by surviving twin
            else:
                c["phantom"] += 1             # born-broken / shared -> pollution/noise
        print(f"seed {seed}: OFF-win {len(off_wins)} "
              f"(phantom {c['phantom']} / redundant {c['redundant']} / drift-SUSPECT {c['drift_cost']})  "
              f"ON-win {len(on_wins)}  | raw gap {'ON+' if len(on_wins)>=len(off_wins) else 'OFF+'}"
              f"{abs(len(on_wins)-len(off_wins))}")
        tot["off_win"] += len(off_wins); tot["on_win"] += len(on_wins)
        for k in c:
            tot[k] += c[k]

    print()
    regret = d["summary"].get("deletion_regret_rate")
    print(f"TOTAL over {len(seeds)} seeds:")
    print(f"  OFF-win {tot['off_win']} = phantom {tot['phantom']} + redundant {tot['redundant']} "
          f"+ drift-SUSPECT {tot['drift_cost']}")
    print(f"  ON-win  {tot['on_win']}")
    print(f"  raw gap:            {'ON+' if tot['on_win']>=tot['off_win'] else 'OFF+'}"
          f"{abs(tot['on_win']-tot['off_win'])}")
    # Pollution-corrected: phantom + redundant OFF-wins are NOT real skill advantages. The
    # drift-SUSPECT wins are only real if E4 deletion-regret confirms a removed skill was
    # REQUIRED; regret 0 => they are retrieval coincidences, so the real OFF advantage is 0.
    real_off = 0 if (regret == 0.0) else tot["drift_cost"]
    print(f"  E4 deletion-regret: {regret}  (definitive real-cost verdict)")
    print(f"  pollution-corrected: {'ON+' if tot['on_win']>=real_off else 'OFF+'}"
          f"{abs(tot['on_win']-real_off)}  "
          f"({'regret 0 => drift-suspects are coincidences, real OFF advantage 0' if regret==0.0 else 'regret>0 => confirm suspects individually'})")
    print()
    print("Interpretation (C framing): phantom + redundant OFF-wins are prompt pollution / covered")
    print("redundancy, NOT lost capability — removing them is safe. drift-SUSPECT wins are flagged")
    print("but NOT assumed real: retrieval != contribution. E4 deletion-regret is the definitive")
    print("test (it runs the removed skill); regret 0 means even the suspects were coincidences.")


if __name__ == "__main__":
    main()
