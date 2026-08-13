"""
Quantify residual LLM non-determinism at temperature=0 (E5 reproducibility limit).

The proposal/CLAUDE.md rule 4 asks for "same seed => same output". Gemini's OpenAI-compatible
endpoint ignores `seed` and we only pin `temperature=0`, so determinism is APPROXIMATE for the
LLM step. This script measures how approximate: it compares seed 0 (ON condition) across two
identical temp=0 runs and reports how many DABench tasks flip correctness, and whether the
flips concentrate in particular task types (level / concept) — which would point to numeric
tie-breaking rather than pure sampling noise.

To save 257 LLM calls, pass --run-a <e5_run_*.json> to reuse the 3-seed batch's seed-0/ON
per-task results as "run A"; only "run B" is executed here. Without the flag, both runs are
executed. One seed is enough (reviewer guidance): we want a representative flip rate to compare
against the 3-seed CI sd, not a second full CI.

Run under the GA venv:
    GenericAgent/.venv/bin/python harness/analyze_flips.py --run-a logs/e5_run_<stamp>.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS / "modules"))

from evaluator import load_dabench_tasks, run_benchmark  # noqa: E402
from run_experiment import _stage_working_copy, curate, _load_config  # noqa: E402
from sandbox import Sandbox  # noqa: E402

DABENCH = HARNESS.parent / "InfiAgent" / "examples" / "DA-Agent"


def _correct_by_task(result) -> dict[int, bool]:
    return {p["task_id"]: p["correct"] for p in result.per_task}


def _correct_from_batch_json(path: Path) -> dict[int, bool]:
    """Load seed-0 ON per-task correctness from a 3-seed batch's e5_run_*.json (run A)."""
    d = json.loads(Path(path).read_text())
    seed0_on = d["per_task_on"][0]   # per_task_on is a list of runs; index 0 = first seed
    return {p["task_id"]: p["correct"] for p in seed0_on}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", type=str, default=None,
                    help="reuse this e5_run_*.json's seed-0/ON results as run A (saves 257 calls)")
    args = ap.parse_args()

    cfg = _load_config(HARNESS / "configs" / "experiment.yaml")
    sandbox = Sandbox(float_decimals=cfg.get("dedup", {}).get("float_round_decimals", 6))

    # Build the same curated library the experiment uses (ON condition).
    work = _stage_working_copy(HARNESS / "skill_library" / "raw",
                               HARNESS / "skill_library" / "curated")
    regret_store: list = []
    curated, _ = curate(work, sandbox, regret_store, cfg,
                        HARNESS / "skill_library" / "archived")

    # Run A: reuse the batch's seed-0/ON results if given, else execute it.
    if args.run_a:
        print(f"[flips] run A = {args.run_a} (reused from batch)")
        ca = _correct_from_batch_json(Path(args.run_a))
    else:
        print("[flips] run A ...")
        ca = _correct_by_task(
            run_benchmark(curated, maintenance=True, seed=0, dabench_dir=DABENCH, k=cfg["retrieval_k"]))
    print("[flips] run B ...")
    b = run_benchmark(curated, maintenance=True, seed=0, dabench_dir=DABENCH, k=cfg["retrieval_k"])
    cb = _correct_by_task(b)
    qmeta = {json.loads(l)["id"]: json.loads(l)
             for l in open(DABENCH / "data" / "da-dev-questions.jsonl")}

    common = sorted(set(ca) & set(cb))
    flips = [tid for tid in common if ca[tid] != cb[tid]]
    n = len(common)

    print(f"\n=== residual non-determinism at temp=0 (seed 0, ON, {n} tasks) ===")
    print(f"run A correct: {sum(ca.values())}/{n}   run B correct: {sum(cb.values())}/{n}")
    print(f"flips (A!=B): {len(flips)}  = {len(flips)/n:.1%} of tasks")
    print(f"  (for reference, temp=1 seed-0 across two runs flipped 50/257 = 19.5%)")

    # Direction + type concentration.
    by_level = Counter(qmeta[t].get("level") for t in flips)
    by_concept = Counter(c for t in flips for c in qmeta[t].get("concepts", []))
    level_all = Counter(qmeta[t].get("level") for t in common)
    print("\nflip rate by level (flipped / total):")
    for lvl in ("easy", "medium", "hard"):
        f, tot = by_level.get(lvl, 0), level_all.get(lvl, 0)
        print(f"  {lvl:6}: {f}/{tot} = {f/tot:.1%}" if tot else f"  {lvl}: n/a")
    print("\nflips by concept (top):")
    for concept, cnt in by_concept.most_common(6):
        print(f"  {cnt:3}  {concept}")

    print("\nflipped task ids:", flips)
    out = HARNESS / "logs" / "flip_analysis_seed0_temp0.json"
    with open(out, "w") as f:
        json.dump({
            "n_tasks": n, "flips": flips, "flip_rate": len(flips) / n,
            "run_a_correct": sum(ca.values()), "run_b_correct": sum(cb.values()),
            "by_level": dict(by_level), "level_totals": dict(level_all),
            "by_concept": dict(by_concept),
        }, f, indent=2)
    print(f"\n[flips] wrote {out}")


if __name__ == "__main__":
    main()
