"""
Ablation (§6): isolate the contribution of dedup (E2) vs health/lifecycle (E3).

Four library conditions, all evaluated ON (maintenance=True) on DABench:
    none        = raw 8 skills (== OFF baseline; == the full-run OFF condition)
    dedup_only  = E2 merge only               (t6 removed -> 7)
    health_only = E3 health+lifecycle only    (t2/t7/t8/t9 removed -> 4)
    full        = E2 + E3                      (5 removed -> 3)

none and full are IDENTICAL to a prior full run's OFF and ON libraries, so this script only
needs to newly evaluate dedup_only and health_only; pass --reuse <e5_run>.json to pull the
none/full success from there instead of re-evaluating them.

Run under the GA venv:
    GenericAgent/.venv/bin/python harness/run_ablation.py --seeds 0 [--limit N] [--reuse LOG]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "modules"))

import run_experiment as R  # noqa: E402
from sandbox import Sandbox  # noqa: E402


def _lib(cfg, dab, base, do_dedup, do_health):
    """Build a library under the given ablation flags (in-memory, no dir mutation)."""
    sb = Sandbox(float_decimals=cfg.get("dedup", {}).get("float_round_decimals", 6))
    work = R._stage_working_copy(base / "skill_library" / "raw", base / "skill_library" / "curated")
    store: list = []
    curated, _ = R.curate(work, sb, store, cfg, base / "skill_library" / "archived",
                          dabench_dir=dab, base_dir=base,
                          do_dedup=do_dedup, do_health=do_health, sync_dirs=False)
    return curated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reuse", default=None, help="e5_run json to reuse none/full success from")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    base = Path(__file__).parent
    cfg = R._load_config(base / "configs" / "experiment.yaml")
    dab = R._resolve_dabench_dir(cfg, base)
    k = cfg.get("retrieval_k", 5)

    from evaluator import run_benchmark

    conditions = {
        "dedup_only": (True, False),
        "health_only": (False, True),
    }
    results = {}
    for name, (dd, dh) in conditions.items():
        lib = _lib(cfg, dab, base, dd, dh)
        tags = sorted(s.script_path.stem.split("_")[1] for s in lib)
        print(f"[ablation] {name}: |{len(lib)}| {tags}", flush=True)
        runs = []
        for seed in seeds:
            r = run_benchmark(lib, maintenance=True, seed=seed, dabench_dir=dab, k=k, limit=args.limit)
            runs.append(r.metrics.task_success_rate)
            print(f"    seed {seed}: success={r.metrics.task_success_rate:.3f} "
                  f"hit@k={r.metrics.retrieval_hit_at_k:.3f} tok/task={r.metrics.tokens_per_task:.0f}",
                  flush=True)
        results[name] = {"size": len(lib), "tags": tags, "success_runs": runs,
                         "success_mean": sum(runs) / len(runs)}

    # reuse none/full from a prior full run if given
    if args.reuse:
        d = json.loads(Path(args.reuse).read_text())
        s = d["summary"]
        results["none_reused"] = {"size": s["maintenance_off"]["library_size"],
                                  "success_mean": s["maintenance_off"]["task_success_rate_mean"],
                                  "success_runs": s["maintenance_off"]["task_success_rate_runs"]}
        results["full_reused"] = {"size": s["maintenance_on"]["library_size"],
                                  "success_mean": s["maintenance_on"]["task_success_rate_mean"],
                                  "success_runs": s["maintenance_on"]["task_success_rate_runs"]}

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = base / "logs" / f"ablation_{stamp}.json"
    out.write_text(json.dumps({"config": {"seeds": seeds, "limit": args.limit, "k": k},
                               "results": results}, indent=2))
    print(f"\n[ablation] wrote {out}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
