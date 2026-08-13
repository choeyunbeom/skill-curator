"""
Main orchestrator (E5): accumulate -> curate -> evaluate.

Runs the full pipeline with pinned model/seeds/config for reproducibility (proposal).
Curation = dedup (E2) -> health (E3) -> lifecycle (E3); removed skills go to the regret
store (E4). Evaluation runs maintenance ON (curated library) vs OFF (raw append-only
library) on DABench with >=3 seeds (E5), then measures deletion regret by replaying the
task stream against the curated library.

Must run under the GA venv so the evaluator can reuse GA's LLM session layer:
    GenericAgent/.venv/bin/python harness/run_experiment.py --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "modules"))

from skill_model import Skill  # noqa: E402


def _resolve_dabench_dir(cfg: dict, base: Path) -> Path:
    """Locate the InfiAgent-DABench clone.

    Precedence: $DABENCH_DIR > configs/experiment.yaml. A relative config value is
    resolved against the harness directory, so the checkout is not tied to one machine.
    """
    raw = os.environ.get("DABENCH_DIR") or cfg["paths"]["dabench_dir"]
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _load_config(path: Path) -> dict:
    """Minimal YAML loader (stdlib only — GA venv has no pyyaml and we don't pollute it).
    Handles the flat/one-level-nested scalars + [list] the config uses."""
    try:
        import yaml  # use pyyaml if available
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ModuleNotFoundError:
        pass

    def _scalar(v: str):
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            inner = v[1:-1].strip()
            return [_scalar(x) for x in inner.split(",")] if inner else []
        if v.lower() in ("true", "false"):
            return v.lower() == "true"
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            return v.strip('"').strip("'")

    root: dict = {}
    stack = [(-1, root)]  # (indent, container)
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip())
            key, _, val = line.strip().partition(":")
            while stack and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if val.strip() == "":
                child: dict = {}
                parent[key.strip()] = child
                stack.append((indent, child))
            else:
                parent[key.strip()] = _scalar(val)
    return root


def accumulate(raw_dir: Path) -> list[Skill]:
    """Load the raw/ scripts GA emitted and we harvested into Skill objects."""
    skills = []
    for py in sorted(raw_dir.glob("*.py")):
        skills.append(Skill.from_script(py))
    return skills


def _stage_working_copy(raw_dir: Path, work_dir: Path) -> list[Skill]:
    """Copy raw/ into a fresh working dir and load Skills over the copy, so curation
    (which MOVES archived files) never mutates the immutable raw corpus. Keeps runs
    reproducible: raw/ is the uncurated baseline and stays intact."""
    import shutil
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Clear last run's archive so this run starts from a clean, reproducible state.
    archived = work_dir.parent / "archived"
    if archived.exists():
        for f in archived.glob("*.py"):
            f.unlink()
    for py in sorted(raw_dir.glob("*.py")):
        shutil.copy2(py, work_dir / py.name)
    return [Skill.from_script(py) for py in sorted(work_dir.glob("*.py"))]


def curate(skills, sandbox, regret_store, cfg, archived_dir: Path, dabench_dir: Path,
           base_dir: Path, do_dedup: bool = True, do_health: bool = True,
           sync_dirs: bool = True):
    """dedup -> health -> lifecycle. Removed skills are registered in regret_store.
    Returns the curated (surviving) skill list.

    Ablation flags (§6): `do_dedup` toggles E2 (behavioural merge), `do_health` toggles E3
    (health + lifecycle deprecation). full = both True. Set `sync_dirs=False` for ablation
    passes so they compute the surviving set IN MEMORY without moving files on disk (only the
    real full run should mutate curated/ and archived/).

    Health (E3) runs each survivor on the ORIGINAL-schema CSV of the domain it consumes
    (task_stream.build_curation_probes) — the data the E5 benchmark ACTUALLY evaluates on —
    NOT on the drift CSV (reversed 2026-07-15) and NOT on the aliased dedup probes (blind to
    schema). Judging health on the eval-world data is what keeps curation aligned with the
    benchmark: a skill authored for the drift schema (t9 -> KeyError on original) is removed,
    while an original-healthy skill (t3/t5) survives. Staleness under drift is reported
    separately (task_stream.build_staleness_diagnosis, §5), not fed into this decision. Dedup
    (E2) keeps using the canonical probes. See task_stream.py + WORKLOG 2026-07-15."""
    from dedup_engine import deduplicate
    from health_monitor import evaluate_health
    from dedup_engine import build_canonical_probes
    from task_stream import build_curation_probes
    from lifecycle_manager import (
        LifecycleConfig, UsageStats, apply_transitions,
    )
    from regret_tracker import register_removed

    # --- E2: dedup (ablatable) ---
    if do_dedup:
        survivors, merge_candidates = deduplicate(skills, sandbox)
        for cand in merge_candidates:
            for removed in cand.remove:
                register_removed(removed, reason="merged_duplicate", store=regret_store)
    else:
        survivors, merge_candidates = list(skills), []

    # --- E3: health on the survivors, over the ORIGINAL-schema eval-world data (ablatable) ---
    # A skill with no detectable domain (e.g. a schema-agnostic or doc-only stub) has no
    # eval-world CSV; fall back to the canonical probes so it is still exercised.
    canonical = build_canonical_probes()
    health_map = {}
    if do_health:
        for s in survivors:
            probes = build_curation_probes(s, base_dir, dabench_dir) or canonical
            health_map[s.skill_id] = evaluate_health(s, probes, sandbox)

    # --- E3: lifecycle transitions ---
    lc = cfg.get("lifecycle", {})
    lccfg = LifecycleConfig(
        stale_unused_days=lc.get("stale_unused_days", 14.0),
        deprecate_failure_rate=lc.get("deprecate_failure_rate", 0.5),
        archive_deprecated_days=lc.get("archive_deprecated_days", 7.0),
    )
    # Usage: the freshly-collected corpus was just exercised by the task stream, so it is
    # NOT stale-by-disuse (days_since_use=0). This makes ACTIVE->STALE fire ONLY via a drift
    # staleness exception (organic health), not via a fabricated idle period — so the
    # stale/active split is driven by real post-drift breakage (t3/t5/t6), nothing else.
    # has_replacement=True (a survivor always exists for the behaviour). We do NOT fake a
    # long idle period: DEPRECATED->ARCHIVED is gated on days_since_use > grace, which is
    # honestly 0 here, so a drift-broken skill settles at DEPRECATED this pass and would
    # archive only after a real grace period across replays. (Faking disuse to force an
    # immediate archive would be exactly the synthetic degradation the design forbids.)
    usage_map = {
        s.skill_id: UsageStats(last_used_at=time.time(), use_count=1,
                               days_since_use=0.0, has_replacement=True)
        for s in survivors
    }
    if do_health:
        report = apply_transitions(survivors, health_map, usage_map, lccfg, archived_dir)
        for removed in report.removed:
            register_removed(removed, reason="deprecated_or_archived", store=regret_store)
        curated = [s for s in survivors if s not in report.removed]
    else:
        from lifecycle_manager import TransitionReport
        report = TransitionReport()
        curated = list(survivors)

    # Sync the curated/ directory with the in-memory survivor list. Any file not backed by a
    # surviving skill (merge-removed duplicates, and drift-deprecated skills whose state
    # machine stopped at DEPRECATED without a MOVE) must leave curated/ — but "archived !=
    # deleted": we MOVE it into archived/ (recoverable) rather than unlink it. Idempotent if
    # the file is already archived.
    if sync_dirs:
        import shutil
        kept_paths = {s.script_path.resolve() for s in curated}
        curated_dir = archived_dir.parent / "curated"
        archived_dir.mkdir(parents=True, exist_ok=True)
        if curated_dir.exists():
            for f in curated_dir.glob("*.py"):
                if f.resolve() not in kept_paths:
                    dst = archived_dir / f.name
                    if dst.resolve() != f.resolve():
                        shutil.move(str(f), str(dst))

    return curated, {"merge_candidates": merge_candidates, "transition": report,
                     "health_map": health_map}


def print_curation_report(raw_skills, curated, regret_store, curate_info):
    """Human-readable curation decision report (no LLM, no evaluation).

    Used by --curate-only to make the curation stage inspectable on its own: which pairs were
    behaviourally equivalent and on what evidence, each survivor's execution health on the
    eval-world schema, and the lifecycle transitions that followed. Printing only — it reads
    the same structures curate() returns and changes no decision."""
    def _tag(skill):
        return skill.script_path.stem

    merge_candidates = curate_info.get("merge_candidates", [])
    health_map = curate_info.get("health_map", {})
    report = curate_info.get("transition")

    print("\n" + "=" * 72)
    print(f"RAW LIBRARY (maintenance OFF baseline) — {len(raw_skills)} skills")
    print("=" * 72)
    for s in raw_skills:
        print(f"  {_tag(s)}")

    print("\n" + "=" * 72)
    print("E2 — BEHAVIOURAL-EQUIVALENCE DEDUP (executed, not text-compared)")
    print("=" * 72)
    if not merge_candidates:
        print("  no behavioural duplicates found")
    for cand in merge_candidates:
        for removed in cand.remove:
            print(f"  MERGE  {_tag(removed)}\n      -> {_tag(cand.keep)}  (kept)")
        ev = cand.evidence or {}
        if ev:
            print(f"      evidence: {ev}")

    print("\n" + "=" * 72)
    print("E3 — EXECUTION HEALTH on the EVAL-WORLD schema (original-schema CSVs)")
    print("=" * 72)
    for skill_id, rec in health_map.items():
        skill = next((s for s in raw_skills if s.skill_id == skill_id), None)
        name = _tag(skill) if skill else skill_id
        verdict = "UNRUNNABLE" if rec.failure_rate >= 0.5 else "ok"
        print(f"  {name}\n      failure_rate={rec.failure_rate:.2f} "
              f"({rec.failures}/{rec.runs})  -> {verdict}")
        for exc in rec.staleness_exceptions:
            print(f"      staleness (diagnosis only, does not remove): {exc}")

    if report is not None and getattr(report, "changed", None):
        print("\n" + "=" * 72)
        print("E3 — LIFECYCLE TRANSITIONS")
        print("=" * 72)
        for skill_id, (frm, to) in report.changed.items():
            skill = next((s for s in raw_skills if s.skill_id == skill_id), None)
            print(f"  {_tag(skill) if skill else skill_id}: {frm} -> {to}")

    print("\n" + "=" * 72)
    print("E4 — REMOVALS REGISTERED FOR DELETION-REGRET REPLAY")
    print("=" * 72)
    for skill, reason in regret_store:
        print(f"  {_tag(skill)}   reason={reason}")

    print("\n" + "=" * 72)
    print(f"RESULT: {len(raw_skills)} -> {len(curated)} "
          f"(-{100 * (len(raw_skills) - len(curated)) // len(raw_skills)}%)   "
          f"{len(regret_store)} removed, archived (recoverable), not deleted")
    print("=" * 72)
    for s in curated:
        print(f"  SURVIVOR  {_tag(s)}")
    print("\nDeletion regret for these removals is measured in the full run "
          "(--seeds ...), by replaying the task stream against the curated library.\n")


def _make_regret_solver(dabench_dir: Path, sandbox):
    """Behavioural oracle for E4: solves(skill, dabench_task) by running the skill in the
    sandbox on the task's CSV and checking the DABench closed-form answer. This is the real
    oracle that replaces the injected stub used in the E4 unit tests."""
    from evaluator import _score  # closed-form scorer

    tables = Path(dabench_dir) / "data" / "da-dev-tables"

    class _CsvProbe:
        def __init__(self, csv_path: Path):
            self.csv_path = csv_path

    def solves(skill, task) -> bool:
        csv = tables / task.file_name
        if not csv.exists():
            return False
        try:
            out = sandbox.run(skill, _CsvProbe(csv), mode="full")
        except Exception:
            return False
        # The skill's raw output rarely carries the @answer token; treat the skill as
        # solving the task iff its numeric output contains the labelled value(s).
        for expected in task.labels.values():
            try:
                if f"{float(expected):.2f}" in out or str(expected) in out:
                    return True
            except ValueError:
                if str(expected) in out:
                    return True
        return False

    return solves


def evaluate(curated, raw, seeds, cfg, dabench_dir, regret_store, sandbox,
             k=5, limit=None):
    """maintenance ON (curated) vs OFF (raw), >=3 seeds each, on DABench + regret replay."""
    from evaluator import run_benchmark, load_dabench_tasks
    from regret_tracker import replay_task_stream

    results = {"on": [], "off": []}
    for seed in seeds:
        results["on"].append(run_benchmark(curated, maintenance=True, seed=seed,
                                            dabench_dir=dabench_dir, k=k, limit=limit))
        results["off"].append(run_benchmark(raw, maintenance=False, seed=seed,
                                             dabench_dir=dabench_dir, k=k, limit=limit))

    # --- E4: deletion regret — replay the (DABench) task stream against the curated lib ---
    tasks = load_dabench_tasks(dabench_dir, limit=limit)
    solver = _make_regret_solver(dabench_dir, sandbox)
    regret = replay_task_stream(regret_store, curated, tasks, solves=solver)
    return results, regret


def _summarise(results, regret):
    def agg(runs):
        n = len(runs) or 1
        succ = [r.metrics.task_success_rate for r in runs]
        return {
            "task_success_rate_mean": sum(succ) / n,
            "task_success_rate_runs": succ,
            "retrieval_hit_at_k": sum(r.metrics.retrieval_hit_at_k for r in runs) / n,
            "retrieval_hit_outcome": sum(r.metrics.retrieval_hit_outcome for r in runs) / n,
            "retrieval_precision_at_k": sum(r.metrics.retrieval_precision_at_k for r in runs) / n,
            "retrieval_precision_outcome": sum(r.metrics.retrieval_precision_outcome for r in runs) / n,
            "tokens_per_task": sum(r.metrics.tokens_per_task for r in runs) / n,
            "latency_per_task": sum(r.metrics.latency_per_task for r in runs) / n,
            "library_size": runs[0].metrics.library_size if runs else 0,
        }
    return {
        "maintenance_on": agg(results["on"]),
        "maintenance_off": agg(results["off"]),
        "deletion_regret_rate": regret.regret_rate,
        "deletion_regret_events": regret.regret_events,
        "total_removed": regret.total_removed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="fast run: ~10 tasks, 1 seed, to verify the pipeline end-to-end")
    ap.add_argument("--limit", type=int, default=None, help="cap number of DABench tasks")
    ap.add_argument("--seeds", type=str, default=None, help="comma-separated seeds override")
    ap.add_argument("--curate-only", action="store_true",
                    help="run accumulate + curate and print the decision report, then stop "
                         "(deterministic, no LLM calls, no evaluation)")
    args = ap.parse_args()

    base = Path(__file__).parent
    cfg = _load_config(base / "configs" / "experiment.yaml")

    raw_dir = base / "skill_library" / "raw"
    curated_dir = base / "skill_library" / "curated"
    archived_dir = base / "skill_library" / "archived"
    logs_dir = base / "logs"
    logs_dir.mkdir(exist_ok=True)

    dabench_dir = _resolve_dabench_dir(cfg, base)
    k = cfg.get("retrieval_k", 5)
    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else ([0] if args.smoke else cfg.get("seeds", [0, 1, 2])))
    limit = args.limit if args.limit is not None else (10 if args.smoke else None)

    from sandbox import Sandbox
    sandbox = Sandbox(float_decimals=cfg.get("dedup", {}).get("float_round_decimals", 6))

    print(f"[run] seeds={seeds} limit={limit} k={k} model={cfg['llm']['model']}")

    # accumulate — raw/ stays immutable (the uncurated OFF baseline).
    raw_skills = accumulate(raw_dir)
    print(f"[accumulate] {len(raw_skills)} raw skills")

    # curate over a fresh working copy so archiving never mutates raw/ (reproducibility).
    work_skills = _stage_working_copy(raw_dir, curated_dir)
    regret_store: list = []
    curated, curate_info = curate(work_skills, sandbox, regret_store, cfg, archived_dir,
                                  dabench_dir=dabench_dir, base_dir=base)
    print(f"[curate] {len(raw_skills)} -> {len(curated)} curated "
          f"({len(regret_store)} removed: "
          f"{[s.script_path.stem for s, _ in regret_store]})")

    if args.curate_only:
        print_curation_report(raw_skills, curated, regret_store, curate_info)
        return

    # evaluate ON vs OFF + regret
    results, regret = evaluate(curated, raw_skills, seeds, cfg, dabench_dir,
                               regret_store, sandbox, k=k, limit=limit)

    summary = _summarise(results, regret)
    print("[eval] summary:")
    print(json.dumps(summary, indent=2))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = logs_dir / f"e5_run_{stamp}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "config": {"seeds": seeds, "limit": limit, "k": k, "model": cfg["llm"]["model"]},
            "summary": summary,
            "per_task_on": [r.per_task for r in results["on"]],
            "per_task_off": [r.per_task for r in results["off"]],
        }, f, indent=2)
    print(f"[run] wrote {out}")


if __name__ == "__main__":
    main()
