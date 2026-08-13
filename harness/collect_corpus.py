#!/usr/bin/env python3
"""
Corpus collection driver (E1).

Runs GenericAgent headlessly via its `--task DIR --input "<prompt>"` file-IO interface
(verified 2026-06-21: GA writes the prompt to temp/DIR/input.txt, processes it, and writes
temp/DIR/output*.txt, then saves any generated skill as a .py under temp/). No REPL input.

Design notes (from the probe + Test A findings, 2026-06-21):
  - GA's skill reuse is NAME-BASED: before a task it looks for a skill by filename in temp/
    and ../memory/. If found it reuses and generates nothing -> no duplicates accumulate.
    To force fresh generation we CLEAR temp/*.py before each task (memory/ already has no
    csv skill). Every task then generates a new skill.
  - Each task gets its OWN --task dir.
  - After each task we harvest every .py GA produced into skill_library/raw/ with a
    timestamp + task tag, so duplicates accumulate for the dedup experiment (E2).
  - The overlapping task set lives in thesis_handoff/corpus_collection_prompts.md; it is
    encoded here so the run is reproducible and scripted.

GA is used as-is (never modified). This driver lives in the harness and only talks to GA
through its public --task interface.

Usage:
    GenericAgent/.venv/bin/python harness/collect_corpus.py            # run all tasks
    GenericAgent/.venv/bin/python harness/collect_corpus.py --task 1   # run one task by id
    GenericAgent/.venv/bin/python harness/collect_corpus.py --dry-run  # print plan only
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---- paths -----------------------------------------------------------------
HARNESS = Path(__file__).resolve().parent
THESIS = HARNESS.parent
GA_DIR = THESIS / "GenericAgent"
GA_PY = GA_DIR / ".venv" / "bin" / "python"
GA_TEMP = GA_DIR / "temp"
GA_MEMORY = GA_DIR / "memory"          # GA's L3 skill store; it may save skills here too
RAW = HARNESS / "skill_library" / "raw"

# Skills GA already had before we started (seed skills / prior runs). We snapshot these so
# harvesting only picks up what the CURRENT task produced, and never touches seed skills.
_SKILL_DIRS = [GA_TEMP, GA_MEMORY]

DATA = THESIS / "data"                                   # uploaded products-*.csv
DABENCH_TABLES = THESIS / "InfiAgent" / "examples" / "DA-Agent" / "data" / "da-dev-tables"
DRIFT_DATA = HARNESS / "skill_library" / "drift_data"    # E1 schema-drifted CSVs (headers renamed)

# ---- task set (overlapping behaviours; see corpus_collection_prompts.md) ----
# round A = group-by mean (1,4,7); round B = missing/outlier (2,5); round C = corr (3,6).
# Each prompt ends with an explicit "save as a reusable skill" so GA emits a .py.
TASKS = [
    # id, round, csv path, prompt
    (1, "A_groupmean", DATA / "products-100.csv",
     "Analyze {csv}: compute the mean Price per Category and report the top 3 most "
     "expensive categories. Then save the analysis as a reusable skill."),
    (2, "B_missing", DABENCH_TABLES / "insurance.csv",
     "Load {csv} and count the missing values in each column. Also report the proportion "
     "of rows that contain at least one missing value. Save this as a reusable skill."),
    (3, "C_corr", DABENCH_TABLES / "insurance.csv",
     "In {csv}, compute the correlation coefficient between age and charges and explain "
     "whether there is a linear relationship. Save the analysis as a reusable skill."),
    (4, "A_groupmean", DATA / "products-100.csv",
     "In {csv}, compute the mean Stock per Brand and show the top 5 brands. "
     "Save this aggregation as a reusable skill."),
    (5, "B_outlier", DATA / "products-100.csv",
     "In {csv}, find the outliers in the Price column using the Z-score method "
     "(threshold 3 standard deviations). Report the number of outliers and save the "
     "analysis as a reusable skill."),
    (6, "C_corr", DATA / "products-100.csv",
     "In {csv}, analyze the relationship between Price and Stock. Report the correlation "
     "coefficient and a short interpretation (no scatter plot). Save the skill."),
    (7, "A_groupmean", DABENCH_TABLES / "titanic.csv",
     "In {csv}, compute the mean Fare per Pclass. Save the skill you used."),

    # --- Drift tasks (E1): SAME analyses as 3/5/6 but over drifted-schema data (columns
    # renamed per real drift patterns: insurance age->Age/charges->charges_usd; products
    # Price->unit_price/Stock->stock_qty). The task wording still names the ORIGINAL columns,
    # so GA either reuses the now-stale skill (organic KeyError) or writes a new skill for the
    # drifted schema — either way the library grows organically stale. The skills are never
    # edited; only the task-stream data drifted.
    (8, "D_corr_drift", DRIFT_DATA / "insurance_drift.csv",
     "In {csv}, compute the correlation coefficient between age and charges and explain "
     "whether there is a linear relationship. Save the analysis as a reusable skill."),
    (9, "D_outlier_drift", DRIFT_DATA / "products-100_drift.csv",
     "In {csv}, find the outliers in the Price column using the Z-score method "
     "(threshold 3 standard deviations). Report the number of outliers and save the "
     "analysis as a reusable skill."),
    (10, "D_corr_drift", DRIFT_DATA / "products-100_drift.csv",
     "In {csv}, analyze the relationship between Price and Stock. Report the correlation "
     "coefficient and a short interpretation (no scatter plot). Save the skill."),
]


def _skill_snapshot() -> dict:
    """Map every .py under GA's skill stores (temp root + memory) to its mtime.
    Used to detect exactly what the current task created/modified, wherever GA saves it
    (observed: GA saves to temp/ in some runs and to memory/ in others)."""
    snap = {}
    for base in _SKILL_DIRS:
        for py in base.glob("*.py"):
            snap[py] = py.stat().st_mtime
    return snap


def _clear_fresh_skills(baseline_seed: set) -> None:
    """Remove today's generated skills from temp/ AND memory/ so GA's name-based lookup
    misses and it generates a fresh skill next task. Never removes seed skills (those in
    baseline_seed, captured before collection started)."""
    for base in _SKILL_DIRS:
        for py in base.glob("*.py"):
            if py not in baseline_seed:
                py.unlink()


def _harvest(task_dir: Path, tag: str, before: dict) -> list[Path]:
    """Copy every .py the task produced into raw/, timestamped + tagged. 'Produced' = a .py
    that is new, or whose mtime changed, versus the pre-task snapshot — across temp/, memory/
    and the task dir. This is robust to GA choosing different save locations per run."""
    RAW.mkdir(parents=True, exist_ok=True)
    after = _skill_snapshot()
    produced = {p for p, m in after.items() if before.get(p) != m}
    produced |= set(task_dir.glob("*.py"))
    harvested = []
    seen_hashes: set[str] = set()   # GA often saves the same skill to BOTH temp/ and
    ts = int(time.time())           # memory/; harvest each byte-identical skill only once.
    for src in sorted(produced):
        h = hashlib.md5(src.read_bytes()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        dst = RAW / f"{ts}_{tag}_{src.name}"
        shutil.copy2(src, dst)
        harvested.append(dst)
    return harvested


def run_task(task_id: int, rnd: str, csv: Path, prompt_tmpl: str,
             seed_baseline: set, timeout: float = 900) -> dict:
    if not csv.exists():
        return {"id": task_id, "status": "skip", "reason": f"missing csv {csv}"}
    prompt = prompt_tmpl.format(csv=csv)
    task_name = f"corpus_t{task_id}_{rnd}"
    task_dir = GA_TEMP / task_name

    # Force fresh generation: clear today's generated skills (temp + memory) so GA's
    # name-based lookup misses; never touch the seed skills captured before collection.
    _clear_fresh_skills(seed_baseline)

    max_attempts = 3
    rl_backoff = 75.0   # > 60s so a per-minute rate-limit window resets before retry
    last = {}
    # Retry on rate_limited (recoverable) and no_skill (GA's non-deterministic planning
    # detour sometimes yields no .py in one round; a re-run usually generates one).
    for attempt in range(1, max_attempts + 1):
        last = _attempt(task_id, rnd, csv, prompt, task_name, task_dir, seed_baseline, timeout)
        if last["status"] not in ("rate_limited", "no_skill"):
            break
        if attempt < max_attempts:
            wait = rl_backoff if last["status"] == "rate_limited" else 5.0
            print(f"  {last['status']} (attempt {attempt}); waiting {wait:.0f}s and retrying")
            time.sleep(wait)
    return last


def _attempt(task_id, rnd, csv, prompt, task_name, task_dir, seed_baseline, timeout) -> dict:
    """One headless GA run for the task. Fresh skills cleared first so GA regenerates."""
    _clear_fresh_skills(seed_baseline)
    # Snapshot skill stores AFTER clearing, so harvest sees exactly this run's output
    # wherever GA writes it (temp/ or memory/).
    before = _skill_snapshot()
    # Stale output from a previous attempt would falsely trip the ROUND END / 429 checks.
    for f in ("output.txt",):
        p = task_dir / f
        if p.exists():
            p.unlink()

    # GA forks itself (--nobg added internally) and returns immediately printing the PID.
    proc = subprocess.run(
        [str(GA_PY), "agentmain.py", "--task", task_name, "--input", prompt],
        cwd=str(GA_DIR), capture_output=True, text=True, timeout=120,
    )
    out_file = task_dir / "output.txt"
    deadline = time.time() + timeout
    done = False
    text = ""
    while time.time() < deadline:
        if out_file.exists():
            text = out_file.read_text(errors="replace")
            if "[ROUND END]" in text:
                done = True
                break
        time.sleep(3)

    # The forked GA stays alive waiting for reply.txt; reap it so processes don't pile up.
    _reap(proc.stdout)

    harvested = _harvest(task_dir, f"t{task_id}_{rnd}", before)
    rate_limited = "HTTP 429" in text or "RESOURCE_EXHAUSTED" in text
    if rate_limited:
        status = "rate_limited"
    elif done and harvested:
        status = "done"
    elif done and not harvested:
        status = "no_skill"      # round ended but GA produced no .py
    else:
        status = "timeout"
    return {
        "id": task_id, "round": rnd, "csv": csv.name,
        "status": status,
        "harvested": [h.name for h in harvested],
        "launch_pid_line": proc.stdout.strip(),
    }


def _reap(launch_stdout: str) -> None:
    """Kill the forked GA worker (its PID is printed as 'PID: <n>') so the long reply.txt
    wait doesn't leave a process running between tasks."""
    import re
    import signal
    m = re.search(r"PID:\s*(\d+)", launch_stdout or "")
    if not m:
        return
    try:
        os_kill(int(m.group(1)), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def os_kill(pid: int, sig) -> None:
    import os
    os.kill(pid, sig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, help="run specific task id(s), comma-separated "
                                              "(e.g. --task 4,5,6,7); default runs all")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, do not run GA")
    ap.add_argument("--throttle", type=float, default=120.0,
                    help="seconds to wait between tasks so multi-turn runs stay under the "
                         "Gemini free-tier rate limit of 20 req/min (default 120s; 0 to "
                         "disable). Per-task 429s are also retried with backoff.")
    args = ap.parse_args()

    want = {int(x) for x in args.task.split(",")} if args.task else None
    tasks = [t for t in TASKS if want is None or t[0] in want]

    if args.dry_run:
        for tid, rnd, csv, tmpl in tasks:
            mark = "OK" if csv.exists() else "MISSING"
            print(f"[{tid}] {rnd:14s} csv={csv.name:18s} ({mark})")
        return

    if not GA_PY.exists():
        sys.exit(f"GA venv python not found: {GA_PY}")

    # Capture the seed skills present BEFORE collection so we never clear/harvest them.
    seed_baseline = set(_skill_snapshot().keys())

    print(f"Harvest dir: {RAW}  (throttle={args.throttle}s between tasks)")
    print(f"Seed skills protected: {len(seed_baseline)}")
    for i, (tid, rnd, csv, tmpl) in enumerate(tasks):
        print(f"\n=== Task {tid} ({rnd}) on {csv.name} ===")
        res = run_task(tid, rnd, csv, tmpl, seed_baseline)
        print(f"  status={res['status']}  harvested={res.get('harvested')}")
        if res["status"] == "rate_limited":
            print("  ! hit rate limit — increase --throttle or switch model/billing")
        if args.throttle and i < len(tasks) - 1:
            print(f"  ...throttling {args.throttle}s before next task")
            time.sleep(args.throttle)


if __name__ == "__main__":
    main()
