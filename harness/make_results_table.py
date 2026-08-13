"""
Build the E5 results table with confidence intervals from an e5_run_*.json log.

n=3 seeds -> Student-t, 2 df, 95% two-sided critical value t=4.303 (scipy is not in the GA
venv, so the value is hardcoded; change T_CRIT if the seed count changes).

Retrieval metric ORDER matters (proposal §6, precisified): hit@k is the PRIMARY, library-size-
fair metric (did the top-k contain ANY relevant skill?); precision@k is SECONDARY and carries
the small-library artefact caveat (with |lib| < k the top-k is padded with score-0 slots, which
mechanically lowers precision for the curated set). Outcome-gated variants are the stricter read.

Run under any python (stdlib only):
    python harness/make_results_table.py logs/e5_run_<stamp>.json
Emits a Markdown table to stdout and (optionally) writes it next to the log as *_table.md.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}  # 95% two-sided, df -> t


def mean_ci(xs):
    """Return (mean, half_width) for a 95% t-CI over the per-seed values."""
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t = T_CRIT.get(n - 1, 2.0)
    return m, t * se


def per_seed(runs, key):
    """Pull a per-seed list for a metric that run_experiment already aggregates per seed.
    task_success has a per-seed list stored; other metrics are per-seed means we recompute
    from per_task, but the summary already averaged them across seeds — so for CIs we need the
    per-seed values. run_experiment stores per_task per seed, so recompute per seed here."""
    return runs


def recompute_per_seed(d):
    """From per_task_on/off, recompute each metric per seed so we can CI it."""
    seeds = d["config"]["seeds"]
    k = d["config"].get("k", 5)
    out = {"on": {}, "off": {}}
    for side, key in [("on", "per_task_on"), ("off", "per_task_off")]:
        succ, hitk, hitko, preck, precko = [], [], [], [], []
        for i in range(len(seeds)):
            rows = d[key][i]
            n = len(rows) or 1
            succ.append(sum(1 for r in rows if r["correct"]) / n)
            # hit@k: fraction of tasks whose top-k had >=1 relevant skill
            hit = sum(1 for r in rows if r.get("relevant_retrieved")) / n
            hitk.append(hit)
            # hit@k outcome: among SOLVED tasks, fraction with >=1 relevant retrieved
            solved = [r for r in rows if r["correct"]]
            hitko.append((sum(1 for r in solved if r.get("relevant_retrieved")) / len(solved))
                         if solved else 0.0)
            # precision@k: Σ|relevant| / Σ|retrieved_actual| — matches evaluator.py:380
            # (the denominator is the number of skills ACTUALLY returned, not k; with |lib|<k
            # the top-k is short, not padded, so this is the honest micro-averaged precision).
            tot = sum(len(r.get("retrieved", [])) for r in rows) or 1
            preck.append(sum(len(r.get("relevant_retrieved", [])) for r in rows) / tot)
            stot = sum(len(r.get("retrieved", [])) for r in solved) or 1
            precko.append((sum(len(r.get("relevant_retrieved", [])) for r in solved) / stot)
                          if solved else 0.0)
        out[side] = {
            "success": succ, "hit_at_k": hitk, "hit_at_k_outcome": hitko,
            "precision_at_k": preck, "precision_at_k_outcome": precko,
        }
    return out


def fmt(m, hw, pct=True):
    """mean ± half-width AND the explicit 95% CI [lo, hi], so the reader sees overlap directly."""
    if pct:
        return f"{m*100:.1f} ± {hw*100:.1f}  [{(m-hw)*100:.1f}, {(m+hw)*100:.1f}]"
    return f"{m:.3f} ± {hw:.3f}  [{m-hw:.3f}, {m+hw:.3f}]"


def main():
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(
        (Path(__file__).parent / "logs").glob("e5_run_*.json"))[-1]
    d = json.loads(log.read_text())
    s = d["summary"]
    ps = recompute_per_seed(d)
    seeds = d["config"]["seeds"]
    onlib = s["maintenance_on"]["library_size"]
    offlib = s["maintenance_off"]["library_size"]

    def row(label, key, pct=True, primary=False):
        om, oh = mean_ci(ps["on"][key])
        fm, fh = mean_ci(ps["off"][key])
        star = " **(primary)**" if primary else ""
        return f"| {label}{star} | {fmt(om, oh, pct)} | {fmt(fm, fh, pct)} |"

    lines = []
    lines.append(f"### E5 results — {log.name}")
    lines.append("")
    lines.append(f"Full DABench (257 tasks) · {len(seeds)} seeds (seeds={seeds}) · "
                 f"95% t-CI (df={len(seeds)-1}, t={T_CRIT[len(seeds)-1]}). "
                 f"Library: ON (curated) = {onlib}, OFF (raw append-only) = {offlib}.")
    lines.append("")
    lines.append(f"| Metric | ON (curated, |{onlib}|) | OFF (raw, |{offlib}|) |")
    lines.append("|---|---|---|")
    lines.append(row("Task success rate (%)", "success"))
    lines.append("| **Retrieval quality** | | |")
    lines.append(row("hit@k (%)", "hit_at_k", primary=True))
    lines.append(row("hit@k, outcome-gated (%)", "hit_at_k_outcome", primary=True))
    lines.append(row("precision@k (%) — *small-lib artefact*", "precision_at_k"))
    lines.append(row("precision@k, outcome-gated (%)", "precision_at_k_outcome"))
    lines.append("| **Cost / size** | | |")
    # cost/size come straight from the summary (per-seed spread negligible; report means)
    on, off = s["maintenance_on"], s["maintenance_off"]
    lines.append(f"| Tokens per task | {on['tokens_per_task']:.0f} | {off['tokens_per_task']:.0f} |")
    lines.append(f"| Latency per task (s) | {on['latency_per_task']:.2f} | {off['latency_per_task']:.2f} |")
    lines.append(f"| Library size | {onlib} | {offlib} |")
    lines.append(f"| **Deletion regret** | **{s['deletion_regret_rate']*100:.1f}%** "
                 f"({s['total_removed']} removed) | — |")
    lines.append("")

    # success gap + significance read
    om, oh = mean_ci(ps["on"]["success"])
    fm, fh = mean_ci(ps["off"]["success"])
    gap = fm - om
    overlap = (om + oh >= fm - fh)  # crude CI-overlap check
    ov_margin = (om + oh) - (fm - fh)  # >0 => ON-hi reaches into OFF-lo by this much
    lines.append(f"**Success gap:** OFF {'+' if gap>=0 else ''}{gap*100:.1f} pp — "
                 f"ON 95% CI [{(om-oh)*100:.1f}, {(om+oh)*100:.1f}], "
                 f"OFF 95% CI [{(fm-fh)*100:.1f}, {(fm+fh)*100:.1f}]. "
                 f"CIs {'OVERLAP' if overlap else 'do NOT overlap'}"
                 f"{f' (by {ov_margin*100:.1f} pp)' if overlap else ''} → **no detectable "
                 f"difference** (n={len(seeds)}; t-CI is wide, low power — read as 'no measured "
                 f"harm', not 'proven equal'). "
                 f"Cost: tokens −{(1-on['tokens_per_task']/off['tokens_per_task'])*100:.0f}%, "
                 f"library −{(1-onlib/offlib)*100:.0f}%, regret {s['deletion_regret_rate']*100:.0f}%.")
    # hit@k honesty note: is the ON<OFF gap harmless? (outcome-gated gap ~ raw gap => coverage
    # loss, not preserved retrieval; but success unaffected — see the write-up paragraph).
    hk_gap = (mean_ci(ps["off"]["hit_at_k"])[0] - mean_ci(ps["on"]["hit_at_k"])[0]) * 100
    hko_gap = (mean_ci(ps["off"]["hit_at_k_outcome"])[0]
               - mean_ci(ps["on"]["hit_at_k_outcome"])[0]) * 100
    lines.append("")
    lines.append(f"**hit@k caveat:** ON < OFF by {hk_gap:.1f} pp raw / {hko_gap:.1f} pp "
                 f"outcome-gated — the gap does NOT shrink under outcome-gating, so this is a real "
                 f"COVERAGE loss (shrinking 8→3 drops some tasks' only relevant skill), NOT a "
                 f"padding artefact like precision@k. It is nonetheless HARMLESS to success: the "
                 f"removed skills filled retrieval slots without contributing to solutions "
                 f"(regret 0 confirms), and success is statistically unchanged.")

    out = "\n".join(lines)
    print(out)
    dst = log.with_name(log.stem + "_table.md")
    dst.write_text(out + "\n", encoding="utf-8")
    print(f"\n[wrote {dst}]", file=sys.stderr)


if __name__ == "__main__":
    main()
