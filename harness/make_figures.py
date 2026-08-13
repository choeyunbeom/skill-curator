#!/usr/bin/env python3
"""Generate the dissertation figures (Ch.4 results).

ALL numbers are sourced from dissertation/01_FACTS.md, which is itself
cross-checked against harness/logs/. Do NOT hand-edit numbers here; if a
number changes, fix 01_FACTS.md first, then update the constants below.

Sources:
  - Main table:   harness/logs/e5_run_20260716_005839.json
  - Ablation:     harness/logs/ablation_20260716_141232.json
                  + harness/logs/dedup_moreseeds_20260717_124432.json

Framing rules (CLAUDE.md):
  - success = "no measured difference (n=3, low power)"; CIs overlap shown explicitly.
  - hit@k drop = dead coverage; never "preserved".
  - latency = no claim either direction (not plotted as a benefit/regression).

Run:  /Users/choeyunbeom/miniconda3/bin/python3 harness/make_figures.py
Out:  dissertation/assets/fig_4_1_library_size.{pdf,png}  ... etc.
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# ---------------------------------------------------------------------------
# Locked numbers (01_FACTS.md)
# ---------------------------------------------------------------------------
LIB_ON, LIB_OFF = 3, 8                     # library size
TOK_ON, TOK_OFF = 1687, 2013               # tokens / task  (-16%)
SUC_ON, SUC_OFF = 45.8, 47.5               # success %
SUC_ON_CI, SUC_OFF_CI = 1.5, 1.0           # 95% t-CI half-widths

# Ablation (short_label -> (|lib|, success%, ci_halfwidth, n, hit@k, tokens))
# Short labels avoid x-tick overlap; the E2/E3 mapping goes in the caption.
ABLATION = [
    ("none",   8, 47.5, 1.0, 3, 97.7, 2013),
    ("dedup",  7, 43.0, 4.7, 6, 97.7, 1867),
    ("health", 4, 44.4, 1.0, 3, 92.2, 1856),
    ("full",   3, 45.8, 1.5, 3, 91.8, 1687),
]

# Colour palette — colour-blind-safe, print-friendly
C_ON   = "#2b8cbe"   # curated / maintenance-ON
C_OFF  = "#a6bddb"   # raw / OFF
C_GREY = "#636363"
C_TEXT = "#252525"

OUT = os.path.join(os.path.dirname(__file__), "..", "dissertation", "assets")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.edgecolor": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "text.color": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


# ---------------------------------------------------------------------------
# Fig 4.1  library size 8 -> 3
# ---------------------------------------------------------------------------
def fig_library_size():
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    bars = ax.bar(["OFF (raw)", "ON (curated)"], [LIB_OFF, LIB_ON],
                  color=[C_OFF, C_ON], width=0.6, edgecolor=C_TEXT, linewidth=0.6)
    for b, v in zip(bars, [LIB_OFF, LIB_ON]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, str(v),
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Library size (skills)")
    ax.set_ylim(0, LIB_OFF + 1.6)
    ax.set_yticks(range(0, LIB_OFF + 1, 2))
    # -62% annotation, drawn in the gap between bars so it clears the value labels
    ax.annotate("", xy=(0.72, LIB_ON), xytext=(0.72, LIB_OFF),
                arrowprops=dict(arrowstyle="->", color=C_GREY, lw=1.4))
    ax.text(0.5, (LIB_ON + LIB_OFF) / 2, "−62%", color=C_GREY,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_title("Curation shrinks the library\n(8 → 3 skills)", fontsize=11)
    _save(fig, "fig_4_1_library_size")


# ---------------------------------------------------------------------------
# Fig 4.2  tokens / task 2013 -> 1687
# ---------------------------------------------------------------------------
def fig_tokens():
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    bars = ax.bar(["OFF (raw)", "ON (curated)"], [TOK_OFF, TOK_ON],
                  color=[C_OFF, C_ON], width=0.6, edgecolor=C_TEXT, linewidth=0.6)
    for b, v in zip(bars, [TOK_OFF, TOK_ON]):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, str(v),
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Prompt tokens / task")
    ax.set_ylim(0, TOK_OFF * 1.15)
    ax.annotate("", xy=(0.72, TOK_ON), xytext=(0.72, TOK_OFF),
                arrowprops=dict(arrowstyle="->", color=C_GREY, lw=1.4))
    ax.text(0.5, (TOK_ON + TOK_OFF) / 2, "−16%", color=C_GREY,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_title("Curation cuts prompt cost\n(2013 → 1687 tokens)", fontsize=11)
    _save(fig, "fig_4_2_tokens")


# ---------------------------------------------------------------------------
# Fig 4.3  ablation per-module (size, hit@k, tokens deterministic;
#          success shown with CI as stability check, NOT the headline)
# ---------------------------------------------------------------------------
def fig_ablation():
    labels = [row[0] for row in ABLATION]
    libs   = [row[1] for row in ABLATION]
    succ   = [row[2] for row in ABLATION]
    ci     = [row[3] for row in ABLATION]
    hitk   = [row[5] for row in ABLATION]
    toks   = [row[6] for row in ABLATION]
    x = range(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
    fig.subplots_adjust(wspace=0.42)

    # (a) library size — the primary deterministic effect
    ax = axes[0]
    ax.bar(x, libs, color=C_ON, width=0.62, edgecolor=C_TEXT, linewidth=0.6)
    for xi, v in zip(x, libs):
        ax.text(xi, v + 0.12, str(v), ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Library size (skills)")
    ax.set_ylim(0, 9)
    ax.set_title("(a) Library size", fontsize=10.5)

    # (b) hit@k — health drives the dead-coverage drop
    ax = axes[1]
    ax.bar(x, hitk, color=C_GREY, width=0.62, edgecolor=C_TEXT, linewidth=0.6)
    for xi, v in zip(x, hitk):
        ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("hit@k (%)")
    ax.set_ylim(87, 100.5)
    ax.set_title("(b) hit@k  (dead coverage)", fontsize=10.5)

    # (c) tokens
    ax = axes[2]
    ax.bar(x, toks, color=C_OFF, width=0.62, edgecolor=C_TEXT, linewidth=0.6)
    for xi, v in zip(x, toks):
        ax.text(xi, v + 12, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Tokens / task")
    ax.set_ylim(0, 2200)
    ax.set_title("(c) Tokens / task", fontsize=10.5)

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_xlabel("dedup = E2 · health = E3", fontsize=8, color=C_GREY)

    fig.suptitle("Per-module ablation (deterministic metrics — no CI): "
                 "dedup = lossless compression, health = hygiene (dead-coverage trim)",
                 fontsize=10, y=1.02)
    _save(fig, "fig_4_3_ablation")


# ---------------------------------------------------------------------------
# Fig 4.4 (optional)  success CI overlap — "no measured difference"
# ---------------------------------------------------------------------------
def fig_success_ci():
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ys = [1.0, 0.0]
    means = [SUC_OFF, SUC_ON]
    cis = [SUC_OFF_CI, SUC_ON_CI]
    cols = [C_OFF, C_ON]
    names = ["OFF (raw, |8|)", "ON (curated, |3|)"]
    for y, m, c, col, nm in zip(ys, means, cis, cols, names):
        ax.errorbar(m, y, xerr=c, fmt="o", color=col, ecolor=col,
                    elinewidth=2.4, capsize=5, markersize=8)
        ax.text(m, y + 0.18, f"{m:.1f} ± {c:.1f}", ha="center",
                fontsize=9.5, color=C_TEXT)
        ax.text(48.9, y, nm, va="center", fontsize=9.5)
    # shaded CI-overlap band [46.5, 47.3]
    ax.axvspan(46.5, 47.3, color=C_GREY, alpha=0.15, zorder=0)
    ax.text(46.9, -0.62, "CIs overlap\n(0.8 pp)", ha="center", fontsize=8,
            color=C_GREY)
    ax.set_yticks([])
    ax.set_ylim(-0.8, 1.5)
    ax.set_xlim(43.5, 51.5)
    ax.set_xlabel("Task success (%)  —  95% t-CI, n=3 (low power)")
    ax.set_title("No measured success difference\n(not “proven equal”)",
                 fontsize=10.5)
    ax.spines["left"].set_visible(False)
    _save(fig, "fig_4_4_success_ci")


# ---------------------------------------------------------------------------
# Fig 3.1  flat-harness curation architecture
#   matplotlib backup for the TikZ source (fig_3_1_architecture.tex).
#   GA (black box) -> raw lib -> [dedup -> health -> lifecycle -> regret]
#   -> curated -> evaluator (ON vs OFF) -> metrics. Dashed box = flat-harness
#   boundary around GA (generator is external / untouched).
# ---------------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.4,rounding_size=1.2",
                     fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, style="-", col="#404040", label=None, lw=1.6):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                     arrowstyle="-|>", mutation_scale=14, lw=lw,
                     color=col, linestyle=style,
                     connectionstyle="arc3,rad=0"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.0, label,
                    ha="center", fontsize=8, color=col)

    y_top = 32          # top row (pipeline)
    h = 8

    # GA generator (black box)
    box(3, y_top, 14, h, "GA generator\n(black box)", "#efefef", "#7f7f7f", bold=True)
    # raw library
    box(22, y_top, 12, h, "Raw skill\nlibrary  |8|", "#fde7cd", "#e08a2e", bold=True)
    # pipeline stages
    stages = [("Behavioural\ndedup (E2)", 37), ("Health\nmonitor (E3)", 50),
              ("Lifecycle\nmanager", 63), ("Regret\nreplay (E4)", 76)]
    for txt, xx in stages:
        box(xx, y_top, 11, h, txt, "#dceaf5", "#2b8cbe")

    # curated library (bottom row)
    y_bot = 8
    box(50, y_bot, 12, h, "Curated\nlibrary  |3|", "#fde7cd", "#e08a2e", bold=True)
    # evaluator + metrics
    box(28, y_bot, 13, h, "Evaluator\nON vs OFF", "#d9f0d3", "#3a923a")
    box(6, y_bot, 15, h, "Metrics\nsuccess · hit@k\ntokens · regret",
        "#eaf7e6", "#3a923a", fs=8.5)

    # --- flows (top row, left to right) ---
    arrow(17, y_top + h / 2, 22, y_top + h / 2)              # GA -> raw
    arrow(34, y_top + h / 2, 37, y_top + h / 2)              # raw -> dedup
    arrow(48, y_top + h / 2, 50, y_top + h / 2)              # dedup -> health
    arrow(61, y_top + h / 2, 63, y_top + h / 2)              # health -> lifecycle
    arrow(74, y_top + h / 2, 76, y_top + h / 2)              # lifecycle -> regret
    # regret -> curated (down + left)
    arrow(81.5, y_top, 81.5, y_bot + h / 2, lw=1.6)
    arrow(81.5, y_bot + h / 2, 62, y_bot + h / 2)
    # curated -> evaluator (ON)
    arrow(50, y_bot + h / 2, 41, y_bot + h / 2, label="ON")
    # raw -> evaluator (OFF, dashed baseline)
    arrow(28, y_top, 22, y_top - 6, style="--", col="#8a8a8a", lw=1.3)
    ax.add_patch(FancyArrowPatch((22, y_top - 6), (34.5, y_bot + h),
                 arrowstyle="-|>", mutation_scale=13, lw=1.3,
                 color="#8a8a8a", linestyle="--"))
    ax.text(24.5, y_top - 8.5, "OFF (raw |8|)", fontsize=8, color="#8a8a8a", ha="left")
    # evaluator -> metrics
    arrow(28, y_bot + h / 2, 21, y_bot + h / 2)

    # --- flat-harness boundary (dashed box around GA) ---
    ax.add_patch(Rectangle((0.5, y_top - 3.5), 19, h + 7,
                 fill=False, ec="#7f7f7f", ls="--", lw=1.2))
    ax.text(10, y_top + h + 4.2, "flat-harness boundary",
            fontsize=8.5, color="#7f7f7f", ha="center")

    # --- curation-pipeline group label ---
    ax.add_patch(Rectangle((35.5, y_top - 2), 52, h + 4,
                 fill=False, ec="#2b8cbe", ls="--", lw=1.0, alpha=0.6))
    ax.text(61.5, y_top + h + 2.6, "curation pipeline",
            fontsize=8.5, color="#2b8cbe", ha="center")

    # separate stem so it never collides with the TikZ-compiled
    # fig_3_1_architecture.pdf (TikZ is the primary; this is the backup)
    _save(fig, "fig_3_1_architecture_mpl")


if __name__ == "__main__":
    print("Generating figures into", os.path.normpath(OUT))
    fig_architecture()
    fig_library_size()
    fig_tokens()
    fig_ablation()
    fig_success_ci()
    print("done.")
