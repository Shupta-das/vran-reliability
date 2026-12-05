"""Step 4: draw the figures of the report.

  fig_simulator.pdf   how the simulator feeds data to a controller (a simple block diagram)
  fig_T1.pdf..fig_T5  one figure per test: (a) the traffic each base station sees, (b) failed periods over time,
                      (c) CPU used, for our best variant and vrAIn (T5: failure rate so far, over 7 days)
  fig_budget.pdf      test T1 with CPU budgets from 2 to 4 cores

Usage:  python -m experiments.figures      (after experiments.run and experiments.analyze)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                           # noqa: E402
import numpy as np                                                        # noqa: E402
import pandas as pd                                                       # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch            # noqa: E402

from experiments.analyze import load                                     # noqa: E402
from experiments.run import GOAL                                          # noqa: E402
from simulator.dataset import CPU_LEVELS, PERIODS_PER_HOUR as HOUR, load_table, needed_share  # noqa: E402
from simulator.traffic import SCENARIOS                                   # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIG = RESULTS / "figures"
OURS_COLOR, VRAIN_COLOR, GREY = "#2a78d6", "#e8601c", "#6b6b6b"
BS_COLORS = ["#2a78d6", "#1baf7a", "#e0a100", "#8e44ad"]
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------ block diagram
def simulator_diagram():
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    ax.set_xlim(-2, 101), ax.set_ylim(0, 33), ax.axis("off")

    def box(x, y, w, h, title, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.5, weight="bold")
        ax.text(x + w / 2, y + h - 6.2, text, ha="center", va="top", fontsize=6.3, linespacing=1.25)

    def arrow(x0, y0, x1, y1, label="", dy=1.2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                     color="#333333", connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=6.2)

    box(0, 12, 17, 18, "1. Traffic", "test scenario T1-T5\nsetting of each of\nthe 4 base stations\nevery 20 s", "#eef3fb")
    box(24, 12, 22, 18, "2. Controller", "ML predictor:\nshare it thinks is safe\n+ buffer adjustor\n(A1 or A2), or vrAIn",
        "#e9f6ef")
    box(53, 12, 18, 18, "3. CPU sharing", "budget of C cores\n(e.g. 3 cores);\ncuts requests that\ndo not fit", "#fdf3e1")
    box(78, 12, 21, 18, "4. Replay", "measured rate curve\nof the setting\n+ measured noise\n-> failed or not", "#f6ecf7")
    arrow(17.8, 21, 23.2, 21, "settings")
    arrow(46.8, 21, 52.2, 21, "asked")
    arrow(71.8, 21, 77.2, 21, "given")
    arrow(88, 11.2, 35, 11.2, "", rad=-0.18)
    ax.text(61, 2.2, "rate ratio and failed? -> the controller learns (buffer up after a failure, down after a success)",
            ha="center", fontsize=6.3)
    ax.text(88.5, 31.2, "log file per run", ha="center", fontsize=6.0, style="italic", color=GREY)
    save(fig, "fig_simulator")


# ------------------------------------------------------------------------------------------ per-test figures
def needed_by_setting():
    t = load_table()
    return {sid: needed_share(np.interp(CPU_LEVELS, s.cpu, s.ratio_clean)) for sid, s in t.groupby("sid")}


def smooth(x, w):
    """Moving average over the last w periods (same length as x)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        j = max(0, i + 1 - w)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def scenario_figure(s, best, need):
    zs = load(s)
    T = zs[0]["traffic"].shape[1]
    hours = np.arange(T) / HOUR
    budget = SCENARIOS[s]["budget"]
    if s == "T5":
        return week_figure(zs, best, need, budget)
    w = 15 if s == "T4" else HOUR // 3                      # smoothing window: 5 min (T4) or 20 min
    fig, axs = plt.subplots(3, 1, figsize=(3.4, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15, 0.9]))
    z0 = zs[0]
    for bs in range(4):
        dem = np.array([need[x] for x in z0["traffic"][bs]], float)
        axs[0].plot(hours[w - 1:], 100 * smooth(dem, w)[w - 1:], color=BS_COLORS[bs], lw=0.9, label=f"BS{bs + 1}")
    axs[0].set_ylabel("CPU needed\n(% of a core)")
    axs[0].legend(ncol=4, fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.32))
    for m, col in ((best, OURS_COLOR), ("vrAIn", VRAIN_COLOR)):
        f = np.mean([z[f"{m}__failed"].mean(0) for z in zs], axis=0)
        c = np.mean([z[f"{m}__given"].astype(float).sum(0) / 100 for z in zs], axis=0)
        axs[1].plot(hours[w - 1:], 100 * smooth(f, w)[w - 1:], color=col, lw=1.1, label=m)
        axs[2].plot(hours[w - 1:], smooth(c, w)[w - 1:], color=col, lw=1.1)
    axs[1].axhline(100 * GOAL, color=GREY, ls=":", lw=0.9)
    axs[1].set_ylabel("Failed periods\n(%, all stations)")
    axs[1].legend(fontsize=6.3, frameon=False, ncol=2, loc="upper left")
    axs[2].axhline(budget, color=GREY, ls="--", lw=0.8)
    axs[2].text(hours[-1], budget, f" budget {budget:.0f} cores", va="bottom", ha="right", fontsize=6, color=GREY)
    axs[2].set_ylabel("CPU used\n(cores)")
    axs[2].set_ylim(0, budget * 1.12)
    axs[2].set_xlabel("Time (hours)")
    for ax, lab in zip(axs, "abc"):
        ax.text(-0.26, 1.0, f"({lab})", transform=ax.transAxes, fontsize=7.5, weight="bold", va="top")
    fig.align_ylabels(axs)
    save(fig, f"fig_{s}")


def week_figure(zs, best, need, budget):
    T = zs[0]["traffic"].shape[1]
    days = np.arange(1, T + 1) / (24 * HOUR)
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.3]))
    z0 = zs[0]
    dem = np.array([need[x] for x in z0["traffic"][0]], float)
    axs[0].plot(days[HOUR - 1:], 100 * smooth(dem, HOUR)[HOUR - 1:], color=BS_COLORS[0], lw=0.8,
                label="BS1 (1-hour average)")
    axs[0].set_ylabel("CPU needed\n(% of a core)")
    axs[0].set_ylim(30, 70)
    axs[0].legend(fontsize=6, frameon=False, loc="upper right")
    t = np.arange(1, T + 1)
    for m, col in ((best, OURS_COLOR), ("vrAIn", VRAIN_COLOR)):
        runs = np.array([np.cumsum(z[f"{m}__failed"].mean(0)) / t for z in zs])
        axs[1].plot(days, 100 * runs.mean(0), color=col, lw=1.2, label=f"{m} (mean of runs)")
        axs[1].fill_between(days, 100 * runs.min(0), 100 * runs.max(0), color=col, alpha=0.15, lw=0)
    axs[1].plot(days, 100 * (GOAL + 45 / t), color="#222222", ls="--", lw=0.8, label="limit from the safety net")
    axs[1].axhline(100 * GOAL, color=GREY, ls=":", lw=0.9)
    axs[1].set_ylim(0, 40)
    axs[1].set_ylabel("Failed periods so far\n(%, all stations)")
    axs[1].set_xlabel("Time (days)")
    axs[1].legend(fontsize=6, frameon=False, loc="upper right")
    for ax, lab in zip(axs, "ab"):
        ax.text(-0.26, 1.0, f"({lab})", transform=ax.transAxes, fontsize=7.5, weight="bold", va="top")
    fig.align_ylabels(axs)
    save(fig, "fig_T5")


def budget_figure(best):
    d = pd.read_csv(RESULTS / "tables" / "budget_sweep.csv")
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.7))
    for m, col, ls in ((best, OURS_COLOR, "-"), ("vrAIn", VRAIN_COLOR, "-")):
        e = d[d.method == m].sort_values("budget")
        axs[0].plot(e.budget, 100 * e.worst, color=col, ls=ls, marker="o", ms=3, lw=1.1, label=m)
        axs[1].plot(e.budget, e.cpu, color=col, ls=ls, marker="o", ms=3, lw=1.1)
    axs[0].axhline(100 * GOAL, color=GREY, ls=":", lw=0.9)
    axs[0].set_ylabel("Worst station\nfailed periods (%)")
    axs[1].plot([2, 4], [2, 4], color=GREY, ls="--", lw=0.7)
    axs[1].set_ylabel("CPU used (cores)")
    for ax in axs:
        ax.set_xlabel("CPU budget (cores)")
        ax.set_xticks([2, 2.5, 3, 3.5, 4])
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save(fig, "fig_budget")


def main():
    best = (RESULTS / "tables" / "best_variant.txt").read_text().strip()
    simulator_diagram()
    need = needed_by_setting()
    for s in SCENARIOS:
        scenario_figure(s, best, need)
    budget_figure(best)


if __name__ == "__main__":
    main()
