"""Draw the README figure: approval rates before and after the adjustment.

    python src/make_figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ingest import ROOT, SAMPLE, load_lca, load_uscis
from sponsor_score import score_employers

INK, INK_2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
    }
)


def main() -> None:
    scored = score_employers(load_uscis(SAMPLE / "uscis"), load_lca(SAMPLE / "lca"))
    a, b = scored.attrs["prior"]
    average = a / (a + b)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True, sharex=True, layout="constrained")
    panels = (("raw_rate", "Raw approval rate"), ("reliability", "After the adjustment"))
    for ax, (column, title) in zip(axes, panels):
        ax.scatter(scored["decided"], scored[column], s=22, color=BLUE, alpha=0.35, linewidths=0)
        ax.axhline(average, color=INK_2, linewidth=1.5, dashes=(4, 2.7))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xscale("log")
        ax.set_xlabel("Decisions on record, 2021 to 2025 (log scale)", color=INK_2, fontsize=10)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.minorticks_off()
        ax.tick_params(length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[1].text(1, 0.47, f"Dashed line: the average employer, {average:.0%}", fontsize=10, color=INK_2)
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "adjustment.png", dpi=170, facecolor="white")
    print("Saved docs/adjustment.png")


if __name__ == "__main__":
    main()
