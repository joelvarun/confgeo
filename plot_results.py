"""Generate the before/after comparison chart from demo results.

Reads results.json (produced by demo.py) and generates two panels:
  Left:  Overall accuracy comparison across all voting strategies.
  Right: Accuracy breakdown by problem difficulty bin.

Saves output to docs/before_after.png.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")


def main():
    with open("results.json") as f:
        data = json.load(f)

    overall = data["overall"]
    per_bin = data["per_bin"]
    config = data["config"]

    # Strategy display order (exclude oracle for the main comparison)
    strategies = ["Majority Vote", "Final-Token Conf", "Mean Conf", "Geometry (ours)"]
    colors = ["#8B9DAF", "#A3B5C7", "#7BA3BF", "#2E6B8A"]
    highlight = [False, False, False, True]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.5]})

    # Left panel: overall accuracy
    accs = [overall[s] for s in strategies]
    bars = ax1.bar(range(len(strategies)), accs, color=colors, edgecolor="white", linewidth=0.5)

    # Highlight the geometry bar
    bars[-1].set_edgecolor("#1A4A5E")
    bars[-1].set_linewidth(2)

    for i, (bar, acc) in enumerate(zip(bars, accs)):
        weight = "bold" if highlight[i] else "normal"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight=weight,
        )

    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels(strategies, rotation=20, ha="right", fontsize=9)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_title("Overall Answer Selection Accuracy", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, max(accs) * 1.12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: accuracy by difficulty bin
    bin_names = list(per_bin.keys())
    x = np.arange(len(bin_names))
    width = 0.18
    offsets = np.arange(len(strategies)) - (len(strategies) - 1) / 2

    for i, strat in enumerate(strategies):
        vals = [per_bin[bn][strat] for bn in bin_names]
        edge_color = "#1A4A5E" if highlight[i] else "white"
        edge_width = 1.5 if highlight[i] else 0.5
        rects = ax2.bar(
            x + offsets[i] * width,
            vals,
            width * 0.9,
            label=strat,
            color=colors[i],
            edgecolor=edge_color,
            linewidth=edge_width,
        )
        for rect, val in zip(rects, vals):
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.3,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_names, fontsize=9)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.set_title("Accuracy by Problem Difficulty", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Annotation
    geo_acc = overall["Geometry (ours)"]
    maj_acc = overall["Majority Vote"]
    improvement = geo_acc - maj_acc
    fig.text(
        0.5, 0.01,
        f"Benchmark: {config['n_test']} test problems, "
        f"{config['k_traces']} traces per problem  |  "
        f"Geometry voting: +{improvement:.1f} pp over majority vote",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    os.makedirs("docs", exist_ok=True)
    fig.savefig("docs/before_after.png", dpi=150, bbox_inches="tight")
    print("Chart saved to docs/before_after.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
