"""Plot the stabilized sparse variant against the original sparse run."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "models" / "act1_sparse_stable_summary.csv"
OUT = ROOT / "docs" / "plots" / "16_act1_sparse_stable_comparison.png"

POLICIES = [
    ("sparse_stable_256", "Sparse stable (1e-4, KL)", "#455A64"),
    ("sparse_256", "Sparse (3e-4)", "#1B5E20"),
    ("dense_256", "Dense 256", "#1565C0"),
    ("old_64", "Old 64x64", "#757575"),
    ("attack_first", "Attack first", "#EF6C00"),
]
TYPES = [
    ("overall", "Overall"),
    ("weak", "Weak"),
    ("normal", "Normal"),
    ("elite", "Elite"),
    ("boss", "Boss"),
]

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def main() -> None:
    data = {
        (row["policy"], row["encounter_type"]): float(row["win_rate"]) * 100
        for row in csv.DictReader(SUMMARY.open())
    }
    x = np.arange(len(TYPES))
    width = 0.16
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for index, (key, label, color) in enumerate(POLICIES):
        values = [data[(key, t)] for t, _ in TYPES]
        bars = ax.bar(
            x + (index - 2) * width,
            values,
            width=width,
            color=color,
            label=label,
        )
        for bar, value in zip(bars, values):
            if value >= 99.5:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.8,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
            )
    ax.set_xticks(x, [label for _, label in TYPES])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Win rate (%)")
    ax.set_title(
        "Act 1: stabilized sparse vs original sparse and baselines "
        "(300 shared seeds)",
        pad=28,
    )
    ax.legend(
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=7.5,
    )
    fig.text(
        0.5,
        -0.05,
        "Same decks/encounters per seed. Labels omitted at ~100%. "
        "Source: models/act1_sparse_stable_summary.csv.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
