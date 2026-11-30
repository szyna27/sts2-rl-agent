"""Plot the Act 1 256x256 retrain against the old policy and heuristics."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "models" / "act1_256_summary.csv"
OUT = ROOT / "docs" / "plots" / "11_act1_256_comparison.png"

POLICIES = [
    ("new_256", "New 256x256", "#1B5E20"),
    ("old_64", "Old 64x64", "#757575"),
    ("attack_first", "Attack first", "#EF6C00"),
    ("block_first", "Block first", "#1565C0"),
    ("block_without_wasting", "Block no waste", "#6A1B9A"),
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
    data: dict[tuple[str, str], tuple[int, float]] = {}
    for row in csv.DictReader(SUMMARY.open()):
        data[(row["policy"], row["encounter_type"])] = (
            int(row["n"]),
            float(row["win_rate"]),
        )

    x = np.arange(len(TYPES))
    width = 0.16
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for index, (key, label, color) in enumerate(POLICIES):
        values = [data[(key, t)][1] * 100 for t, _ in TYPES]
        bars = ax.bar(
            x + (index - 2) * width,
            values,
            width=width,
            color=color,
            label=label,
        )
        for bar, value, (encounter, _) in zip(bars, values, TYPES):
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

    sample_sizes = [data[("new_256", t)][0] for t, _ in TYPES]
    ax.set_xticks(
        x,
        [f"{label}\n(n={n})" for (_, label), n in zip(TYPES, sample_sizes)],
    )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Win rate (%)")
    ax.set_title(
        "Act 1: new 256x256 policy vs old 64x64 and heuristics "
        "(300 shared seeds)",
        pad=28,
    )
    ax.legend(
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        -0.06,
        "Same generated deck and encounter per seed. Labels are omitted for "
        "bars at ~100%. Source: models/act1_256_summary.csv.",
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
