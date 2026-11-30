"""Plot Act 1 boss results before and after boss-only training."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "models" / "act1_boss_summary.csv"
OUT = ROOT / "docs" / "plots" / "12_act1_boss_comparison.png"

POLICIES = [
    ("old_curriculum_64", "Old curriculum", "#757575"),
    ("act1_256", "Act 1 generalist 256", "#1565C0"),
    ("boss_256", "Boss-only 256", "#1B5E20"),
    ("attack_first", "Attack first", "#EF6C00"),
]
BOSSES = [
    ("setup_vantom_boss", "Vantom"),
    ("setup_ceremonial_beast_boss", "Ceremonial Beast"),
    ("setup_the_kin_boss", "The Kin"),
    ("overall", "Overall"),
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
    data: dict[tuple[str, str], float] = {}
    for row in csv.DictReader(SUMMARY.open()):
        data[(row["policy"], row["boss"])] = float(row["win_rate"]) * 100

    x = np.arange(len(BOSSES))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for index, (key, label, color) in enumerate(POLICIES):
        values = [data[(key, boss)] for boss, _ in BOSSES]
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width=width,
            color=color,
            label=label,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.15,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x, [label for _, label in BOSSES])
    ax.set_ylim(0, 10)
    ax.set_ylabel("Win rate (%)")
    ax.set_title(
        "Act 1 bosses: boss-only training vs generalist and heuristics "
        "(100 fights per boss)",
        pad=28,
    )
    ax.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        -0.05,
        "Same 100 seeds per boss; generated boss decks. "
        "Source: models/act1_boss_summary.csv.",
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
