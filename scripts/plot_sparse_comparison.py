"""Plot sparse-reward comparisons for Act 1 generalist and boss policies."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "docs" / "plots"

GENERALIST = [
    ("sparse_256", "Sparse 256", "#1B5E20"),
    ("dense_256", "Dense 256", "#1565C0"),
    ("old_64", "Old 64x64", "#757575"),
    ("attack_first", "Attack first", "#EF6C00"),
    ("block_first", "Block first", "#6A1B9A"),
    ("block_without_wasting", "Block no waste", "#00897B"),
]
BOSSES = [
    ("old_64", "Old 64x64", "#757575"),
    ("dense_generalist_256", "Dense generalist 256", "#1565C0"),
    ("sparse_generalist_256", "Sparse generalist 256", "#00897B"),
    ("dense_boss_256", "Dense boss 256", "#6A1B9A"),
    ("sparse_boss_256", "Sparse boss 256", "#1B5E20"),
    ("attack_first", "Attack first", "#EF6C00"),
]
GENERALIST_TYPES = [
    ("overall", "Overall"),
    ("weak", "Weak"),
    ("normal", "Normal"),
    ("elite", "Elite"),
    ("boss", "Boss"),
]
BOSS_TYPES = [
    ("setup_vantom_boss", "Vantom"),
    ("setup_ceremonial_beast_boss", "Ceremonial"),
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


def read_summary(path: Path) -> dict[tuple[str, str], tuple[int, float]]:
    data = {}
    for row in csv.DictReader(path.open()):
        data[(row["policy"], row["encounter_type"] if "encounter_type" in row else row["boss"])] = (
            int(row["n"]),
            float(row["win_rate"]),
        )
    return data


def plot(
    path: Path,
    data,
    policies,
    types,
    title: str,
    ylim: float,
    filename: str,
    note: str,
) -> None:
    x = np.arange(len(types))
    width = 0.8 / len(policies)
    fig, ax = plt.subplots(figsize=(12, 5.0))
    for index, (key, label, color) in enumerate(policies):
        values = [data[(key, t)][1] * 100 for t, _ in types]
        bars = ax.bar(
            x + (index - (len(policies) - 1) / 2) * width,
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
                value + 0.08,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
            )
    ax.set_xticks(x, [label for _, label in types])
    ax.set_ylim(0, ylim)
    ax.set_ylabel("Win rate (%)")
    ax.set_title(title, pad=28)
    ax.legend(
        ncol=len(policies),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=7.5,
    )
    fig.text(0.5, -0.04, note, ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    generalist = read_summary(ROOT / "models/act1_sparse_summary.csv")
    plot(
        PLOTS / "14_act1_sparse_comparison.png",
        generalist,
        GENERALIST,
        GENERALIST_TYPES,
        "Act 1: sparse vs dense reward (300 shared seeds)",
        108,
        "14_act1_sparse_comparison.png",
        "Same decks/encounters per seed. Labels omitted at ~100%. "
        "Source: models/act1_sparse_summary.csv.",
    )

    bosses = read_summary(ROOT / "models/act1_boss_sparse_summary.csv")
    plot(
        PLOTS / "15_act1_boss_sparse_comparison.png",
        bosses,
        BOSSES,
        BOSS_TYPES,
        "Act 1 bosses: sparse vs dense reward and boss-only training "
        "(100 fights per boss)",
        10,
        "15_act1_boss_sparse_comparison.png",
        "Same 100 seeds per boss. Source: models/act1_boss_sparse_summary.csv.",
    )


if __name__ == "__main__":
    main()
