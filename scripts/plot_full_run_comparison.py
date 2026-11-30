"""Generate additional full-run comparison plots (NN vs heuristics)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "plots"
GREEN = "#2E7D32"
LIGHT_GREEN = "#A5D6A7"
ORANGE = "#EF6C00"
LIGHT_ORANGE = "#FFCC80"
BLUE = "#1565C0"
PURPLE = "#6A1B9A"
GRAY = "#616161"
DARK = "#212121"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)

POLICIES = [
    "NN fight + NN pick",
    "Attack-first fight + NN pick",
    "Block-first fight + NN pick",
    "Block-no-waste fight + NN pick",
    "NN fight + random pick",
    "Attack-first fight + random pick",
]
SHORT = [
    "NN\n+NN pick",
    "Attack\n+NN pick",
    "Block\n+NN pick",
    "No-waste\n+NN pick",
    "NN\n+random",
    "Attack\n+random",
]
COLORS = [GREEN, ORANGE, BLUE, PURPLE, LIGHT_GREEN, LIGHT_ORANGE]
HATCHES = [None, None, None, None, "//", "//"]


def _read_summary() -> dict[str, dict[str, float]]:
    path = ROOT / "models/full_run_summary.csv"
    return {
        row["policy"]: {k: float(v) for k, v in row.items() if k != "policy"}
        for row in csv.DictReader(path.open())
    }


def _read_episodes() -> dict[str, list[dict[str, float]]]:
    path = ROOT / "models/full_run_comparison.csv"
    data: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in csv.DictReader(path.open()):
        data[row["policy"]].append(
            {
                "seed": int(row["seed"]),
                "floor": float(row["floor"]),
                "boss": float(row["boss_reached"]),
                "return": float(row["return"]),
                "decisions": float(row["decisions"]),
                "won": float(row["won"]),
            }
        )
    return data


def _save(fig: plt.Figure, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _labels(ax, bars, fmt: str, offset: float = 0.2, fontsize: float = 8) -> None:
    for bar in bars:
        height = bar.get_height()
        if abs(height) < 1e-12:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                offset,
                fmt.format(height),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
            )
            continue
        va = "bottom" if height >= 0 else "top"
        y = height + offset if height >= 0 else height - offset
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(height),
            ha="center",
            va=va,
            fontsize=fontsize,
            fontweight="bold",
        )


def plot_full_run_metrics() -> Path:
    summary = _read_summary()
    panels = (
        ("mean_floor", "Mean floor reached", "{:.2f}", None),
        ("boss_reach_rate", "Boss reach rate", "{:.0f}%", (0, 10)),
        ("mean_return", "Mean episode return", "{:.1f}", None),
        ("mean_decisions", "Mean decisions", "{:.1f}", None),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    x = np.arange(len(POLICIES))
    for ax, (key, title, fmt, ylim) in zip(axes.flat, panels):
        values = [
            summary[p][key] * (100 if key == "boss_reach_rate" else 1)
            for p in POLICIES
        ]
        bars = ax.bar(x, values, color=COLORS, width=0.62)
        for bar, hatch in zip(bars, HATCHES):
            if hatch:
                bar.set_hatch(hatch)
                bar.set_edgecolor(GRAY)
        _labels(
            ax,
            bars,
            fmt=fmt,
            offset=0.15 if key == "mean_floor" else (1.2 if key in {"mean_return", "mean_decisions"} else 0.15),
            fontsize=7.5,
        )
        ax.set_xticks(x, SHORT, fontsize=7)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if key == "mean_return":
            ax.axhline(0, color=DARK, linewidth=0.8)
    fig.suptitle(
        "Full runs: frozen NN combat vs combat heuristics (50 shared seeds)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.text(
        0.5,
        0.0,
        "Same metagame selector (1k model) for the first four bars; last two use "
        "random non-combat choices. Hatching marks random selection. "
        "Source: models/full_run_summary.csv.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "08_full_run_metrics.png")


def plot_full_run_floors() -> Path:
    episodes = _read_episodes()
    fig, ax = plt.subplots(figsize=(12, 5))
    rng = np.random.default_rng(7)
    for index, policy in enumerate(POLICIES):
        floors = np.array([row["floor"] for row in episodes[policy]])
        box = ax.boxplot(
            floors,
            positions=[index + 1],
            widths=0.55,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": DARK},
            medianprops={"color": DARK},
            whiskerprops={"color": GRAY},
            capprops={"color": GRAY},
        )
        patch = box["boxes"][0]
        patch.set_facecolor(COLORS[index])
        patch.set_alpha(0.75)
        if HATCHES[index]:
            patch.set_hatch(HATCHES[index])
            patch.set_edgecolor(GRAY)
        jitter = rng.normal(0, 0.06, size=len(floors))
        ax.scatter(
            index + 1 + jitter,
            floors,
            s=10,
            color=DARK,
            alpha=0.35,
            zorder=3,
        )
    ax.set_xticks(range(1, len(POLICIES) + 1), SHORT, fontsize=7.5)
    ax.set_ylabel("Floors reached")
    ax.set_title("Full-run floor distribution (50 shared seeds)")
    fig.text(
        0.5,
        -0.06,
        "Boxes: median/IQR; white marker: mean; dots: individual runs. "
        "Source: models/full_run_comparison.csv.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "09_full_run_floor_distribution.png")


def plot_full_run_paired() -> Path:
    episodes = _read_episodes()
    nn = {row["seed"]: row["floor"] for row in episodes["NN fight + NN pick"]}
    heuristic = {
        row["seed"]: row["floor"]
        for row in episodes["Block-no-waste fight + NN pick"]
    }
    seeds = sorted(nn)
    x = np.array([nn[s] for s in seeds])
    y = np.array([heuristic[s] for s in seeds])
    nn_better = int(np.sum(x > y))
    ties = int(np.sum(x == y))
    heur_better = int(np.sum(x < y))
    mean_diff = float(np.mean(x - y))

    rng = np.random.default_rng(11)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        x + rng.normal(0, 0.08, size=len(x)),
        y + rng.normal(0, 0.08, size=len(y)),
        s=28,
        color=BLUE,
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
    )
    limit = max(x.max(), y.max()) + 1
    ax.plot([0, limit], [0, limit], color=GRAY, linestyle="--", linewidth=1.2)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("NN fight: floors reached")
    ax.set_ylabel("Block-no-waste fight: floors reached")
    ax.set_title("Paired per-seed comparison: NN vs strongest heuristic")
    ax.text(
        0.03,
        0.97,
        f"NN better: {nn_better}\nTie: {ties}\nHeuristic better: {heur_better}\n"
        f"Mean floor diff: {mean_diff:+.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": GRAY, "alpha": 0.9},
    )
    fig.text(
        0.5,
        -0.04,
        "Both policies use the same 1k metagame selector and the same 50 seeds. "
        "Source: models/full_run_comparison.csv.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "10_full_run_paired_nn_vs_heuristic.png")


def main() -> None:
    plot_full_run_metrics()
    plot_full_run_floors()
    plot_full_run_paired()


if __name__ == "__main__":
    main()
