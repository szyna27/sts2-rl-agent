"""Generate summary plots for the current combat and metagame training state."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

GREEN = "#2E7D32"
RED = "#C62828"
BLUE = "#1565C0"
LIGHT_BLUE = "#64B5F6"
ORANGE = "#EF6C00"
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

# Final state from docs/TRAINING_REPORT.md (2026-11-30), 100 fixed games per
# stage and 50 shared seeds for the metagame models.
COMBAT_STAGES = {
    "labels": ["Acts 1/4", "Act 2", "Act 3"],
    "win_rate": [83.0, 57.0, 20.0],
    "target": [65, 55, 45],
}
ACT3_STRATIFIED = {
    "types": ["Weak", "Normal", "Elite", "Boss"],
    "buckets": ["<=15", "16-26", "27+"],
    "values": {
        "Weak": [0.65, 0.75, np.nan],
        "Normal": [0.32, 0.20, 0.04],
        "Elite": [0.00, 0.00, 0.00],
        "Boss": [0.00, 0.00, 0.00],
    },
    "counts": {
        "Weak": [31, 4, 0],
        "Normal": [37, 40, 26],
        "Elite": [11, 14, 10],
        "Boss": [4, 7, 16],
    },
}
FIXED_VS_MIXED = {
    "labels": ["Act 2", "Act 3"],
    "series": {
        "Mixed decks": [57.0, 20.0],
        "Fixed #1": [37.0, 15.0],
        "Fixed #2": [56.0, 14.0],
        "Fixed #3": [69.0, 22.0],
    },
}
METAGAME = {
    "labels": ["1k model", "5k model", "Random"],
    "mean_floor": [14.08, 11.24, 10.40],
    "mean_return": [-33.52, -38.16, -39.00],
    "boss_reach": [2.0, 0.0, 0.0],
    "mean_decisions": [34.8, 26.5, 23.9],
}


def _save(fig: plt.Figure, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _bar_labels(
    ax,
    bars,
    fmt: str = "{:.0f}%",
    offset: float = 1.5,
    fontsize: float = 9,
    skip_above: float | None = None,
) -> None:
    for bar in bars:
        height = bar.get_height()
        if height is None or np.isnan(height):
            continue
        if skip_above is not None and height >= skip_above:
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


def plot_combat_stages() -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.3))
    colors = [GREEN, GREEN, RED]
    bars = ax.bar(
        COMBAT_STAGES["labels"],
        COMBAT_STAGES["win_rate"],
        color=colors,
        width=0.55,
    )
    _bar_labels(ax, bars)
    for i, target in enumerate(COMBAT_STAGES["target"]):
        ax.hlines(target, i - 0.33, i + 0.33, color=DARK, linewidth=2.2, zorder=3)
        ax.text(
            i + 0.36,
            target,
            f"target {target}%",
            va="center",
            fontsize=8.5,
            color=DARK,
        )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win rate (%)")
    ax.set_title("Combat policy: curriculum stage win rates")
    fig.text(
        0.5,
        -0.02,
        "100 fixed games per stage; randomized training decks. "
        "Source: docs/TRAINING_REPORT.md (2026-11-30).",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "01_combat_stages.png")


def plot_act3_stratified() -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(ACT3_STRATIFIED["types"]))
    width = 0.26
    bucket_colors = [LIGHT_BLUE, BLUE, "#0D47A1"]
    for offset, bucket, color in zip(
        (-width, 0, width), ACT3_STRATIFIED["buckets"], bucket_colors
    ):
        values = [
            ACT3_STRATIFIED["values"][t][
                ACT3_STRATIFIED["buckets"].index(bucket)
            ]
            * 100
            for t in ACT3_STRATIFIED["types"]
        ]
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=color,
            label=bucket,
        )
        _bar_labels(ax, bars, fmt="{:.0f}%", offset=1.0)
    ax.set_xticks(x, ACT3_STRATIFIED["types"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win rate (%)")
    ax.set_title("Act 3: win rate by encounter type and deck size (200 games)")
    ax.legend(title="Deck size", ncol=3, loc="upper right", framealpha=0.9)
    fig.text(
        0.5,
        -0.06,
        "Sample sizes (<=15 / 16-26 / 27+): weak 31/4/0, normal 37/40/26, "
        "elite 11/14/10, boss 4/7/16.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "02_combat_act3_stratified.png")


def plot_fixed_vs_mixed() -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(FIXED_VS_MIXED["labels"]))
    width = 0.18
    colors = [GRAY, LIGHT_BLUE, BLUE, "#0D47A1"]
    for index, (name, values) in enumerate(FIXED_VS_MIXED["series"].items()):
        offset = (index - 1.5) * width
        bars = ax.bar(x + offset, values, width=width, color=colors[index], label=name)
        _bar_labels(ax, bars, fmt="{:.0f}%", offset=1.0)
    ax.set_xticks(x, FIXED_VS_MIXED["labels"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win rate (%)")
    ax.set_title("Fixed medium decks vs the mixed-deck training distribution")
    ax.legend(title="Deck setup", ncol=4, loc="upper right", framealpha=0.9)
    fig.text(
        0.5,
        -0.03,
        "100 fixed games per deck; weak encounters still use the small-deck "
        "profile. Mixed-deck means: Act 2 57%, Act 3 20%.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "03_combat_fixed_vs_mixed.png")


def plot_metagame_eval() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    colors = [GREEN, ORANGE, GRAY]
    panels = (
        ("mean_floor", "Mean floor reached", "{:.1f}", None),
        ("mean_return", "Mean episode return", "{:.1f}", None),
        ("boss_reach", "Boss reach rate", "{:.0f}%", (0, 5)),
        ("mean_decisions", "Mean metagame decisions", "{:.1f}", None),
    )
    for ax, (key, title, fmt, ylim) in zip(axes.flat, panels):
        values = METAGAME[key]
        bars = ax.bar(METAGAME["labels"], values, color=colors, width=0.55)
        _bar_labels(
            ax,
            bars,
            fmt=fmt,
            offset=0.4 if key == "mean_floor" else (1.5 if key == "mean_return" else 0.15),
        )
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.tick_params(axis="x", labelsize=9)
        if key == "mean_return":
            ax.axhline(0, color=DARK, linewidth=0.8)
    fig.suptitle(
        "Metagame selection policies: 1k vs 5k vs random (50 shared seeds)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.text(
        0.5,
        0.0,
        "Frozen combat policy; win rate is 0% for all three policies. "
        "Source: docs/TRAINING_REPORT.md.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "04_metagame_eval.png")


def _read_training_curve(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = [r for r in csv.DictReader(path.open()) if r["split"] == "train"]
    episodes = np.arange(1, len(rows) + 1)
    returns = np.array([float(r["return"]) for r in rows])
    decisions = np.array([int(r["decisions"]) for r in rows])
    return episodes, returns, decisions


def _rolling_stats(
    values: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    return (
        windows.mean(axis=1),
        np.percentile(windows, 25, axis=1),
        np.percentile(windows, 75, axis=1),
    )


def plot_metagame_training() -> Path:
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    series = (
        ("1k run", ROOT / "models/metagame_state_value_1k.csv", GREEN, "-"),
        ("5k run", ROOT / "models/metagame_state_value_5k.csv", ORANGE, "--"),
    )
    for label, path, color, linestyle in series:
        episodes, returns, decisions = _read_training_curve(path)
        window = 100
        mean, q25, q75 = _rolling_stats(returns, window)
        dmean, dq25, dq75 = _rolling_stats(decisions, window)
        x = episodes[window - 1 :]
        axes[0].fill_between(x, q25, q75, color=color, alpha=0.10, linewidth=0)
        axes[0].plot(
            x,
            mean,
            color=color,
            linestyle=linestyle,
            linewidth=1.9,
            label=f"{label} ({window}-episode mean, IQR band)",
        )
        axes[1].fill_between(x, dq25, dq75, color=color, alpha=0.10, linewidth=0)
        axes[1].plot(
            x,
            dmean,
            color=color,
            linestyle=linestyle,
            linewidth=1.9,
        )
    axes[0].axvline(1000, color=GRAY, linestyle=":", linewidth=1.2)
    axes[0].text(
        1020,
        axes[0].get_ylim()[0] + 0.5,
        "1k checkpoint",
        fontsize=8,
        color=GRAY,
    )
    axes[0].set_ylabel("Episode return")
    axes[0].set_title("Metagame training: longer run degrades after ~1-2k episodes")
    axes[0].legend(loc="lower right", fontsize=8, framealpha=0.9)
    axes[1].set_ylabel("Decisions")
    axes[1].set_xlabel("Episode")
    fig.text(
        0.5,
        -0.02,
        "Frozen combat policy; 1k and 5k runs share the same seed and reward. "
        "Lines: 100-episode mean; bands: 25-75th percentile. "
        "Source: models/metagame_state_value_1k.csv / _5k.csv.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "05_metagame_training.png")


def plot_combat_history() -> Path:
    stage_files = defaultdict(list)
    for path in sorted(
        (ROOT / "models/combat_maskable_ppo_ironclad_logs").glob(
            "*/acts-*/evaluations.csv"
        )
    ):
        stage = path.parent.name
        for row in csv.DictReader(path.open()):
            stage_files[stage].append(
                (int(row["timesteps"]), float(row["win_rate"]) * 100)
            )
    finals = {"acts-1-4": 83.0, "acts-2": 57.0, "acts-3": 20.0}
    labels = {"acts-1-4": "Acts 1/4", "acts-2": "Act 2", "acts-3": "Act 3"}
    colors = {"acts-1-4": BLUE, "acts-2": GREEN, "acts-3": RED}

    fig, ax = plt.subplots(figsize=(10, 4.6))
    for stage in ("acts-1-4", "acts-2", "acts-3"):
        rows = sorted(stage_files[stage])
        deduped: dict[int, float] = {}
        for step, win in rows:
            deduped[step] = win
        steps = np.array(sorted(deduped))
        wins = np.array([deduped[s] for s in steps])
        ax.plot(
            steps / 1000,
            wins,
            marker="o",
            markersize=3.2,
            linewidth=1.1,
            color=colors[stage],
            label=f"{labels[stage]} (32-game eval)",
        )
        ax.hlines(
            finals[stage],
            steps.min() / 1000,
            steps.max() / 1000,
            color=colors[stage],
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
        )
        ax.text(
            steps.max() / 1000 + 8,
            finals[stage],
            f"{finals[stage]:.0f}% final",
            va="center",
            fontsize=8,
            color=colors[stage],
        )
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Win rate (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 1180)
    ax.set_title("Combat training history: periodic and final win rates")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        plt.Line2D([0], [0], color=DARK, linestyle="--", linewidth=1.4)
    )
    labels.append("final 100-game eval")
    ax.legend(handles, labels, loc="center right", fontsize=8, framealpha=0.9)
    fig.text(
        0.5,
        -0.03,
        "Lines: 32-game periodic evaluations from the training logs; dashed: "
        "final 100-game evaluation. Source: models/combat_maskable_ppo_ironclad_logs.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "06_combat_training_history.png")


def _read_act1_heuristics() -> dict[str, dict[str, tuple[int, float]]]:
    path = ROOT / "models/act1_heuristic_comparison.csv"
    data: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)
    for row in csv.DictReader(path.open()):
        data[row["policy"]][row["encounter_type"]] = (
            int(row["n"]),
            float(row["win_rate"]),
        )
    return data


def plot_act1_heuristics() -> Path:
    data = _read_act1_heuristics()
    types = ["overall", "weak", "normal", "elite", "boss"]
    labels = ["Overall", "Weak", "Normal", "Elite", "Boss"]
    policies = [
        ("model", "Trained model", BLUE),
        ("attack_first", "Attack first", ORANGE),
        ("block_first", "Block first", GREEN),
        ("block_without_wasting", "Block without wasting", "#6A1B9A"),
    ]
    x = np.arange(len(types))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for index, (key, label, color) in enumerate(policies):
        values = [data[key][t][1] * 100 for t in types]
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width=width,
            color=color,
            label=label,
        )
        _bar_labels(
            ax, bars, fmt="{:.0f}%", offset=0.8, fontsize=7.5, skip_above=99.5
        )
    sample_sizes = [data["model"][t][0] for t in types]
    ax.set_xticks(x, [f"{label}\n(n={n})" for label, n in zip(labels, sample_sizes)])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Win rate (%)")
    ax.set_title(
        "Act 1: trained model vs combat heuristics (200 shared seeds)", pad=30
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
        -0.06,
        "Same generated deck and encounter per seed for every policy. "
        "Source: models/act1_heuristic_comparison.csv.",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    return _save(fig, "07_act1_heuristic_comparison.png")


def make_dashboard(paths: list[Path]) -> Path:
    images = [mpimg.imread(path) for path in paths]
    fig, axes = plt.subplots(4, 2, figsize=(16, 19))
    for ax, image, path in zip(axes.flat, images, paths):
        ax.imshow(image)
        ax.axis("off")
    for ax in axes.flat[len(images) :]:
        ax.axis("off")
    fig.suptitle(
        "STS2 RL agent - current training results (2026-11-30)",
        fontsize=18,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, "00_training_report_dashboard.png")


def main() -> None:
    paths = [
        plot_combat_stages(),
        plot_act3_stratified(),
        plot_fixed_vs_mixed(),
        plot_act1_heuristics(),
        plot_metagame_eval(),
        plot_metagame_training(),
        plot_combat_history(),
    ]
    make_dashboard(paths)


if __name__ == "__main__":
    main()
