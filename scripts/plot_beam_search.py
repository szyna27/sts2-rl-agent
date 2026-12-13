"""Generate publication-quality Beam Search plots for the project report.

Reads the committed CSV artifacts from ``models/`` and writes three figures to
``docs/plots/`` matching the visual style of ``plot_training_report.py``:

- ``17_beam_search_width_sensitivity.png``: beam width sensitivity & Pareto tradeoff
- ``18_beam_search_combat_comparison.png``: Act 1 & Act 3 combat vs heuristics and PPO
- ``19_beam_search_full_run_comparison.png``: full 3-act runs (50 seeds, no potions)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
PLOTS = ROOT / "docs" / "plots"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    }
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_width_sensitivity() -> Path | None:
    src = MODELS / "beam_search_width_sweep.csv"
    if not src.exists():
        print(f"Skipping width sensitivity plot (missing {src})")
        return None

    rows = _read_csv(src)
    widths = [int(r["policy"].split("_w")[-1]) for r in rows]
    win_pct = [float(r["win_rate"]) * 100.0 for r in rows]
    ci_lo = [max(0.0, float(r["win_rate"]) * 100.0 - float(r["ci_low"]) * 100.0) for r in rows]
    ci_hi = [max(0.0, float(r["ci_high"]) * 100.0 - float(r["win_rate"]) * 100.0) for r in rows]
    hp_lost = [float(r["mean_hp_lost"]) for r in rows]
    ms = [float(r["ms_per_fight"]) for r in rows]
    n_games = int(rows[0]["n"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: Win% with 95% CI + Mean HP lost on twin axis
    x = np.arange(len(widths))
    bars = ax1.bar(
        x,
        win_pct,
        width=0.52,
        color=["#90CAF9", "#42A5F5", "#1B5E20", "#1565C0"][: len(widths)],
        yerr=[ci_lo, ci_hi],
        capsize=4,
        ecolor="#263238",
        label="Win rate (95% Wilson CI)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"w={w}" for w in widths])
    ax1.set_ylabel("Boss win rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("Sensitivity to beam width (Act 1 strong-deck bosses)")
    for bar, val, hi in zip(bars, win_pct, ci_hi):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + hi + 2.2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    ax1_r.plot(
        x,
        hp_lost,
        color="#D84315",
        marker="o",
        linewidth=2.0,
        label="Mean HP lost",
    )
    ax1_r.set_ylabel("Mean HP lost", color="#D84315")
    ax1_r.tick_params(axis="y", labelcolor="#D84315")
    ax1_r.set_ylim(0, max(hp_lost) * 1.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, fontsize=8.5)

    # Right: Pareto frontier (quality vs compute cost)
    ax2.plot(ms, win_pct, color="#1565C0", linewidth=2.0, linestyle="--", alpha=0.7)
    for w, t, p in zip(widths, ms, win_pct):
        color = "#1B5E20" if w == 8 else "#1565C0"
        size = 110 if w == 8 else 70
        ax2.scatter([t], [p], color=color, s=size, zorder=5)
        offset_y = -26 if w == 16 else 8
        offset_x = -12 if w == 16 else 0
        tag = f"w={w} (sweet spot)" if w == 8 else f"w={w}"
        ax2.annotate(
            f"{tag}\n{p:.0f}%, {t:.0f} ms",
            xy=(t, p),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold" if w == 8 else "normal",
            color=color,
        )
    ax2.set_xlabel("Mean runtime per fight (ms)")
    ax2.set_ylabel("Boss win rate (%)")
    ax2.set_ylim(55, 108)
    ax2.set_xlim(0, max(ms) * 1.18)
    ax2.set_title("Quality vs. computational cost (Pareto tradeoff)")

    fig.suptitle(
        f"1-turn Beam Search: beam-width sensitivity ({n_games} shared seeds, no potions)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Source: models/beam_search_width_sweep.csv (Act 1 bosses, curated 18-card upgraded deck + 4 relics).",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = PLOTS / "17_beam_search_width_sensitivity.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def plot_combat_comparison() -> Path | None:
    act1_src = MODELS / "beam_search_act1_fullrun.csv"
    act3_src = MODELS / "beam_search_act3_fullrun.csv"
    ppo_src = MODELS / "act1_fullrun_comparison.csv"
    if not (act1_src.exists() and act3_src.exists()):
        print("Skipping combat comparison plot (missing Act 1 or Act 3 CSV)")
        return None

    act1_rows = _read_csv(act1_src)
    act3_rows = _read_csv(act3_src)
    ppo_rows = _read_csv(ppo_src) if ppo_src.exists() else []

    types = ["weak", "normal", "elite", "boss"]
    type_labels = ["Weak", "Normal", "Elite", "Boss"]

    def _lookup(rows: list[dict[str, str]], policy: str, etype: str) -> float:
        for r in rows:
            if r["policy"] == policy and r["encounter_type"] == etype:
                return float(r["win_rate"]) * 100.0
        return 0.0

    ppo_map: dict[str, float] = {}
    for r in ppo_rows:
        if "sparse_full.zip" in r.get("model", ""):
            ppo_map[r["encounter_type"]] = float(r["win_rate"]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    x = np.arange(len(types))

    # Left: Act 1 full_run
    act1_series = [
        ("Attack first", [_lookup(act1_rows, "attack_first", t) for t in types], "#EF6C00"),
        ("Block no-waste", [_lookup(act1_rows, "block_without_wasting", t) for t in types], "#8E24AA"),
    ]
    if ppo_map:
        act1_series.append(
            ("PPO sparse full (ref, n=100)", [ppo_map.get(t, 0.0) for t in types], "#1565C0")
        )
    act1_series.append(
        ("Beam Search w=10", [_lookup(act1_rows, "beam_search_w10", t) for t in types], "#1B5E20")
    )

    w1 = 0.76 / len(act1_series)
    for idx, (label, vals, color) in enumerate(act1_series):
        offset = (idx - (len(act1_series) - 1) / 2.0) * w1
        bars = ax1.bar(x + offset, vals, width=w1, color=color, label=label)
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.8,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold" if "Beam" in label else "normal",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(type_labels)
    ax1.set_ylabel("Win rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("Act 1 (full-run profile, generated decks)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    # Right: Act 3 full_run
    act3_series = [
        ("Attack first", [_lookup(act3_rows, "attack_first", t) for t in types], "#EF6C00"),
        ("Block first", [_lookup(act3_rows, "block_first", t) for t in types], "#00897B"),
        ("Block no-waste", [_lookup(act3_rows, "block_without_wasting", t) for t in types], "#8E24AA"),
        ("Beam Search w=10", [_lookup(act3_rows, "beam_search_w10", t) for t in types], "#1B5E20"),
    ]
    w2 = 0.76 / len(act3_series)
    for idx, (label, vals, color) in enumerate(act3_series):
        offset = (idx - (len(act3_series) - 1) / 2.0) * w2
        bars = ax2.bar(x + offset, vals, width=w2, color=color, label=label)
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if "Beam" in label else "normal",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(type_labels)
    ax2.set_title("Act 3 (full-run profile, generated decks)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)

    fig.suptitle(
        "Single-combat comparison: heuristics vs. PPO vs. 1-turn Beam Search (no potions)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Sources: models/beam_search_act1_fullrun.csv (n=30/type), models/act1_fullrun_comparison.csv (n=100/type), models/beam_search_act3_fullrun.csv (n=25/type).",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = PLOTS / "18_beam_search_combat_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def plot_full_run_comparison() -> Path | None:
    """Compare full 3-act runs: PPO combat vs Beam Search combat with PPO or random metagame."""
    beam_eval_src = MODELS / "metagame_eval_beam_combat.csv"
    if not beam_eval_src.exists():
        print(
            f"Skipping full-run hybrid plot (missing {beam_eval_src}; "
            "run evaluate_metagame_ppo.py --combat-beam-search first)"
        )
        return None

    def _agg_per_run(rows: list[dict[str, str]]) -> dict[str, float]:
        n = len(rows)
        return {
            "mean_floor": sum(float(r["floor"]) for r in rows) / n,
            "act1_pct": 100.0 * sum(1 for r in rows if int(r["floor"]) > 16) / n,
            "boss_pct": 100.0 * sum(int(r["boss_reached"]) for r in rows) / n,
            "mean_return": sum(float(r["return"]) for r in rows) / n,
            "n": float(n),
        }

    beam_rows = _read_csv(beam_eval_src)
    by_policy: dict[str, list[dict[str, str]]] = {}
    for row in beam_rows:
        by_policy.setdefault(row["policy"], []).append(row)

    entries: list[tuple[str, float, float, float, float, str, str]] = []

    # Optional reference baselines from earlier PPO combat runs (100 seeds)
    sparse_src = MODELS / "metagame_eval_sparse_combat_100.csv"
    if sparse_src.exists():
        sparse_rows = _read_csv(sparse_src)
        rand_rows = [r for r in sparse_rows if r["policy"] == "random"]
        if rand_rows:
            m = _agg_per_run(rand_rows)
            entries.append(
                (
                    f"PPO combat\n+ random (n={int(m['n'])})",
                    m["mean_floor"],
                    m["act1_pct"],
                    m["boss_pct"],
                    m["mean_return"],
                    "#9E9E9E",
                    "//",
                )
            )

    ppo_summary = MODELS / "metagame_sweep_holdout_100.csv"
    ppo_runs = MODELS / "metagame_sweep_holdout_runs_100.csv"
    if ppo_summary.exists() and ppo_runs.exists():
        target_ckpt = "metagame_ppo_sparse_combat_curve_step33000.zip"
        s_row = next(
            (r for r in _read_csv(ppo_summary) if r["checkpoint"] == target_ckpt),
            None,
        )
        run_rows = [r for r in _read_csv(ppo_runs) if r["checkpoint"] == target_ckpt]
        if s_row is not None and run_rows:
            act1_pct = 100.0 * sum(1 for r in run_rows if int(r["floor"]) > 16) / len(run_rows)
            entries.append(
                (
                    f"PPO combat\n+ PPO meta (n={len(run_rows)})",
                    float(s_row["mean_floor"]),
                    act1_pct,
                    float(s_row["boss_reach_rate"]) * 100.0,
                    float(s_row["mean_return"]),
                    "#1565C0",
                    "",
                )
            )

    if "random" in by_policy:
        m = _agg_per_run(by_policy["random"])
        entries.append(
            (
                f"Beam Search\n+ random (n={int(m['n'])})",
                m["mean_floor"],
                m["act1_pct"],
                m["boss_pct"],
                m["mean_return"],
                "#66BB6A",
                "//",
            )
        )

    for label, rows in by_policy.items():
        if label == "random":
            continue
        m = _agg_per_run(rows)
        entries.append(
            (
                f"Beam Search\n+ PPO meta (n={int(m['n'])})",
                m["mean_floor"],
                m["act1_pct"],
                m["boss_pct"],
                m["mean_return"],
                "#1B5E20",
                "",
            )
        )

    labels = [e[0] for e in entries]
    floors = [e[1] for e in entries]
    act1s = [e[2] for e in entries]
    bosses = [e[3] for e in entries]
    returns = [e[4] for e in entries]
    colors = [e[5] for e in entries]
    hatches = [e[6] for e in entries]
    x = np.arange(len(entries))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2))
    panels = [
        (axes[0, 0], floors, "Mean floor reached", "{:.2f}", (0, max(floors) * 1.18)),
        (axes[0, 1], act1s, "Act 1 completion rate (floor > 16, %)", "{:.1f}%", (0, max(max(act1s), 10.0) * 1.25)),
        (axes[1, 0], bosses, "Act 1 boss reach rate (%)", "{:.0f}%", (0, 100)),
        (axes[1, 1], returns, "Mean episode return (higher is better)", "{:.1f}", (min(returns) * 1.18, max(0.0, max(returns) * 1.2))),
    ]

    for ax, vals, title, fmt, ylim in panels:
        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor="#263238", linewidth=0.6)
        for bar, hatch in zip(bars, hatches):
            if hatch:
                bar.set_hatch(hatch)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        for bar, val in zip(bars, vals):
            y_pos = val + (ylim[1] - ylim[0]) * 0.025 if val >= 0 else val - (ylim[1] - ylim[0]) * 0.055
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                fmt.format(val),
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=9.0,
                fontweight="bold",
            )

    fig.suptitle(
        "Full 3-act runs: PPO combat vs. hybrid Beam Search combat + MaskablePPO metagame",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Sources: models/metagame_eval_beam_combat.csv, models/metagame_eval_sparse_combat_100.csv, models/metagame_sweep_holdout_100.csv. Hatched bars = random non-combat.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = PLOTS / "19_beam_search_full_run_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")
    return out


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_width_sensitivity()
    plot_combat_comparison()
    plot_full_run_comparison()


if __name__ == "__main__":
    main()
