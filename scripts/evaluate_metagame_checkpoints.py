"""Evaluate a curve of saved metagame PPO checkpoints on shared seeds.

Used for the checkpoint-curve analysis: every periodic checkpoint is scored
on the same fixed seed set so the learning curve can be compared without the
best-checkpoint selection bias.
"""

from __future__ import annotations

import argparse
import csv
import glob
import logging
import re
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.metagame_env import (
    CombatPolicySpec,
    build_combat_policy,
    evaluate_metagame_policy,
)
from sts2_env.metagame_observation import MetagameObservationEncoder
from sts2_env.metagame_ppo import MetagameActorCriticPolicy  # noqa: F401 (unpickling)
from sts2_env.metagame_reward import MetagameRunRewardConfig

_FIELDS = (
    "checkpoint",
    "timesteps",
    "episodes",
    "win_rate",
    "mean_return",
    "mean_floor",
    "floor_ci_low",
    "floor_ci_high",
    "boss_reach_rate",
    "mean_decisions",
)
_TIMESTEP_PATTERN = re.compile(r"_step(\d+)\.zip$")
_PER_RUN_FIELDS = (
    "checkpoint",
    "timesteps",
    "seed",
    "floor",
    "act",
    "boss_reached",
    "return",
    "decisions",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved metagame PPO checkpoints on shared seeds."
    )
    combat = parser.add_mutually_exclusive_group(required=True)
    combat.add_argument(
        "--combat-model",
        help="Path to a trained MaskablePPO combat model archive.",
    )
    combat.add_argument(
        "--combat-heuristic",
        choices=("attack_first", "block_first", "block_without_wasting"),
        help="Use a fixed combat heuristic instead of a trained combat model.",
    )
    combat.add_argument(
        "--combat-beam-search",
        action="store_true",
        help="Use 1-turn Beam Search to resolve combat encounters.",
    )
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--beam-max-depth", type=int, default=8)
    parser.add_argument("--beam-max-expansions", type=int, default=60)
    parser.add_argument(
        "--beam-use-potions",
        action="store_true",
        help="Allow Beam Search to consider potion actions during combat.",
    )
    parser.add_argument(
        "--combat-device",
        default="cpu",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Checkpoint archives (shell globs are fine).",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20361112)
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--max-decisions", type=int, default=2_000)
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    parser.add_argument("--output", type=Path, help="Optional CSV output path.")
    parser.add_argument(
        "--per-run-output",
        type=Path,
        help="Optional per-run CSV path (checkpoint/seed/floors/...) for paired analysis.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")

    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "Install RL dependencies with `uv sync --extra rl`."
        ) from exc

    spec = CombatPolicySpec(
        model_path=args.combat_model,
        heuristic=args.combat_heuristic,
        beam_search=args.combat_beam_search,
        beam_width=args.beam_width,
        beam_max_depth=args.beam_max_depth,
        beam_max_expansions=args.beam_max_expansions,
        beam_use_potions=args.beam_use_potions,
        device=args.combat_device,
    )
    combat_policy = build_combat_policy(spec)
    reward_config = MetagameRunRewardConfig()
    encoder = MetagameObservationEncoder()
    seeds = tuple(args.seed + index for index in range(args.episodes))
    rng = np.random.default_rng(args.seed)

    checkpoints = sorted(
        (Path(path) for path in _expand_checkpoints(args.checkpoints)),
        key=_checkpoint_timesteps,
    )
    if not checkpoints:
        parser.error("no checkpoints matched --checkpoints")
    rows: list[dict[str, object]] = []
    per_run_rows: list[dict[str, object]] = []
    for path in checkpoints:
        model = MaskablePPO.load(path, device=args.combat_device)
        evaluation = evaluate_metagame_policy(
            model=model,
            seeds=seeds,
            combat_policy=combat_policy,
            observation_encoder=encoder,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
        )
        floors = np.asarray(evaluation.floors_reached, dtype=np.float64)
        samples = rng.integers(
            0, len(floors), size=(args.bootstrap_samples, len(floors))
        )
        low, high = np.percentile(floors[samples].mean(axis=1), [2.5, 97.5])
        metrics = evaluation.metrics()
        row = {
            "checkpoint": path.name,
            "timesteps": _checkpoint_timesteps(path),
            "episodes": int(metrics["episodes"]),
            "win_rate": f"{metrics['win_rate']:.4f}",
            "mean_return": f"{metrics['mean_return']:.3f}",
            "mean_floor": f"{metrics['mean_floor']:.3f}",
            "floor_ci_low": f"{low:.3f}",
            "floor_ci_high": f"{high:.3f}",
            "boss_reach_rate": f"{metrics['boss_reach_rate']:.4f}",
            "mean_decisions": f"{metrics['mean_decisions']:.2f}",
        }
        rows.append(row)
        if args.per_run_output is not None:
            for index, episode_seed in enumerate(evaluation.seeds):
                per_run_rows.append(
                    {
                        "checkpoint": path.name,
                        "timesteps": row["timesteps"],
                        "seed": episode_seed,
                        "floor": evaluation.floors_reached[index],
                        "act": evaluation.act_indices[index],
                        "boss_reached": int(evaluation.boss_reached[index]),
                        "return": f"{evaluation.episode_returns[index]:.3f}",
                        "decisions": evaluation.decision_counts[index],
                    }
                )
        logging.info(
            "%7d steps: mean_floor=%.2f [%.2f, %.2f] boss_reach=%.1f%% "
            "return=%.1f decisions=%.1f",
            row["timesteps"],
            metrics["mean_floor"],
            low,
            high,
            100 * metrics["boss_reach_rate"],
            metrics["mean_return"],
            metrics["mean_decisions"],
        )

    print(
        f"{'checkpoint':>40} {'timesteps':>10} {'mean_floor':>10} "
        f"{'95% CI':>16} {'boss_reach':>10} {'return':>8} {'decisions':>9}"
    )
    for row in rows:
        print(
            f"{row['checkpoint']:>40} {row['timesteps']:>10} "
            f"{row['mean_floor']:>10} "
            f"[{row['floor_ci_low']:>6}, {row['floor_ci_high']:>6}] "
            f"{row['boss_reach_rate']:>10} {row['mean_return']:>8} "
            f"{row['mean_decisions']:>9}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        logging.info("wrote checkpoint curve to %s", args.output)
    if args.per_run_output is not None:
        args.per_run_output.parent.mkdir(parents=True, exist_ok=True)
        with args.per_run_output.open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=_PER_RUN_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(per_run_rows)
        logging.info("wrote per-run rows to %s", args.per_run_output)


def _expand_checkpoints(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(matches)
        else:
            paths.append(pattern)
    return paths


def _checkpoint_timesteps(path: Path) -> int:
    match = _TIMESTEP_PATTERN.search(path.name)
    if match is None:
        return 0
    return int(match.group(1))


if __name__ == "__main__":
    main()
