"""Evaluate metagame selection policies on fixed full-run seeds."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.metagame import MetagameAgent, MetagameStateEncoder, StateValueNetwork
from sts2_env.metagame_training import (
    MetagameRewardConfig,
    evaluate_metagame,
    make_heuristic_combat_policy,
    make_maskable_ppo_combat_policy,
)
from sts2_env.heuristics import HeuristicName

_METRIC_FIELDS = (
    "policy",
    "episodes",
    "win_rate",
    "mean_floor",
    "boss_reach_rate",
    "mean_return",
    "mean_decisions",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run full-run metagame evaluations on shared seeds with frozen "
            "combat, comparing a trained selection model against a random "
            "baseline."
        )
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
    parser.add_argument(
        "--combat-device",
        default="cpu",
        choices=("auto", "cpu", "cuda"),
        help="Device for frozen combat inference (CPU is faster for single-step).",
    )
    parser.add_argument(
        "--metagame-model",
        type=Path,
        help="Metagame state-value checkpoint to evaluate.",
    )
    parser.add_argument(
        "--random-baseline",
        action="store_true",
        help="Also evaluate an untrained model with full exploration (random choices).",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--max-decisions", type=int, default=2_000)
    parser.add_argument("--output", type=Path, help="Optional CSV output path.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_combat_turns <= 0:
        parser.error("--max-combat-turns must be positive")
    if args.max_decisions <= 0:
        parser.error("--max-decisions must be positive")
    if args.metagame_model is None and not args.random_baseline:
        parser.error("provide --metagame-model and/or --random-baseline")

    if args.combat_model:
        try:
            from sb3_contrib import MaskablePPO
        except ImportError as exc:
            raise SystemExit(
                "Install RL dependencies with `uv sync --extra rl` "
                "(AMD GPUs: add `--extra rocm`)."
            ) from exc
        combat_policy = make_maskable_ppo_combat_policy(
            MaskablePPO.load(args.combat_model, device=args.combat_device)
        )
    else:
        combat_policy = make_heuristic_combat_policy(
            _parse_heuristic(args.combat_heuristic)
        )

    policies: list[tuple[str, object, MetagameStateEncoder, float]] = []
    if args.metagame_model is not None:
        agent = MetagameAgent.load(args.metagame_model)
        policies.append(
            (str(args.metagame_model), agent.model, agent.encoder, 0.0)
        )
    if args.random_baseline:
        import torch

        torch.manual_seed(args.seed)
        encoder = MetagameStateEncoder()
        model = StateValueNetwork(encoder.observation_size)
        policies.append(("random", model, encoder, 1.0))

    seeds = tuple(args.seed + index for index in range(args.episodes))
    reward_config = MetagameRewardConfig()
    rows: list[dict[str, object]] = []
    for name, model, encoder, exploration_rate in policies:
        result = evaluate_metagame(
            model=model,
            encoder=encoder,
            combat_policy=combat_policy,
            seeds=seeds,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
            exploration_rate=exploration_rate,
            exploration_seed=args.seed,
        )
        metrics = result.metrics()
        row = {"policy": name, **metrics}
        rows.append(row)
        logging.info(
            "policy=%s episodes=%d win_rate=%.3f mean_floor=%.1f "
            "boss_reach_rate=%.3f mean_return=%.1f mean_decisions=%.1f",
            name,
            int(metrics["episodes"]),
            metrics["win_rate"],
            metrics["mean_floor"],
            metrics["boss_reach_rate"],
            metrics["mean_return"],
            metrics["mean_decisions"],
        )

    _print_table(rows)
    if args.output is not None:
        _write_csv(args.output, rows)
        logging.info("wrote %s", args.output)


def _print_table(rows: list[dict[str, object]]) -> None:
    header = ("policy", *_METRIC_FIELDS[1:])
    print("  ".join(f"{name:>14}" for name in header))
    for row in rows:
        values = [
            str(row["policy"]),
            str(int(row["episodes"])),
            f"{float(row['win_rate']):.3f}",
            f"{float(row['mean_floor']):.1f}",
            f"{float(row['boss_reach_rate']):.3f}",
            f"{float(row['mean_return']):.1f}",
            f"{float(row['mean_decisions']):.1f}",
        ]
        print("  ".join(f"{value:>14}" for value in values))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_METRIC_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in _METRIC_FIELDS})


def _parse_heuristic(value: str | None) -> HeuristicName:
    if value == "attack_first":
        return "attack_first"
    if value == "block_first":
        return "block_first"
    if value == "block_without_wasting":
        return "block_without_wasting"
    raise ValueError(f"Unknown combat heuristic: {value!r}")


if __name__ == "__main__":
    main()
