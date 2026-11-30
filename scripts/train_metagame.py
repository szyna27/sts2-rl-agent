"""Train the metagame state-value model on complete simulated runs."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.metagame import MetagameStateEncoder, StateValueNetwork
from sts2_env.metagame_training import (
    MetagameEvaluationResult,
    MetagameRewardConfig,
    MetagameTrainingResult,
    evaluate_metagame,
    make_heuristic_combat_policy,
    make_maskable_ppo_combat_policy,
    save_trained_metagame,
    train_metagame,
)
from sts2_env.heuristics import HeuristicName

_METRIC_FIELDS = (
    "split",
    "number",
    "return",
    "won",
    "floor",
    "act",
    "boss_reached",
    "decisions",
    "updates",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a full-run metagame model with a frozen combat policy."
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
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/metagame_state_value.pt"),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save an intermediate checkpoint every N episodes (0 disables).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=0,
        help="Greedy evaluation episodes to run after training (0 disables).",
    )
    parser.add_argument(
        "--eval-seed-offset",
        type=int,
        default=100_000,
        help="Evaluation seeds are seed + offset + index; must not overlap training.",
    )
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--max-decisions", type=int, default=2_000)
    parser.add_argument("--reward-floor", type=float, default=1.0)
    parser.add_argument("--reward-elite", type=float, default=10.0)
    parser.add_argument("--reward-boss", type=float, default=50.0)
    parser.add_argument("--reward-win", type=float, default=100.0)
    parser.add_argument("--reward-death", type=float, default=-50.0)
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="CSV path for per-episode metrics (default: next to --output).",
    )
    parser.add_argument("--log-interval", type=int, default=10)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.log_interval <= 0:
        parser.error("--log-interval must be positive")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be non-negative")
    if args.eval_episodes < 0:
        parser.error("--eval-episodes must be non-negative")
    if args.eval_episodes > 0 and args.eval_seed_offset < args.episodes:
        parser.error(
            "--eval-seed-offset must be at least --episodes so evaluation "
            "seeds do not overlap training seeds"
        )
    if args.max_combat_turns <= 0:
        parser.error("--max-combat-turns must be positive")
    if args.max_decisions <= 0:
        parser.error("--max-decisions must be positive")

    reward_config = MetagameRewardConfig(
        per_floor=args.reward_floor,
        elite_win=args.reward_elite,
        boss_win=args.reward_boss,
        run_win=args.reward_win,
        death=args.reward_death,
    )
    metrics_path = args.metrics_output or args.output.with_suffix(".csv")

    if args.combat_model:
        try:
            from sb3_contrib import MaskablePPO
        except ImportError as exc:
            raise SystemExit(
                "Install RL dependencies with `uv sync --extra rl` "
                "(AMD GPUs: add `--extra rocm`)."
            ) from exc
        combat_model = MaskablePPO.load(
            args.combat_model, device=args.combat_device
        )
        combat_policy = make_maskable_ppo_combat_policy(combat_model)
        combat_policy_name = str(Path(args.combat_model).resolve())
    else:
        heuristic = _parse_heuristic(args.combat_heuristic)
        combat_policy = make_heuristic_combat_policy(heuristic)
        combat_policy_name = f"heuristic:{args.combat_heuristic}"

    def report_progress(
        episode: int,
        episode_return: float,
        won: bool,
        decisions: int,
        updates: int,
    ) -> None:
        if episode % args.log_interval == 0 or episode == 1:
            logging.info(
                "episode=%d/%d return=%.1f won=%s decisions=%d updates=%d",
                episode,
                args.episodes,
                episode_return,
                won,
                decisions,
                updates,
            )
        _append_metric_row(
            metrics_path,
            split="train",
            number=episode,
            return_value=episode_return,
            won=won,
            decisions=decisions,
            updates=updates,
        )

    def save_checkpoint(
        episode: int,
        model: StateValueNetwork,
        encoder: MetagameStateEncoder,
        result: MetagameTrainingResult,
    ) -> None:
        save_trained_metagame(
            str(args.output),
            model,
            encoder,
            result,
            character_id=args.character,
            ascension_level=args.ascension,
            combat_model=combat_policy_name,
            seed=args.seed,
            reward_config=reward_config,
            complete=False,
        )
        logging.info(
            "saved intermediate checkpoint at episode %d/%d to %s",
            episode,
            args.episodes,
            args.output,
        )

    model, encoder, result = train_metagame(
        episodes=args.episodes,
        combat_policy=combat_policy,
        character_id=args.character,
        ascension_level=args.ascension,
        seed=args.seed,
        max_combat_turns=args.max_combat_turns,
        max_decisions=args.max_decisions,
        reward_config=reward_config,
        checkpoint_every=args.checkpoint_every,
        checkpoint_callback=save_checkpoint if args.checkpoint_every else None,
        progress_callback=report_progress,
    )

    eval_result: MetagameEvaluationResult | None = None
    if args.eval_episodes > 0:
        eval_seeds = tuple(
            args.seed + args.eval_seed_offset + index
            for index in range(args.eval_episodes)
        )
        eval_result = evaluate_metagame(
            model=model,
            encoder=encoder,
            combat_policy=combat_policy,
            seeds=eval_seeds,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
        )
        metrics = eval_result.metrics()
        logging.info(
            "evaluation episodes=%d win_rate=%.3f mean_floor=%.1f "
            "boss_reach_rate=%.3f mean_return=%.1f",
            int(metrics["episodes"]),
            metrics["win_rate"],
            metrics["mean_floor"],
            metrics["boss_reach_rate"],
            metrics["mean_return"],
        )
        for (
            eval_seed,
            episode_return,
            won,
            floors,
            act_index,
            boss_reached,
            decisions,
        ) in zip(
            eval_result.seeds,
            eval_result.episode_returns,
            eval_result.episode_wins,
            eval_result.floors_reached,
            eval_result.act_indices,
            eval_result.boss_reached,
            eval_result.decision_counts,
            strict=True,
        ):
            _append_metric_row(
                metrics_path,
                split="eval",
                number=eval_seed,
                return_value=episode_return,
                won=won,
                floor=floors,
                act=act_index,
                boss_reached=boss_reached,
                decisions=decisions,
            )

    path = save_trained_metagame(
        str(args.output),
        model,
        encoder,
        result,
        character_id=args.character,
        ascension_level=args.ascension,
        combat_model=combat_policy_name,
        seed=args.seed,
        reward_config=reward_config,
        eval_result=eval_result,
        complete=True,
    )
    win_rate = sum(result.episode_wins) / len(result.episode_wins)
    logging.info(
        "Saved %s (episodes=%d win_rate=%.3f mean_return=%.2f)",
        path,
        len(result.episode_returns),
        win_rate,
        sum(result.episode_returns) / len(result.episode_returns),
    )


def _append_metric_row(
    path: Path,
    *,
    split: str,
    number: int,
    return_value: float,
    won: bool,
    decisions: int,
    floor: int | None = None,
    act: int | None = None,
    boss_reached: bool | None = None,
    updates: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    row: dict[str, Any] = {
        "split": split,
        "number": number,
        "return": f"{return_value:.3f}",
        "won": int(won),
        "floor": "" if floor is None else floor,
        "act": "" if act is None else act,
        "boss_reached": "" if boss_reached is None else int(boss_reached),
        "decisions": decisions,
        "updates": "" if updates is None else updates,
    }
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_METRIC_FIELDS, lineterminator="\n")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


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
