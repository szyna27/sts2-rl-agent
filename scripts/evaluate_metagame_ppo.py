"""Evaluate metagame policies on shared full-run seeds.

Compares PPO policies, legacy v2 value-model checkpoints, and a random
non-combat baseline.  Writes per-run rows (for paired analysis) and a summary,
and prints paired floor comparisons with a bootstrap confidence interval.
Returns are reported in raw game units; legacy v2 checkpoints use the v2
reward composition, so compare **floors** (not returns) across reward versions.
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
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
from sts2_env.metagame_ppo import MetagamePolicyAgent
from sts2_env.metagame_reward import MetagameRunRewardConfig

_PER_RUN_FIELDS = (
    "policy",
    "seed",
    "win",
    "floor",
    "act",
    "boss_reached",
    "return",
    "decisions",
)
_SUMMARY_FIELDS = (
    "policy",
    "episodes",
    "win_rate",
    "mean_return",
    "mean_floor",
    "boss_reach_rate",
    "mean_decisions",
)


@dataclass(frozen=True)
class PolicyRuns:
    label: str
    seeds: tuple[int, ...]
    returns: tuple[float, ...]
    wins: tuple[bool, ...]
    floors: tuple[int, ...]
    acts: tuple[int, ...]
    boss_reached: tuple[bool, ...]
    decisions: tuple[int, ...]

    def metrics(self) -> dict[str, float]:
        return {
            "episodes": float(len(self.returns)),
            "win_rate": sum(self.wins) / len(self.wins),
            "mean_return": sum(self.returns) / len(self.returns),
            "mean_floor": sum(self.floors) / len(self.floors),
            "boss_reach_rate": sum(self.boss_reached) / len(self.boss_reached),
            "mean_decisions": sum(self.decisions) / len(self.decisions),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate metagame policies on shared seeds with frozen combat."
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
        "--model",
        action="append",
        default=[],
        help="PPO metagame archive to evaluate (repeatable).",
    )
    parser.add_argument(
        "--legacy-model",
        action="append",
        default=[],
        help="Legacy v2 state-value checkpoint to evaluate (repeatable).",
    )
    parser.add_argument(
        "--random-baseline",
        action="store_true",
        help="Also evaluate a random non-combat baseline.",
    )
    parser.add_argument(
        "--paired-against",
        default=None,
        help="Policy label used as the paired baseline (default: random).",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20361112)
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--max-decisions", type=int, default=2_000)
    parser.add_argument(
        "--output",
        type=Path,
        help="Per-run CSV output path.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Summary CSV output path.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2_000)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")
    if not args.model and not args.legacy_model and not args.random_baseline:
        parser.error("provide --model, --legacy-model and/or --random-baseline")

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

    policies: list[PolicyRuns] = []
    for path in args.model:
        agent = MetagamePolicyAgent.load(path)
        evaluation = evaluate_metagame_policy(
            model=agent.model,
            seeds=seeds,
            combat_policy=combat_policy,
            observation_encoder=agent.encoder,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
        )
        policies.append(
            PolicyRuns(
                label=str(path),
                seeds=evaluation.seeds,
                returns=evaluation.episode_returns,
                wins=evaluation.episode_wins,
                floors=evaluation.floors_reached,
                acts=evaluation.act_indices,
                boss_reached=evaluation.boss_reached,
                decisions=evaluation.decision_counts,
            )
        )
    for path in args.legacy_model:
        policies.append(
            _evaluate_legacy_model(
                path,
                seeds=seeds,
                combat_policy=combat_policy,
                character_id=args.character,
                ascension_level=args.ascension,
                max_combat_turns=args.max_combat_turns,
                max_decisions=args.max_decisions,
            )
        )
    if args.random_baseline:
        evaluation = evaluate_metagame_policy(
            model=None,
            random_policy=True,
            random_seed=args.seed,
            seeds=seeds,
            combat_policy=combat_policy,
            observation_encoder=encoder,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
        )
        policies.append(
            PolicyRuns(
                label="random",
                seeds=evaluation.seeds,
                returns=evaluation.episode_returns,
                wins=evaluation.episode_wins,
                floors=evaluation.floors_reached,
                acts=evaluation.act_indices,
                boss_reached=evaluation.boss_reached,
                decisions=evaluation.decision_counts,
            )
        )

    _print_summary(policies)
    baseline_label = args.paired_against or (
        "random" if any(policy.label == "random" for policy in policies) else None
    )
    if baseline_label is not None:
        baseline = next(
            (policy for policy in policies if policy.label == baseline_label),
            None,
        )
        if baseline is None:
            logging.warning(
                "paired baseline %r not found among evaluated policies",
                baseline_label,
            )
        else:
            _print_paired(
                policies,
                baseline,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )

    if args.output is not None:
        _write_per_run(args.output, policies)
        logging.info("wrote per-run rows to %s", args.output)
    if args.summary_output is not None:
        _write_summary(args.summary_output, policies)
        logging.info("wrote summary to %s", args.summary_output)


def _evaluate_legacy_model(
    path: str,
    *,
    seeds: tuple[int, ...],
    combat_policy,
    character_id: str,
    ascension_level: int,
    max_combat_turns: int,
    max_decisions: int,
) -> PolicyRuns:
    from sts2_env.metagame import MetagameAgent
    from sts2_env.metagame_training import (
        MetagameRewardConfig,
        evaluate_metagame,
    )

    agent = MetagameAgent.load(path)
    result = evaluate_metagame(
        model=agent.model,
        encoder=agent.encoder,
        combat_policy=combat_policy,
        seeds=seeds,
        character_id=character_id,
        ascension_level=ascension_level,
        reward_config=MetagameRewardConfig(),
        max_combat_turns=max_combat_turns,
        max_decisions=max_decisions,
    )
    return PolicyRuns(
        label=f"legacy:{path}",
        seeds=result.seeds,
        returns=result.episode_returns,
        wins=result.episode_wins,
        floors=result.floors_reached,
        acts=result.act_indices,
        boss_reached=result.boss_reached,
        decisions=result.decision_counts,
    )


def _print_summary(policies: list[PolicyRuns]) -> None:
    header = ("policy", *_SUMMARY_FIELDS[1:])
    print("  ".join(f"{name:>16}" for name in header))
    for policy in policies:
        metrics = policy.metrics()
        values = [
            policy.label,
            str(int(metrics["episodes"])),
            f"{metrics['win_rate']:.3f}",
            f"{metrics['mean_return']:7.1f}",
            f"{metrics['mean_floor']:5.2f}",
            f"{metrics['boss_reach_rate']:.3f}",
            f"{metrics['mean_decisions']:5.1f}",
        ]
        print("  ".join(f"{value:>16}" for value in values))


def _print_paired(
    policies: list[PolicyRuns],
    baseline: PolicyRuns,
    *,
    bootstrap_samples: int,
    seed: int,
) -> None:
    print()
    print(f"paired floor comparison against {baseline.label!r}:")
    print(
        f"  {'policy':>16}  {'wins':>5}  {'ties':>5}  {'losses':>6}  "
        f"{'mean_diff':>9}  {'95% CI':>18}"
    )
    rng = np.random.default_rng(seed)
    for policy in policies:
        if policy.label == baseline.label:
            continue
        if policy.seeds != baseline.seeds:
            logging.warning(
                "skipping paired comparison for %s: seed lists differ",
                policy.label,
            )
            continue
        differences = np.asarray(policy.floors, dtype=np.float64) - np.asarray(
            baseline.floors, dtype=np.float64
        )
        wins = int(np.sum(differences > 0))
        losses = int(np.sum(differences < 0))
        ties = int(np.sum(differences == 0))
        mean_diff = float(np.mean(differences))
        samples = rng.integers(
            0, len(differences), size=(bootstrap_samples, len(differences))
        )
        bootstrap_means = differences[samples].mean(axis=1)
        low, high = np.percentile(bootstrap_means, [2.5, 97.5])
        print(
            f"  {policy.label:>16}  {wins:>5}  {ties:>5}  {losses:>6}  "
            f"{mean_diff:>9.2f}  [{low:>7.2f}, {high:>6.2f}]"
        )


def _write_per_run(path: Path, policies: list[PolicyRuns]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_PER_RUN_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for policy in policies:
            for index, episode_seed in enumerate(policy.seeds):
                writer.writerow(
                    {
                        "policy": policy.label,
                        "seed": episode_seed,
                        "win": int(policy.wins[index]),
                        "floor": policy.floors[index],
                        "act": policy.acts[index],
                        "boss_reached": int(policy.boss_reached[index]),
                        "return": f"{policy.returns[index]:.3f}",
                        "decisions": policy.decisions[index],
                    }
                )


def _write_summary(path: Path, policies: list[PolicyRuns]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_SUMMARY_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for policy in policies:
            metrics = policy.metrics()
            writer.writerow(
                {
                    "policy": policy.label,
                    "episodes": int(metrics["episodes"]),
                    "win_rate": f"{metrics['win_rate']:.4f}",
                    "mean_return": f"{metrics['mean_return']:.3f}",
                    "mean_floor": f"{metrics['mean_floor']:.3f}",
                    "boss_reach_rate": f"{metrics['boss_reach_rate']:.4f}",
                    "mean_decisions": f"{metrics['mean_decisions']:.2f}",
                }
            )


if __name__ == "__main__":
    main()
