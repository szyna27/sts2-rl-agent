"""Training utilities for the PPO metagame policy.

The important piece here is evaluation-based checkpoint selection: the best
archive is chosen by greedy evaluation on fixed held-out seeds, never by
episode or timestep count.  Training stops early when the evaluation mean
floor stops improving.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from sts2_env.metagame_env import (
    CombatPolicySpec,
    build_combat_policy,
    evaluate_metagame_policy,
)
from sts2_env.metagame_observation import MetagameObservationEncoder
from sts2_env.metagame_ppo import save_policy_metadata
from sts2_env.metagame_reward import MetagameRunRewardConfig

logger = logging.getLogger(__name__)

EVALUATION_FIELDS = (
    "timesteps",
    "episodes",
    "win_rate",
    "mean_return",
    "mean_floor",
    "boss_reach_rate",
    "mean_decisions",
    "saved_best",
)


def make_best_checkpoint_callback(
    *,
    encoder: MetagameObservationEncoder,
    combat_spec: CombatPolicySpec,
    evaluation_seeds: Sequence[int],
    eval_every_steps: int,
    patience: int,
    output_path: str | Path,
    metrics_path: str | Path,
    reward_config: MetagameRunRewardConfig,
    reward_scale: float,
    env_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    max_combat_turns: int = 200,
    max_decisions: int = 2_000,
    retain_all: bool = False,
):
    """Create a callback that keeps the best greedy-evaluation checkpoint.

    ``patience`` counts evaluation rounds without a mean-floor improvement;
    once it is exhausted training returns ``False`` and ``learn`` stops.
    With ``retain_all`` every evaluation checkpoint is also saved as
    ``<output>_step<timesteps>.zip`` for learning-curve analysis.
    """
    if not evaluation_seeds:
        raise ValueError("evaluation_seeds must not be empty")
    if eval_every_steps <= 0:
        raise ValueError("eval_every_steps must be positive")
    if patience <= 0:
        raise ValueError("patience must be positive")

    try:
        from stable_baselines3.common.callbacks import BaseCallback
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "RL training requires the optional dependencies; install them with "
            "`uv sync --extra rl`."
        ) from exc

    output_path = Path(output_path)
    metrics_path = Path(metrics_path)

    class BestCheckpointCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self.evaluation_seeds = tuple(int(seed) for seed in evaluation_seeds)
            self.best_mean_floor = float("-inf")
            self.best_timesteps = 0
            self.misses = 0
            self.next_evaluation = eval_every_steps
            self.evaluations = 0
            self.saved_best = False
            self.combat_policy = None
            self.metrics_file = None
            self.metrics_writer = None
            self.last_metrics: dict[str, float] = {}
            self.best_metrics: dict[str, float] = {}
            self.stopped_early = False

        def _on_training_start(self) -> None:
            if self.combat_policy is None:
                self.combat_policy = build_combat_policy(combat_spec)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not metrics_path.exists()
            self.metrics_file = metrics_path.open(
                "a", newline="", encoding="utf-8"
            )
            self.metrics_writer = csv.DictWriter(
                self.metrics_file, fieldnames=EVALUATION_FIELDS
            )
            if write_header:
                self.metrics_writer.writeheader()
                self.metrics_file.flush()

        def _evaluate(self) -> dict[str, float]:
            self.model.policy.set_training_mode(False)
            result = evaluate_metagame_policy(
                model=self.model,
                seeds=self.evaluation_seeds,
                combat_policy=self.combat_policy,
                observation_encoder=encoder,
                character_id=character_id,
                ascension_level=ascension_level,
                reward_config=reward_config,
                max_combat_turns=max_combat_turns,
                max_decisions=max_decisions,
            )
            return result.metrics()

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_evaluation:
                return True
            metrics = self._evaluate()
            self.evaluations += 1
            self.next_evaluation = self.num_timesteps + eval_every_steps
            self.last_metrics = metrics
            if retain_all:
                step_path = output_path.with_name(
                    f"{output_path.name}_step{self.num_timesteps}"
                )
                self.model.save(str(step_path))
            improved = metrics["mean_floor"] > self.best_mean_floor
            saved_best = 0
            if improved:
                self.best_mean_floor = metrics["mean_floor"]
                self.best_timesteps = self.num_timesteps
                self.best_metrics = dict(metrics)
                self.misses = 0
                self.model.save(str(output_path))
                save_policy_metadata(
                    output_path,
                    encoder=encoder,
                    reward_config=reward_config,
                    reward_scale=reward_scale,
                    env_config=env_config,
                    training_config={
                        **training_config,
                        "evaluations": self.evaluations,
                        "best_timesteps": self.best_timesteps,
                    },
                    evaluation={
                        "seeds": list(self.evaluation_seeds),
                        **metrics,
                        "timesteps": self.num_timesteps,
                    },
                    complete=False,
                )
                self.saved_best = True
                saved_best = 1
                logger.info(
                    "new best metagame policy at timestep %d: mean_floor=%.2f "
                    "boss_reach=%.3f (saved %s.zip)",
                    self.num_timesteps,
                    metrics["mean_floor"],
                    metrics["boss_reach_rate"],
                    output_path,
                )
            else:
                self.misses += 1
                logger.info(
                    "no improvement at timestep %d: mean_floor=%.2f "
                    "(best %.2f, %d/%d misses without improvement)",
                    self.num_timesteps,
                    metrics["mean_floor"],
                    self.best_mean_floor,
                    self.misses,
                    patience,
                )
            if self.metrics_writer is not None:
                self.metrics_writer.writerow(
                    {
                        "timesteps": self.num_timesteps,
                        "episodes": int(metrics["episodes"]),
                        "win_rate": f"{metrics['win_rate']:.4f}",
                        "mean_return": f"{metrics['mean_return']:.3f}",
                        "mean_floor": f"{metrics['mean_floor']:.3f}",
                        "boss_reach_rate": f"{metrics['boss_reach_rate']:.4f}",
                        "mean_decisions": f"{metrics['mean_decisions']:.2f}",
                        "saved_best": saved_best,
                    }
                )
                self.metrics_file.flush()
            if self.misses >= patience:
                self.stopped_early = True
                logger.info(
                    "stopping training early after %d evaluations without "
                    "improvement (best mean_floor=%.2f at %d)",
                    patience,
                    self.best_mean_floor,
                    self.best_timesteps,
                )
                return False
            return True

        def _on_training_end(self) -> None:
            if not self.saved_best:
                self.model.save(str(output_path))
                save_policy_metadata(
                    output_path,
                    encoder=encoder,
                    reward_config=reward_config,
                    reward_scale=reward_scale,
                    env_config=env_config,
                    training_config={
                        **training_config,
                        "evaluations": self.evaluations,
                    },
                    evaluation=(
                        {
                            "seeds": list(self.evaluation_seeds),
                            **self.last_metrics,
                        }
                        if self.last_metrics
                        else None
                    ),
                    complete=True,
                )
                logger.info(
                    "no evaluation improved during training; saved final "
                    "policy to %s.zip",
                    output_path,
                )
            if self.metrics_file is not None:
                self.metrics_file.close()

    return BestCheckpointCallback()
