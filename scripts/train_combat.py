"""Headless combat curriculum trainer (Acts 1/4 -> 2 -> 3).

Mirrors the notebook curriculum: MaskablePPO over vectorized combat
environments, fixed-seed evaluation after each stage, resumable checkpoints.
Unlike the notebook it continues through all stages by default so the
resulting policy covers every act; gate outcomes are recorded in metadata.

Examples:
    uv run python scripts/train_combat.py --reward sparse \
        --steps-per-stage 300000 --output models/combat_sparse_full
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.rl_training import (
    RewardConfig,
    create_training_run_dir,
    evaluate_training_policy,
    load_training_metadata,
    make_progress_callback,
    make_training_env,
    make_training_metrics_callback,
    save_training_metadata,
)

logger = logging.getLogger(__name__)

CURRICULUM_STAGES = ((1, (1, 4)), (2, (2,)), (3, (3,)))
CURRICULUM_WIN_RATE_TARGETS = {1: 0.65, 2: 0.55, 3: 0.45}
DENSE_REWARDS = RewardConfig(
    damage_dealt=1.0,
    damage_received=-3.0,
    win=50.0,
    death=-100.0,
    per_turn=-5.0,
    wasted_block=-0.5,
)
SPARSE_REWARDS = RewardConfig(
    damage_dealt=0.0,
    damage_received=0.0,
    win=100.0,
    death=-100.0,
    per_turn=-1.0,
    wasted_block=0.0,
    hp_remaining_bonus=0.0,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a combat policy through the Acts 1/4 -> 2 -> 3 curriculum."
    )
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument(
        "--reward",
        choices=("dense", "sparse"),
        default="dense",
        help="dense: damage/block shaping (notebook default); sparse: win/death/turn only.",
    )
    parser.add_argument(
        "--profile",
        choices=("basic", "full_run"),
        default="basic",
        help=(
            "basic: generated deck at full HP without relics/potions; "
            "full_run: adds sampled relics, potions and starting HP."
        ),
    )
    parser.add_argument(
        "--acts",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Train a single stage over these acts (e.g. --acts 1) instead of "
            "the full 1/4 -> 2 -> 3 curriculum."
        ),
    )
    parser.add_argument(
        "--steps-per-stage",
        type=int,
        default=200_000,
        help="Additional PPO steps for each stage in this run.",
    )
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=20261110)
    parser.add_argument(
        "--continue-from",
        type=Path,
        default=None,
        help="Existing model stem (without .zip) to continue; metadata selects the stage.",
    )
    parser.add_argument(
        "--stop-on-gate",
        action="store_true",
        help="Stop the curriculum when a stage misses its win-rate target.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/combat_maskable_ppo_ironclad"),
        help="Model stem; SB3 appends .zip and metadata uses .json.",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--progress-interval", type=int, default=10_000)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.steps_per_stage <= 0:
        parser.error("--steps-per-stage must be positive")
    if args.n_envs <= 0 or args.n_steps <= 0 or args.batch_size <= 0:
        parser.error("--n-envs, --n-steps and --batch-size must be positive")
    if not args.net_arch or any(size <= 0 for size in args.net_arch):
        parser.error("--net-arch sizes must be positive")
    if args.eval_interval <= 0 or args.eval_games <= 0:
        parser.error("--eval-interval and --eval-games must be positive")
    if args.acts is not None:
        if any(act not in {1, 2, 3, 4} for act in args.acts):
            parser.error("--acts values must be in 1..4")
        if args.continue_from is not None:
            parser.error("--continue-from cannot be combined with --acts")

    stages = CURRICULUM_STAGES
    targets = CURRICULUM_WIN_RATE_TARGETS
    if args.acts is not None:
        stages = ((args.acts[0], tuple(args.acts)),)
        targets = {args.acts[0]: CURRICULUM_WIN_RATE_TARGETS.get(args.acts[0], 0.0)}

    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.callbacks import CallbackList
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "Install RL dependencies with `uv sync --extra rl --extra cpu`."
        ) from exc

    rewards = SPARSE_REWARDS if args.reward == "sparse" else DENSE_REWARDS
    log_root = args.log_dir or args.output.parent / f"{args.output.name}_logs"
    log_root.mkdir(parents=True, exist_ok=True)

    metadata = None
    resume_stage_index = 0
    if args.continue_from is not None:
        source = args.continue_from
        if not source.is_file() and not source.with_suffix(".zip").is_file():
            parser.error(f"checkpoint not found: {source}")
        metadata = load_training_metadata(source)
        saved_stage = metadata.get("current_training_stage")
        if saved_stage is None:
            parser.error("checkpoint metadata has no current_training_stage")
        stage_acts = tuple(int(act) for act in saved_stage)
        stage_ids = [acts for _, acts in stages]
        if stage_acts not in stage_ids:
            parser.error(f"checkpoint stage {stage_acts} is not in the curriculum")
        resume_stage_index = stage_ids.index(stage_acts)

    evaluation_seeds = np.random.default_rng(args.eval_seed).integers(
        0, 2**31 - 1, size=args.eval_games, dtype=np.int64
    ).tolist()
    run_dir = create_training_run_dir(log_root)
    completed_acts: list[int] = list((metadata or {}).get("completed_training_acts", []))
    model = None
    if args.continue_from is not None:
        model = MaskablePPO.load(
            str(args.continue_from),
            device=args.device,
            tensorboard_log=str(log_root),
        )
        logging.info(
            "resumed %s at %d timesteps", args.continue_from, model.num_timesteps
        )

    for stage_id, training_acts in stages[resume_stage_index:]:
        stage_label = "-".join(str(act) for act in training_acts)
        stage_log_dir = run_dir / f"acts-{stage_label}"
        logging.info(
            "stage acts=%s profile=%s reward=%s",
            stage_label,
            args.profile,
            args.reward,
        )
        training_env = make_training_env(
            training_acts=training_acts,
            character_id=args.character,
            reward_config=rewards,
            max_turns=args.max_turns,
            log_dir=stage_log_dir,
            n_envs=args.n_envs,
            profile=args.profile,
        )
        try:
            if model is None:
                model = MaskablePPO(
                    "MlpPolicy",
                    training_env,
                    seed=args.seed,
                    n_steps=args.n_steps,
                    batch_size=args.batch_size,
                    verbose=0,
                    tensorboard_log=str(log_root),
                    device=args.device,
                    ent_coef=args.ent_coef,
                    policy_kwargs={"net_arch": args.net_arch},
                )
            else:
                model.set_env(training_env)
            starting_timesteps = model.num_timesteps
            callbacks = CallbackList(
                [
                    make_progress_callback(
                        args.steps_per_stage,
                        log_interval=args.progress_interval,
                        start_timesteps=starting_timesteps,
                    ),
                    make_training_metrics_callback(
                        stage_log_dir,
                        evaluation_seeds=evaluation_seeds,
                        evaluation_interval=args.eval_interval,
                        evaluation_training_acts=training_acts,
                        character_id=args.character,
                        reward_config=rewards,
                        max_turns=args.max_turns,
                        start_timesteps=starting_timesteps,
                        profile=args.profile,
                    ),
                ]
            )
            model.learn(
                total_timesteps=args.steps_per_stage,
                reset_num_timesteps=False,
                tb_log_name=f"combat_acts_{stage_label}",
                callback=callbacks,
            )
            metrics = evaluate_training_policy(
                model,
                seeds=evaluation_seeds,
                training_acts=training_acts,
                character_id=args.character,
                reward_config=rewards,
                max_turns=args.max_turns,
                profile=args.profile,
            )
        finally:
            training_env.close()

        target = targets[stage_id]
        passed = metrics["win_rate"] >= target
        logging.info(
            "acts %s: win_rate=%.1f%% (target %.1f%%) mean_turns=%.1f "
            "damage_received=%.1f",
            stage_label,
            100 * metrics["win_rate"],
            target * 100,
            metrics["mean_turns"],
            metrics["mean_damage_received"],
        )
        if passed:
            completed_acts.extend(
                act for act in training_acts if act not in completed_acts
            )
        next_index = stages.index((stage_id, training_acts)) + 1
        next_stage = (
            stages[next_index] if next_index < len(stages) else None
        )
        state = {
            "completed_acts": completed_acts,
            "current_stage": list(next_stage[1]) if next_stage else None,
            "current_stage_id": next_stage[0] if next_stage else None,
            "stage_timesteps": 0 if passed else args.steps_per_stage,
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output))
        metadata_path = save_training_metadata(
            args.output.with_suffix(".zip"),
            character_id=args.character,
            encounters=None,
            reward_config=rewards,
            seed=args.seed,
            total_timesteps=model.num_timesteps,
            training_log_dir=log_root,
            run_log_dir=run_dir,
            training_acts=[act for _, acts in stages for act in acts],
            training_stages=[list(acts) for _, acts in stages],
            completed_training_acts=completed_acts,
            current_training_act=(
                state["current_stage_id"] if next_stage else None
            ),
            current_training_stage=state["current_stage"],
            current_act_timesteps=state["stage_timesteps"],
            extra_metadata={
                "profile": args.profile,
                "stage_acts": [list(acts) for _, acts in stages],
            },
        )
        logging.info(
            "saved %s.zip and %s (stage gate %s)",
            args.output,
            metadata_path,
            "passed" if passed else "missed",
        )
        if args.stop_on_gate and not passed:
            logging.info("stopping: stage gate missed and --stop-on-gate is set")
            break

    logging.info("training logs: %s", log_root)


if __name__ == "__main__":
    main()
