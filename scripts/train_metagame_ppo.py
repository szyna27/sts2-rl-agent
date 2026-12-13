"""Train the PPO metagame policy on complete simulated runs.

Usage:
    uv run python scripts/train_metagame_ppo.py \\
        --combat-model models/combat_maskable_ppo_ironclad.zip \\
        --total-steps 30000 --n-envs 8 \\
        --output models/metagame_ppo_ironclad

The best checkpoint is selected by greedy evaluation on fixed held-out seeds;
training stops early when the evaluation mean floor stops improving.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.metagame_env import (
    CombatPolicySpec,
    evaluate_metagame_policy,
    make_metagame_vec_env,
)
from sts2_env.metagame_observation import MetagameObservationEncoder
from sts2_env.metagame_ppo import (
    make_metagame_ppo,
    policy_metadata_path,
    save_policy_metadata,
)
from sts2_env.metagame_ppo_training import make_best_checkpoint_callback
from sts2_env.metagame_reward import MetagameRunRewardConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a PPO metagame policy with frozen combat."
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
        help="Device for frozen combat inference (CPU is faster per step).",
    )
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument(
        "--total-steps",
        type=int,
        default=30_000,
        help="PPO environment steps (one step = one metagame decision).",
    )
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.0,
        help="PPO target KL (0 disables; e.g. 0.02 shortens epochs when exceeded).",
    )
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden-state", type=int, default=512)
    parser.add_argument("--hidden-candidate", type=int, default=256)
    parser.add_argument("--score-hidden", type=int, default=256)
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=3_000,
        help="Greedy evaluation interval in environment steps.",
    )
    parser.add_argument("--eval-episodes", type=int, default=25)
    parser.add_argument("--eval-seed-offset", type=int, default=100_000)
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Stop after this many evaluations without a floor improvement.",
    )
    parser.add_argument(
        "--save-all-evals",
        action="store_true",
        help=(
            "Also save <output>_step<timesteps>.zip at every evaluation for "
            "learning-curve analysis."
        ),
    )
    parser.add_argument(
        "--final-eval-episodes",
        type=int,
        default=0,
        help="Final greedy evaluation episodes after training (0 disables).",
    )
    parser.add_argument("--final-eval-seed-offset", type=int, default=200_000)
    parser.add_argument("--reward-floor", type=float, default=1.0)
    parser.add_argument("--reward-elite-floor", type=float, default=5.0)
    parser.add_argument("--reward-boss-floor", type=float, default=50.0)
    parser.add_argument("--reward-hp-potential", type=float, default=5.0)
    parser.add_argument("--reward-win", type=float, default=100.0)
    parser.add_argument("--reward-death", type=float, default=-50.0)
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=0.02,
        help="Training-only reward scale (reported evaluation stays raw).",
    )
    parser.add_argument("--max-combat-turns", type=int, default=200)
    parser.add_argument("--max-decisions", type=int, default=2_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/metagame_ppo_ironclad"),
        help="Model output path; SB3 appends .zip and metadata uses .json.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("models/metagame_ppo_ironclad_logs"),
        help="Directory for Monitor CSVs and the evaluation metrics CSV.",
    )
    parser.add_argument("--tensorboard-log", type=Path, default=None)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.total_steps <= 0:
        parser.error("--total-steps must be positive")
    if args.n_envs <= 0 or args.n_steps <= 0 or args.batch_size <= 0:
        parser.error("--n-envs, --n-steps and --batch-size must be positive")
    if args.eval_every_steps <= 0 or args.eval_episodes <= 0:
        parser.error("--eval-every-steps and --eval-episodes must be positive")
    if args.patience <= 0:
        parser.error("--patience must be positive")
    if args.reward_scale <= 0.0:
        parser.error("--reward-scale must be positive")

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
    reward_config = MetagameRunRewardConfig(
        floor_value=args.reward_floor,
        elite_floor_value=args.reward_elite_floor,
        boss_floor_value=args.reward_boss_floor,
        hp_potential_kappa=args.reward_hp_potential,
        run_win=args.reward_win,
        death=args.reward_death,
    )
    encoder = MetagameObservationEncoder()
    env_config = {
        "character_id": args.character,
        "ascension_level": args.ascension,
        "reward_scale": args.reward_scale,
        "max_combat_turns": args.max_combat_turns,
        "max_decisions": args.max_decisions,
        "n_envs": args.n_envs,
        "combat_policy": spec.describe(),
    }
    training_config = {
        "total_steps": args.total_steps,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "learning_rate": args.learning_rate,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip_range": args.clip_range,
        "target_kl": args.target_kl or None,
        "ent_coef": args.ent_coef,
        "vf_coef": args.vf_coef,
        "max_grad_norm": args.max_grad_norm,
        "hidden_state": args.hidden_state,
        "hidden_candidate": args.hidden_candidate,
        "score_hidden": args.score_hidden,
        "seed": args.seed,
        "eval_every_steps": args.eval_every_steps,
        "eval_episodes": args.eval_episodes,
        "patience": args.patience,
    }
    eval_seeds = tuple(
        args.seed + args.eval_seed_offset + index
        for index in range(args.eval_episodes)
    )

    logging.info(
        "state_size=%d candidate_size=%d max_candidates=%d",
        encoder.state_size,
        encoder.candidate_size,
        encoder.max_candidates,
    )
    vec_env = make_metagame_vec_env(
        spec,
        n_envs=args.n_envs,
        log_dir=args.log_dir,
        character_id=args.character,
        ascension_level=args.ascension,
        reward_config=reward_config,
        reward_scale=args.reward_scale,
        max_combat_turns=args.max_combat_turns,
        max_decisions=args.max_decisions,
    )
    model = make_metagame_ppo(
        env=vec_env,
        encoder=encoder,
        hidden_state=args.hidden_state,
        hidden_candidate=args.hidden_candidate,
        score_hidden=args.score_hidden,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        target_kl=(args.target_kl or None),
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        device=args.device,
        tensorboard_log=(
            str(args.tensorboard_log) if args.tensorboard_log else None
        ),
        verbose=args.verbose,
    )
    parameter_count = sum(
        parameter.numel() for parameter in model.policy.parameters()
    )
    logging.info("policy parameters: %d", parameter_count)

    metrics_path = args.output.with_suffix(".csv")
    callback = make_best_checkpoint_callback(
        encoder=encoder,
        combat_spec=spec,
        evaluation_seeds=eval_seeds,
        eval_every_steps=args.eval_every_steps,
        patience=args.patience,
        output_path=args.output,
        metrics_path=metrics_path,
        reward_config=reward_config,
        reward_scale=args.reward_scale,
        env_config=env_config,
        training_config=training_config,
        character_id=args.character,
        ascension_level=args.ascension,
        max_combat_turns=args.max_combat_turns,
        max_decisions=args.max_decisions,
        retain_all=args.save_all_evals,
    )
    try:
        model.learn(
            total_timesteps=args.total_steps,
            callback=callback,
            progress_bar=False,
        )
    finally:
        vec_env.close()

    archive_path = args.output.with_suffix(".zip")
    best_model = model
    if callback.saved_best and archive_path.is_file():
        try:
            from sb3_contrib import MaskablePPO

            best_model = MaskablePPO.load(archive_path, device=args.device)
            logging.info("loaded best checkpoint from %s", archive_path)
        except ImportError:  # pragma: no cover - optional dependency
            logging.warning("could not reload best checkpoint; using final model")

    final_metrics: dict[str, float] = {}
    if args.final_eval_episodes > 0:
        final_seeds = tuple(
            args.seed + args.final_eval_seed_offset + index
            for index in range(args.final_eval_episodes)
        )
        from sts2_env.metagame_env import build_combat_policy

        evaluation = evaluate_metagame_policy(
            model=best_model,
            seeds=final_seeds,
            combat_policy=build_combat_policy(spec),
            observation_encoder=encoder,
            character_id=args.character,
            ascension_level=args.ascension,
            reward_config=reward_config,
            max_combat_turns=args.max_combat_turns,
            max_decisions=args.max_decisions,
        )
        final_metrics = {
            "seeds": list(final_seeds),
            **evaluation.metrics(),
        }
        logging.info("final evaluation: %s", final_metrics)

    save_policy_metadata(
        args.output,
        encoder=encoder,
        reward_config=reward_config,
        reward_scale=args.reward_scale,
        env_config=env_config,
        training_config={
            **training_config,
            "evaluations": callback.evaluations,
            "best_mean_floor": callback.best_mean_floor,
            "best_timesteps": callback.best_timesteps,
            "stopped_early": callback.stopped_early,
            "timesteps": int(best_model.num_timesteps),
        },
        evaluation=(
            final_metrics
            if final_metrics
            else (
                {
                    "seeds": list(eval_seeds),
                    **(callback.best_metrics or callback.last_metrics),
                }
                if (callback.best_metrics or callback.last_metrics)
                else None
            )
        ),
        complete=True,
    )
    logging.info(
        "saved metagame policy %s (metadata %s, metrics %s)",
        archive_path,
        policy_metadata_path(args.output),
        metrics_path,
    )


if __name__ == "__main__":
    main()
