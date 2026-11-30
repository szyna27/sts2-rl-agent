"""Benchmark: measure combats per second for single and vectorized envs."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sts2_env.gym_env.combat_env import STS2CombatEnv


def _make_env() -> STS2CombatEnv:
    return STS2CombatEnv()


def _build_vec_env(n_envs: int):
    """Build one combat simulator per worker process."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    return SubprocVecEnv([_make_env for _ in range(n_envs)])


def _benchmark_single_env(n_episodes: int, seed: int) -> dict[str, float]:
    env = STS2CombatEnv()
    rng = np.random.RandomState(seed)
    total_steps = 0
    wins = 0
    losses = 0

    start = time.perf_counter()
    for episode_seed in range(n_episodes):
        _, info = env.reset(seed=seed + episode_seed)
        done = False
        while not done:
            valid = np.flatnonzero(info["action_mask"])
            action = int(rng.choice(valid))
            _, reward, terminated, truncated, info = env.step(action)
            total_steps += 1
            done = terminated or truncated
            if terminated:
                if reward > 0:
                    wins += 1
                else:
                    losses += 1
    elapsed = time.perf_counter() - start
    env.close()
    return {
        "elapsed": elapsed,
        "steps": total_steps,
        "wins": wins,
        "losses": losses,
        "truncated": n_episodes - wins - losses,
    }


def _benchmark_vec_env(n_episodes: int, n_envs: int, seed: int) -> dict[str, float]:
    env = _build_vec_env(n_envs)
    rng = np.random.RandomState(seed)
    completed = 0
    total_steps = 0
    wins = 0
    losses = 0

    start = time.perf_counter()
    env.reset()
    while completed < n_episodes:
        masks = np.stack(env.env_method("action_masks"))
        actions = np.array(
            [int(rng.choice(np.flatnonzero(mask))) for mask in masks]
        )
        _, rewards, dones, infos = env.step(actions)
        total_steps += n_envs
        for index, done in enumerate(dones):
            if not done:
                continue
            completed += 1
            if infos[index].get("TimeLimit.truncated", False):
                continue
            if rewards[index] > 0:
                wins += 1
            else:
                losses += 1
    elapsed = time.perf_counter() - start
    env.close()
    return {
        "elapsed": elapsed,
        "steps": total_steps,
        "wins": wins,
        "losses": losses,
        "truncated": completed - wins - losses,
    }


def benchmark(
    n_episodes: int = 1000,
    *,
    n_envs: int = 1,
    seed: int = 42,
) -> dict[str, float]:
    """Measure episode and step throughput for one or many combat envs."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    if n_envs <= 0:
        raise ValueError("n_envs must be positive")

    if n_envs == 1:
        stats = _benchmark_single_env(n_episodes, seed)
    else:
        stats = _benchmark_vec_env(n_episodes, n_envs, seed)

    elapsed = stats["elapsed"]
    print(f"Environments:   {n_envs}")
    print(f"Episodes:       {n_episodes}")
    print(f"Total steps:    {stats['steps']}")
    print(f"Time:           {elapsed:.2f}s")
    print(f"Episodes/sec:   {n_episodes / elapsed:.0f}")
    print(f"Steps/sec:      {stats['steps'] / elapsed:.0f}")
    print(f"Avg steps/ep:   {stats['steps'] / n_episodes:.1f}")
    print(f"Win rate:       {stats['wins'] / n_episodes:.1%}")
    print(
        f"Wins: {stats['wins']}, Losses: {stats['losses']}, "
        f"Truncated: {stats['truncated']}"
    )
    return {**stats, "episodes": n_episodes, "n_envs": n_envs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    benchmark(args.episodes, n_envs=args.n_envs, seed=args.seed)
