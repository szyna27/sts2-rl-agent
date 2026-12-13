"""Head-to-head evaluation: 1-turn Beam Search vs combat heuristics (and optional PPO).

Runs all policies on identical fixed seeds, encounters, decks, and relics so
win-rate, HP-loss, turn-count, and runtime comparisons are paired and fair.

Examples:
    # Fast Act 1 full-run benchmark (30 fights per encounter type)
    python scripts/evaluate_combat_search.py --suite act1_fullrun --games 30

    # Full Act 1 strong-deck boss control (directly comparable to TRAINING_REPORT §8)
    python scripts/evaluate_combat_search.py --suite strong_deck_bosses --games 100 \
        --output models/beam_search_strong_deck_bosses.csv

    # Sensitivity sweep over beam width
    python scripts/evaluate_combat_search.py --suite strong_deck_bosses --games 60 \
        --beam-widths 1 4 8 16 --output models/beam_search_width_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sts2_env.combat_search import (
    BeamSearchCombatAgent,
    SearchConfig,
    create_strong_act1_ironclad_deck,
)
from sts2_env.gym_env.combat_env import STS2CombatEnv
from sts2_env.heuristics import HeuristicName, choose_heuristic_action


def _wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (
        z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    ) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _encounter_pools_for_act(act: int) -> dict[str, list[Any]]:
    if act == 1:
        from sts2_env.encounters import act1 as mod
    elif act == 2:
        from sts2_env.encounters import act2 as mod
    elif act == 3:
        from sts2_env.encounters import act3 as mod
    else:
        raise ValueError(f"Unsupported act: {act}")
    return {
        "weak": list(mod.WEAK_ENCOUNTERS),
        "normal": list(mod.NORMAL_ENCOUNTERS),
        "elite": list(mod.ELITE_ENCOUNTERS),
        "boss": list(mod.BOSS_ENCOUNTERS),
    }


def _make_selector(
    policy_name: str,
    *,
    beam_width: int,
    max_depth: int,
    max_expansions: int,
    use_potions: bool,
    ppo_model: Any | None = None,
):
    if policy_name in ("attack_first", "block_first", "block_without_wasting"):
        heuristic: HeuristicName = policy_name  # type: ignore[assignment]
        return lambda combat, mask, _obs: choose_heuristic_action(
            combat, mask, heuristic
        )

    if policy_name.startswith("beam_search"):
        agent = BeamSearchCombatAgent(
            SearchConfig(
                beam_width=beam_width,
                max_depth=max_depth,
                max_node_expansions=max_expansions,
                use_potions=use_potions,
            )
        )
        return lambda combat, mask, _obs, _a=agent: _a.select_action(combat, mask)

    if policy_name == "ppo":
        if ppo_model is None:
            raise ValueError("PPO policy requested without --ppo-model")

        def _ppo_select(_combat, mask, obs):
            action, _ = ppo_model.predict(
                obs, action_masks=mask, deterministic=True
            )
            return int(action)

        return _ppo_select

    raise ValueError(f"Unknown policy: {policy_name}")


def _evaluate_policy_on_pool(
    policy_name: str,
    *,
    act: int,
    encounter_type: str,
    encounter_pool: list[Any],
    seeds: list[int],
    profile: str,
    character: str,
    max_turns: int,
    beam_width: int,
    max_depth: int,
    max_expansions: int,
    use_potions: bool,
    deck_override: list[Any] | None = None,
    relics_override: tuple[str, ...] | None = None,
    ppo_model: Any | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = STS2CombatEnv(
        encounter_pool=encounter_pool,
        character_id=character,
        training_act=act,
        profile=profile,
        max_turns=max_turns,
        deck_override=deck_override,
        relics_override=relics_override,
    )
    selector = _make_selector(
        policy_name,
        beam_width=beam_width,
        max_depth=max_depth,
        max_expansions=max_expansions,
        use_potions=use_potions,
        ppo_model=ppo_model,
    )

    rows: list[dict[str, Any]] = []
    wins = 0
    stalls = 0
    total_turns = 0
    total_hp_lost = 0
    t_start = time.perf_counter()

    for seed in seeds:
        obs, info = env.reset(seed=seed)
        assert env.combat is not None
        start_hp = env.combat.player.current_hp
        encounter_id = env.current_encounter_id or "unknown"

        step_guard = 0
        terminated = False
        truncated = False
        while not (terminated or truncated) and step_guard < 2_000:
            step_guard += 1
            action = selector(env.combat, info["action_mask"], obs)
            obs, _, terminated, truncated, info = env.step(int(action))

        assert env.combat is not None
        won = int(bool(env.combat.player_won))
        stalled = int(not terminated)
        turns = int(env.combat.round_number)
        hp_lost = max(0, start_hp - env.combat.player.current_hp)

        wins += won
        stalls += stalled
        total_turns += turns
        total_hp_lost += hp_lost
        rows.append(
            {
                "policy": policy_name,
                "act": act,
                "encounter_type": encounter_type,
                "encounter_id": encounter_id,
                "seed": seed,
                "won": won,
                "stalled": stalled,
                "turns": turns,
                "hp_lost": hp_lost,
                "end_hp": env.combat.player.current_hp,
            }
        )

    elapsed_s = time.perf_counter() - t_start
    n = len(seeds)
    lo, hi = _wilson_ci(wins, n)
    summary = {
        "policy": policy_name,
        "act": act,
        "encounter_type": encounter_type,
        "n": n,
        "wins": wins,
        "win_rate": wins / n if n else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "stalls": stalls,
        "mean_turns": total_turns / n if n else 0.0,
        "mean_hp_lost": total_hp_lost / n if n else 0.0,
        "ms_per_fight": (elapsed_s * 1000.0) / n if n else 0.0,
    }
    return summary, rows


def _print_summary_table(summaries: list[dict[str, Any]]) -> None:
    print()
    header = (
        f"{'Policy':<24} {'Type':<8} {'N':>4} {'Win%':>7} "
        f"{'95% CI':<17} {'Stalls':>6} {'Turns':>6} {'HP lost':>8} {'ms/fight':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in summaries:
        ci_str = f"[{row['ci_low']*100:4.1f}%, {row['ci_high']*100:4.1f}%]"
        print(
            f"{row['policy']:<24} {row['encounter_type']:<8} {row['n']:>4} "
            f"{row['win_rate']*100:>6.1f}% {ci_str:<17} "
            f"{row['stalls']:>6} {row['mean_turns']:>6.2f} {row['mean_hp_lost']:>8.1f} "
            f"{row['ms_per_fight']:>9.1f}"
        )


def _print_per_boss_breakdown(rows: list[dict[str, Any]]) -> None:
    boss_rows = [r for r in rows if r["encounter_type"] == "boss"]
    if not boss_rows:
        return
    policies = list(dict.fromkeys(r["policy"] for r in boss_rows))
    bosses = sorted({r["encounter_id"] for r in boss_rows})
    print("\nPer-boss breakdown:")
    header = f"{'Policy':<24}" + "".join(f" {b.replace('setup_', '').replace('_boss', ''):>18}" for b in bosses)
    print(header)
    print("-" * len(header))
    for policy in policies:
        line = f"{policy:<24}"
        for boss in bosses:
            subset = [
                r for r in boss_rows if r["policy"] == policy and r["encounter_id"] == boss
            ]
            w = sum(r["won"] for r in subset)
            n = len(subset)
            pct = (100.0 * w / n) if n else 0.0
            line += f" {f'{pct:4.1f}% ({w}/{n})':>18}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 1-turn Beam Search against heuristics and optional PPO on shared seeds."
    )
    parser.add_argument(
        "--suite",
        choices=("act1_fullrun", "strong_deck_bosses", "act_all"),
        default="act1_fullrun",
        help=(
            "act1_fullrun: Act 1 weak/normal/elite/boss with full_run profile; "
            "strong_deck_bosses: Act 1 bosses with the curated 18-card upgraded deck; "
            "act_all: chosen --act and --types with --profile."
        ),
    )
    parser.add_argument("--act", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument(
        "--profile", choices=("basic", "full_run"), default="full_run"
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=("weak", "normal", "elite", "boss"),
        default=None,
        help="Encounter types to evaluate (overrides suite default).",
    )
    parser.add_argument("--games", type=int, default=30, help="Fights per encounter type.")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument(
        "--beam-widths",
        type=int,
        nargs="+",
        default=None,
        help="Optional sensitivity sweep across multiple beam widths.",
    )
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--max-expansions", type=int, default=120)
    parser.add_argument(
        "--use-potions",
        action="store_true",
        help="Allow Beam Search to consider legal potion actions.",
    )
    parser.add_argument(
        "--skip-heuristics",
        action="store_true",
        help="Evaluate only Beam Search (and optional PPO).",
    )
    parser.add_argument(
        "--ppo-model",
        type=Path,
        default=None,
        help="Optional MaskablePPO .zip checkpoint to include on the exact same seeds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV path for the summary table (per-fight rows go to *_rows.csv).",
    )
    args = parser.parse_args()

    act = 1 if args.suite in ("act1_fullrun", "strong_deck_bosses") else args.act
    profile = "full_run" if args.suite in ("act1_fullrun", "strong_deck_bosses") else args.profile

    if args.types is not None:
        encounter_types = list(args.types)
    elif args.suite == "strong_deck_bosses":
        encounter_types = ["boss"]
    else:
        encounter_types = ["weak", "normal", "elite", "boss"]

    deck_override = None
    relics_override = None
    if args.suite == "strong_deck_bosses":
        deck_override, relics_override = create_strong_act1_ironclad_deck()

    ppo_model = None
    if args.ppo_model is not None:
        from sb3_contrib import MaskablePPO

        ppo_model = MaskablePPO.load(str(args.ppo_model), device="cpu")

    policies: list[tuple[str, int]] = []
    if not args.skip_heuristics:
        policies.extend(
            [
                ("attack_first", args.beam_width),
                ("block_first", args.beam_width),
                ("block_without_wasting", args.beam_width),
            ]
        )
    if ppo_model is not None:
        policies.append(("ppo", args.beam_width))
    if args.beam_widths:
        for width in args.beam_widths:
            policies.append((f"beam_search_w{width}", width))
    else:
        policies.append((f"beam_search_w{args.beam_width}", args.beam_width))

    pools = _encounter_pools_for_act(act)
    rng = np.random.default_rng(args.seed)
    seeds_by_type = {
        etype: [int(s) for s in rng.integers(1, 2_000_000_000, size=args.games)]
        for etype in encounter_types
    }

    print(
        f"Suite: {args.suite} | Act {act} | profile={profile} | "
        f"games/type={args.games} | depth={args.max_depth} | "
        f"expansions={args.max_expansions} | potions={args.use_potions}"
    )

    all_summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for etype in encounter_types:
        pool = pools[etype]
        seeds = seeds_by_type[etype]
        for policy_name, width in policies:
            summary, rows = _evaluate_policy_on_pool(
                policy_name,
                act=act,
                encounter_type=etype,
                encounter_pool=pool,
                seeds=seeds,
                profile=profile,
                character=args.character,
                max_turns=args.max_turns,
                beam_width=width,
                max_depth=args.max_depth,
                max_expansions=args.max_expansions,
                use_potions=args.use_potions,
                deck_override=deck_override,
                relics_override=relics_override,
                ppo_model=ppo_model,
            )
            all_summaries.append(summary)
            all_rows.extend(rows)

    _print_summary_table(all_summaries)
    _print_per_boss_breakdown(all_rows)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(all_summaries)

        rows_path = args.output.with_name(f"{args.output.stem}_rows{args.output.suffix}")
        with rows_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved summary to {args.output} and per-fight rows to {rows_path}")


if __name__ == "__main__":
    main()
