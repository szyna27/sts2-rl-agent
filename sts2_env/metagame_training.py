"""Training loop for the full-run metagame state-value model."""

from __future__ import annotations

import logging
import random
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from sts2_env.run.run_manager import RunManager
from sts2_env.core.combat import CombatState
from sts2_env.core.constants import ACTION_END_TURN
from sts2_env.core.enums import RoomType
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    get_action_mask,
    is_potion_action,
)
from sts2_env.gym_env.observation import encode_observation
from sts2_env.heuristics import HeuristicName, choose_heuristic_action
from sts2_env.metagame import (
    METAGAME_MAX_DECISIONS,
    MetagameAgent,
    MetagameStateEncoder,
    StateValueNetwork,
    save_metagame_checkpoint,
)

logger = logging.getLogger(__name__)

CombatPolicy = Callable[[CombatState], int]
ProgressCallback = Callable[[int, float, bool, int, int], None]
CheckpointCallback = Callable[
    [int, "StateValueNetwork", "MetagameStateEncoder", "MetagameTrainingResult"], None
]
Transition = tuple[np.ndarray, float, np.ndarray, bool]


@dataclass(frozen=True)
class MetagameRewardConfig:
    """Weights for the shaping terms of one full-run decision."""

    per_floor: float = 1.0
    elite_win: float = 10.0
    boss_win: float = 50.0
    run_win: float = 100.0
    death: float = -50.0


@dataclass(frozen=True)
class MetagameTrainingResult:
    episode_returns: tuple[float, ...]
    episode_wins: tuple[bool, ...]
    decision_counts: tuple[int, ...]
    updates: int


@dataclass(frozen=True)
class MetagameEvaluationResult:
    """Greedy full-run metrics collected on a fixed seed list."""

    seeds: tuple[int, ...]
    episode_returns: tuple[float, ...]
    episode_wins: tuple[bool, ...]
    floors_reached: tuple[int, ...]
    act_indices: tuple[int, ...]
    boss_reached: tuple[bool, ...]
    decision_counts: tuple[int, ...]

    @property
    def win_rate(self) -> float:
        return sum(self.episode_wins) / len(self.episode_wins)

    @property
    def mean_return(self) -> float:
        return sum(self.episode_returns) / len(self.episode_returns)

    @property
    def mean_floor(self) -> float:
        return sum(self.floors_reached) / len(self.floors_reached)

    @property
    def boss_reach_rate(self) -> float:
        return sum(self.boss_reached) / len(self.boss_reached)

    @property
    def mean_decisions(self) -> float:
        return sum(self.decision_counts) / len(self.decision_counts)

    def metrics(self) -> dict[str, float]:
        return {
            "episodes": float(len(self.episode_returns)),
            "win_rate": self.win_rate,
            "mean_return": self.mean_return,
            "mean_floor": self.mean_floor,
            "boss_reach_rate": self.boss_reach_rate,
            "mean_decisions": self.mean_decisions,
        }


@dataclass(frozen=True)
class EpisodeOutcome:
    episode_return: float
    decisions: int
    won: bool
    floors_reached: int
    act_index: int
    boss_reached: bool
    transitions: tuple[Transition, ...]


def compute_metagame_reward(
    *,
    floors_advanced: int = 0,
    elite_won: bool = False,
    boss_won: bool = False,
    run_won: bool = False,
    died: bool = False,
    config: MetagameRewardConfig | None = None,
) -> float:
    """Apply long-term progression and terminal rewards to one run decision."""
    if floors_advanced < 0:
        raise ValueError("floors_advanced must be non-negative")
    if run_won and died:
        raise ValueError("A run cannot be both won and lost")
    weights = config or MetagameRewardConfig()
    return (
        float(floors_advanced) * weights.per_floor
        + (weights.elite_win if elite_won else 0.0)
        + (weights.boss_win if boss_won else 0.0)
        + (weights.run_win if run_won else weights.death if died else 0.0)
    )


def make_heuristic_combat_policy(heuristic: HeuristicName) -> CombatPolicy:
    """Create a fixed combat policy for warm-start metagame runs."""
    def select_action(combat: CombatState) -> int:
        mask = get_action_mask(combat)
        action = choose_heuristic_action(combat, mask, heuristic)
        if action < 0 or action >= len(mask) or not mask[action]:
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                raise ValueError("No legal combat actions available")
            action = int(legal[0])
        return action

    return select_action


def make_maskable_ppo_combat_policy(
    model: Any,
    *,
    expected_observation_size: int | None = None,
) -> CombatPolicy:
    """Wrap a trained MaskablePPO combat model as a frozen run policy."""
    if expected_observation_size is None:
        shape = getattr(getattr(model, "observation_space", None), "shape", None)
        if shape:
            expected_observation_size = int(np.prod(shape))

    def select_action(combat: CombatState) -> int:
        observation = encode_observation(combat)
        if (
            expected_observation_size is not None
            and observation.shape[0] != expected_observation_size
        ):
            raise ValueError(
                "Combat model expects "
                f"{expected_observation_size} observation features but the "
                f"simulator produced {observation.shape[0]}; retrain the model "
                "or update the observation encoder"
            )
        action, _ = model.predict(
            observation,
            deterministic=True,
            action_masks=get_action_mask(combat).astype(np.bool_),
        )
        return int(np.asarray(action).item())

    return select_action


def _play_run_episode(
    manager: RunManager,
    combat_policy: CombatPolicy,
    *,
    agent: MetagameAgent,
    rng: np.random.Generator | None,
    exploration_rate_schedule: Callable[[int], float],
    reward_config: MetagameRewardConfig,
    max_combat_turns: int,
    max_decisions: int = METAGAME_MAX_DECISIONS,
) -> EpisodeOutcome:
    """Play one full run, resolving every combat with the frozen policy."""
    episode_return = 0.0
    decisions = 0
    boss_reached = False
    transitions: list[Transition] = []

    while not manager.is_over:
        if manager.phase == RunManager.PHASE_COMBAT:
            _resolve_combat(manager, combat_policy, max_combat_turns)
            continue

        if decisions >= max_decisions:
            logger.warning(
                "Run hit max_decisions=%d at floor %d in %s; ending as a loss",
                max_decisions,
                manager.run_state.total_floor,
                manager.phase,
            )
            manager.run_state.player.current_hp = 0
            manager.run_state.lose_run()
            break

        actions = manager.get_available_actions()
        if not actions:
            raise RuntimeError(
                f"RunManager has no actions during {manager.phase}"
            )
        selected_action, selected_candidate = agent.choose_action(
            manager,
            rng=rng,
            exploration_rate=exploration_rate_schedule(decisions),
        )

        floor_before = manager.run_state.total_floor
        room_type = manager._current_room_type
        result = manager.take_action(selected_action)
        if result.get("success") is False:
            raise RuntimeError(
                f"RunManager rejected chosen action {selected_action!r}: {result}"
            )
        combat_won = False
        if manager.phase == RunManager.PHASE_COMBAT:
            combat_won = _resolve_combat(
                manager,
                combat_policy,
                max_combat_turns,
            )
            if room_type is None:
                room_type = manager._current_room_type
        if room_type == RoomType.BOSS:
            boss_reached = True

        reward = compute_metagame_reward(
            floors_advanced=max(
                0, manager.run_state.total_floor - floor_before
            ),
            elite_won=combat_won and room_type == RoomType.ELITE,
            boss_won=combat_won and room_type == RoomType.BOSS,
            run_won=manager.is_over and manager.player_won,
            died=manager.is_over and not manager.player_won,
            config=reward_config,
        )

        next_state = agent.encoder.encode_manager(manager)
        transitions.append(
            (
                selected_candidate,
                reward,
                next_state,
                manager.is_over,
            )
        )
        episode_return += reward
        decisions += 1

    return EpisodeOutcome(
        episode_return=episode_return,
        decisions=decisions,
        won=manager.player_won,
        floors_reached=manager.run_state.total_floor,
        act_index=manager.run_state.current_act_index,
        boss_reached=boss_reached,
        transitions=tuple(transitions),
    )


def evaluate_metagame(
    *,
    model: StateValueNetwork,
    encoder: MetagameStateEncoder,
    combat_policy: CombatPolicy,
    seeds: Sequence[int],
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    reward_config: MetagameRewardConfig | None = None,
    max_combat_turns: int = 200,
    max_decisions: int = METAGAME_MAX_DECISIONS,
    exploration_rate: float = 0.0,
    exploration_seed: int = 0,
) -> MetagameEvaluationResult:
    """Evaluate a selection policy on a fixed seed list with frozen combat."""
    if not seeds:
        raise ValueError("seeds must not be empty")
    if not 0.0 <= exploration_rate <= 1.0:
        raise ValueError("exploration_rate must be between 0 and 1")
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    weights = reward_config or MetagameRewardConfig()
    agent = MetagameAgent(model, encoder)
    rng = np.random.default_rng(exploration_seed) if exploration_rate > 0.0 else None

    episode_returns: list[float] = []
    episode_wins: list[bool] = []
    floors_reached: list[int] = []
    act_indices: list[int] = []
    boss_reached: list[bool] = []
    decision_counts: list[int] = []

    for seed in seeds:
        manager = RunManager(
            seed=seed,
            character_id=character_id,
            ascension_level=ascension_level,
        )
        outcome = _play_run_episode(
            manager,
            combat_policy,
            agent=agent,
            rng=rng,
            exploration_rate_schedule=lambda _: exploration_rate,
            reward_config=weights,
            max_combat_turns=max_combat_turns,
            max_decisions=max_decisions,
        )
        episode_returns.append(outcome.episode_return)
        episode_wins.append(outcome.won)
        floors_reached.append(outcome.floors_reached)
        act_indices.append(outcome.act_index)
        boss_reached.append(outcome.boss_reached)
        decision_counts.append(outcome.decisions)

    return MetagameEvaluationResult(
        seeds=tuple(seeds),
        episode_returns=tuple(episode_returns),
        episode_wins=tuple(episode_wins),
        floors_reached=tuple(floors_reached),
        act_indices=tuple(act_indices),
        boss_reached=tuple(boss_reached),
        decision_counts=tuple(decision_counts),
    )


def train_metagame(
    *,
    episodes: int,
    combat_policy: CombatPolicy,
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    seed: int = 0,
    gamma: float = 0.99,
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    replay_capacity: int = 20_000,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_decisions: int = 10_000,
    target_update_interval: int = 100,
    max_combat_turns: int = 200,
    max_decisions: int = METAGAME_MAX_DECISIONS,
    hidden_size: int = 256,
    reward_config: MetagameRewardConfig | None = None,
    checkpoint_every: int = 0,
    checkpoint_callback: CheckpointCallback | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[StateValueNetwork, MetagameStateEncoder, MetagameTrainingResult]:
    """Train a state-value network on complete runs with frozen combat."""
    _validate_training_options(
        episodes=episodes,
        gamma=gamma,
        learning_rate=learning_rate,
        batch_size=batch_size,
        replay_capacity=replay_capacity,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay_decisions=epsilon_decay_decisions,
        target_update_interval=target_update_interval,
        max_combat_turns=max_combat_turns,
        max_decisions=max_decisions,
    )
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    weights = reward_config or MetagameRewardConfig()
    rng = np.random.default_rng(seed)
    replay_rng = random.Random(seed)
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size)
    target_model = StateValueNetwork(encoder.observation_size, hidden_size)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    replay: deque[Transition] = deque(maxlen=replay_capacity)

    episode_returns: list[float] = []
    episode_wins: list[bool] = []
    decision_counts: list[int] = []
    updates = 0
    total_decisions = 0

    for episode in range(episodes):
        manager = RunManager(
            seed=seed + episode,
            character_id=character_id,
            ascension_level=ascension_level,
        )
        agent = MetagameAgent(model, encoder)

        def exploration_rate_schedule(
            decision_index: int,
            *,
            decisions_so_far: int = total_decisions,
        ) -> float:
            progress = min(
                (decisions_so_far + decision_index) / epsilon_decay_decisions,
                1.0,
            )
            return epsilon_start + progress * (epsilon_end - epsilon_start)

        outcome = _play_run_episode(
            manager,
            combat_policy,
            agent=agent,
            rng=rng,
            exploration_rate_schedule=exploration_rate_schedule,
            reward_config=weights,
            max_combat_turns=max_combat_turns,
            max_decisions=max_decisions,
        )

        for transition in outcome.transitions:
            replay.append(transition)
            updates += _train_from_replay(
                model,
                target_model,
                optimizer,
                replay,
                replay_rng,
                batch_size=batch_size,
                gamma=gamma,
            )
            if updates and updates % target_update_interval == 0:
                target_model.load_state_dict(model.state_dict())

        total_decisions += outcome.decisions
        episode_returns.append(outcome.episode_return)
        episode_wins.append(outcome.won)
        decision_counts.append(outcome.decisions)
        if progress_callback is not None:
            progress_callback(
                episode + 1,
                outcome.episode_return,
                outcome.won,
                outcome.decisions,
                updates,
            )
        if (
            checkpoint_callback is not None
            and checkpoint_every > 0
            and (episode + 1) % checkpoint_every == 0
        ):
            checkpoint_callback(
                episode + 1,
                model,
                encoder,
                MetagameTrainingResult(
                    episode_returns=tuple(episode_returns),
                    episode_wins=tuple(episode_wins),
                    decision_counts=tuple(decision_counts),
                    updates=updates,
                ),
            )

    return (
        model,
        encoder,
        MetagameTrainingResult(
            episode_returns=tuple(episode_returns),
            episode_wins=tuple(episode_wins),
            decision_counts=tuple(decision_counts),
            updates=updates,
        ),
    )


def save_trained_metagame(
    path: str,
    model: StateValueNetwork,
    encoder: MetagameStateEncoder,
    result: MetagameTrainingResult,
    *,
    character_id: str,
    ascension_level: int,
    combat_model: str,
    seed: int,
    reward_config: MetagameRewardConfig | None = None,
    eval_result: MetagameEvaluationResult | None = None,
    complete: bool = True,
) -> str:
    """Persist weights and reproducibility information for a training run."""
    weights = reward_config or MetagameRewardConfig()
    metadata: dict[str, Any] = {
        "character_id": character_id,
        "ascension_level": ascension_level,
        "combat_model": combat_model,
        "seed": seed,
        "episodes": len(result.episode_returns),
        "episode_returns": list(result.episode_returns),
        "episode_wins": list(result.episode_wins),
        "decision_counts": list(result.decision_counts),
        "updates": result.updates,
        "combat_policy_frozen": True,
        "complete": complete,
        "reward": {
            "per_floor": weights.per_floor,
            "elite_win": weights.elite_win,
            "boss_win": weights.boss_win,
            "run_win": weights.run_win,
            "death": weights.death,
        },
    }
    if eval_result is not None:
        metadata["evaluation"] = {
            "seeds": list(eval_result.seeds),
            **eval_result.metrics(),
        }
    checkpoint_path = save_metagame_checkpoint(
        path,
        model,
        encoder,
        training_metadata=metadata,
    )
    return str(checkpoint_path)


def _resolve_combat(
    manager: RunManager,
    combat_policy: CombatPolicy,
    max_combat_turns: int,
) -> bool:
    combat = manager.get_combat_state()
    if combat is None:
        raise RuntimeError("RunManager entered combat without a CombatState")
    max_steps = max_combat_turns * 10
    steps = 0
    seen_choice_states: set[tuple[str, int, frozenset[int]]] = set()
    while not combat.is_over:
        steps += 1
        if combat.turn_count > max_combat_turns or steps > max_steps:
            pending = combat.pending_choice
            logger.warning(
                "Combat hit step limit (turn=%d, steps=%d, pending=%s); "
                "ending as a loss",
                combat.turn_count,
                steps,
                pending.prompt if pending is not None else None,
            )
            manager.run_state.player.current_hp = 0
            manager.run_state.lose_run()
            return False
        mask = get_action_mask(combat)
        if not mask.any():
            raise ValueError(
                "Combat has no legal actions "
                f"(turn={combat.turn_count}, phase={manager.phase})"
            )
        action = int(combat_policy(combat))
        choice = combat.pending_choice
        if choice is not None:
            key = (choice.prompt, choice.num_options, frozenset(choice.selected_indices))
            if key in seen_choice_states and mask[ACTION_END_TURN]:
                # A deterministic policy can toggle the same option forever.
                # Once a selection state repeats, confirm it when possible.
                action = ACTION_END_TURN
            else:
                seen_choice_states.add(key)
        if action < 0 or action >= len(mask) or not mask[action]:
            raise ValueError(f"Frozen combat policy returned illegal action {action}")
        result = _apply_combat_action(manager, combat, action)
        if result.get("success") is False:
            raise RuntimeError(f"Combat action failed: {result}")
    return combat.player_won


def _apply_combat_action(
    manager: RunManager,
    combat: CombatState,
    action: int,
) -> dict[str, Any]:
    if combat.pending_choice is not None:
        if action == ACTION_END_TURN:
            return manager.take_action({"action": "confirm_choice"})
        return manager.take_action({"action": "choose", "index": action - 1})
    if action == ACTION_END_TURN:
        return manager.take_action({"action": "end_turn"})
    if is_potion_action(action):
        slot, target = action_to_potion_and_target(action)
        if slot is None:
            raise ValueError(f"Invalid potion action index {action}")
        return manager.take_action(
            {
                "action": "use_potion",
                "slot_index": slot,
                "target_index": target,
            }
        )
    hand_index, target = action_to_card_and_target(action)
    if hand_index is None:
        return manager.take_action({"action": "end_turn"})
    card_action: dict[str, Any] = {
        "action": "play_card",
        "hand_index": hand_index,
    }
    if target is not None:
        card_action["target_index"] = target
    return manager.take_action(card_action)


def _train_from_replay(
    model: StateValueNetwork,
    target_model: StateValueNetwork,
    optimizer: torch.optim.Optimizer,
    replay: deque[tuple[np.ndarray, float, np.ndarray, bool]],
    rng: random.Random,
    *,
    batch_size: int,
    gamma: float,
) -> int:
    if not replay:
        return 0
    batch = rng.sample(replay, min(batch_size, len(replay)))
    states, rewards, next_states, terminal = zip(*batch, strict=True)
    state_tensor = torch.from_numpy(np.stack(states))
    next_state_tensor = torch.from_numpy(np.stack(next_states))
    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    terminal_tensor = torch.tensor(terminal, dtype=torch.float32)
    with torch.no_grad():
        target_values = reward_tensor + gamma * target_model(next_state_tensor) * (
            1.0 - terminal_tensor
        )
    predictions = model(state_tensor)
    loss = nn.functional.smooth_l1_loss(predictions, target_values)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return 1


def _validate_training_options(
    *,
    episodes: int,
    gamma: float,
    learning_rate: float,
    batch_size: int,
    replay_capacity: int,
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay_decisions: int,
    target_update_interval: int,
    max_combat_turns: int,
    max_decisions: int,
) -> None:
    if episodes <= 0 or batch_size <= 0 or replay_capacity <= 0:
        raise ValueError("episodes, batch_size, and replay_capacity must be positive")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("epsilon values must satisfy 0 <= end <= start <= 1")
    if epsilon_decay_decisions <= 0 or target_update_interval <= 0:
        raise ValueError("decay and target update intervals must be positive")
    if max_combat_turns <= 0:
        raise ValueError("max_combat_turns must be positive")
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
