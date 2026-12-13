"""Gymnasium environment for full-run metagame decisions (PPO, schema v3).

One environment step is one metagame decision.  Combat is resolved inside the
step with the frozen combat policy, so the reward of a map move bundles the
room entry, the fight outcome and its HP cost — exactly where the decision was
made.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium
import numpy as np
from gymnasium import spaces

from sts2_env.core.enums import RoomType
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.heuristics import HeuristicName
from sts2_env.metagame_observation import MetagameObservationEncoder
from sts2_env.metagame_reward import (
    MetagameRunRewardConfig,
    compute_metagame_reward_breakdown,
    count_completed_floors,
)
from sts2_env.metagame_training import (
    METAGAME_MAX_DECISIONS,
    _resolve_combat,
    make_heuristic_combat_policy,
    make_maskable_ppo_combat_policy,
)
from sts2_env.run.run_manager import RunManager

logger = logging.getLogger(__name__)

MONITOR_INFO_KEYWORDS = (
    "floor",
    "act",
    "boss_reached",
    "player_won",
    "decisions",
)


@dataclass(frozen=True)
class CombatPolicySpec:
    """How to build the frozen combat policy (model archive, heuristic, or Beam Search)."""

    model_path: str | None = None
    heuristic: HeuristicName | None = None
    beam_search: bool = False
    beam_width: int = 4
    beam_max_depth: int = 8
    beam_max_expansions: int = 60
    beam_use_potions: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        selected = sum(
            (
                self.model_path is not None,
                self.heuristic is not None,
                self.beam_search,
            )
        )
        if selected != 1:
            raise ValueError(
                "Provide exactly one of model_path, heuristic, or beam_search=True"
            )

    def describe(self) -> str:
        if self.model_path is not None:
            return self.model_path
        if self.heuristic is not None:
            return f"heuristic:{self.heuristic}"
        potions_tag = "potions1" if self.beam_use_potions else "potions0"
        return (
            f"beam_search:w{self.beam_width}_d{self.beam_max_depth}"
            f"_e{self.beam_max_expansions}_{potions_tag}"
        )


def build_combat_policy(spec: CombatPolicySpec):
    """Build a frozen combat policy from a spec in the current process."""
    if spec.model_path is not None:
        try:
            from sb3_contrib import MaskablePPO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Loading a combat model requires the optional RL dependencies; "
                "install them with `uv sync --extra rl`."
            ) from exc
        model = MaskablePPO.load(spec.model_path, device=spec.device)
        return make_maskable_ppo_combat_policy(model)
    if spec.beam_search:
        from sts2_env.combat_search import (
            SearchConfig,
            make_beam_search_combat_policy,
        )

        return make_beam_search_combat_policy(
            SearchConfig(
                beam_width=spec.beam_width,
                max_depth=spec.beam_max_depth,
                max_node_expansions=spec.beam_max_expansions,
                use_potions=spec.beam_use_potions,
            )
        )
    if spec.heuristic is None:  # pragma: no cover - guarded by __post_init__
        raise ValueError("CombatPolicySpec has no heuristic")
    return make_heuristic_combat_policy(spec.heuristic)


class MetagameEnv(gymnasium.Env):
    """Full-run metagame environment with frozen combat.

    Observation: ``{"state": Box, "candidates": Box, "mask": Box}``.
    Action: candidate slot index (``Discrete(MAX_CANDIDATES)``), masked to the
    legal slots of the current decision.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        combat_policy,
        *,
        character_id: str = "Ironclad",
        ascension_level: int = 0,
        reward_config: MetagameRunRewardConfig | None = None,
        reward_scale: float = 1.0,
        max_combat_turns: int = 200,
        max_decisions: int = METAGAME_MAX_DECISIONS,
        observation_encoder: MetagameObservationEncoder | None = None,
    ) -> None:
        super().__init__()
        if not callable(combat_policy):
            raise TypeError("combat_policy must be callable")
        if reward_scale <= 0.0:
            raise ValueError("reward_scale must be positive")
        if max_combat_turns <= 0:
            raise ValueError("max_combat_turns must be positive")
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive")
        self.combat_policy = combat_policy
        self.character_id = character_id
        self.ascension_level = ascension_level
        self.reward_config = reward_config or MetagameRunRewardConfig()
        self.reward_scale = float(reward_scale)
        self.max_combat_turns = max_combat_turns
        self.max_decisions = max_decisions
        self.encoder = observation_encoder or MetagameObservationEncoder()

        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.encoder.state_size,),
                    dtype=np.float32,
                ),
                "candidates": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(
                        self.encoder.max_candidates,
                        self.encoder.candidate_size,
                    ),
                    dtype=np.float32,
                ),
                "mask": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.encoder.max_candidates,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = spaces.Discrete(self.encoder.max_candidates)

        self.manager: RunManager | None = None
        self._observation: dict[str, np.ndarray] | None = None
        self._actions: list[dict[str, Any]] = []
        self._decisions = 0
        self._boss_reached = False
        self._episode_return = 0.0
        self._done = False

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        rng_seed = int(self.np_random.integers(0, INT_MAX_EXCLUSIVE))
        self.manager = RunManager(
            seed=rng_seed,
            character_id=self.character_id,
            ascension_level=self.ascension_level,
        )
        self._decisions = 0
        self._boss_reached = False
        self._episode_return = 0.0
        self._done = False
        if self.manager.phase == RunManager.PHASE_COMBAT:  # pragma: no cover
            _resolve_combat(
                self.manager, self.combat_policy, self.max_combat_turns
            )
        self._refresh()
        return self._observation, self._info()

    def step(self, action: int):
        if self._done or self._observation is None:
            raise gymnasium.error.ClosedEnvironmentError(
                "MetagameEnv episode has ended; call reset() before stepping."
            )
        if not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer candidate slot")
        action = int(action)
        mask = self._observation["mask"]
        if action < 0 or action >= self.encoder.max_candidates:
            raise ValueError(f"Action slot {action} is out of range")
        if not mask[action]:
            raise ValueError(f"Action slot {action} is not legal")

        assert self.manager is not None
        selected_action = copy.deepcopy(self._actions[action])
        run_state = self.manager.run_state
        player = run_state.player
        floor_before = run_state.total_floor
        hp_ratio_before = player.current_hp / max(player.max_hp, 1)
        room_before = self.manager._current_room_type

        result = self.manager.take_action(selected_action)
        if result.get("success") is False:
            raise RuntimeError(
                f"RunManager rejected chosen action {selected_action!r}: {result}"
            )

        room_after = room_before
        move_room = result.get("room_type")
        if move_room is not None:
            room_after = RoomType[move_room]

        combat_won = False
        if self.manager.phase == RunManager.PHASE_COMBAT:
            combat_won = _resolve_combat(
                self.manager, self.combat_policy, self.max_combat_turns
            )
            if move_room is None:
                room_after = self.manager._current_room_type or room_after

        player = self.manager.run_state.player
        hp_ratio_after = player.current_hp / max(player.max_hp, 1)
        floors_advanced = max(0, self.manager.run_state.total_floor - floor_before)
        floors_completed = count_completed_floors(
            floors_advanced=floors_advanced,
            room_type=room_after if floors_advanced > 0 else None,
            combat_won=combat_won,
        )
        completed_room = room_after if floors_completed > 0 else None

        if room_after == RoomType.BOSS:
            self._boss_reached = True

        run_won = self.manager.is_over and self.manager.player_won
        died = self.manager.is_over and not self.manager.player_won
        self._decisions += 1
        if not self.manager.is_over and self._decisions >= self.max_decisions:
            logger.warning(
                "Run hit max_decisions=%d at floor %d in %s; ending as a loss",
                self.max_decisions,
                self.manager.run_state.total_floor,
                self.manager.phase,
            )
            self.manager.run_state.player.current_hp = 0
            self.manager.run_state.lose_run()
            died = True

        breakdown = compute_metagame_reward_breakdown(
            floors_completed=floors_completed,
            room_type=completed_room,
            hp_ratio_delta=hp_ratio_after - hp_ratio_before,
            run_won=run_won,
            died=died,
            config=self.reward_config,
        )
        reward = breakdown.total * self.reward_scale
        self._episode_return += reward

        info = self._info()
        info["reward_components"] = {
            "floor": breakdown.floor * self.reward_scale,
            "hp": breakdown.hp * self.reward_scale,
            "terminal": breakdown.terminal * self.reward_scale,
        }
        if self.manager.is_over:
            self._done = True
            self._observation = self._empty_observation()
            return self._observation, reward, True, False, info

        self._refresh()
        return self._observation, reward, False, False, info

    def action_masks(self) -> np.ndarray:
        """Return the legal candidate mask for the current decision."""
        if self._done or self._observation is None:
            return np.zeros(self.encoder.max_candidates, dtype=np.int8)
        return self._observation["mask"].astype(np.int8)

    def render(self):
        if self.manager is None:
            return None
        return self.manager.summary()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        assert self.manager is not None
        self._observation, self._actions = self.encoder.encode_observation_manager(
            self.manager
        )

    def _empty_observation(self) -> dict[str, np.ndarray]:
        return {
            "state": np.zeros(self.encoder.state_size, dtype=np.float32),
            "candidates": np.zeros(
                (self.encoder.max_candidates, self.encoder.candidate_size),
                dtype=np.float32,
            ),
            "mask": np.zeros(self.encoder.max_candidates, dtype=np.float32),
        }

    def _info(self) -> dict[str, Any]:
        assert self.manager is not None
        room = self.manager._current_room_type
        return {
            "floor": int(self.manager.run_state.total_floor),
            "act": int(self.manager.run_state.current_act_index),
            "boss_reached": bool(self._boss_reached),
            "player_won": bool(self.manager.player_won),
            "decisions": int(self._decisions),
            "room_type": room.name if room is not None else "",
            "episode_return": float(self._episode_return),
        }


# ----------------------------------------------------------------------
# Environment factories and evaluation
# ----------------------------------------------------------------------


def _make_monitored_env(
    spec: CombatPolicySpec,
    env_kwargs: Mapping[str, Any],
    monitor_path: str | None,
):
    from stable_baselines3.common.monitor import Monitor

    env = MetagameEnv(combat_policy=build_combat_policy(spec), **env_kwargs)
    if monitor_path is None:
        return Monitor(env, info_keywords=MONITOR_INFO_KEYWORDS)
    return Monitor(
        env,
        filename=monitor_path,
        info_keywords=MONITOR_INFO_KEYWORDS,
    )


def make_metagame_env(
    spec: CombatPolicySpec,
    **env_kwargs: Any,
) -> gymnasium.Env:
    """Build a single monitored metagame environment."""
    return _make_monitored_env(spec, env_kwargs, None)


def make_metagame_vec_env(
    spec: CombatPolicySpec,
    *,
    n_envs: int = 1,
    log_dir: str | Path | None = None,
    **env_kwargs: Any,
):
    """Build one metagame environment per worker process.

    The metagame simulator also relies on a process-global card-instance
    counter, so workers must be separate processes (same rule as combat
    training).
    """
    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")
    try:
        from stable_baselines3.common.vec_env import SubprocVecEnv
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "RL training requires the optional dependencies; install them with "
            "`uv sync --extra rl`."
        ) from exc

    monitor_paths: list[str | None] = [None] * n_envs
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        if n_envs == 1:
            monitor_paths = [str(log_path / "monitor.csv")]
        else:
            monitor_paths = [
                str(log_path / f"monitor.{rank}.monitor.csv")
                for rank in range(n_envs)
            ]

    env_fns = [
        partial(
            _make_monitored_env,
            spec,
            dict(env_kwargs),
            monitor_paths[rank],
        )
        for rank in range(n_envs)
    ]
    if n_envs == 1:
        return env_fns[0]()
    return SubprocVecEnv(env_fns=env_fns)


@dataclass(frozen=True)
class MetagamePolicyEvaluation:
    """Greedy (or random) evaluation results on a fixed seed list."""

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


def evaluate_metagame_policy(
    *,
    model: Any | None,
    seeds: Sequence[int],
    combat_policy,
    observation_encoder: MetagameObservationEncoder | None = None,
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    reward_config: MetagameRunRewardConfig | None = None,
    max_combat_turns: int = 200,
    max_decisions: int = METAGAME_MAX_DECISIONS,
    random_policy: bool = False,
    random_seed: int = 0,
) -> MetagamePolicyEvaluation:
    """Evaluate a PPO policy (or a random baseline) on fixed seeds.

    Returns are reported in raw game units (``reward_scale=1.0``) so they stay
    comparable with the v2 training logs.
    """
    if not seeds:
        raise ValueError("seeds must not be empty")
    if model is None and not random_policy:
        raise ValueError("Provide a model or set random_policy=True")
    if model is not None and random_policy:
        raise ValueError("random_policy=True cannot be combined with a model")

    env = MetagameEnv(
        combat_policy=combat_policy,
        character_id=character_id,
        ascension_level=ascension_level,
        reward_config=reward_config,
        reward_scale=1.0,
        max_combat_turns=max_combat_turns,
        max_decisions=max_decisions,
        observation_encoder=observation_encoder,
    )
    rng = np.random.default_rng(random_seed)

    episode_returns: list[float] = []
    episode_wins: list[bool] = []
    floors_reached: list[int] = []
    act_indices: list[int] = []
    boss_reached: list[bool] = []
    decision_counts: list[int] = []
    try:
        for seed in seeds:
            observation, info = env.reset(seed=int(seed))
            episode_return = 0.0
            done = False
            while not done:
                mask = env.action_masks()
                if random_policy:
                    legal = np.flatnonzero(mask)
                    if legal.size == 0:
                        raise RuntimeError("No legal metagame actions available")
                    action = int(legal[int(rng.integers(legal.size))])
                else:
                    action_array, _ = model.predict(
                        observation,
                        deterministic=True,
                        action_masks=mask,
                    )
                    action = int(np.asarray(action_array).item())
                observation, reward, terminated, truncated, info = env.step(
                    action
                )
                episode_return += reward
                done = terminated or truncated
            episode_returns.append(episode_return)
            episode_wins.append(bool(info["player_won"]))
            floors_reached.append(int(info["floor"]))
            act_indices.append(int(info["act"]))
            boss_reached.append(bool(info["boss_reached"]))
            decision_counts.append(int(info["decisions"]))
    finally:
        env.close()

    return MetagamePolicyEvaluation(
        seeds=tuple(int(seed) for seed in seeds),
        episode_returns=tuple(episode_returns),
        episode_wins=tuple(episode_wins),
        floors_reached=tuple(floors_reached),
        act_indices=tuple(act_indices),
        boss_reached=tuple(boss_reached),
        decision_counts=tuple(decision_counts),
    )
