"""Reward composition for full-run metagame decisions (v3).

The composition keeps the true objective (run win / death) as terminal terms
and uses policy-invariant, potential-based HP shaping for dense feedback.
Floor values scale with the difficulty of the room that was completed:
normal floors pay ``floor_value``, elite floors ``elite_floor_value`` and
boss floors ``boss_floor_value`` (the boss value doubles as the act-completion
bonus).

A combat floor is only credited when the fight is won; non-combat floors are
credited on arrival.  The potential-based HP term is
``hp_potential_kappa * (hp_ratio_after - hp_ratio_before)`` and telescopes to
the HP difference over the run, so it does not change the optimal policy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from sts2_env.core.enums import RoomType

_COMBAT_ROOMS = frozenset({RoomType.MONSTER, RoomType.ELITE, RoomType.BOSS})


def count_completed_floors(
    *,
    floors_advanced: int,
    room_type: RoomType | None,
    combat_won: bool,
) -> int:
    """Return the floors credited by one decision.

    Combat floors pay only on a win; non-combat floors are credited on
    arrival.  ``floors_advanced`` is the raw ``total_floor`` delta of the
    decision (normally 0 or 1).
    """
    if floors_advanced <= 0:
        return 0
    if room_type in _COMBAT_ROOMS and not combat_won:
        return 0
    return floors_advanced


@dataclass(frozen=True)
class MetagameRunRewardConfig:
    """Weights for the v3 metagame reward composition."""

    floor_value: float = 1.0
    elite_floor_value: float = 5.0
    boss_floor_value: float = 50.0
    hp_potential_kappa: float = 5.0
    run_win: float = 100.0
    death: float = -50.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"Reward coefficient {name!r} must be finite")
        if self.hp_potential_kappa < 0.0:
            raise ValueError("hp_potential_kappa must be non-negative")


@dataclass(frozen=True)
class MetagameRewardBreakdown:
    """Unscaled reward components of one metagame decision."""

    floor: float
    hp: float
    terminal: float

    @property
    def total(self) -> float:
        return self.floor + self.hp + self.terminal


def compute_metagame_reward_breakdown(
    *,
    floors_completed: int = 0,
    room_type: RoomType | None = None,
    hp_ratio_delta: float = 0.0,
    run_won: bool = False,
    died: bool = False,
    config: MetagameRunRewardConfig | None = None,
) -> MetagameRewardBreakdown:
    """Apply the v3 reward composition to one metagame decision.

    ``floors_completed`` counts only floors the agent actually completed:
    win-gated combat floors plus non-combat floors credited on arrival.
    ``hp_ratio_delta`` is measured across the same decision (combat included).
    """
    if floors_completed < 0:
        raise ValueError("floors_completed must be non-negative")
    if not math.isfinite(hp_ratio_delta):
        raise ValueError("hp_ratio_delta must be finite")
    if run_won and died:
        raise ValueError("A run cannot be both won and lost")
    weights = config or MetagameRunRewardConfig()

    floor_value = weights.floor_value
    if room_type == RoomType.ELITE:
        floor_value = weights.elite_floor_value
    elif room_type == RoomType.BOSS:
        floor_value = weights.boss_floor_value

    terminal = 0.0
    if run_won:
        terminal = weights.run_win
    elif died:
        terminal = weights.death
    return MetagameRewardBreakdown(
        floor=float(floors_completed) * floor_value,
        hp=weights.hp_potential_kappa * float(hp_ratio_delta),
        terminal=terminal,
    )


def compute_metagame_run_reward(
    *,
    floors_completed: int = 0,
    room_type: RoomType | None = None,
    hp_ratio_delta: float = 0.0,
    run_won: bool = False,
    died: bool = False,
    config: MetagameRunRewardConfig | None = None,
) -> float:
    """Return the total v3 reward for one metagame decision."""
    return compute_metagame_reward_breakdown(
        floors_completed=floors_completed,
        room_type=room_type,
        hp_ratio_delta=hp_ratio_delta,
        run_won=run_won,
        died=died,
        config=config,
    ).total
