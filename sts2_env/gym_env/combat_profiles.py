"""Full-run-like combat context sampling for training.

The basic combat curriculum trains on generated decks at full HP with no
relics or potions.  Full runs reach fights with relics, potions, upgrades and
partially depleted HP, so this module samples a plausible Act context for a
weak/normal/elite/boss encounter.

Relic counters (Pen Nib, Happy Flower, ...) start at their default values;
randomizing carried counters is a separate refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sts2_env.characters.all import ALL_CHARACTERS
from sts2_env.core.enums import RelicRarity
from sts2_env.core.rng import Rng
from sts2_env.potions.base import PotionInstance, create_potion, roll_random_potion_model
from sts2_env.relics.base import RelicInstance, RelicPool
from sts2_env.relics.registry import (
    RELIC_REGISTRY,
    create_relic_by_name,
    load_all_relics,
)

PROFILE_BASIC = "basic"
PROFILE_FULL_RUN = "full_run"
PROFILES = (PROFILE_BASIC, PROFILE_FULL_RUN)

_CHARACTER_RELIC_POOLS = {
    "Ironclad": RelicPool.IRONCLAD,
    "Silent": RelicPool.SILENT,
    "Defect": RelicPool.DEFECT,
    "Necrobinder": RelicPool.NECROBINDER,
    "Regent": RelicPool.REGENT,
}
_RARITY_WEIGHTS = (
    (RelicRarity.COMMON, 0.70),
    (RelicRarity.UNCOMMON, 0.25),
    (RelicRarity.RARE, 0.05),
)
_DEFAULT_POTION_SLOTS = 3

# extra_relics: additional relics beyond the starter relic.
# potions: number of held potions.
# hp: starting HP fraction of max HP.
_ACT_PROFILES: dict[int, dict[str, dict[str, Any]]] = {
    1: {
        # Potions are disabled for now: the combat observation does not encode
        # potion identity yet, so training with them would teach noisy actions.
        "weak": {"extra_relics": (0, 1), "potions": (0, 0), "hp": (0.95, 1.0)},
        "normal": {"extra_relics": (0, 2), "potions": (0, 0), "hp": (0.85, 1.0)},
        "elite": {"extra_relics": (1, 3), "potions": (0, 0), "hp": (0.70, 0.95)},
        "boss": {"extra_relics": (2, 4), "potions": (0, 0), "hp": (0.60, 0.90)},
    },
    2: {
        "weak": {"extra_relics": (1, 2), "potions": (0, 2), "hp": (0.80, 1.0)},
        "normal": {"extra_relics": (2, 4), "potions": (1, 2), "hp": (0.65, 0.95)},
        "elite": {"extra_relics": (3, 5), "potions": (1, 3), "hp": (0.55, 0.90)},
        "boss": {"extra_relics": (4, 6), "potions": (2, 3), "hp": (0.50, 0.85)},
    },
    3: {
        "weak": {"extra_relics": (2, 4), "potions": (1, 2), "hp": (0.70, 0.95)},
        "normal": {"extra_relics": (3, 5), "potions": (1, 3), "hp": (0.55, 0.90)},
        "elite": {"extra_relics": (4, 6), "potions": (2, 3), "hp": (0.45, 0.85)},
        "boss": {"extra_relics": (5, 7), "potions": (2, 3), "hp": (0.40, 0.80)},
    },
}
_PROFILE_ACTS = {4: 1}  # Act 4 uses the early-act context tables
_RELIC_POOL_CACHE: dict[str, dict[RelicRarity, tuple[Any, ...]]] = {}


@dataclass(frozen=True)
class CombatContext:
    """Relics, potions, and HP for one full-run-like combat."""

    relics: tuple[RelicInstance, ...]
    potions: tuple[PotionInstance | None, ...]
    player_hp: int
    max_hp: int


def sample_full_run_context(
    character_id: str,
    act: int,
    encounter_type: str,
    rng: Rng,
    max_hp: int,
    *,
    potion_slots: int = _DEFAULT_POTION_SLOTS,
) -> CombatContext:
    """Sample a plausible full-run combat context for an encounter."""
    config = _character_config(character_id)
    profile_act = _PROFILE_ACTS.get(act, act)
    if profile_act not in _ACT_PROFILES:
        raise ValueError(f"Unsupported training act: {act}")
    if encounter_type not in _ACT_PROFILES[profile_act]:
        raise ValueError(f"Unsupported encounter type: {encounter_type}")
    profile = _ACT_PROFILES[profile_act][encounter_type]

    starter = create_relic_by_name(config.starting_relic)
    extra_count = rng.next_int(*profile["extra_relics"])
    relics = [starter]
    chosen = {starter.relic_id}
    pool = _relic_pools(character_id)
    for _ in range(extra_count):
        rarity = _roll_rarity(rng)
        candidates = [relic_id for relic_id in pool[rarity] if relic_id not in chosen]
        if not candidates:
            candidates = [
                relic_id
                for relic_id in pool[RelicRarity.COMMON]
                if relic_id not in chosen
            ]
        if not candidates:
            break
        relic_id = rng.choice(candidates)
        chosen.add(relic_id)
        relics.append(create_relic_by_name(relic_id))

    potion_count = rng.next_int(*profile["potions"])
    potions: list[PotionInstance | None] = [None] * max(1, potion_slots)
    for slot in range(min(potion_count, len(potions))):
        model = roll_random_potion_model(
            rng, character_id=character_id, in_combat=True
        )
        if model is None:
            break
        potions[slot] = create_potion(model.potion_id, slot=slot)

    low, high = profile["hp"]
    hp_fraction = low + rng.next_float() * (high - low)
    player_hp = max(1, int(round(max_hp * hp_fraction)))
    return CombatContext(
        relics=tuple(relics),
        potions=tuple(potions),
        player_hp=player_hp,
        max_hp=max_hp,
    )


def _character_config(character_id: str):
    for config in ALL_CHARACTERS:
        if config.character_id == character_id:
            return config
    raise ValueError(f"Unknown character_id: {character_id}")


def _roll_rarity(rng: Rng) -> RelicRarity:
    draw = rng.next_float()
    cumulative = 0.0
    for rarity, weight in _RARITY_WEIGHTS:
        cumulative += weight
        if draw < cumulative:
            return rarity
    return _RARITY_WEIGHTS[-1][0]


def _relic_pools(character_id: str) -> dict[RelicRarity, tuple[Any, ...]]:
    cached = _RELIC_POOL_CACHE.get(character_id)
    if cached is not None:
        return cached
    character_pool = _CHARACTER_RELIC_POOLS.get(character_id)
    if character_pool is None:
        raise ValueError(f"Unknown character_id: {character_id}")
    load_all_relics()
    pools: dict[RelicRarity, list[Any]] = {
        RelicRarity.COMMON: [],
        RelicRarity.UNCOMMON: [],
        RelicRarity.RARE: [],
    }
    for relic_id, relic_cls in RELIC_REGISTRY.items():
        rarity = getattr(relic_cls, "rarity", RelicRarity.COMMON)
        if rarity not in pools:
            continue
        relic_pool = getattr(relic_cls, "pool", RelicPool.SHARED)
        if relic_pool not in (RelicPool.SHARED, character_pool):
            continue
        if getattr(relic_cls, "has_upon_pickup_effect", False):
            continue
        if getattr(relic_cls, "is_melted", False):
            continue
        pools[rarity].append(relic_id)
    result = {rarity: tuple(ids) for rarity, ids in pools.items()}
    _RELIC_POOL_CACHE[character_id] = result
    return result
