"""Observation encoding for the PPO metagame decision policy (schema v3).

The policy sees one shared run-state vector plus a fixed-size matrix of
candidate-action features.  Candidate slots beyond the number of legal actions
are zero-padded and masked out.  This replaces the v2 afterstate encoder,
which hashed the action JSON into 64 features and required simulating every
candidate with a full ``RunManager`` deepcopy.

Bridge parity note: the simulator knows card metadata for every candidate.
The current bridge shop payload only carries price/label for shop slots, so
card metadata features are zero for bridge shop candidates until the bridge
mod is extended (tracked for the bridge-validation step).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from sts2_env.cards.factory import card_metadata, card_preview
from sts2_env.core.enums import CardId, RoomType
from sts2_env.map.acts import ALL_ACTS
from sts2_env.relics.base import RelicId
from sts2_env.run.run_manager import (
    CARD_REWARD_ACTION_PICK_CARD,
    CARD_REWARD_ACTION_REROLL,
    CARD_REWARD_ACTION_SACRIFICE,
    CARD_REWARD_ACTION_SKIP,
    RunManager,
)

logger = logging.getLogger(__name__)

METAGAME_OBSERVATION_VERSION = 3
MAX_CANDIDATES = 64
METAGAME_KEYS_TO_ACT4 = 3

_CARD_IDS = tuple(card_id.name for card_id in CardId)
_RELIC_IDS = tuple(relic_id.name for relic_id in RelicId)
_BOSS_IDS = tuple(boss_id for act in ALL_ACTS for boss_id in act.boss_ids)
_CHARACTER_IDS = ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent")
_PHASES = (
    RunManager.PHASE_MAP_CHOICE,
    RunManager.PHASE_COMBAT,
    RunManager.PHASE_CARD_REWARD,
    RunManager.PHASE_BOSS_RELIC,
    RunManager.PHASE_SHOP,
    RunManager.PHASE_REST_SITE,
    RunManager.PHASE_EVENT,
    RunManager.PHASE_TREASURE,
    RunManager.PHASE_RUN_OVER,
)
_ROOM_TYPES = tuple(RoomType)
_NUMERIC_FEATURES = (
    # v2 run context
    "hp_ratio",
    "max_hp",
    "gold",
    "floor",
    "act",
    "act_floor",
    "keys_to_act4",
    "ascension",
    "deck_upgrade_ratio",
    "choice_selected_ratio",
    # v3 deck summary statistics
    "deck_size",
    "avg_cost",
    "cost_ge_3_ratio",
    "attack_ratio",
    "skill_ratio",
    "power_ratio",
    "common_ratio",
    "uncommon_ratio",
    "rare_ratio",
    "curse_status_ratio",
)

_ACTION_KINDS = (
    "move",
    "choose",
    "confirm_choice",
    "pick_card",
    "skip_card",
    "pick_card_bundle",
    "reroll",
    "sacrifice",
    "pick_potion",
    "skip_potion",
    "pick_relic_reward",
    "skip_relic",
    "pick_boss_relic",
    "buy_card",
    "buy_relic",
    "buy_potion",
    "remove_card",
    "leave_shop",
    "rest_option",
    "event_choice",
    "collect",
    "use_potion",
    "divine_cell",
    "other",
)
_ACTION_KIND_LOOKUP = {
    "move": "move",
    "choose": "choose",
    "confirm_choice": "confirm_choice",
    CARD_REWARD_ACTION_PICK_CARD: "pick_card",
    CARD_REWARD_ACTION_SKIP: "skip_card",
    "pick_card_bundle": "pick_card_bundle",
    CARD_REWARD_ACTION_REROLL: "reroll",
    CARD_REWARD_ACTION_SACRIFICE: "sacrifice",
    "pick_potion": "pick_potion",
    "skip_potion": "skip_potion",
    "pick_relic_reward": "pick_relic_reward",
    "skip_relic": "skip_relic",
    "pick_relic": "pick_boss_relic",
    "buy_card": "buy_card",
    "buy_relic": "buy_relic",
    "buy_potion": "buy_potion",
    "remove_card": "remove_card",
    "leave_shop": "leave_shop",
    "rest_option": "rest_option",
    "event_choice": "event_choice",
    "collect": "collect",
    "use_potion": "use_potion",
    "divine_cell": "divine_cell",
}
_PARAM_FEATURES = (
    "price_over_gold",
    "index_over_count",
    "heal_fraction",
    "upgraded",
    "cost_over_3",
    "selected",
    "rerolls_over_3",
    "on_sale",
)
_RARITY_FEATURES = ("common", "uncommon", "rare", "other")
_CARD_TYPE_FEATURES = ("attack", "skill", "power", "other")
_CANDIDATE_ROOM_FEATURES = tuple(room_type.name for room_type in _ROOM_TYPES)
CANDIDATE_FEATURES = (
    len(_ACTION_KINDS)
    + len(_PARAM_FEATURES)
    + len(_RARITY_FEATURES)
    + len(_CARD_TYPE_FEATURES)
    + len(_CANDIDATE_ROOM_FEATURES)
)

_RARITY_INDEX = {
    "COMMON": 0,
    "UNCOMMON": 1,
    "RARE": 2,
}
_CARD_TYPE_INDEX = {
    "ATTACK": 0,
    "SKILL": 1,
    "POWER": 2,
}
_MAP_POINT_ROOMS = {
    "MONSTER": RoomType.MONSTER,
    "ELITE": RoomType.ELITE,
    "BOSS": RoomType.BOSS,
    "SHOP": RoomType.SHOP,
    "REST_SITE": RoomType.REST_SITE,
    "TREASURE": RoomType.TREASURE,
    "ANCIENT": RoomType.EVENT,
}
_HEAL_OPTION_ID = "HEAL"


@dataclass(frozen=True)
class BridgeOption:
    """One encoded bridge option and the index the bridge client expects."""

    action: dict[str, Any]
    output_index: int | None


class MetagameObservationEncoder:
    """Encode run state and candidate actions as fixed-size float32 arrays."""

    def __init__(self) -> None:
        self.card_ids = _CARD_IDS
        self.relic_ids = _RELIC_IDS
        self.boss_ids = _BOSS_IDS
        self.character_ids = _CHARACTER_IDS
        self.phase_ids = _PHASES
        self.room_types = _ROOM_TYPES
        self.card_offsets = {
            _canonical_id(name): index for index, name in enumerate(self.card_ids)
        }
        self.relic_offsets = {
            _canonical_id(name): index for index, name in enumerate(self.relic_ids)
        }
        self.boss_offsets = {
            _canonical_boss_id(name): index
            for index, name in enumerate(self.boss_ids)
        }
        self.character_offsets = {
            _canonical_id(name): index
            for index, name in enumerate(self.character_ids)
        }
        self.phase_offsets = {name: index for index, name in enumerate(self.phase_ids)}
        self.room_offsets = {
            room_type: index for index, room_type in enumerate(self.room_types)
        }
        self._card_enums = tuple(CardId)
        self._card_by_canonical = {
            _canonical_id(card_id.name): card_id for card_id in self._card_enums
        }
        self.action_kind_offsets = {
            name: index for index, name in enumerate(_ACTION_KINDS)
        }
        self.param_offsets = {
            name: index for index, name in enumerate(_PARAM_FEATURES)
        }
        self.rarity_offsets = {
            name: index for index, name in enumerate(_RARITY_FEATURES)
        }
        self.card_type_offsets = {
            name: index for index, name in enumerate(_CARD_TYPE_FEATURES)
        }
        self.candidate_room_offsets = {
            name: index for index, name in enumerate(_CANDIDATE_ROOM_FEATURES)
        }
        self._kind_offset = 0
        self._param_offset = len(_ACTION_KINDS)
        self._rarity_offset = self._param_offset + len(_PARAM_FEATURES)
        self._card_type_offset = self._rarity_offset + len(_RARITY_FEATURES)
        self._room_offset = self._card_type_offset + len(_CARD_TYPE_FEATURES)

    # ------------------------------------------------------------------
    # Dimensions and schema
    # ------------------------------------------------------------------

    @property
    def state_size(self) -> int:
        return (
            len(self.card_ids)
            + len(self.relic_ids)
            + len(_NUMERIC_FEATURES)
            + METAGAME_KEYS_TO_ACT4
            + len(self.boss_ids)
            + len(self.character_ids)
            + len(self.phase_ids)
            + len(self.room_types)
        )

    @property
    def candidate_size(self) -> int:
        return CANDIDATE_FEATURES

    @property
    def max_candidates(self) -> int:
        return MAX_CANDIDATES

    def schema(self) -> dict[str, Any]:
        """Return the ordered feature layout stored with a policy checkpoint."""
        return {
            "version": METAGAME_OBSERVATION_VERSION,
            "card_ids": list(self.card_ids),
            "relic_ids": list(self.relic_ids),
            "numeric_features": list(_NUMERIC_FEATURES),
            "keys_to_act4": METAGAME_KEYS_TO_ACT4,
            "boss_ids": list(self.boss_ids),
            "character_ids": list(self.character_ids),
            "phase_ids": list(self.phase_ids),
            "room_types": [room_type.name for room_type in self.room_types],
            "action_kinds": list(_ACTION_KINDS),
            "candidate_param_features": list(_PARAM_FEATURES),
            "candidate_rarity_features": list(_RARITY_FEATURES),
            "candidate_card_type_features": list(_CARD_TYPE_FEATURES),
            "candidate_room_features": list(_CANDIDATE_ROOM_FEATURES),
            "state_size": self.state_size,
            "candidate_size": self.candidate_size,
            "max_candidates": self.max_candidates,
        }

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def encode_state_manager(self, manager: RunManager) -> np.ndarray:
        """Encode the persistent run state of a simulator ``RunManager``."""
        run_state = manager.run_state
        player = run_state.player
        cards = Counter(card.card_id.name for card in player.deck)
        boss_ids = (
            ALL_ACTS[run_state.current_act_index].boss_ids
            if run_state.current_act_index < len(ALL_ACTS)
            else []
        )
        choice = run_state.pending_choice
        deck_size = max(len(player.deck), 1)
        upgraded = sum(1 for card in player.deck if card.upgraded)
        return self.encode_state_context(
            {
                "character_id": player.character_id,
                "deck": dict(cards),
                "relics": player.relics,
                "hp": player.current_hp,
                "max_hp": player.max_hp,
                "gold": player.gold,
                "floor": run_state.total_floor,
                "act_index": run_state.current_act_index,
                "act_floor": run_state.act_floor,
                "keys_to_act4": 0,
                "ascension": run_state.ascension_level,
                "boss_ids": boss_ids,
                "phase": manager.phase,
                "room_type": manager._current_room_type,
                "deck_upgrade_ratio": upgraded / deck_size,
                "choice_selected_ratio": (
                    len(choice.selected_indices) / max(choice.num_options, 1)
                    if choice is not None
                    else 0.0
                ),
            }
        )

    def encode_state_context(self, context: Mapping[str, Any]) -> np.ndarray:
        """Encode a run context (simulator or bridge ``metagame_state``)."""
        observation = np.zeros(self.state_size, dtype=np.float32)
        offset = 0

        deck = context.get("deck", [])
        if isinstance(deck, Mapping):
            card_counts = {
                str(card_id): int(count) for card_id, count in deck.items()
            }
        else:
            card_counts = Counter(_read_model_id(card) for card in deck)
        for card_id, count in card_counts.items():
            index = self.card_offsets.get(_canonical_id(card_id))
            if index is None:
                raise ValueError(f"Unknown card ID in metagame state: {card_id}")
            observation[offset + index] = min(max(count, 0), 10) / 10.0
        offset += len(self.card_ids)

        relic_values = context.get("relics", [])
        relics = (
            relic_values.keys()
            if isinstance(relic_values, Mapping)
            else (_read_model_id(relic) for relic in relic_values)
        )
        for relic_id in relics:
            index = self.relic_offsets.get(_canonical_id(str(relic_id)))
            if index is None:
                raise ValueError(f"Unknown relic ID in metagame state: {relic_id}")
            observation[offset + index] = 1.0
        offset += len(self.relic_ids)

        hp = _read_int(context, "hp")
        max_hp = max(_read_int(context, "max_hp"), 1)
        deck_stats = self._deck_statistics(card_counts)
        numeric_values = (
            hp / max_hp,
            max_hp / 150.0,
            _read_int(context, "gold") / 1000.0,
            _read_int(context, "floor") / 50.0,
            _read_int(context, "act_index") / max(len(ALL_ACTS) - 1, 1),
            _read_int(context, "act_floor") / 20.0,
            _read_int(context, "keys_to_act4") / METAGAME_KEYS_TO_ACT4,
            _read_int(context, "ascension") / 20.0,
            _read_float(context, "deck_upgrade_ratio"),
            _read_float(context, "choice_selected_ratio"),
            *deck_stats,
        )
        observation[offset : offset + len(numeric_values)] = np.clip(
            numeric_values, 0.0, 1.0
        )
        offset += len(numeric_values)

        keys = min(max(_read_int(context, "keys_to_act4"), 0), METAGAME_KEYS_TO_ACT4)
        observation[offset : offset + keys] = 1.0
        offset += METAGAME_KEYS_TO_ACT4

        boss_ids = context.get("boss_ids", [])
        if not boss_ids and context.get("boss_id"):
            boss_ids = [context["boss_id"]]
        for boss_id in boss_ids:
            boss_index = self.boss_offsets.get(_canonical_boss_id(str(boss_id)))
            if boss_index is not None:
                observation[offset + boss_index] = 1.0
        offset += len(self.boss_ids)

        character_index = self.character_offsets.get(
            _canonical_id(str(context.get("character_id", "")))
        )
        if character_index is not None:
            observation[offset + character_index] = 1.0
        offset += len(self.character_ids)

        phase = str(context.get("phase", ""))
        phase_index = self.phase_offsets.get(phase)
        if phase_index is not None:
            observation[offset + phase_index] = 1.0
        offset += len(self.phase_ids)

        room_type = context.get("room_type")
        if room_type is not None:
            if not isinstance(room_type, RoomType):
                room_type = _room_type_from_name(str(room_type))
            room_index = self.room_offsets.get(room_type)
            if room_index is not None:
                observation[offset + room_index] = 1.0

        return observation

    def _deck_statistics(self, card_counts: Mapping[str, int]) -> tuple[float, ...]:
        """Return the ten v3 deck summary statistics.

        Order matches the tail of ``_NUMERIC_FEATURES``:
        deck size, average cost, cost>=3 ratio, attack/skill/power ratios,
        common/uncommon/rare ratios, curse+status ratio.
        """
        total = sum(count for count in card_counts.values() if count > 0)
        zeros = (0.0,) * 10
        if total <= 0:
            return zeros
        cost_sum = 0.0
        high_cost = 0
        counts: Counter[str] = Counter()
        for card_id, count in card_counts.items():
            if count <= 0:
                continue
            metadata = self._card_metadata(card_id)
            preview = card_preview(self._card_enum(card_id))
            cost = max(int(getattr(preview, "cost", 0) or 0), 0)
            cost_sum += min(cost, 5) * count
            if cost >= 3:
                high_cost += count
            counts[f"rarity:{metadata.rarity.name}"] += count
            counts[f"type:{metadata.card_type.name}"] += count
        return (
            min(total / 40.0, 1.0),
            min((cost_sum / total) / 3.0, 1.0),
            high_cost / total,
            counts["type:ATTACK"] / total,
            counts["type:SKILL"] / total,
            counts["type:POWER"] / total,
            counts["rarity:COMMON"] / total,
            counts["rarity:UNCOMMON"] / total,
            counts["rarity:RARE"] / total,
            (counts["type:CURSE"] + counts["type:STATUS"]) / total,
        )

    # ------------------------------------------------------------------
    # Candidate encoding
    # ------------------------------------------------------------------

    def encode_candidates(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        gold: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode legal actions as a padded candidate matrix and mask."""
        if len(actions) > MAX_CANDIDATES:
            raise ValueError(
                f"{len(actions)} legal metagame actions exceed the fixed "
                f"candidate capacity of {MAX_CANDIDATES}; raise MAX_CANDIDATES"
            )
        candidates = np.zeros(
            (MAX_CANDIDATES, self.candidate_size), dtype=np.float32
        )
        mask = np.zeros(MAX_CANDIDATES, dtype=np.int8)
        num_options = len(actions)
        for slot, action in enumerate(actions):
            candidates[slot] = self.encode_candidate(
                action, slot=slot, num_options=num_options, gold=gold
            )
            mask[slot] = 1
        return candidates, mask

    def encode_candidate(
        self,
        action: Mapping[str, Any],
        *,
        slot: int = 0,
        num_options: int = 1,
        gold: int = 0,
    ) -> np.ndarray:
        """Encode one candidate action into the v3 candidate feature vector."""
        vector = np.zeros(self.candidate_size, dtype=np.float32)
        kind = self._action_kind(action)
        vector[self._kind_offset + self.action_kind_offsets[kind]] = 1.0

        index = action.get("index", slot)
        if not isinstance(index, (int, float)):
            index = slot
        price = _read_number(action.get("price"), 0.0)
        rerolls = _read_number(action.get("rerolls_remaining"), 0.0)
        params = (
            min(max(price, 0.0) / max(gold, 1), 1.0),
            min(max(float(index), 0.0) / max(num_options - 1, 1), 1.0),
            self._candidate_heal_fraction(action),
            self._candidate_upgraded(action),
            min(max(self._candidate_cost(action), 0.0) / 3.0, 1.0),
            1.0 if action.get("selected") else 0.0,
            min(max(rerolls, 0.0) / 3.0, 1.0),
            1.0 if action.get("on_sale") else 0.0,
        )
        vector[
            self._param_offset : self._param_offset + len(_PARAM_FEATURES)
        ] = np.clip(params, 0.0, 1.0)

        vector[
            self._rarity_offset : self._rarity_offset + len(_RARITY_FEATURES)
        ] = self._candidate_rarity_distribution(action)
        vector[
            self._card_type_offset : self._card_type_offset
            + len(_CARD_TYPE_FEATURES)
        ] = self._candidate_type_distribution(action)

        if kind == "move":
            point_type = str(action.get("point_type", ""))
            room_type = _MAP_POINT_ROOMS.get(point_type)
            if room_type is not None:
                vector[
                    self._room_offset + self.candidate_room_offsets[room_type.name]
                ] = 1.0
        return vector

    @staticmethod
    def _action_kind(action: Mapping[str, Any]) -> str:
        action_type = str(action.get("action", ""))
        kind = _ACTION_KIND_LOOKUP.get(action_type)
        if kind is None:
            logger.debug("Unmapped metagame action type %r", action_type)
            return "other"
        return kind

    def _candidate_heal_fraction(self, action: Mapping[str, Any]) -> float:
        if _canonical_id(str(action.get("option_id", ""))) != _canonical_id(
            _HEAL_OPTION_ID
        ):
            return 0.0
        return 0.3

    @staticmethod
    def _candidate_upgraded(action: Mapping[str, Any]) -> float:
        upgraded = action.get("upgraded", False)
        if isinstance(upgraded, (list, tuple)):
            if not upgraded:
                return 0.0
            return sum(1 for flag in upgraded if flag) / len(upgraded)
        return 1.0 if upgraded else 0.0

    def _candidate_cost(self, action: Mapping[str, Any]) -> float:
        cost = action.get("cost")
        if isinstance(cost, (int, float)):
            return float(cost)
        card_ids = _candidate_card_ids(action)
        if not card_ids:
            return 0.0
        preview = card_preview(self._card_enum(card_ids[0]))
        return float(getattr(preview, "cost", 0) or 0)

    def _candidate_rarity_distribution(
        self, action: Mapping[str, Any]
    ) -> np.ndarray:
        distribution = np.zeros(len(_RARITY_FEATURES), dtype=np.float32)
        rarities = action.get("rarities")
        if isinstance(rarities, (list, tuple)) and rarities:
            for rarity in rarities:
                distribution += self._rarity_one_hot(str(rarity))
            return distribution / len(rarities)
        rarity = action.get("rarity")
        if rarity:
            return self._rarity_one_hot(str(rarity))
        card_ids = _candidate_card_ids(action)
        if card_ids:
            for card_id in card_ids:
                distribution += self._rarity_one_hot(
                    self._card_metadata(card_id).rarity.name
                )
            return distribution / len(card_ids)
        return distribution

    def _candidate_type_distribution(
        self, action: Mapping[str, Any]
    ) -> np.ndarray:
        distribution = np.zeros(len(_CARD_TYPE_FEATURES), dtype=np.float32)
        card_type = action.get("card_type")
        if card_type:
            return self._card_type_one_hot(str(card_type))
        card_ids = _candidate_card_ids(action)
        if card_ids:
            for card_id in card_ids:
                distribution += self._card_type_one_hot(
                    self._card_metadata(card_id).card_type.name
                )
            return distribution / len(card_ids)
        return distribution

    def _rarity_one_hot(self, rarity: str) -> np.ndarray:
        vector = np.zeros(len(_RARITY_FEATURES), dtype=np.float32)
        index = _RARITY_INDEX.get(rarity.upper(), len(_RARITY_INDEX))
        vector[index] = 1.0
        return vector

    def _card_type_one_hot(self, card_type: str) -> np.ndarray:
        vector = np.zeros(len(_CARD_TYPE_FEATURES), dtype=np.float32)
        index = _CARD_TYPE_INDEX.get(card_type.upper(), len(_CARD_TYPE_INDEX))
        vector[index] = 1.0
        return vector

    def _card_metadata(self, card_id: str):
        return card_metadata(self._card_enum(card_id))

    def _card_enum(self, card_id: str) -> CardId:
        canonical = _canonical_id(str(card_id))
        card = self._card_by_canonical.get(canonical)
        if card is None:
            raise ValueError(f"Unknown card ID in metagame state: {card_id}")
        return card

    # ------------------------------------------------------------------
    # Full observations
    # ------------------------------------------------------------------

    def encode_observation_manager(
        self, manager: RunManager
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        """Build the policy observation for the manager's current decision."""
        actions = manager.get_available_actions()
        if not actions:
            raise RuntimeError(f"No available actions during {manager.phase}")
        gold = manager.run_state.player.gold
        candidates, mask = self.encode_candidates(actions, gold=gold)
        observation = {
            "state": self.encode_state_manager(manager),
            "candidates": candidates,
            "mask": mask.astype(np.float32),
        }
        return observation, actions

    def encode_observation_bridge(
        self, state: Mapping[str, Any]
    ) -> tuple[dict[str, np.ndarray], list[BridgeOption]]:
        """Build the policy observation for a real-game bridge state."""
        context = state.get("metagame_state")
        if not isinstance(context, Mapping):
            raise ValueError(
                "Bridge state is missing metagame_state; rebuild the bridge mod"
            )
        state_type = str(state.get("type", ""))
        context = dict(context)
        context.setdefault("phase", _phase_for_bridge_state(state_type))
        choices = _bridge_choices(state, state_type)
        if not choices:
            raise ValueError(f"Bridge state {state_type!r} has no model candidates")
        gold = _read_int(context, "gold")
        candidates, mask = self.encode_candidates(
            [choice.action for choice in choices], gold=gold
        )
        observation = {
            "state": self.encode_state_context(context),
            "candidates": candidates,
            "mask": mask.astype(np.float32),
        }
        return observation, choices


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _candidate_card_ids(action: Mapping[str, Any]) -> tuple[str, ...]:
    card_id = action.get("card_id")
    if card_id:
        return (str(card_id),)
    card_ids = action.get("card_ids")
    if isinstance(card_ids, (list, tuple)) and card_ids:
        return tuple(str(item) for item in card_ids)
    return ()


def _read_model_id(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("id", ""))
    return str(getattr(value, "name", value))


def _read_int(context: Mapping[str, Any], name: str) -> int:
    value = context.get(name, 0)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metagame field {name!r} must be an integer") from exc


def _read_float(context: Mapping[str, Any], name: str) -> float:
    value = context.get(name, 0.0)
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metagame field {name!r} must be a number") from exc


def _read_number(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _canonical_id(value: str) -> str:
    return value.replace("_", "").replace("-", "").casefold()


def _canonical_boss_id(value: str) -> str:
    canonical = _canonical_id(value)
    if canonical.startswith("setup"):
        canonical = canonical[5:]
    if canonical.endswith("boss"):
        canonical = canonical[:-4]
    return canonical


def _room_type_from_name(value: str) -> RoomType | None:
    canonical = _canonical_id(value)
    for room_type in RoomType:
        if _canonical_id(room_type.name) == canonical:
            return room_type
    return None


def _phase_for_bridge_state(state_type: str) -> str:
    return {
        "map_select": RunManager.PHASE_MAP_CHOICE,
        "card_reward": RunManager.PHASE_CARD_REWARD,
        "card_bundle": RunManager.PHASE_CARD_REWARD,
        "boss_relic": RunManager.PHASE_BOSS_RELIC,
        "shop": RunManager.PHASE_SHOP,
        "rest_site": RunManager.PHASE_REST_SITE,
        "event": RunManager.PHASE_EVENT,
        "crystal_sphere": RunManager.PHASE_EVENT,
        "treasure": RunManager.PHASE_TREASURE,
    }.get(state_type, "")


def _bridge_choices(
    state: Mapping[str, Any], state_type: str
) -> list[BridgeOption]:
    """Convert bridge options into simulator-style candidate actions."""
    if state_type == "map_select":
        options = list(state.get("nodes", []))
        return [
            BridgeOption(
                action={
                    "action": "move",
                    "index": _read_int(option, "index"),
                    "point_type": str(option.get("type", "")),
                    "floor": _read_int(option, "row") + 1,
                },
                output_index=_read_int(option, "index"),
            )
            for option in options
        ]
    if state_type == "card_reward":
        options = list(state.get("cards", []))
        choices = [
            BridgeOption(
                action={
                    "action": "pick_card",
                    "index": _read_int(option, "index"),
                    "card_id": str(option.get("id", "")),
                    "card_type": option.get("type"),
                    "cost": option.get("cost"),
                    "upgraded": bool(option.get("upgraded", False)),
                },
                output_index=_read_int(option, "index"),
            )
            for option in options
        ]
        if state.get("can_skip", False):
            choices.append(
                BridgeOption(
                    action={"action": "skip", "index": -1},
                    output_index=None,
                )
            )
        return choices
    if state_type == "card_bundle":
        return [
            BridgeOption(
                action={
                    "action": "pick_card_bundle",
                    "index": _read_int(bundle, "index"),
                    "card_ids": [
                        str(card.get("id", ""))
                        for card in bundle.get("cards", [])
                    ],
                },
                output_index=_read_int(bundle, "index"),
            )
            for bundle in state.get("bundles", [])
        ]
    if state_type == "boss_relic":
        return [
            BridgeOption(
                action={
                    "action": "pick_relic",
                    "index": _read_int(option, "index"),
                    "relic_id": str(option.get("id", "")),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    if state_type == "shop":
        return [
            BridgeOption(
                action={
                    "action": str(option.get("id", "")),
                    "index": _read_int(option, "index"),
                    "price": option.get("price", 0),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    if state_type == "rest_site":
        return [
            BridgeOption(
                action={
                    "action": "rest_option",
                    "option_id": str(option.get("id", "")),
                    "index": _read_int(option, "index"),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    if state_type == "event":
        return [
            BridgeOption(
                action={
                    "action": "event_choice",
                    "option_id": str(option.get("option_id", "")),
                    "index": _read_int(option, "index"),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    if state_type == "crystal_sphere":
        return [
            BridgeOption(
                action={
                    "action": "divine_cell",
                    "index": _read_int(option, "index"),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    if state_type == "treasure":
        return [
            BridgeOption(
                action={
                    "action": "collect",
                    "index": _read_int(option, "index"),
                    "relic_id": str(option.get("id", "")),
                },
                output_index=_read_int(option, "index"),
            )
            for option in _enabled_bridge_options(state)
        ]
    raise ValueError(f"Bridge state type {state_type!r} is not a metagame choice")


def _enabled_bridge_options(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        option
        for option in state.get("options", [])
        if bool(option.get("enabled", True))
    ]
