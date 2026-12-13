"""1-turn Beam Search combat optimizer for Slay the Spire 2.

Implements a combinatorial lookahead strategy for single-turn combat planning:
at the start of a turn (or whenever a non-deterministic effect changes the
hand), the solver clones the live :class:`CombatState`, expands legal action
sequences within the current turn using Beam Search with state deduplication
and identical-card pruning, simulates ``end_player_turn()`` on candidate leaf
states, and chooses the sequence that maximizes a domain-informed state
evaluation function.

This provides an interpretable optimization method (search over action sequences)
that complements the simple greedy heuristics in ``sts2_env.heuristics`` and
the RL policies trained via ``MaskablePPO``.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import dataclass, field
import time
from types import CellType, FunctionType
from typing import Any

import numpy as np

from sts2_env.cards.base import preserve_instance_counter
from sts2_env.core.combat import CombatState
from sts2_env.core.constants import ACTION_END_TURN
from sts2_env.core.enums import CardType, PowerId, PowerType
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    get_action_mask,
    is_potion_action,
)
from sts2_env.heuristics import incoming_attack_damage
from sts2_env.monsters.state_machine import (
    ConditionalBranchState,
    MoveState,
    RandomBranchState,
)


_WIN_SCORE = 100_000.0
_LOSS_SCORE = -100_000.0

# Specific high-impact player powers whose per-stack value differs from a
# generic buff. Looked up dynamically via PowerId so optional/character powers
# remain safe across enum updates.
_PLAYER_POWER_WEIGHTS: dict[PowerId, float] = {
    PowerId.STRENGTH: 14.0,
    PowerId.DEXTERITY: 13.0,
    PowerId.DEMON_FORM: 26.0,
    PowerId.FEEL_NO_PAIN: 14.0,
    PowerId.DARK_EMBRACE: 18.0,
    PowerId.CORRUPTION: 20.0,
    PowerId.BARRICADE: 22.0,
    PowerId.METALLICIZE: 11.0,
    PowerId.PLATING: 9.0,
    PowerId.THORNS: 7.0,
    PowerId.ARTIFACT: 10.0,
    PowerId.BUFFER: 18.0,
    PowerId.INTANGIBLE: 24.0,
    PowerId.VIGOR: 3.0,
    PowerId.VULNERABLE: -10.0,
    PowerId.WEAK: -8.0,
    PowerId.FRAIL: -7.0,
}

_ENEMY_DEBUFF_WEIGHTS: dict[PowerId, float] = {
    PowerId.VULNERABLE: 6.5,
    PowerId.WEAK: 5.5,
}


@dataclass(frozen=True)
class SearchEvalWeights:
    """Weights of the end-of-turn state evaluation objective."""

    hp_loss_weight: float = 6.0
    low_hp_penalty_weight: float = 4.0
    enemy_hp_weight: float = 2.5
    kill_bonus: float = 28.0
    focus_fire_weight: float = 0.25
    player_buff_scale: float = 1.0
    generic_player_buff_weight: float = 9.0
    generic_player_debuff_weight: float = -6.0
    enemy_debuff_scale: float = 1.0
    generic_enemy_debuff_weight: float = 3.5
    enemy_buff_penalty: float = -4.0
    status_curse_penalty: float = -4.0
    potion_use_penalty: float = -35.0
    remaining_energy_midturn_bonus: float = 0.4


@dataclass(frozen=True)
class SearchConfig:
    """Hyperparameters controlling the 1-turn Beam Search budget."""

    beam_width: int = 10
    max_depth: int = 8
    max_node_expansions: int = 120
    use_potions: bool = False
    evaluate_end_turn: bool = True
    weights: SearchEvalWeights = field(default_factory=SearchEvalWeights)


@dataclass(frozen=True)
class TurnPlan:
    """Result of planning a single turn (or remaining turn suffix)."""

    actions: tuple[int, ...]
    score: float
    nodes_expanded: int
    end_turn_evals: int
    elapsed_ms: float


@dataclass(frozen=True)
class _CombatSnapshot:
    """Baseline metrics captured at the start of a planning call."""

    player_hp: int
    player_max_hp: int
    enemy_hp_by_id: dict[int, int]
    living_enemy_ids: frozenset[int]
    player_powers: dict[PowerId, int]
    enemy_powers: dict[int, dict[PowerId, int]]
    junk_cards: int
    potions_held: int


@dataclass
class _SearchNode:
    combat: CombatState
    actions: tuple[int, ...]
    midturn_score: float


def _rebind_fn(
    fn: Any,
    memo: dict[int, Any],
    seen: dict[int, Any],
) -> Any:
    """Rebind closures and default args of a function onto deepcopied objects.

    Pre-allocates ``CellType`` slots and registers ``rebound`` in ``seen``
    before traversing closure cells so self-recursive and mutually recursive
    monster/card closures never trigger ``RecursionError``.
    """
    if not isinstance(fn, FunctionType):
        return fn
    fn_id = id(fn)
    if fn_id in seen:
        return seen[fn_id]

    has_closure = fn.__closure__ is not None
    has_defaults = fn.__defaults__ is not None
    has_kwdefaults = fn.__kwdefaults__ is not None
    if not (has_closure or has_defaults or has_kwdefaults):
        seen[fn_id] = fn
        return fn

    placeholder_cells = (
        tuple(CellType() for _ in fn.__closure__) if has_closure else None
    )
    rebound = FunctionType(
        fn.__code__,
        fn.__globals__,
        fn.__name__,
        None,
        placeholder_cells,
    )
    rebound.__annotations__ = fn.__annotations__
    rebound.__dict__.update(fn.__dict__)
    seen[fn_id] = rebound

    if has_closure and placeholder_cells is not None:
        for orig_cell, new_cell in zip(fn.__closure__, placeholder_cells):
            try:
                content = orig_cell.cell_contents
            except ValueError:
                continue
            if isinstance(content, FunctionType):
                new_cell.cell_contents = _rebind_fn(content, memo, seen)
            else:
                new_cell.cell_contents = copy.deepcopy(content, memo)

    if has_defaults:
        rebound.__defaults__ = tuple(
            _rebind_fn(val, memo, seen)
            if isinstance(val, FunctionType)
            else copy.deepcopy(val, memo)
            for val in fn.__defaults__
        )

    if has_kwdefaults:
        rebound.__kwdefaults__ = {
            k: (
                _rebind_fn(v, memo, seen)
                if isinstance(v, FunctionType)
                else copy.deepcopy(v, memo)
            )
            for k, v in fn.__kwdefaults__.items()
        }

    return rebound


def clone_combat(combat: CombatState) -> CombatState:
    """Return an isolated deep copy of ``combat`` with rebound closures.

    Monster move functions and pending card-choice resolvers capture live
    ``Creature`` / ``CombatState`` references in Python closures. Rebinding
    them against the same deepcopy ``memo`` guarantees that stepping or ending
    the turn on the clone never mutates the original fight.
    """
    memo: dict[int, Any] = {}
    clone = copy.deepcopy(combat, memo)
    seen_fns: dict[int, Any] = {}

    if clone._pending_turn_setup is not None:
        clone._pending_turn_setup = _rebind_fn(
            clone._pending_turn_setup, memo, seen_fns
        )

    if clone.pending_choice is not None and clone.pending_choice.resolver is not None:
        clone.pending_choice.resolver = _rebind_fn(
            clone.pending_choice.resolver, memo, seen_fns
        )

    for ai in clone.enemy_ais.values():
        for state in ai.states.values():
            if isinstance(state, MoveState):
                state.effect_fn = _rebind_fn(state.effect_fn, memo, seen_fns)
            elif isinstance(state, RandomBranchState):
                for branch in state.branches:
                    if callable(branch.base_weight):
                        branch.base_weight = _rebind_fn(
                            branch.base_weight, memo, seen_fns
                        )
            elif isinstance(state, ConditionalBranchState):
                state.branches = [
                    (_rebind_fn(cond, memo, seen_fns), target_id)
                    for cond, target_id in state.branches
                ]

    return clone


def _apply_combat_action(combat: CombatState, action: int) -> bool:
    """Execute one Gymnasium action index directly on ``combat``."""
    if combat.is_over:
        return False
    if combat.pending_choice is not None:
        if action == ACTION_END_TURN:
            combat.resolve_pending_choice(None)
        else:
            combat.resolve_pending_choice(action - 1)
        return True
    if action == ACTION_END_TURN:
        combat.end_player_turn()
        return True
    if is_potion_action(action):
        slot_idx, target_idx = action_to_potion_and_target(action)
        return slot_idx is not None and combat.use_potion(
            slot_idx, target_index=target_idx
        )
    hand_idx, target_idx = action_to_card_and_target(action)
    return hand_idx is not None and combat.play_card(hand_idx, target_idx)


def _count_junk_cards(combat: CombatState) -> int:
    total = 0
    for pile in (combat.hand, combat.draw_pile, combat.discard_pile):
        for card in pile:
            if card.card_type in (CardType.STATUS, CardType.CURSE):
                total += 1
    return total


def _count_potions(combat: CombatState) -> int:
    return sum(1 for potion in combat.potions if potion is not None)


def _capture_snapshot(combat: CombatState) -> _CombatSnapshot:
    return _CombatSnapshot(
        player_hp=combat.player.current_hp,
        player_max_hp=max(1, combat.player.max_hp),
        enemy_hp_by_id={e.combat_id: e.current_hp for e in combat.enemies},
        living_enemy_ids=frozenset(
            e.combat_id for e in combat.enemies if e.is_alive
        ),
        player_powers={
            pid: power.amount for pid, power in combat.player.powers.items()
        },
        enemy_powers={
            e.combat_id: {pid: power.amount for pid, power in e.powers.items()}
            for e in combat.enemies
        },
        junk_cards=_count_junk_cards(combat),
        potions_held=_count_potions(combat),
    )


def _score_powers(
    combat: CombatState,
    baseline: _CombatSnapshot,
    weights: SearchEvalWeights,
) -> float:
    score = 0.0

    # Player powers (delta vs start of turn so we reward gaining scaling buffs)
    for pid, power in combat.player.powers.items():
        prev = baseline.player_powers.get(pid, 0)
        delta = power.amount - prev
        if delta == 0:
            continue
        if pid in _PLAYER_POWER_WEIGHTS:
            # Cap stack gain lightly for multiplicative powers to avoid overflow
            eff_delta = max(-10, min(10, delta))
            score += _PLAYER_POWER_WEIGHTS[pid] * eff_delta * weights.player_buff_scale
        elif power.power_type == PowerType.BUFF:
            eff_delta = max(-6, min(6, delta))
            score += weights.generic_player_buff_weight * eff_delta * weights.player_buff_scale
        else:
            eff_delta = max(-6, min(6, delta))
            score += weights.generic_player_debuff_weight * eff_delta

    # Also account for powers that disappeared completely
    for pid, prev in baseline.player_powers.items():
        if pid not in combat.player.powers and prev != 0:
            if pid in _PLAYER_POWER_WEIGHTS:
                score -= _PLAYER_POWER_WEIGHTS[pid] * max(-10, min(10, prev)) * weights.player_buff_scale

    # Enemy debuffs / buffs on living enemies
    for enemy in combat.enemies:
        if not enemy.is_alive:
            continue
        # Debuffs matter much more on high-HP enemies (elites/bosses)
        hp_scale = min(1.8, max(0.5, enemy.current_hp / 50.0))
        prev_map = baseline.enemy_powers.get(enemy.combat_id, {})
        for pid, power in enemy.powers.items():
            prev = prev_map.get(pid, 0)
            delta = power.amount - prev
            if delta == 0:
                continue
            if pid in _ENEMY_DEBUFF_WEIGHTS:
                # Cap stacks at 4 so stacking 8 Vulnerable isn't overvalued
                eff = min(power.amount, 4) - min(prev, 4)
                score += _ENEMY_DEBUFF_WEIGHTS[pid] * eff * hp_scale * weights.enemy_debuff_scale
            elif pid == PowerId.STRENGTH:
                # Negative Strength delta on an enemy is great; positive is bad
                score += (-6.0 * max(-6, min(6, delta))) * hp_scale
            elif power.power_type == PowerType.DEBUFF:
                score += weights.generic_enemy_debuff_weight * max(-5, min(5, delta)) * hp_scale
            elif power.power_type == PowerType.BUFF and delta > 0:
                score += weights.enemy_buff_penalty * min(5, delta) * hp_scale

    return score


def evaluate_combat_state(
    combat: CombatState,
    baseline: _CombatSnapshot,
    weights: SearchEvalWeights,
    *,
    is_post_end_turn: bool,
) -> float:
    """Evaluate a combat state relative to ``baseline``.

    When ``is_post_end_turn=True``, enemy attacks and end-of-turn effects have
    already resolved, so ``combat.player.current_hp`` reflects exact HP loss.
    When ``is_post_end_turn=False`` (mid-turn pruning), incoming attack damage
    minus current block is used as a fast estimate of HP loss.
    """
    potions_used = max(0, baseline.potions_held - _count_potions(combat))
    potion_cost = potions_used * weights.potion_use_penalty

    if combat.is_over:
        if combat.player_won:
            return _WIN_SCORE + 20.0 * combat.player.current_hp + potion_cost
        enemy_dmg = sum(
            max(0, baseline.enemy_hp_by_id.get(e.combat_id, 0) - max(0, e.current_hp))
            for e in combat.enemies
        )
        return _LOSS_SCORE + enemy_dmg + potion_cost

    # Enemy damage & kills
    total_enemy_hp_lost = 0
    enemies_killed = 0
    living_hps: list[int] = []
    for enemy in combat.enemies:
        prev_hp = baseline.enemy_hp_by_id.get(enemy.combat_id, enemy.max_hp)
        cur_hp = max(0, enemy.current_hp) if enemy.is_alive else 0
        total_enemy_hp_lost += max(0, prev_hp - cur_hp)
        if enemy.combat_id in baseline.living_enemy_ids and not enemy.is_alive:
            enemies_killed += 1
        elif enemy.is_alive:
            living_hps.append(cur_hp)

    # Focus-fire bonus: when multiple enemies live, reward pushing one closer
    # to zero rather than spreading small chips across all of them.
    focus_bonus = 0.0
    if len(living_hps) >= 2:
        focus_bonus = weights.focus_fire_weight * (max(living_hps) - min(living_hps))

    # Player HP loss (exact after end_player_turn, estimated mid-turn)
    actual_hp_delta = combat.player.current_hp - baseline.player_hp
    if is_post_end_turn:
        projected_hp = combat.player.current_hp
        hp_lost = max(0, -actual_hp_delta)
        hp_healed = max(0, actual_hp_delta)
    else:
        incoming = incoming_attack_damage(combat)
        projected_unblocked = max(0, incoming - combat.player.block)
        projected_hp = combat.player.current_hp - projected_unblocked
        if projected_hp <= 0:
            return _LOSS_SCORE * 0.5 + total_enemy_hp_lost + potion_cost
        hp_lost = max(0, -actual_hp_delta) + projected_unblocked
        hp_healed = max(0, actual_hp_delta)

    # Non-linear urgency when player HP gets low
    hp_ratio = max(0.0, projected_hp / baseline.player_max_hp)
    low_hp_multiplier = 1.0 + weights.low_hp_penalty_weight * max(0.0, 0.45 - hp_ratio)

    hp_term = -weights.hp_loss_weight * low_hp_multiplier * hp_lost + 3.5 * hp_healed
    enemy_term = (
        weights.enemy_hp_weight * total_enemy_hp_lost
        + weights.kill_bonus * enemies_killed
        + focus_bonus
    )
    power_term = _score_powers(combat, baseline, weights)

    junk_delta = _count_junk_cards(combat) - baseline.junk_cards
    junk_term = weights.status_curse_penalty * junk_delta

    midturn_energy = (
        0.0
        if is_post_end_turn
        else weights.remaining_energy_midturn_bonus * combat.energy
    )

    return hp_term + enemy_term + power_term + junk_term + potion_cost + midturn_energy


def _state_signature(combat: CombatState) -> tuple[Any, ...]:
    """Canonical transposition key to merge equivalent card-play permutations."""
    player_powers = tuple(
        sorted((pid.value, p.amount) for pid, p in combat.player.powers.items())
    )
    enemies = tuple(
        (
            e.combat_id,
            e.is_alive,
            e.current_hp,
            e.block,
            tuple(sorted((pid.value, p.amount) for pid, p in e.powers.items())),
        )
        for e in combat.enemies
    )
    hand = tuple(
        sorted(
            (card.card_id.value, card.upgraded, card.cost)
            for card in combat.hand
        )
    )
    pending = (
        (
            combat.pending_choice.prompt,
            len(combat.pending_choice.options),
            tuple(sorted(combat.pending_choice.selected_indices)),
        )
        if combat.pending_choice is not None
        else None
    )
    return (
        combat.is_over,
        combat.player_won,
        combat.player.current_hp,
        combat.player.block,
        combat.energy,
        combat.stars,
        player_powers,
        enemies,
        hand,
        len(combat.draw_pile),
        len(combat.discard_pile),
        len(combat.exhaust_pile),
        pending,
    )


def _pruned_legal_actions(
    combat: CombatState,
    action_mask: np.ndarray,
    *,
    use_potions: bool,
) -> list[int]:
    """Return legal non-END_TURN actions with identical-card deduplication."""
    legal = [int(a) for a in np.flatnonzero(action_mask)]
    if combat.pending_choice is not None:
        return legal

    selected: list[int] = []
    seen_card_keys: set[tuple[Any, ...]] = set()
    for action in legal:
        if action == ACTION_END_TURN:
            continue
        if is_potion_action(action):
            if use_potions:
                selected.append(action)
            continue
        hand_idx, target_idx = action_to_card_and_target(action)
        if hand_idx is None or hand_idx >= len(combat.hand):
            continue
        card = combat.hand[hand_idx]
        key = (
            card.card_id.value,
            card.upgraded,
            card.cost,
            getattr(card, "base_damage", None),
            getattr(card, "base_block", None),
            target_idx,
        )
        if key in seen_card_keys:
            continue
        seen_card_keys.add(key)
        selected.append(action)
    return selected


def _finalize_and_score(
    combat: CombatState,
    baseline: _CombatSnapshot,
    config: SearchConfig,
) -> float:
    """Resolve any open choice, simulate ``end_player_turn()``, and score."""
    if combat.is_over or not config.evaluate_end_turn:
        return evaluate_combat_state(
            combat, baseline, config.weights, is_post_end_turn=combat.is_over
        )

    leaf = clone_combat(combat)
    with preserve_instance_counter():
        # Close any leftover pending choice safely before ending the turn
        guard = 0
        while leaf.pending_choice is not None and not leaf.is_over and guard < 10:
            guard += 1
            mask = get_action_mask(leaf)
            if mask[ACTION_END_TURN]:
                leaf.resolve_pending_choice(None)
            else:
                choices = [int(a) for a in np.flatnonzero(mask) if int(a) != ACTION_END_TURN]
                if not choices:
                    break
                leaf.resolve_pending_choice(choices[0] - 1)
        if not leaf.is_over:
            leaf.end_player_turn()

    return evaluate_combat_state(
        leaf, baseline, config.weights, is_post_end_turn=True
    )


def plan_turn(
    combat: CombatState,
    config: SearchConfig | None = None,
) -> TurnPlan:
    """Run 1-turn Beam Search from ``combat`` and return the best action sequence."""
    cfg = config or SearchConfig()
    start_time = time.perf_counter()

    if combat.is_over:
        return TurnPlan(
            actions=(ACTION_END_TURN,),
            score=0.0,
            nodes_expanded=0,
            end_turn_evals=0,
            elapsed_ms=0.0,
        )

    baseline = _capture_snapshot(combat)
    root_mask = get_action_mask(combat)
    root_actions = _pruned_legal_actions(
        combat, root_mask, use_potions=cfg.use_potions
    )

    if not root_actions:
        return TurnPlan(
            actions=(ACTION_END_TURN,),
            score=_finalize_and_score(combat, baseline, cfg),
            nodes_expanded=0,
            end_turn_evals=1,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    best_actions: tuple[int, ...] = (ACTION_END_TURN,)
    best_score = float("-inf")
    end_turn_evals = 0

    # Evaluate immediate END_TURN as the baseline candidate (only if legal)
    if root_mask[ACTION_END_TURN]:
        best_score = _finalize_and_score(combat, baseline, cfg)
        end_turn_evals += 1

    beam: list[_SearchNode] = [
        _SearchNode(
            combat=clone_combat(combat),
            actions=(),
            midturn_score=evaluate_combat_state(
                combat, baseline, cfg.weights, is_post_end_turn=False
            ),
        )
    ]
    seen_signatures: dict[tuple[Any, ...], float] = {
        _state_signature(combat): beam[0].midturn_score
    }
    nodes_expanded = 0

    for _depth in range(cfg.max_depth):
        if not beam or nodes_expanded >= cfg.max_node_expansions:
            break

        next_candidates: dict[tuple[Any, ...], _SearchNode] = {}
        terminal_leaves: list[_SearchNode] = []

        for node in beam:
            if nodes_expanded >= cfg.max_node_expansions:
                break
            mask = get_action_mask(node.combat)
            actions = _pruned_legal_actions(
                node.combat, mask, use_potions=cfg.use_potions
            )
            if not actions:
                terminal_leaves.append(node)
                continue

            for action in actions:
                if nodes_expanded >= cfg.max_node_expansions:
                    break
                child_combat = clone_combat(node.combat)
                with preserve_instance_counter():
                    ok = _apply_combat_action(child_combat, action)
                if not ok:
                    continue
                nodes_expanded += 1
                child_actions = node.actions + (action,)

                # Short-circuit immediately on winning/losing or turn-ending actions
                if child_combat.is_over or child_combat.round_number != combat.round_number:
                    score = evaluate_combat_state(
                        child_combat,
                        baseline,
                        cfg.weights,
                        is_post_end_turn=True,
                    )
                    end_turn_evals += 1
                    if score > best_score:
                        best_score = score
                        best_actions = child_actions
                    continue

                sig = _state_signature(child_combat)
                mid_score = evaluate_combat_state(
                    child_combat,
                    baseline,
                    cfg.weights,
                    is_post_end_turn=False,
                )
                prev_best = seen_signatures.get(sig)
                if prev_best is not None and mid_score <= prev_best + 1e-9:
                    continue
                seen_signatures[sig] = mid_score
                existing = next_candidates.get(sig)
                if existing is None or mid_score > existing.midturn_score:
                    next_candidates[sig] = _SearchNode(
                        combat=child_combat,
                        actions=child_actions,
                        midturn_score=mid_score,
                    )

        # Evaluate any dead-end states (no more legal card plays) at end of turn
        for leaf in terminal_leaves:
            if leaf.actions:
                score = _finalize_and_score(leaf.combat, baseline, cfg)
                end_turn_evals += 1
                if score > best_score:
                    best_score = score
                    best_actions = leaf.actions + (ACTION_END_TURN,)

        ranked = sorted(
            next_candidates.values(),
            key=lambda n: n.midturn_score,
            reverse=True,
        )
        beam = ranked[: cfg.beam_width]

        # Also check ending the turn early from the top states in the beam
        # (important for thorns/spikers, time-limit powers, or avoiding bad plays)
        for candidate in beam[: max(2, cfg.beam_width // 2)]:
            if candidate.combat.pending_choice is not None:
                continue
            score = _finalize_and_score(candidate.combat, baseline, cfg)
            end_turn_evals += 1
            if score > best_score:
                best_score = score
                best_actions = candidate.actions + (ACTION_END_TURN,)

    # Evaluate remaining beam nodes at max_depth / budget cap
    for node in beam:
        if not node.actions:
            continue
        score = _finalize_and_score(node.combat, baseline, cfg)
        end_turn_evals += 1
        if score > best_score:
            best_score = score
            best_actions = node.actions + (ACTION_END_TURN,)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return TurnPlan(
        actions=best_actions,
        score=best_score,
        nodes_expanded=nodes_expanded,
        end_turn_evals=end_turn_evals,
        elapsed_ms=elapsed_ms,
    )


class BeamSearchCombatAgent:
    """Stateful 1-turn Beam Search selector compatible with ``ActionSelector``.

    Caches the planned sequence for the current turn so that a single Beam
    Search call serves the entire turn unless a non-deterministic event or
    unexpected mask forces replanning.
    """

    def __init__(self, config: SearchConfig | None = None) -> None:
        self.config = config or SearchConfig()
        self._planned_round: int | None = None
        self._planned_combat_id: int | None = None
        self._queue: list[int] = []
        self.total_plans: int = 0
        self.total_nodes_expanded: int = 0
        self.total_search_ms: float = 0.0

    def reset_plan(self) -> None:
        self._planned_round = None
        self._planned_combat_id = None
        self._queue.clear()

    def __call__(self, combat: CombatState, action_mask: np.ndarray) -> int:
        return self.select_action(combat, action_mask)

    def select_action(
        self, combat: CombatState, action_mask: np.ndarray
    ) -> int:
        combat_obj_id = id(combat)
        if (
            self._planned_combat_id == combat_obj_id
            and self._planned_round == combat.round_number
            and self._queue
        ):
            next_action = self._queue[0]
            if 0 <= next_action < len(action_mask) and action_mask[next_action]:
                self._queue.pop(0)
                return next_action
            self._queue.clear()

        plan = plan_turn(combat, self.config)
        self.total_plans += 1
        self.total_nodes_expanded += plan.nodes_expanded
        self.total_search_ms += plan.elapsed_ms

        self._planned_combat_id = combat_obj_id
        self._planned_round = combat.round_number
        self._queue = list(plan.actions)

        if self._queue:
            first = self._queue.pop(0)
            if 0 <= first < len(action_mask) and action_mask[first]:
                return first

        # Fallback: pick first legal action (preferring END_TURN if legal)
        if action_mask[ACTION_END_TURN]:
            return ACTION_END_TURN
        legal = np.flatnonzero(action_mask)
        return int(legal[0]) if len(legal) > 0 else ACTION_END_TURN


def choose_beam_search_action(
    combat: CombatState,
    action_mask: np.ndarray,
    config: SearchConfig | None = None,
) -> int:
    """Stateless wrapper that plans from ``combat`` and returns the first action."""
    plan = plan_turn(combat, config)
    if plan.actions:
        first = plan.actions[0]
        if 0 <= first < len(action_mask) and action_mask[first]:
            return first
    if action_mask[ACTION_END_TURN]:
        return ACTION_END_TURN
    legal = np.flatnonzero(action_mask)
    return int(legal[0]) if len(legal) > 0 else ACTION_END_TURN


def make_beam_search_combat_policy(config: SearchConfig | None = None):
    """Wrap :class:`BeamSearchCombatAgent` for ``MetagameEnv`` / ``RunManager``."""
    agent = BeamSearchCombatAgent(config)

    def select_action(combat: CombatState) -> int:
        return agent.select_action(combat, get_action_mask(combat))

    return select_action


def create_strong_act1_ironclad_deck() -> tuple[list[Any], tuple[str, ...]]:
    """Return the curated 18-card upgraded Act 1 Ironclad deck & 4 relics.

    Mirrors the strong-deck control in ``docs/TRAINING_REPORT.md`` (§8) so
    search and RL policies can be compared on identical boss setups.
    """
    from sts2_env.cards.factory import create_card
    from sts2_env.core.enums import CardId

    card_ids: Sequence[CardId] = (
        CardId.STRIKE_IRONCLAD,
        CardId.STRIKE_IRONCLAD,
        CardId.STRIKE_IRONCLAD,
        CardId.DEFEND_IRONCLAD,
        CardId.DEFEND_IRONCLAD,
        CardId.DEFEND_IRONCLAD,
        CardId.BASH,
        CardId.SHRUG_IT_OFF,
        CardId.SHRUG_IT_OFF,
        CardId.POMMEL_STRIKE,
        CardId.POMMEL_STRIKE,
        CardId.INFLAME,
        CardId.FEEL_NO_PAIN_CARD,
        CardId.BATTLE_TRANCE,
        CardId.HEADBUTT,
        CardId.UPPERCUT,
        CardId.WHIRLWIND,
        CardId.ARMAMENTS,
    )
    deck = [create_card(cid, upgraded=True) for cid in card_ids]
    relics = ("BurningBlood", "Vajra", "BagOfPreparation", "Anchor")
    return deck, relics
