"""Tests for the 1-turn Beam Search combat optimizer."""

from __future__ import annotations

import numpy as np

from sts2_env.cards.factory import create_card
from sts2_env.combat_search import (
    BeamSearchCombatAgent,
    SearchConfig,
    choose_beam_search_action,
    clone_combat,
    create_strong_act1_ironclad_deck,
    plan_turn,
)
from sts2_env.core.combat import CombatState
from sts2_env.core.constants import ACTION_END_TURN
from sts2_env.core.creature import Creature
from sts2_env.core.damage import apply_damage, calculate_damage
from sts2_env.core.enums import CardId, PowerId, ValueProp
from sts2_env.encounters.act1 import (
    setup_cubex_construct_normal,
    setup_shrinker_beetle_weak,
    setup_vantom_boss,
)
from sts2_env.gym_env.action_space import get_action_mask
from sts2_env.gym_env.combat_env import STS2CombatEnv
from sts2_env.heuristics import simulate_combat
from sts2_env.monsters.intents import attack_intent, defend_intent
from sts2_env.monsters.state_machine import MonsterAI, MoveState


def _make_dummy_combat(
    *,
    hand_cards: list[CardId],
    enemy_hp: int,
    enemy_attack_damage: int,
    player_hp: int = 80,
    player_max_hp: int = 80,
    energy: int = 3,
) -> CombatState:
    deck = [create_card(cid) for cid in hand_cards]
    combat = CombatState(
        player_hp=player_hp,
        player_max_hp=player_max_hp,
        deck=deck,
        rng_seed=42,
        character_id="Ironclad",
    )
    enemy = Creature(max_hp=enemy_hp, monster_id="TEST_DUMMY")

    if enemy_attack_damage > 0:
        def move_fn(c: CombatState) -> None:
            dmg = calculate_damage(
                enemy_attack_damage, enemy, c.player, ValueProp.MOVE, c
            )
            apply_damage(c.player, dmg, ValueProp.MOVE, c, enemy)
            c._check_combat_end()  # noqa: SLF001

        intents = [attack_intent(enemy_attack_damage)]
    else:
        def move_fn(c: CombatState) -> None:
            enemy.gain_block(5)

        intents = [defend_intent()]

    state = MoveState("MOVE", move_fn, intents, follow_up_id="MOVE")
    ai = MonsterAI({"MOVE": state}, "MOVE")
    combat.add_enemy(enemy, ai)
    combat.start_combat()

    # Put the exact requested cards in hand with fixed energy for deterministic tests
    combat.hand = [create_card(cid) for cid in hand_cards]
    combat.draw_pile = []
    combat.discard_pile = []
    combat.energy = energy
    return combat


def test_clone_combat_does_not_mutate_original_after_end_turn():
    env = STS2CombatEnv(encounter_pool=[setup_cubex_construct_normal])
    env.reset(seed=123)
    assert env.combat is not None
    original = env.combat

    orig_hp = original.player.current_hp
    orig_block = original.player.block
    orig_energy = original.energy
    orig_round = original.round_number
    orig_hand_ids = [c.card_id for c in original.hand]
    orig_enemy_hps = [e.current_hp for e in original.enemies]
    orig_enemy_powers = [
        {pid: p.amount for pid, p in e.powers.items()} for e in original.enemies
    ]

    cloned = clone_combat(original)
    cloned.end_player_turn()

    assert original.player.current_hp == orig_hp
    assert original.player.block == orig_block
    assert original.energy == orig_energy
    assert original.round_number == orig_round
    assert [c.card_id for c in original.hand] == orig_hand_ids
    assert [e.current_hp for e in original.enemies] == orig_enemy_hps
    assert [
        {pid: p.amount for pid, p in e.powers.items()} for e in original.enemies
    ] == orig_enemy_powers


def test_beam_search_finds_order_dependent_lethal():
    """Bash (8 dmg + Vulnerable) -> Strike (9 dmg) kills 16 HP; reverse fails."""
    combat = _make_dummy_combat(
        hand_cards=[CardId.STRIKE_IRONCLAD, CardId.BASH, CardId.DEFEND_IRONCLAD],
        enemy_hp=16,
        enemy_attack_damage=12,
        energy=3,
    )
    plan = plan_turn(combat, SearchConfig(beam_width=8, max_depth=4))
    assert plan.score > 50_000.0

    # Executing the planned sequence must win the fight this turn
    for action in plan.actions:
        if combat.is_over:
            break
        mask = get_action_mask(combat)
        assert mask[action] == 1
        if action == ACTION_END_TURN:
            combat.end_player_turn()
        else:
            from sts2_env.gym_env.action_space import action_to_card_and_target

            hand_idx, target_idx = action_to_card_and_target(action)
            assert hand_idx is not None
            assert combat.play_card(hand_idx, target_idx)

    assert combat.player_won


def test_beam_search_blocks_lethal_incoming_damage():
    """At 6 HP vs 10 incoming damage (enemy 50 HP), must block to survive."""
    combat = _make_dummy_combat(
        hand_cards=[
            CardId.STRIKE_IRONCLAD,
            CardId.STRIKE_IRONCLAD,
            CardId.DEFEND_IRONCLAD,
            CardId.DEFEND_IRONCLAD,
        ],
        enemy_hp=50,
        enemy_attack_damage=10,
        player_hp=6,
        energy=3,
    )
    agent = BeamSearchCombatAgent(SearchConfig(beam_width=8, max_depth=4))

    for _ in range(10):
        mask = get_action_mask(combat)
        action = agent.select_action(combat, mask)
        assert mask[action] == 1
        if action == ACTION_END_TURN:
            combat.end_player_turn()
            break
        from sts2_env.gym_env.action_space import action_to_card_and_target

        hand_idx, target_idx = action_to_card_and_target(action)
        assert hand_idx is not None
        combat.play_card(hand_idx, target_idx)

    assert combat.player.is_alive
    assert not combat.is_over


def test_beam_search_plays_scaling_power_when_safe():
    """Against a non-attacking 120 HP enemy, Inflame (+2 Strength) should be played."""
    combat = _make_dummy_combat(
        hand_cards=[
            CardId.INFLAME,
            CardId.STRIKE_IRONCLAD,
            CardId.STRIKE_IRONCLAD,
            CardId.DEFEND_IRONCLAD,
        ],
        enemy_hp=120,
        enemy_attack_damage=0,
        energy=3,
    )
    agent = BeamSearchCombatAgent(SearchConfig(beam_width=8, max_depth=4))

    for _ in range(10):
        mask = get_action_mask(combat)
        action = agent.select_action(combat, mask)
        assert mask[action] == 1
        if action == ACTION_END_TURN:
            combat.end_player_turn()
            break
        from sts2_env.gym_env.action_space import action_to_card_and_target

        hand_idx, target_idx = action_to_card_and_target(action)
        assert hand_idx is not None
        combat.play_card(hand_idx, target_idx)

    assert combat.player.get_power_amount(PowerId.STRENGTH) >= 2


def test_beam_search_is_deterministic():
    env = STS2CombatEnv(encounter_pool=[setup_shrinker_beetle_weak])
    env.reset(seed=99)
    assert env.combat is not None
    cfg = SearchConfig(beam_width=6, max_depth=5)
    plan_a = plan_turn(env.combat, cfg)
    plan_b = plan_turn(env.combat, cfg)
    assert plan_a.actions == plan_b.actions
    assert plan_a.score == plan_b.score


def test_beam_search_agent_completes_full_combats_including_boss_with_choices():
    # Standard weak fight via simulate_combat helper
    agent = BeamSearchCombatAgent(SearchConfig(beam_width=6, max_depth=5))
    trace = simulate_combat(
        setup_shrinker_beetle_weak,
        seed=7,
        action_selector=agent,
        max_steps=150,
    )
    assert trace.terminated
    assert trace.won
    assert agent.total_plans > 0

    # Boss fight with strong deck (contains Armaments/Headbutt pending choices)
    deck, relics = create_strong_act1_ironclad_deck()
    assert len(deck) == 18
    env = STS2CombatEnv(
        encounter_pool=[setup_vantom_boss],
        training_act=1,
        profile="full_run",
        deck_override=deck,
        relics_override=relics,
        max_turns=60,
    )
    _, info = env.reset(seed=2026)
    boss_agent = BeamSearchCombatAgent(
        SearchConfig(beam_width=6, max_depth=6, max_node_expansions=60)
    )
    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 400:
        steps += 1
        assert env.combat is not None
        mask = info["action_mask"]
        action = boss_agent.select_action(env.combat, mask)
        assert np.asarray(mask)[action] == 1
        _, _, terminated, truncated, info = env.step(action)

    assert terminated or truncated

    # Stateless helper also returns a legal action
    env.reset(seed=2027)
    assert env.combat is not None
    mask = get_action_mask(env.combat)
    first = choose_beam_search_action(
        env.combat, mask, SearchConfig(beam_width=4, max_depth=4)
    )
    assert mask[first] == 1


def test_make_beam_search_combat_policy_works_in_metagame_env():
    from sts2_env.combat_search import make_beam_search_combat_policy
    from sts2_env.metagame_env import MetagameEnv

    policy = make_beam_search_combat_policy(
        SearchConfig(beam_width=4, max_depth=4, max_node_expansions=30)
    )
    env = MetagameEnv(combat_policy=policy)
    obs, _ = env.reset(seed=20361112)
    for _ in range(5):
        legal = np.flatnonzero(obs["mask"] > 0.5)
        obs, _, terminated, truncated, _ = env.step(int(legal[0]))
        if terminated or truncated:
            break
    assert env.manager is not None


def test_clone_combat_handles_recursive_closures():
    combat = _make_dummy_combat(
        hand_cards=[CardId.STRIKE_IRONCLAD],
        enemy_hp=20,
        enemy_attack_damage=5,
    )
    enemy = combat.enemies[0]

    def recursive_move(c: CombatState, depth: int = 1) -> None:
        if depth > 0:
            recursive_move(c, depth - 1)
            return
        enemy.gain_block(3)

    ai = combat.enemy_ais[enemy.combat_id]
    ai.states["MOVE"].effect_fn = recursive_move

    cloned = clone_combat(combat)
    cloned.end_player_turn()
    assert enemy.block == 0
    assert cloned.enemies[0].block == 3


def test_combat_policy_spec_builds_beam_search_policy():
    import pytest

    from sts2_env.metagame_env import CombatPolicySpec, build_combat_policy

    spec = CombatPolicySpec(
        beam_search=True,
        beam_width=4,
        beam_max_depth=5,
        beam_max_expansions=40,
        beam_use_potions=False,
    )
    assert spec.describe() == "beam_search:w4_d5_e40_potions0"
    policy = build_combat_policy(spec)
    assert callable(policy)

    env = STS2CombatEnv(encounter_pool=[setup_shrinker_beetle_weak])
    env.reset(seed=7)
    assert env.combat is not None
    action = policy(env.combat)
    assert get_action_mask(env.combat)[action] == 1

    with pytest.raises(ValueError, match="exactly one"):
        CombatPolicySpec(beam_search=True, heuristic="attack_first")
