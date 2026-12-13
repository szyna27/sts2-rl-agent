"""Tests for simple combat heuristic selectors."""

import numpy as np

from sts2_env.encounters.act1 import setup_shrinker_beetle_weak
from sts2_env.gym_env.combat_env import STS2CombatEnv
from sts2_env.heuristics import (
    choose_heuristic_action,
    incoming_attack_damage,
    evaluate_heuristics,
    show_combat,
    simulate_combat,
)


def test_incoming_damage_reads_current_enemy_intent():
    env = STS2CombatEnv(encounter_pool=[setup_shrinker_beetle_weak])
    _, info = env.reset(seed=7)
    assert env.combat is not None
    assert incoming_attack_damage(env.combat) >= 0
    action = choose_heuristic_action(env.combat, info["action_mask"], "block_first")
    assert np.asarray(info["action_mask"])[action] == 1


def test_heuristics_produce_a_complete_trace():
    trace = simulate_combat(
        setup_shrinker_beetle_weak,
        seed=7,
        heuristic="attack_first",
        max_steps=100,
    )
    assert trace.turns
    assert len(trace.turns) == len(trace.lost_health)
    assert trace.lost_health[0] == 0


def test_show_combat_prints_turn_hand_actions_and_totals(capsys):
    turns = show_combat(
        setup_shrinker_beetle_weak,
        seed=7,
        heuristic="attack_first",
        max_steps=100,
    )

    output = capsys.readouterr().out
    assert turns
    assert turns[0].hand
    assert any(turn.played_cards for turn in turns)
    assert any(turn.damage_dealt > 0 for turn in turns)
    assert any(turn.debuff_amount > 0 for turn in turns)
    assert "Ręka:" in output
    assert "Zagrane karty:" in output
    assert "Zablokowane obrażenia:" in output
    assert "Zadane obrażenia:" in output
    assert "Otrzymane obrażenia:" in output
    assert "Zmarnowany blok:" in output
    assert "Buffy (suma:" in output
    assert "Debuffy (suma:" in output
    assert "Suma:" in output
    assert all(
        value >= 0
        for turn in turns
        for value in (
            turn.blocked_damage,
            turn.damage_dealt,
            turn.damage_received,
            turn.wasted_block,
        )
    )


def test_batch_evaluation_reuses_the_same_seed_set():
    seeds = [7, 11, 19]
    results = evaluate_heuristics(
        setup_shrinker_beetle_weak,
        seeds,
        {"Block first": "block_first", "Attack first": "attack_first"},
    )
    assert set(results) == {"Block first", "Attack first"}
    assert all(len(traces) == len(seeds) for traces in results.values())
    assert all(
        traces[0].lost_health == simulate_combat(
            setup_shrinker_beetle_weak, seed=seeds[0], heuristic=heuristic
        ).lost_health
        for traces, heuristic in (
            (results["Block first"], "block_first"),
            (results["Attack first"], "attack_first"),
        )
    )


def test_other_characters_use_their_starter_decks():
    env = STS2CombatEnv(
        encounter_pool=[setup_shrinker_beetle_weak],
        character_id="Silent",
    )
    env.reset(seed=7)
    assert env.combat is not None
    assert env.combat.character_id == "Silent"
    assert len(env.combat.draw_pile) + len(env.combat.hand) == 12


def test_heuristics_select_legal_option_when_pending_choice_requires_selection():
    env = STS2CombatEnv(encounter_pool=[setup_shrinker_beetle_weak])
    env.reset(seed=7)
    assert env.combat is not None
    env.combat.pending_choice = object()  # type: ignore[assignment]
    mask = np.zeros(10, dtype=np.int8)
    mask[3] = 1
    mask[5] = 1
    for heuristic in ("attack_first", "block_first", "block_without_wasting"):
        action = choose_heuristic_action(env.combat, mask, heuristic)
        assert action == 3
        assert mask[action] == 1
