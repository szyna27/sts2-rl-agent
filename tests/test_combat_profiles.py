"""Tests for full-run-like combat context sampling."""

import numpy as np

from sts2_env.core.rng import Rng
from sts2_env.gym_env.combat_env import STS2CombatEnv
from sts2_env.gym_env.combat_profiles import sample_full_run_context
from sts2_env.relics.base import RelicId


def test_full_run_context_samples_relics_hp_and_no_potions():
    context = sample_full_run_context(
        "Ironclad", act=1, encounter_type="boss", rng=Rng(1234), max_hp=80
    )

    assert context.relics[0].relic_id is RelicId.BURNING_BLOOD
    assert 3 <= len(context.relics) <= 5  # starter + 2-4 extra relics
    relic_ids = [relic.relic_id for relic in context.relics]
    assert len(relic_ids) == len(set(relic_ids))
    assert 0.60 * 80 <= context.player_hp <= 0.90 * 80
    assert context.max_hp == 80
    assert len(context.potions) == 3
    assert all(potion is None for potion in context.potions)


def test_context_varies_with_seed_and_encounter_type():
    contexts = [
        sample_full_run_context(
            "Ironclad", act=1, encounter_type="weak", rng=Rng(seed), max_hp=80
        )
        for seed in range(5)
    ]
    assert len({context.player_hp for context in contexts}) > 1
    weak_relics = [len(context.relics) for context in contexts]
    boss = sample_full_run_context(
        "Ironclad", act=1, encounter_type="boss", rng=Rng(7), max_hp=80
    )
    assert max(weak_relics) < len(boss.relics)


def test_environment_full_run_profile_wires_context_into_combat():
    env = STS2CombatEnv(
        training_acts=(1,), character_id="Ironclad", profile="full_run"
    )
    try:
        observation, info = env.reset(seed=21)
        combat = env.combat
        assert combat is not None
        assert len(combat.relics) >= 1
        assert any(
            relic.relic_id is RelicId.BURNING_BLOOD for relic in combat.relics
        )
        assert info["relic_count"] == len(combat.relics)
        assert info["starting_hp"] == combat.player.current_hp
        assert info["starting_hp"] <= combat.player.max_hp
        assert observation.shape == env.observation_space.shape
        assert not any(potion is not None for potion in combat.potions)
    finally:
        env.close()


def test_environment_basic_profile_stays_relic_free():
    env = STS2CombatEnv(training_acts=(1,), character_id="Ironclad")
    try:
        _, info = env.reset(seed=22)
        combat = env.combat
        assert combat is not None
        assert combat.relics == []
        assert info["relic_count"] == 0
        assert info["starting_hp"] == env.player_hp
        assert not any(potion is not None for potion in combat.potions)
    finally:
        env.close()


def test_environment_deck_and_relic_overrides():
    from sts2_env.cards.factory import create_card
    from sts2_env.core.enums import CardId

    deck = [
        create_card(CardId.BASH, upgraded=True),
        create_card(CardId.DEFEND_IRONCLAD, upgraded=True),
    ]
    env = STS2CombatEnv(
        training_acts=(1,),
        profile="full_run",
        deck_override=deck,
        relics_override=("BURNING_BLOOD", "VAJRA"),
    )
    try:
        env.reset(seed=23)
        combat = env.combat
        assert combat is not None
        cards = (
            list(combat.hand) + list(combat.draw_pile) + list(combat.discard_pile)
        )
        assert len(cards) == 2
        assert all(card.upgraded for card in cards)
        assert [relic.relic_id.name for relic in combat.relics] == [
            "BURNING_BLOOD",
            "VAJRA",
        ]
    finally:
        env.close()


def test_profile_validation():
    try:
        STS2CombatEnv(training_acts=(1,), profile="unknown")
    except ValueError as exc:
        assert "profile" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected profile validation error")
