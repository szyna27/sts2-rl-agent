"""Tests for the full-run metagame state-value model."""

import numpy as np
import pytest
import torch

from sts2_env.metagame import (
    MetagameAgent,
    MetagameStateEncoder,
    StateValueNetwork,
    save_metagame_checkpoint,
    simulate_candidate_states,
)
from sts2_env.metagame_training import (
    MetagameRewardConfig,
    compute_metagame_reward,
    evaluate_metagame,
    make_maskable_ppo_combat_policy,
    train_metagame,
)
from sts2_env.run.run_manager import RunManager


def test_encoder_represents_full_deck_relics_and_run_context():
    manager = RunManager(seed=1)
    encoder = MetagameStateEncoder()

    observation = encoder.encode_manager(manager)

    assert observation.shape == (encoder.observation_size,)
    assert observation.dtype == np.float32
    assert observation[encoder.card_offsets["strikeironclad"]] == pytest.approx(0.5)
    relic_start = len(encoder.card_ids)
    numeric_count = len(encoder.schema()["numeric_features"])
    boss_start = relic_start + len(encoder.relic_ids) + numeric_count + 3
    character_start = boss_start + len(encoder.boss_ids)
    assert observation[relic_start + encoder.relic_offsets["burningblood"]] == 1.0
    assert observation[boss_start + encoder.boss_offsets["vantom"]] == 1.0
    assert observation[character_start + encoder.character_offsets["ironclad"]] == 1.0
    assert np.isfinite(observation).all()


def test_encoder_rejects_ids_not_in_the_model_schema():
    encoder = MetagameStateEncoder()

    with pytest.raises(ValueError, match="Unknown card ID"):
        encoder.encode_context({"deck": ["UNKNOWN_CARD"]})


def test_encoder_represents_pending_choice_selection_progress():
    manager = RunManager(seed=43)
    player = manager.run_state.player
    encoder = MetagameStateEncoder()
    player.request_deck_choice(
        prompt="Choose 2 cards to upgrade",
        cards=player.deck[:3],
        resolver=lambda _selected: None,
        allow_skip=False,
        min_count=2,
        max_count=2,
        require_manual_confirmation=True,
    )
    before = encoder.encode_manager(manager)
    selected = next(
        action
        for action in manager.get_available_actions()
        if action["action"] == "choose"
    )
    manager.take_action(selected)
    after = encoder.encode_manager(manager)

    choice_ratio_index = (
        len(encoder.card_ids)
        + len(encoder.relic_ids)
        + len(encoder.schema()["numeric_features"])
        - 1
    )
    assert before[choice_ratio_index] == 0.0
    assert after[choice_ratio_index] > 0.0
    assert not np.array_equal(before, after)


def test_exact_multi_select_offers_only_forward_actions():
    manager = RunManager(seed=47)
    player = manager.run_state.player
    player.request_deck_choice(
        prompt="Choose 2 cards to upgrade",
        cards=player.deck[:3],
        resolver=lambda _selected: None,
        allow_skip=False,
        min_count=2,
        max_count=2,
        require_manual_confirmation=True,
    )

    actions = manager.get_available_actions()
    assert not any(action["action"] == "confirm_choice" for action in actions)
    first = next(action for action in actions if action["action"] == "choose")
    manager.take_action(first)

    actions = manager.get_available_actions()
    assert not any(
        action["action"] == "choose" and action["index"] == first["index"]
        for action in actions
    )
    assert not any(action["action"] == "confirm_choice" for action in actions)
    second = next(action for action in actions if action["action"] == "choose")
    manager.take_action(second)

    actions = manager.get_available_actions()
    assert any(action["action"] == "confirm_choice" for action in actions)


def test_metagame_reward_shapes_floor_elite_boss_and_terminal_outcomes():
    assert compute_metagame_reward(
        floors_advanced=1,
        elite_won=True,
        boss_won=True,
        run_won=True,
    ) == 161.0
    assert compute_metagame_reward(died=True) == -50.0

    with pytest.raises(ValueError, match="non-negative"):
        compute_metagame_reward(floors_advanced=-1)


def test_reward_config_overrides_default_coefficients():
    config = MetagameRewardConfig(
        per_floor=2.0,
        elite_win=20.0,
        boss_win=60.0,
        run_win=120.0,
        death=-30.0,
    )

    assert compute_metagame_reward(
        floors_advanced=3,
        elite_won=True,
        config=config,
    ) == 26.0
    assert compute_metagame_reward(died=True, config=config) == -30.0


def test_candidate_simulation_does_not_mutate_the_live_run():
    manager = RunManager(seed=11)
    encoder = MetagameStateEncoder()
    initial_observation = encoder.encode_manager(manager)
    initial_deck = [card.card_id for card in manager.run_state.player.deck]

    candidates = simulate_candidate_states(manager, encoder=encoder)

    assert candidates
    assert manager.phase == RunManager.PHASE_MAP_CHOICE
    assert [card.card_id for card in manager.run_state.player.deck] == initial_deck
    np.testing.assert_array_equal(
        encoder.encode_manager(manager),
        initial_observation,
    )
    assert any(not np.array_equal(candidate, initial_observation) for candidate in candidates)


def test_candidate_simulation_rebinds_pending_choice_callbacks():
    manager = RunManager(seed=13)
    player = manager.run_state.player
    encoder = MetagameStateEncoder()

    def make_resolver(target_player):
        def resolver(_selected):
            target_player.current_hp -= 1

        return resolver

    player.request_deck_choice(
        prompt="Choose a card",
        cards=player.deck[:2],
        resolver=make_resolver(player),
        require_manual_confirmation=True,
    )

    candidates = simulate_candidate_states(manager, encoder=encoder)

    assert candidates
    assert player.current_hp == player.max_hp
    assert manager.run_state.pending_choice is not None
    hp_ratio_index = len(encoder.card_ids) + len(encoder.relic_ids)
    assert candidates[0][hp_ratio_index] == pytest.approx(
        (player.max_hp - 1) / player.max_hp
    )


def test_agent_selects_a_legal_candidate_action():
    manager = RunManager(seed=17)
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size=8)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    agent = MetagameAgent(model, encoder)

    action, candidate_state = agent.choose_action(manager)

    assert action in manager.get_available_actions()
    assert candidate_state.shape == (encoder.observation_size,)


def test_bridge_option_scoring_uses_shared_state_encoder():
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size=8)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    agent = MetagameAgent(model, encoder)
    state = {
        "type": "card_reward",
        "can_skip": True,
        "cards": [
            {"index": 0, "id": "BASH", "type": "Attack"},
            {"index": 1, "id": "INFLAME", "type": "Power"},
        ],
        "metagame_state": {
            "character_id": "Ironclad",
            "deck": ["STRIKE_IRONCLAD"],
            "relics": ["BURNING_BLOOD"],
            "hp": 70,
            "max_hp": 80,
            "gold": 99,
            "floor": 3,
            "act_index": 0,
            "act_floor": 3,
            "keys_to_act4": 0,
            "ascension": 0,
            "boss_id": "VantomBoss",
        },
    }

    choice = agent.choose_bridge_option(state)

    assert choice == 0


def test_training_runs_complete_episodes_with_a_frozen_combat_policy():
    model, encoder, result = train_metagame(
        episodes=1,
        combat_policy=lambda _: 0,
        seed=3,
        batch_size=4,
        replay_capacity=32,
        epsilon_start=1.0,
        epsilon_end=1.0,
        epsilon_decay_decisions=1,
        target_update_interval=2,
        max_combat_turns=1,
        hidden_size=8,
    )

    assert model.observation_size == encoder.observation_size
    assert len(result.episode_returns) == 1
    assert len(result.episode_wins) == 1
    assert result.decision_counts[0] > 0
    assert result.updates > 0


def test_checkpoint_round_trip_preserves_schema_and_predictions(tmp_path):
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size=8)
    observation = encoder.encode_manager(RunManager(seed=23))
    expected = model(torch.from_numpy(observation)).item()
    path = save_metagame_checkpoint(
        tmp_path / "metagame.pt",
        model,
        encoder,
        training_metadata={"combat_policy_frozen": True},
    )

    loaded = MetagameAgent.load(path)

    assert loaded.score_states([observation])[0] == pytest.approx(expected)


def test_training_periodic_checkpoint_callback_receives_partial_results():
    checkpoints: list[tuple[int, int, int]] = []

    def on_checkpoint(episode, _model, _encoder, result):
        checkpoints.append(
            (episode, len(result.episode_returns), result.updates)
        )

    train_metagame(
        episodes=2,
        combat_policy=lambda _: 0,
        seed=7,
        batch_size=2,
        replay_capacity=16,
        epsilon_start=1.0,
        epsilon_end=1.0,
        epsilon_decay_decisions=1,
        target_update_interval=2,
        max_combat_turns=1,
        hidden_size=8,
        checkpoint_every=1,
        checkpoint_callback=on_checkpoint,
    )

    assert [episode for episode, _, _ in checkpoints] == [1, 2]
    assert [episodes for _, episodes, _ in checkpoints] == [1, 2]
    assert checkpoints[-1][2] > 0


def test_training_rejects_negative_checkpoint_interval():
    with pytest.raises(ValueError, match="checkpoint_every"):
        train_metagame(
            episodes=1,
            combat_policy=lambda _: 0,
            seed=9,
            max_combat_turns=1,
            checkpoint_every=-1,
        )


def test_training_ends_a_run_that_exceeds_max_decisions():
    _model, _encoder, result = train_metagame(
        episodes=1,
        combat_policy=lambda _: 0,
        seed=11,
        batch_size=2,
        replay_capacity=8,
        epsilon_start=1.0,
        epsilon_end=1.0,
        epsilon_decay_decisions=1,
        target_update_interval=2,
        max_combat_turns=1,
        max_decisions=1,
        hidden_size=8,
    )

    assert result.decision_counts[0] == 1
    assert result.episode_wins[0] is False


def test_evaluation_reports_fixed_seed_metrics():
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size=8)
    seeds = (31, 32)

    result = evaluate_metagame(
        model=model,
        encoder=encoder,
        combat_policy=lambda _: 0,
        seeds=seeds,
        max_combat_turns=1,
    )

    assert result.seeds == seeds
    assert len(result.episode_returns) == 2
    assert len(result.episode_wins) == 2
    assert len(result.floors_reached) == 2
    assert all(count > 0 for count in result.decision_counts)
    metrics = result.metrics()
    assert metrics["episodes"] == 2.0
    assert 0.0 <= metrics["win_rate"] <= 1.0
    assert 0.0 <= metrics["boss_reach_rate"] <= 1.0
    assert metrics["mean_decisions"] == pytest.approx(
        sum(result.decision_counts) / 2
    )


def test_evaluation_requires_at_least_one_seed():
    encoder = MetagameStateEncoder()
    model = StateValueNetwork(encoder.observation_size, hidden_size=8)

    with pytest.raises(ValueError, match="seeds"):
        evaluate_metagame(
            model=model,
            encoder=encoder,
            combat_policy=lambda _: 0,
            seeds=(),
        )


def test_frozen_combat_policy_rejects_observation_size_mismatch(simple_combat):
    class _FakeSpace:
        shape = (3,)

    class _FakeModel:
        observation_space = _FakeSpace()

        def predict(self, observation, deterministic=True, action_masks=None):
            return 0, None

    policy = make_maskable_ppo_combat_policy(_FakeModel())

    with pytest.raises(ValueError, match="expects 3 observation features"):
        policy(simple_combat)


def test_combat_step_limit_ends_a_stuck_fight(monkeypatch):
    import types

    import sts2_env.metagame_training as metagame_training

    class _RunState:
        def __init__(self):
            self.player = types.SimpleNamespace(current_hp=80)
            self.lost = False

        def lose_run(self):
            self.lost = True

    class _Manager:
        def __init__(self):
            self.run_state = _RunState()
            self.phase = RunManager.PHASE_COMBAT

        def get_combat_state(self):
            return combat

        def take_action(self, _action):
            return {"success": True}

    combat = types.SimpleNamespace(
        is_over=False,
        turn_count=1,
        pending_choice=None,
        player_won=False,
    )
    manager = _Manager()
    monkeypatch.setattr(
        metagame_training, "get_action_mask", lambda _combat: np.ones(3, dtype=np.int8)
    )
    monkeypatch.setattr(
        metagame_training, "_apply_combat_action", lambda *_args: {"success": True}
    )

    won = metagame_training._resolve_combat(manager, lambda _combat: 1, 1)

    assert won is False
    assert manager.run_state.lost
