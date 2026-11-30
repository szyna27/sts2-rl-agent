"""Tests for the PPO metagame policy stack (schema v3)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from sts2_env.metagame_env import (
    CombatPolicySpec,
    MetagameEnv,
    evaluate_metagame_policy,
    make_metagame_vec_env,
)
from sts2_env.metagame_observation import (
    CANDIDATE_FEATURES,
    MAX_CANDIDATES,
    MetagameObservationEncoder,
)
from sts2_env.metagame_ppo import (
    MetagamePolicyAgent,
    make_metagame_ppo,
    policy_metadata_path,
    save_policy_metadata,
)
from sts2_env.metagame_ppo_training import make_best_checkpoint_callback
from sts2_env.metagame_reward import (
    MetagameRunRewardConfig,
    compute_metagame_reward_breakdown,
    compute_metagame_run_reward,
    count_completed_floors,
)
from sts2_env.metagame_training import make_heuristic_combat_policy
from sts2_env.run.run_manager import RunManager


def _combat_policy(name: str = "block_first"):
    return make_heuristic_combat_policy(name)


# ----------------------------------------------------------------------
# Observation encoding
# ----------------------------------------------------------------------


def test_state_encoding_shape_and_deck_statistics():
    encoder = MetagameObservationEncoder()
    manager = RunManager(seed=7)

    state = encoder.encode_state_manager(manager)

    assert state.shape == (encoder.state_size,)
    assert state.dtype == np.float32
    assert encoder.state_size == (
        len(encoder.card_ids)
        + len(encoder.relic_ids)
        + 20
        + 3
        + len(encoder.boss_ids)
        + len(encoder.character_ids)
        + len(encoder.phase_ids)
        + len(encoder.room_types)
    )
    numeric_start = len(encoder.card_ids) + len(encoder.relic_ids)
    deck_stats = state[numeric_start + 10 : numeric_start + 20]
    # Starter Ironclad deck: 10 cards, 6 attacks, 4 skills, no upgrades.
    assert deck_stats[0] == pytest.approx(10 / 40)
    assert deck_stats[3] == pytest.approx(0.6)
    assert deck_stats[4] == pytest.approx(0.4)
    assert np.isfinite(state).all()


def test_state_encoder_rejects_unknown_card_ids():
    encoder = MetagameObservationEncoder()
    with pytest.raises(ValueError, match="Unknown card ID"):
        encoder.encode_state_context({"deck": ["UNKNOWN_CARD"]})


def test_candidate_features_cover_kind_params_and_metadata():
    encoder = MetagameObservationEncoder()

    card = encoder.encode_candidate(
        {
            "action": "pick_card",
            "index": 1,
            "card_id": "BASH",
            "rarity": "RARE",
            "upgraded": True,
            "cost": 2,
        },
        slot=1,
        num_options=4,
        gold=100,
    )
    assert card.shape == (CANDIDATE_FEATURES,)
    assert card[encoder.action_kind_offsets["pick_card"]] == 1.0
    param = encoder._param_offset
    assert card[param + 1] == pytest.approx(1 / 3)  # index / (n - 1)
    assert card[param + 3] == 1.0  # upgraded
    assert card[param + 4] == pytest.approx(2 / 3)  # cost / 3
    assert card[encoder.rarity_offsets["rare"] + encoder._rarity_offset] == 1.0
    assert (
        card[encoder.card_type_offsets["attack"] + encoder._card_type_offset]
        == 1.0
    )

    heal = encoder.encode_candidate(
        {"action": "rest_option", "option_id": "HEAL"}, num_options=2
    )
    assert heal[encoder.action_kind_offsets["rest_option"]] == 1.0
    assert heal[param + 2] == pytest.approx(0.3)

    shop = encoder.encode_candidate(
        {"action": "buy_card", "index": 0, "price": 50}, gold=100
    )
    assert shop[param] == pytest.approx(0.5)

    unknown = encoder.encode_candidate({"action": "mystery_action"})
    assert unknown[encoder.action_kind_offsets["other"]] == 1.0


def test_candidate_matrix_masks_and_capacity():
    encoder = MetagameObservationEncoder()
    manager = RunManager(seed=11)
    actions = manager.get_available_actions()
    candidates, mask = encoder.encode_candidates(actions, gold=99)

    assert candidates.shape == (MAX_CANDIDATES, CANDIDATE_FEATURES)
    assert int(mask.sum()) == len(actions)
    assert np.count_nonzero(candidates[len(actions) :]) == 0

    too_many = [{"action": "confirm_choice"}] * (MAX_CANDIDATES + 1)
    with pytest.raises(ValueError, match="candidate capacity"):
        encoder.encode_candidates(too_many)


def test_map_candidates_encode_room_type():
    encoder = MetagameObservationEncoder()
    manager = RunManager(seed=11)
    actions = manager.get_available_actions()
    candidates, _ = encoder.encode_candidates(actions, gold=0)

    for slot, action in enumerate(actions):
        room_type = action["point_type"]
        if room_type in encoder.candidate_room_offsets:
            assert (
                candidates[slot][
                    encoder._room_offset
                    + encoder.candidate_room_offsets[room_type]
                ]
                == 1.0
            )


# ----------------------------------------------------------------------
# Reward composition
# ----------------------------------------------------------------------


def test_v3_reward_values_and_hp_shaping():
    assert compute_metagame_run_reward(floors_completed=1) == 1.0
    assert compute_metagame_run_reward(
        floors_completed=1, room_type=None
    ) == 1.0
    from sts2_env.core.enums import RoomType

    assert compute_metagame_run_reward(
        floors_completed=1, room_type=RoomType.ELITE
    ) == 5.0
    assert compute_metagame_run_reward(
        floors_completed=1, room_type=RoomType.BOSS
    ) == 50.0
    assert compute_metagame_run_reward(
        floors_completed=1, hp_ratio_delta=-0.2
    ) == pytest.approx(-0.0)
    assert compute_metagame_run_reward(
        hp_ratio_delta=-0.2
    ) == pytest.approx(-1.0)
    assert compute_metagame_run_reward(run_won=True) == 100.0
    assert compute_metagame_run_reward(died=True) == -50.0

    with pytest.raises(ValueError, match="both won and lost"):
        compute_metagame_run_reward(run_won=True, died=True)
    with pytest.raises(ValueError, match="non-negative"):
        compute_metagame_run_reward(floors_completed=-1)


def test_reward_config_overrides_and_validation():
    config = MetagameRunRewardConfig(
        floor_value=2.0,
        elite_floor_value=7.0,
        boss_floor_value=60.0,
        hp_potential_kappa=10.0,
        run_win=120.0,
        death=-30.0,
    )
    breakdown = compute_metagame_reward_breakdown(
        floors_completed=1, hp_ratio_delta=0.5, config=config
    )
    assert breakdown.floor == 2.0
    assert breakdown.hp == pytest.approx(5.0)
    assert breakdown.total == pytest.approx(7.0)

    with pytest.raises(ValueError, match="non-negative"):
        MetagameRunRewardConfig(hp_potential_kappa=-1.0)
    with pytest.raises(ValueError, match="finite"):
        MetagameRunRewardConfig(floor_value=float("nan"))


def test_floor_completion_is_win_gated_for_combat_rooms():
    from sts2_env.core.enums import RoomType

    assert (
        count_completed_floors(
            floors_advanced=1, room_type=RoomType.MONSTER, combat_won=False
        )
        == 0
    )
    assert (
        count_completed_floors(
            floors_advanced=1, room_type=RoomType.MONSTER, combat_won=True
        )
        == 1
    )
    assert (
        count_completed_floors(
            floors_advanced=1, room_type=RoomType.ELITE, combat_won=False
        )
        == 0
    )
    assert (
        count_completed_floors(
            floors_advanced=1, room_type=RoomType.SHOP, combat_won=False
        )
        == 1
    )
    assert (
        count_completed_floors(
            floors_advanced=0, room_type=RoomType.SHOP, combat_won=False
        )
        == 0
    )


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------


def test_environment_random_rollout_and_info_contract():
    env = MetagameEnv(_combat_policy(), reward_scale=0.02)
    observation, info = env.reset(seed=123)
    assert observation["state"].shape == (env.encoder.state_size,)
    assert observation["candidates"].shape == (
        MAX_CANDIDATES,
        CANDIDATE_FEATURES,
    )
    assert info["decisions"] == 0

    rng = np.random.default_rng(0)
    episode_return = 0.0
    done = False
    steps = 0
    while not done and steps < 500:
        mask = env.action_masks()
        legal = np.flatnonzero(mask)
        assert legal.size > 0
        action = int(legal[int(rng.integers(legal.size))])
        observation, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(reward)
        episode_return += reward
        done = terminated or truncated
        steps += 1
    assert done
    assert steps <= 500
    assert "floor" in info and "boss_reached" in info
    assert info["decisions"] == steps
    assert np.isfinite(episode_return)


def test_environment_rejects_illegal_actions():
    env = MetagameEnv(_combat_policy())
    observation, _ = env.reset(seed=5)
    mask = env.action_masks()
    illegal = int(np.flatnonzero(mask == 0)[0])
    with pytest.raises(ValueError, match="not legal"):
        env.step(illegal)
    with pytest.raises(ValueError, match="out of range"):
        env.step(MAX_CANDIDATES + 1)
    env.close()


def test_random_evaluation_reports_fixed_seed_metrics():
    seeds = (41, 42)
    result = evaluate_metagame_policy(
        model=None,
        random_policy=True,
        seeds=seeds,
        combat_policy=_combat_policy(),
        max_combat_turns=200,
    )
    assert result.seeds == seeds
    assert len(result.episode_returns) == 2
    assert all(count > 0 for count in result.decision_counts)
    metrics = result.metrics()
    assert metrics["episodes"] == 2.0
    assert 0.0 <= metrics["win_rate"] <= 1.0
    assert metrics["mean_floor"] >= 0.0


# ----------------------------------------------------------------------
# PPO policy, agent, and training callback
# ----------------------------------------------------------------------


def _tiny_model(env, encoder, *, seed=3):
    return make_metagame_ppo(
        env=env,
        encoder=encoder,
        hidden_state=32,
        hidden_candidate=16,
        score_hidden=16,
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        seed=seed,
    )


def test_policy_predicts_legal_actions_and_round_trips(tmp_path):
    encoder = MetagameObservationEncoder()
    env = MetagameEnv(_combat_policy())
    model = _tiny_model(env, encoder)
    observation, _ = env.reset(seed=9)
    mask = env.action_masks()

    action, _ = model.predict(
        observation, deterministic=True, action_masks=mask
    )
    assert mask[int(np.asarray(action).item())] == 1

    path = tmp_path / "metagame_policy"
    model.save(str(path))
    save_policy_metadata(
        path,
        encoder=encoder,
        reward_config=MetagameRunRewardConfig(),
        reward_scale=0.02,
        env_config={"character_id": "Ironclad"},
        training_config={"total_steps": 8},
    )
    assert policy_metadata_path(path).is_file()

    agent = MetagamePolicyAgent.load(path)
    chosen = agent.choose_action(env.manager)
    assert chosen in env.manager.get_available_actions()
    env.close()


def test_agent_scores_bridge_options_with_shared_schema():
    encoder = MetagameObservationEncoder()
    env = MetagameEnv(_combat_policy())
    model = _tiny_model(env, encoder)
    agent = MetagamePolicyAgent(model, encoder)
    state = {
        "type": "card_reward",
        "can_skip": True,
        "cards": [
            {"index": 0, "id": "BASH", "type": "ATTACK", "cost": 2},
            {"index": 1, "id": "INFLAME", "type": "POWER", "cost": 1},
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
    observation, choices = encoder.encode_observation_bridge(state)
    assert observation["state"].shape == (encoder.state_size,)
    assert len(choices) == 3  # two cards + skip
    assert int(observation["mask"].sum()) == 3
    assert agent.choose_bridge_option(state) in (0, 1, None)
    env.close()


def test_training_callback_saves_best_checkpoint_and_metrics(tmp_path):
    encoder = MetagameObservationEncoder()
    spec = CombatPolicySpec(heuristic="block_first")
    vec_env = make_metagame_vec_env(
        spec,
        n_envs=2,
        log_dir=tmp_path / "logs",
        max_combat_turns=1,
        reward_scale=0.02,
    )
    model = make_metagame_ppo(
        env=vec_env,
        encoder=encoder,
        hidden_state=16,
        hidden_candidate=8,
        score_hidden=8,
        n_steps=8,
        batch_size=16,
        n_epochs=1,
        seed=2,
    )
    output = tmp_path / "policy"
    metrics_path = tmp_path / "policy.csv"
    callback = make_best_checkpoint_callback(
        encoder=encoder,
        combat_spec=spec,
        evaluation_seeds=(1001,),
        eval_every_steps=8,
        patience=2,
        output_path=output,
        metrics_path=metrics_path,
        reward_config=MetagameRunRewardConfig(),
        reward_scale=0.02,
        env_config={},
        training_config={"total_steps": 24},
        max_combat_turns=1,
    )
    try:
        model.learn(total_timesteps=24, callback=callback, progress_bar=False)
    finally:
        vec_env.close()

    assert callback.evaluations >= 1
    assert output.with_suffix(".zip").is_file()
    metadata_path = policy_metadata_path(output)
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["schema"]["version"] == 3
    assert metadata["schema"]["max_candidates"] == MAX_CANDIDATES
    assert metrics_path.is_file()
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"timesteps", "mean_floor", "saved_best"} <= set(rows[0])
