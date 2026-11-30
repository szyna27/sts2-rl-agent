"""PPO policy and agent for stacked metagame decisions (schema v3).

The policy scores each legal candidate action from a shared run-state trunk
and per-candidate features (a pointer-style scorer over a fixed candidate
matrix).  The value head consumes the same shared trunk.  This is a standard
on-policy actor-critic: no replay buffer, no target network.

Checkpoints are SB3 ``MaskablePPO`` archives with a JSON sidecar holding the
observation schema and training metadata (same convention as the combat
models).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.policies import BaseFeaturesExtractor

from sts2_env.metagame_observation import (
    MetagameObservationEncoder,
    METAGAME_OBSERVATION_VERSION,
)
from sts2_env.metagame_reward import MetagameRunRewardConfig
from sts2_env.run.run_manager import RunManager

logger = logging.getLogger(__name__)

POLICY_METADATA_SUFFIX = ".json"


class MetagameFeaturesExtractor(BaseFeaturesExtractor):
    """Flatten the dict observation into ``[state, candidate slots]``."""

    def __init__(
        self,
        observation_space,
        *,
        state_dim: int,
        candidate_dim: int,
        max_candidates: int,
    ) -> None:
        features_dim = state_dim + max_candidates * candidate_dim
        super().__init__(observation_space, features_dim)
        self.state_dim = state_dim
        self.candidate_dim = candidate_dim
        self.max_candidates = max_candidates

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        state = observations["state"].float()
        candidates = observations["candidates"].float().flatten(start_dim=1)
        return torch.cat([state, candidates], dim=1)


class MetagameMlpExtractor(nn.Module):
    """Shared state trunk plus a per-candidate encoder."""

    def __init__(
        self,
        *,
        state_dim: int,
        candidate_dim: int,
        max_candidates: int,
        hidden_state: int,
        hidden_candidate: int,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.candidate_dim = candidate_dim
        self.max_candidates = max_candidates
        self.hidden_state = hidden_state
        self.hidden_candidate = hidden_candidate
        self.latent_dim_vf = hidden_state
        self.latent_dim_pi = hidden_state + max_candidates * hidden_candidate
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_state),
            nn.LayerNorm(hidden_state),
            nn.ReLU(),
            nn.Linear(hidden_state, hidden_state),
            nn.LayerNorm(hidden_state),
            nn.ReLU(),
        )
        self.candidate_net = nn.Sequential(
            nn.Linear(candidate_dim, hidden_candidate),
            nn.LayerNorm(hidden_candidate),
            nn.ReLU(),
            nn.Linear(hidden_candidate, hidden_candidate),
            nn.LayerNorm(hidden_candidate),
            nn.ReLU(),
        )

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = features.shape[0]
        state = features[:, : self.state_dim]
        candidates = features[:, self.state_dim :].reshape(
            batch_size, self.max_candidates, self.candidate_dim
        )
        hidden_state = self.state_net(state)
        hidden_candidates = self.candidate_net(candidates)
        latent_pi = torch.cat(
            [hidden_state, hidden_candidates.flatten(start_dim=1)], dim=1
        )
        return latent_pi, hidden_state

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward(features)[0]

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward(features)[1]


class CandidateScoreHead(nn.Module):
    """Score every candidate slot from the shared state and its own features."""

    def __init__(
        self,
        *,
        hidden_state: int,
        hidden_candidate: int,
        max_candidates: int,
        score_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.hidden_state = hidden_state
        self.hidden_candidate = hidden_candidate
        self.max_candidates = max_candidates
        self.net = nn.Sequential(
            nn.Linear(hidden_state + hidden_candidate, score_hidden),
            nn.ReLU(),
            nn.Linear(score_hidden, 1),
        )

    def forward(self, latent_pi: torch.Tensor) -> torch.Tensor:
        batch_size = latent_pi.shape[0]
        hidden_state = latent_pi[:, : self.hidden_state]
        hidden_candidates = latent_pi[:, self.hidden_state :].reshape(
            batch_size, self.max_candidates, self.hidden_candidate
        )
        expanded_state = hidden_state.unsqueeze(1).expand(
            -1, self.max_candidates, -1
        )
        return self.net(
            torch.cat([expanded_state, hidden_candidates], dim=-1)
        ).squeeze(-1)


class MetagameActorCriticPolicy(MaskableActorCriticPolicy):
    """Maskable actor-critic whose action logits come from candidate scoring."""

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        *,
        state_dim: int,
        candidate_dim: int,
        max_candidates: int,
        hidden_state: int = 512,
        hidden_candidate: int = 256,
        score_hidden: int = 256,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("features_extractor_class") is not None:
            raise ValueError(
                "MetagameActorCriticPolicy fixes its own features extractor"
            )
        self.state_dim = int(state_dim)
        self.candidate_dim = int(candidate_dim)
        self.max_candidates = int(max_candidates)
        self.hidden_state = int(hidden_state)
        self.hidden_candidate = int(hidden_candidate)
        self.score_hidden = int(score_hidden)
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            features_extractor_class=MetagameFeaturesExtractor,
            features_extractor_kwargs={
                "state_dim": self.state_dim,
                "candidate_dim": self.candidate_dim,
                "max_candidates": self.max_candidates,
            },
            **kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        if not self.share_features_extractor:
            raise NotImplementedError(
                "MetagameActorCriticPolicy requires a shared features extractor"
            )
        self.mlp_extractor = MetagameMlpExtractor(
            state_dim=self.state_dim,
            candidate_dim=self.candidate_dim,
            max_candidates=self.max_candidates,
            hidden_state=self.hidden_state,
            hidden_candidate=self.hidden_candidate,
        )

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = CandidateScoreHead(
            hidden_state=self.hidden_state,
            hidden_candidate=self.hidden_candidate,
            max_candidates=self.max_candidates,
            score_hidden=self.score_hidden,
        )
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            for module, gain in (
                (self.mlp_extractor, np.sqrt(2)),
                (self.action_net, 0.01),
                (self.value_net, 1.0),
            ):
                module.apply(partial(self.init_weights, gain=gain))
        self.optimizer = self.optimizer_class(  # type: ignore[call-arg]
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )


# ----------------------------------------------------------------------
# Model factory, agent, and metadata
# ----------------------------------------------------------------------


def make_metagame_ppo(
    *,
    env,
    encoder: MetagameObservationEncoder,
    hidden_state: int = 512,
    hidden_candidate: int = 256,
    score_hidden: int = 256,
    learning_rate: float = 3e-4,
    n_steps: int = 128,
    batch_size: int = 256,
    n_epochs: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    target_kl: float | None = None,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    seed: int = 0,
    device: str = "cpu",
    tensorboard_log: str | None = None,
    verbose: int = 0,
):
    """Build a MaskablePPO model with the candidate-scoring policy."""
    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "RL training requires the optional dependencies; install them with "
            "`uv sync --extra rl`."
        ) from exc

    policy_kwargs = {
        "state_dim": encoder.state_size,
        "candidate_dim": encoder.candidate_size,
        "max_candidates": encoder.max_candidates,
        "hidden_state": hidden_state,
        "hidden_candidate": hidden_candidate,
        "score_hidden": score_hidden,
    }
    return MaskablePPO(
        MetagameActorCriticPolicy,
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        target_kl=target_kl,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        seed=seed,
        device=device,
        verbose=verbose,
    )


class MetagamePolicyAgent:
    """Greedy selection agent backed by a trained MaskablePPO policy."""

    def __init__(
        self,
        model: Any,
        encoder: MetagameObservationEncoder | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.encoder = encoder or MetagameObservationEncoder()
        self.metadata = dict(metadata or {})

    @classmethod
    def load(cls, path: str | Path) -> "MetagamePolicyAgent":
        try:
            from sb3_contrib import MaskablePPO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Loading a metagame policy requires the optional RL "
                "dependencies; install them with `uv sync --extra rl`."
            ) from exc
        metadata = load_policy_metadata(path)
        encoder = MetagameObservationEncoder()
        if metadata.get("schema") != encoder.schema():
            raise ValueError(
                "Metagame policy checkpoint feature schema does not match "
                "this game version"
            )
        model = MaskablePPO.load(path, device="cpu")
        return cls(model, encoder, metadata=metadata)

    def predict_index(
        self, observation: Mapping[str, np.ndarray], mask: np.ndarray
    ) -> int:
        action, _ = self.model.predict(
            dict(observation),
            deterministic=True,
            action_masks=mask.astype(np.int8),
        )
        return int(np.asarray(action).item())

    def choose_action(
        self, manager: RunManager
    ) -> dict[str, Any]:
        observation, actions = self.encoder.encode_observation_manager(manager)
        index = self.predict_index(observation, observation["mask"])
        return actions[index]

    def choose_bridge_option(self, state: Mapping[str, Any]) -> int | None:
        observation, choices = self.encoder.encode_observation_bridge(state)
        index = self.predict_index(observation, observation["mask"])
        return choices[index].output_index


def policy_metadata_path(path: str | Path) -> Path:
    return Path(path).with_suffix(POLICY_METADATA_SUFFIX)


def save_policy_metadata(
    path: str | Path,
    *,
    encoder: MetagameObservationEncoder,
    reward_config: MetagameRunRewardConfig,
    reward_scale: float,
    env_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    evaluation: Mapping[str, Any] | None = None,
    complete: bool = True,
) -> Path:
    """Write the JSON sidecar stored next to a metagame PPO archive."""
    metadata_path = policy_metadata_path(path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "observation_version": METAGAME_OBSERVATION_VERSION,
        "schema": encoder.schema(),
        "reward": asdict(reward_config),
        "reward_scale": reward_scale,
        "env": dict(env_config),
        "training": dict(training_config),
        "complete": complete,
    }
    if evaluation is not None:
        metadata["evaluation"] = dict(evaluation)
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata_path


def load_policy_metadata(path: str | Path) -> dict[str, Any]:
    metadata_path = policy_metadata_path(path)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metagame policy metadata not found: {metadata_path}"
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))
