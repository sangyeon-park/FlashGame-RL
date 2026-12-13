"""Public extension contracts; definitions do not initialize game runtimes."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

@dataclass(frozen=True)
class GameSpec:
    """One registered game version.

    A game with several versions registers one spec per version: the first is the
    default and keeps the plain game ID; every other version has the ID
    ``<game>/<version>`` (also its ``config.game``) and shares the game's Gymnasium ID.
    """
    id: str
    gym_id: str
    observation_dim: int
    action_dim: int
    format: str
    render_fps: int = 30
    version: str | None = None

    @property
    def game(self):
        return self.id.split('/', 1)[0]

class BatchEnvironment(ABC):
    """Shared physics/task behind scalar, vector and tensor APIs.

    Default float32 observations (N,D), integer discrete actions (N,). Box
    actions use floating-point (N,*action_shape). A backend owns
    its RNG and implements same-step autoreset when requested. Every terminal
    transition retains its PRE-reset observation. close must be idempotent.
    """
    @abstractmethod
    def reset(self, *, seed=None, options=None):
        """Full reset: None continues local RNG; integer reseeds it."""

    @abstractmethod
    def step(self, actions, *, active_mask=None) -> "StepBatch":
        """Advance; reject active_mask if freezing rows is unsupported."""

    def final_observations(self, result):
        if result.final_obs is None:
            raise ValueError('Backend must provide pre-reset final_obs')
        return result.final_obs

    def bootstrap_termination(self, result):
        """Learning boundary; finite-horizon tasks may also stop at truncation.

        Physical terminated/truncated flags remain unchanged for reporting.
        Continuing tasks retain the usual time-limit value bootstrap.
        """
        return result.terminated

    @abstractmethod
    def close(self):
        """Release resources owned by this instance, safely more than once."""

class GameDefinition(ABC):
    """Game factory; config need only expose game, validate() and to_dict().

    Existing learners may require additional capabilities. Support is opt-in,
    rather than silently assuming every game is suitable for every algorithm.
    """
    spec: GameSpec
    on_policy_algorithms: tuple[str, ...] = ()

    @abstractmethod
    def resolve_config(self, config=None, *, task=None, **overrides) -> Any:
        """Resolve a game-specific config, including named task defaults."""

    @abstractmethod
    def create_batch(self, config, num_envs, device, *, seed=None, autoreset=True) -> BatchEnvironment:
        """Create the only batched implementation; load dependencies here."""

    def dimensions(self, config):
        return self.spec.observation_dim, self.spec.action_dim

    def spaces(self, config):
        """Override for another action/observation space; learners must support it."""
        import numpy as np
        from gymnasium import spaces
        dim, actions = self.dimensions(config)
        return spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32), spaces.Discrete(actions)

    def evaluate(self, model, config, *, random_policy=False, seed=10001):
        from training.extensions import evaluate_game
        return evaluate_game(model, config, random_policy=random_policy, seed=seed)


@dataclass
class StepBatch:
    obs: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    final_obs: torch.Tensor | None
    episode_frames: torch.Tensor
    episode_safe_frames: torch.Tensor
    episode_q: torch.Tensor
    velocity: torch.Tensor
    episode_distance: torch.Tensor
    episode_returns: torch.Tensor
    episode_success: torch.Tensor | None = None
    episode_score: torch.Tensor | None = None
    transition_frames: torch.Tensor | None = None
    first_100m_frame: torch.Tensor | None = None

    @classmethod
    def from_transition(cls, *, obs, rewards, terminated, truncated, final_obs,
                        episode_frames, episode_returns, episode_success=None,
                        episode_score=None, transition_frames=None):
        """Minimal new-game construction, with neutral optional legacy metrics.

        frames/returns/final_obs must be snapshots from BEFORE same-step reset.
        This helper does not advance physics, infer termination or reset rows.
        """
        import torch
        zeros = torch.zeros_like(rewards)
        return cls(obs=obs, rewards=rewards, terminated=terminated, truncated=truncated,
                   final_obs=final_obs, episode_frames=episode_frames,
                   episode_safe_frames=episode_frames.clone(), episode_q=zeros,
                   velocity=zeros.clone(), episode_distance=zeros.clone(),
                   episode_returns=episode_returns, episode_success=episode_success,
                   episode_score=episode_score, transition_frames=transition_frames)

