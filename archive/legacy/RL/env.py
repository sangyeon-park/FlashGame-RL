"""Rendering-free vector environment using the original per-frame rules."""

from dataclasses import dataclass

import torch

from .config import EnvConfig
from .physics import transition


def observations(state, divisor=100.):
    """Scale raw v/q without clipping; old checkpoints retain their divisor."""
    b, v, q = state.unbind(dim=-1)
    return torch.stack(((b+180.)/360., v/divisor, q/divisor), dim=-1).float()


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


class VectorStorkEnv:
    def __init__(self, num_envs, config: EnvConfig, device):
        config.validate()
        self.num_envs = num_envs
        self.config = config
        self.device = torch.device(device)
        self.dtype = getattr(torch, config.physics_dtype)
        self.initial_state = torch.tensor([0., 1., 1.],
            dtype=self.dtype, device=self.device)
        self.state = self.initial_state.repeat(num_envs, 1)
        self.frames = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.safe_frames = torch.zeros_like(self.frames)
        self.returns = torch.zeros(num_envs, dtype=self.dtype, device=self.device)
        self.distance_pixels = torch.zeros_like(self.returns)
        self.speed = torch.zeros_like(self.returns)

    def reset(self):
        self.state.copy_(self.initial_state.expand_as(self.state))
        for value in (self.frames, self.safe_frames, self.returns,
                      self.distance_pixels, self.speed):
            value.zero_()
        return observations(self.state, self.config.observation_divisor)

    def step(self, actions):
        # Score uses the PREVIOUS xs, just as the SWF does.
        self.distance_pixels = self.distance_pixels + self.speed
        self.speed = self.state[:, 2] * 3.
        following, terminated = transition(self.state, actions)
        frames = self.frames + 1
        next_safe = (following[:, 0] >= -110.) & (following[:, 0] <= 80.)
        safe_frames = self.safe_frames + ((~terminated) & next_safe).long()
        limit = self.config.max_episode_steps
        truncated = torch.zeros_like(terminated) if limit is None else (
            (frames >= limit) & ~terminated)
        done = terminated | truncated
        reward = torch.where(terminated, self.config.death_reward,
                             self.config.alive_reward).float()
        returns = self.returns + reward.to(self.dtype)
        final_obs = (observations(following, self.config.observation_divisor)
                     if limit is not None else None)
        result = StepBatch(obs=None, rewards=reward, terminated=terminated,
            truncated=truncated, final_obs=final_obs, episode_frames=frames,
            episode_safe_frames=safe_frames, episode_q=following[:, 2],
            velocity=following[:, 1],
            episode_distance=torch.floor(self.distance_pixels*3./550.),
            episode_returns=returns)
        result.episode_score = result.episode_distance
        # Autoreset individual finished environments; transition outputs remain
        # available above so return targets never use reset observations at truncation.
        self.state = torch.where(done[:, None], self.initial_state, following)
        self.frames = torch.where(done, torch.zeros_like(frames), frames)
        self.safe_frames = torch.where(done, torch.zeros_like(safe_frames), safe_frames)
        self.returns = torch.where(done, torch.zeros_like(returns), returns)
        self.distance_pixels = torch.where(done, torch.zeros_like(self.distance_pixels),
                                           self.distance_pixels)
        self.speed = torch.where(done, torch.zeros_like(self.speed), self.speed)
        result.obs = observations(self.state, self.config.observation_divisor)
        return result
