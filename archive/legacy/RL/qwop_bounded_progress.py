"""Dense speed/landing reward with bounded original-start episode returns.

Reward only; native physics, observations, success and failure flags are retained.
"""
from dataclasses import replace
import torch

DISTANCE_LIMIT_M = 150.
TIME_COST = .01
CLEAN_BONUS = 20.
FAILURE_COST = 5.
NORMALIZER = 170.
HORIZON = 7500


def bounded_distance(distance, initial_distance):
    return (distance-initial_distance).clamp(0., DISTANCE_LIMIT_M)


def frame_reward(previous, current, done, clean):
    bonus = torch.where(clean, CLEAN_BONUS, -FAILURE_COST)
    return (current-previous-TIME_COST+torch.where(done, bonus, 0.))/NORMALIZER


def episode_return(progress, frames, clean):
    frames = frames.to(dtype=progress.dtype)
    bonus = torch.where(clean, CLEAN_BONUS, -FAILURE_COST)
    return (progress-TIME_COST*frames+bonus)/NORMALIZER


class BoundedProgressEnv:
    observation_dim = 288
    action_dim = 16

    def __init__(self, base, config):
        self.base, self.config = base, config
        self.num_envs, self.device, self.dtype = base.num_envs, base.device, base.dtype

    def __getattr__(self, key):
        return getattr(self.base, key)

    def reset(self):
        obs = self.base.reset()
        # Native reset clears metrics; obs[0] encodes torso metres / 100.
        self.initial_distance = obs[:,0].to(torch.float64)*100.
        self.previous = torch.zeros_like(self.initial_distance)
        self.returns = torch.zeros_like(self.initial_distance)
        return obs

    def step(self, actions, *, active_mask=None):
        outcome = self.base.step(actions, active_mask=active_mask)
        done = outcome.terminated | outcome.truncated
        current = bounded_distance(torch.as_tensor(self.base._metrics[:,4].copy(),
            dtype=torch.float64, device=self.device), self.initial_distance)
        rewards = frame_reward(self.previous, current, done, outcome.episode_success)
        active = torch.ones_like(done) if active_mask is None else torch.as_tensor(
            active_mask, dtype=torch.bool, device=self.device)
        done = done & active
        rewards = torch.where(active, rewards, 0.)
        self.returns += rewards
        completed_returns = self.returns.to(torch.float32).clone()
        # All autoresets are native original-start worlds, with the same d0.
        self.previous = torch.where(done, 0., torch.where(active, current, self.previous))
        self.returns = torch.where(done, 0., self.returns)
        # Scale only the learner's immediate reward. Keep outcome metrics and
        # episode_returns in the same normalized reporting units as the control.
        return replace(outcome, rewards=(rewards*self.config.qwop_bounded_learning_scale).to(torch.float32),
                       episode_returns=completed_returns)

    def close(self):
        self.base.close()
