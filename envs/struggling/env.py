"""Gogunbuntu RL observation, reward, episode and reset rules."""
import numpy as np
import torch
from envs.interfaces import StepBatch
from games.struggling.simulator.engine import StrugglingSimulator, LIMITS, QUEUE_SIZE, OBSERVATION_DIM, ACTION_DIM, DATA, MAPS, EASY, ENDING, MODE_NAMES

from envs.struggling import state as state_definition
from envs.struggling import reward as reward_definition

class VectorStrugglingEnv(StrugglingSimulator):
    observation_dim = state_definition.observation_dim()
    action_dim = ACTION_DIM
    def __init__(self, num_envs, config, device="cpu", seed=None, fixed_pattern=None):
        config.validate()
        self.config=config
        super().__init__(num_envs, config.physics_dtype, device, seed, fixed_pattern)

    @property
    def state(self):
        # Compatibility with existing training velocity/progress accounting.
        return torch.as_tensor(np.stack((self.y, self.dy, self.level + 1), axis=1), device=self.device)

    def reset(self):
        self._reset(np.ones(self.num_envs, dtype=bool))
        return self.observations()

    def observations(self):
        return state_definition.encode(self)

    def step(self, actions, *, autoreset=True):
        dead, success = self.advance(actions)
        frames = self.frames.copy()
        reward = reward_definition.frame_reward(dead, success, self.config, state=self, actions=actions)
        returns = self.returns + reward
        limit = self.config.max_episode_steps
        truncated = (np.zeros(self.num_envs, dtype=bool) if limit is None else
                     (frames >= limit) & ~dead & ~success)
        terminated = dead | success
        done = terminated | truncated
        self.frames[:], self.returns[:] = frames, returns
        final_obs = self.observations() if limit is not None or done.any() else None
        def tensor(value):
            return torch.as_tensor(value.copy(), device=self.device)
        result = StepBatch(obs=None, rewards=tensor(reward), terminated=tensor(terminated),
            truncated=tensor(truncated), final_obs=final_obs, episode_frames=tensor(frames),
            episode_safe_frames=tensor(frames-dead.astype(int)), episode_q=tensor(self.level+1.),
            velocity=tensor(self.dy), episode_distance=tensor(self.blocks),
            episode_returns=tensor(returns), episode_success=tensor(success),
            episode_score=tensor(self.coin_score.scores))
        self.last_dead[:], self.last_success[:] = dead, success
        if autoreset:
            self._reset(done)
        result.obs = self.observations()
        return result



