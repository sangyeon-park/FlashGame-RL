"""Two learner streams per world, both driven by the current PPO policy."""
from dataclasses import replace

import numpy as np
import torch

from envs.interfaces import BatchEnvironment, StepBatch
from envs.pikachu_volleyball.env import PikachuBatch
from envs.pikachu_volleyball.reward import rewards
from envs.pikachu_volleyball.state import observations, actions_to_world


class PikachuSelfPlayBatch(BatchEnvironment):
    """Rows [world0-left, world0-right, world1-left, world1-right, ...].

    num_envs counts learner streams. Their time axes remain separate in PPO's
    (steps, streams) buffers until GAE has been computed and batches flattened.
    """

    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        if config.opponent != 'current_selfplay':
            raise ValueError('Expected current_selfplay opponent mode')
        if num_envs < 2 or num_envs % 2:
            raise ValueError('current_selfplay requires an even number of learner streams (two per world)')
        self.config, self.num_envs = config, num_envs
        self.device = torch.device(device)
        self.sides = np.tile([0,1],num_envs//2)
        # Reuse physical resets; this backend supplies BOTH actions directly.
        self.worlds = PikachuBatch(replace(config,opponent='random'),num_envs//2,
                                  device,seed=seed,autoreset=autoreset)
        self.iteration = 0

    def update_training_policy(self, model, iteration=0):
        self.iteration = iteration

    def training_metadata(self):
        return dict(mode='current_selfplay',physical_worlds=self.num_envs//2,
                    learner_streams=self.num_envs,learners_per_world=2,
                    policy_source='current rollout policy for both players',
                    iteration=self.iteration,timeout_rewards=[-1.,-1.],
                    random_ball_x=self.config.random_ball_x,
                    ball_start_x_range=[20,432] if self.config.random_ball_x else None)

    def _observations(self):
        raw = self.worlds.raw_observations.reshape(self.num_envs,35)
        return observations(raw,self.sides)

    def reset(self, *, seed=None, options=None):
        self.worlds.reset(seed=seed,options=options)
        return torch.from_numpy(self._observations()).to(self.device)

    def step(self, actions, *, active_mask=None):
        if self.worlds.closed: raise RuntimeError('Environment is closed')
        if active_mask is not None: raise ValueError('Pikachu does not support active_mask')
        if self.worlds.ended.any(): raise RuntimeError('Reset before stepping an ended environment')
        tensor = torch.as_tensor(actions)
        if tensor.shape != (self.num_envs,) or tensor.dtype not in (
                torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8):
            raise ValueError('Expected one integer action per learner stream')
        values = tensor.detach().cpu().numpy()
        if np.any(values < 0) or np.any(values >= 18): raise ValueError('Actions are 0..17')
        joint = actions_to_world(values,self.sides).reshape(-1,2)
        response = self.worlds.runtime.call(op='step',actions=joint.tolist())
        self.worlds.raw_observations = np.asarray(response['observations'],dtype=np.float32)
        events = [event for event in response['events'] for _ in range(2)]
        reward,done,won,timeout = rewards(events,self.sides)
        world_done = done[::2]
        self.worlds.ended = world_done.copy()
        frames = np.array([e['frames'] for e in events],dtype=np.int64)
        final = self._observations()
        def t(value): return torch.from_numpy(value.copy()).to(self.device)
        result = StepBatch.from_transition(obs=t(final),rewards=t(reward),
            terminated=t(done),truncated=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device),
            final_obs=t(final),episode_frames=t(frames),episode_returns=t(reward),
            episode_success=t(won),episode_score=t(won.astype(np.float32)),
            transition_frames=torch.ones(self.num_envs,dtype=torch.long,device=self.device))
        result.task_timeouts = t(timeout)
        if self.worlds.autoreset and world_done.any():
            self.worlds._reset_rows(np.flatnonzero(world_done))
            result.obs = t(self._observations())
        return result

    def close(self):
        self.worlds.close()
