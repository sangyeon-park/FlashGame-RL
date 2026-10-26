"""Single learner per world, side-balanced shared policy and frozen opponents."""
import numpy as np
import torch

from envs.interfaces import BatchEnvironment, StepBatch
from envs.pikachu_volleyball.opponents import OpponentPool
from envs.pikachu_volleyball.reward import rewards
from envs.pikachu_volleyball.state import observations, actions_to_world
from games.pikachu_volleyball.runtime import NodeSimulator


class PikachuBatch(BatchEnvironment):
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.autoreset, self.closed = autoreset, False
        self.rng = np.random.default_rng(seed)
        self.pool = OpponentPool(config)
        self.opponents = [None]*num_envs
        self.sides = np.zeros(num_envs, dtype=np.int64)
        self.rallies = np.zeros(num_envs, dtype=np.int64)
        self.ended = np.ones(num_envs, dtype=bool)
        self.raw_observations = None
        self.runtime = NodeSimulator(num_envs, config.max_rally_frames)

    def update_training_policy(self, model, iteration=0):
        self.pool.update(model, iteration)

    def training_metadata(self):
        return self.pool.metadata()

    def _reset_rows(self, indices):
        serves = []
        for i in indices:
            count = int(self.rallies[i])
            self.sides[i] = ((count+i) % 2 if self.config.learner_side == 'alternate'
                             else int(self.config.learner_side == 'right'))
            serve = self.config.serve
            serves.append(int(self.rng.integers(2)) if serve == 'random' else
                          (count//2+i//2) % 2 if serve == 'alternate' else int(serve == 'right'))
            self.opponents[i] = self.pool.choose(self.rng)
            self.rallies[i] += 1
        raw = self.runtime.call(op='reset', indices=list(map(int,indices)),
            seeds=self.rng.integers(1,2**32,size=len(indices),dtype=np.uint64).tolist(),
            serves=list(map(int,serves)), jitter=self.config.initial_jitter,
            random_ball_x=self.config.random_ball_x)
        # All rows are initialized at the first reset, and kept alive thereafter.
        self.raw_observations = np.asarray(raw, dtype=np.float32)
        self.ended[indices] = False

    def _observations(self, opponent=False):
        sides = 1-self.sides if opponent else self.sides
        raw = self.raw_observations[np.arange(self.num_envs),sides]
        return observations(raw, sides)

    def reset(self, *, seed=None, options=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if options: raise ValueError('Custom start states are not supported')
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.rallies.fill(0)
        self._reset_rows(np.arange(self.num_envs))
        return torch.from_numpy(self._observations()).to(self.device)

    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Environment is closed')
        if active_mask is not None: raise ValueError('Pikachu does not support active_mask')
        if self.ended.any(): raise RuntimeError('Reset before stepping an ended environment')
        tensor = torch.as_tensor(actions)
        if tensor.shape != (self.num_envs,) or tensor.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8):
            raise ValueError('Expected one integer action per world')
        values = tensor.detach().cpu().numpy()
        if np.any(values < 0) or np.any(values >= 18): raise ValueError('Actions are 0..17')
        other_actions = self.pool.actions(self.opponents,self._observations(opponent=True),self.rng)
        joint = np.empty((self.num_envs,2),dtype=np.int64)
        joint[np.arange(self.num_envs),self.sides] = actions_to_world(values,self.sides)
        joint[np.arange(self.num_envs),1-self.sides] = actions_to_world(other_actions,1-self.sides)
        response = self.runtime.call(op='step', actions=joint.tolist())
        self.raw_observations = np.asarray(response['observations'],dtype=np.float32)
        reward, done, won, timeout = rewards(response['events'],self.sides)
        self.ended = done.copy()
        frames = np.array([e['frames'] for e in response['events']],dtype=np.int64)
        final = self._observations()
        def t(value): return torch.from_numpy(value.copy()).to(self.device)
        result = StepBatch.from_transition(obs=t(final), rewards=t(reward),
            terminated=t(done), truncated=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device),
            final_obs=t(final), episode_frames=t(frames), episode_returns=t(reward),
            episode_success=t(won), episode_score=t(won.astype(np.float32)),
            transition_frames=torch.ones(self.num_envs,dtype=torch.long,device=self.device))
        result.task_timeouts = t(timeout)
        if self.autoreset and done.any():
            self._reset_rows(np.flatnonzero(done))
            result.obs = t(self._observations())
        return result

    def close(self):
        if self.closed: return
        self.closed = True
        self.runtime.close()
