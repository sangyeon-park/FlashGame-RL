"""Original float64 Box2D JIT-compiled by embedded V8, with shared arrays."""
import atexit
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from .env import StepBatch

from .qwop_source import ROOT, SOURCE_SHA, ASSET_SHA


class VectorEmbeddedQWOPEnv:
    observation_dim = 288
    action_dim = 16

    def __init__(self, num_envs, config, device):
        config.validate()
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError('num_envs must be a positive integer')
        try:
            from py_mini_racer import MiniRacer
        except ImportError as error:
            raise RuntimeError('Embedded QWOP requires: python -m pip install mini-racer==0.14.1') from error
        self.num_envs, self.config = num_envs, config
        self.device, self.dtype = torch.device(device), torch.float64
        self.ctx = None
        source = (ROOT/'assets/qwop/QWOP.min.js').read_bytes()
        asset = (ROOT/'assets/qwop/assetbundle.parcel').read_bytes()
        if hashlib.sha256(source).hexdigest() != SOURCE_SHA or hashlib.sha256(asset).hexdigest() != ASSET_SHA:
            raise RuntimeError('QWOP source/assets changed; inspect before using this backend')
        script = source.decode('utf8')
        if script.count('u.main()') != 1:
            raise RuntimeError('Unexpected QWOP bootstrap')
        self.ctx = MiniRacer()
        try:
            self.ctx.eval('var window={location:{host:"localhost"},performance:{now:()=>0}};')
            self.ctx.eval(script.replace('u.main()', 'globalThis.registry=i,globalThis.rendering=o'))
            self.ctx.eval('globalThis.qwopAssetText='+json.dumps(zlib.decompress(asset).decode('utf8')))
            self.ctx.eval((ROOT/'qwop_reward.js').read_text(encoding='utf8')+'\n'+(ROOT/'qwop_fast.js').read_text(encoding='utf8'))
            self.ctx.eval(f'qwopInit({num_envs},{json.dumps(config.max_episode_steps)},{json.dumps(config.death_reward)},{json.dumps(config.qwop_reward_options)})')
            self._buffers = [self.ctx.eval(name) for name in
                             ['qwopActions','qwopObs','qwopFinalObs','qwopMetrics']]
            self._actions = np.frombuffer(self._buffers[0], dtype=np.uint8)
            self._obs = np.frombuffer(self._buffers[1], dtype=np.float32).reshape(num_envs,288)
            self._final = np.frombuffer(self._buffers[2], dtype=np.float32).reshape(num_envs,288)
            self._metrics = np.frombuffer(self._buffers[3], dtype=np.float64).reshape(num_envs,9)
            self.engine_version = self.ctx.v8_version
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _require_open(self):
        if self.ctx is None:
            raise RuntimeError('QWOP environment is closed')

    def reset(self):
        self._require_open()
        self.ctx.eval('qwopReset()')
        # Return independent storage: the engine overwrites its shared buffers.
        return torch.from_numpy(self._obs.copy()).to(self.device)

    def step(self, actions):
        self._require_open()
        actions = torch.as_tensor(actions)
        if actions.shape != (self.num_envs,) or not torch.all((actions >= 0) & (actions < 16) & (actions == actions.long())):
            raise ValueError('QWOP actions must be a batch of integer masks in [0,15]')
        self._actions[:] = actions.detach().cpu().numpy()
        any_truncated = self.ctx.eval('qwopStep()')
        data = self._metrics.copy()
        def tensor(index, dtype=torch.float32):
            return torch.as_tensor(data[:,index].copy(), dtype=dtype, device=self.device)
        frames = tensor(3, torch.long)
        return StepBatch(obs=torch.from_numpy(self._obs.copy()).to(self.device),
            rewards=tensor(0), terminated=tensor(1,torch.bool), truncated=tensor(2,torch.bool),
            final_obs=torch.from_numpy(self._final.copy()).to(self.device) if any_truncated else None,
            episode_frames=frames, episode_safe_frames=frames, episode_q=tensor(4),
            velocity=tensor(5), episode_distance=tensor(4), episode_returns=tensor(6),
            episode_success=tensor(7,torch.bool), episode_score=tensor(8))

    def close(self):
        ctx = getattr(self, 'ctx', None)
        if ctx is None:
            return
        self.ctx = None
        # Drop all Python views before destroying their V8-owned backing stores.
        for name in ['_actions','_obs','_final','_metrics','_buffers']:
            if hasattr(self,name):
                delattr(self,name)
        ctx.close()
        atexit.unregister(self.close)
