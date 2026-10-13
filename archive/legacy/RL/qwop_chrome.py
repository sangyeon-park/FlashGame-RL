"""Render-free batched QWOP in the same installed Chrome runtime as the game.

MiniRacer's transcendental functions differ by ULPs from Chrome's on Windows.
Use Chrome's unmodified Math and original Box2D, with one binary batch transfer.
The owner thread also permits evaluation while another Playwright loop is active.
"""
import atexit
import base64
import hashlib
import json
import zlib

import numpy as np
import torch

from .env import StepBatch
from .qwop_source import ROOT, SOURCE_SHA, ASSET_SHA
from .qwop_chrome_runtime import ChromeRuntime, PACKER


class VectorChromeQWOPEnv:
    observation_dim = 288
    action_dim = 16

    def __init__(self, num_envs, config, device):
        config.validate()
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError('num_envs must be a positive integer')
        self.num_envs, self.config = num_envs, config
        self.device, self.dtype = torch.device(device), torch.float64
        self.ctx = None
        self.worker_count = min(getattr(config, 'qwop_workers', 1), num_envs)
        source = (ROOT/'assets/qwop/QWOP.min.js').read_bytes()
        asset = (ROOT/'assets/qwop/assetbundle.parcel').read_bytes()
        if hashlib.sha256(source).hexdigest() != SOURCE_SHA or hashlib.sha256(asset).hexdigest() != ASSET_SHA:
            raise RuntimeError('QWOP source/assets changed; inspect before using this backend')
        script = source.decode('utf8')
        if script.count('u.main()') != 1:
            raise RuntimeError('Unexpected QWOP bootstrap')
        self.ctx = ChromeRuntime()
        try:
            bootstrap = script.replace('u.main()', 'globalThis.registry=i,globalThis.rendering=o')+';void 0;'
            asset_code = 'globalThis.qwopAssetText='+json.dumps(zlib.decompress(asset).decode('utf8'))+';'
            adapter = (ROOT/'qwop_reward.js').read_text(encoding='utf8')+'\n'+(ROOT/'qwop_fast.js').read_text(encoding='utf8')+'\nvoid 0;'
            if self.worker_count == 1:
                self.ctx.eval(bootstrap)
                self.ctx.eval(asset_code)
                self.ctx.eval(adapter)
                self.ctx.eval(f'qwopInit({num_envs},{json.dumps(config.max_episode_steps)},{json.dumps(config.death_reward)},{json.dumps(config.qwop_reward_options)})')
                self.ctx.eval(PACKER)
                initial = self.ctx.eval('qwopPack(false)')
            else:
                # Native host check expects window.location.host. Blob workers
                # have an empty location.host; use their real localhost origin.
                worker_code = 'globalThis.window={location:{host:new URL(location.origin).host}};\n' + bootstrap + '\n' + asset_code + '\n' + adapter + '\n' + (ROOT/'qwop_worker.js').read_text(encoding='utf8')
                self.ctx.eval(PACKER + (ROOT/'qwop_worker_pool.js').read_text(encoding='utf8')+'\nvoid 0;')
                initial = self.ctx.eval(f'qwopPoolInit({json.dumps(worker_code)},{num_envs},{self.worker_count},'
                    f'{json.dumps(config.max_episode_steps)},{json.dumps(config.death_reward)},{json.dumps(config.qwop_reward_options)})')
            self.engine_version = 'Chrome '+self.ctx.version
            self._read(initial)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _read(self, packed):
        include_final = packed[0] == '1'
        data = base64.b64decode(packed[1:])
        obs_bytes = self.num_envs*288*4
        metrics_bytes = self.num_envs*9*8
        expected = obs_bytes+metrics_bytes+(obs_bytes if include_final else 0)
        if len(data) != expected:
            raise RuntimeError('Invalid QWOP binary batch size')
        self._obs = np.frombuffer(data, dtype='<f4', count=self.num_envs*288).reshape(self.num_envs,288).copy()
        self._metrics = np.frombuffer(data, dtype='<f8', count=self.num_envs*9,
                                      offset=obs_bytes).reshape(self.num_envs,9).copy()
        self._final = (np.frombuffer(data, dtype='<f4', count=self.num_envs*288,
                                    offset=obs_bytes+metrics_bytes).reshape(self.num_envs,288).copy()
                       if include_final else None)

    def _require_open(self):
        if self.ctx is None:
            raise RuntimeError('QWOP environment is closed')

    def reset(self):
        self._require_open()
        self._read(self.ctx.eval('qwopPoolReset()' if self.worker_count > 1 else 'qwopReset();qwopPack(false)'))
        return torch.from_numpy(self._obs.copy()).to(self.device)

    def step(self, actions, *, active_mask=None):
        self._require_open()
        actions = torch.as_tensor(actions)
        if actions.shape != (self.num_envs,) or not torch.all((actions >= 0) & (actions < 16) & (actions == actions.long())):
            raise ValueError('QWOP actions must be a batch of integer masks in [0,15]')
        values = actions.detach().cpu().long().tolist()
        mask = None
        if active_mask is not None:
            mask = torch.as_tensor(active_mask,dtype=torch.bool)
            if mask.shape != (self.num_envs,):
                raise ValueError('QWOP active mask must match the environment batch')
            mask = mask.cpu().tolist()
        self._step_values(values,mask)
        return self._step_batch()

    def _step_values(self, values, active_mask=None):
        """Advance raw engine arrays before the common tensor batch conversion."""
        expression = (f'qwopPoolStep({json.dumps(values)},{json.dumps(active_mask)})' if self.worker_count > 1 else
            f'actions.set({json.dumps(values)});qwopStep({json.dumps(active_mask)});'
            'qwopPack(games.some((g,i)=>!!metrics[i*9+1]||!!metrics[i*9+2]))')
        self._read(self.ctx.eval(expression))

    def _step_batch(self):
        data = self._metrics
        def tensor(index, dtype=torch.float32):
            return torch.as_tensor(data[:,index].copy(), dtype=dtype, device=self.device)
        frames = tensor(3, torch.long)
        return StepBatch(obs=torch.from_numpy(self._obs.copy()).to(self.device),
            rewards=tensor(0), terminated=tensor(1,torch.bool), truncated=tensor(2,torch.bool),
            final_obs=torch.from_numpy(self._final.copy()).to(self.device) if np.any(data[:,2]) else None,
            episode_frames=frames, episode_safe_frames=frames, episode_q=tensor(4),
            velocity=tensor(5), episode_distance=tensor(4), episode_returns=tensor(6),
            episode_success=tensor(7,torch.bool), episode_score=tensor(8))

    def close(self):
        ctx = self.ctx
        if ctx is None:
            return
        self.ctx = None
        ctx.close()
        atexit.unregister(self.close)
