"""Launch independent Chrome physics processes; exchange batches in shared memory.

Each Python child owns one Chrome runtime and sequential Box2D shard. Only small
commands/acknowledgments go over pipes. The parent synchronizes all shards before
returning a batch, so training order and original physics remain unchanged.
"""
import atexit
import json
from multiprocessing import shared_memory
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

from .qwop_chrome import VectorChromeQWOPEnv
from .qwop_source import ROOT


def _arrays(buffer, count):
    obs_bytes = count * 288 * 4
    metric_bytes = count * 9 * 8
    obs = np.ndarray((count, 288), dtype='<f4', buffer=buffer)
    metrics = np.ndarray((count, 9), dtype='<f8', buffer=buffer, offset=obs_bytes)
    final = np.ndarray((count, 288), dtype='<f4', buffer=buffer,
                       offset=obs_bytes + metric_bytes)
    actions = np.ndarray((count,), dtype='<i8', buffer=buffer,
                         offset=2 * obs_bytes + metric_bytes)
    active = np.ndarray((count,),dtype='u1',buffer=buffer,
                        offset=2*obs_bytes+metric_bytes+count*8)
    return obs, metrics, final, actions, active


def _read_replies(process, responses):
    for line in process.stdout:
        try:
            responses.put(json.loads(line))
        except ValueError:
            responses.put(dict(ok=False,error=f'Invalid physics process response: {line[:200]}'))
    responses.put(None)


class VectorProcessQWOPEnv(VectorChromeQWOPEnv):
    """Common StepBatch interface with disjoint shared-memory writers."""
    def __init__(self, num_envs, config, device):
        config.validate()
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError('num_envs must be a positive integer')
        self.num_envs, self.config = num_envs, config
        self.device, self.dtype = torch.device(device), torch.float64
        self.worker_count = min(config.qwop_workers, num_envs)
        self.ctx = None
        self._closed = False
        self._shards = []
        self._memory = shared_memory.SharedMemory(create=True,
            size=num_envs * (288 * 4 * 2 + 9 * 8 + 8 + 1))
        self._obs, self._metrics, self._final, self._actions, self._active = _arrays(self._memory.buf, num_envs)
        self._memory.buf[:] = b'\0' * self._memory.size
        offset = 0
        try:
            for i in range(self.worker_count):
                size = num_envs // self.worker_count + (i < num_envs % self.worker_count)
                # A standalone entry point avoids importing the trainer or
                # PyTorch/CUDA in children when the Windows trainer is reimported.
                child_env = os.environ.copy()
                child_env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                errors = tempfile.TemporaryFile()
                try:
                    process = subprocess.Popen([sys.executable,'-m','RL.qwop_process_runner'],
                        cwd=ROOT.parent,env=child_env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                        stderr=errors,text=True,encoding='utf8',bufsize=1,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                except BaseException:
                    errors.close()
                    raise
                responses = queue.Queue()
                reader = threading.Thread(target=_read_replies,args=(process,responses),daemon=True)
                self._shards.append((process,responses,reader,errors))
                reader.start()
                setup = dict(memory_name=self._memory.name,total=num_envs,offset=offset,size=size,
                             limit=config.max_episode_steps,death_reward=config.death_reward,
                             reward_options=config.qwop_reward_options)
                process.stdin.write(json.dumps(setup)+'\n');process.stdin.flush()
                offset += size
            replies = self._receive()
            versions = {r['engine_version'] for r in replies}
            if len(versions) != 1:
                raise RuntimeError('QWOP processes used different Chrome versions')
            self.engine_version = versions.pop()
            self.worker_pids = [r['pid'] for r in replies]
            if any(r['torch_loaded'] for r in replies):
                raise RuntimeError('Physics-only QWOP processes unexpectedly imported PyTorch')
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _require_open(self):
        if self._closed:
            raise RuntimeError('QWOP process environment is closed')

    def _receive(self):
        deadline = time.monotonic() + 60
        replies = []
        for process, responses, _, errors in self._shards:
            try:
                reply = responses.get(timeout=max(0,deadline-time.monotonic()))
            except queue.Empty as error:
                raise RuntimeError(f'QWOP process pid={process.pid} did not respond within 60 seconds') from error
            if reply is None:
                errors.seek(0)
                detail = errors.read().decode('utf8',errors='replace')[-4000:]
                raise RuntimeError(f'QWOP process pid={process.pid} exited unexpectedly: {detail}')
            if not reply['ok']:
                raise RuntimeError(f"QWOP process pid={process.pid} failed:\n{reply['error']}")
            replies.append(reply)
        return replies

    def _dispatch(self, command):
        self._require_open()
        try:
            for process, _, _, _ in self._shards:
                if process.poll() is not None:
                    raise RuntimeError(f'QWOP process pid={process.pid} exited unexpectedly')
                process.stdin.write(command+'\n');process.stdin.flush()
            return self._receive()
        except BaseException:
            self.close()
            raise

    def reset(self):
        self._dispatch('reset')
        return torch.from_numpy(self._obs.copy()).to(self.device)

    def step(self, actions, *, active_mask=None):
        self._require_open()
        actions = torch.as_tensor(actions)
        if actions.shape != (self.num_envs,) or not torch.all((actions >= 0) & (actions < 16) & (actions == actions.long())):
            raise ValueError('QWOP actions must be a batch of integer masks in [0,15]')
        self._actions[:] = actions.detach().cpu().long().numpy()
        if active_mask is None:
            self._active.fill(1)
        else:
            active_mask = torch.as_tensor(active_mask,dtype=torch.bool)
            if active_mask.shape != (self.num_envs,):
                raise ValueError('QWOP active mask must match the environment batch')
            self._active[:] = active_mask.cpu().numpy()
        self._dispatch('step')
        return self._step_batch()

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Dispatch all closes before waiting; each child closes its own browser.
        for process, _, _, _ in self._shards:
            if process.poll() is None:
                try:
                    process.stdin.write('close\n');process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
        deadline = time.monotonic() + 20
        for process, _, reader, errors in self._shards:
            try:
                process.wait(timeout=max(0,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                if os.name=='nt':
                    # Only this owned child's tree; do not leave Chrome orphans.
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,timeout=10)
                else:
                    process.terminate()
                process.wait(timeout=5)
            reader.join(timeout=2)
            process.stdin.close();process.stdout.close();errors.close()
        self._shards.clear()
        self._obs = self._metrics = self._final = self._actions = self._active = None
        self._memory.close()
        self._memory.unlink()
        atexit.unregister(self.close)
