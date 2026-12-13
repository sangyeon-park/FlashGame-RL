"""QWOP native batch adapters: Chrome, embedded V8, process pool, Node.

Physics runtime ownership stays in games.qwop.html.runtimes. Optional runtimes
initialize only when the selected backend is constructed.
"""
from runtime.paths import node_executable
from runtime.paths import PROJECT_ROOT, resource_path
from games.qwop.html.runtimes import adapter_source
import atexit
import base64
import hashlib
import json
import zlib
import numpy as np
import torch
from envs.interfaces import StepBatch
from games.qwop.html.simulator.source import ROOT, SOURCE_SHA, ASSET_SHA
from games.qwop.html.runtimes.chrome import ChromeRuntime, PACKER
from multiprocessing import shared_memory
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import shutil
OBSERVATION_DIM = 288

# === CHROME ===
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
        source = (resource_path('RL/assets/qwop/QWOP.min.js')).read_bytes()
        asset = (resource_path('RL/assets/qwop/assetbundle.parcel')).read_bytes()
        if hashlib.sha256(source).hexdigest() != SOURCE_SHA or hashlib.sha256(asset).hexdigest() != ASSET_SHA:
            raise RuntimeError('QWOP source/assets changed; inspect before using this backend')
        script = source.decode('utf8')
        if script.count('u.main()') != 1:
            raise RuntimeError('Unexpected QWOP bootstrap')
        self.ctx = ChromeRuntime()
        try:
            bootstrap = script.replace('u.main()', 'globalThis.registry=i,globalThis.rendering=o')+';void 0;'
            asset_code = 'globalThis.qwopAssetText='+json.dumps(zlib.decompress(asset).decode('utf8'))+';'
            adapter = adapter_source()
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
                worker_code = 'globalThis.window={location:{host:new URL(location.origin).host}};\n' + bootstrap + '\n' + asset_code + '\n' + adapter + '\n' + (resource_path('RL/qwop_worker.js')).read_text(encoding='utf8')
                self.ctx.eval(PACKER + (resource_path('RL/qwop_worker_pool.js')).read_text(encoding='utf8')+'\nvoid 0;')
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

    def set_autoreset(self, enabled):
        code = (f'qwopPoolSetAutoreset({json.dumps(bool(enabled))})' if self.worker_count > 1 else
                f'globalThis.qwopAutoReset={json.dumps(bool(enabled))};true')
        self.ctx.eval(code)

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
            final_obs=torch.from_numpy(self._final.copy()).to(self.device) if np.any(data[:,1:3]) else None,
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


# === EMBEDDED ===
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
        source = (resource_path('RL/assets/qwop/QWOP.min.js')).read_bytes()
        asset = (resource_path('RL/assets/qwop/assetbundle.parcel')).read_bytes()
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
            self.ctx.eval(adapter_source())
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

    def set_autoreset(self, enabled):
        self.ctx.eval(f'globalThis.qwopAutoReset={json.dumps(bool(enabled))}')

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
            final_obs=torch.from_numpy(self._final.copy()).to(self.device) if np.any(data[:,1:3]) else None,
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


# === MULTIPROCESS ===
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
                    process = subprocess.Popen([sys.executable,'-m','games.qwop.html.runtimes.process'],
                        cwd=PROJECT_ROOT,env=child_env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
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

    def set_autoreset(self, enabled):
        self._dispatch('autoreset:' + str(int(bool(enabled))))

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


# === NODE REFERENCE ===
class VectorQWOPReferenceEnv:
    observation_dim = OBSERVATION_DIM
    action_dim = 16

    def __init__(self, num_envs, config, device):
        config.validate()
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs, self.config = num_envs, config
        self.device, self.dtype = torch.device(device), torch.float64
        node = node_executable()
        if node is None:
            raise RuntimeError("QWOP requires Node.js on PATH")
        for name in ("QWOP.min.js", "assetbundle.parcel"):
            if not (resource_path('RL/assets/qwop') / name).exists():
                raise RuntimeError("Missing QWOP assets; run python -m tools.benchmark.fetch_qwop")
        self.process = subprocess.Popen([node, str(resource_path('RL/qwop_engine.cjs'))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0)
        self._lines = queue.Queue()
        self._errors = []
        def read_stdout():
            for line in self.process.stdout:
                self._lines.put(line)
            self._lines.put(None)
        def read_stderr():
            for line in self.process.stderr:
                self._errors.append(line)
                self._errors[:] = self._errors[-12:]
        self._stdout_thread = threading.Thread(target=read_stdout, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread = threading.Thread(target=read_stderr, daemon=True)
        self._stderr_thread.start()
        try:
            self._request(dict(op="init", num_envs=num_envs,
                limit=config.max_episode_steps, death_reward=config.death_reward,
                reward_options=config.qwop_reward_options))
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _request(self, value):
        if self.process.poll() is not None:
            raise self._worker_error()
        self.process.stdin.write(json.dumps(value) + "\n")
        self.process.stdin.flush()
        try:
            line = self._lines.get(timeout=60)
        except queue.Empty as error:
            self.close()
            raise RuntimeError("QWOP worker did not respond within 60 seconds") from error
        if line is None:
            raise self._worker_error()
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def _worker_error(self):
        # EOF may arrive before stderr's reader; collect both before reporting.
        code = self.process.wait(timeout=5)
        self._stderr_thread.join(timeout=2)
        return RuntimeError(f"QWOP worker pid={self.process.pid} exited with code={code} "
                            f"(0x{code & 0xffffffff:08x}): " + "".join(self._errors))

    def reset(self):
        return torch.tensor(self._request(dict(op="reset"))["obs"],
                            dtype=torch.float32, device=self.device)

    def set_autoreset(self, enabled):
        self._request(dict(op='autoreset',enabled=bool(enabled)))

    def step(self, actions):
        actions = torch.as_tensor(actions)
        if actions.shape != (self.num_envs,) or not torch.all((actions >= 0) & (actions < 16) & (actions == actions.long())):
            raise ValueError("QWOP actions must be a batch of integer masks in [0,15]")
        rows = self._request(dict(op="step", actions=actions.cpu().tolist()))
        def tensor(key, dtype=torch.float32):
            return torch.tensor([r[key] for r in rows], dtype=dtype, device=self.device)
        frames = tensor("frame", torch.long)
        return StepBatch(obs=tensor("obs"), rewards=tensor("reward"),
            terminated=tensor("terminated", torch.bool), truncated=tensor("truncated", torch.bool),
            final_obs=tensor("final_obs"), episode_frames=frames, episode_safe_frames=frames,
            episode_q=tensor("distance"), velocity=tensor("velocity"),
            episode_distance=tensor("distance"), episode_returns=tensor("ep_return"),
            episode_success=tensor("success", torch.bool), episode_score=tensor("score"))

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for name in ('_stdout_thread','_stderr_thread'):
            thread = getattr(self,name,None)
            if thread is not None:
                thread.join(timeout=2)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        atexit.unregister(self.close)

