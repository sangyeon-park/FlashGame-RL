"""Batched original QWOP JavaScript/Box2D environment for the common trainers."""

import atexit
import copy
import hashlib
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .env import StepBatch

ROOT = Path(__file__).resolve().parent
OBSERVATION_DIM = 288
BEST_CRITERION = "all_clean_landings_min_mean_finish_time"


def is_better_qwop_evaluation(metrics, previous):
    """Only fully successful evaluations qualify; shorter landing time wins."""
    def eligible(value):
        seconds = value.get("finish_time_seconds")
        return (value.get("best_criterion") == BEST_CRITERION
                and value.get("clear_rate") == 1.0
                and value.get("terminated") and not value.get("truncated")
                and seconds is not None and math.isfinite(seconds) and seconds > 0)
    return (eligible(metrics) and (previous is None or not eligible(previous)
            or metrics["finish_time_seconds"] < previous["finish_time_seconds"]))


def source_metadata():
    paths = [ROOT / "assets/qwop/QWOP.min.js", ROOT / "assets/qwop/assetbundle.parcel",
             ROOT / "qwop_engine.cjs", ROOT / "qwop_fast.js", ROOT / "qwop_fast.py", ROOT / "qwop_chrome.py",
             ROOT / "qwop_worker.js", ROOT / "qwop_worker_pool.js", ROOT / "qwop_multiprocess.py",
             ROOT / "qwop_process_runner.py", ROOT / "qwop_chrome_runtime.py", ROOT / "qwop_source.py"]
    paths.extend([ROOT/'qwop_repeat.py',ROOT/'qwop_reward.js'])
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class VectorQWOPReferenceEnv:
    observation_dim = OBSERVATION_DIM
    action_dim = 16

    def __init__(self, num_envs, config, device):
        config.validate()
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs, self.config = num_envs, config
        self.device, self.dtype = torch.device(device), torch.float64
        node = shutil.which("node")
        if node is None:
            raise RuntimeError("QWOP requires Node.js on PATH")
        for name in ("QWOP.min.js", "assetbundle.parcel"):
            if not (ROOT / "assets/qwop" / name).exists():
                raise RuntimeError("Missing QWOP assets; run python -m RL.fetch_qwop")
        self.process = subprocess.Popen([node, str(ROOT / "qwop_engine.cjs")],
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


class VectorQWOPEnv:
    """Chrome default matches the original runtime; older runtimes remain explicit."""
    observation_dim = OBSERVATION_DIM
    action_dim = 16

    def __new__(cls, num_envs, config, device, *, backend=None):
        if config.qwop_reward_mode=='landing_dense':
            from dataclasses import replace
            from .qwop_landing_dense import LandingDenseEnv
            base=cls(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
            return LandingDenseEnv(base,config)
        if config.qwop_reward_mode=='completion_priority':
            from dataclasses import replace
            from .qwop_completion_priority import CompletionPriorityEnv
            base=cls(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
            return CompletionPriorityEnv(base,config)
        if config.qwop_reward_mode=='bounded_progress':
            from dataclasses import replace
            from .qwop_bounded_progress import BoundedProgressEnv
            base=cls(num_envs,replace(config,qwop_reward_mode='completion_time',
                     qwop_bounded_learning_scale=1.),device,backend=backend)
            return BoundedProgressEnv(base,config)
        if config.qwop_reward_mode=='completion_distance':
            from dataclasses import replace
            from .qwop_completion_distance import CompletionDistanceEnv
            base=cls(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
            return CompletionDistanceEnv(base,config)
        if config.curriculum_objective:
            from dataclasses import replace
            from .qwop_curriculum import CurriculumEnv
            base=cls(num_envs,replace(config,qwop_reward_mode='completion_time'),device,backend=backend)
            return CurriculumEnv(base,config)
        if backend is not None and backend != 'chrome':
            from dataclasses import replace
            config = replace(config, qwop_backend=backend, qwop_workers=1, qwop_worker_mode='thread')
        backend = backend or getattr(config, 'qwop_backend', 'chrome')
        if backend == 'chrome':
            if config.qwop_worker_mode == 'process':
                from .qwop_multiprocess import VectorProcessQWOPEnv
                env = VectorProcessQWOPEnv(num_envs, config, device)
            else:
                from .qwop_chrome import VectorChromeQWOPEnv
                env = VectorChromeQWOPEnv(num_envs, config, device)
            if config.qwop_action_repeat > 1:
                from .qwop_repeat import RepeatQWOPEnv
                env = RepeatQWOPEnv(env,config)
            return env
        if backend == 'node':
            return VectorQWOPReferenceEnv(num_envs, config, device)
        if backend != 'embedded':
            raise ValueError('Unknown QWOP backend')
        from .qwop_fast import VectorEmbeddedQWOPEnv
        return VectorEmbeddedQWOPEnv(num_envs, config, device)


@torch.no_grad()
def evaluate_qwop(model, config, random_policy=False, seed=10001):
    from dataclasses import replace
    policy = copy.deepcopy(model).cpu().eval() if model is not None else None
    # A cap makes random baselines and stalled running policies finite.
    config = replace(config, max_episode_steps=config.eval_max_steps or 7500)
    env = VectorQWOPEnv(config.eval_episodes, config, "cpu")
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    episodes, counts = [None] * config.eval_episodes, np.zeros(16, dtype=np.int64)
    frames_100m = [None] * config.eval_episodes
    try:
        obs = env.reset()
        while any(e is None for e in episodes):
            actions = (torch.from_numpy(rng.integers(0, 16, env.num_envs)) if random_policy
                       else policy(obs).argmax(dim=1))
            active = np.array([e is None for e in episodes])
            counts += np.bincount(actions.numpy()[active], minlength=16)
            result = env.step(actions)
            obs = result.obs
            for i in range(env.num_envs):
                first_crossing = getattr(result,'first_100m_frame',None)
                crossing = (int(first_crossing[i]) if first_crossing is not None else
                    int(result.episode_frames[i]) if float(result.episode_distance[i]) >= 100. else -1)
                if active[i] and frames_100m[i] is None and crossing >= 0:
                    frames_100m[i] = crossing
            for i in torch.where(result.terminated | result.truncated)[0].tolist():
                if episodes[i] is None:
                    episodes[i] = dict(frames=int(result.episode_frames[i]),
                        distance_m=float(result.episode_distance[i]), score=float(result.episode_score[i]),
                        ep_return=float(result.episode_returns[i]), success=bool(result.episode_success[i]),
                        terminated=bool(result.terminated[i]), truncated=bool(result.truncated[i]))
                    episodes[i].update(frames_100m=frames_100m[i],
                        time_100m_seconds=None if frames_100m[i] is None else frames_100m[i]/30.,
                        finish_time_seconds=(int(result.episode_frames[i])/30.
                            if bool(result.episode_success[i]) and bool(result.terminated[i]) else None))
    finally:
        env.close()
    probs = counts[counts > 0] / counts.sum()
    mean = lambda key: float(np.mean([e[key] for e in episodes]))
    reached_times = [e['time_100m_seconds'] for e in episodes if e['time_100m_seconds'] is not None]
    finish_times = [e['finish_time_seconds'] for e in episodes if e['finish_time_seconds'] is not None]
    return dict(frames=mean("frames"), safe_frames=mean("frames"), q=mean("distance_m"),
        distance_m=mean("distance_m"), score=mean("score"), ep_return=mean("ep_return"),
        clear_rate=mean("success"), evaluation_episodes=len(episodes), evaluation_seed=seed,
        finish_time_seconds=float(np.mean(finish_times)) if finish_times else None,
        finish_time_basis="Clean landing game-ended frame / 30Hz; nominal game time",
        best_criterion=BEST_CRITERION,
        time_100m_seconds=float(np.mean(reached_times)) if reached_times else None,
        reach_100m_rate=len(reached_times)/len(episodes),
        time_100m_basis="First torso-distance >=100m frame / 30Hz; nominal game time, not evaluation wall time or Box2D dt",
        evaluation_max_steps=config.max_episode_steps,
        terminated=all(e["terminated"] for e in episodes), truncated=any(e["truncated"] for e in episodes),
        action_counts=counts.tolist(), action_entropy=float(-(probs*np.log(probs)).sum()),
        elapsed_seconds=time.perf_counter()-started, episodes=episodes,
        scope=(f"QWOP {config.qwop_backend} backend; original float64 Box2D, fresh original-start worlds; "
               "desktop game rules reconstructed for Chrome/MiniRacer backends; camera bounds retained"))
