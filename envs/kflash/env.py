"""Independent games of one Korean flash title spread over Node worker processes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib

import numpy as np
import torch

from envs.interfaces import BatchEnvironment, StepBatch
from games.kflash.runtime import GAMES_DIR, KFlashRunner, game_info


class KFlashBatch(BatchEnvironment):
    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        info = game_info(config.game)
        self.action_dim, self.observation_dim = info['actions'], info['observation_dim']
        self.swf_sha256 = hashlib.sha256((GAMES_DIR/info['swf']).read_bytes()).hexdigest()
        if self.swf_sha256 != info['sha256']:
            raise RuntimeError(f'{config.game}: SWF hash {self.swf_sha256} is not the validated original')
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.closed, self.autoreset = False, autoreset
        self.workers, self.slices = [], []
        self.worker_count = min(config.workers, num_envs)
        self.pool = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix=f'{config.game}-worker')
        self.episodes = self.successes = 0
        self.best_score = 0.
        base = config.seed if seed is None else seed
        self.seed_base = base
        counts = [num_envs//self.worker_count + int(i < num_envs % self.worker_count) for i in range(self.worker_count)]
        try:
            futures, offset = [], 0
            for i, count in enumerate(counts):
                self.slices.append(slice(offset, offset+count))
                offset += count
                futures.append(self.pool.submit(KFlashRunner, config.game, count, max_steps=config.max_episode_steps,
                    seed=(base*1000003 + i*7919) & 0xffffffff, autoreset=autoreset))
            errors = []
            for future in futures:
                try:
                    self.workers.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
            self.initial = self._tensor(np.concatenate([w.initial for w in self.workers]))
            self.fresh = True
        except BaseException:
            self.close()
            raise

    def _tensor(self, value, dtype=None):
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def reset(self, *, seed=None, options=None):
        if self.closed:
            raise RuntimeError(f'{self.config.game} environment is closed')
        seeds = None if options is None else options.get('seeds')
        if self.fresh and seeds is None and (seed is None or seed == self.seed_base):
            self.fresh = False
            return self.initial.clone()
        self.fresh = False
        if seeds is None and seed is not None:
            self.seed_base = seed
            futures = [self.pool.submit(w.reseed, (seed*1000003+i*7919) & 0xffffffff) for i, w in enumerate(self.workers)]
        elif seeds is None:
            futures = [self.pool.submit(w.reset) for w in self.workers]
        else:
            seeds = np.asarray(seeds, dtype=np.uint32)
            futures = [self.pool.submit(w.reset, seeds[s]) for w, s in zip(self.workers, self.slices)]
        return self._tensor(np.concatenate([f.result() for f in futures]))

    def step(self, actions, *, active_mask=None):
        if self.closed:
            raise RuntimeError(f'{self.config.game} environment is closed')
        actions = torch.as_tensor(actions).detach().cpu().numpy()
        active = np.ones(self.num_envs, dtype=bool) if active_mask is None else torch.as_tensor(active_mask).cpu().numpy()
        futures = [self.pool.submit(w.step, actions[s], active[s]) for w, s in zip(self.workers, self.slices)]
        rows = [f.result() for f in futures]
        raw, final, stats = [np.concatenate([r[j] for r in rows]) for j in range(3)]
        terminated, truncated = stats[:, 1] != 0, stats[:, 2] != 0
        done = terminated | truncated
        self.episodes += int(done.sum())
        self.successes += int((done & (stats[:, 7] != 0)).sum())
        if done.any():
            self.best_score = max(self.best_score, float(stats[done, 6].max()))
        result = StepBatch.from_transition(obs=self._tensor(raw), rewards=self._tensor(stats[:, 0]),
            terminated=self._tensor(terminated), truncated=self._tensor(truncated), final_obs=self._tensor(final),
            episode_frames=self._tensor(stats[:, 3], torch.long), episode_returns=self._tensor(stats[:, 4]),
            episode_success=self._tensor(stats[:, 7] != 0), episode_score=self._tensor(stats[:, 6]),
            transition_frames=self._tensor(active, torch.long))
        result.episode_distance = result.episode_q = self._tensor(stats[:, 5])
        result.game_frames = self._tensor(stats[:, 8])
        return result

    def events(self, env):
        """{seed, frames, schedule} of one environment's current episode, for the Ruffle replay."""
        for w, s in zip(self.workers, self.slices):
            if s.start <= env < s.stop:
                return w.events(env - s.start)
        raise IndexError(env)

    def training_metadata(self):
        info = game_info(self.config.game)
        return dict(swf_sha256=self.swf_sha256, observation_dim=self.observation_dim, action_dim=self.action_dim,
                    physics=f'original {info["title"]} AVM1 bytecode on the headless kflash engine (Ruffle web cac5c99 semantics)',
                    backend='cpu', flash_fps=info['fps'], episodes=self.episodes, successes=self.successes,
                    best_score=self.best_score, worker_count=self.worker_count,
                    worker_pids=[w.process.pid for w in self.workers if getattr(w, 'process', None)])

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        for worker in self.workers:
            worker.close()
