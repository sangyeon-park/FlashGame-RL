"""Fixed original-source or Ruffle worker pool; independent Nape worlds."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch

from envs.interfaces import BatchEnvironment, StepBatch
from games.clop.runtime import ClopRunner, OBSERVATION_DIM


class ClopBatch(BatchEnvironment):
    action_dim = 16
    observation_dim = OBSERVATION_DIM

    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.closed, self.autoreset = False, autoreset
        self.workers = []
        self.worker_count = min(config.workers, num_envs)
        self.pool = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix='clop-worker')
        self.slices = []
        self.max_training_distance = 0.
        self.episodes = self.successes = 0
        # Learning-reward episode sums; the backends report progress sums only.
        self.learning_returns = np.zeros(num_envs, dtype=np.float64)
        self.hybrid_timing=dict(calls=0,physics_seconds=0.,cuda_controller_with_transfers_seconds=0.,finish_seconds=0.)
        counts = [num_envs//self.worker_count + int(i < num_envs % self.worker_count) for i in range(self.worker_count)]
        offset = 0
        try:
            runner=ClopRunner
            options={}
            if config.backend=='direct':
                from games.clop.direct_runtime import DirectRunner
                runner=DirectRunner
                options=dict(math=config.math)
            elif config.backend=='native':
                from games.clop.native_runtime import NativeRunner
                runner=NativeRunner
                options=dict(math=config.math)
            elif config.backend=='direct-cuda-controls':
                from games.clop.direct_runtime import DirectRunner
                from games.clop.cuda_controls import CudaControls
                runner=DirectRunner
                self.cuda_controls=CudaControls(str(self.device) if self.device.type=='cuda' else 'cuda:0')
            futures = []
            for count in counts:
                self.slices.append(slice(offset, offset+count))
                offset += count
                futures.append(self.pool.submit(runner, count, limit=config.max_episode_steps, autoreset=autoreset,**options))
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
            raise RuntimeError('CLOP environment is closed')
        if options:
            raise ValueError('CLOP starts from the original initial world only')
        # Physics and controller starts are deterministic; random UI dialogue
        # and particles never affect the exported physical state or reward.
        self.learning_returns[:] = 0
        if self.fresh:
            self.fresh = False
            return self.initial.clone()
        futures = [self.pool.submit(w.reset) for w in self.workers]
        return self._tensor(np.concatenate([f.result() for f in futures]))

    def step(self, actions, *, active_mask=None):
        if self.closed:
            raise RuntimeError('CLOP environment is closed')
        actions = torch.as_tensor(actions).detach().cpu().numpy()
        active = np.ones(self.num_envs, dtype=bool) if active_mask is None else torch.as_tensor(active_mask).cpu().numpy()
        if active.shape != (self.num_envs,) or np.any((active != 0) & (active != 1)):
            raise ValueError('Invalid CLOP active mask')
        if (actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer)
                or np.any((actions < 0) | (actions > 15))):
            raise ValueError('Expected one integer CLOP key mask 0..15 per environment')
        if self.config.backend=='direct-cuda-controls':
            started=time.perf_counter()
            futures=[self.pool.submit(w.begin_controls,actions[s],active[s]) for w,s in zip(self.workers,self.slices)]
            inputs=np.concatenate([f.result() for f in futures])
            self.hybrid_timing['physics_seconds']+=time.perf_counter()-started
            started=time.perf_counter()
            controls=self.cuda_controls(inputs).cpu().numpy()
            if not np.isfinite(controls).all():raise RuntimeError('Nonfinite CLOP CUDA controller output')
            self.hybrid_timing['cuda_controller_with_transfers_seconds']+=time.perf_counter()-started
            started=time.perf_counter()
            futures=[self.pool.submit(w.finish_controls,controls[s]) for w,s in zip(self.workers,self.slices)]
            rows=[f.result() for f in futures]
            self.hybrid_timing['finish_seconds']+=time.perf_counter()-started
            self.hybrid_timing['calls']+=1
        else:
            futures = [self.pool.submit(w.step, actions[s], active[s]) for w, s in zip(self.workers, self.slices)]
            rows = [f.result() for f in futures]
        raw, final, stats = [np.concatenate([r[j] for r in rows]) for j in range(3)]
        terminated, truncated = stats[:, 1] != 0, stats[:, 2] != 0
        done = terminated | truncated
        self.max_training_distance = max(self.max_training_distance, float(stats[:, 5].max()))
        self.episodes += int(done.sum())
        self.successes += int((done & (stats[:, 7] != 0)).sum())
        rewards, returns = stats[:, 0], stats[:, 4]
        if self.config.reward_mode == 'speed_squared':
            # Progress per update, normalised by the target speed: no reward backwards, saturates at 1.
            rewards = (np.clip(stats[:, 0].astype(np.float64)/self.config.target_speed, 0., 1.)**2*active).astype(np.float32)
            self.learning_returns += rewards
            returns = self.learning_returns.astype(np.float32)
            self.learning_returns[done] = 0
        result = StepBatch.from_transition(obs=self._tensor(raw), rewards=self._tensor(rewards),
            terminated=self._tensor(terminated), truncated=self._tensor(truncated),
            final_obs=self._tensor(final), episode_frames=self._tensor(stats[:, 3], torch.long),
            episode_returns=self._tensor(returns), episode_success=self._tensor(stats[:, 7] != 0),
            episode_score=self._tensor(stats[:, 6]), transition_frames=self._tensor(active, torch.long))
        result.episode_distance = result.episode_q = self._tensor(stats[:, 5])
        result.velocity = self._tensor(stats[:, 8])
        return result

    def training_metadata(self):
        return dict(physics=('original embedded Nape in Ruffle' if self.config.backend=='ruffle' else
            'historical original-source Nape compiled to native C++, Flash numeric compatibility' if self.config.backend=='native' else
            'historical original-source Nape on CPU, Flash numeric compatibility'),
            backend=self.config.backend, math=self.config.math,
            reward_mode=self.config.reward_mode, target_speed=self.config.target_speed,
            gpu_environment_scope=('Horse controller only; Nape collision/constraint physics remains CPU'
                if self.config.backend=='direct-cuda-controls' else None),game_clock_hz=60,
            flixel_elapsed_seconds_per_update=.016, physics_substeps=8, physics_dt=1/480,
            max_training_distance_units=self.max_training_distance, episodes=self.episodes,
            successes=self.successes, worker_count=self.worker_count,
            worker_pids=[w.process.pid for w in self.workers])

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        for worker in self.workers:
            worker.close()
