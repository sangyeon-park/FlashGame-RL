"""Independent Dad 'n Me games spread over Node worker processes."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from envs.interfaces import BatchEnvironment, StepBatch
from games.dadnme.runtime import ACTIONS, DadRunner, OBSERVATION_DIM


class DadBatch(BatchEnvironment):
    action_dim = ACTIONS
    observation_dim = OBSERVATION_DIM

    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        import hashlib
        from games.dadnme.runtime import ROOT
        self.swf_sha256 = hashlib.sha256((ROOT/'assets/DadNMe.swf').read_bytes()).hexdigest()
        self.config, self.num_envs, self.device = config, num_envs, torch.device(device)
        self.observation_dim = config.observation_dim
        self.combo_episode_count = self.combo_coverage_sum = self.combo_bonus_sum = 0
        from games.dadnme.combo_reward import COMBO_FAMILIES
        self.combo_families = list(COMBO_FAMILIES)
        self.closed, self.autoreset = False, autoreset
        self.combo_stage_applied_at = None
        self.workers, self.slices = [], []
        self.worker_count = 1 if config.backend == 'cuda' else min(config.workers, num_envs)
        self.pool = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix='dadnme-worker')
        self.episodes = self.successes = 0
        self.max_checkpoint = 0.
        base = config.seed if seed is None else seed
        self.seed_base = base
        if config.backend == 'native':
            from games.dadnme.native_runtime import NativeDadRunner, library
            library()  # Compile/load once before starting worker threads.
            runner = NativeDadRunner
        elif config.backend == 'cuda':
            from games.dadnme.cuda_runtime import CudaDadRunner
            runner = CudaDadRunner
        else:
            runner = DadRunner
        counts = [num_envs//self.worker_count + int(i < num_envs % self.worker_count) for i in range(self.worker_count)]
        try:
            futures, offset = [], 0
            for i, count in enumerate(counts):
                self.slices.append(slice(offset, offset+count))
                offset += count
                extra = dict(reward_mode=config.reward_mode, combo_budget=config.combo_budget, combo_decay=config.combo_decay,
                             combo_scale=config.combo_scale, combo_window=config.combo_window,
                             combo_section_bonus=config.combo_section_bonus, combo_section_decay=config.combo_section_decay,
                             combo_section_cap=config.combo_section_cap, combo_min_damage=config.combo_min_damage,
                             combo_rotation_bonus=config.combo_rotation_bonus, combo_rotation=config.combo_rotation,
                             combo_length_weight=config.combo_length_weight, combo_clear_bonus=config.combo_clear_bonus,
                             combo_boss_scale=config.combo_boss_scale, combo_boss_hurt=config.combo_boss_hurt,
                             combo_prefix_bonus=config.combo_prefix_bonus, combo_prefix_ladder=config.combo_prefix_ladder,
                             combo_juggle_start=config.combo_juggle_start,
                             horse_enemy=config.horse_enemy) if config.backend == 'native' else {}
                futures.append(self.pool.submit(runner, count, **extra, max_steps=config.max_episode_steps,
                    action_repeat=config.action_repeat, seed=(base*1000003 + i*7919) & 0xffffffff, autoreset=autoreset))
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
            raise RuntimeError('Dad n Me environment is closed')
        seeds = None if options is None else options.get('seeds')
        if self.fresh and seeds is None and (seed is None or seed == self.seed_base):
            self.fresh = False
            return self.initial.clone()
        self.fresh = False
        if seeds is None and seed is not None:
            self.seed_base = seed
            futures = [self.pool.submit(w.reseed, (seed*1000003+i*7919) & 0xffffffff) for i,w in enumerate(self.workers)]
        elif seeds is None:
            futures = [self.pool.submit(w.reset) for w in self.workers]
        else:
            seeds = np.asarray(seeds, dtype=np.uint32)
            futures = [self.pool.submit(w.reset, seeds[s]) for w, s in zip(self.workers, self.slices)]
        return self._tensor(np.concatenate([f.result() for f in futures]))

    def step(self, actions, *, active_mask=None):
        if self.closed:
            raise RuntimeError('Dad n Me environment is closed')
        actions = torch.as_tensor(actions).detach().cpu().numpy()
        active = np.ones(self.num_envs, dtype=bool) if active_mask is None else torch.as_tensor(active_mask).cpu().numpy()
        futures = [self.pool.submit(w.step, actions[s], active[s]) for w, s in zip(self.workers, self.slices)]
        rows = [f.result() for f in futures]
        raw, final, stats = [np.concatenate([r[j] for r in rows]) for j in range(3)]
        terminated, truncated = stats[:, 1] != 0, stats[:, 2] != 0
        done = terminated | truncated
        self.episodes += int(done.sum())
        self.successes += int((done & (stats[:, 7] != 0)).sum())
        self.max_checkpoint = max(self.max_checkpoint, float(stats[:, 5].max()))
        result = StepBatch.from_transition(obs=self._tensor(raw), rewards=self._tensor(stats[:, 0]),
            terminated=self._tensor(terminated), truncated=self._tensor(truncated), final_obs=self._tensor(final),
            episode_frames=self._tensor(stats[:, 3], torch.long), episode_returns=self._tensor(stats[:, 4]),
            episode_success=self._tensor(stats[:, 7] != 0), episode_score=self._tensor(stats[:, 6]),
            transition_frames=self._tensor(active, torch.long))
        if self.config.reward_mode != 'base_v1':
            result.combo_bonus = self._tensor(stats[:, 12])
            result.combo_coverage = self._tensor(stats[:, 13])
            result.combo_counts = self._tensor(stats[:, 16:-1])
            result.combo_damage = self._tensor(stats[:, -1])
            result.episode_base_returns = self._tensor(stats[:, 4] - stats[:, 12])
            self.combo_episode_count += int(done.sum())
            self.combo_coverage_sum += float(stats[done, 13].sum())
            self.combo_bonus_sum += float(stats[done, 12].sum())
        result.episode_distance = result.episode_q = self._tensor(stats[:, 5])
        return result

    def on_global_step(self, step):
        """Switch to the combo_stage options once training reaches the stage step."""
        stage = self.config.combo_stage
        if stage is None or self.combo_stage_applied_at is not None or step < stage['step']:
            return
        changes = {k: v for k, v in stage.items() if k != 'step'}
        for future in [self.pool.submit(w.configure_v5, **changes) for w in self.workers]:
            future.result()
        self.combo_stage_applied_at = step

    def masks(self, env):
        """(episode seed, frame-level key masks) of one environment's current episode, for Ruffle replay."""
        for w, s in zip(self.workers, self.slices):
            if s.start <= env < s.stop:
                return w.masks(env - s.start)
        raise IndexError(env)

    def training_metadata(self):
        from games.dadnme.combo_reward import COMBO_FAMILIES
        combo = {}
        if self.config.reward_mode == 'combo_v2':
            combo = dict(combo_budget=self.config.combo_budget, combo_decay=self.config.combo_decay)
        elif self.config.reward_mode == 'combo_v3':
            combo = dict(combo_scale=self.config.combo_scale, combo_window=self.config.combo_window,
                         combo_formula='scale * chain_damage * (1 - family share of last ~window hp of player damage)')
        elif self.config.reward_mode == 'combo_v4':
            combo = dict(combo_section_bonus=self.config.combo_section_bonus, combo_section_decay=self.config.combo_section_decay,
                         combo_section_cap=self.config.combo_section_cap, combo_min_damage=self.config.combo_min_damage,
                         combo_formula='first chain of a family per checkpoint section (>= min_damage hp, <= cap families): '
                                       'bonus * decay^(earlier sections credited to that family)')
        elif self.config.reward_mode == 'combo_v5':
            combo = dict(combo_rotation_bonus=self.config.combo_rotation_bonus, combo_rotation=self.config.combo_rotation,
                         combo_min_damage=self.config.combo_min_damage, combo_length_weight=self.config.combo_length_weight,
                         combo_clear_bonus=self.config.combo_clear_bonus, combo_boss_scale=self.config.combo_boss_scale,
                         combo_boss_hurt=self.config.combo_boss_hurt, combo_prefix_bonus=self.config.combo_prefix_bonus,
                         combo_prefix_ladder=self.config.combo_prefix_ladder, combo_juggle_start=self.config.combo_juggle_start,
                         combo_stage=self.config.combo_stage, combo_stage_applied_at=self.combo_stage_applied_at,
                         combo_formula='every chain >= min_damage hp: rotation_bonus * min(gap, rotation) / rotation, '
                                       "gap = qualifying chains since that family's previous chain")
        if combo:
            combo.update(combo_registry=list(COMBO_FAMILIES), combo_detector='native_accepted_chain_damage_v1',
                         combo_completed_episodes=self.combo_episode_count,
                         combo_mean_coverage=self.combo_coverage_sum/max(1,self.combo_episode_count),
                         combo_mean_bonus=self.combo_bonus_sum/max(1,self.combo_episode_count))
        return dict(swf_sha256=self.swf_sha256, reward_mode=self.config.reward_mode, observation_dim=self.observation_dim, **combo,
                    horse_enemy=self.config.horse_enemy,
                    physics="original Dad 'n Me AVM1 bytecode on the headless engine (Ruffle web cac5c99 semantics)",
                    backend=self.config.backend, action_repeat=self.config.action_repeat, flash_fps=45,
                    episodes=self.episodes, successes=self.successes, max_checkpoint=self.max_checkpoint,
                    worker_count=self.worker_count, worker_pids=[w.process.pid for w in self.workers if getattr(w, 'process', None)])

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        for worker in self.workers:
            worker.close()
