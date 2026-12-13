"""Batch original Flash worlds across a fixed set of Ruffle workers."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from envs.interfaces import BatchEnvironment, StepBatch
from envs.qwop.flash.state import encode
from games.qwop.flash.runtime import FlashRunner


class FlashBatch(BatchEnvironment):
    action_dim = 16

    def __init__(self, config, num_envs, device, *, seed=None, autoreset=True):
        config.validate()
        self.config,self.num_envs,self.device = config,num_envs,torch.device(device)
        self.autoreset,self.closed = autoreset,False
        self.observation_dim = len(config.qwop_observation_features)
        self.worker_count = min(config.workers,num_envs)
        self.pool = ThreadPoolExecutor(max_workers=self.worker_count,thread_name_prefix='flash-worker')
        self.workers = []
        counts = [num_envs//self.worker_count+int(i<num_envs%self.worker_count) for i in range(self.worker_count)]
        self.slices = []
        offset = 0
        futures = []
        self.max_training_distance = 0.
        self.clean_episodes = self.episodes = 0
        try:
            if config.backend=='direct':
                from games.qwop.flash.fast_runtime import DirectRunner
                runner=DirectRunner
            else:runner=FlashRunner
            for count in counts:
                self.slices.append(slice(offset,offset+count))
                offset += count
                reward_options = {'target_speed':config.target_speed} if config.backend=='direct' else {}
                futures.append(self.pool.submit(runner,count,
                    limit=config.max_episode_steps,autoreset=autoreset,**reward_options))
            errors = []
            for future in futures:
                try: self.workers.append(future.result())
                except BaseException as error: errors.append(error)
            if errors: raise errors[0]
            self.initial = self._project(np.concatenate([w.initial for w in self.workers]))
            self._fresh = True
        except BaseException:
            self.close()
            raise

    def _project(self, raw):
        return encode(torch.from_numpy(raw).to(self.device), self.config.qwop_observation_features,
                      self.config.policy_encoding)

    def reset(self, *, seed=None, options=None):
        if self.closed: raise RuntimeError('Flash environment is closed')
        if options: raise ValueError('Flash reset has no options')
        if self._fresh:
            self._fresh = False
            return self.initial.clone()
        values = [f.result() for f in [self.pool.submit(w.reset) for w in self.workers]]
        return self._project(np.concatenate(values))

    def step(self, actions, *, active_mask=None):
        if self.closed: raise RuntimeError('Flash environment is closed')
        actions = torch.as_tensor(actions).detach().cpu().numpy()
        active = np.ones(self.num_envs,dtype=np.uint8) if active_mask is None else np.asarray(torch.as_tensor(active_mask).cpu(),dtype=np.uint8)
        if active.shape != (self.num_envs,) or np.any((active!=0)&(active!=1)):
            raise ValueError('Invalid active mask')
        futures = [self.pool.submit(w.step,actions[s],active[s]) for w,s in zip(self.workers,self.slices)]
        rows = [f.result() for f in futures]
        raw,final,stats = [np.concatenate([row[j] for row in rows]) for j in range(3)]
        tensor = lambda value,dtype=None: torch.as_tensor(value,device=self.device,dtype=dtype)
        done = (stats[:,1]!=0)&active.astype(bool)
        self.max_training_distance = max(self.max_training_distance,float(stats[:,4].max()))
        self.episodes += int(done.sum())
        self.clean_episodes += int((done&(stats[:,6]!=0)).sum())
        result = StepBatch.from_transition(obs=self._project(raw),rewards=tensor(stats[:,0]),
            terminated=tensor(done),truncated=tensor(np.zeros(self.num_envs,dtype=bool)),
            final_obs=self._project(final),episode_frames=tensor(stats[:,2],torch.long),
            episode_returns=tensor(stats[:,3]),episode_success=tensor(stats[:,6]!=0),
            episode_score=tensor(stats[:,5]),transition_frames=tensor(active,torch.long))
        result.episode_q = result.episode_distance = tensor(stats[:,4])
        result.velocity = tensor(stats[:,8])
        result.first_100m_frame = tensor(stats[:,7],torch.long)
        return result

    def training_metadata(self):
        return dict(max_training_torso_distance_m=self.max_training_distance,
            episodes=self.episodes,clean_episodes=self.clean_episodes,
            worker_count=self.worker_count,worker_pids=[w.process.pid for w in self.workers],
            reward_target_speed_mps=self.config.target_speed,
            physics=('SWF-derived original Box2D/game logic directly executed by Node.js' if self.config.backend=='direct' else 'original ActionScript Box2D in Ruffle'),game_clock_hz=30)

    def close(self):
        if self.closed: return
        self.closed = True
        self.pool.shutdown(wait=True,cancel_futures=True)
        for worker in self.workers: worker.close()
