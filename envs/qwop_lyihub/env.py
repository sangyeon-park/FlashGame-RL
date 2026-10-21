"""Tensor transport around original RunningGameEnv; no physics/task reimplementation."""
import numpy as np,torch
from envs.interfaces import BatchEnvironment,StepBatch
from games.qwop_lyihub.runtime import reference_module
from .state import encode
from .reward import displacement_upright_speed,torso_position_m

class LYiHubBatch(BatchEnvironment):
    action_dim=16
    def __init__(self,config,num_envs,device,*,seed=None,autoreset=True):
        config.validate();self.config=config;self.num_envs=num_envs;self.device=torch.device(device)
        self.observation_dim=config.observation_dim;self.autoreset=autoreset;self.closed=False
        api=reference_module()
        self.envs=[api.RunningGameEnv(config.reward_profile,config.game_mode) for _ in range(num_envs)]
        self.frames=np.zeros(num_envs,dtype=np.int64);self.returns=np.zeros(num_envs,dtype=np.float64)
        self.observations=np.empty((num_envs,self.observation_dim),dtype=np.float32)
        self.infos=[None]*num_envs;self.finished=np.zeros(num_envs,dtype=bool)
        self.episodes=0;self.clean_episodes=0;self.max_training_score=0.
        self.max_training_torso_distance=0.
    def reset(self,*,seed=None,options=None):
        if self.closed:raise RuntimeError('Environment is closed')
        if options:raise ValueError('Original upstream reset has no options')
        for i,env in enumerate(self.envs):self.observations[i],self.infos[i]=env.reset(seed=seed)
        self.frames.fill(0);self.returns.fill(0);self.finished.fill(False)
        return torch.as_tensor(encode(self.observations,self.config),device=self.device)
    def step(self,actions,*,active_mask=None):
        if self.closed:raise RuntimeError('Environment is closed')
        acts=torch.as_tensor(actions).detach().cpu().numpy()
        if acts.shape!=(self.num_envs,) or not np.issubdtype(acts.dtype,np.integer) or np.any((acts<0)|(acts>15)):
            raise ValueError('Expected one integer QWOP mask 0..15 per environment')
        active=np.ones(self.num_envs,dtype=bool) if active_mask is None else np.asarray(torch.as_tensor(active_mask).cpu(),dtype=bool)
        if active.shape!=(self.num_envs,):raise ValueError('Invalid active mask')
        if np.any(active&self.finished):raise ValueError('Reset completed environments before another step')
        reward=np.zeros(self.num_envs,dtype=np.float32);term=np.zeros(self.num_envs,dtype=bool);trunc=term.copy();success=term.copy()
        velocity=np.zeros(self.num_envs,dtype=np.float32)
        final=self.observations.copy();frames=self.frames.copy();returns=self.returns.copy()
        score=np.array([info['score'] for info in self.infos],dtype=np.float32)
        distance=np.array([info['distance'] for info in self.infos],dtype=np.float32)
        times=np.array([info['time'] for info in self.infos],dtype=np.float32)
        for i in np.flatnonzero(active):
            previous=self.observations[i].copy()
            obs,r,done,timeout,info=self.envs[i].step(int(acts[i]))
            self.frames[i]+=1
            if self.config.reward_mode!='native':
                factors=displacement_upright_speed(previous,obs,self.config.target_speed,
                    curve='linear' if self.config.reward_mode=='upright_speed_displacement_linear_v1' else 'square')
                r=factors['reward'];velocity[i]=factors['speed_mps']
                timeout=self.frames[i]>=self.config.max_episode_steps
                ok=bool(done) and not bool(obs[64]) and not timeout
                self.max_training_torso_distance=max(self.max_training_torso_distance,torso_position_m(obs))
            else:velocity[i]=obs[28]*.12;ok=info['success']
            self.returns[i]+=r
            reward[i]=r;term[i]=done;trunc[i]=timeout;success[i]=ok
            final[i]=obs;frames[i]=self.frames[i];returns[i]=self.returns[i]
            score[i]=info['score'];distance[i]=info['distance'];times[i]=info['time']
            self.max_training_score=max(self.max_training_score,float(distance[i]))
            if done or timeout:
                self.episodes+=1;self.clean_episodes+=int(info['success'])
                if self.autoreset:
                    self.observations[i],self.infos[i]=self.envs[i].reset()
                    self.frames[i]=0;self.returns[i]=0.
                else:self.observations[i]=obs;self.infos[i]=info;self.finished[i]=True
            else:self.observations[i]=obs;self.infos[i]=info
        tensor=lambda x:torch.as_tensor(x,device=self.device)
        result=StepBatch.from_transition(obs=tensor(encode(self.observations,self.config)),rewards=tensor(reward),
            terminated=tensor(term),truncated=tensor(trunc),final_obs=tensor(encode(final,self.config)),episode_frames=tensor(frames),
            episode_returns=tensor(returns.astype(np.float32)),episode_success=tensor(success),episode_score=tensor(score),transition_frames=tensor(active.astype(np.int64)))
        result.episode_q=result.episode_distance=tensor(distance)
        result.velocity=tensor(velocity)
        result.episode_time=tensor(times)
        return result
    def training_metadata(self):
        return dict(episodes=self.episodes,clean_episodes=self.clean_episodes,max_training_score_m=self.max_training_score,
            game_mode=self.config.game_mode,backend='Unmodified upstream DLL + original C++ TrainingEnv + original RunningGameEnv',
            nominal_clock_hz=30,physics_dt=.04,observation_dim=self.observation_dim,policy_encoding=self.config.policy_encoding,
            timeout_bootstrap=self.config.timeout_bootstrap,reward_mode=self.config.reward_mode,
            max_training_torso_distance_m=self.max_training_torso_distance if self.config.reward_mode!='native' else None,
            episode_limit_frames=self.config.max_episode_steps,target_speed_mps=self.config.target_speed if self.config.reward_mode!='native' else None)
    def bootstrap_termination(self,result):
        if self.config.timeout_bootstrap:return result.terminated
        return result.terminated|result.truncated
    def close(self):
        if self.closed:return
        self.closed=True;self.envs.clear()
