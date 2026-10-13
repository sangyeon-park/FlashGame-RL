"""QWOP task episode bookkeeping and repetition; formulas are in reward.py."""
from dataclasses import replace
from collections import deque
import torch
from . import reward as reward_definition

# === BOUNDED_PROGRESS ===
class BoundedProgressEnv:
    observation_dim = 288
    action_dim = 16

    def __init__(self, base, config):
        self.base, self.config = base, config
        self.num_envs, self.device, self.dtype = base.num_envs, base.device, base.dtype

    def __getattr__(self, key):
        return getattr(self.base, key)

    def reset(self):
        obs = self.base.reset()
        # Native reset clears metrics; obs[0] encodes torso metres / 100.
        self.initial_distance = obs[:,0].to(torch.float64)*100.
        self.previous = torch.zeros_like(self.initial_distance)
        self.returns = torch.zeros_like(self.initial_distance)
        return obs

    def step(self, actions, *, active_mask=None):
        outcome = self.base.step(actions, active_mask=active_mask)
        done = outcome.terminated | outcome.truncated
        current = reward_definition.bounded_distance(torch.as_tensor(self.base._metrics[:,4].copy(),
            dtype=torch.float64, device=self.device), self.initial_distance)
        rewards = reward_definition.bounded_frame_reward(self.previous, current, done, outcome.episode_success)
        active = torch.ones_like(done) if active_mask is None else torch.as_tensor(
            active_mask, dtype=torch.bool, device=self.device)
        done = done & active
        rewards = torch.where(active, rewards, 0.)
        self.returns += rewards
        completed_returns = self.returns.to(torch.float32).clone()
        # All autoresets are native original-start worlds, with the same d0.
        self.previous = torch.where(done, 0., torch.where(active, current, self.previous))
        self.returns = torch.where(done, 0., self.returns)
        # Scale only the learner's immediate reward_definition. Keep outcome metrics and
        # episode_returns in the same normalized reporting units as the control.
        return replace(outcome, rewards=(rewards*self.config.qwop_bounded_learning_scale).to(torch.float32),
                       episode_returns=completed_returns)

    def close(self):
        self.base.close()


# === COMPLETION_DISTANCE ===
class CompletionDistanceEnv:
    observation_dim=288
    action_dim=16

    def __init__(self,base,config):
        self.base,self.config=base,config
        self.num_envs,self.device,self.dtype=base.num_envs,base.device,base.dtype
        self.returns=torch.zeros(self.num_envs,dtype=torch.float64,device=self.device)

    def __getattr__(self,key):return getattr(self.base,key)

    def reset(self):
        obs=self.base.reset()
        self.phi=obs[:,0].to(torch.float64).clamp(0,1)
        self.initial_phi=self.phi.clone()
        self.returns.zero_()
        return obs

    def step(self,actions,*,active_mask=None):
        outcome=self.base.step(actions,active_mask=active_mask)
        done=outcome.terminated|outcome.truncated
        next_phi=torch.as_tensor(self.base._metrics[:,4].copy(),device=self.device,dtype=torch.float64).div(100).clamp(0,1)
        rewards=reward_definition.completion_distance_frame_reward(self.phi,next_phi,self.initial_phi,
            outcome.episode_frames.to(torch.float64),done,outcome.episode_success)
        if active_mask is not None:rewards*=torch.as_tensor(active_mask,device=self.device)
        self.returns+=rewards
        episode_returns=self.returns.to(torch.float32).clone()
        reset_phi=outcome.obs[:,0].to(torch.float64).clamp(0,1)
        self.phi=torch.where(done,reset_phi,next_phi)
        self.initial_phi=torch.where(done,reset_phi,self.initial_phi)
        self.returns=torch.where(done,torch.zeros_like(self.returns),self.returns)
        return replace(outcome,rewards=rewards.to(torch.float32),episode_returns=episode_returns)

    def close(self):self.base.close()


# === COMPLETION_PRIORITY ===
class CompletionPriorityEnv:
    observation_dim=288
    action_dim=16
    def __init__(self,base,config):
        self.base,self.config=base,config
        self.num_envs,self.device,self.dtype=base.num_envs,base.device,base.dtype
    def __getattr__(self,key):return getattr(self.base,key)
    def reset(self):
        obs=self.base.reset()
        self.initial_distance=obs[:,0].double()*100.
        self.previous=torch.zeros_like(self.initial_distance)
        self.raw_returns=torch.zeros_like(self.initial_distance)
        return obs
    def step(self,actions,*,active_mask=None):
        outcome=self.base.step(actions,active_mask=active_mask)
        done=outcome.terminated|outcome.truncated
        active=torch.ones_like(done) if active_mask is None else torch.as_tensor(active_mask,dtype=torch.bool,device=self.device)
        done=done & active
        current=reward_definition.priority_distance(torch.as_tensor(self.base._metrics[:,4].copy(),dtype=torch.float64,device=self.device),self.initial_distance)
        rewards=torch.where(active,reward_definition.priority_frame_reward(self.previous,current,done,outcome.episode_success),0.)
        self.raw_returns+=rewards
        reported=(self.raw_returns/reward_definition.PRIORITY_NORMALIZER).float().clone()
        self.previous=torch.where(done,0.,torch.where(active,current,self.previous))
        self.raw_returns=torch.where(done,0.,self.raw_returns)
        return replace(outcome,rewards=rewards.float(),episode_returns=reported)
    def close(self):self.base.close()


# === LANDING_DENSE ===
class LandingDenseEnv:
    observation_dim=288
    action_dim=16
    def __init__(self,base,config):
        self.base,self.config=base,config
        self.num_envs,self.device,self.dtype=base.num_envs,base.device,base.dtype
    def __getattr__(self,key):return getattr(self.base,key)
    def reset(self):
        obs=self.base.reset()
        self.initial_distance=obs[:,0].double()*100.
        self.previous=torch.zeros_like(self.initial_distance)
        self.raw_returns=torch.zeros_like(self.initial_distance)
        return obs
    def step(self,actions,*,active_mask=None):
        outcome=self.base.step(actions,active_mask=active_mask)
        done=outcome.terminated|outcome.truncated
        active=torch.ones_like(done) if active_mask is None else torch.as_tensor(active_mask,dtype=torch.bool,device=self.device)
        done=done & active
        current=reward_definition.landing_distance(torch.as_tensor(self.base._metrics[:,4].copy(),dtype=torch.float64,device=self.device),self.initial_distance)
        rewards=torch.where(active,reward_definition.landing_frame_reward(self.previous,current,done,outcome.episode_success),0.)
        self.raw_returns+=rewards
        reported=(self.raw_returns/reward_definition.LANDING_NORMALIZER).float().clone()
        self.previous=torch.where(done,0.,torch.where(active,current,self.previous))
        self.raw_returns=torch.where(done,0.,self.raw_returns)
        return replace(outcome,rewards=rewards.float(),episode_returns=reported)
    def close(self):self.base.close()


# === CURRICULUM ===
class CurriculumEnv:
    observation_dim=289
    action_dim=16
    def __init__(self,base,config):
        self.base,self.config=base,config
        self.num_envs,self.device,self.dtype=base.num_envs,base.device,base.dtype
        self.target_mix=float(config.qwop_curriculum_eval_mix)
        self.mix=torch.full((self.num_envs,),self.target_mix,device=self.device)
        self.returns=torch.zeros(self.num_envs,dtype=torch.float64,device=self.device)
        self.current=None
        self.phi=None
    def __getattr__(self,key):return getattr(self.base,key)
    def append(self,obs,mix):return torch.cat((obs,mix[:,None].to(obs.dtype)),dim=1)
    def reset(self):
        self.mix.fill_(self.target_mix);self.returns.zero_()
        self.current=self.base.reset()
        self.phi=self.current[:,0].to(torch.float64).clamp(0,1)
        return self.append(self.current,self.mix)
    def set_mix(self,value):
        if not 0<=value<=1:raise ValueError('Invalid mix')
        self.target_mix=float(value)
    def step(self,actions,*,active_mask=None):
        previous=self.phi
        outcome=self.base.step(actions,active_mask=active_mask)
        done=outcome.terminated|outcome.truncated
        # Keep float64 engine distances for telescoping reward accounting.
        next_phi=torch.as_tensor(self.base._metrics[:,4].copy(),device=self.device,dtype=torch.float64).div(100).clamp(0,1)
        rewards=reward_definition.curriculum_frame_reward(previous,next_phi,outcome.episode_frames.to(torch.float64),
                                  done,outcome.episode_success,self.mix.to(torch.float64))
        if active_mask is not None:rewards=rewards*torch.as_tensor(active_mask,device=self.device)
        self.returns+=rewards.to(torch.float64)
        episode_returns=self.returns.to(torch.float32).clone()
        final=None if outcome.final_obs is None else self.append(outcome.final_obs,self.mix)
        self.mix=torch.where(done,torch.full_like(self.mix,self.target_mix),self.mix)
        self.returns=torch.where(done,torch.zeros_like(self.returns),self.returns)
        self.current=outcome.obs
        self.phi=torch.where(done,outcome.obs[:,0].to(torch.float64).clamp(0,1),next_phi)
        return replace(outcome,obs=self.append(outcome.obs,self.mix),rewards=rewards.to(torch.float32),
                       final_obs=final,episode_returns=episode_returns)
    def close(self):self.base.close()

class CurriculumController:
    """Ramp only after two clean greedy checks and >=40% of last100 training episodes."""
    def __init__(self,ramp_frames=5000000):
        self.mix=0.;self.ramp_frames=ramp_frames
        self.clears=deque(maxlen=100);self.greedy=deque(maxlen=2)
    def observe(self,clears):self.clears.extend(bool(x) for x in clears)
    def evaluate(self,clean):self.greedy.append(bool(clean))
    @property
    def ready(self):
        return len(self.clears)==100 and sum(self.clears)/100>=.4 and len(self.greedy)==2 and all(self.greedy)
    def advance(self,frames):
        if self.ready:self.mix=min(1.,self.mix+frames/self.ramp_frames)
        return self.mix
    def snapshot(self):
        return dict(mix=self.mix,ready=self.ready,recent_100_clean_count=sum(self.clears),
                    recent_episode_count=len(self.clears),last_two_greedy_clean=list(self.greedy))


# === REPEAT ===
class RepeatQWOPEnv:
    def __init__(self, env, config):
        self.env, self.config = env, config

    def __getattr__(self, name):
        return getattr(self.env,name)

    def reset(self):
        return self.env.reset()

    def step(self, actions):
        first = self.env.step(actions)
        active = ~(first.terminated | first.truncated)
        # A world ending on the first frame retains its reset observation and
        # terminal metrics; it must not consume a frame of the next episode.
        second = self.env.step(actions,active_mask=active)
        reward = first.rewards + self.config.qwop_repeat_discount * torch.where(
            active,second.rewards,torch.zeros_like(second.rewards))
        crossing = torch.where(first.episode_distance >= 100,first.episode_frames,
            torch.where(active & (second.episode_distance >= 100),second.episode_frames,
                        torch.full_like(first.episode_frames,-1)))
        return replace(second,rewards=reward,
                       transition_frames=1+active.long(),first_100m_frame=crossing)

    def close(self):
        self.env.close()

