"""Episode-fixed reward curriculum; original game transitions are untouched."""
from dataclasses import replace
from collections import deque
import torch


def mixed_frame_reward(previous_phi,next_phi,frame,done,clean,mix):
    dense=100*(next_phi-previous_phi)-.01+torch.where(done,
        torch.where(clean,20.,-5.),0.)
    finite=-1/7500+torch.where(done,torch.where(clean,1.,-(7500-frame)/7500),0.)
    finite+=torch.where(done,0.,next_phi)-previous_phi
    return (1-mix)*dense+mix*100*finite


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
        reward=mixed_frame_reward(previous,next_phi,outcome.episode_frames.to(torch.float64),
                                  done,outcome.episode_success,self.mix.to(torch.float64))
        if active_mask is not None:reward=reward*torch.as_tensor(active_mask,device=self.device)
        self.returns+=reward.to(torch.float64)
        episode_returns=self.returns.to(torch.float32).clone()
        final=None if outcome.final_obs is None else self.append(outcome.final_obs,self.mix)
        self.mix=torch.where(done,torch.full_like(self.mix,self.target_mix),self.mix)
        self.returns=torch.where(done,torch.zeros_like(self.returns),self.returns)
        self.current=outcome.obs
        self.phi=torch.where(done,outcome.obs[:,0].to(torch.float64).clamp(0,1),next_phi)
        return replace(outcome,obs=self.append(outcome.obs,self.mix),rewards=reward.to(torch.float32),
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
