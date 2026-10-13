"""Dense progress with a gradual finish-zone credit in raw learner units."""
from dataclasses import replace
import torch

DISTANCE_LIMIT_M=150.
TIME_COST=.01
CLEAN_BONUS=20.
FAILURE_COST=5.
NORMALIZER=190.
HORIZON=7500

def bounded_distance(distance,initial_distance):
    return (distance-initial_distance).clamp(0.,DISTANCE_LIMIT_M)

def finish_potential(progress):
    return progress+20.*((progress-80.)/30.).clamp(0.,1.)

def frame_reward(previous,current,done,clean):
    bonus=torch.where(clean,CLEAN_BONUS,-FAILURE_COST)
    return finish_potential(current)-finish_potential(previous)-TIME_COST+torch.where(done,bonus,0.)

def episode_return(progress,frames,clean):
    bonus=torch.where(clean,CLEAN_BONUS,-FAILURE_COST)
    return (finish_potential(progress)-TIME_COST*frames.to(progress.dtype)+bonus)/NORMALIZER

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
        current=bounded_distance(torch.as_tensor(self.base._metrics[:,4].copy(),dtype=torch.float64,device=self.device),self.initial_distance)
        rewards=torch.where(active,frame_reward(self.previous,current,done,outcome.episode_success),0.)
        self.raw_returns+=rewards
        reported=(self.raw_returns/NORMALIZER).float().clone()
        self.previous=torch.where(done,0.,torch.where(active,current,self.previous))
        self.raw_returns=torch.where(done,0.,self.raw_returns)
        return replace(outcome,rewards=rewards.float(),episode_returns=reported)
    def close(self):self.base.close()
