"""Dense progress and stronger native landing priority, in raw learner units."""
from dataclasses import replace
import torch

DISTANCE_LIMIT_M=100.
TIME_COST=.02
CLEAN_BONUS=100.
FAILURE_COST=50.
NORMALIZER=200.
HORIZON=7500

def bounded_distance(distance,initial_distance):
    return (distance-initial_distance).clamp(0.,DISTANCE_LIMIT_M)

def frame_reward(previous,current,done,clean):
    # A native clean landing certifies track completion even if torso position
    # differs slightly from the native landing-contact score. No time refund.
    achieved=torch.where(done & clean,torch.full_like(current,DISTANCE_LIMIT_M),current)
    bonus=torch.where(clean,CLEAN_BONUS,-FAILURE_COST)
    return achieved-previous-TIME_COST+torch.where(done,bonus,0.)

def episode_return(progress,frames,clean):
    achieved=torch.where(clean,torch.full_like(progress,DISTANCE_LIMIT_M),progress)
    bonus=torch.where(clean,CLEAN_BONUS,-FAILURE_COST)
    return (achieved-TIME_COST*frames.to(progress.dtype)+bonus)/NORMALIZER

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
        current=bounded_distance(torch.as_tensor(self.base._metrics[:,4].copy(),dtype=torch.float64,device=self.device),self.initial_distance)
        rewards=torch.where(active,frame_reward(self.previous,current,done,outcome.episode_success),0.)
        self.raw_returns+=rewards
        reported=(self.raw_returns/NORMALIZER).float().clone()
        self.previous=torch.where(done,0.,torch.where(active,current,self.previous))
        self.raw_returns=torch.where(done,0.,self.raw_returns)
        return replace(outcome,rewards=rewards.float(),episode_returns=reported)
    def close(self):self.base.close()
