"""Normalized user-defined episode objective; no changes to native game physics."""
from dataclasses import replace
import torch


def episode_target(frame, final_phi, clean):
    """50s clean=1, 250s clean=0; failure=-1+clipped torso distance/100."""
    return torch.where(clean, ((7500-frame)/6000).clamp(0,1), -1+final_phi.clamp(0,1))


def frame_reward(previous_phi, next_phi, initial_phi, frame, done, clean):
    # Signed progress is paid on every frame, including terminal frames. Only
    # the outcome correction remains at termination; there is no time-cost
    # refund. Telescoping gives exactly episode_target, even when initial Phi
    # is nonzero. Speed enters the clean outcome target only.
    running=next_phi-previous_phi
    settlement=episode_target(frame,next_phi,clean)+initial_phi-previous_phi
    return torch.where(done,settlement,running)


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
        rewards=frame_reward(self.phi,next_phi,self.initial_phi,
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
