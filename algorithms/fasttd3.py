"""FastTD3 update with four latent signs mapped to native QWOP keys."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
from configs.off_policy import FastConfig
from models.fasttd3 import TD3Actor, _td3_module, key_mask
from algorithms.interfaces import ReplayAlgorithm

class TD3Agent(ReplayAlgorithm):
    def __init__(self,c,device,*,networks=None):
        c.validate();self.config=c;self.device=torch.device(device);self.updates=0;self.interaction_frames=0
        from models.registry import build_training_networks
        networks=build_training_networks(c,device) if networks is None else networks
        self.actor=networks['actor'];self.q=networks['q']
        self.target=copy.deepcopy(self.q)
        self.ao=torch.optim.AdamW(self.actor.continuous.parameters(),lr=c.lr,weight_decay=.1)
        self.qo=torch.optim.AdamW(self.q.parameters(),lr=c.lr,weight_decay=.1)
        self.reward_scale=None
    def key_epsilon(self):
        c=self.config
        fraction=min(1.,self.interaction_frames/(c.total_timesteps*c.td3_key_epsilon_fraction))
        return c.td3_key_epsilon_initial+(c.td3_key_epsilon_final-c.td3_key_epsilon_initial)*fraction
    @torch.no_grad()
    def act(self,obs,dones=None):
        self.actor.observe(obs)
        if dones is not None:dones=dones.to(self.device)
        latent=self.actor.continuous.explore(self.actor.normalized(obs),dones).clamp(-1,1)
        if self.config.td3_key_epsilon_initial:
            random_choice=torch.rand(len(obs),device=obs.device)<self.key_epsilon()
            uniform_latent=torch.rand_like(latent)*2-1
            latent=torch.where(random_choice[:,None],uniform_latent,latent)
        return key_mask(latent),latent
    def update(self,data):
        obs,nxt,actions,rewards,dones=data;c=self.config
        obs=self.actor.normalized(obs);nxt=self.actor.normalized(nxt)
        with torch.no_grad():
            act=(self.actor.continuous(nxt)+(torch.randn_like(actions)*.001).clamp(-.5,.5)).clamp(-1,1)
            p1,p2=self.target.projection(nxt,act,rewards,(~dones).float(),torch.full_like(rewards,c.gamma))
            p=torch.where((self.target.get_value(p1)<self.target.get_value(p2))[:,None],p1,p2)
        q1,q2=self.q(obs,actions)
        with torch.no_grad():prediction=torch.minimum(self.q.get_value(q1.softmax(-1)),self.q.get_value(q2.softmax(-1)))
        loss=-(p*F.log_softmax(q1,-1)).sum(-1).mean()-(p*F.log_softmax(q2,-1)).sum(-1).mean()
        self.qo.zero_grad(set_to_none=True);loss.backward();self.qo.step();self.updates+=1
        metrics={'critic_loss':loss.detach()}
        if self.updates%c.policy_frequency==0:
            self.q.requires_grad_(False)
            q1,q2=self.q(obs,self.actor.continuous(obs))
            aloss=-torch.minimum(self.q.get_value(q1.softmax(-1)),self.q.get_value(q2.softmax(-1))).mean()
            self.ao.zero_grad(set_to_none=True);aloss.backward();self.ao.step();self.q.requires_grad_(True)
            metrics['actor_loss']=aloss.detach()
        with torch.no_grad():torch._foreach_lerp_(list(self.target.parameters()),list(self.q.parameters()),c.tau)
        with torch.no_grad():
            target_mean=self.target.get_value(p)
            metrics.update(q_mean=prediction.mean(),q_min=prediction.min(),q_max=prediction.max(),
                target_q_mean=target_mean.mean(),td_mean_abs=(prediction-target_mean).abs().mean(),
                target_boundary_mass=(p[:,0]+p[:,-1]).mean(),reward_mean=rewards.mean(),
                reward_abs_max=rewards.abs().max(),replay_done_rate=dones.float().mean(),
                latent_abs_mean=actions.abs().mean(),latent_near_key_threshold=(actions.abs()<.01).float().mean())
            if c.td3_key_epsilon_initial:
                metrics['native_key_epsilon']=rewards.new_tensor(self.key_epsilon())
        if not torch.isfinite(torch.stack(list(metrics.values()))).all():raise RuntimeError('Nonfinite TD3 adaptation')
        return metrics

