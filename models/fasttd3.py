"""Pinned FastTD3 network and native-key action mapping."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
def _td3_module():
    path=resource_path('RL/reference/fast_offpolicy/fasttd3/fast_td3/fast_td3.py')
    spec=importlib.util.spec_from_file_location('qwop_pinned_fast_td3',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def key_mask(latent):
    """Only original key masks reach native game; Q/W/O/P are bits0/1/2/3."""
    return ((latent>0).long()*torch.tensor([1,2,4,8],device=latent.device)).sum(-1)


from models.interfaces import BaseModel

class TD3Actor(BaseModel):
    def __init__(self,c):
        super().__init__();self.continuous=_td3_module().Actor(c.observation_dim,4,c.num_envs,.01,c.actor_hidden,
            std_min=.001,std_max=.4)
        self.register_buffer('obs_mean',torch.zeros(c.observation_dim));self.register_buffer('obs_var',torch.ones(c.observation_dim))
        self.register_buffer('obs_count',torch.tensor(1e-4))
    @torch.no_grad()
    def observe(self,x):
        count=len(x);delta=x.mean(0)-self.obs_mean;total=self.obs_count+count
        v=(self.obs_var*self.obs_count+x.var(0,unbiased=False)*count+delta.square()*self.obs_count*count/total)/total
        self.obs_mean.add_(delta*count/total);self.obs_var.copy_(v);self.obs_count.copy_(total)
    def normalized(self,x):return (x.float()-self.obs_mean)/torch.sqrt(self.obs_var+1e-8)
    def forward(self,x):return F.one_hot(key_mask(self.continuous(self.normalized(x))),16).float()

