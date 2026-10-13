"""Bounded native-key/discrete replay."""
import copy
import importlib.util
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runtime.paths import resource_path
class FastReplay:
    """Bounded CPU replay. Uniform transition sampling, not per-world sample batches."""
    def __init__(self,c,capacity=None):
        self.capacity=capacity or c.buffer_size;self.position=self.size=0;self.rng=np.random.default_rng(c.seed)
        if not 1<=self.capacity<=1_000_000:raise ValueError('Replay cap')
        self.obs=np.zeros((self.capacity,c.observation_dim),np.float32);self.next=np.zeros_like(self.obs)
        self.actions=np.zeros((self.capacity,4),np.float32) if c.algorithm=='fasttd3_keys' else np.zeros(self.capacity,np.int64)
        self.rewards=np.zeros(self.capacity,np.float32);self.dones=np.zeros(self.capacity,np.bool_)
        for array in (self.obs,self.next,self.actions,self.rewards,self.dones):array.fill(0)
    @property
    def nbytes(self):return sum(a.nbytes for a in [self.obs,self.next,self.actions,self.rewards,self.dones])
    def add(self,obs,nxt,actions,rewards,dones):
        arrays=[np.asarray(x) for x in (obs,nxt,actions,rewards,dones)];n=len(obs)
        if n>self.capacity or any(v.shape!=a[:n].shape for v,a in zip(arrays,[self.obs,self.next,self.actions,self.rewards,self.dones])):
            raise ValueError('Transition shapes')
        if any(not np.isfinite(v).all() for v in arrays):raise ValueError('Nonfinite transition')
        idx=(np.arange(n)+self.position)%self.capacity
        for a,v in zip([self.obs,self.next,self.actions,self.rewards,self.dones],arrays):a[idx]=v
        self.position=(self.position+n)%self.capacity;self.size=min(self.size+n,self.capacity)
    def sample(self,count,device):
        if not self.size or not 1<=count<=32768:raise ValueError('Sample bound')
        idx=self.rng.integers(0,self.size,count)
        return tuple(torch.as_tensor(a[idx],device=device) for a in [self.obs,self.next,self.actions,self.rewards,self.dones])

