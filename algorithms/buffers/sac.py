"""Bounded CPU replay for SAC."""
import numpy as np
import torch
class Replay:
    """Fixed capacity in CPU RAM, never retained physics worlds or autograd graphs."""
    def __init__(self,capacity,dim,seed=1):
        if type(capacity) is not int or not 1<=capacity<=1_000_000 or not 1<=dim<=288:
            raise ValueError('Replay exceeds tested allocation bound')
        self.capacity=capacity;self.dim=dim;self.position=self.size=0;self.rng=np.random.default_rng(seed)
        self.obs=np.empty((capacity,dim),np.float32);self.next=np.empty_like(self.obs)
        self.actions=np.empty(capacity,np.int64);self.rewards=np.empty(capacity,np.float32);self.dones=np.empty(capacity,np.bool_)
        # Touch the full allocation during protected preflight; np.empty alone
        # can conceal the eventual resident-memory cost on some hosts.
        for array in [self.obs,self.next,self.actions,self.rewards,self.dones]:array.fill(0)
    @property
    def nbytes(self):return sum(a.nbytes for a in [self.obs,self.next,self.actions,self.rewards,self.dones])
    def add(self,obs,next_obs,actions,rewards,dones):
        arrays=[np.asarray(a) for a in [obs,next_obs,actions,rewards,dones]];n=len(arrays[0])
        if n>self.capacity or any(len(a)!=n for a in arrays) or arrays[0].shape!=(n,self.dim) or arrays[1].shape!=(n,self.dim):
            raise ValueError('Invalid replay transition shapes')
        if not all(np.isfinite(a).all() for a in arrays[:4]):raise ValueError('Nonfinite replay input')
        if np.any((arrays[2]<0)|(arrays[2]>=16)|(arrays[2]!=arrays[2].astype(np.int64))):raise ValueError('Invalid discrete actions')
        first=min(n,self.capacity-self.position)
        for target,values in zip([self.obs,self.next,self.actions,self.rewards,self.dones],arrays):
            target[self.position:self.position+first]=values[:first]
            if first<n:target[:n-first]=values[first:]
        self.position=(self.position+n)%self.capacity;self.size=min(self.capacity,self.size+n)
    def sample(self,count,device):
        if self.size<1 or not 1<=count<=512:raise ValueError('Invalid replay sample')
        indices=self.rng.integers(0,self.size,count)
        return tuple(torch.as_tensor(a[indices],device=device) for a in [self.obs,self.next,self.actions,self.rewards,self.dones])

