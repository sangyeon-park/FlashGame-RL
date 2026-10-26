"""Device-resident integer physics, observations and same-step reset kernels."""
from pathlib import Path

import torch

from games.pikachu_volleyball.cuda_runtime import pikachu_module


class CudaSimulator:
    def __init__(self, count, device, *, streams=1, limit=1800, autoreset=True,
                 learner_side='alternate', serve='alternate', jitter=False, random_ball_x=False):
        device = torch.device(device)
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise ValueError('Pikachu CUDA backend requires a CUDA device')
        self.device = torch.device('cuda',torch.cuda.current_device() if device.index is None else device.index)
        self.count,self.streams,self.limit,self.autoreset = count,streams,limit,autoreset
        self.side_mode = ('alternate','left','right').index(learner_side)
        self.serve_mode = ('alternate','random','left','right').index(serve)
        self.jitter,self.random_ball_x = int(jitter),int(random_ball_x)
        source = Path(__file__).with_name('physics.cu').read_text(encoding='utf-8')
        self.module = pikachu_module(self.device.index,source)
        self.state = torch.zeros((count,96),dtype=torch.int32,device=self.device)
        self.raw = self.other_obs = None

    def reset(self, seeds, serves=None):
        seeds = torch.as_tensor(seeds,dtype=torch.int64,device=self.device).contiguous()
        if seeds.shape != (self.count,): raise ValueError('Expected one reset seed per world')
        if serves is not None:
            serves = torch.as_tensor(serves,dtype=torch.int64,device=self.device).contiguous()
            if serves.shape != (self.count,): raise ValueError('Expected one serve per world')
        obs = torch.empty((self.count*self.streams,36),device=self.device)
        self.raw = torch.empty((self.count,2,35),device=self.device)
        self.other_obs = torch.empty((self.count,36),device=self.device)
        self.module('reset_worlds',self.count,self.state,self.count,seeds,serves,
                    self.side_mode,self.serve_mode,self.jitter,self.random_ball_x,self.streams,
                    obs,self.raw,self.other_obs)
        return obs

    def observations(self):
        obs=torch.empty((self.count*self.streams,36),device=self.device)
        self.raw=torch.empty((self.count,2,35),device=self.device)
        self.other_obs=torch.empty((self.count,36),device=self.device)
        self.module('read_worlds',self.count,self.state,self.count,self.streams,obs,self.raw,self.other_obs)
        return obs

    def step(self, actions, opponents=None, *, physical=False):
        actions = actions.contiguous()
        if actions.device != self.device or actions.dtype != torch.int64:
            raise ValueError('Expected CUDA int64 actions on the simulation device')
        expected = (self.count,2) if physical else (self.count*self.streams,)
        if actions.shape != expected: raise ValueError(f'Expected actions with shape {expected}')
        if self.streams==1 and not physical and (opponents is None or opponents.shape!=(self.count,)):
            raise ValueError('Expected one opponent action per world')
        if opponents is not None: opponents=opponents.contiguous()
        size = self.count*self.streams
        obs = torch.empty((size,36),device=self.device)
        final = torch.empty_like(obs)
        raw = torch.empty((self.count,2,35),device=self.device)
        other = torch.empty((self.count,36),device=self.device)
        rewards = torch.empty(size,device=self.device)
        flags = torch.empty((size,3),dtype=torch.bool,device=self.device)
        frames = torch.empty(size,dtype=torch.int64,device=self.device)
        events = torch.empty((self.count,4),dtype=torch.int32,device=self.device)
        self.module('step_worlds',self.count,self.state,self.count,actions,opponents,
                    self.streams,int(physical),self.limit,int(self.autoreset),self.side_mode,
                    self.serve_mode,self.jitter,self.random_ball_x,obs,final,raw,rewards,flags,frames,events,other)
        self.raw,self.other_obs = raw,other
        return obs,final,rewards,flags,frames,events
