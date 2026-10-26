"""CUDA DuckLL rules and physics; the pinned JavaScript remains the oracle."""
from pathlib import Path

import torch

from games.pikachu_volleyball.cuda_runtime import pikachu_module


class DuckLLCudaSimulator:
    def __init__(self,count,device,*,side=1,limit=1800,autoreset=True,jitter=True):
        device=torch.device(device)
        if device.type!='cuda' or not torch.cuda.is_available():raise ValueError('CUDA required')
        self.device=torch.device('cuda',torch.cuda.current_device() if device.index is None else device.index)
        self.count,self.side,self.limit,self.autoreset,self.jitter=count,side,limit,autoreset,jitter
        folder=Path(__file__).parent
        source='\n'.join((folder/f).read_text(encoding='utf-8') for f in
            ('duckll_support.cuh','duckll_generated.cuh','duckll_kernels.cuh'))
        self.module=pikachu_module(self.device.index,source)
        self.state=torch.zeros((count,96),dtype=torch.float64,device=self.device)

    def _integers(self,x):return torch.as_tensor(x,dtype=torch.int64,device=self.device).contiguous()

    def reset(self,seeds,profiles,serves=None):
        seeds,profiles=self._integers(seeds),self._integers(profiles)
        serves=None if serves is None else self._integers(serves)
        if seeds.shape!=(self.count,) or profiles.shape!=(self.count,):raise ValueError('One seed/profile per world required')
        obs=torch.empty((self.count,36),device=self.device);self.raw=torch.empty((self.count,35),device=self.device)
        self.module('duck_reset',self.count,self.state,self.count,seeds,serves,profiles,self.side,int(self.jitter),obs,self.raw)
        return obs

    def step(self,actions,profiles,*,physical=False):
        actions,profiles=self._integers(actions),self._integers(profiles)
        shape=(self.count,2) if physical else (self.count,)
        if actions.shape!=shape or profiles.shape!=(self.count,):raise ValueError('Invalid action/profile shape')
        obs=torch.empty((self.count,36),device=self.device);final=torch.empty_like(obs)
        raw=torch.empty((self.count,35),device=self.device);reward=torch.empty(self.count,device=self.device)
        flags=torch.empty((self.count,3),dtype=torch.bool,device=self.device)
        frames=torch.empty(self.count,dtype=torch.int64,device=self.device)
        events=torch.empty((self.count,4),dtype=torch.int32,device=self.device)
        self.module('duck_step',self.count,self.state,self.count,actions,profiles,self.limit,int(self.autoreset),int(self.jitter),int(physical),obs,final,raw,reward,flags,frames,events)
        self.raw=raw
        return obs,final,reward,flags,frames,events

    def reset_matches(self,seeds,profiles,serves):
        seeds,profiles,serves=map(self._integers,(seeds,profiles,serves))
        if any(x.shape!=(self.count,) for x in (seeds,profiles,serves)):raise ValueError('One seed/profile/serve per match')
        self.match_stats=torch.zeros((self.count,8),dtype=torch.int32,device=self.device)
        self.cycle_history=None
        self.cycle_periods=torch.zeros(self.count,dtype=torch.int32,device=self.device)
        self.cycle_repeats=torch.zeros_like(self.cycle_periods)
        obs=torch.empty((self.count,36),device=self.device);self.raw=torch.empty((self.count,35),device=self.device)
        self.module('duck_match_reset',self.count,self.state,self.match_stats,self.count,seeds,serves,profiles,self.side,obs,self.raw)
        return obs

    def step_matches(self,actions,*,winning_score=15):
        actions=self._integers(actions)
        if actions.shape!=(self.count,):raise ValueError('One action per match')
        obs=torch.empty((self.count,36),device=self.device);raw=torch.empty((self.count,35),device=self.device)
        self.module('duck_match_step',self.count,self.state,self.match_stats,self.count,actions,self.limit,winning_score,obs,raw)
        self.raw=raw
        return obs,self.match_stats

    def detect_repetition(self,actions):
        if self.cycle_history is None:
            self.cycle_history=torch.empty((self.count,4096,36),dtype=torch.float32,device=self.device)
        actions=self._integers(actions)
        self.module('duck_match_repetition',self.count,self.state,self.match_stats,self.count,
            self.raw,actions,self.cycle_history,self.cycle_periods,self.cycle_repeats)
