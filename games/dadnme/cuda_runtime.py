"""CUDA execution of the same AVM1 source used by NativeDadRunner."""
import ctypes as C
from functools import lru_cache
import os
import re

import numpy as np
import torch

from games.dadnme.native_runtime import NATIVE, prepare, next_seed
from games.dadnme.runtime import OBSERVATION_DIM, STATS
from games.pikachu_volleyball.cuda_runtime import CudaModule, _function


@lru_cache(maxsize=8)
def primary_context(device_index):
    driver=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
    retain=_function(driver,'cuDevicePrimaryCtxRetain',[C.POINTER(C.c_void_p),C.c_int])
    current=_function(driver,'cuCtxSetCurrent',[C.c_void_p])
    context=C.c_void_p()
    code=retain(C.byref(context),device_index)
    if code:raise RuntimeError(f'cuDevicePrimaryCtxRetain failed: {code}')
    return driver,current,context


def cuda_source():
    seen=set()
    def expand(name):
        if name in seen:return ''
        seen.add(name)
        source=(NATIVE/name).read_text(encoding='utf-8')
        return re.sub(r'^#include "([^"\n]+)"',lambda m:expand(m[1]),source,flags=re.M)
    return expand('cuda.cu')


@lru_cache(maxsize=2)
def module(device_index,source):
    m=CudaModule(source,torch.device('cuda',device_index),block_size=1)
    limit=_function(m.driver,'cuCtxSetLimit',[C.c_int,C.c_size_t])
    m._check(limit(0,128*1024),'cuCtxSetLimit stack',driver=True)
    return m


class CudaDadRunner:
    def __init__(self,num_envs,*,max_steps=20000,action_repeat=2,seed=1,autoreset=True,**kwargs):
        image,_=prepare()
        self.num_envs,self.max_steps,self.action_repeat=num_envs,max_steps,action_repeat
        self.seed_base,self.autoreset=seed,autoreset
        self.device=torch.device('cuda',torch.cuda.current_device())
        torch.cuda.init()
        _,set_context,context=primary_context(self.device.index)
        code=set_context(context)
        if code:raise RuntimeError(f'cuCtxSetCurrent failed: {code}')
        self.module=module(self.device.index,cuda_source())
        sizes=torch.empty(3,device=self.device,dtype=torch.int64)
        self.module('dad_sizes',1,sizes)
        self.bytes,self.state_bytes,prog_bytes=map(int,sizes.cpu().tolist())
        free,_=torch.cuda.mem_get_info(self.device)
        if num_envs*(self.bytes+self.state_bytes)>free*.8:raise MemoryError('Insufficient GPU memory for Dad n Me arenas')
        self.program=torch.from_numpy(np.fromfile(image,dtype=np.int32)).to(self.device)
        self.prog=torch.empty(prog_bytes,device=self.device,dtype=torch.uint8)
        self.arenas=torch.empty((num_envs,self.bytes),device=self.device,dtype=torch.uint8)
        self.states=torch.empty((num_envs,self.state_bytes),device=self.device,dtype=torch.uint8)
        self.output=torch.empty((num_envs,OBSERVATION_DIM),device=self.device)
        self.stats=torch.empty((num_envs,len(STATS)),device=self.device)
        self.errors=torch.empty((num_envs,2),device=self.device,dtype=torch.int32)
        self.module('dad_bind',1,self.prog,self.program)
        self.episodes=[0]*num_envs;self.seeds=[0]*num_envs;self.logs=[[] for _ in range(num_envs)];self.frame_counts=[0]*num_envs
        self.initial=self.reset()

    def _check(self):
        errors=self.errors.cpu().numpy()
        if errors[:,0].any():raise RuntimeError(f'Dad n Me CUDA errors: {errors.tolist()}')

    def _reset_one(self,i,seed):
        if not seed:self.episodes[i]+=1;seed=next_seed(self.seed_base,i,self.episodes[i])
        self.seeds[i]=int(seed)
        seeds=torch.tensor([int(seed)],dtype=torch.int64,device=self.device).to(torch.int32)
        self.module('dad_reset_cuda',1,self.arenas[i],self.states[i],self.prog,seeds,1,self.bytes,self.state_bytes,
                    self.max_steps,self.action_repeat,self.output[i],self.errors[i])
        # Check only this lane: other lanes may not have been initialized yet.
        error=self.errors[i].cpu().tolist()
        if error[0]:raise RuntimeError(f'Dad n Me CUDA reset error={error}, env={i}')
        tick=torch.empty(1,dtype=torch.int32,device=self.device)
        self.module('dad_tick_cuda',1,self.arenas[i],1,self.bytes,tick)
        self.logs[i]=[0]*(int(tick.item())+1)
        # Intro always ends at the same point as the shared host implementation.
        zero=torch.zeros(1,dtype=torch.int32,device=self.device)
        self.module('dad_step_cuda',1,self.arenas[i],self.states[i],1,self.bytes,self.state_bytes,
                    zero,zero,self.output[i],self.stats[i],self.errors[i])
        self.frame_counts[i]=int(self.stats[i,10].item())

    def reset(self,seeds=None):
        seeds=[0]*self.num_envs if seeds is None else np.asarray(seeds,dtype=np.uint32)
        if len(seeds)!=self.num_envs:raise ValueError('Expected one seed per environment')
        values=[]
        for i,seed in enumerate(seeds):
            if not seed:self.episodes[i]+=1;seed=next_seed(self.seed_base,i,self.episodes[i])
            self.seeds[i]=int(seed);values.append(int(seed))
        device_seeds=torch.tensor(values,dtype=torch.int64,device=self.device).to(torch.int32)
        self.module('dad_reset_cuda',self.num_envs,self.arenas,self.states,self.prog,device_seeds,self.num_envs,
                    self.bytes,self.state_bytes,self.max_steps,self.action_repeat,self.output,self.errors)
        self._check()
        ticks=torch.empty(self.num_envs,dtype=torch.int32,device=self.device)
        self.module('dad_tick_cuda',self.num_envs,self.arenas,self.num_envs,self.bytes,ticks)
        self.logs=[[0]*(int(t)+1) for t in ticks.cpu().tolist()]
        zeros=torch.zeros(self.num_envs,dtype=torch.int32,device=self.device)
        self.module('dad_step_cuda',self.num_envs,self.arenas,self.states,self.num_envs,self.bytes,self.state_bytes,
                    zeros,zeros,self.output,self.stats,self.errors)
        self._check();self.frame_counts=list(map(int,self.stats[:,10].cpu().tolist()))
        return self.output.cpu().numpy().copy()

    def step(self,actions,active=None):
        actions=np.asarray(actions)
        if actions.shape!=(self.num_envs,) or not np.issubdtype(actions.dtype,np.integer) or np.any((actions<0)|(actions>=36)):
            raise ValueError('Expected one action 0..35 per environment')
        active=np.ones(self.num_envs,bool) if active is None else np.asarray(active,dtype=bool)
        if active.shape!=(self.num_envs,):raise ValueError('Expected one active flag per environment')
        a=torch.as_tensor(actions,device=self.device,dtype=torch.int32).contiguous()
        mask=torch.as_tensor(active,device=self.device,dtype=torch.int32).contiguous()
        self.module('dad_step_cuda',self.num_envs,self.arenas,self.states,self.num_envs,self.bytes,self.state_bytes,
                    a,mask,self.output,self.stats,self.errors)
        self._check();final=self.output.cpu().numpy().copy();stats=self.stats.cpu().numpy().copy()
        directions=(0,8,24,16,48,32,36,4,12)
        reset=False
        for i,action in enumerate(actions):
            frames=int(stats[i,10]);key=directions[action//4]|int(action%4)
            self.logs[i].extend([key]*(frames-self.frame_counts[i]));self.frame_counts[i]=frames
            if active[i] and (stats[i,1] or stats[i,2]) and self.autoreset:self._reset_one(i,0);reset=True
        obs=self.output.cpu().numpy().copy() if reset else final.copy()
        return obs,final,stats

    def reseed(self,seed):
        self.seed_base=seed;self.episodes=[0]*self.num_envs
        return self.reset()

    def masks(self,env):return self.seeds[env],list(self.logs[env])

    def close(self):
        for name in ('arenas','states','output','stats','errors','prog','program'):
            if hasattr(self,name):delattr(self,name)
