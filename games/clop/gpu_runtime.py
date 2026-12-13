"""Experimental complete original-source Nape CUDA execution.

The host builds/uploads an initial object graph. After that, collision, fluid,
constraint iterations, integration, callbacks and Horse controls run on CUDA.
The instruction interpreter is a correctness baseline, not a fast native port.
"""
from runtime.paths import node_executable
from functools import lru_cache
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from games.pikachu_volleyball.cuda_runtime import CudaModule

HERE=Path(__file__).parent
ARRAY_BASE=1<<19


def prepare_gpu(folder=None, *, limit=18000):
    folder=Path(folder or HERE/'assets/gpu_program').resolve()
    subprocess.run([node_executable() or 'node',str(HERE/'gpu_export.cjs'),str(folder),str(limit)],check=True,cwd=HERE.parents[1],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return folder


@lru_cache(maxsize=4)
def _module(device_index, source,block_size):
    return CudaModule(source,torch.device('cuda',device_index),block_size=block_size)


class GpuNape:
    """Independent GPU heaps; no worker process exists during stepping."""
    def __init__(self,count=1,device='cuda:0',*,program=None,limit=18000,instruction_budget=100_000,block_size=1):
        if count<1:raise ValueError('count must be positive')
        self.device=torch.device(device)
        if self.device.type!='cuda':raise ValueError('Complete Nape backend requires CUDA')
        if self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.count=count
        self.block_size=block_size
        self.instruction_budget=instruction_budget
        self.folder=Path(program or HERE/'assets/gpu_program')
        if not (self.folder/'program.json').exists():raise RuntimeError('Prepare CUDA Nape: python -m games.clop.prepare_gpu')
        self.meta=json.loads((self.folder/'program.json').read_text(encoding='utf-8'))
        for name in ('gpu_compile.cjs','gpu_driver.cjs','gpu_export.cjs'):
            expected=self.meta.get('owned_source_sha256',{}).get(name)
            if expected and hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=expected:
                raise RuntimeError(f'CLOP GPU compiler input changed: {name}; run python -m games.clop.prepare_gpu')
        for name,digest in self.meta.get('generated_sha256',{}).items():
            if hashlib.sha256((self.folder/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f'CLOP GPU asset changed: {name}; rebuild with python -m games.clop.prepare_gpu')
        self.strings={s:i for i,s in enumerate(self.meta['strings'])}
        def string(s):
            if s not in self.strings:self.strings[s]=len(self.strings)
            return self.strings[s]
        cap_values=np.fromfile(self.folder/'captures.bin',dtype=np.uint64)
        macros={'ARRAY_BASE':ARRAY_BASE,'ARRAY_PROTO':self.meta['arrayPrototypeId'],'CAP_CAP':65536,'INITIAL_CAPS':len(cap_values)}
        for name,s in [('LENGTH','length'),('CALL','call'),('APPLY','apply'),('HASOWN','hasOwnProperty'),('PROTOTYPE','prototype'),('SCOPE','scope'),('METHOD','method')]:macros['KEY_'+name]=string(s)
        for s in ['empty','number','undefined','boolean','string','object','function']:macros['STR_'+s.upper()]=string('' if s=='empty' else s)
        for s in ['call','apply','hasOwn']:macros['NATIVE_'+s.upper()]=self.meta['natives'].index(s)
        source='\n'.join(f'#define {key} {value}' for key,value in macros.items())+'\n'+(HERE/'gpu_vm.cu').read_text(encoding='utf-8')
        self.anchor=torch.ones(1,device=self.device)
        started=time.perf_counter();self.module=_module(self.device.index,source,block_size);self.compile_seconds=time.perf_counter()-started
        self.hashcap=1<<20
        self.objcap=self.meta['objects']+32768
        self.regcap,self.framecap=16384,128
        per_world=self.hashcap*20+self.objcap*40+self.regcap*8+self.framecap*64+65536*8
        free,_=torch.cuda.mem_get_info(self.device)
        self.estimated_bytes=count*per_world
        if self.estimated_bytes>free*.9:
            raise MemoryError(f'CLOP GPU worlds require about {self.estimated_bytes/2**30:.2f} GiB; {free/2**30:.2f} GiB free; reduce num_envs')
        keys=np.fromfile(self.folder/'keys.bin',dtype=np.uint64)
        values=np.fromfile(self.folder/'values.bin',dtype=np.uint64)
        table=np.zeros(self.hashcap,dtype=np.uint64)
        data=np.full(self.hashcap,0xfffb000000000000,dtype=np.uint64)
        links=np.zeros(self.hashcap,dtype=np.int32)
        headers=np.zeros((self.objcap,8),dtype=np.int32)
        raw=np.fromfile(self.folder/'headers.bin',dtype=np.int32).reshape(-1,8);headers[:len(raw)]=raw
        mask=self.hashcap-1
        limit_key=(self.meta['rootId']<<20)+self.strings['limit']+1
        limit_bits=np.asarray(float(limit),dtype=np.float64).view(np.uint64).item()
        for key,value in zip(keys,values):
            k=int(key);h=(k*0x9e3779b97f4a7c15)&0xffffffffffffffff;i=(h^(h>>32))&mask
            while table[i]:i=(i+1)&mask
            table[i]=key;data[i]=limit_bits if k==limit_key else value
            obj=k>>20;links[i]=headers[obj,6];headers[obj,6]=i+1
        self._initial=(table,data,headers,links)
        def upload(a):return torch.from_numpy(a.view(np.int64) if a.dtype==np.uint64 else a).to(self.device)
        def repeated(a):return upload(a).unsqueeze(0).repeat((count,)+(1,)*a.ndim).contiguous()
        self._initial_device=[upload(a) for a in self._initial]
        self.keys,self.values,self.heads,self.links=[a.unsqueeze(0).repeat((count,)+(1,)*a.ndim).contiguous() for a in self._initial_device]
        self.marks=torch.empty((count,self.objcap),dtype=torch.int32,device=self.device)
        self.queue=torch.empty_like(self.marks)
        self.regs=torch.empty((count,self.regcap),dtype=torch.int64,device=self.device)
        self.frames=torch.empty((count,self.framecap,8),dtype=torch.int64,device=self.device)
        self.status=torch.zeros((count,8),dtype=torch.int32,device=self.device)
        self.status[:,1]=self.meta['objects']+1
        self.code=upload(np.fromfile(self.folder/'code.bin',dtype=np.int32))
        self.functions=upload(np.fromfile(self.folder/'functions.bin',dtype=np.int32))
        self.constants=upload(np.fromfile(self.folder/'constants.bin',dtype=np.uint64))
        cap_initial=np.zeros(65536,dtype=np.uint64);cap_initial[:len(cap_values)]=cap_values
        self.captures=repeated(cap_initial)
        self.output=torch.empty((count,367),dtype=torch.float32,device=self.device)
        self.active=torch.ones(count,dtype=torch.int32,device=self.device)
        self.actions=torch.zeros(count,dtype=torch.int32,device=self.device)
        self.last_timing={}
        self.read_output()

    def args(self):
        return (self.keys,self.values,self.heads,self.regs,self.frames,self.status,self.code,self.functions,self.constants,self.captures,self.links,self.marks,self.queue,
                self.count,self.hashcap,self.objcap,self.regcap,self.framecap,self.meta['globalId'],self.meta['rootId'])

    def read_output(self):
        self.module('clop_vm_output',self.count,*self.args(),self.output,self.meta['outputId'])
        return self.output

    def reset(self,mask=None):
        selected=torch.ones(self.count,dtype=torch.bool,device=self.device) if mask is None else torch.as_tensor(mask,device=self.device,dtype=torch.bool)
        if selected.shape!=(self.count,):raise ValueError('Invalid reset mask')
        indices=selected.nonzero().flatten()
        for tensor,initial in zip((self.keys,self.values,self.heads,self.links),self._initial_device):
            tensor[indices]=initial
        self.status[indices]=0;self.status[indices,1]=self.meta['objects']+1
        return self.read_output()[:,:358].clone()

    def step(self,actions,active=None,*,max_slices=10000,instruction_budget=None):
        return self._execute('step',actions,active,max_slices=max_slices,instruction_budget=instruction_budget)

    def inject_fixture(self,modes):
        """Explicit validation-only state injection; never used by env reset."""
        return self._execute('injectFixture',modes)

    def _execute(self,method,actions,active=None,*,max_slices=10000,instruction_budget=None):
        actions=torch.as_tensor(actions,device=self.device,dtype=torch.int32).contiguous()
        if actions.shape!=(self.count,) or bool(((actions<0)|(actions>15)).any()):raise ValueError('Expected CLOP masks 0..15')
        active=self.active if active is None else torch.as_tensor(active,device=self.device,dtype=torch.int32).contiguous()
        if active.shape!=(self.count,):raise ValueError('Invalid active mask')
        started=time.perf_counter()
        self.module('clop_vm_start',self.count,*self.args(),actions,active,self.strings[method])
        budget=instruction_budget or self.instruction_budget
        slices=0
        while slices<max_slices:
            self.module('clop_vm_run',self.count,*self.args(),budget)
            status=self.status.cpu().numpy();slices+=1
            if (status[:,0]<0).any():
                world=int(np.flatnonzero(status[:,0]<0)[0]);row=status[world]
                fn=self.meta['functions'][int(row[3])]
                raise RuntimeError(f'GPU Nape error world={world} status={row.tolist()} function={fn}')
            if not (status[:,0]>0).any():break
        else:raise RuntimeError(f'GPU Nape exceeded {max_slices} instruction slices')
        self.read_output()
        self.module('clop_vm_collect',self.count,*self.args())
        torch.cuda.synchronize(self.device)
        self.last_timing=dict(seconds=time.perf_counter()-started,slices=slices,instructions=status[:,5].tolist(),objects=status[:,1].tolist())
        return self.output
