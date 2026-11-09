"""Compare every observation/stat float and frame mask with the original JS MDP."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from games.dadnme.native_runtime import NativeDadRunner
from games.dadnme.runtime import DadRunner


def bot(obs, t):
    rows = obs[76:238].reshape(6,27)
    living = rows[(rows[:,0]>0)&(rows[:,6]>0)]
    if len(living):
        x,y = living[0,1]*400, living[0,2]*200
        dx = 1 if x>32 else -1 if x< -32 else 0
        dy = 1 if y>8 else -1 if y< -8 else 0
    else:
        dx,dy=1,0
    direction = {(0,0):0,(0,-1):1,(1,-1):2,(1,0):3,(1,1):4,(0,1):5,(-1,1):6,(-1,0):7,(-1,-1):8}[dx,dy]
    attack = bool(len(living)) and abs(x)<75 and abs(y)<20
    return direction*4 + ((1 if t%6<3 else 2) if attack else 0)


def compare(a,b,where):
    if not np.array_equal(a.view(np.uint32),b.view(np.uint32)):
        indices=np.argwhere(a.view(np.uint32)!=b.view(np.uint32))
        at=tuple(indices[0]); raise AssertionError(f'{where}: {len(indices)} differences, first {at}: {a[at]} != {b[at]}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=3000);p.add_argument('--backend',default='native')
    p.add_argument('--output',type=Path);a=p.parse_args()
    if a.backend=='cuda':
        from games.dadnme.cuda_runtime import CudaDadRunner
        runner=CudaDadRunner
    else:runner=NativeDadRunner
    started=time.perf_counter(); summary=[]
    for mode,seed,max_steps in [('bot',12345,20000),('random',987654321,137)]:
        js=DadRunner(1,seed=seed,max_steps=max_steps);native=runner(1,seed=seed,max_steps=max_steps)
        try:
            compare(js.initial,native.initial,'initial')
            obs=js.initial; rng=np.random.default_rng(seed); checkpoint=kills=0
            for t in range(a.steps if mode=='bot' else 350):
                action=bot(obs[0],t) if mode=='bot' else int(rng.integers(36))
                active=np.array([mode=='bot' or t%17!=0])
                x=js.step([action],active);y=native.step([action],active)
                for i in range(3):compare(x[i],y[i],f'{mode} step={t} field={i}')
                obs=x[0];checkpoint=max(checkpoint,float(x[2][0,8]));kills=max(kills,float(x[2][0,9]))
            assert js.masks(0)==native.masks(0),'frame mask replay mismatch'
            # Explicit seed reset, including unsigned 32-bit extremes.
            for s in (1,0xffffffff):compare(js.reset([s]),native.reset([s]),f'reset {s}')
            summary.append(dict(mode=mode,steps=t+1,max_checkpoint=checkpoint,kills=kills))
        finally:js.close();native.close()
    result=dict(backend=a.backend,bit_exact=True,cases=summary,seconds=time.perf_counter()-started)
    print(json.dumps(result,indent=2))
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
