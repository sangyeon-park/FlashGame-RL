"""Measure Dad n Me environments on a fixed action stream (includes resets)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from envs.dadnme.config import DadConfig
from envs.dadnme.env import DadBatch


def main():
    p=argparse.ArgumentParser();p.add_argument('--backends',nargs='+',default=['cpu','native','cuda'])
    p.add_argument('--envs',type=int,default=128);p.add_argument('--steps',type=int,default=128)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for backend in a.backends:
        config=DadConfig(backend=backend,workers=1 if backend=='cuda' else a.workers)
        started=time.perf_counter();env=DadBatch(config,a.envs,'cuda')
        setup=time.perf_counter()-started
        try:
            rng=np.random.default_rng(20261101)
            actions=torch.from_numpy(rng.integers(0,36,(a.steps+8,a.envs)))
            for action in actions[:8]:env.step(action)
            torch.cuda.synchronize();started=time.perf_counter()
            for action in actions[8:]:env.step(action)
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
            row=dict(backend=backend,num_envs=a.envs,workers=config.workers,steps=a.steps,
                     setup_seconds=setup,seconds=elapsed,transitions_per_second=a.steps*a.envs/elapsed)
            rows.append(row);print(json.dumps(row),flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2),encoding='utf-8')
        finally:env.close()


if __name__=='__main__':main()
