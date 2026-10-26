"""Bounded simulator-only probe, without allocating a PPO rollout buffer/model."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

from envs.registry import make_tensor_env


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--num-envs',type=int,default=1048576)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    env=make_tensor_env('pikachu-volleyball',args.num_envs,'cuda',backend='cuda',opponent='current_selfplay')
    try:
        env.reset(seed=2501)
        actions=torch.zeros(args.num_envs,dtype=torch.long,device='cuda')
        for _ in range(4):env.step(actions)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for _ in range(args.steps):out=env.step(actions)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert torch.isfinite(out.obs).all()
        report=dict(num_envs=args.num_envs,physical_worlds=args.num_envs//2,steps=args.steps,
                    environment_fps=args.num_envs*args.steps/elapsed,seconds=elapsed,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                        Path(__file__),Path('envs/pikachu_volleyball/cuda.py'),
                        Path('games/pikachu_volleyball/physics.cu'))},
                    scope='Single simulator-only capacity probe; fixed action 0, observation/reward/autoreset included; no PPO buffer/model/learner',
                    allocator_budget_fraction=.5)
        (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    finally:env.close()


if __name__=='__main__':main()
