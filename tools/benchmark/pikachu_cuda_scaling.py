"""GPU stream-count scaling with actual, disposable 32-step PPO updates.

Uses the same model/optimizer protocol as gpu_simulation.py. The optional
capacity sweep uses a bounded PyTorch allocator, not whole-device exhaustion.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from tools.benchmark.gpu_simulation import measure


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--counts',type=int,nargs='+',default=[512,1024,2048,4096,8192,16384])
    parser.add_argument('--capacity-counts',type=int,nargs='*',default=[32768,65536,131072,262144])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--updates',type=int,default=3)
    parser.add_argument('--memory-fraction',type=float,default=.5)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    props=torch.cuda.get_device_properties(0)
    report=dict(hardware=dict(gpu=props.name,total_memory_bytes=props.total_memory,
                             torch=torch.__version__,cuda=torch.version.cuda),
                protocol=dict(num_steps=32,hidden_size=256,num_minibatches=32,update_epochs=2,
                              warmup_updates=2,measured_updates=args.updates,repeats=args.repeats,
                              memory_fraction=args.memory_fraction,
                              allocator_budget_bytes=int(props.total_memory*args.memory_fraction),
                              capacity_scope='One measured plus two warmup PPO updates per capacity; allocator-budget limit, not hardware hard maximum',
                              frame_count='learner streams; two per physical world',
                              scope='excludes evaluation/logging/checkpoint/setup; no preserved experiment modified'),
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__),Path('tools/benchmark/gpu_simulation.py'),Path('algorithms/ppo.py'),
                    Path('games/pikachu_volleyball/physics.cu'),Path('envs/pikachu_volleyball/cuda.py'))},
                runs=[],capacity=[],started_unix=time.time())
    def save():
        (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def run(n,seed,updates):
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        free,total=torch.cuda.mem_get_info()
        result=measure('pikachu-volleyball','cuda','cuda',n,seed,steps=128,updates=updates)
        result['free_memory_before_bytes']=free
        result['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        result['ppo_fps']=n*32/statistics.mean(r['total_s'] for r in result['records'])
        result['mean_update_seconds']=statistics.mean(r['total_s'] for r in result['records'])
        return result
    save()
    for repeat in range(args.repeats):
        counts=args.counts if repeat%2==0 else args.counts[::-1]
        for n in counts:
            try:
                result=run(n,2301+repeat,args.updates)
            except torch.OutOfMemoryError:
                report['scaling_error']=dict(num_envs=n,reason='allocator budget exceeded');save()
                raise
            result['repeat']=repeat+1
            report['runs'].append(result);save()
            print(json.dumps(dict(phase='scaling',count=n,repeat=repeat+1,
                                  env_fps=result['environment_fps'],ppo_fps=result['ppo_fps'],
                                  update_s=result['mean_update_seconds'],peak_mib=result['peak_allocated_bytes']/2**20)),flush=True)
    for n in args.capacity_counts:
        try:
            result=run(n,2401,1)
            report['capacity'].append(dict(status='passed',**result));save()
            print(json.dumps(dict(phase='capacity',count=n,status='passed',ppo_fps=result['ppo_fps'],
                                  update_s=result['mean_update_seconds'],peak_mib=result['peak_allocated_bytes']/2**20)),flush=True)
            if result['mean_update_seconds']>30:
                report['capacity_stop']='Update duration exceeds 30s; larger counts not probed';save();break
        except torch.OutOfMemoryError as error:
            report['capacity'].append(dict(status='allocator_budget_exceeded',num_envs=n,error=str(error)))
            report['capacity_stop']='PyTorch per-process memory budget reached; no whole-device exhaustion'
            gc.collect();torch.cuda.empty_cache();save()
            print(json.dumps(dict(phase='capacity',count=n,status='allocator_budget_exceeded')),flush=True)
            break
    report['completed_unix']=time.time();save()
    print(str(args.output/'results.json'),flush=True)


if __name__=='__main__':main()
