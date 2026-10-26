"""Disposable PPO benchmarks of rollout length and equal-batch geometries."""
import argparse
from dataclasses import replace
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from algorithms.ppo import PPOAgent
from configs.schema import PPOConfig
from envs.registry import make_tensor_env
from runtime.model_hash import model_hash


CASES=[(n,t) for n in (4096,8192,16384) for t in (32,64,128)]+[
    (4096,256),(8192,256),(32768,64),(65536,32)]


def measure(n,t,seed,warmup,updates):
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed);np.random.seed(seed)
    config=replace(PPOConfig(),num_envs=n,num_steps=t,num_minibatches=32,update_epochs=2,
                   hidden_size=256,observation_dim=36,action_dim=18,seed=seed)
    env=make_tensor_env('pikachu-volleyball',n,'cuda',backend='cuda',opponent='current_selfplay',seed=seed)
    try:
        obs=env.reset(seed=seed)
        # Compile/warm the simulator outside measured rollout regions.
        zero=torch.zeros(n,dtype=torch.long,device='cuda')
        for _ in range(32):env.step(zero)
        agent=PPOAgent(config,'cuda');initial_hash=model_hash(agent.model)
        print(str(agent.model),flush=True)
        print(json.dumps(dict(config=config.to_dict(),env_config=env.config.to_dict())),flush=True)
        obs=env.reset(seed=seed)
        records=[]
        for iteration in range(warmup+updates):
            torch.cuda.synchronize();start=time.perf_counter()
            for step in range(t):
                out=env.step(agent.act(step,obs))
                agent.record_outcomes(step,out.rewards,out.terminated,out.truncated,out.final_obs)
                obs=out.obs
            torch.cuda.synchronize();rollout_end=time.perf_counter()
            targets=agent.compute_returns(obs)
            torch.cuda.synchronize();gae_end=time.perf_counter()
            loss,_=agent.learn(targets)
            torch.cuda.synchronize();end=time.perf_counter()
            if not np.isfinite(loss):raise ValueError('Nonfinite PPO loss')
            assert agent.last_learning_metrics['ppo_optimizer_steps']==64
            if iteration>=warmup:
                records.append(dict(rollout_s=rollout_end-start,gae_s=gae_end-rollout_end,
                                    optimizer_s=end-gae_end,total_s=end-start,
                                    loss=loss,terminal_coverage=agent.rollout_terminal_coverage))
        return dict(num_envs=n,num_steps=t,batch_size=n*t,minibatch_size=n*t//32,seed=seed,
                    initial_model_sha256=initial_hash,config=config.to_dict(),env_config=env.config.to_dict(),
                    records=records,ppo_fps=n*t/statistics.mean(r['total_s'] for r in records),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    buffers_on_cuda=all(v.device.type=='cuda' for k,v in vars(agent).items()
                                        if k.endswith('_buf') and isinstance(v,torch.Tensor)))
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--warmup',type=int,default=2)
    parser.add_argument('--updates',type=int,default=3)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if min(args.repeats,args.updates)<1 or args.warmup<0:parser.error('Invalid repetition counts')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    properties=torch.cuda.get_device_properties(0)
    sources=[Path(__file__),Path('algorithms/ppo.py'),Path('configs/schema.py'),
             Path('models/heads.py'),Path('models/mlp.py'),Path('training/optimizers.py'),
             Path('envs/pikachu_volleyball/cuda.py'),Path('games/pikachu_volleyball/physics.cu'),
             Path('games/pikachu_volleyball/cuda_simulator.py'),Path('games/pikachu_volleyball/cuda_runtime.py')]
    report=dict(started_at=datetime.now().astimezone().isoformat(),
                hardware=dict(gpu=properties.name,total_memory_bytes=properties.total_memory,
                              torch=torch.__version__,cuda=torch.version.cuda,torch_threads=1),
                protocol=dict(cases=CASES,warmup_updates=args.warmup,measured_updates=args.updates,
                              repeats=args.repeats,seeds=[2601+i for i in range(args.repeats)],
                              num_minibatches=32,update_epochs=2,hidden_size=256,
                              allocator_fraction=.5,mode='CUDA current_selfplay; two learner streams per world',
                              scope='Actual rollout/GAE/optimizer and learner metrics; excludes initialization/evaluation/logging/checkpoint/plasticity. Short benchmark, not policy-quality evidence.'),
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},runs=[])
    def save():
        (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    save()
    for repeat in range(args.repeats):
        # Seeded order randomization avoids a monotonic thermal/load trend.
        order=np.random.default_rng(7100+repeat).permutation(len(CASES))
        for index in order:
            n,t=CASES[index]
            row=measure(n,t,2601+repeat,args.warmup,args.updates)
            row['repeat']=repeat+1
            report['runs'].append(row);save()
            print(json.dumps(dict(num_envs=n,num_steps=t,repeat=repeat+1,ppo_fps=row['ppo_fps'],
                                  update_s=n*t/row['ppo_fps'],peak_mib=row['peak_allocated_bytes']/2**20)),flush=True)
    report['completed_at']=datetime.now().astimezone().isoformat();save()
    print(str(args.output/'results.json'),flush=True)


if __name__=='__main__':main()
