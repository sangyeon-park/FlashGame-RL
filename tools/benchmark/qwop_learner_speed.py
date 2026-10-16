"""Discarded synthetic PPO compute benchmark; no physics/performance claims."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from training.trainers.on_policy import set_seed


def synchronize(device):
    if device=='cuda':torch.cuda.synchronize()


def run(output):
    output=Path(output)
    if output.exists():raise ValueError('Benchmark output already exists')
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    c=PPOConfig(hidden_size=512,layer_norm=True,observation_dim=253,action_dim=16,
                learning_rate=1e-4,num_envs=128,num_steps=32,num_minibatches=32,
                update_epochs=2,seed=715)
    rng=torch.Generator().manual_seed(221)
    observations=torch.randn((33,128,253),generator=rng)
    rewards=torch.rand((32,128),generator=rng)
    records=[]
    for round_index in range(3):
        for device in (('cpu','cuda') if round_index%2==0 else ('cuda','cpu')):
            if device=='cuda' and not torch.cuda.is_available():continue
            set_seed(c.seed)
            start=time.perf_counter();agent=make_algorithm(c,device,game='qwop')
            synchronize(device);startup=time.perf_counter()-start
            samples=[]
            # Warm up kernels/context. Every model/optimizer is discarded.
            for iteration in range(6):
                synchronize(device);start=time.perf_counter()
                for t in range(c.num_steps):
                    agent.act(t,observations[t].to(device))
                    agent.rewards_buf[t]=rewards[t].to(device)
                targets=agent.compute_returns(observations[-1].to(device))
                agent.learn(targets);synchronize(device)
                elapsed=time.perf_counter()-start
                if not all(torch.isfinite(p).all() for p in agent.model.parameters()):
                    raise RuntimeError('Nonfinite synthetic update')
                if iteration>=2:samples.append(elapsed)
            records.append(dict(round=round_index,device=device,startup_seconds=startup,
                seconds_per_rollout=samples,median_seconds=float(np.median(samples)),
                synthetic_transitions_per_second=c.batch_size/float(np.median(samples))))
            print(json.dumps(records[-1]),flush=True)
            del agent
            if device=='cuda':torch.cuda.empty_cache()
    summary=dict(scope='Synthetic observations and rewards, fresh discarded PPO models; compute only, no game physics/IPC/evaluation. Measured concurrently with the owned CPU trial, not an isolated full training speed benchmark.',
        config=c.to_dict(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        results=records,median_rollout_seconds={device:float(np.median([r['median_seconds'] for r in records if r['device']==device])) for device in ['cpu','cuda'] if any(r['device']==device for r in records)})
    (output/'report.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary['median_rollout_seconds']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
