"""Matched full PPO rollout/update timing; disposable models, no training resume."""
import argparse
import copy
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from envs.registry import make_tensor_env


def run(manifest,output,*,steps=4,repeats=3):
    m=json.loads(Path(manifest).read_text(encoding='utf-8'))
    checkpoint=Path(m['jobs'][0]['output'])/'latest.pt'
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=PPOConfig(**saved['config']);config.validate()
    torch.set_num_threads(1)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    report=dict(config=config.to_dict(),environment=m['env_config'],checkpoint=str(checkpoint),checkpoint_sha256=digest,
        checkpoint_step=saved['global_step'],torch_threads=1,warmup_rollouts=2,timed_rollouts=steps,repetitions=repeats,
        protocol='Same initial model and optimizer, original starts, real on-policy sampling and PPO updates. CPU/CUDA RNG implementations can produce different actions. Matched settings, not identical trajectories. Phase timers synchronize CUDA. Excludes startup, evaluation, TensorBoard and plasticity diagnostics.',rows=[])
    def save():
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for repetition in range(repeats):
        for device in (('cpu','cuda') if repetition%2==0 else ('cuda','cpu')):
            torch.manual_seed(8200+repetition);torch.cuda.manual_seed_all(8200+repetition)
            np.random.seed(8200+repetition)
            agent=make_algorithm(config,device,game='clop')
            agent.model.load_state_dict(saved['model_state_dict'])
            agent.optimizer.load_state_dict(copy.deepcopy(saved['optimizer_state_dict']))
            env=make_tensor_env('clop',config.num_envs,device,config=m['env_config'])
            timing={k:0. for k in ['inference','environment_and_transfer','record_and_bookkeeping','returns','update']}
            def sync():
                if device=='cuda':torch.cuda.synchronize()
            rollouts=[]
            try:
                obs=env.reset(seed=config.seed)
                for iteration in range(steps+2):
                    elapsed={k:0. for k in timing};sync();begin=time.perf_counter()
                    for t in range(config.num_steps):
                        start=time.perf_counter();action=agent.act(t,obs);sync();elapsed['inference']+=time.perf_counter()-start
                        start=time.perf_counter();outcome=env.step(action);sync();elapsed['environment_and_transfer']+=time.perf_counter()-start
                        start=time.perf_counter();terminated=env.bootstrap_termination(outcome)
                        agent.record_outcomes(t,outcome.rewards,terminated,outcome.truncated,outcome.final_obs)
                        obs=outcome.obs
                        done=outcome.terminated|outcome.truncated
                        # Same per-rollout episode-record transfer used by trainer.
                        if device=='cpu':outcome.episode_returns[done].tolist()
                        sync();elapsed['record_and_bookkeeping']+=time.perf_counter()-start
                    start=time.perf_counter();targets=agent.compute_returns(obs);sync();elapsed['returns']+=time.perf_counter()-start
                    start=time.perf_counter();agent.learn(targets);sync();elapsed['update']+=time.perf_counter()-start
                    duration=time.perf_counter()-begin
                    if iteration>=2:
                        for key in timing:timing[key]+=elapsed[key]
                        rollouts.append(duration)
                        print(json.dumps(dict(device=device,repetition=repetition,rollout=iteration-1,seconds=duration,phases=elapsed)),flush=True)
                seconds=sum(rollouts);frames=config.batch_size*steps
                assert all(bool(torch.isfinite(x).all())for x in agent.model.parameters())
                row=dict(device=device,repetition=repetition,frames=frames,seconds=seconds,fps=frames/seconds,
                    seconds_per_rollout=seconds/steps,phases_seconds_per_rollout={k:v/steps for k,v in timing.items()},rollouts=rollouts)
                report['rows'].append(row);save()
            finally:env.close()
            del agent,env;gc.collect();torch.cuda.empty_cache()
    report['summary']={}
    for device in ['cpu','cuda']:
        rows=[x for x in report['rows']if x['device']==device]
        seconds=float(np.median([x['seconds_per_rollout']for x in rows]))
        report['summary'][device]=dict(median_seconds_per_rollout=seconds,fps=config.batch_size/seconds,
            projected_29999104_hours=29999104/config.batch_size*seconds/3600,
            min_seconds_per_rollout=min(x['seconds_per_rollout']for x in rows),max_seconds_per_rollout=max(x['seconds_per_rollout']for x in rows),
            phases_seconds_per_rollout={k:float(np.median([x['phases_seconds_per_rollout'][k]for x in rows]))for k in timing})
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==digest
    report['passed']=True;save();print(json.dumps(report['summary'],indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=4);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();run(a.manifest,a.output,steps=a.steps,repeats=a.repeats)
