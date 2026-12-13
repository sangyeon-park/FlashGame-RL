"""Interleaved, same-action benchmark of the old default and native run task."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path
import torch
from envs.registry import resolve_config
from envs.qwop.html.env import VectorQWOPEnv
from runtime.paths import PROJECT_ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--num-envs',type=int,default=128)
    parser.add_argument('--steps',type=int,default=160)
    parser.add_argument('--warmup',type=int,default=64)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    envs={};seconds={mode:[] for mode in ('completion_distance','run')}
    actions=[(torch.arange(args.num_envs)*7+t*3)%16 for t in range(max(args.steps,args.warmup))]
    try:
        for mode in seconds:
            config=resolve_config('qwop',task=mode,qwop_workers=args.workers,qwop_worker_mode='process')
            envs[mode]=VectorQWOPEnv(args.num_envs,config,'cpu')
            envs[mode].reset()
            for action in actions[:args.warmup]:envs[mode].step(action)
        for repeat in range(args.repeats):
            for mode in (tuple(seconds) if repeat%2==0 else tuple(reversed(seconds))):
                env=envs[mode];env.reset();started=time.perf_counter()
                for action in actions[:args.steps]:env.step(action)
                seconds[mode].append(time.perf_counter()-started)
            print('repeat',repeat+1,{mode:round(values[-1],3) for mode,values in seconds.items()},flush=True)
        medians={mode:statistics.median(values) for mode,values in seconds.items()}
        regression=100*(medians['run']/medians['completion_distance']-1)
        paths=['envs/qwop/html/reward.js','games/qwop/html/runtimes/adapter.js','envs/qwop/html/tasks.py']
        result=dict(parameters=vars(args)|{'output':str(args.output)},seconds=seconds,median_seconds=medians,
            run_time_regression_percent=regression,regression_below_10_percent=regression<10,
            python=platform.python_version(),platform=platform.platform(),torch=torch.__version__,
            engine=envs['run'].engine_version,nominal_physical_frames_per_repeat=args.num_envs*args.steps,
            scope='Same deterministic actions and original resets; CPU physics, 253 observations, 16 actions; excludes initialization, includes natural resets and Python task overhead; interleaved mode order',
            source_sha256={p:hashlib.sha256((PROJECT_ROOT/p).read_bytes()).hexdigest() for p in paths})
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
        if regression>=10:raise RuntimeError('Run reward exceeded the allowed 10 percent time regression')
    finally:
        for env in envs.values():env.close()


if __name__=='__main__':main()
