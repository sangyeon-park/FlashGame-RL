"""Measure full environment batches; explicitly distinguish hybrid GPU controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def benchmark(output,*,repeats=3,steps=32,large_only=False):
    from envs.registry import make_tensor_env
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cases=[('ruffle',4,1),('direct',4,1),('direct',4,4),('direct-cuda-controls',4,1),
        ('direct',128,6),('direct-cuda-controls',128,6)]
    if large_only:cases=cases[-2:]
    report=dict(protocol=dict(repeats=repeats,timed_batches=steps,warmup_batches=8,
        learner_included=False,seed=4321,excludes='startup, reset before warmup, policy/optimizer and evaluation',
        scope='Full Nape physics + controller + reward + observations + transport, across all batch rows'),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,rows=[])
    folder=Path(__file__).parent
    report['source_sha256']={str(p.relative_to(folder.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted(folder.glob('*.py')),*sorted(folder.glob('*.cjs')),folder.parents[1]/'envs/clop/env.py']}
    report['direct_provenance']=json.loads((folder/'assets/direct_provenance.json').read_text(encoding='utf-8'))
    report['gpu_controller_dispatch']='One CUDA launch over the complete tensor batch; Nape physics runs in CPU Node workers'
    for rep in range(repeats):
        for backend,count,workers in cases[rep:]+cases[:rep]:
            if backend=='direct-cuda-controls' and not torch.cuda.is_available():continue
            env=None
            try:
                started=time.perf_counter()
                env=make_tensor_env('clop',count,backend=backend,workers=workers)
                env.reset();startup=time.perf_counter()-started
                rng=np.random.default_rng(4321)
                tape=rng.integers(0,16,(steps+8,count),dtype=np.int64)
                for actions in tape[:8]:env.step(actions)
                before=dict(env.raw.hybrid_timing) if backend=='direct-cuda-controls' else None
                started=time.perf_counter()
                for actions in tape[8:]:result=env.step(actions)
                seconds=time.perf_counter()-started
                assert torch.isfinite(result.obs).all()
                row=dict(backend=backend,num_envs=count,workers=workers,repetition=rep,
                    frames=steps*count,seconds=seconds,frames_per_second=steps*count/seconds,
                    startup_seconds=startup)
                if before:
                    row['hybrid_timing']={k:env.raw.hybrid_timing[k]-before[k] for k in before}
                report['rows'].append(row)
                (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
                print(json.dumps({k:v for k,v in row.items() if k!='worker_timing'}),flush=True)
            finally:
                if env:env.close()
    report['summary']=[]
    for backend,count,workers in cases:
        rows=[r for r in report['rows'] if (r['backend'],r['num_envs'],r['workers'])==(backend,count,workers)]
        if not rows:continue
        fps=[r['frames_per_second'] for r in rows]
        report['summary'].append(dict(backend=backend,num_envs=count,workers=workers,
            median_frames_per_second=float(np.median(fps)),minimum=min(fps),maximum=max(fps)))
    report['passed']=True
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--large-only',action='store_true')
    args=parser.parse_args();benchmark(args.output,repeats=args.repeats,steps=args.steps,large_only=args.large_only)
