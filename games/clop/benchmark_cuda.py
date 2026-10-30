"""Short matched complete-CUDA environment benchmark, excluding learner work."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from games.clop.direct_runtime import DirectRunner
from games.clop.gpu_runtime import GpuNape


def benchmark(output,*,count=32,steps=2,blocks=(128,1)):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    tape=np.random.default_rng(317).integers(0,16,(steps+1,count),dtype=np.int64)
    report=dict(gpu=torch.cuda.get_device_name(),count=count,warmup_batches=1,timed_batches=steps,repetitions=1,
                scope='full environment only; startup and learner excluded; short preliminary measurement',rows=[])
    from envs.registry import make_tensor_env
    cpu=make_tensor_env('clop',count,backend='direct',workers=min(6,count))
    try:
        cpu.reset();cpu.step(tape[0]);start=time.perf_counter()
        for actions in tape[1:]:cpu.step(actions)
        seconds=time.perf_counter()-start
        report['rows'].append(dict(backend='direct',workers=min(6,count),seconds=seconds,fps=count*steps/seconds))
    finally:cpu.close()
    for block in blocks:
        g=GpuNape(count,block_size=block)
        g.step(tape[0]);start=time.perf_counter();timings=[]
        for actions in tape[1:]:
            out=g.step(actions);timings.append(g.last_timing)
            assert bool(torch.isfinite(out).all())
        seconds=time.perf_counter()-start
        report['rows'].append(dict(backend='cuda-nape',block_size=block,seconds=seconds,fps=count*steps/seconds,
                                   estimated_gpu_bytes=g.estimated_bytes,steps=timings))
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report['rows'][-1]),flush=True)
        del g;gc.collect();torch.cuda.empty_cache()
    report['passed']=True
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=32);p.add_argument('--steps',type=int,default=2);p.add_argument('--blocks',type=int,nargs='+',default=[128,1]);a=p.parse_args()
    benchmark(a.output,count=a.count,steps=a.steps,blocks=a.blocks)
