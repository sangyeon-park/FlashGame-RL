"""Compare complete GPU Nape transitions against the original-source CPU path."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from games.clop.direct_runtime import DirectRunner
from games.clop.gpu_runtime import GpuNape


def validate(output,*,count=4,steps=16):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    rng=np.random.default_rng(24681)
    tape=rng.integers(0,16,(steps,count),dtype=np.int64)
    tape[:,0]=0
    if count>1:tape[:,1]=15
    if count>2:tape[:,2]=np.arange(steps)%2*9+3
    g=GpuNape(count)
    cpu=DirectRunner(count,limit=max(steps+16,18000),autoreset=False)
    report=dict(gpu=torch.cuda.get_device_name(),count=count,steps=steps,rows=[],passed=False,
                protocol='fresh original start, no injected state, full observations and episode statistics',
                physics_device='CUDA only after initial graph upload',solver='original Nape bytecode interpreter')
    snapshots=[]
    try:
        initial=g.output[:,:358].cpu().numpy()
        np.testing.assert_array_equal(initial,cpu.initial)
        for i,actions in enumerate(tape):
            obs,final,stats=cpu.step(actions,np.ones(count,dtype=bool))
            expected=np.concatenate((final,stats),axis=1)
            got=g.step(actions).cpu().numpy().copy()
            delta=np.abs(got-expected)
            row=dict(frame=i+1,exact_channels=int(np.sum(got==expected)),channels=got.size,
                     max_absolute_error=float(delta.max()),**g.last_timing)
            report['rows'].append(row)
            snapshots.append((got,expected))
            (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(row),flush=True)
            np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-6)
            np.testing.assert_array_equal(got[:,[346,347,348,349,359,360,361,365]],expected[:,[346,347,348,349,359,360,361,365]])
        report['passed']=True
    finally:
        cpu.close()
        report['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('gpu_*') if p.is_file()}
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        if snapshots:np.savez_compressed(output/'transitions.npz',actions=tape[:len(snapshots)],gpu=np.stack([x[0]for x in snapshots]),cpu=np.stack([x[1]for x in snapshots]))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=4);p.add_argument('--steps',type=int,default=16)
    a=p.parse_args();validate(a.output,count=a.count,steps=a.steps)
