"""Compare original-source direct and original SWF worlds from fresh starts."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .runtime import ClopRunner
from .direct_runtime import DirectRunner


def validate(output,frames=512):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    original=direct=None
    rng=np.random.default_rng(77);active=np.ones(4,dtype=bool);lengths=np.zeros(4,dtype=int)
    traces=[];statistics=[];started=time.perf_counter()
    try:
        original=ClopRunner(4,limit=frames,autoreset=False)
        direct=DirectRunner(4,limit=frames,autoreset=False)
        np.testing.assert_array_equal(original.initial,direct.initial)
        for frame in range(frames):
            actions=np.array([3 if frame//8%2 else 12,15,rng.integers(16),0])
            a=original.step(actions,active);b=direct.step(actions,active)
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
            lengths+=active;traces.append(b[1].copy());statistics.append(b[2].copy())
            active&=(b[2][:,1]==0)&(b[2][:,2]==0)
            if frame%64==0:print(json.dumps(dict(frame=frame+1,lengths=lengths.tolist())),flush=True)
            if not active.any():break
        np.savez_compressed(output/'parity.npz',observations=np.stack(traces),stats=np.stack(statistics))
        result=dict(passed=True,exact_float32_observations_and_statistics=True,
            transitions=int(lengths.sum()),lengths=lengths.tolist(),elapsed_seconds=time.perf_counter()-started,
            direct_provenance=direct.provenance,
            scope='Finite original-start SWF/Ruffle vs historical-source direct comparison; no Adobe-runtime or all-state proof')
        (output/'validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True)
        return result
    finally:
        for runner in (original,direct):
            if runner:runner.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=512)
    args=parser.parse_args();validate(args.output,args.frames)
