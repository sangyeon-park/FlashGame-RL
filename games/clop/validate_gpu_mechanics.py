"""Injected mechanics fixtures; explicitly not a from-start gameplay claim."""
from runtime.paths import node_executable
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from .build import ROOT
from .gpu_runtime import GpuNape


def validate(output):
    source=r'''
const {ClopScene}=require(process.argv[1]);const result=[];
for(let mode=0;mode<3;mode++){
 const s=new ClopScene(100);
 if(mode===2){s.frontCount=100;s.frontRow=6;}
 else{const dx=(mode===0?-7610:-5000)-s.x,dy=mode===0?0:600-s.horse._body2.position.y;
  for(const b of s.bodies){b.position.x+=dx;b.position.y+=dy;}}
 const reward=s.step(mode===2?1:0);result.push([...s.observation(),...s.stats(reward)]);s.dispose();
}process.stdout.write(JSON.stringify(result));
'''
    expected=np.asarray(json.loads(subprocess.check_output([node_executable(),'-e',source,str(ROOT/'direct_scene.cjs')],text=True)),dtype=np.float32)
    torch.set_num_threads(1)
    g=GpuNape(3,limit=100)
    g.inject_fixture([0,1,2])
    got=g.step([0,0,1]).cpu().numpy()
    report=dict(passed=False,scope='injected goal, ravine and lame counters; not original-start completion',
                exact_channels=int((got==expected).sum()),channels=got.size,max_absolute_error=float(np.abs(got-expected).max()),
                cpu_statistics=expected[:,358:].tolist(),gpu_statistics=got[:,358:].tolist())
    np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-6)
    np.testing.assert_array_equal(got[:,358:],expected[:,358:])
    np.testing.assert_array_equal(got[2,270+np.arange(20)*3+2],[1]*8+[0]*8+[1]*4)
    assert got[0,359]==1 and got[0,365]==1 and got[1,359]==1 and got[1,365]==0
    report['passed']=True
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();validate(a.output)
