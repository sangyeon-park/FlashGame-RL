"""Compare separate injected direct fixtures with the prior Ruffle fixtures."""
from runtime.paths import node_executable
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from .build import ROOT


def validate(reference,output):
    reference=json.loads(Path(reference).read_text(encoding='utf-8'))
    program=r'''
const {ClopScene}=require(process.argv[1]);const result=[];
for(let mode=0;mode<3;mode++){
 const s=new ClopScene(100);
 if(mode===2){s.frontCount=100;s.frontRow=6;}
 else{
  const dx=(mode===0?-7610:-5000)-s.x;
  const dy=(mode===0?s.horse._body2.position.y:600)-s.horse._body2.position.y;
  for(const b of s.bodies){b.position.x+=dx;b.position.y+=dy;}
 }
 const reward=s.step(mode===2?1:0);
 result.push({stats:Array.from(s.stats(reward)),lame:s.lame,motors:s.motors.map(m=>+m.active)});
 s.dispose();
}
process.stdout.write(JSON.stringify(result));
'''
    result=json.loads(subprocess.check_output([node_executable(),'-e',program,str(ROOT/'direct_scene.cjs')],text=True))
    stats=np.asarray([r['stats'] for r in result],dtype=np.float32)
    np.testing.assert_array_equal(stats,np.asarray(reference['terminal_statistics'],dtype=np.float32))
    assert result[2]['lame'] and result[2]['motors']==[1]*8+[0]*8+[1]*4
    report=dict(passed=True,exact_terminal_statistics_match=True,
        goal_success=True,ravine_failure=True,lame_mode_rear_motors_only=True,
        scope='Injected goal/ravine/counter fixtures; not original-start completion',fixtures=result)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();validate(args.reference,args.output)
