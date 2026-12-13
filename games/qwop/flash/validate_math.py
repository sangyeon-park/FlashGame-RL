"""Compare the runtime math ABI with native Ruffle Number results in binary64."""
from runtime.paths import node_executable
from contextlib import closing
from pathlib import Path
import argparse
import json
import struct
import subprocess
import numpy as np
from .build import ROOT
from .runtime import FlashRunner


def validate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    g=json.loads((ROOT/'assets/flash_geometry.json').read_text(encoding='utf-8'))
    values=np.asarray([b['angle'] for b in g['bodies']]+[i/113-40 for i in range(10000)],dtype='<f8')
    with closing(FlashRunner(1,autoreset=False,movie=ROOT/'assets/geometry_probe.swf',log_dir=output/'native')) as r:
        packet=r.request(struct.pack('<II',7,len(values))+values.tobytes())
    native=np.frombuffer(packet,dtype='<f8',offset=4).reshape(-1,5)
    program='''const m=process.argv[2]==='native'?require(process.argv[1]):Math;
const xs=JSON.parse(require('fs').readFileSync(0,'utf8')),b=Buffer.alloc(xs.length*5*8);
xs.forEach((x,i)=>[m.sin(x),m.cos(x),m.atan2(x,.75),m.exp(x),m.sqrt(Math.abs(x))].forEach((v,j)=>b.writeDoubleLE(v,(i*5+j)*8)));
process.stdout.write(b);'''
    report={}
    for mode in ['native','v8']:
        result=subprocess.run([node_executable() or 'node','-e',program,str(ROOT/'native_math.cjs'),mode],input=json.dumps(values.tolist()).encode(),capture_output=True,check=True)
        actual=np.frombuffer(result.stdout,dtype='<f8').reshape(-1,5)
        report[mode]=dict(zip(['sin','cos','atan2','exp','sqrt'],[int(n) for n in np.sum(actual.view('<u8')!=native.view('<u8'),axis=0)]))
    report['samples']=len(values)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);validate(p.parse_args().output)
