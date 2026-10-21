"""State-injection fixtures for terrain, hurdle impacts and 100m contacts."""
from contextlib import closing
from pathlib import Path
import argparse
import json
import struct
import numpy as np
from .build import ROOT
from .runtime import FlashRunner
from .fast_runtime import DirectRunner


def validate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);report={}
    with closing(FlashRunner(1,autoreset=False,movie=ROOT/'assets/geometry_probe.swf',log_dir=output/'native')) as a,closing(DirectRunner(1,autoreset=False)) as b:
        def command(cmd,*values):
            packet=struct.pack('<I'+'d'*len(values),cmd,*values);a.request(packet);b.request(packet)
        a.reset();b.reset();tiles=[]
        for tile in range(1,37):
            command(4,34.15,0.,0.,0.);command(5)
            x,y=a.step([0],[0]),b.step([0],[0])
            delta=float(np.abs(x[0]-y[0]).max())
            ga=json.loads(a.request(struct.pack('<I',3)));gb=json.loads(b.request(struct.pack('<I',3)))
            for key in ['tracksCreated','bodyCount','jointCount']:
                if ga[key]!=gb[key]:raise AssertionError((tile,key,ga[key],gb[key]))
            np.testing.assert_allclose(x[0],y[0],rtol=1e-6,atol=1e-6)
            tiles.append(dict(tile=tile,max_abs=delta,tracks=ga['tracksCreated'],bodies=ga['bodyCount'],joints=ga['jointCount']))
        report['terrain']=dict(provenance='injected controller-only translation through 120m',checks=tiles,passed=True)
        cases=[('hurdle_approach',490.,-2.,20.,0.),('hurdle_impact',497.,0.,30.,0.),
               ('landing_100m',1000.,-2.,0.,0.),('landing_torso_below100m',995.,-2.,0.,0.),('landing_before_jump_zone',985.,-2.,0.,0.),
               ('fallen_after_jump',990.,-2.,0.,0.)]
        for name,dx,dy,vx,vy in cases:
            a.reset();b.reset();command(4,dx,dy,vx,vy);command(5)
            rows=[[],[],[],[]]
            forced_head=False
            for _ in range(600):
                x,y=a.step([0]),b.step([0])
                for dest,value in zip(rows,[x[0][0],y[0][0],x[2][0],y[2][0]]):dest.append(value.copy())
                if x[2][0,1] or y[2][0,1]:break
                if name=='fallen_after_jump' and x[0][0,280] and not forced_head:
                    packet=struct.pack('<II2d',6,1,1001.,8.9);a.request(packet);b.request(packet);forced_head=True
            na,di,ns,ds=map(np.asarray,rows)
            np.savez_compressed(output/(name+'.npz'),native=na,direct=di,native_stats=ns,direct_stats=ds)
            record=dict(provenance='injected complete character translation/velocity, then native physics',frames=len(na),
                max_abs=float(np.abs(na-di).max()),body_max_abs=float(np.abs(na[:,:112]-di[:,:112]).max()),
                states_exact=np.array_equal(na[:,244:],di[:,244:]),end_frames_exact=np.array_equal(ns[:,[1,2,6,7]],ds[:,[1,2,6,7]]),
                reward_max_abs=float(np.abs(ns[:,0]-ds[:,0]).max()),native_final=ns[-1].tolist(),direct_final=ds[-1].tolist(),
                hurdle_contact=bool(na[:,258:272].any()))
            record['forced_head_contact_after_jump']=forced_head
            report[name]=record
            print(name,json.dumps(record),flush=True)
            (output/'progress.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);validate(p.parse_args().output)
