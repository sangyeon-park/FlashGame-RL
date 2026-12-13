"""Original-start long traces and explicitly injected level-mechanic fixtures."""
from contextlib import closing
from pathlib import Path
import argparse
import hashlib
import json
import struct
import time
import numpy as np
from .runtime import FlashRunner
from .fast_runtime import DirectRunner
from .build import ROOT


def validate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report={};started=time.perf_counter()
    with closing(FlashRunner(1,autoreset=False,movie=ROOT/'assets/geometry_probe.swf',log_dir=output/'native')) as native, closing(DirectRunner(1,autoreset=False)) as direct:
        def reset():
            a,b=native.reset(),direct.reset();np.testing.assert_array_equal(a,b)
        def operation(command,*args):
            packet=struct.pack('<I'+'d'*len(args),command,*args)
            native.request(packet);direct.request(packet)
        def trace(name,actions,*,provenance,stop=True):
            values=[[],[],[],[]]
            for action in actions:
                a=native.step([int(action)]);b=direct.step([int(action)])
                for target,value in zip(values,[a[0][0],b[0][0],a[2][0],b[2][0]]):target.append(value.copy())
                if stop and (a[2][0,1] or b[2][0,1]):break
            a,b,sa,sb=map(np.asarray,values)
            np.savez_compressed(output/(name+'.npz'),native=a,direct=b,native_stats=sa,direct_stats=sb)
            delta=np.abs(a-b);stats_delta=np.abs(sa-sb)
            record=dict(provenance=provenance,frames=len(a),max_abs=float(delta.max()),body_max_abs=float(delta[:,:112].max()),
                state_channels_exact=np.array_equal(a[:,244:],b[:,244:]),reward_max_abs=float(stats_delta[:,0].max()),
                done_success_frames_exact=np.array_equal(sa[:,[1,2,6,7]],sb[:,[1,2,6,7]]),
                final_native=sa[-1].tolist(),final_direct=sb[-1].tolist())
            report[name]=record
            print(name,json.dumps(record),flush=True)
            (output/'progress.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            return record
        # Genuine original-start long trajectories; no physical state injection.
        for action in [0,2,8,10,14]:
            reset();trace(f'original_start_{action}',[action]*7500,provenance='original start, fixed native key mask')
        reset();trace('original_start_random6',np.random.default_rng(6).integers(0,16,7500),provenance='original start, random seed6')
        # Exercise every tile through 120m without claiming a naturally reached run.
        reset();tile_checks=[]
        for tile in range(1,37):
            operation(4,34.15,0.,0.,0.);operation(5)
            a=native.step([0],[0]);b=direct.step([0],[0])
            np.testing.assert_allclose(a[0],b[0],rtol=1e-6,atol=1e-6)
            ga=json.loads(native.request(struct.pack('<I',3)));gb=json.loads(direct.request(struct.pack('<I',3)))
            for key in ['tracksCreated','bodyCount','jointCount']:assert ga[key]==gb[key],(tile,key,ga[key],gb[key])
            tile_checks.append(dict(tile=tile,tracks=ga['tracksCreated'],bodies=ga['bodyCount'],joints=ga['jointCount']))
        report['terrain_through_120m']=dict(provenance='injected translation and controller-only calls; no physics steps',checks=tile_checks,passed=True)
        for name,dx,dy,vx,vy in [('hurdle_approach',490.,-2.,20.,0.),('hurdle_impact',497.,0.,30.,0.),
                                 ('landing_100m',1000.,-2.,0.,0.),('landing_before_100m',995.,-2.,0.,0.)]:
            reset();operation(4,dx,dy,vx,vy);operation(5)
            trace(name,[0]*600,provenance='explicitly injected whole-character translation/velocity; native physics afterwards')
    report['scope']='Finite Ruffle-versus-direct audit; injection cases are not original-start clears.'
    report['elapsed_seconds']=time.perf_counter()-started
    report['source_hashes']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['fast_scene.cjs','fast_worker.cjs','assets/plain_physics.cjs','assets/flash_geometry.json','assets/flash_generated_geometry.json','assets/geometry_probe.swf']}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('LONG VALIDATION COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);validate(p.parse_args().output)
