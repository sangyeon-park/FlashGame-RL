"""Replay saved native traces against the current direct implementation."""
from contextlib import closing
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from .build import ROOT
from .fast_runtime import DirectRunner


def recheck(reference,output):
    reference=Path(reference);output=Path(output);output.mkdir(parents=True,exist_ok=True);report={}
    for path in sorted(reference.glob('original_start_*.npz')):
        saved=np.load(path);native=saved['native'];ns=saved['native_stats'];name=path.stem
        actions=np.random.default_rng(6).integers(0,16,7500) if name.endswith('random6') else np.full(len(native),int(name.rsplit('_',1)[1]))
        with closing(DirectRunner(1,autoreset=False)) as runner:
            obs=[];stats=[]
            for action in actions[:len(native)]:
                a,_,s=runner.step([int(action)]);obs.append(a[0].copy());stats.append(s[0].copy())
        obs=np.asarray(obs);stats=np.asarray(stats)
        np.savez_compressed(output/path.name,native=native,direct=obs,native_stats=ns,direct_stats=stats)
        record=dict(frames=len(native),max_abs=float(np.abs(native-obs).max()),body_max_abs=float(np.abs(native[:,:112]-obs[:,:112]).max()),
            states_exact=np.array_equal(native[:,244:],obs[:,244:]),
            end_frames_exact=np.array_equal(ns[:,[1,2,6,7]],stats[:,[1,2,6,7]]),
            reward_max_abs=float(np.abs(ns[:,0]-stats[:,0]).max()),
            observation_close=bool(np.allclose(native,obs,rtol=1e-5,atol=2e-6)),
            reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report[name]=record;print(name,json.dumps(record),flush=True)
    report['source_hashes']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['fast_scene.cjs','display_math.cjs','fast_worker.cjs','assets/plain_physics.cjs','assets/flash_geometry.json','assets/flash_generated_geometry.json']}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args();recheck(a.reference,a.output)
