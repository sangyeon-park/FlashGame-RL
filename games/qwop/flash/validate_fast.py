"""Finite parity/performance audit for the experimental direct execution port."""
from runtime.paths import node_executable
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from .build import ROOT
from .runtime import FlashRunner


def validate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cases={'O':[4]*150,'alternating':[5 if i//10%2==0 else 10 for i in range(150)],
           'random':np.random.default_rng(123).integers(0,16,150).tolist()}
    cases.update({f'constant_{a}':[a]*300 for a in range(16)})
    cases.update({f'random_{seed}':np.random.default_rng(seed).integers(0,16,300).tolist() for seed in range(16)})
    program='''
const {FlashScene}=require(process.argv[1]);
const cases=JSON.parse(require('fs').readFileSync(0,'utf8'));
const result={};
for(const [name,actions] of Object.entries(cases)){
 const s=new FlashScene();const obs=[s.observation()],rewards=[];
 for(const a of actions){s.step(a);obs.push(s.observation());rewards.push(Math.fround(s.reward()));if(s.ended)break;}
 result[name]={obs,rewards};
}
process.stdout.write(JSON.stringify(result));
'''
    proc=subprocess.run([node_executable() or 'node','-e',program,str(ROOT/'fast_scene.cjs')],input=json.dumps(cases),capture_output=True,text=True,check=True)
    direct=json.loads(proc.stdout)
    report={}
    with closing(FlashRunner(1,autoreset=False,log_dir=output/'native')) as runner:
        for name,actions in cases.items():
            native=[runner.reset()[0].copy()]
            rewards=[]
            for action in actions:
                obs,_,stats=runner.step([action]);native.append(obs[0].copy())
                rewards.append(stats[0,0])
                if stats[0,1]:break
            native=np.asarray(native,dtype=np.float32);actual=np.asarray(direct[name]['obs'],dtype=np.float32)
            np.savez_compressed(output/(name+'.npz'),native=native,direct=actual)
            frames=min(len(native),len(actual))
            delta=np.abs(native[:frames]-actual[:frames]);bad=np.argwhere(native[:frames]!=actual[:frames])
            report[name]=dict(native_frames=len(native)-1,direct_frames=len(actual)-1,
                exact=np.array_equal(native,actual),max_abs=float(delta.max()),
                body_channels_exact=np.array_equal(native[:,:112],actual[:,:112]),
                reward_max_abs=float(np.max(np.abs(np.asarray(rewards,dtype=np.float32)-np.asarray(direct[name]['rewards'],dtype=np.float32)))) if len(rewards)==len(direct[name]['rewards']) else None,
                unequal_values=len(bad),first_differences=[dict(frame=int(f),channel=int(c),native=float(native[f,c]),direct=float(actual[f,c])) for f,c in bad[:12]])
    (output/'source_hashes.json').write_text(json.dumps({name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['fast_scene.cjs','assets/plain_physics.cjs','assets/flash_geometry.json','transpile_physics.py']},indent=2),encoding='utf-8')
    (output/'parity.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(cases=len(report),frames=sum(v['native_frames'] for v in report.values()),
        same_length=all(v['native_frames']==v['direct_frames'] for v in report.values()),
        body_channels_exact=all(v['body_channels_exact'] for v in report.values()),
        max_abs=max(v['max_abs'] for v in report.values()),
        reward_max_abs=max(v['reward_max_abs'] for v in report.values() if v['reward_max_abs'] is not None)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);validate(p.parse_args().output)
