"""Compare initial-track stepping costs, excluding PPO and worker scheduling."""
from runtime.paths import node_executable
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from .build import ROOT
from .runtime import FlashRunner


def benchmark(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    n,warmup,steps=22,200,300
    program='''
const {FlashScene}=require(process.argv[1]);
const n=22,warmup=200,steps=300,scenes=Array.from({length:n},()=>new FlashScene());
let checksum=0;
function tick(){for(let i=0;i<n;i++){
 scenes[i].step(4);let obs=scenes[i].observation();const reward=Math.fround(scenes[i].reward());
 if(scenes[i].ended){scenes[i]=new FlashScene();obs=scenes[i].observation();}
 checksum+=obs[0]+reward;
}}
for(let f=0;f<warmup;f++)tick();
checksum=0;
const start=performance.now();for(let f=0;f<steps;f++)tick();
const seconds=(performance.now()-start)/1000;
process.stdout.write(JSON.stringify({seconds,frames:n*steps,fps:n*steps/seconds,checksum}));
'''
    result=subprocess.run([node_executable() or 'node','-e',program,str(ROOT/'fast_scene.cjs')],capture_output=True,text=True,check=True)
    direct=json.loads(result.stdout)
    runner=FlashRunner(n,autoreset=True,log_dir=output/'benchmark_native')
    checksum=0.
    try:
        for _ in range(warmup):runner.step([4]*n)
        start=time.perf_counter()
        for _ in range(steps):
            obs,_,stats=runner.step([4]*n);checksum+=float(obs[:,0].sum()+stats[:,0].sum())
        seconds=time.perf_counter()-start
    finally:runner.close()
    native=dict(seconds=seconds,frames=n*steps,fps=n*steps/seconds,checksum=checksum)
    report=dict(num_envs=n,warmup_steps=warmup,steps=steps,action=4,
        direct=direct,ruffle=native,speed_ratio=direct['fps']/native['fps'],
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['fast_scene.cjs','assets/plain_physics.cjs','assets/flash_geometry.json']},
        scope='One process, initial-track O episodes with resets, physics + reward + observation. Ruffle includes socket transport; direct runs in process. PPO, observation projection, six-worker scheduling and long-track mechanics excluded. Other training was running concurrently.')
    (output/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);benchmark(p.parse_args().output)
