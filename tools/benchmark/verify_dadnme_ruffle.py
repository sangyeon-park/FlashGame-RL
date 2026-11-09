"""Replay an actual MDP episode in the JS trace engine and original Ruffle renderer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


from games.dadnme.native_runtime import NativeDadRunner
from games.dadnme.runtime import ROOT
from games.dadnme.ruffle_trace import collect
from tools.benchmark.verify_dadnme import bot


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--steps',type=int,default=3000);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    runner=NativeDadRunner(1,autoreset=False);obs=runner.reset([a.seed]);checkpoint=0
    try:
        for t in range(a.steps):
            obs,_,stats=runner.step([bot(obs[0],t)])
            checkpoint=max(checkpoint,float(stats[0,8]))
            if stats[0,1] or stats[0,2]:break
        seed,masks=runner.masks(0)
    finally:runner.close()
    maskfile=a.output/'masks.json';maskfile.write_text(json.dumps(masks),encoding='utf-8')
    node=os.environ.get('FLASHGAME_NODE') or 'node';movie=a.output/'ruffle.swf'
    subprocess.run([node,str(ROOT/'harness.cjs'),str(ROOT/'assets/DadNMe.swf'),str(movie),'ruffle',str(seed),str(maskfile)],check=True)
    # run_engine includes two pre-level frames which emit no state trace.
    target=len(masks)-1
    js=subprocess.run([node,str(ROOT/'run_engine.cjs'),str(movie),str(target+2),str(seed),str(maskfile),'ruffle'],check=True,capture_output=True)
    expected=js.stdout.decode().splitlines()[:target]
    actual,other=collect(movie,target,frame_rate=300,timeout=180)
    (a.output/'js_trace.txt').write_text('\n'.join(expected)+'\n',encoding='utf-8',newline='\n')
    (a.output/'ruffle_trace.txt').write_text('\n'.join(actual)+'\n',encoding='utf-8',newline='\n')
    (a.output/'console.txt').write_text('\n'.join(other),encoding='utf-8')
    result=dict(seed=seed,steps=t+1,trace_frames=target,max_checkpoint=checkpoint,exact=expected==actual,
                swf_sha256=hashlib.sha256((ROOT/'assets/DadNMe.swf').read_bytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
    if expected!=actual:
        for i,(x,y) in enumerate(zip(expected,actual)):
            if x!=y:raise AssertionError(f'Ruffle trace mismatch line {i+1}:\n{x}\n{y}')
        raise AssertionError(f'Trace lengths differ: {len(expected)} != {len(actual)}')


if __name__=='__main__':main()
