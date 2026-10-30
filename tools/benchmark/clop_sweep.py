"""Alternating full-batch benchmark of equivalent static-pair elimination."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from envs.registry import make_tensor_env

def run(output):
 output=Path(output);output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1)
 tape=np.random.default_rng(971).integers(0,16,(136,128),dtype=np.int64);report=dict(num_envs=128,workers=6,warmup=8,steps=128,repeats=3,rows=[])
 for rep in range(3):
  for opt in ([False,True]if rep%2==0 else[True,False]):
   os.environ['CLOP_SWEEP_OPT']='1'if opt else'0';env=make_tensor_env('clop',128,backend='direct',workers=6)
   try:
    env.reset()
    for a in tape[:8]:env.step(a)
    start=time.perf_counter()
    for a in tape[8:]:r=env.step(a)
    elapsed=time.perf_counter()-start
    row=dict(optimized=opt,repetition=rep,seconds=elapsed,fps=128*128/elapsed)
    report['rows'].append(row);print(json.dumps(row),flush=True)
    (output/'report.json').write_text(json.dumps(report,indent=2))
   finally:env.close()
 report['summary']={str(opt):float(np.median([r['fps']for r in report['rows']if r['optimized']==opt]))for opt in[False,True]};report['passed']=True
 (output/'report.json').write_text(json.dumps(report,indent=2));print(report['summary'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
