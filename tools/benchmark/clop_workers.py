"""Fixed-tape worker scaling and contemporary QWOP reference."""
import json,os,time,argparse
from pathlib import Path
import numpy as np
import torch
from envs.registry import make_tensor_env

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
 tape=np.random.default_rng(971).integers(0,16,(136,128),dtype=np.int64)
 report=dict(num_envs=128,warmup=8,timed_batches=128,repeats=3,rows=[])
 cases=[('clop',6),('clop',8),('clop',12),('qwop',6)]
 for rep in range(3):
  for game,workers in cases[rep:]+cases[:rep]:
   os.environ['CLOP_SWEEP_OPT']='2'
   if game=='clop':env=make_tensor_env(game,128,backend='direct',workers=workers)
   else:
    from configs.schema import EnvConfig
    c=json.loads(Path('runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2/config.json').read_text(encoding='utf-8'))
    env=make_tensor_env(game,128,config=EnvConfig(**c['env_config']))
   try:
    env.reset()
    for a in tape[:8]:env.step(a)
    t=time.perf_counter()
    for a in tape[8:]:env.step(a)
    s=time.perf_counter()-t;r=dict(game=game,workers=workers,rep=rep,seconds=s,fps=16384/s);report['rows'].append(r);print(json.dumps(r),flush=True)
    (out/'report.json').write_text(json.dumps(report,indent=2))
   finally:env.close()
 report['passed']=True;report['summary']={f'{game}_{workers}':float(np.median([r['fps']for r in report['rows']if(r['game'],r['workers'])==(game,workers)]))for game,workers in cases};(out/'report.json').write_text(json.dumps(report,indent=2));print(report['summary'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
