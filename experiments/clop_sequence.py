"""Fresh, quiet CLOP PPO then PQN campaign; successor requires successful exit."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)


def child(manifest,index):
    import torch
    from configs.schema import PPOConfig,PQNConfig
    from envs.clop.config import ClopConfig
    from training.extensions import train
    m=json.loads(Path(manifest).read_text(encoding='utf-8'));j=m['jobs'][index]
    torch.set_num_threads(1)
    c=(PPOConfig if index==0 else PQNConfig)(**j['config'])
    return train(c,ClopConfig(**m['env_config']),m['total_timesteps'],Path(j['output']),'cuda')


def supervise(manifest):
    m=json.loads(Path(manifest).read_text(encoding='utf-8'));group=Path(m['group'])
    write(group/'queue_status.json',dict(state='running',pid=os.getpid(),current='ppo'))
    for i,j in enumerate(m['jobs']):
        write(group/'queue_status.json',dict(state='running',pid=os.getpid(),current=j['algorithm'],index=i))
        with (group/(j['algorithm']+'.stdout.log')).open('wb') as out,(group/(j['algorithm']+'.stderr.log')).open('wb') as err:
            p=subprocess.Popen([sys.executable,'-m','experiments.clop_sequence','--manifest',str(manifest),'--child',str(i)],cwd=m['source'],stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            write(group/'child.json',dict(pid=p.pid,algorithm=j['algorithm']))
            code=p.wait()
        status_path=Path(j['output'])/'status.json'
        status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
        if code!=0 or status.get('state')!='completed' or status.get('global_step')!=m['total_timesteps'] or not (Path(j['output'])/'final.pt').exists():
            write(group/'queue_status.json',dict(state='failed',algorithm=j['algorithm'],exit_code=code,successor_started=False));return 1
    write(group/'queue_status.json',dict(state='completed',pid=os.getpid()));return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--child',type=int);a=p.parse_args()
    if a.child is not None:child(a.manifest,a.child)
    else:sys.exit(supervise(a.manifest))
