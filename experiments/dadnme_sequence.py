"""Validated Dad n Me PPO -> PQN campaign; PQN starts only after PPO completes."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)


def prepare(backend='native',total=29999104,*,smoke=False):
    from envs.dadnme.config import DadConfig
    source=ROOT/'measurements/clop_web_speed2_20261031_173011/manifest.json'
    reference=json.loads(source.read_text(encoding='utf-8'))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    label=('smoke_' if smoke else '')+backend+'_'+stamp
    group=ROOT/'measurements'/('dadnme_'+label)
    config=DadConfig(backend=backend,workers=1 if backend=='cuda' else 6)
    if smoke:
        from dataclasses import replace
        config=replace(config,eval_episodes=1,eval_max_steps=128)
    jobs=[]
    for old in reference['jobs']:
        c=dict(old['config']);c['eval_interval']=1000
        jobs.append(dict(algorithm=old['algorithm'],config=c,
                         output=str(ROOT/'runs/dadnme'/(old['algorithm']+'_'+label))))
    manifest=dict(group=str(group),source=str(ROOT),total_timesteps=total,env_config=config.to_dict(),jobs=jobs,
                  hyperparameter_source=str(source),note='Same QWOP-best learner settings; evaluation every 1000 updates. Separate fresh PPO and PQN runs; 36 actions include neutral direction.')
    path=group/'manifest.json';write(path,manifest);return path


def child(manifest,index):
    import torch
    from configs.schema import PPOConfig,PQNConfig
    from envs.dadnme.config import DadConfig
    from training.extensions import train
    m=json.loads(Path(manifest).read_text(encoding='utf-8'));j=m['jobs'][index]
    torch.set_num_threads(1)
    c=(PPOConfig if j['algorithm']=='ppo' else PQNConfig)(**j['config'])
    return train(c,DadConfig(**m['env_config']),m['total_timesteps'],Path(j['output']),'cuda',init_from=j.get('init_from'))


def supervise(manifest):
    manifest=Path(manifest).resolve();m=json.loads(manifest.read_text(encoding='utf-8'));group=Path(m['group'])
    # One supervisor per manifest. Preserve the file as evidence if a previous process died.
    lock=group/'supervisor.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    try:
        for i,j in enumerate(m['jobs']):
            write(group/'queue_status.json',dict(state='running',pid=os.getpid(),current=j['algorithm'],index=i))
            with (group/(j['algorithm']+'.stdout.log')).open('wb') as out,(group/(j['algorithm']+'.stderr.log')).open('wb') as err:
                p=subprocess.Popen([sys.executable,'-m','experiments.dadnme_sequence','--manifest',str(manifest),'--child',str(i)],
                    cwd=m['source'],stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                write(group/'child.json',dict(pid=p.pid,algorithm=j['algorithm']))
                code=p.wait()
            status_path=Path(j['output'])/'status.json'
            status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
            if code!=0 or status.get('state')!='completed' or status.get('global_step')!=m['total_timesteps'] or not (Path(j['output'])/'final.pt').exists():
                write(group/'queue_status.json',dict(state='failed',pid=os.getpid(),algorithm=j['algorithm'],exit_code=code,successor_started=False));return 1
        write(group/'queue_status.json',dict(state='completed',pid=os.getpid()));return 0
    except BaseException as error:
        write(group/'queue_status.json',dict(state='failed',pid=os.getpid(),error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path);p.add_argument('--child',type=int)
    p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--backend',choices=('cpu','native','cuda'),default='native');p.add_argument('--total-timesteps',type=int,default=29999104)
    a=p.parse_args()
    if a.prepare:print(prepare(a.backend,a.total_timesteps,smoke=a.smoke))
    elif a.manifest is None:p.error('--manifest or --prepare is required')
    elif a.child is not None:child(a.manifest,a.child)
    else:sys.exit(supervise(a.manifest))
