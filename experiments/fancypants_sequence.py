"""Fancy Pants PPO campaign with the learner settings of the validated Dad n Me / QWOP-best PPO run."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'measurements/dadnme_native_20261101_132522/manifest.json'


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)


def prepare(total=29999104,*,workers=6,algorithms=('ppo',),smoke=False,model=None,reward_mode=None,seed=None,gamma=None,intrinsic=None,intrinsic_coef=None):
    from envs.fancypants.config import FancyConfig
    reference=json.loads(REFERENCE.read_text(encoding='utf-8'))
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    label=('smoke_' if smoke else '')+stamp
    group=ROOT/'measurements'/('fancypants_'+label)
    config=FancyConfig(workers=workers)
    if reward_mode:
        config=replace(config,reward_mode=reward_mode)
    if smoke:
        config=replace(config,eval_episodes=1,eval_max_steps=128)
    jobs=[]
    for old in reference['jobs']:
        if old['algorithm'] not in algorithms:
            continue
        c=dict(old['config'])
        if model:
            c['model']=model
        if seed is not None:
            c['seed']=seed
        if gamma is not None:
            c['gamma']=gamma
        if intrinsic:
            c.update(intrinsic=intrinsic,intrinsic_coef=intrinsic_coef)
        if smoke:
            c.update(num_envs=8,num_steps=16,num_minibatches=4,eval_interval=2)
        name=old['algorithm']+('_'+model if model else '')+('_'+reward_mode if reward_mode else '')+('_'+intrinsic if intrinsic else '')
        jobs.append(dict(algorithm=old['algorithm'],config=c,output=str(ROOT/'runs/fancypants'/(name+'_'+label))))
    manifest=dict(group=str(group),source=str(ROOT),total_timesteps=total,env_config=config.to_dict(),jobs=jobs,
                  hyperparameter_source=str(REFERENCE),
                  note='Same learner settings as the Dad n Me PPO/PQN runs (evaluation every 1000 updates); 18 actions = '
                       '{none,left,right} x {none,up,down} x {none,jump}.')
    path=group/'manifest.json';write(path,manifest);return path


def child(manifest,index):
    import torch
    from configs.schema import PPOConfig,PQNConfig
    from envs.fancypants.config import FancyConfig
    from training.extensions import train
    m=json.loads(Path(manifest).read_text(encoding='utf-8'));j=m['jobs'][index]
    torch.set_num_threads(1)
    c=(PPOConfig if j['algorithm']=='ppo' else PQNConfig)(**j['config'])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    return train(c,FancyConfig(**m['env_config']),m['total_timesteps'],Path(j['output']),device,init_from=j.get('init_from'))


def supervise(manifest):
    manifest=Path(manifest).resolve();m=json.loads(manifest.read_text(encoding='utf-8'));group=Path(m['group'])
    lock=group/'supervisor.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    try:
        for i,j in enumerate(m['jobs']):
            write(group/'queue_status.json',dict(state='running',pid=os.getpid(),current=j['algorithm'],index=i))
            with (group/(j['algorithm']+'.stdout.log')).open('wb') as out,(group/(j['algorithm']+'.stderr.log')).open('wb') as err:
                p=subprocess.Popen([sys.executable,'-m','experiments.fancypants_sequence','--manifest',str(manifest),'--child',str(i)],
                    cwd=m['source'],stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                write(group/'child.json',dict(pid=p.pid,algorithm=j['algorithm']))
                code=p.wait()
            status_path=Path(j['output'])/'status.json'
            status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
            if code!=0 or status.get('state')!='completed' or status.get('global_step')!=m['total_timesteps'] or not (Path(j['output'])/'final.pt').exists():
                write(group/'queue_status.json',dict(state='failed',pid=os.getpid(),algorithm=j['algorithm'],exit_code=code));return 1
        write(group/'queue_status.json',dict(state='completed',pid=os.getpid()));return 0
    except BaseException as error:
        write(group/'queue_status.json',dict(state='failed',pid=os.getpid(),error=repr(error)));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path);p.add_argument('--child',type=int)
    p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--workers',type=int,default=6);p.add_argument('--algorithms',default='ppo')
    p.add_argument('--total-timesteps',type=int,default=29999104)
    p.add_argument('--model',help='registered model name (default: the reference config, mlp)')
    p.add_argument('--reward-mode',choices=('route','explore','route_explore','route_count'),help='FancyConfig.reward_mode (default: route)')
    p.add_argument('--seed',type=int,help='learner seed (default: the reference config, 2)')
    p.add_argument('--gamma',type=float,help='discount (default: the reference config, 0.99)')
    p.add_argument('--intrinsic',choices=('rnd','icm','icm_ln'),help='exploration bonus (algorithms/intrinsic.py)')
    p.add_argument('--intrinsic-coef',type=float,default=0.005,help='bonus weight after normalization by its running std')
    a=p.parse_args()
    if a.prepare:print(prepare(a.total_timesteps,workers=a.workers,algorithms=tuple(a.algorithms.split(',')),smoke=a.smoke,model=a.model,reward_mode=a.reward_mode,seed=a.seed,gamma=a.gamma,intrinsic=a.intrinsic,intrinsic_coef=a.intrinsic_coef))
    elif a.manifest is None:p.error('--manifest or --prepare is required')
    elif a.child is not None:child(a.manifest,a.child)
    else:sys.exit(supervise(a.manifest))
