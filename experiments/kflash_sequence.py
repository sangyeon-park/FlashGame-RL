"""PPO/PQN campaign for one Korean flash game (games/kflash) with the learner settings of the validated
Dad n Me / Fancy Pants PPO runs (128 envs, rollout 32, lr 1e-4, 512 MLP, evaluation every 1000 updates).

  python -m experiments.kflash_sequence --game ramen --prepare [--smoke] [--total-timesteps N] [--init-from runs/.../final.pt]
  python -m experiments.kflash_sequence --manifest <group>/manifest.json      (supervisor: runs the jobs in turn)
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'measurements/dadnme_native_20261101_132522/manifest.json'


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def prepare(game, total, *, workers=6, algorithms=('ppo',), smoke=False, seed=None, gamma=None, init_from=None, model=None):
    from envs.kflash.config import KFlashConfig
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    label = ('smoke_' if smoke else '') + ('warm_' if init_from else '') + datetime.now().strftime('%Y%m%d_%H%M%S')
    group = ROOT/'measurements'/f'{game}_{label}'
    from games.kflash.runtime import game_info
    steps = game_info(game)['max_steps']
    config = KFlashConfig(game=game, workers=workers, max_episode_steps=steps, eval_max_steps=steps)
    if smoke:
        config = KFlashConfig(game=game, workers=workers, max_episode_steps=steps, eval_episodes=2, eval_max_steps=64)
    jobs = []
    for old in reference['jobs']:
        if old['algorithm'] not in algorithms:
            continue
        c = dict(old['config'])
        if seed is not None:
            c['seed'] = seed
        if gamma is not None:
            c['gamma'] = gamma
        if model is not None:
            c['model'] = model
        if smoke:
            c.update(num_envs=8, num_steps=16, num_minibatches=4, eval_interval=2)
        jobs.append(dict(algorithm=old['algorithm'], config=c, output=str(ROOT/'runs'/game/f'{old["algorithm"]}_{label}'),
                         **({'init_from': str(Path(init_from).resolve())} if init_from else {})))
    manifest = dict(group=str(group), source=str(ROOT), total_timesteps=total, env_config=config.to_dict(), jobs=jobs,
                    hyperparameter_source=str(REFERENCE),
                    note=f'{game}: same learner settings as the Dad n Me / Fancy Pants runs; actions are mouse macros (games/{game}/game.cjs).')
    path = group/'manifest.json'
    write(path, manifest)
    return path


def child(manifest, index):
    import torch
    from configs.schema import PPOConfig, PQNConfig
    from envs.kflash.config import KFlashConfig
    from training.extensions import train
    m = json.loads(Path(manifest).read_text(encoding='utf-8'))
    j = m['jobs'][index]
    torch.set_num_threads(1)
    c = (PPOConfig if j['algorithm'] == 'ppo' else PQNConfig)(**j['config'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return train(c, KFlashConfig(**m['env_config']), m['total_timesteps'], Path(j['output']), device, init_from=j.get('init_from'))


def supervise(manifest):
    manifest = Path(manifest).resolve()
    m = json.loads(manifest.read_text(encoding='utf-8'))
    group = Path(m['group'])
    lock = group/'supervisor.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    try:
        for i, j in enumerate(m['jobs']):
            write(group/'queue_status.json', dict(state='running', pid=os.getpid(), current=j['algorithm'], index=i))
            with (group/(j['algorithm']+'.stdout.log')).open('wb') as out, (group/(j['algorithm']+'.stderr.log')).open('wb') as err:
                p = subprocess.Popen([sys.executable, '-m', 'experiments.kflash_sequence', '--manifest', str(manifest), '--child', str(i)],
                    cwd=m['source'], stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                write(group/'child.json', dict(pid=p.pid, algorithm=j['algorithm']))
                code = p.wait()
            status_path = Path(j['output'])/'status.json'
            status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
            if code != 0 or status.get('state') != 'completed' or status.get('global_step') != m['total_timesteps'] or not (Path(j['output'])/'final.pt').exists():
                write(group/'queue_status.json', dict(state='failed', pid=os.getpid(), algorithm=j['algorithm'], exit_code=code))
                return 1
        write(group/'queue_status.json', dict(state='completed', pid=os.getpid()))
        return 0
    except BaseException as error:
        write(group/'queue_status.json', dict(state='failed', pid=os.getpid(), error=repr(error)))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--child', type=int)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--game', default='ramen')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--algorithms', default='ppo')
    p.add_argument('--total-timesteps', type=int, default=10240000)
    p.add_argument('--seed', type=int, help='learner seed (default: the reference config, 2)')
    p.add_argument('--gamma', type=float, help='discount (default: the reference config, 0.99)')
    p.add_argument('--init-from', type=Path, help='warm-start policy weights from a checkpoint (fresh optimizer and step count)')
    p.add_argument('--model', help='policy network (default: the reference config, mlp), e.g. jukrim_attention')
    a = p.parse_args()
    if a.prepare:
        print(prepare(a.game, a.total_timesteps, workers=a.workers, algorithms=tuple(a.algorithms.split(',')), smoke=a.smoke,
                      seed=a.seed, gamma=a.gamma, init_from=a.init_from, model=a.model))
    elif a.manifest is None:
        p.error('--manifest or --prepare is required')
    elif a.child is not None:
        child(a.manifest, a.child)
    else:
        sys.exit(supervise(a.manifest))
