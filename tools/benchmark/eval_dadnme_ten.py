"""Freeze PPO best, evaluate ten explicit seeds, export the fastest successful replay.

With --sample N the policy samples its actions (fixed torch seed) on N seeds instead of argmax, and the
exported replay is the successful episode with the most effective combo families (then the fastest).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from envs.dadnme.config import DadConfig
from envs.dadnme.env import DadBatch
from models.mlp import build_model


def main():
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser()
    p.add_argument('--policy',type=Path,default=root/'runs/dadnme/ppo_native_20261101_132522/best.pt')
    p.add_argument('--output',type=Path,default=root/'measurements/dadnme_best_ten_20261101')
    p.add_argument('--global-step',type=int,default=28672000,help='expected checkpoint step')
    p.add_argument('--sample',type=int,default=0,help='sample actions on this many seeds instead of argmax on ten')
    p.add_argument('--torch-seed',type=int,default=0)
    p.add_argument('--pick',choices=('fastest','variety'),help='replay to export (default: variety when sampling, else fastest)')
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(exist_ok=False)
    source=a.policy.resolve();shutil.copy2(source,out/'policy.pt')
    ckpt=torch.load(out/'policy.pt',map_location='cpu',weights_only=False)
    assert ckpt['global_step']==a.global_step and (a.sample or ckpt['eval']['clear_rate']==1)
    model=build_model(ckpt['config']).eval();model.load_state_dict(ckpt['model_state_dict'])
    config=DadConfig(**ckpt['env_config']);n=a.sample or 10;seeds=list(range(10001,10001+n))
    env=DadBatch(config,n,'cpu',autoreset=False);generator=torch.Generator().manual_seed(a.torch_seed)
    actions=[[] for _ in seeds];returns=np.zeros(n);rows=[None]*n;active=np.ones(n,bool);started=time.perf_counter()
    try:
        obs=env.reset(options={'seeds':seeds})
        initial_frames=[f for w in env.workers for f in w.frame_counts]
        with torch.inference_mode():
            for step in range(config.eval_max_steps):
                logits=model(obs)
                chosen=torch.multinomial(torch.softmax(logits,-1),1,generator=generator)[:,0] if a.sample else logits.argmax(-1)
                for i in np.flatnonzero(active):actions[i].append(int(chosen[i]))
                result=env.step(chosen,active_mask=torch.from_numpy(active))
                returns+=result.rewards.numpy()*active
                done=(result.terminated|result.truncated).numpy()&active
                frames=[f for w in env.workers for f in w.frame_counts]
                for i in np.flatnonzero(done):
                    elapsed_frames=frames[i]-initial_frames[i]
                    rows[i]=dict(seed=seeds[i],steps=len(actions[i]),control_frames=elapsed_frames,game_seconds=elapsed_frames/45,
                                 success=bool(result.episode_success[i]),kills=float(result.episode_score[i]),
                                 checkpoint=float(result.episode_distance[i]),ep_return=float(returns[i]),
                                 terminated=bool(result.terminated[i]),truncated=bool(result.truncated[i]))
                    if getattr(result,'combo_counts',None) is not None:
                        c=result.combo_counts[i].double();q=c[c>0]/max(1.0,float(c.sum()))
                        rows[i].update(combo_counts=[int(x) for x in c],combo_bonus=float(result.combo_bonus[i]),
                                       combo_effective=float(torch.exp(-(q*q.log()).sum())) if len(q) else 0.0)
                    seed,masks=env.masks(int(i));assert seed==seeds[i]
                    (out/f'episode_{seed}.json').write_text(json.dumps(dict(**rows[i],actions=actions[i],masks=masks)))
                    print(json.dumps(rows[i]),flush=True)
                active&=~done;obs=result.obs
                if not active.any():break
        assert all(r is not None for r in rows)
        successes=[r for r in rows if r['success']];assert successes,'No successful episode to record'
        pick=a.pick or ('variety' if a.sample else 'fastest')
        fastest=(max(successes,key=lambda r:(r.get('combo_effective',0),-r['control_frames'])) if pick=='variety'
                 else min(successes,key=lambda r:r['control_frames']));episode=json.loads((out/f"episode_{fastest['seed']}.json").read_text())
        digest=hashlib.sha256((out/'policy.pt').read_bytes()).hexdigest()
        report=dict(policy=str(source),policy_global_step=ckpt['global_step'],policy_sha256=digest,policy_mode=(f'sampled (torch seed {a.torch_seed}), CPU, batch of {n}; replay = most effective combo families' if a.sample
                    else 'greedy argmax, CPU, batch of 10')+f'; replay pick: {pick}',
                    seeds=seeds,episodes=rows,successes=len(successes),trials=n,clear_rate=len(successes)/n,
                    fastest=fastest,wall_seconds=time.perf_counter()-started,action_repeat=config.action_repeat,max_steps=config.eval_max_steps)
        (out/'evaluation.json').write_text(json.dumps(report,indent=2))
        (out/'masks.json').write_text(json.dumps(episode['masks']));(out/'actions.json').write_text(json.dumps(episode['actions']))
        meta=dict(**fastest,policy_global_step=ckpt['global_step'],policy_sha256=digest,mask_frames=len(episode['masks']))
        (out/'episode.json').write_text(json.dumps(meta,indent=2))
        node=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
        subprocess.run([node,str(root/'games/dadnme/harness.cjs'),str(root/'games/dadnme/assets/DadNMe.swf'),str(out/'replay.swf'),'ruffle',str(fastest['seed']),str(out/'masks.json')],check=True)
        print(json.dumps(report,indent=2),flush=True)
    finally:env.close()


if __name__=='__main__':main()
