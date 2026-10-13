"""Capture original simulator and model behavior for the structural migration."""
from pathlib import Path
import json
import statistics
import sys
import time
from dataclasses import replace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL_ROOT=ROOT if (ROOT/'RL/__init__.py').exists() else ROOT/'archive/legacy'
sys.path.insert(0,str(ORIGINAL_ROOT))
from RL.config import EnvConfig,PQNConfig,PPOConfig
from RL.env import VectorStorkEnv
from RL.struggling import VectorStrugglingEnv
from RL.qwop import VectorQWOPEnv
from RL.agent import PQNAgent
from RL.ppo_agent import PPOAgent
from RL.sac import SACAgent,SACConfig
from RL.fast_offpolicy import FastConfig,FlashAgent,TD3Agent


def main():
    torch.set_num_threads(1)
    out=ROOT/'docs/migration/baseline';out.mkdir(parents=True,exist_ok=True)
    if (out/'timings.json').exists():raise RuntimeError('Original baseline already captured; refusing to overwrite it')
    timings={};traces={}
    for game,cls,actions in [('walk-the-stork',VectorStorkEnv,3),('struggling',VectorStrugglingEnv,2),('qwop',VectorQWOPEnv,16)]:
        cfg=EnvConfig(**json.loads((ORIGINAL_ROOT/'RL/approved_env.json').read_text()),game=game)
        if game=='qwop':
            cfg=EnvConfig(**json.loads((ORIGINAL_ROOT/'RL/qwop_env.json').read_text()))
            cfg=replace(cfg,qwop_workers=1,qwop_worker_mode='thread')
        torch.manual_seed(1234);env=cls(4,cfg,'cpu');rng=np.random.default_rng(777)
        initial=env.reset().numpy().copy();rows={key:[] for key in ['obs','rewards','terminated','truncated','episode_frames','episode_returns','episode_score']}
        schedule=rng.integers(0,actions,(400,4))
        try:
            for action in schedule:
                result=env.step(torch.as_tensor(action))
                for key in rows:rows[key].append(getattr(result,key).cpu().numpy().copy())
            np.savez_compressed(out/f'{game}.npz',initial=initial,actions=schedule,**{key:np.stack(values) for key,values in rows.items()})
        finally:env.close() if hasattr(env,'close') else None
        # Identical batch/work budget is repeated, with warmup outside the timer.
        torch.manual_seed(42);env=cls(128 if game!='qwop' else 16,cfg,'cpu');n=env.num_envs
        action=torch.ones(n,dtype=torch.long);steps=500 if game!='qwop' else 100;times=[]
        try:
            env.reset()
            for _ in range(20):env.step(action)
            for _ in range(3):
                started=time.perf_counter()
                for _ in range(steps):env.step(action)
                times.append(time.perf_counter()-started)
        finally:env.close() if hasattr(env,'close') else None
        timings[game]=dict(num_envs=n,steps=steps,seconds=times,median_seconds=statistics.median(times),env_config=cfg.to_dict())
        print('Captured',game,flush=True)
    configs={
        'pqn':PQNConfig(hidden_size=16,num_envs=2,num_steps=4,num_minibatches=2),
        'ppo':PPOConfig(hidden_size=16,num_envs=2,num_steps=4,num_minibatches=2),
        'sac':SACConfig(hidden_size=16,num_envs=2,batch_size=4),
        'flashsac_discrete':FastConfig(actor_hidden=16,critic_hidden=16,num_envs=2,batch_size=4),
        'fasttd3_keys':FastConfig.td3(actor_hidden=16,critic_hidden=16,num_envs=2,batch_size=4)}
    builders={'pqn':PQNAgent,'ppo':PPOAgent,'sac':SACAgent,'flashsac_discrete':FlashAgent,'fasttd3_keys':TD3Agent}
    models={}
    for name,config in configs.items():
        torch.manual_seed(13);agent=builders[name](config,'cpu')
        model=agent.model if hasattr(agent,'model') else agent.actor
        models[name]=dict(config=config.to_dict(),state_dict=model.state_dict())
    torch.save(models,out/'initial_models.pt')
    (out/'timings.json').write_text(json.dumps(timings,indent=2),encoding='utf8')
    print('Captured five algorithm initial models',flush=True)


if __name__=='__main__':main()
