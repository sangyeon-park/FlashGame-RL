"""Print the resolved model/config and measure throughput; never optimize weights."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.state import FEATURES,LOW,HIGH,MIRROR_ACTIONS,MIRROR_X_INDICES,MIRROR_SIGN_INDICES
from games.pikachu_volleyball.fetch import verify_assets,verify_duckll_assets
from models.registry import build_model
from runtime.paths import PROJECT_ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-envs',type=int,default=32)
    parser.add_argument('--steps',type=int,default=256)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if min(args.num_envs,args.steps)<1:parser.error('sizes must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(1)
    config=PPOConfig(observation_dim=36,action_dim=18,hidden_size=128,num_envs=args.num_envs,
                     num_steps=128,num_minibatches=4,update_epochs=4)
    config.validate()
    env_config=PikachuConfig()
    env_config.validate()
    model=build_model(config.to_dict())
    before={k:v.clone() for k,v in model.state_dict().items()}
    output=args.output or PROJECT_ROOT/'measurements'/f'pikachu_preflight_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True,exist_ok=False)
    import flashgame_rl
    env=flashgame_rl.make_tensor_env('pikachu-volleyball',args.num_envs,config=env_config,seed=1)
    rows=[]
    try:
        env.update_training_policy(model,iteration=0)
        obs=env.reset(seed=1)
        start=time.perf_counter()
        rng=np.random.default_rng(11)
        for step in range(args.steps):
            outcome=env.step(torch.from_numpy(rng.integers(18,size=args.num_envs)))
            if not torch.isfinite(outcome.obs).all():raise RuntimeError('Nonfinite observation')
            for i in torch.nonzero(outcome.terminated).flatten().tolist():
                rows.append(dict(frames=int(outcome.episode_frames[i]),reward=float(outcome.rewards[i]),
                                 timeout=bool(outcome.task_timeouts[i])))
        elapsed=time.perf_counter()-start
        node_version=subprocess.check_output([env.runtime.process.args[0],'--version'],text=True).strip()
        process=env.runtime.process
    finally:env.close()
    if any(not torch.equal(before[k],v) for k,v in model.state_dict().items()):
        raise RuntimeError('Preflight changed model weights')
    report=dict(ready=True,training_started=False,optimizer_steps=0,
        config=config.to_dict(),env_config=env_config.to_dict(),model=str(model),
        model_diagram='36 -> Linear(128) -> ReLU -> Linear(128) -> ReLU -> {policy logits(18), value(1)}',
        parameters=sum(p.numel() for p in model.parameters()),
        features=list(FEATURES),normalization=dict(formula='2*(x-low)/(high-low)-1; no clipping; side unchanged',
                                                   low=LOW.tolist(),high=HIGH.tolist()),
        policy_coordinates=dict(frame=env_config.policy_frame,physical_side_encoding=dict(left=-1,right=1),
            right_x_indices=MIRROR_X_INDICES.tolist(),right_negated_indices=MIRROR_SIGN_INDICES.tolist(),
            mirror_actions=MIRROR_ACTIONS.tolist(),physics='unchanged upstream world coordinates'),
        upstream=verify_assets(),duckll=verify_duckll_assets(),
        python=platform.python_version(),torch=torch.__version__,node=node_version,
        random_action_benchmark=dict(num_envs=args.num_envs,joint_steps=args.steps,
            learner_transitions=args.steps*args.num_envs,elapsed_seconds=elapsed,
            learner_transitions_per_second=args.steps*args.num_envs/elapsed,
            scope='Random learner actions versus untrained frozen policies/builtin mixture; excludes PPO updates and evaluation',
            finished_rallies=rows),node_process_closed=process.poll() is not None)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'startup_summary.txt').write_text(str(model)+'\n'+json.dumps(
        dict(config=config.to_dict(),env_config=env_config.to_dict()),indent=2),encoding='utf-8')
    print(report['model_diagram'])
    print(json.dumps({k:v for k,v in report.items() if k in ('ready','training_started','optimizer_steps',
          'config','env_config','parameters','node_process_closed')},indent=2))
    print(f"Random rollout: {report['random_action_benchmark']['learner_transitions_per_second']:.0f} transitions/s")
    print(f'Report: {output / "report.json"}')


if __name__=='__main__':main()
