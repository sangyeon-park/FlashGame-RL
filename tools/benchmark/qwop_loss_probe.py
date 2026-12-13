"""Read-only gradient diagnosis on a newly collected on-policy probe rollout."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch
from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from envs.qwop.html.env import VectorQWOPEnv
from training.checkpoints import checkpoint_env_config
from training.diagnostics import loss_interference
from training.trainers.on_policy import set_seed


def probe(checkpoint_path, output):
    checkpoint_path=Path(checkpoint_path);output=Path(output)
    if output.exists():raise ValueError('Preserve previous diagnosis output')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    if checkpoint['config']['algorithm']!='ppo':raise ValueError('PPO only')
    c=replace(PPOConfig(**checkpoint['config']),num_envs=16,num_steps=32,num_minibatches=4)
    e=replace(checkpoint_env_config(checkpoint),qwop_backend='chrome',qwop_workers=1,qwop_worker_mode='thread')
    set_seed(431)
    agent=make_algorithm(c,'cpu',game='qwop');agent.model.load_state_dict(checkpoint['model_state_dict']);agent.model.eval()
    before={k:v.clone() for k,v in agent.model.state_dict().items()}
    env=VectorQWOPEnv(c.num_envs,e,'cpu')
    try:
        obs=env.reset()
        with torch.no_grad():
            for _ in range(512):
                actions=agent.model.get_action_and_value(obs)[0];obs=env.step(actions).obs
            for t in range(c.num_steps):
                result=env.step(agent.act(t,obs))
                agent.record_outcomes(t,result.rewards,e.learning_terminated(result.terminated,result.truncated),
                                      result.truncated,result.final_obs,result.transition_frames)
                obs=result.obs
            targets=agent.compute_returns(obs)
        rng=torch.get_rng_state().clone()
        report=loss_interference(agent,targets)
        assert torch.equal(rng,torch.get_rng_state())
        assert all(torch.equal(v,agent.model.state_dict()[k]) for k,v in before.items())
        assert all(p.grad is None for p in agent.model.parameters())
    finally:env.close()
    report.update(checkpoint=str(checkpoint_path.resolve()),checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                  checkpoint_step=checkpoint['global_step'],warmup_physical_frames=512*16,
                  rollout_physical_frames=32*16,probe_seed=431,model_updated=False,optimizer_updated=False,
                  scope='New stochastic on-policy probe rollout from original starts; not the saved training run last rollout. Diagnostic model/optimizer are discarded.')
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(1)
    probe(args.checkpoint,args.output)
