"""Disposable four-transition PPO/PQN integration checks, not learning results."""
from dataclasses import replace
import json
from pathlib import Path

import torch

from configs.schema import PPOConfig,PQNConfig
from envs.clop.config import ClopConfig
from training.extensions import train
from runtime.model_hash import model_hash
from algorithms.registry import make_algorithm


def smoke(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    env=ClopConfig(backend='cuda-nape',max_episode_steps=2,eval_max_steps=2,workers=1)
    report={}
    for algorithm,base in [('ppo',PPOConfig()),('pqn',PQNConfig())]:
        config=replace(base,num_envs=2,num_steps=2,num_minibatches=2,update_epochs=1,hidden_size=32,
                       seed=9183,learning_rate=2.5e-4,eval_interval=1000,observation_dim=358,action_dim=16)
        run=output/algorithm
        result=train(config,env,4,run,'cuda')
        checkpoint=torch.load(run/'final.pt',map_location='cpu',weights_only=False)
        metadata=json.loads((run/'config.json').read_text(encoding='utf-8'))
        agent=make_algorithm(config,'cpu',game='clop');agent.model.load_state_dict(checkpoint['model_state_dict'])
        changed=model_hash(agent.model)!=metadata['initial_model_sha256']
        assert result['state']=='completed' and checkpoint['global_step']==4 and changed
        assert checkpoint['environment_training']['backend']=='cuda-nape'
        assert checkpoint['environment_training']['worker_pids']==[]
        assert all(bool(torch.isfinite(p).all()) for p in agent.model.parameters())
        report[algorithm]=dict(passed=True,state=result['state'],transitions=4,updates=1,model_changed=changed,
                               layer_norm=config.layer_norm,checkpoint=str((run/'final.pt').resolve()),
                               scope='fresh smoke-test seed; two-frame evaluation; no gameplay-performance claim')
        (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();smoke(a.output)
