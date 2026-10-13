"""Compare migrated simulators/model initialization to captured original behavior."""
from pathlib import Path
import json
import statistics
import time
import sys
import numpy as np
import torch
from algorithms.registry import make_algorithm
from configs.schema import PQNConfig,PPOConfig
from configs.off_policy import SACConfig,FastConfig
from envs.registry import make_tensor_env
from runtime.paths import PROJECT_ROOT
sys.path.insert(0,str(PROJECT_ROOT if (PROJECT_ROOT/'RL/__init__.py').exists() else PROJECT_ROOT/'archive/legacy'))


def main():
    torch.set_num_threads(1)
    folder=PROJECT_ROOT/'docs/migration/baseline'
    timings=json.loads((folder/'timings.json').read_text(encoding='utf8'));report={}
    for game in timings:
        trace=np.load(folder/f'{game}.npz');cfg=timings[game]['env_config']
        torch.manual_seed(1234);env=make_tensor_env(game,4,config=cfg)
        try:
            np.testing.assert_array_equal(env.reset().numpy(),trace['initial'])
            for i,action in enumerate(trace['actions']):
                result=env.step(action)
                for key in ('obs','rewards','terminated','truncated','episode_frames','episode_returns','episode_score'):
                    np.testing.assert_array_equal(getattr(result,key).cpu().numpy(),trace[key][i],err_msg=f'{game} {key} frame {i}')
        finally:env.close()
        n=timings[game]['num_envs'];steps=timings[game]['steps'];times=[];original_times=[]
        # Re-measure reference and migrated code interleaved in the same idle
        # process; the recorded historic median can be biased by system load.
        from RL.config import EnvConfig as OriginalConfig
        from RL.env import VectorStorkEnv
        from RL.struggling import VectorStrugglingEnv
        from RL.qwop import VectorQWOPEnv
        cls={'walk-the-stork':VectorStorkEnv,'struggling':VectorStrugglingEnv,'qwop':VectorQWOPEnv}[game]
        torch.manual_seed(42);reference=cls(n,OriginalConfig(**cfg),'cpu');reference.reset()
        torch.manual_seed(42);env=make_tensor_env(game,n,config=cfg);env.reset();action=torch.ones(n,dtype=torch.long)
        try:
            for _ in range(20):env.step(action);reference.step(action)
            for repeat in range(5):
                pair=[(reference,original_times),(env,times)] if repeat%2==0 else [(env,times),(reference,original_times)]
                for candidate,destination in pair:
                    started=time.perf_counter()
                    for _ in range(steps):candidate.step(action)
                    destination.append(time.perf_counter()-started)
        finally:
            env.close()
            if hasattr(reference,'close'):reference.close()
        old=statistics.median(original_times);new=statistics.median(times)
        report[game]=dict(trace='400-frame exact comparison passed',seconds=times,original_seconds=original_times,original_median=old,new_median=new,ratio=new/old)
        print(game,report[game],flush=True)
    saved=torch.load(folder/'initial_models.pt',weights_only=False)
    for name,row in saved.items():
        cfg={'pqn':PQNConfig,'ppo':PPOConfig,'sac':SACConfig,'flashsac_discrete':FastConfig,'fasttd3_keys':FastConfig}[name](**row['config'])
        torch.manual_seed(13);agent=make_algorithm(cfg)
        model=agent.model if hasattr(agent,'model') else agent.actor
        assert model.state_dict().keys()==row['state_dict'].keys(),name
        for key,value in model.state_dict().items():torch.testing.assert_close(value,row['state_dict'][key],rtol=0,atol=0,msg=name+' '+key)
    report['initial_models']='All five algorithms match original state_dict exactly'
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path,default=PROJECT_ROOT/'docs/migration/baseline_comparison.json')
    destination=parser.parse_args().report
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report['initial_models'],flush=True)


if __name__=='__main__':main()
