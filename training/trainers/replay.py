"""Common replay entry point over preserved SAC/Flash/TD3 update loops."""
from pathlib import Path
import torch
from runtime.memory import MemoryGate,write
from runtime.snapshot import source_hashes
from algorithms.registry import validate_combination


def train(config,env_config,output,device='cpu',*,model_name=None,progress_interval=10.,show_progress=True):
    validate_combination(config.algorithm,env_config.game)
    config.validate();env_config.validate();env_config.validate_training_objective(config)
    torch.set_num_threads(1);device=torch.device(device);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('A new replay run requires an empty output directory')
    support=output/'run_support';support.mkdir(parents=True,exist_ok=True)
    group=support/'supervisor';group.mkdir()
    resolved=dict(config=config.to_dict(),env_config=env_config.to_dict(),model_name=model_name,
                  game=env_config.game,task=env_config.qwop_reward_mode,initialization='from_scratch_only',
                  source_sha256=source_hashes(),device=str(device))
    if env_config.humanoid_reward: resolved['reward_definition']=env_config.qwop_run_reward_definition
    write(output/'config.json',resolved);write(support/'resolved_config.json',resolved)
    print('Run directory:',output.resolve(),flush=True)
    print('Resolved hyperparameters:',config.to_dict(),flush=True)
    print('Resolved environment:',env_config.to_dict(),flush=True)
    gate=MemoryGate(support/'memory_gate.json')
    manifest=dict(group=str(group),jobs=[dict(output=str(output),device=str(device),env_config=env_config.to_dict())],
                  progress_interval=progress_interval,show_progress=show_progress)
    try:
        if config.algorithm=='sac':
            from training.trainers.sac import run_phase
            result=run_phase(manifest,config,env_config,device,gate,preflight=False)
        else:
            from training.trainers.off_policy import run_phase
            result=run_phase(manifest,config,env_config,device,gate,False)
    except BaseException as error:
        failed=dict(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',algorithm=config.algorithm,error=repr(error))
        write(output/'status.json',failed);write(output/'results.json',failed)
        raise
    write(output/'results.json',result)
    return result
