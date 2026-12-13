"""One fresh-only adaptive speed trial, owned by the existing Windows job launcher.

Each next trial is prepared only after its evidence has been reviewed. Completed
trials are immutable; the campaign deadline aborts an owned trial with checkpoint
cleanup rather than starting/resuming a policy implicitly.
"""
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from runtime.paths import PROJECT_ROOT
from runtime.memory import MemoryGate, read, write


def prepare(campaign, key, *, config_changes=None, env_changes=None, rationale='', frames=30_000_000, device='cpu'):
    campaign=Path(campaign).resolve()
    study=read(campaign/'campaign.json')
    if not study or time.time() >= study['deadline_unix']:
        raise ValueError('Missing campaign or expired deadline')
    if device not in ('cpu','cuda'):
        raise ValueError('Speed trial device must be cpu or cuda')
    baseline=Path(study['baseline'])
    original=read(baseline/'config.json')
    from configs.schema import PPOConfig, EnvConfig
    c=replace(PPOConfig(**original['config']),**(config_changes or {}))
    e=replace(EnvConfig(**original['env_config']),**(env_changes or {}))
    from envs.registry import game_definition
    dim,actions=game_definition(e.game).dimensions(e)
    c=replace(c,observation_dim=dim,action_dim=actions)
    c.validate();e.validate();e.validate_training_objective(c)
    if c.algorithm!='ppo':raise ValueError('This fresh pipeline currently owns PPO trials')
    group=campaign/key
    run_date=study.get('run_date','20261015')
    if not isinstance(run_date,str) or len(run_date)!=8 or not run_date.isdigit():
        raise ValueError('run_date must be YYYYMMDD')
    out=PROJECT_ROOT/'runs/qwop'/f'ppo_speed_{run_date}_{key}_seed{c.seed}'
    if group.exists() or out.exists():raise ValueError('Refusing duplicate trial or output')
    support=out/'run_support';support.mkdir(parents=True)
    group.mkdir()
    from runtime.snapshot import freeze_sources
    source=support/'source'
    hashes=freeze_sources(source)
    job=dict(key=key,algorithm='ppo',config=c.to_dict(),env_config=e.to_dict(),
             requested_total_timesteps=frames,output=str(out),source_root=str(source),
             device=device,baseline_episodes=100,physical_rollout=c.num_steps*e.qwop_action_repeat,
             source_sha256=hashes,rationale=rationale,config_changes=config_changes or {},env_changes=env_changes or {})
    manifest=dict(speed_study=True,group=str(group),project_root=str(PROJECT_ROOT),
                  campaign=str(campaign),deadline_unix=study['deadline_unix'],
                  baseline=str(baseline),jobs=[job],fresh_only=True)
    write(support/'experiment.json',job);write(group/'manifest.json',manifest)
    return group/'manifest.json'


def pipeline(manifest):
    import torch
    from configs.schema import PPOConfig,EnvConfig
    from algorithms.registry import make_algorithm
    from training.summary import model_diagram
    from training.trainers.on_policy import train,set_seed
    from games.qwop.html.runtimes.chrome import ChromeRuntime
    from envs.qwop.html.backends import VectorProcessQWOPEnv
    if not manifest.get('fresh_only') or any(k in manifest for k in ('resume','source_best','model_initialization')):
        raise ValueError('From scratch only')
    job=manifest['jobs'][0]
    if any(k in job for k in ('resume','source_best','model_initialization')):
        raise ValueError('Checkpoint/model input forbidden')
    group=Path(manifest['group']);out=Path(job['output'])
    c=PPOConfig(**job['config']);e=EnvConfig(**job['env_config'])
    device=job.get('device','cpu')
    if device not in ('cpu','cuda') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested trial device is unavailable')
    c.validate();e.validate();e.validate_training_objective(c)
    torch.set_num_threads(1)
    set_seed(c.seed)
    agent=make_algorithm(c,device,game=e.game)
    digest=hashlib.sha256()
    for name,value in agent.model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    initial=digest.hexdigest()
    resolved=dict(config=c.to_dict(),env_config=e.to_dict(),diagram=model_diagram(agent.model,e),
                  parameter_count=sum(p.numel() for p in agent.model.parameters()),
                  initial_model_sha256=initial,initialization='fresh model and optimizer, no checkpoint input',
                  deadline_unix=manifest['deadline_unix'],device=device)
    write(out/'run_support/resolved_config.json',resolved)
    print(resolved['diagram']+'\n'+json.dumps(resolved,indent=2),flush=True)
    del agent;gc.collect()
    gate=MemoryGate(out/'run_support/memory_gate.json')
    original_eval=ChromeRuntime.eval;original_dispatch=VectorProcessQWOPEnv._dispatch
    def check_deadline():
        if time.time() >= manifest['deadline_unix']:
            raise KeyboardInterrupt('Campaign 10-hour deadline reached')
        gate.wait()
    def guarded_eval(runtime,code):check_deadline();return original_eval(runtime,code)
    def guarded_dispatch(runtime,command):check_deadline();return original_dispatch(runtime,command)
    ChromeRuntime.eval=guarded_eval;VectorProcessQWOPEnv._dispatch=guarded_dispatch
    try:
        check_deadline()
        write(group/'study_status.json',dict(state='preflight',worker_pid=os.getpid()))
        probe_path=group/'discarded_preflight'
        probe=train(c,e,c.batch_size*4,probe_path,'calibration',device,baseline_episodes=1,show_progress=False)
        if probe['state']!='completed':raise RuntimeError('Fresh preflight did not complete')
        preflight_initial=read(probe_path/'config.json')['initial_model_sha256']
        if preflight_initial!=initial:raise RuntimeError('Preview/preflight initialization mismatch')
        write(group/'preflight.json',dict(state='passed',global_step=probe['global_step'],
              discarded_model_and_optimizer=True,initial_model_sha256=initial))
        del probe;gc.collect()
        check_deadline()
        write(group/'study_status.json',dict(state='training',worker_pid=os.getpid()))
        result=train(c,e,job['requested_total_timesteps'],out,'training',device,
                     baseline_episodes=job['baseline_episodes'],prepared_output=True,
                     timestep_unit='frames',evaluation_frame_interval=409600,
                     plasticity_frame_interval=40960)
        if read(out/'config.json')['initial_model_sha256']!=initial:
            raise RuntimeError('Main run was not initialized from the fresh seed')
        write(group/'study_status.json',dict(state=result['state'],worker_pid=os.getpid(),
              global_step=result['global_step'],best_fast=result.get('best_fast_eval'),
              initial_model_sha256=initial,worker_exit_code=0))
        return 0
    except BaseException as error:
        write(group/'study_status.json',dict(state='failed',worker_pid=os.getpid(),error=repr(error)))
        raise
    finally:
        ChromeRuntime.eval=original_eval;VectorProcessQWOPEnv._dispatch=original_dispatch
