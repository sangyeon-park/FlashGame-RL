"""Fresh registered-game PPO trial under runtime.study's bounded process job."""
import json
import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import time

from runtime.model_hash import model_hash


def pipeline(manifest):
    import numpy as np
    import torch
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.registry import resolve_config,make_tensor_env,game_definition
    from models.registry import build_model
    from runtime.memory import MemoryGate,write
    from training.extensions import train
    group=Path(manifest['group'])
    job=manifest['jobs'][0]
    output=Path(job['output'])
    if output.exists():raise RuntimeError('Fresh trial output already exists; refusing resume/overwrite')
    config=PPOConfig(**job['config'])
    env_config=resolve_config(job['env_config']['game'],job['env_config'])
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    agent=make_algorithm(config,'cpu',game=env_config.game)
    initial_hash=model_hash(agent.model)
    if manifest.get('initial_model_sha256',initial_hash)!=initial_hash:
        raise RuntimeError('Prepared manifest initial model hash does not match preflight')
    preview=dict(model=str(agent.model),config=config.to_dict(),env_config=env_config.to_dict(),
                 initial_model_sha256=initial_hash,scope='Fresh model; discarded one-update preflight')
    write(group/'preflight.json',preview)
    print(json.dumps(preview,indent=2),flush=True)
    env=make_tensor_env(env_config.game,config.num_envs,'cpu',config=env_config,seed=config.seed)
    preflight_started=time.perf_counter()
    try:
        env.update_training_policy(agent.model,0)
        obs=env.reset(seed=config.seed)
        for t in range(config.num_steps):
            action=agent.act(t,obs)
            result=env.step(action)
            agent.record_outcomes(t,result.rewards,result.terminated,result.truncated,result.final_obs)
            obs=result.obs
        agent.learn(agent.compute_returns(obs))
        if not all(torch.isfinite(p).all() for p in agent.model.parameters()):
            raise RuntimeError('Nonfinite preflight update')
        preview.update(passed=True,discarded=True,transitions=config.batch_size,
            elapsed_seconds=time.perf_counter()-preflight_started,
            learning_metrics=agent.last_learning_metrics,
            environment_training=getattr(env,'training_metadata',lambda:{})())
        write(group/'preflight.json',preview)
    finally:env.close()
    del env,agent
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    initial=build_model(config.to_dict())
    if model_hash(initial)!=initial_hash:raise RuntimeError('Fresh model initialization is not reproducible')
    del initial
    # train reseeds Torch before model construction; preserve the fresh NumPy seed.
    write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),
        started_at=datetime.now().astimezone().isoformat(),initial_model_sha256=initial_hash))
    gate=MemoryGate(group/'memory_gate.json')
    result=train(config,env_config,job['requested_total_timesteps'],output,'cpu',memory_gate=gate)
    # Preserve the 26-match selection results and audit best/final separately
    # against 260 matches; never resume, extend or replace frozen checkpoints.
    write(group/'study_status.json',dict(state='final_audit',pipeline_pid=os.getpid(),
        global_step=result['global_step']))
    audit_config=replace(env_config,eval_episodes=20)
    audits={}
    for name in ('best','final'):
        gate.wait()
        checkpoint=torch.load(output/(name+'.pt'),map_location='cpu',weights_only=False)
        model=build_model(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        audits[name]=game_definition(env_config.game).evaluate(model,audit_config,seed=10001)
        write(output/(name+'_duckll260.json'),dict(checkpoint=str(output/(name+'.pt')),
            checkpoint_global_step=checkpoint['global_step'],eval_config=audit_config.to_dict(),
            evaluation=audits[name]))
        del checkpoint,model
    write(group/'study_status.json',dict(state='completed',pipeline_pid=os.getpid(),
        global_step=result['global_step'],initial_model_sha256=initial_hash,
        final_audits={k:{x:v[x] for x in ('match_win_rate','levels_swept','matches','wins','losses','timeouts')}
                      for k,v in audits.items()},finished_at=datetime.now().astimezone().isoformat()))
    return 0
