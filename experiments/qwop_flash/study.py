"""Prepare and run a fresh Flash experiment with the verified HTML5 record settings."""
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import time


def prepare(*,backend='ruffle',target_speed=3.0):
    import torch
    from configs.schema import PPOConfig
    from envs.qwop_flash.config import FlashConfig
    from models.registry import build_model
    from runtime.paths import PROJECT_ROOT,resource_path
    from runtime.snapshot import freeze_sources
    from runtime.rollout_study import model_hash
    baseline=PROJECT_ROOT/'runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2'
    original=json.loads((baseline/'config.json').read_text(encoding='utf-8'))
    config=PPOConfig(**original['config'])
    config.validate()
    env_config=FlashConfig(qwop_observation_features=tuple(original['env_config']['qwop_observation_features']),backend=backend,target_speed=target_speed,
        runtime=('SWF-derived original Box2D/game logic with Windows CRT math directly executed by Node.js' if backend=='direct' else 'Ruffle 0.6.0-stable; original SWF Box2D bytecode'))
    env_config.validate()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    variant='' if target_speed==3.0 else 'v'+str(target_speed).replace('.','p')+'_'
    group=PROJECT_ROOT/'measurements'/(('qwop_flash_direct_scratch_' if backend=='direct' else 'qwop_flash_record_')+variant+stamp)
    group.mkdir(parents=True,exist_ok=False)
    if backend=='direct':
        from games.qwop_flash.validation_gate import build as validate_gate
        validate_gate(group/'baseline_v3_parity_evidence.json')
    output=PROJECT_ROOT/'runs/qwop-flash'/(('ppo_html5_record_seed2_direct_scratch_' if backend=='direct' else 'ppo_html5_record_seed2_')+variant+stamp)
    source=group/'source'
    freeze_sources(source)
    emulator=source/'archive/legacy/emulator/ruffle.exe'
    if backend=='ruffle':
        emulator.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(resource_path('RL/emulator/ruffle.exe'),emulator)
    torch.manual_seed(config.seed)
    model=build_model(config.to_dict())
    initial_hash=model_hash(model)
    if initial_hash!=original['initial_model_sha256']:
        raise RuntimeError('Current model initialization differs from the HTML5 record')
    preview=dict(model=str(model),parameter_count=sum(p.numel() for p in model.parameters()),
        config=config.to_dict(),env_config=env_config.to_dict(),initial_model_sha256=initial_hash,
        same_initial_model_as_html5_record=True,total_timesteps=original['requested_total_timesteps'],
        baseline=str(baseline),baseline_record_seconds=41.2,
        initialization='Fresh model and optimizer; no pretrained weights loaded',
        physics=('SWF-derived original Box2D/game logic with Windows CRT math directly executed by Node.js' if backend=='direct' else 'Original official athletics.swf Box2D bytecode executed by Ruffle'))
    (group/'preview.json').write_text(json.dumps(preview,indent=2),encoding='utf-8')
    manifest=dict(qwop_flash_study=True,group=str(group),baseline=str(baseline),
        project_root=str(PROJECT_ROOT),baseline_initial_model_sha256=initial_hash,
        ruffle_sha256=hashlib.sha256(emulator.read_bytes()).hexdigest() if backend=='ruffle' else None,jobs=[dict(
            source_root=str(source),output=str(output),config=config.to_dict(),
            env_config=env_config.to_dict(),requested_total_timesteps=original['requested_total_timesteps'])])
    (group/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (group/'source_hashes.json').write_text(json.dumps(
        {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.parts},indent=2),encoding='utf-8')
    print(json.dumps(dict(manifest=str(group/'manifest.json'),output=str(output),preview=preview),indent=2),flush=True)
    return group/'manifest.json'


def pipeline(manifest):
    import numpy as np
    import torch
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.registry import resolve_config,make_tensor_env,game_definition
    from models.registry import build_model
    from runtime.memory import MemoryGate,write
    from runtime.rollout_study import model_hash
    from training.extensions import train
    group=Path(manifest['group']);job=manifest['jobs'][0];output=Path(job['output'])
    if output.exists():raise RuntimeError('Fresh Flash output already exists; refusing resume/overwrite')
    config=PPOConfig(**job['config'])
    env_config=resolve_config('qwop-flash',job['env_config'])
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=config.torch_deterministic
    torch.manual_seed(config.seed);np.random.seed(config.seed)
    agent=make_algorithm(config,'cpu',game=env_config.game)
    initial_hash=model_hash(agent.model)
    if initial_hash!=manifest['baseline_initial_model_sha256']:
        raise RuntimeError('Frozen model does not match HTML5 record initialization')
    print('FLASH PREFLIGHT\n'+str(agent.model),flush=True)
    env=None;started=time.perf_counter()
    gate=MemoryGate(group/'memory_gate.json')
    gate.wait()
    try:
        env=make_tensor_env(env_config.game,config.num_envs,'cpu',config=env_config,seed=config.seed)
        obs=env.reset(seed=config.seed)
        maximum_observation=0.
        initial_obs=obs.clone()
        for t in range(config.num_steps):
            actions=agent.act(t,obs)
            result=env.step(actions)
            agent.record_outcomes(t,result.rewards,result.terminated,result.truncated,result.final_obs)
            obs=result.obs
            maximum_observation=max(maximum_observation,float(obs.abs().max()))
            if not torch.isfinite(obs).all() or not torch.isfinite(result.rewards).all():
                raise RuntimeError('Nonfinite Flash preflight transition')
        agent.learn(agent.compute_returns(obs))
        if not all(torch.isfinite(p).all() for p in agent.model.parameters()):
            raise RuntimeError('Nonfinite Flash PPO update')
        preflight=dict(passed=True,discarded=True,config=config.to_dict(),
            environment=env_config.to_dict(),physical_frames=config.batch_size,
            initial_model_sha256=initial_hash,same_initial_model_as_html5_record=True,
            max_abs_observation=maximum_observation,learning_metrics=agent.last_learning_metrics,
            elapsed_seconds=time.perf_counter()-started,environment_training=env.training_metadata())
        write(group/'preflight.json',preflight)
        print(json.dumps(preflight,indent=2),flush=True)
    finally:
        if env is not None:env.close()
    del env,agent,obs,initial_obs,result
    # The preflight is discarded. train constructs a new model/optimizer after
    # resetting both RNGs to the original seed, matching the record setup.
    torch.manual_seed(config.seed);np.random.seed(config.seed)
    write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),
        started_at=datetime.now().astimezone().isoformat(),initial_model_sha256=initial_hash))
    result=train(config,env_config,job['requested_total_timesteps'],output,'cpu',memory_gate=gate)
    write(group/'study_status.json',dict(state='final_audit',global_step=result['global_step']))
    audits={}
    for name in ('best','best_fast','final'):
        path=output/(name+'.pt')
        if not path.exists():continue
        gate.wait()
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model=build_model(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        audits[name]=game_definition(env_config.game).evaluate(model,env_config,seed=10001)
        write(output/(name+'_independent_evaluation.json'),dict(
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            global_step=checkpoint['global_step'],evaluation=audits[name]))
    write(group/'study_status.json',dict(state='completed',global_step=result['global_step'],
        final_audits=audits,initial_model_sha256=initial_hash,
        finished_at=datetime.now().astimezone().isoformat()))
    summary=dict(state='completed',global_step=result['global_step'],output=str(output),
        target_speed=env_config.target_speed,from_scratch=True,resume_checkpoint_used=False,
        initial_model_sha256=initial_hash,independent_evaluations=audits,
        checkpoint_sha256={name:hashlib.sha256((output/(name+'.pt')).read_bytes()).hexdigest() for name in audits})
    if manifest.get('comparison_run'):
        reference=Path(manifest['comparison_run'])
        previous=json.loads((reference/'best_fast_independent_evaluation.json').read_text(encoding='utf8'))['evaluation']
        previous_time=previous.get('finish_time_seconds');current=audits.get('best_fast',{}).get('finish_time_seconds')
        summary['comparison']=dict(reference_run=str(reference),reference_target_speed=manifest.get('comparison_target_speed'),
            reference_best_fast_seconds=previous_time,current_best_fast_seconds=current,
            seconds_saved=previous_time-current if previous_time is not None and current is not None else None,
            qualification='One fresh seed per reward target. Compare clean times/distances; reward scales differ, so raw returns are not comparable.')
    write(group/'result_summary.json',summary)
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true',required=True)
    parser.add_argument('--backend',choices=['ruffle','direct'],default='ruffle')
    parser.add_argument('--target-speed',type=float,default=3.0)
    args=parser.parse_args();prepare(backend=args.backend,target_speed=args.target_speed)
