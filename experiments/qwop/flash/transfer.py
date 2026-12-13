"""Explicit, audited Ruffle-to-direct continuation at a saved PPO update."""
from runtime.paths import node_executable
from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time


def prepare(baseline,validation,*,cutover=False,wait_next_save=False):
    import psutil
    import torch
    from configs.schema import PPOConfig
    from envs.qwop.flash.config import FlashConfig
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources
    from runtime.rollout_study import model_hash
    from models.registry import build_model
    baseline=Path(baseline).resolve();validation=Path(validation).resolve()
    gate=json.loads(validation.read_text(encoding='utf-8'))
    if gate.get('passed') is not True:raise RuntimeError('Direct backend validation has not passed')
    for name,expected in gate['source_hashes'].items():
        actual=hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest()
        if actual!=expected:raise RuntimeError('Validated source changed: '+name)
    if not cutover:raise ValueError('This command requires explicit --cutover after user-authorized migration')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    group=PROJECT_ROOT/'measurements'/('qwop_flash_direct_transfer_'+stamp)
    group.mkdir(parents=True,exist_ok=False)
    inputs=group/'input';inputs.mkdir()
    old_metadata=json.loads((baseline/'config.json').read_text(encoding='utf-8'))
    # Resolve the original launch manifest by its exact run output identity.
    matches=[]
    for path in (PROJECT_ROOT/'measurements').glob('qwop_flash_record_*/manifest.json'):
        m=json.loads(path.read_text(encoding='utf-8'))
        if any(Path(j['output']).resolve()==baseline for j in m['jobs']):matches.append(path)
    if len(matches)!=1:raise RuntimeError('Could not uniquely identify the owned source training launcher')
    old_manifest=matches[0];old_group=old_manifest.parent
    launch=json.loads((old_group/'launch_status.json').read_text(encoding='utf-8'))
    launcher=psutil.Process(launch['launcher_pid'])
    command=launcher.cmdline()
    if 'runtime.study' not in command or str(old_manifest).casefold() not in ' '.join(command).casefold():
        raise RuntimeError('Source launcher identity changed; refusing to stop it')
    children=launcher.children(recursive=True)
    if launch['pipeline_pid'] not in [p.pid for p in children]:raise RuntimeError('Source pipeline ownership changed')
    before=json.loads((baseline/'status.json').read_text(encoding='utf-8'))
    saved=torch.load(baseline/'latest.pt',map_location='cpu',weights_only=False)
    if wait_next_save and before['global_step']>saved['global_step']:
        # The legacy trainer cannot receive a graceful stop request. Wait for
        # its next atomic checkpoint instead of discarding most of 100 updates.
        version=(baseline/'latest.pt').stat().st_mtime_ns;deadline=time.monotonic()+900
        print('WAITING_FOR_SAVED_UPDATE '+str(group),flush=True)
        while (baseline/'latest.pt').stat().st_mtime_ns==version:
            if not launcher.is_running() or time.monotonic()>deadline:raise RuntimeError('Source did not reach the next saved update')
            time.sleep(.1)
        before=json.loads((baseline/'status.json').read_text(encoding='utf-8'))
        children=launcher.children(recursive=True)
    owned=[dict(pid=p.pid,created=p.create_time(),command=p.cmdline()) for p in [launcher]+children]
    launcher.terminate();launcher.wait(timeout=10)
    _,alive=psutil.wait_procs(children,timeout=10)
    for process in alive:process.terminate()
    _,alive=psutil.wait_procs(alive,timeout=5)
    if alive:raise RuntimeError('Owned source processes did not exit')
    for name in ('latest.pt','best.pt','best_fast.pt','best_fast.json','config.json','status.json'):
        if (baseline/name).exists():shutil.copy2(baseline/name,inputs/name)
    checkpoint=torch.load(inputs/'latest.pt',map_location='cpu',weights_only=False)
    config=PPOConfig(**checkpoint['config']);config.validate()
    env=FlashConfig.from_dict(dict(checkpoint['env_config'],backend='direct',runtime='SWF-derived original Box2D/game logic directly executed by Node.js'))
    env.validate()
    model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise RuntimeError('Source checkpoint has nonfinite parameters')
    total=old_metadata['requested_total_timesteps']
    output=PROJECT_ROOT/'runs/qwop/flash'/('ppo_html5_record_seed2_direct_'+stamp)
    checkpoint_hash=hashlib.sha256((inputs/'latest.pt').read_bytes()).hexdigest()
    cutover_record=dict(user_requested=True,at=datetime.now().astimezone().isoformat(),baseline=str(baseline),
        owned_stopped_processes=owned,last_reported_step=before['global_step'],checkpoint_step=checkpoint['global_step'],
        unsaved_frames_not_transferred=max(0,before['global_step']-checkpoint['global_step']),
        live_world_and_partial_rollout_not_transferred=True,
        checkpoint_sha256=checkpoint_hash,model_sha256=model_hash(model),optimizer_restored=True,
        task_hyperparameters_unchanged=True,world_and_rng_state_available=bool(checkpoint.get('training_state')),
        validation=str(validation),validation_sha256=hashlib.sha256(validation.read_bytes()).hexdigest())
    (group/'cutover.json').write_text(json.dumps(cutover_record,indent=2),encoding='utf-8')
    shutil.copy2(validation,group/'validation_gate.json')
    source=group/'source';hashes=freeze_sources(source)
    (group/'source_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    preview=dict(model=str(model),parameter_count=sum(p.numel() for p in model.parameters()),
        config=config.to_dict(),env_config=env.to_dict(),checkpoint_step=checkpoint['global_step'],
        total_timesteps=total,remaining_timesteps=total-checkpoint['global_step'],checkpoint_sha256=checkpoint_hash,
        model_sha256=model_hash(model),initialization='Model and AdamW state continued from source latest.pt; fresh episodes; legacy RNG state unavailable')
    node=Path(node_executable());math_dll=Path(os.environ['SystemRoot'])/'System32/ucrtbase.dll'
    runtime_audit=dict(node=str(node),node_version=subprocess.check_output([str(node),'--version'],text=True).strip(),
        node_sha256=hashlib.sha256(node.read_bytes()).hexdigest(),math_dll=str(math_dll),math_dll_sha256=hashlib.sha256(math_dll.read_bytes()).hexdigest())
    preview['runtime_audit']=runtime_audit
    (group/'preview.json').write_text(json.dumps(preview,indent=2),encoding='utf-8')
    manifest=dict(qwop_flash_study=True,qwop_flash_transfer=True,group=str(group),baseline=str(baseline),
        project_root=str(PROJECT_ROOT),resume_from=str(inputs/'latest.pt'),resume_sha256=checkpoint_hash,
        model_sha256=model_hash(model),runtime_audit=runtime_audit,jobs=[dict(source_root=str(source),output=str(output),
        config=config.to_dict(),env_config=env.to_dict(),requested_total_timesteps=total)])
    path=group/'manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(dict(manifest=str(path),output=str(output),cutover=cutover_record,preview=preview),indent=2),flush=True)
    return path


def pipeline(manifest):
    import numpy as np
    import torch
    from configs.schema import PPOConfig
    from algorithms.registry import make_algorithm
    from envs.registry import resolve_config,make_tensor_env,game_definition
    from models.registry import build_model
    from runtime.memory import MemoryGate,write
    from runtime.rollout_study import model_hash
    from training.extensions import train
    group=Path(manifest['group']);job=manifest['jobs'][0];output=Path(job['output'])
    for path,key in [(manifest['runtime_audit']['node'],'node_sha256'),(manifest['runtime_audit']['math_dll'],'math_dll_sha256')]:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=manifest['runtime_audit'][key]:raise RuntimeError('Validated runtime binary changed')
    checkpoint_path=Path(manifest['resume_from'])
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()!=manifest['resume_sha256']:raise RuntimeError('Transfer checkpoint changed')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    config=PPOConfig(**job['config']);env_config=resolve_config('qwop/flash',job['env_config'])
    torch.set_num_threads(1);torch.manual_seed(config.seed);np.random.seed(config.seed)
    agent=make_algorithm(config,'cpu',game='qwop/flash')
    agent.model.load_state_dict(checkpoint['model_state_dict'],strict=True);agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if model_hash(agent.model)!=manifest['model_sha256']:raise RuntimeError('Loaded transfer model differs')
    print('DIRECT TRANSFER PREFLIGHT\n'+str(agent.model)+'\n'+json.dumps(job,indent=2),flush=True)
    gate=MemoryGate(group/'memory_gate.json');gate.wait();env=None;started=time.perf_counter()
    try:
        env=make_tensor_env('qwop/flash',config.num_envs,'cpu',config=env_config)
        obs=env.reset()
        for t in range(config.num_steps):
            result=env.step(agent.act(t,obs));agent.record_outcomes(t,result.rewards,result.terminated,result.truncated,result.final_obs);obs=result.obs
            if not torch.isfinite(obs).all() or not torch.isfinite(result.rewards).all():raise RuntimeError('Nonfinite direct rollout')
        agent.learn(agent.compute_returns(obs))
        if not all(torch.isfinite(p).all() for p in agent.model.parameters()):raise RuntimeError('Nonfinite direct PPO update')
        write(group/'preflight.json',dict(passed=True,discarded=True,physical_frames=config.batch_size,
            checkpoint_step=checkpoint['global_step'],loaded_model_sha256=manifest['model_sha256'],
            learning_metrics=agent.last_learning_metrics,elapsed_seconds=time.perf_counter()-started,environment_training=env.training_metadata()))
    finally:
        if env is not None:env.close()
    del env,agent,obs,result
    write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),resumed_global_step=checkpoint['global_step']))
    result=train(config,env_config,job['requested_total_timesteps'],output,'cpu',memory_gate=gate,resume_from=checkpoint_path)
    audits={}
    for name in ('best','best_fast','final'):
        path=output/(name+'.pt')
        if not path.exists():continue
        saved=torch.load(path,map_location='cpu',weights_only=False)
        model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'],strict=True)
        audits[name]=game_definition('qwop/flash').evaluate(model,env_config,seed=10001)
        write(output/(name+'_independent_evaluation.json'),dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),global_step=saved['global_step'],evaluation=audits[name]))
    write(group/'study_status.json',dict(state='completed',global_step=result['global_step'],final_audits=audits,finished_at=datetime.now().astimezone().isoformat()))
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--validation',required=True);p.add_argument('--cutover',action='store_true');p.add_argument('--wait-next-save',action='store_true')
    a=p.parse_args();prepare(a.baseline,a.validation,cutover=a.cutover,wait_next_save=a.wait_next_save)
