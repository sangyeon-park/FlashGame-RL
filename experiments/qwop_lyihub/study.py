"""Fresh PPO on the pinned original LYiHub task after the transition parity gate."""
from pathlib import Path
from dataclasses import replace
from datetime import datetime
import argparse,json,hashlib,os,time

def prepare(validation,normalized_relu=False,normalization_probe=None):
    import torch
    from configs.schema import PPOConfig
    from envs.qwop_lyihub.config import LYiHubConfig
    from models.registry import build_model
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources
    from runtime.rollout_study import model_hash
    evidence=json.loads(Path(validation).read_text(encoding='utf8'))
    if not evidence.get('passed'):raise RuntimeError('LYiHub transition validation has not passed')
    for name,digest in evidence['adapter_source_sha256'].items():
        if hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source changed after parity validation: '+name)
    encoding='physical_units_v1' if normalized_relu else 'raw_v0'
    if evidence.get('policy_encoding','raw_v0')!=encoding:raise RuntimeError('Parity gate encoding does not match experiment')
    baseline=PROJECT_ROOT/('runs/qwop-lyihub/ppo_classic100m_seed2_scratch_20261020_184211' if normalized_relu else 'runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2')
    previous=json.loads((baseline/'config.json').read_text(encoding='utf8'))
    probe=None
    if normalized_relu:
        if normalization_probe is None:raise ValueError('Normalized ReLU requires the measured normalization probe')
        probe=json.loads(Path(normalization_probe).read_text(encoding='utf8'))
        if not probe['passed'] or probe['policy_encoding']!=encoding:raise RuntimeError('Invalid normalization probe')
        digest=hashlib.sha256((PROJECT_ROOT/'envs/qwop_lyihub/state.py').read_bytes()).hexdigest()
        if digest!=probe['normalization_source_sha256']:raise RuntimeError('Normalization changed after probing')
    env=LYiHubConfig(policy_encoding=encoding);config=replace(PPOConfig(**previous['config']),model='mlp' if normalized_relu else 'lyihub_tanh',observation_dim=68)
    config.validate();env.validate();torch.set_num_threads(1);torch.manual_seed(config.seed)
    model=build_model(config.to_dict());initial=model_hash(model)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    label='qwop_lyihub_relu_normalized_scratch_' if normalized_relu else 'qwop_lyihub_scratch_'
    group=PROJECT_ROOT/'measurements'/(label+stamp);group.mkdir(parents=True,exist_ok=False)
    output=PROJECT_ROOT/'runs/qwop-lyihub'/(('ppo_classic100m_seed2_relu_normalized_scratch_' if normalized_relu else 'ppo_classic100m_seed2_scratch_')+stamp)
    source=group/'source';hashes=freeze_sources(source)
    preview=dict(model=str(model),parameter_count=sum(p.numel() for p in model.parameters()),config=config.to_dict(),
        env_config=env.to_dict(),total_timesteps=previous['requested_total_timesteps'],initial_model_sha256=initial,
        initialization='Fresh model and optimizer; seed2; no transferred weights; input68',
        comparison=('Learner model Tanh->ReLU, policy encoding raw_v0->physical_units_v1, and corrected finite-horizon zero timeout bootstrap. Same initial parameter tensors; native physics/reward/reporting flags unchanged. This is the native classic reward, NOT the common humanoid+speed task.' if normalized_relu else 'Original native classic task; corrected finite-horizon zero timeout bootstrap. This is NOT the common humanoid+speed task.'))
    (group/'preview.json').write_text(json.dumps(preview,indent=2),encoding='utf8')
    (group/'parity_gate.json').write_text(json.dumps(evidence,indent=2),encoding='utf8')
    manifest=dict(qwop_lyihub_study=True,group=str(group),baseline=str(baseline),project_root=str(PROJECT_ROOT),
        initial_model_sha256=initial,parity_gate=str(group/'parity_gate.json'),jobs=[dict(source_root=str(source),output=str(output),
        config=config.to_dict(),env_config=env.to_dict(),requested_total_timesteps=previous['requested_total_timesteps'])])
    if probe is not None:
        if initial!=probe['initial_model_sha256'] or initial!=previous['initial_model_sha256']:raise RuntimeError('Initial parameter hash mismatch')
        (group/'normalization_probe.json').write_text(json.dumps(probe,indent=2),encoding='utf8')
        manifest['normalization_probe_sha256']=hashlib.sha256((group/'normalization_probe.json').read_bytes()).hexdigest()
    (group/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (group/'source_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')
    print(json.dumps(dict(group=str(group),output=str(output),manifest=str(group/'manifest.json'),preview=preview),indent=2),flush=True)

def pipeline(manifest):
    import torch,numpy as np
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.registry import make_tensor_env,resolve_config,game_definition
    from models.registry import build_model
    from runtime.memory import MemoryGate,write
    from runtime.rollout_study import model_hash
    from training.extensions import train
    group=Path(manifest['group']);job=manifest['jobs'][0];out=Path(job['output'])
    if out.exists():raise RuntimeError('Refusing overwrite/resume')
    cfg=PPOConfig(**job['config']);envcfg=resolve_config('qwop-lyihub',job['env_config'])
    gate=MemoryGate(group/'memory_gate.json');gate.wait()
    torch.set_num_threads(1);torch.manual_seed(cfg.seed);np.random.seed(cfg.seed)
    agent=make_algorithm(cfg,'cpu',game=envcfg.game)
    assert model_hash(agent.model)==manifest['initial_model_sha256']
    env=make_tensor_env(envcfg.game,cfg.num_envs,'cpu',config=envcfg);start=time.perf_counter()
    try:
        obs=env.reset();maximum=float(obs.abs().max())
        with torch.no_grad(),torch.random.fork_rng(devices=[]):
            entropy_initial=float(agent.model.get_action_and_value(obs)[2].mean())
            initial_max_probability=float(agent.model(obs).softmax(-1).max())
        if envcfg.policy_encoding=='physical_units_v1':
            assert entropy_initial>2.5 and initial_max_probability<.2 and maximum<5
        for t in range(cfg.num_steps):
            result=env.step(agent.act(t,obs));agent.record_outcomes(t,result.rewards,env.bootstrap_termination(result),result.truncated,result.final_obs)
            obs=result.obs;maximum=max(maximum,float(obs.abs().max()))
            assert torch.isfinite(obs).all() and torch.isfinite(result.rewards).all()
        agent.learn(agent.compute_returns(obs))
        assert all(torch.isfinite(p).all() for p in agent.model.parameters())
        preflight=dict(passed=True,discarded=True,frames=cfg.batch_size,initial_model_sha256=manifest['initial_model_sha256'],
            initial_policy_entropy=entropy_initial,initial_policy_max_probability=initial_max_probability,max_abs_observation=maximum,metrics=agent.last_learning_metrics,
            elapsed_seconds=time.perf_counter()-start,environment_training=env.training_metadata())
        write(group/'preflight.json',preflight);print(json.dumps(preflight,indent=2),flush=True)
    finally:env.close()
    del env,agent,obs,result
    torch.manual_seed(cfg.seed);np.random.seed(cfg.seed)
    write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),started_at=datetime.now().astimezone().isoformat()))
    result=train(cfg,envcfg,job['requested_total_timesteps'],out,'cpu',memory_gate=gate)
    write(group/'study_status.json',dict(state='final_audit',global_step=result['global_step']))
    audits={};hashes={}
    for name in ['best','best_fast','final']:
        path=out/(name+'.pt')
        if not path.exists():continue
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict']);model.eval()
        audits[name]=game_definition(envcfg.game).evaluate(model,envcfg,seed=10001)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        write(out/(name+'_independent_evaluation.json'),dict(checkpoint_sha256=hashes[name],global_step=checkpoint['global_step'],evaluation=audits[name]))
    summary=dict(state='completed',global_step=result['global_step'],from_scratch=True,resume_checkpoint_used=False,
        initial_model_sha256=manifest['initial_model_sha256'],elapsed_seconds=result['elapsed_seconds'],
        independent_evaluations=audits,checkpoint_sha256=hashes,environment_training=result['environment_training'],
        qualification='Original pinned LYiHub physics DLL; task='+envcfg.reward_mode+'. Different environment from Flash/HTML5; one greedy episode is not a success probability.')
    write(group/'result_summary.json',summary)
    write(group/'study_status.json',dict(state='completed',global_step=result['global_step'],final_audits=audits,
        finished_at=datetime.now().astimezone().isoformat()))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true',required=True);p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--normalized-relu',action='store_true');p.add_argument('--normalization-probe',type=Path)
    a=p.parse_args();prepare(a.validation,a.normalized_relu,a.normalization_probe)
