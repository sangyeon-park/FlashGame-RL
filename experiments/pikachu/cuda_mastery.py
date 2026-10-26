"""Fresh16384x128 GPU PPO with the established DuckLL stage/evaluation rules."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

from experiments.pikachu.mastery import read,write,run_training


def prepare(*,side='right',seed=None,reference_pointer=None,targeted_repair=False):
    import torch
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.pikachu_volleyball.mastery import VIDEO_ORDER
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources
    root=PROJECT_ROOT;stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    if side not in ('left','right'):raise ValueError('Choose a fixed court')
    previous=read(reference_pointer or root/'measurements/pikachu_cuda_mastery_run.json')
    config=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
        num_envs=16384,num_steps=128,num_minibatches=64,update_epochs=2,
        hidden_size=256,learning_rate=.00025,target_kl=.01,max_grad_norm=1.,
        gamma=.99,gae_lambda=.95,ent_coef=.01,clip_coef=.2,seed=10,
        eval_interval=10,plasticity_interval=10,anneal_lr=False,layer_norm=False)
    envconfig=PikachuConfig(backend='cuda',opponent='duckll13',learner_side='right',
        eval_learner_side='right',eval_episodes=20,eval_batch_profiles=True,duckll_sampling='cuda_mastery')
    if side=='left':
        reference=read(previous['manifest'])
        if reference.get('evaluation_mode')!='cuda_stage_pairs':raise ValueError('Expected the right-court pair experiment')
        values=dict(reference['jobs'][0]['config'],model='pikachu_left_court',seed=11 if seed is None else seed)
        config=PPOConfig(**values)
        envconfig=PikachuConfig(**dict(reference['jobs'][0]['env_config'],learner_side='left',eval_learner_side='left'))
    elif seed is not None:
        from dataclasses import replace
        config=replace(config,seed=seed)
    config.validate();envconfig.validate();torch.set_num_threads(1);torch.manual_seed(config.seed)
    model=build_model(config.to_dict());initial=model_hash(model)
    settings=dict(order=list(VIDEO_ORDER),pass_wins=2,pass_streak=1,
        current_probability=.75,ball_jitter=12,player_jitter=4)
    if side=='left':settings=dict(reference['mastery_settings'])
    if targeted_repair:settings['targeted_repair']=True
    node=Path(previous['group'])/'runtime_bin/node.exe'
    if not node.exists():raise FileNotFoundError(node)
    group=root/'measurements'/('pikachu_cuda_duckll_pairs_'+side+'_seed'+str(config.seed)+'_'+stamp)
    output=root/'runs/pikachu-volleyball'/('ppo_cuda_'+side+'_duckll_pairs_16384x128_seed'+str(config.seed)+'_'+stamp)
    group.mkdir();(group/'runtime_bin').mkdir();(group/'validation').mkdir()
    shutil.copy2(node,group/'runtime_bin/node.exe')
    shutil.copy2(Path(previous['group'])/'launch_detached.py',group/'launch_detached.py')
    manifest=dict(pikachu_cuda_duckll_mastery=True,device='cuda',cuda_allocator_fraction=.5,
        project_root=str(root),group=str(group),baseline=previous['output'],fresh_only=True,
        evaluation_mode='cuda_stage_pairs',
        initial_model_sha256=initial,final_audit_matches=260,require_all_stage_gates=True,
        jobs=[dict(source_root=str(group/'source'),output=str(output),config=config.to_dict(),
            env_config=envconfig.to_dict(),requested_total_timesteps=None)],mastery_settings=settings,
        goal=dict(selection_seed=10001,confirmation_seed_start=20001,profiles=13,matches_per_profile=20,
            matches_per_initial_serve=10,required_win_rate=1.,require_same_checkpoint=True,
            require_no_timeout=True,step_budget=None,after_completion='Stop. No self-play or successor.'),
        initialization=f'Fresh {side} court seed{config.seed}. No checkpoint, optimizer, or RNG transfer.',
        evaluation_backend='CUDA physics and CUDA greedy policy; current profile two15-point matches, one per initial serve; full260 only after all stage gates.',
        hyperparameter_policy='Fixed settings. KL may stop remaining epochs; never auto-tune or restart.')
    write(group/'manifest.json',manifest)
    write(group/'preview.json',dict(model=str(model),parameters=sum(p.numel() for p in model.parameters()),
        initial_model_sha256=initial,config=config.to_dict(),env_config=envconfig.to_dict(),settings=settings,
        rollout_transitions=config.batch_size,minibatch_size=config.batch_size//config.num_minibatches,
        maximum_optimizer_steps_per_rollout=config.num_minibatches*config.update_epochs))
    hashes=freeze_sources(group/'source');write(group/'source_manifest.json',hashes)
    pointer=dict(group=str(group),output=str(output),manifest=str(group/'manifest.json'))
    write(group/'pointer.json',pointer)
    write(root/('measurements/pikachu_cuda_left_prepared.json' if side=='left' else 'measurements/pikachu_cuda_mastery_prepared.json'),pointer)
    print(json.dumps(dict(**pointer,parameters=sum(p.numel() for p in model.parameters()),model=str(model),config=config.to_dict()),indent=2))
    return pointer


def preflight(manifest):
    import gc
    import hashlib
    import numpy as np
    import torch
    from algorithms.ppo import PPOAgent
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
    from runtime.model_hash import model_hash
    cfg=PPOConfig(**manifest['jobs'][0]['config']);ecfg=PikachuConfig(**manifest['jobs'][0]['env_config'])
    torch.set_num_threads(1);torch.manual_seed(cfg.seed);np.random.seed(cfg.seed)
    torch.cuda.set_per_process_memory_fraction(manifest['cuda_allocator_fraction'])
    agent=PPOAgent(cfg,'cuda');initial=model_hash(agent.model)
    if initial!=manifest['initial_model_sha256']:raise RuntimeError('Fresh initialization mismatch')
    env=CudaMasteryDuckLLBatch(ecfg,cfg.num_envs,'cuda',seed=cfg.seed,settings=manifest['mastery_settings'])
    try:
        obs=env.reset(seed=cfg.seed);torch.cuda.synchronize();start=time.perf_counter()
        for t in range(cfg.num_steps):
            r=env.step(agent.act(t,obs));agent.record_outcomes(t,r.rewards,r.terminated,r.truncated,r.final_obs);obs=r.obs
        torch.cuda.synchronize();rollout_end=time.perf_counter()
        target=agent.compute_returns(obs);torch.cuda.synchronize();gae_end=time.perf_counter()
        loss,_=agent.learn(target);torch.cuda.synchronize();end=time.perf_counter()
        if not np.isfinite(loss) or not all(torch.isfinite(p).all() for p in agent.model.parameters()):raise RuntimeError('Nonfinite PPO preflight')
        if model_hash(agent.model)==initial:raise RuntimeError('PPO did not update model weights')
        buffers=all(v.is_cuda for k,v in vars(agent).items() if k.endswith('_buf') and isinstance(v,torch.Tensor))
        if not buffers or not all(x.is_cuda for x in target):raise RuntimeError('Rollout/GAE left CUDA')
        proof=dict(passed=True,discarded=True,transitions=cfg.batch_size,initial_model_sha256=initial,
            config=cfg.to_dict(),env_config=ecfg.to_dict(),runtime_settings=manifest['mastery_settings'],
            buffers_on_cuda=buffers,physics_state_on_cuda=env.physics.state.is_cuda,
            learning_metrics=agent.last_learning_metrics,rollout_seconds=rollout_end-start,
            gae_seconds=gae_end-rollout_end,optimizer_seconds=end-gae_end,total_seconds=end-start,
            transitions_per_second=cfg.batch_size/(end-start),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            source_manifest_sha256=hashlib.sha256((Path(manifest['group'])/'source_manifest.json').read_bytes()).hexdigest())
        write(Path(manifest['group'])/'preflight.json',proof);print(json.dumps(proof,indent=2),flush=True)
    finally:env.close()
    del env,agent,target,obs,r
    gc.collect();torch.cuda.empty_cache()
    return proof


def pipeline(manifest):
    import hashlib
    import torch
    from runtime.snapshot import source_hashes
    torch.cuda.set_per_process_memory_fraction(manifest['cuda_allocator_fraction'])
    # An externally executed preflight is accepted only for this frozen source and exact config.
    group=Path(manifest['group'])
    proof=read(group/'preflight.json') if (group/'preflight.json').exists() else preflight(manifest)
    if (not proof['passed'] or not proof['discarded'] or not proof['buffers_on_cuda'] or not proof['physics_state_on_cuda'] or
            proof['initial_model_sha256']!=manifest['initial_model_sha256'] or
            proof['config']!=manifest['jobs'][0]['config'] or proof['env_config']!=manifest['jobs'][0]['env_config'] or
            proof['runtime_settings']!=manifest['mastery_settings'] or
            proof['source_manifest_sha256']!=hashlib.sha256((group/'source_manifest.json').read_bytes()).hexdigest() or
            source_hashes()!=read(group/'source_manifest.json')):
        raise RuntimeError('Preflight/config mismatch')
    if manifest.get('evaluation_mode')=='cuda_stage_pairs':
        from envs.pikachu_volleyball.evaluate_cuda import evaluate_cuda
        return run_training(manifest,evaluator=evaluate_cuda)
    return run_training(manifest)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',type=Path)
    parser.add_argument('--side',choices=('left','right'),default='right')
    parser.add_argument('--seed',type=int);parser.add_argument('--reference-pointer',type=Path)
    parser.add_argument('--targeted-repair',action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight(read(args.preflight))
    else:prepare(side=args.side,seed=args.seed,reference_pointer=args.reference_pointer,targeted_repair=args.targeted_repair)
