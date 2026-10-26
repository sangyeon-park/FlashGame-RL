"""Prepare one fresh right-court PPO study with fixed random DuckLL worlds."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil


def prepare(*, own_court_penalty=0., frame_penalty=0., seed=3, rollout_shape=None, duckll_sampling='fixed_env_uniform', gamma=.99):
    import numpy as np
    import torch
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.registry import make_tensor_env
    from games.pikachu_volleyball.fetch import verify_assets,verify_duckll_assets
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources

    root=PROJECT_ROOT
    verify_assets();verify_duckll_assets()
    node=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:raise FileNotFoundError('Node.js is required')
    if rollout_shape not in (None,(128,32)):
        raise ValueError('Supported explicit rollout shape is (128 environments,32 steps)')
    if duckll_sampling not in ('fixed_env_uniform','eval_elimination'):
        raise ValueError('This study supports fixed_env_uniform or eval_elimination sampling')
    small_batch=rollout_shape is not None
    cfg=PPOConfig(model='pikachu_right_court',learning_rate=1e-4,num_envs=128 if small_batch else 250,
        num_steps=32 if small_batch else 125,num_minibatches=32 if small_batch else 250,
        update_epochs=2,gamma=gamma,gae_lambda=.95,
        hidden_size=512,layer_norm=False,seed=seed,observation_dim=36,action_dim=18,
        eval_interval=763 if small_batch else 100,plasticity_interval=76 if small_batch else 10)
    envcfg=PikachuConfig(opponent='duckll13',learner_side='right',
        duckll_sampling=duckll_sampling,random_ball_x=True,initial_jitter=False,
        duckll_match_training=False,eval_learner_side='right',eval_opponent='duckll13',
        eval_batch_profiles=True,own_court_penalty=own_court_penalty,frame_penalty=frame_penalty)
    cfg.validate();envcfg.validate()
    total=30_000_000
    actual_total=total//cfg.batch_size*cfg.batch_size
    assert cfg.batch_size==(4096 if small_batch else 31_250)
    torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    model=build_model(cfg.to_dict())
    env=make_tensor_env(envcfg.game,cfg.num_envs,config=envcfg,seed=cfg.seed)
    try:
        initial_observations=env.reset(seed=cfg.seed)
        assert torch.all(initial_observations[:,-1]==1)
        assignment=env.training_metadata()
        drop=env.raw_observations[:,26]
        start_check=dict(min_x=float(drop.min()),max_x=float(drop.max()),
            distinct_x=int(len(np.unique(drop))),all_right=True)
    finally:env.close()
    assert all(n>0 for n in assignment['fixed_profile_counts'].values())
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    label='right_duckll_courtpenalty01' if own_court_penalty else 'right_duckll'
    if frame_penalty:label='right_duckll_framepenalty01'
    if small_batch:label+='_128x32'
    if duckll_sampling=='eval_elimination':label+='_eval_elimination'
    if gamma==1.:label+='_gamma1'
    elif gamma!=.99:raise ValueError('This study supports gamma .99 or1 only')
    if own_court_penalty not in (0.,.01) or frame_penalty not in (0.,.01):
        raise ValueError('This experiment prepares only baseline or penalty .01')
    group=root/'measurements'/('pikachu_ppo_'+label+'_'+stamp)
    output=root/'runs/pikachu-volleyball'/('ppo_'+label+'30m_fixedenv_randomx_seed'+str(seed)+'_'+stamp)
    group.mkdir(parents=True,exist_ok=False)
    source=group/'source';hashes=freeze_sources(source)
    (group/'runtime_bin').mkdir()
    pinned=group/'runtime_bin/node.exe';shutil.copy2(node,pinned)
    template=root/'measurements/pikachu_ppo_independent_selfplay_20261021_212749/launch_detached.py'
    shutil.copy2(template,group/'launch_detached.py')
    initialization=model_hash(model)
    collection=dict(physical_worlds=cfg.num_envs,learner_streams=cfg.num_envs,learners_per_world=1,
        frames_per_rollout=cfg.num_steps,batch_size=cfg.batch_size,
        minibatch_size=cfg.batch_size//cfg.num_minibatches,epochs=cfg.update_epochs,
        optimizer_steps_per_rollout=cfg.num_minibatches*cfg.update_epochs,total_rollouts=total//cfg.batch_size,
        nominal_budget=total,unused_budget=total-actual_total,
        total_learner_transitions=actual_total,right_court_transitions=actual_total,
        total_physical_frames=actual_total,opponent_data_used=False,
        training_policy='Right current learner versus left pinned DuckLL rules. Uniform13-profile draw once per world constructor, fixed across every reset. No left neural model or curriculum.')
    manifest=dict(generic_rollout=True,fresh_only=True,project_root=str(root),group=str(group),
        baseline=str(root/'runs/pikachu-volleyball/ppo_independent_selfplay30m_randomx_seed2_20261021_212749'),
        initial_model_sha256=initialization,final_audit_matches=260,
        jobs=[dict(source_root=str(source),output=str(output),config=cfg.to_dict(),
            env_config=envcfg.to_dict(),requested_total_timesteps=total)],
        collection_semantics=collection,opponent_assignment=assignment,
        start_distribution=dict(ball_x='Integer uniform[20,432] every training rally reset',
            ball_y=0,ball_vx=0,ball_vy=1,player_positions=[36,396],history='Set to sampled initial position',
            preview=start_check),
        reward_definition=dict(own_court_penalty=own_court_penalty,
            frame_penalty=frame_penalty,
            frame_penalty_condition='Every nonterminal frame regardless of ball position',
            condition='Nonterminal post-action physical ball center in learner court; center x216 exempt',
            terminal_reward=dict(win=1,loss=-1,timeout=-1),terminal_court_penalty=False,
            evaluation='Unshaped original-start right-only full15-point DuckLL matches'),
        initialization=f'Fresh seed{seed}; no checkpoint weights, optimizer or RNG transfer.',
        evaluation_scope='Right learner only; DuckLL13, two original-start15-point matches per profile, crossing initial serves. Best/final each260right-court matches, ten per serve/profile. Evaluation data never used for PPO.',
        stop_policy='One30m study then best/final audits and stop; no automatic resume, extension or next experiment.',
        pinned_node=dict(source=str(node),executable=str(pinned),sha256=hashlib.sha256(pinned.read_bytes()).hexdigest()),
        launcher_template=dict(source=str(template),sha256=hashlib.sha256(template.read_bytes()).hexdigest()),
        comparison='Retain gamma.99,lambda.95,lr1e-4,hidden512x2ReLU,batch31250,minibatch125,2epochs,random-x,rallyterminal and30m cap. Replace left learned policy with fixed random per-world DuckLL; train only one right model. All30m transitions now belong to right, versus15m right in prior paired self-play. Physical worlds125->250, total physical frames15m->30m.')
    if own_court_penalty:
        manifest['baseline']=str(root/'runs/pikachu-volleyball/ppo_right_duckll30m_fixedenv_randomx_seed3_20261022_010514')
        manifest['comparison']='Change only reward definition and fresh seed3->4 from right-only DuckLL baseline. All PPO settings, world count, sampling rule, starts, rollout size,30m budget and evaluation/selection retained. Seed also changes initial weights and random fixed-world profile assignments; one seed is not a causal multi-seed comparison.'
    if small_batch:
        manifest['baseline']=str(root/'runs/pikachu-volleyball/ppo_right_duckll_courtpenalty0130m_fixedenv_randomx_seed4_20261022_105443')
        manifest['comparison']='Explicit user-requested128env x32steps (batch4096), replacing250x125. Minibatches32 give128samples versus previous125; epochs2 unchanged. Fresh seed5 versus4. Same .01 cost, PPO math, random starts and fixed-uniform DuckLL rule. Eval763rollouts=3,125,248transitions and diagnostics76rollouts=311,296transitions approximate prior sampling frequency. Budget floor29,999,104 (7,324rollouts), no batch change to force30m. No claim of isolated multi-seed causal comparison.'
        manifest['logging_schedule']=dict(eval_rollouts=cfg.eval_interval,
            eval_transitions=cfg.eval_interval*cfg.batch_size,
            plasticity_rollouts=cfg.plasticity_interval,
            plasticity_transitions=cfg.plasticity_interval*cfg.batch_size)
        manifest['stop_policy']='One29,999,104-transition study (complete4096-sample rollouts below nominal30m), then best/final audits and stop; no automatic resume or extension.'
    if duckll_sampling=='eval_elimination':
        manifest['baseline']=str(root/'runs/pikachu-volleyball/ppo_right_duckll_courtpenalty01_128x3230m_fixedenv_randomx_seed5_20261022_153450')
        manifest['collection_semantics']['training_policy']='Right learner versus per-world fixed DuckLL. Remove profiles permanently after periodic evaluation wins every full match across both initial serves; replace only cleared assignments uniformly from remaining profiles at the next natural rally reset.'
        manifest['evaluation_scope']='Evaluate all13profiles including excluded ones. Configured full-match sweeps remove training profiles; no evaluation trajectories enter PPO. Best/final each260matches after training. Expanded audits overlap selection seeds.'
        manifest['comparison']=f"User-requested evaluation-driven elimination; {cfg.num_envs}env x{cfg.num_steps}steps, cost{own_court_penalty}, fresh seed{seed}. Other learner/task rules retained. Fixed assignments change only when their profile is cleared; evaluation explicitly controls opponent availability."
        manifest['stop_policy']='Stop at the nominal30m budget floored to complete rollouts, or earlier after all13profiles cleared; save final and best/final audits. No resume or automatic extension.'
    if frame_penalty:
        manifest['baseline']=str(root/'runs/pikachu-volleyball/ppo_right_duckll_courtpenalty01_128x32_eval_elimination30m_fixedenv_randomx_seed6_20261022_202451')
        manifest['comparison']='Replace nonterminal own-court cost.01 with nonterminal global frame cost.01 (own-court cost0), fresh seed6->7. Keep128x32, same PPO settings, random ball starts, evaluation-driven permanent elimination and evaluation protocol. No checkpoint/optimizer transfer.'
    if gamma==1.:
        current=json.loads((root/'measurements/pikachu_active_run.json').read_text(encoding='utf-8-sig'))
        baseline_config=json.loads((Path(current['output'])/'config.json').read_text(encoding='utf-8'))
        assert cfg.to_dict()==dict(baseline_config['config'],gamma=1.)
        assert envcfg.to_dict()==baseline_config['env_config']
        assert initialization==baseline_config['initial_model_sha256']
        manifest['baseline']=current['output']
        manifest['comparison']='Exactly one learner config change: gamma.99->1. Keep seed7 and reinitialize from scratch, with identical initial model hash and environment config. Never load prior weights or optimizer. All other hyperparameters, frame cost.01, sampling/elimination, logging and evaluation retained.'
        manifest['depends_on_manifest']=current['manifest']
        manifest['stop_policy']='Run exactly once after predecessor training, both260-match audits and launcher exit0; maximum29,999,104transitions or earlier all-cleared. No automatic further trial.'
    preview=dict(model=str(model),parameter_count=sum(p.numel() for p in model.parameters()),
        initial_model_sha256=initialization,config=cfg.to_dict(),env_config=envcfg.to_dict(),
        collection_semantics=collection,fixed_profile_counts=assignment['fixed_profile_counts'])
    def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    write(group/'manifest.json',manifest);write(group/'source_manifest.json',hashes)
    write(group/'preview.json',preview)
    validation=group/'validation';validation.mkdir()
    test_names=['test_pikachu_right_duckll.py','test_pikachu_random_selfplay.py']
    if own_court_penalty:test_names.append('test_pikachu_court_penalty.py')
    if duckll_sampling=='eval_elimination':test_names.append('test_pikachu_eval_elimination.py')
    if frame_penalty:test_names.append('test_pikachu_frame_penalty.py')
    for name in test_names:
        shutil.copy2(root/'tests'/name,validation/name)
    log_names=(('pikachu_court_penalty_tests_20261022.log','pikachu_court_penalty_regression_20261022.log')
        if own_court_penalty else
        ('pikachu_right_duckll_test_20261022.log','pikachu_right_duckll_regression_20261022.log'))
    for name in log_names:
        shutil.copy2(root/'measurements'/name,validation/name)
    if small_batch:
        shutil.copy2(root/'measurements/pikachu_court_penalty_128x32_tests_20261022.log',validation/'current_reward_tests.log')
    if duckll_sampling=='eval_elimination':
        shutil.copy2(root/'measurements/pikachu_eval_elimination_tests_20261022.log',validation/'elimination_tests.log')
        shutil.copy2(root/'measurements/pikachu_eval_elimination_regression_20261022.log',validation/'current_regression.log')
    if frame_penalty:
        shutil.copy2(root/'measurements/pikachu_frame_penalty_tests_20261023.log',validation/'frame_penalty_tests.log')
        shutil.copy2(root/'measurements/pikachu_frame_penalty_regression_20261023.log',validation/'current_frame_regression.log')
    pointer=dict(group=str(group),output=str(output),manifest=str(group/'manifest.json'))
    write(root/'measurements'/('pikachu_prepared_'+label+'.json'),pointer)
    print(json.dumps(dict(**pointer,preview=preview,source_file_count=len(hashes)),indent=2))


if __name__=='__main__':prepare()
