"""One fresh right-court PPO study ending only after two strict DuckLL sweeps."""
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import shutil
import time


def now():return datetime.now().astimezone().isoformat()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    from training.checkpoints import write_json
    write_json(Path(path),value)


def prepare():
    import torch
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.pikachu_volleyball.mastery import VIDEO_ORDER,MasteryDuckLLBatch
    from models.registry import build_model
    from runtime.model_hash import model_hash
    from runtime.paths import PROJECT_ROOT
    from runtime.snapshot import freeze_sources
    root=PROJECT_ROOT;stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    config=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,
        hidden_size=128,learning_rate=.0001,num_envs=128,num_steps=32,
        num_minibatches=32,update_epochs=2,gamma=1.,gae_lambda=.95,
        seed=8,eval_interval=244,plasticity_interval=76)
    envconfig=PikachuConfig(opponent='duckll13',learner_side='right',
        eval_opponent='duckll13',eval_learner_side='right',eval_episodes=20,
        eval_batch_profiles=True,duckll_sampling='uniform',random_ball_x=True,
        frame_penalty=0.,own_court_penalty=0.)
    config.validate();envconfig.validate()
    settings=dict(order=list(VIDEO_ORDER),pass_wins=13,pass_streak=2,
        current_probability=.75,ball_jitter=12,player_jitter=4)
    node=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
    if not node:raise FileNotFoundError('Set FLASHGAME_NODE')
    torch.set_num_threads(1);torch.manual_seed(config.seed)
    model=build_model(config.to_dict())
    env=MasteryDuckLLBatch(envconfig,config.num_envs,'cpu',seed=config.seed,settings=settings)
    try:
        obs=env.reset(seed=config.seed); initial_metadata=env.training_metadata()
        assert (obs[:,-1]==1).all()
        raw=env.raw_observations
        start_preview=dict(self_x=[float(raw[:,0].min()),float(raw[:,0].max())],
            opponent_x=[float(raw[:,13].min()),float(raw[:,13].max())],
            ball_x=[float(raw[:,26].min()),float(raw[:,26].max())])
    finally:env.close()
    group=root/'measurements'/('pikachu_ppo_duckll_mastery_seed8_'+stamp)
    output=root/'runs/pikachu-volleyball'/('ppo_right_duckll_mastery_sparse_128x32_seed8_'+stamp)
    group.mkdir();source=group/'source';hashes=freeze_sources(source)
    (group/'runtime_bin').mkdir();shutil.copy2(node,group/'runtime_bin/node.exe')
    shutil.copy2(root/'measurements/pikachu_ppo_independent_selfplay_20261021_212749/launch_detached.py',group/'launch_detached.py')
    manifest=dict(pikachu_duckll_mastery=True,project_root=str(root),group=str(group),
        baseline=read(root/'measurements/pikachu_gamma1_campaign.json')['predecessor']['output'],
        initial_model_sha256=model_hash(model),fresh_only=True,final_audit_matches=260,
        jobs=[dict(source_root=str(source),output=str(output),config=config.to_dict(),
            env_config=envconfig.to_dict(),requested_total_timesteps=None)],
        mastery_settings=settings,goal=dict(selection_seed=10001,confirmation_seed_start=20001,
            profiles=13,matches_per_profile=20,matches_per_initial_serve=10,
            required_win_rate=1.,require_same_checkpoint=True,require_no_timeout=True,
            step_budget=None,stop='260/260 selection sweep plus260/260 on a new confirmation seed; then frozen best/final audits',
            after_completion='Stop. No self-play or next experiment.'),
        initialization='Fresh seed8; no checkpoint/optimizer/RNG transfer.',
        video_source='https://www.youtube.com/watch?v=-_GaKN6wric',
        source_scope='Description plus observed4-6minute training slides; PPO gamma/lambda/batch not publicly established.',
        initialization_preview=initial_metadata,start_preview=start_preview,
        stop_policy='No fixed30m stop; one continuing PPO optimizer until strict goal or explicit cancellation/error. Never auto-restart or change settings.')
    write(group/'manifest.json',manifest);write(group/'source_manifest.json',hashes)
    write(group/'preview.json',dict(model=str(model),parameters=sum(p.numel() for p in model.parameters()),
        config=config.to_dict(),env_config=envconfig.to_dict(),runtime_settings=settings,
        initial_model_sha256=model_hash(model),start_preview=start_preview))
    validation=group/'validation';validation.mkdir()
    for name in ('test_pikachu_mastery.py','test_pikachu_gamma_followup.py'):
        shutil.copy2(root/'tests'/name,validation/name)
    pointer=dict(group=str(group),output=str(output),manifest=str(group/'manifest.json'))
    write(root/'measurements/pikachu_prepared_mastery.json',pointer)
    print(json.dumps(dict(**pointer,parameters=sum(p.numel() for p in model.parameters()),source_files=len(hashes)),indent=2))


def certify(model, envconfig, evaluation, output, global_step, attempt, evaluator):
    from envs.pikachu_volleyball.mastery import full_sweep
    if not full_sweep(evaluation,side=envconfig.eval_learner_side):return None
    seed=20001+attempt
    confirmation=evaluator(model,envconfig,seed=seed)
    passed=full_sweep(confirmation,side=envconfig.eval_learner_side)
    record=dict(global_step=int(global_step),confirmation_seed=seed,passed=passed,
        selection_wins=evaluation['wins'],confirmation=confirmation)
    write(Path(output)/('confirmation_'+str(global_step)+'.json'),record)
    return record


def run_training(manifest, *, evaluator=None, max_updates_for_test=None):
    import numpy as np
    import torch
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.pikachu_volleyball.mastery import MasteryDuckLLBatch,full_sweep
    from envs.pikachu_volleyball.evaluate import evaluate
    from runtime.model_hash import model_hash
    from runtime.memory import MemoryGate
    from training.checkpoints import atomic_torch_save
    from training.metrics import measure_plasticity
    from torch.utils.tensorboard import SummaryWriter
    evaluator=evaluator or evaluate
    pair_mode=manifest.get('evaluation_mode')=='cuda_stage_pairs'
    group=Path(manifest['group']);job=manifest['jobs'][0];output=Path(job['output'])
    config=PPOConfig(**job['config']);envconfig=PikachuConfig(**job['env_config'])
    device=manifest.get('device','cpu')
    if envconfig.backend=='cuda':
        from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
        environment_class=CudaMasteryDuckLLBatch
    else:environment_class=MasteryDuckLLBatch
    if output.exists():raise RuntimeError('Fresh mastery output already exists; refusing resume')
    output.mkdir(parents=True)
    if manifest.get('resume_checkpoint'):
        predecessor=Path(manifest['resume_checkpoint']).parent
        for filename in ('stage_evaluations.jsonl','learning.jsonl'):
            if (predecessor/filename).exists():shutil.copy2(predecessor/filename,output/filename)
        if (predecessor/'tensorboard').exists():shutil.copytree(predecessor/'tensorboard',output/'tensorboard')
    torch.set_num_threads(1);torch.manual_seed(config.seed);np.random.seed(config.seed)
    agent=make_algorithm(config,device,game=envconfig.game)
    initial_hash=model_hash(agent.model)
    if initial_hash!=manifest['initial_model_sha256']:raise RuntimeError('Initialization hash mismatch')
    write(output/'config.json',dict(config=config.to_dict(),env_config=envconfig.to_dict(),
        initial_model_sha256=initial_hash,runtime_settings=manifest['mastery_settings'],
        environment_class=environment_class.__name__,device=device,evaluation_mode=manifest.get('evaluation_mode','full260'),
        requested_total_timesteps=None,goal=manifest['goal']))
    (output/'startup_summary.txt').write_text(str(agent.model)+'\n'+json.dumps(manifest,indent=2),encoding='utf-8')
    env=environment_class(envconfig,config.num_envs,device,seed=config.seed,settings=manifest['mastery_settings'])
    gate=MemoryGate(group/'memory_gate.json'); diagnostic_rng=np.random.default_rng(config.seed^0x504C4153)
    started=time.perf_counter();latest=best=None;best_score=-float('inf');step=0;attempt=0;certificate=None
    latest_stage=best_stage=None;best_stage_score=(-1,-1,-float('inf'))
    last_print=0.;iteration=0
    resume=None
    if manifest.get('resume_checkpoint'):
        resume=torch.load(manifest['resume_checkpoint'],map_location=device,weights_only=False)
        if resume['config']!=config.to_dict():raise RuntimeError('Resume PPO settings differ')
        previous_env=dict(resume['env_config']);previous_env['eval_max_steps']=envconfig.eval_max_steps
        if previous_env!=envconfig.to_dict():raise RuntimeError('Resume changed training environment')
        agent.model.load_state_dict(resume['model_state_dict']);agent.optimizer.load_state_dict(resume['optimizer_state_dict'])
        step=int(resume['global_step']);iteration=step//config.batch_size
        metadata=resume['mastery_state']['evaluation_curriculum']
        env.passed=list(metadata['passed_stages']);env.stage_history=list(metadata['history'])
        env.stage_index=min(len(env.passed),12);env.stage_streak=metadata['stage_streak']
        env.evaluation_rates=dict(metadata['evaluation_win_rates']);env._sampling_weights()
        # Prior capped evaluations cannot select/certify an unlimited-evaluation checkpoint.
        attempt=0
        started-=float(manifest.get('prior_elapsed_seconds',0))+max(0.,time.time()-manifest.get('prior_status_wall_time',time.time()))
    def save(name,evaluation):
        atomic_torch_save(dict(config=config.to_dict(),env_config=envconfig.to_dict(),
            model_state_dict=agent.model.state_dict(),optimizer_state_dict=agent.optimizer.state_dict(),
            global_step=step,iteration=iteration,eval=evaluation,mastery_state=env.training_metadata(),
            training_state=dict(torch_rng_state=torch.get_rng_state(),numpy_rng_state=np.random.get_state(),
                diagnostic_rng_state=diagnostic_rng.bit_generator.state,
                cuda_rng_state=torch.cuda.get_rng_state() if device=='cuda' else None)),output/name)
    def publish(state):
        value=dict(state=state,algorithm='ppo',global_step=step,total_timesteps=None,
            elapsed_seconds=time.perf_counter()-started,timesteps_per_second=step/max(time.perf_counter()-started,1e-9),
            latest_eval=latest,best_eval=best,environment_training=env.training_metadata(),
            latest_stage_eval=latest_stage,best_stage_eval=best_stage,
            goal=manifest['goal'],confirmation_attempts=attempt,
            stop_condition='Two full260-match sweeps at100% on the same model; no fixed step budget')
        write(output/'status.json',value)
        return value
    try:
        obs=env.reset(seed=config.seed)
        if resume is not None:
            rng=resume['training_state'];torch.set_rng_state(rng['torch_rng_state'].cpu())
            np.random.set_state(rng['numpy_rng_state']);diagnostic_rng.bit_generator.state=rng['diagnostic_rng_state']
            if device=='cuda':torch.cuda.set_rng_state(rng['cuda_rng_state'].cpu())
            write(output/'resume_audit.json',dict(checkpoint=manifest['resume_checkpoint'],global_step=step,
                optimizer_restored=True,curriculum_restored=True,training_rallies_reset=True,
                environment_rng_reseeded=True,evaluation_history_reset=True,model_sha256=model_hash(agent.model)))
        write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),started_at=now(),initial_model_sha256=initial_hash))
        with SummaryWriter(str(output/'tensorboard')) as writer:
            for iteration in itertools.count(iteration+1):
                gate.wait()
                if (group/'stop_requested.json').exists():
                    save('interrupted.pt',latest);publish('interrupted')
                    raise RuntimeError('Explicit stop_requested.json; saved interrupted checkpoint')
                if device=='cuda':rally_metrics=torch.zeros(5,device=device)
                for t in range(config.num_steps):
                    outcome=env.step(agent.act(t,obs))
                    agent.record_outcomes(t,outcome.rewards,outcome.terminated,outcome.truncated,outcome.final_obs)
                    obs=outcome.obs;step+=config.num_envs
                    if device=='cuda':
                        done=outcome.terminated
                        rally_metrics+=torch.stack((done.sum(),(outcome.episode_returns*done).sum(),
                            (outcome.episode_frames*done).sum(),(outcome.episode_success&done).sum(),
                            (outcome.task_timeouts&done).sum()))
                    else:
                        for ret,length,won in zip(outcome.episode_returns[outcome.terminated].tolist(),
                                outcome.episode_frames[outcome.terminated].tolist(),outcome.episode_success[outcome.terminated].tolist()):
                            writer.add_scalar('train/episode_return',ret,step)
                            writer.add_scalar('train/rally_frames',length,step)
                            writer.add_scalar('train/rally_win',float(won),step)
                if device=='cuda':
                    count,ret,length,won,timeouts=rally_metrics.cpu().tolist()
                    if count:
                        for key,value in dict(episode_return=ret/count,rally_frames=length/count,rally_win=won/count,
                                rally_timeout_rate=timeouts/count,completed_rallies=count).items():writer.add_scalar('train/'+key,value,step)
                agent.learn(agent.compute_returns(obs))
                for key,value in agent.last_learning_metrics.items():
                    if isinstance(value,(int,float)) and np.isfinite(value):writer.add_scalar('losses/'+key,value,step)
                if iteration==1 or iteration%config.plasticity_interval==0:
                    for key,value in measure_plasticity(agent.model,agent.obs_buf,diagnostic_rng).items():
                        writer.add_scalar('plasticity/'+key,value,step)
                if device=='cuda':
                    with (output/'learning.jsonl').open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps(dict(iteration=iteration,global_step=step,
                            metrics=agent.last_learning_metrics,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))+'\n')
                if iteration%config.eval_interval==0:
                    publish('evaluating')
                    write(group/'study_status.json',dict(state='evaluating',pipeline_pid=os.getpid(),global_step=step))
                    repairing=bool(getattr(env,'repair_target',None))
                    if pair_mode and (len(env.passed)<13 or repairing):
                        from dataclasses import replace
                        from envs.pikachu_volleyball.mastery import VIDEO_ORDER
                        evaluated_index=env.stage_index;stage=env.repair_target if repairing else VIDEO_ORDER[evaluated_index]
                        latest_stage=dict(evaluator(agent.model,replace(envconfig,eval_episodes=2),seed=10001,profiles=[stage]),global_step=step)
                        update=(env.on_repair_evaluation if repairing else env.on_stage_evaluation)(latest_stage,global_step=step)
                        with (output/('repair_evaluations.jsonl' if repairing else 'stage_evaluations.jsonl')).open('a',encoding='utf-8') as stream:
                            stream.write(json.dumps(dict(evaluation=latest_stage,curriculum=update))+'\n')
                        writer.add_scalar('eval/stage_pair_win_rate',latest_stage['match_win_rate'],step)
                        writer.add_scalar('eval/passed_stages',len(env.passed),step)
                        stage_score=(evaluated_index,latest_stage['wins'],latest_stage.get('mean_point_difference',-15))
                        if stage_score>best_stage_score:
                            best_stage_score=stage_score;best_stage=latest_stage;save('best_stage.pt',latest_stage)
                        if update['passed']:save(('repair_' if repairing else 'stage_')+stage.replace('+','_')+'_passed.pt',latest_stage)
                        save('latest.pt',latest_stage)
                        write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),global_step=step))
                        publish('running')
                        if max_updates_for_test is not None and iteration>=max_updates_for_test:
                            raise RuntimeError('Test-only update limit; goal not certified')
                        if not (getattr(env,'targeted_repair',False) and len(env.passed)==13 and update['passed']):continue
                    latest=dict(evaluator(agent.model,envconfig,seed=10001),global_step=step)
                    update=env.on_evaluation(latest,global_step=step)
                    with (output/'evaluations.jsonl').open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps(dict(evaluation=latest,curriculum=update))+'\n')
                    writer.add_scalar('eval/match_win_rate',latest['match_win_rate'],step)
                    writer.add_scalar('eval/levels_swept',latest['levels_swept'],step)
                    for profile,row in latest['by_opponent'].items():
                        writer.add_scalar('eval/opponents/'+profile+'/win_rate',row['win_rate'],step)
                    if latest['selection_score']>best_score:
                        best=latest;best_score=latest['selection_score'];save('best.pt',best)
                    save('latest.pt',latest)
                    certification=(None if manifest.get('require_all_stage_gates') and len(env.passed)!=13 else
                        certify(agent.model,envconfig,latest,output,step,attempt,evaluator))
                    if certification is not None:
                        attempt+=1
                        if certification['passed']:
                            certificate=certification;best=latest
                            save('best.pt',best);save('final.pt',latest)
                            write(output/'goal_certificate.json',dict(**certificate,
                                model_sha256=model_hash(agent.model),selection=latest))
                            break
                        if getattr(env,'targeted_repair',False):
                            update=env.on_evaluation(certification['confirmation'],global_step=step)
                    if update.get('training_reset_required'):
                        # At this optimizer boundary discard in-flight rallies so every
                        # subsequent training transition uses only the selected opponent.
                        obs=env.reset()
                        with (output/'repair_transitions.jsonl').open('a',encoding='utf-8') as stream:
                            stream.write(json.dumps(dict(**update,training_worlds_reset=True,
                                reason='confirmation_failure' if certification is not None else 'selection_failure'))+'\n')
                        save('latest.pt',latest)
                    write(group/'study_status.json',dict(state='training',pipeline_pid=os.getpid(),global_step=step))
                value=publish('running')
                if time.perf_counter()-last_print>=10:
                    print(json.dumps(dict(step=step,elapsed=value['elapsed_seconds'],
                        fps=value['timesteps_per_second'],stage=env.training_metadata()['evaluation_curriculum']['stage'],
                        latest_wins=latest['wins'] if latest else None)),flush=True)
                    last_print=time.perf_counter()
                if max_updates_for_test is not None and iteration>=max_updates_for_test:
                    raise RuntimeError('Test-only update limit; goal not certified')
        if certificate is None:raise RuntimeError('Loop ended without strict certification')
        write(group/'study_status.json',dict(state='final_audit',pipeline_pid=os.getpid(),global_step=step))
        from models.registry import build_model
        audits={}
        for name in ('best','final'):
            checkpoint=torch.load(output/(name+'.pt'),map_location='cpu',weights_only=False)
            model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'])
            if model_hash(model)!=model_hash(agent.model):raise RuntimeError('Certified checkpoint changed')
            audits[name]=evaluator(model,envconfig,seed=10001)
            if not full_sweep(audits[name],side=envconfig.eval_learner_side):raise RuntimeError('Frozen checkpoint failed repeat audit')
            write(output/(name+'_duckll260.json'),dict(checkpoint=str(output/(name+'.pt')),
                checkpoint_global_step=step,eval_config=envconfig.to_dict(),evaluation=audits[name]))
        value=publish('completed');value['stop_reason']='duckll13_selection_and_confirmation_100pct'
        value['certificate']=dict(confirmation_seed=certificate['confirmation_seed'],global_step=step)
        write(output/'status.json',value)
        write(group/'study_status.json',dict(state='completed',pipeline_pid=os.getpid(),global_step=step,
            finished_at=now(),initial_model_sha256=initial_hash,confirmation_seed=certificate['confirmation_seed'],
            final_audits={k:{x:v[x] for x in ('wins','losses','timeouts','matches','match_win_rate')} for k,v in audits.items()}))
        return 0
    except BaseException as error:
        if (output/'status.json').exists():
            value=read(output/'status.json');value.update(state='failed',error=repr(error));write(output/'status.json',value)
        write(group/'study_status.json',dict(state='failed',pipeline_pid=os.getpid(),error=repr(error),at=now()))
        raise
    finally:env.close()


def pipeline(manifest):
    import numpy as np
    import torch
    from algorithms.registry import make_algorithm
    from configs.schema import PPOConfig
    from envs.pikachu_volleyball.config import PikachuConfig
    from envs.pikachu_volleyball.mastery import MasteryDuckLLBatch
    from runtime.model_hash import model_hash
    job=manifest['jobs'][0];group=Path(manifest['group'])
    config=PPOConfig(**job['config']);envconfig=PikachuConfig(**job['env_config'])
    torch.set_num_threads(1);torch.manual_seed(config.seed);np.random.seed(config.seed)
    agent=make_algorithm(config,'cpu',game=envconfig.game)
    if model_hash(agent.model)!=manifest['initial_model_sha256']:raise RuntimeError('Preflight model hash mismatch')
    env=MasteryDuckLLBatch(envconfig,config.num_envs,'cpu',seed=config.seed,settings=manifest['mastery_settings'])
    started=time.perf_counter()
    try:
        obs=env.reset(seed=config.seed)
        for t in range(config.num_steps):
            r=env.step(agent.act(t,obs));agent.record_outcomes(t,r.rewards,r.terminated,r.truncated,r.final_obs);obs=r.obs
        agent.learn(agent.compute_returns(obs))
        if not all(torch.isfinite(p).all() for p in agent.model.parameters()):raise RuntimeError('Nonfinite preflight')
        write(group/'preflight.json',dict(passed=True,discarded=True,transitions=config.batch_size,
            initial_model_sha256=manifest['initial_model_sha256'],config=config.to_dict(),
            env_config=envconfig.to_dict(),runtime_settings=manifest['mastery_settings'],
            learning_metrics=agent.last_learning_metrics,environment_training=env.training_metadata(),
            elapsed_seconds=time.perf_counter()-started))
    finally:env.close()
    del env,agent
    return run_training(manifest)


if __name__=='__main__':prepare()
