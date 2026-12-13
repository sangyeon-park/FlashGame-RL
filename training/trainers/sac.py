"""Protected, from-scratch CleanRL SAC-discrete baseline for native QWOP."""

from runtime.paths import PROJECT_ROOT, resource_path
from dataclasses import asdict
from datetime import datetime
from collections import deque
from training.fast_checkpoint import save_fast_checkpoint
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from configs.schema import EnvConfig
from envs.qwop.html.env import VectorQWOPEnv, is_better_qwop_evaluation
from training.evaluators.qwop import evaluate_qwop
from runtime.memory import MemoryGate, read, write
from algorithms.sac import SACConfig, SACAgent, Replay, events, replay_transition


def seed_all(config):
    random.seed(config.seed);np.random.seed(config.seed);torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic=config.torch_deterministic


def actor_hash(actor):
    h=hashlib.sha256()
    for key,tensor in actor.state_dict().items():h.update(key.encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path,agent,env_config,frames,metrics,full=False):
    if path.name=='best.pt' and not is_better_qwop_evaluation(metrics,None):raise ValueError('Evaluation does not qualify under the saved best criterion')
    value=dict(algorithm='sac',config=agent.config.to_dict(),env_config=env_config.to_dict(),global_step=frames,
        eval=metrics,model_state_dict={k:v.detach().cpu() for k,v in agent.actor.state_dict().items()},
        initialization='from_scratch_only',scope='Native Chrome CPU single-model greedy evaluation; frame/30Hz nominal time')
    if full:
        value['learner_state']=dict(q1=agent.q1.state_dict(),q2=agent.q2.state_dict(),t1=agent.t1.state_dict(),t2=agent.t2.state_dict(),
            q_optimizer=agent.q_optimizer.state_dict(),actor_optimizer=agent.actor_optimizer.state_dict(),
            alpha_optimizer=agent.alpha_optimizer.state_dict(),log_alpha=agent.log_alpha.detach(),updates=agent.updates,
            target_updates=agent.target_updates)
    tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);tmp.replace(path)


def run_phase(manifest,config,env_config,device,gate,*,preflight,expected_initial_hash=None):
    """Each invocation starts new networks, optimizers, empty replay and counters."""
    seed_all(config);agent=SACAgent(config,device);initial_hash=actor_hash(agent.actor)
    if expected_initial_hash is not None and initial_hash!=expected_initial_hash:
        raise RuntimeError('Fresh initialization did not reproduce its declared seed')
    output=Path(manifest['jobs'][0]['output']);support=output/'run_support';group=Path(manifest['group'])
    from training.summary import model_diagram
    diagram=model_diagram(agent.actor,env_config)
    if not preflight:
        (output/'startup_summary.txt').write_text(diagram+'\nParameters: '+str(sum(p.numel() for p in agent.actor.parameters()))+'\n'+json.dumps(config.to_dict(),indent=2),encoding='utf8')
        print(diagram,flush=True)
    replay=Replay(config.buffer_size,config.observation_dim,config.seed)
    budget=manifest.get('preflight_frames',24_576) if preflight else config.total_timesteps
    target=math.ceil(budget/config.num_envs)*config.num_envs
    env=None;started=time.perf_counter();frames=0;best=None;last_eval=None
    from training.progress import TrainingProgress
    reporter=TrainingProgress(output,manifest.get('progress_interval',10.),
                              enabled=not preflight and manifest.get('show_progress',True))
    recent=deque(maxlen=100);episode_count=clean_count=timeout_count=0;last_metrics={}
    next_log=10_000;next_eval=config.eval_interval_frames;rollout_seconds=update_seconds=0.
    label='preflight' if preflight else 'running';phase_path=group/'preflight_progress.json' if preflight else output/'status.json'
    try:
        env=VectorQWOPEnv(config.num_envs,env_config,'cpu');obs=env.reset();rng=np.random.default_rng(config.seed)
        with SummaryWriter(str(support/'preflight_tensorboard' if preflight else output/'tensorboard'),max_queue=100,flush_secs=10) as writer:
            if not preflight:
                last_eval=dict(global_step=0,**evaluate_qwop(agent.actor,env_config));write(output/'initial_evaluation.json',last_eval)
            def report(*,force=False,new_best=False):
                elapsed=time.perf_counter()-started
                state=dict(state=label,algorithm='sac',worker_pid=os.getpid(),global_step=frames,physical_frames=frames,decision_steps=frames,
                    total_timesteps=target,requested_total_timesteps=budget,initialization='from_scratch_only',initial_actor_sha256=initial_hash,
                    best_eval=best,latest_eval=last_eval,updates=agent.updates,target_updates=agent.target_updates,
                    replay_size=replay.size,replay_capacity=replay.capacity,replay_bytes=replay.nbytes,
                    episode_count=episode_count,observed_clean_episodes=clean_count,timeout_count=timeout_count,
                    recent_clean_rate=sum(recent)/len(recent) if recent else None,
                    elapsed_seconds=elapsed,remaining_seconds_estimate=(target-frames)/(frames/max(elapsed,1e-9)) if frames else None,
                    rollout_seconds=rollout_seconds,update_seconds=update_seconds,device=str(device),
                    cuda_allocated_mib=torch.cuda.memory_allocated()/2**20 if device.type=='cuda' else 0.,
                    cuda_reserved_mib=torch.cuda.memory_reserved()/2**20 if device.type=='cuda' else 0.,
                    cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.,
                    losses={k:float(v) for k,v in last_metrics.items()})
                write(phase_path,state)
                if not preflight:write(group/'study_status.json',dict(state,jobs=[dict(manifest['jobs'][0],state='running',pid=os.getpid())]))
                reporter.publish(state,force=force,new_best=new_best)
                return state
            report()
            while frames<target:
                gate.wait();before=frames;t=time.perf_counter()
                with torch.no_grad():
                    actions=(torch.from_numpy(rng.integers(0,config.action_dim,config.num_envs)) if before<config.learning_starts
                             else agent.actor.get_action(obs.to(device))[0].cpu())
                result=env.step(actions)
                transition_frames=getattr(result,'transition_frames',None)
                if transition_frames is not None and not torch.all(transition_frames==1):raise RuntimeError('SAC baseline requires exact repeat1 transitions')
                replay.add(*replay_transition(obs,result,actions));obs=result.obs
                frames+=config.num_envs;rollout_seconds+=time.perf_counter()-t
                rows=[]
                for i in torch.where(result.terminated|result.truncated)[0].tolist():
                    success=bool(result.episode_success[i]) and bool(result.terminated[i]) and not bool(result.truncated[i])
                    episode_count+=1;clean_count+=success;timeout_count+=bool(result.truncated[i]);recent.append(success)
                    if not preflight:
                        rows.append(json.dumps(dict(step=frames,frames=int(result.episode_frames[i]),success=success,
                            truncated=bool(result.truncated[i]),score=float(result.episode_score[i]),distance_m=float(result.episode_distance[i]),
                            ep_return=float(result.episode_returns[i])))+'\n')
                if rows:
                    # One append per step rather than one file open per finished episode.
                    with (support/'episodes.jsonl').open('a',encoding='utf8') as f:f.writelines(rows)
                t=time.perf_counter()
                for index in events(before,frames,config.update_frequency,config.learning_starts):
                    gate.wait();last_metrics=agent.update(replay.sample(config.batch_size,device))
                    if index%config.target_network_frequency==0:agent.update_targets()
                update_seconds+=time.perf_counter()-t
                if reporter.due():
                    report()
                if not preflight and frames>=next_eval:
                    gate.wait();last_eval=dict(global_step=frames,**evaluate_qwop(agent.actor,env_config))
                    save_fast_checkpoint(output,last_eval,frames,lambda path: save_checkpoint(path,agent,env_config,frames,last_eval))
                    new_best=is_better_qwop_evaluation(last_eval,best)
                    if new_best:
                        best=dict(last_eval,global_step=frames);save_checkpoint(output/'best.pt',agent,env_config,frames,best)
                    for key in ['score','ep_return','clear_rate','time_100m_seconds','finish_time_seconds','distance_m','mean_step_reward']:
                        if last_eval.get(key) is not None:writer.add_scalar('eval/'+key,last_eval[key],frames)
                    with (support/'evaluations.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(step=frames,**last_eval))+'\n')
                    next_eval+=config.eval_interval_frames
                    report(force=True,new_best=new_best)
                if frames>=next_log or frames==target:
                    state=report()
                    for key,value in last_metrics.items():writer.add_scalar('losses/'+key,float(value),frames)
                    for key in ['updates','replay_size','episode_count','observed_clean_episodes','recent_clean_rate','cuda_allocated_mib','cuda_reserved_mib']:
                        if state[key] is not None:writer.add_scalar('charts/'+key,state[key],frames)
                    writer.add_scalar('charts/SPS',frames/max(state['elapsed_seconds'],1e-9),frames)
                    with (support/('preflight_metrics.jsonl' if preflight else 'training_metrics.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(state)+'\n')
                    next_log+=10_000
            if preflight:
                if agent.updates<1 or agent.target_updates<1:raise RuntimeError('Native preflight did not exercise learning and target replacement')
                if config.autotune and float(last_metrics['policy_entropy'])<1e-6:
                    raise RuntimeError('Native SAC preflight categorical policy saturated despite high target entropy')
                if not all(torch.isfinite(p).all() for network in [agent.actor,agent.q1,agent.q2,agent.t1,agent.t2] for p in network.parameters()):
                    raise RuntimeError('Nonfinite network after native preflight')
                state=report();state['state']='passed';return state
            last_eval=dict(global_step=frames,**evaluate_qwop(agent.actor,env_config))
            save_fast_checkpoint(output,last_eval,frames,lambda path: save_checkpoint(path,agent,env_config,frames,last_eval))
            if is_better_qwop_evaluation(last_eval,best):
                best=dict(last_eval,global_step=frames);save_checkpoint(output/'best.pt',agent,env_config,frames,best)
            save_checkpoint(output/'final.pt',agent,env_config,frames,last_eval,full=True)
            state=report();state.update(state='completed',best_eval=best,final_eval=last_eval,completed_at=datetime.now().astimezone().isoformat())
            write(output/'status.json',state);write(output/'results.json',dict(config=config.to_dict(),env_config=env_config.to_dict(),**state))
            reporter.publish(state,force=True)
            return state
    finally:
        if env is not None:env.close()


def compare(manifest,env_config):
    from models.mlp import build_model
    output=Path(manifest['jobs'][0]['output']);rows=[]
    candidates=[('original_from_scratch_ppo',Path(manifest['baseline'])/'best.pt')]
    if manifest.get('historical_comparison_checkpoint'):candidates.append(('historical_transferred_best',Path(manifest['historical_comparison_checkpoint'])))
    if (output/'best.pt').exists():candidates.append(('from_scratch_sac',output/'best.pt'))
    if (output/'final.pt').exists():candidates.append(('from_scratch_sac_final',output/'final.pt'))
    for key,path in candidates:
        saved=torch.load(path,map_location='cpu',weights_only=False);model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict'])
        metrics=evaluate_qwop(model,env_config);rows.append(dict(key=key,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),evaluation=metrics))
    write(Path(manifest['group'])/'comparison.json',dict(state='completed',runs=rows,qualification='Historical models are read only for comparison, never for training. Frame/30Hz nominal time; one deterministic evaluation each.'))


def analyze_completed(manifest,result,preflight,pipeline_seconds,comparison_seconds):
    """Summarize completed native logs; never initialize or train a new model."""
    group=Path(manifest['group']);output=Path(manifest['jobs'][0]['output']);support=output/'run_support'
    def rows(path):
        if not path.exists():return []
        with path.open(encoding='utf8') as stream:return [json.loads(line) for line in stream if line.strip()]
    metrics=rows(support/'training_metrics.jsonl');evaluations=rows(support/'evaluations.jsonl')
    tail=metrics[-10:];comparison=read(group/'comparison.json');final=result['final_eval'];best=result.get('best_eval')
    final_recheck=next((row for row in comparison.get('runs',[]) if row['key']=='from_scratch_sac_final'),None)
    if final_recheck is None:raise RuntimeError('Missing independent final SAC evaluation')
    if final_recheck['evaluation']['frames']!=final['frames'] or final_recheck['evaluation']['clear_rate']!=final['clear_rate']:
        raise RuntimeError('Final SAC native evaluation changed on independent replay')
    analysis=dict(state='completed',initialization='from_scratch_only',physical_frames=result['global_step'],
        updates=result['updates'],post_warmup_utd=1/manifest['sac_config']['update_frequency'],
        pipeline_wall_seconds=pipeline_seconds,main_elapsed_seconds=result['elapsed_seconds'],
        preflight_seconds=preflight['elapsed_seconds'],comparison_seconds=comparison_seconds,
        update_region_seconds=result['update_seconds'],rollout_region_seconds=result['rollout_seconds'],
        update_region_qualification='Includes replay sampling, gradient work, target replacement and memory-protection waits.',
        best_eval=best,final_eval=final,independent_final_eval=final_recheck['evaluation'],
        independent_final_sha256=final_recheck['sha256'],
        highest_periodic_evaluation_distance_m=max((row['distance_m'] for row in evaluations),default=None),
        observed_training_episodes=result['episode_count'],observed_training_clean_landings=result['observed_clean_episodes'],
        recent_training_clean_rate=result['recent_clean_rate'],
        tail_metrics={key:float(np.mean([row['losses'][key] for row in tail])) for key in
            ['qf1_loss','qf2_loss','actor_loss','alpha','policy_entropy','qf1_values','qf2_values']} if tail else {},
        comparison=comparison,
        conclusion=('A native clean-landing best was found; assess its landing time against historical baselines.' if best
            else 'No periodic native clean-landing evaluation succeeded; no best checkpoint exists. Training episode outcomes and final policy evaluation must be distinguished.'),
        qualification='One seed and one deterministic episode per evaluation; not a general success-rate estimate. Frame/30Hz nominal game time, not original-browser RTA. SAC gamma.99/entropy objective differs from pure undiscounted completion time.')
    write(group/'analysis.json',analysis)
    lines=['# QWOP SAC short-run analysis','',analysis['conclusion'],'',
        f"- From scratch; physical frames: {result['global_step']}; updates: {result['updates']}; UTD: {analysis['post_warmup_utd']}",
        f"- Pipeline wall time including preflight/comparison: {pipeline_seconds/60:.2f} min",
        f"- Native final: distance {final['distance_m']:.3f} m; clean landing {final['clear_rate']}; 100m time {final.get('time_100m_seconds')}; landing time {final.get('finish_time_seconds')}",
        f"- Highest periodic evaluation distance: {analysis['highest_periodic_evaluation_distance_m']}",
        f"- Observed training clean episodes: {result['observed_clean_episodes']} / {result['episode_count']}",'',
        '## Independent checkpoint comparisons','',
        '| Model | Distance (m) | Native clean landing | 100m (s) | Landing (s) |',
        '|---|---:|---:|---:|---:|']
    for row in comparison['runs']:
        evaluation=row['evaluation'];lines.append(f"| {row['key']} | {evaluation['distance_m']:.3f} | {evaluation['clear_rate']} | {evaluation.get('time_100m_seconds')} | {evaluation.get('finish_time_seconds')} |")
    lines.extend(['',analysis['qualification'],'','Recent Q/actor/entropy metrics are in analysis.json.'])
    (group/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return analysis


def pipeline(manifest):
    pipeline_started=time.perf_counter()
    if any(k in manifest for k in ['source_best','value_calibration','resume','search_config']):raise ValueError('From scratch only; pretrained initialization forbidden')
    config=SACConfig(**manifest['sac_config']);config.validate();env_config=EnvConfig(**manifest['jobs'][0]['env_config']);env_config.validate()
    from envs.registry import game_definition
    if not env_config.completion_time_objective or env_config.qwop_action_repeat!=1 or (config.observation_dim,config.action_dim)!=game_definition('qwop').dimensions(env_config):
        raise ValueError('SAC baseline requires matching completion-time QWOP inputs, 16 actions and repeat1')
    device=torch.device(manifest['jobs'][0]['device']);torch.set_num_threads(1)
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable; do not silently change device')
        torch.cuda.set_per_process_memory_fraction(.6,0);torch.cuda.reset_peak_memory_stats()
    output=Path(manifest['jobs'][0]['output']);support=output/'run_support';group=Path(manifest['group'])
    gate=MemoryGate(support/'memory_gate.json');gate.wait()
    from games.qwop.html.runtimes.chrome import ChromeRuntime
    from envs.qwop.html.backends import VectorProcessQWOPEnv
    original_eval=ChromeRuntime.eval;original_dispatch=VectorProcessQWOPEnv._dispatch
    def guarded_eval(runtime,code):gate.wait();return original_eval(runtime,code)
    def guarded_dispatch(runtime,command):gate.wait();return original_dispatch(runtime,command)
    ChromeRuntime.eval=guarded_eval;VectorProcessQWOPEnv._dispatch=guarded_dispatch
    try:
        resolved=dict(config=asdict(config),env_config=env_config.to_dict(),initialization='from_scratch_only',
            architecture=f'Three independent {config.observation_dim}->{config.hidden_size}ReLU->{config.hidden_size}ReLU->16 MLPs: actor,Q1,Q2; two frozen-gradient Q targets; Kaiming initialization, noLayerNorm',
            reference=manifest['cleanrl_reference'],cuda_allocator_fraction=.6,
            differences=manifest['differences_from_cleanrl'],gamma_entropy_qualification='CleanRL gamma.99/autotuned entropy retained; this soft discounted objective is not exactly pure finite completion-time return')
        write(support/'resolved_config.json',resolved);write(output/'config.json',resolved);print(json.dumps(resolved),flush=True)
        preflight=run_phase(manifest,config,env_config,device,gate,preflight=True);write(group/'preflight.json',preflight)
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        result=run_phase(manifest,config,env_config,device,gate,preflight=False,expected_initial_hash=preflight['initial_actor_sha256'])
        if result['initial_actor_sha256']!=preflight['initial_actor_sha256']:raise RuntimeError('Fresh initialization did not reproduce its declared seed')
        comparison_started=time.perf_counter();compare(manifest,env_config)
        comparison_seconds=time.perf_counter()-comparison_started
        result.update(pipeline_wall_seconds=time.perf_counter()-pipeline_started,preflight_seconds=preflight['elapsed_seconds'],
                      comparison_seconds=comparison_seconds)
        analyze_completed(manifest,result,preflight,result['pipeline_wall_seconds'],comparison_seconds)
        write(output/'results.json',dict(read(output/'results.json'),pipeline_wall_seconds=result['pipeline_wall_seconds'],
            preflight_seconds=result['preflight_seconds'],comparison_seconds=comparison_seconds,analysis=str(group/'analysis.json')))
        write(group/'study_status.json',dict(result,jobs=[dict(manifest['jobs'][0],state='completed',pid=os.getpid(),exit_code=0)]))
        return 0
    except BaseException as error:
        status=read(output/'status.json');status.update(state='failed',error=repr(error),worker_pid=os.getpid())
        write(output/'status.json',status);write(group/'study_status.json',dict(status,jobs=[dict(manifest['jobs'][0],state='failed',pid=os.getpid(),exit_code=1)]))
        if not read(group/'preflight.json'):write(group/'preflight.json',dict(state='failed',error=repr(error)))
        raise
    finally:
        ChromeRuntime.eval=original_eval;VectorProcessQWOPEnv._dispatch=original_dispatch
