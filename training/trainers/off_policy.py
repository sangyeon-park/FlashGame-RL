"""Native QWOP runner/profiler for explicit Flash/TD3 adaptations.

prepare only writes a reviewable plan; no unattended training is started.
Launch prepared plans with the existing bounded qwop_study_launch module.
"""

from runtime.paths import PROJECT_ROOT, resource_path
from training.fast_checkpoint import save_fast_checkpoint
import argparse
from dataclasses import replace
from datetime import datetime
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import hashlib
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from configs.schema import EnvConfig
from algorithms.off_policy import FastConfig, FastReplay, build_fast_agent, build_fast_actor, collect_events
from envs.qwop.html.env import VectorQWOPEnv, is_better_qwop_evaluation
from training.evaluators.qwop import evaluate_qwop
from runtime.memory import MemoryGate, read, write
from training.trainers.sac import actor_hash
from algorithms.sac import replay_transition


def seed(c):
    random.seed(c.seed);np.random.seed(c.seed);torch.manual_seed(c.seed)
    torch.backends.cudnn.deterministic=True


def save(path,agent,env,frames,metrics):
    if path.name=='best.pt' and not is_better_qwop_evaluation(metrics,None):raise ValueError('Evaluation does not qualify under the saved best criterion')
    ckpt=dict(algorithm=agent.config.algorithm,config=agent.config.to_dict(),env_config=env.to_dict(),
        model_state_dict={k:v.detach().cpu() for k,v in agent.actor.state_dict().items()},
        global_step=frames,eval=metrics,initialization='from_scratch_only',
        qualification='QWOP research adaptation, not original continuous-control paper reproduction')
    tmp=path.with_suffix('.pt.tmp');torch.save(ckpt,tmp);tmp.replace(path)


def independent_eval(agent,env):
    cpu=build_fast_actor(agent.config);cpu.load_state_dict(agent.actor.state_dict());cpu.eval()
    return evaluate_qwop(cpu,env)


def profile(manifest,c,envc,device,gate):
    """Bounded fresh synthetic updates plus native physics/inference probes.

    Neither observations nor models from previous training are loaded. This is
    a throughput/numerical probe, not evidence of a successful running policy.
    """
    group=Path(manifest['group']);rows=[];native=[]
    algorithms=manifest.get('profile_algorithms',[c.algorithm])
    for algorithm in algorithms:
        cfg=FastConfig() if algorithm=='flashsac_discrete' else FastConfig.td3()
        seed(cfg);gate.wait();agent=build_fast_agent(cfg,device)
        replay=FastReplay(cfg,65536);rng=np.random.default_rng(cfg.seed)
        obs=rng.normal(size=(65536,cfg.observation_dim)).astype('float32')
        actions=rng.integers(0,16,65536) if algorithm=='flashsac_discrete' else rng.uniform(-1,1,(65536,4)).astype('float32')
        replay.add(obs,obs*.99,actions,rng.normal(scale=.01,size=65536).astype('float32'),rng.random(65536)<.01)
        times=[];data=replay.sample(cfg.batch_size,device)
        for _ in range(4):agent.update(data)
        for _ in range(3):
            gate.wait();torch.cuda.synchronize();t=time.perf_counter()
            for _ in range(8):agent.update(replay.sample(cfg.batch_size,device))
            torch.cuda.synchronize();times.append((time.perf_counter()-t)/8)
        row=dict(algorithm=algorithm,config=cfg.to_dict(),median_update_seconds=float(np.median(times)),
            update_seconds=times,peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20,
            parameters_actor=sum(p.numel() for p in agent.actor.parameters()),
            parameters_critic=sum(p.numel() for p in agent.q.parameters()))
        rows.append(row);write(group/'profile_progress.json',dict(state='profiling',rows=rows))
        # Discard synthetic learner, then probe a fresh native learner.
        del agent,replay,data,obs;gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        seed(cfg);agent=build_fast_agent(cfg,device);env=None
        try:
            env=VectorQWOPEnv(128,envc,'cpu');obs=env.reset();done=None
            action_seconds=step_seconds=0.;native_frames=8192;small=FastReplay(cfg,8192)
            for _ in range(native_frames//128):
                gate.wait();torch.cuda.synchronize();t=time.perf_counter()
                with torch.no_grad():keys,stored=agent.act(obs.to(device),done)
                keys=keys.cpu();stored=stored.cpu();torch.cuda.synchronize();action_seconds+=time.perf_counter()-t
                t=time.perf_counter();result=env.step(keys);step_seconds+=time.perf_counter()-t
                transition=replay_transition(obs,result,keys,envc.finite_qwop_task)
                small.add(transition[0],transition[1],stored.numpy(),transition[3],transition[4])
                if agent.reward_scale:agent.reward_scale.observe(transition[3],transition[4])
                obs=result.obs;done=result.terminated|result.truncated
            # Native replay gradients are checked separately from synthetic timing.
            for _ in range(4):last=agent.update(small.sample(cfg.batch_size,device))
            native.append(dict(algorithm=algorithm,frames=native_frames,action_seconds=action_seconds,
                physics_seconds=step_seconds,losses={k:float(v) for k,v in last.items()},
                scope='Fresh original-start native128 worlds; four gradient probes, no checkpoint saved'))
        finally:
            if env is not None:env.close()
        del agent,small;gc.collect();torch.cuda.empty_cache()
    for row,n in zip(rows,native):
        cfg=FastConfig(**row['config']);row['projections']=[]
        for budget in [420096,5000064,29999104]:
            updates=collect_events(0,budget,cfg)
            seconds=updates*row['median_update_seconds']+budget/n['frames']*(n['action_seconds']+n['physics_seconds'])
            row['projections'].append(dict(physical_frames=budget,updates=updates,
                update_hours=updates*row['median_update_seconds']/3600,estimated_core_hours=seconds/3600))
    report=dict(state='completed',rows=rows,native=native,
        qualification='Measured FP32 eager on this GPU, includes replay sampling and finite checks. Projection excludes initialization/evaluation/memory pressure. Native probes are numerical tests, not trained performance.',
        device=torch.cuda.get_device_name(),bf16_supported=torch.cuda.is_bf16_supported())
    write(group/'profile.json',report);write(group/'study_status.json',dict(state='completed',worker_pid=os.getpid(),profile=str(group/'profile.json')))
    return 0


def run_phase(manifest,c,envc,device,gate,preflight=False,expected_hash=None):
    seed(c);agent=build_fast_agent(c,device);initial_hash=actor_hash(agent.actor)
    if expected_hash and initial_hash!=expected_hash:raise RuntimeError('Fresh seed initialization changed')
    output=Path(manifest['jobs'][0]['output']);group=Path(manifest['group']);support=output/'run_support'
    from training.summary import model_diagram
    diagram=model_diagram(agent.actor,envc)
    if not preflight:
        (output/'startup_summary.txt').write_text(diagram+'\nParameters: '+str(sum(p.numel() for p in agent.actor.parameters()))+'\n'+json.dumps(c.to_dict(),indent=2),encoding='utf8')
        print(diagram,flush=True)
    replay=FastReplay(c);budget=manifest.get('preflight_frames',131072) if preflight else c.total_timesteps
    total=math.ceil(budget/c.num_envs)*c.num_envs;frames=0;best=None;latest=None;env=None;metrics={}
    episodes=clears=timeouts=0;rollout=update=0.;started=time.perf_counter();next_log=10000;next_eval=c.eval_interval_frames
    path=group/'preflight_progress.json' if preflight else output/'status.json'
    from training.progress import TrainingProgress
    reporter=TrainingProgress(output,manifest.get('progress_interval',10.),
                              enabled=not preflight and manifest.get('show_progress',True))
    def report(state,*,force=False,new_best=False):
        result=dict(state=state,algorithm=c.algorithm,worker_pid=os.getpid(),global_step=frames,
            physical_frames=frames,decision_steps=frames,total_timesteps=total,updates=agent.updates,
            initial_actor_sha256=initial_hash,initialization='from_scratch_only',replay_bytes=replay.nbytes,
            replay_size=replay.size,episode_count=episodes,observed_clean_episodes=clears,timeout_count=timeouts,
            best_eval=best,latest_eval=latest,elapsed_seconds=time.perf_counter()-started,
            rollout_seconds=rollout,update_seconds=update,losses={k:float(v) for k,v in metrics.items()})
        speed=frames/max(result['elapsed_seconds'],1e-9)
        result.update(timesteps_per_second=speed,
                      remaining_seconds_estimate=max(0,total-frames)/speed if speed else None)
        write(path,result)
        if not preflight:write(group/'study_status.json',result)
        reporter.publish(result,force=force,new_best=new_best)
        return result
    try:
        env=VectorQWOPEnv(c.num_envs,envc,'cpu');obs=env.reset();done=None
        rng=np.random.default_rng(c.seed)
        with SummaryWriter(str(support/'preflight_tensorboard' if preflight else output/'tensorboard')) as writer:
            report('preflight' if preflight else 'running')
            while frames<total:
                gate.wait();before=frames;t=time.perf_counter()
                if before<c.learning_starts:
                    if c.algorithm=='fasttd3_keys':
                        stored=torch.from_numpy(rng.uniform(-1,1,(c.num_envs,4)).astype('float32'))
                        from algorithms.off_policy import key_mask
                        keys=key_mask(stored)
                        agent.actor.observe(obs.to(device))
                    else:keys=stored=torch.from_numpy(rng.integers(0,16,c.num_envs))
                else:
                    keys,stored=agent.act(obs.to(device),done);keys=keys.cpu();stored=stored.cpu()
                result=env.step(keys);transition=replay_transition(obs,result,keys,envc.finite_qwop_task)
                replay.add(transition[0],transition[1],stored.numpy(),transition[3],transition[4])
                if agent.reward_scale:agent.reward_scale.observe(transition[3],transition[4])
                obs=result.obs;done=result.terminated|result.truncated;frames+=c.num_envs
                agent.interaction_frames=frames
                rollout+=time.perf_counter()-t
                episodes+=int(done.sum());clears+=int((result.episode_success&result.terminated&~result.truncated).sum())
                timeouts+=int(result.truncated.sum())
                if not preflight and done.any():
                    with (support/'episodes.jsonl').open('a',encoding='utf8') as f:
                        for i in done.nonzero().flatten().tolist():
                            f.write(json.dumps(dict(step=frames,world=i,frames=int(result.episode_frames[i]),
                                distance_m=float(result.episode_distance[i]),ep_return=float(result.episode_returns[i]),
                                success=bool(result.episode_success[i]),terminated=bool(result.terminated[i]),
                                truncated=bool(result.truncated[i])))+'\n')
                t=time.perf_counter()
                for _ in range(collect_events(before,frames,c)):
                    gate.wait();metrics=agent.update(replay.sample(c.batch_size,device))
                update+=time.perf_counter()-t
                if reporter.due():
                    report('running')
                if not preflight and frames>=next_eval:
                    latest=dict(global_step=frames,**independent_eval(agent,envc))
                    save_fast_checkpoint(output,latest,frames,lambda path: save(path,agent,envc,frames,latest))
                    new_best=is_better_qwop_evaluation(latest,best)
                    if new_best:
                        best=dict(latest,global_step=frames);save(output/'best.pt',agent,envc,frames,best)
                    with (support/'evaluations.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(step=frames,**latest))+'\n')
                    for k in ['score','ep_return','clear_rate','time_100m_seconds','finish_time_seconds','distance_m','mean_step_reward']:
                        if latest.get(k) is not None:writer.add_scalar('eval/'+k,latest[k],frames)
                    next_eval+=c.eval_interval_frames
                    report('running',force=True,new_best=new_best)
                if frames>=next_log or frames==total:
                    status=report('preflight' if preflight else 'running')
                    for k,v in metrics.items():writer.add_scalar('losses/'+k,float(v),frames)
                    with (support/('preflight_metrics.jsonl' if preflight else 'training_metrics.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(status)+'\n')
                    next_log+=10000
            if agent.updates!=collect_events(0,total,c):raise RuntimeError('Physical-frame update schedule mismatch')
            if agent.updates<2:raise RuntimeError('Preflight did not test delayed actor/temperature gradients')
            if not preflight:
                latest=dict(global_step=frames,**independent_eval(agent,envc))
                save_fast_checkpoint(output,latest,frames,lambda path: save(path,agent,envc,frames,latest))
                if is_better_qwop_evaluation(latest,best):
                    best=dict(latest,global_step=frames);save(output/'best.pt',agent,envc,frames,best)
                save(output/'final.pt',agent,envc,frames,latest)
                cpu=build_fast_actor(c);ckpt=torch.load(output/'final.pt',map_location='cpu',weights_only=False)
                cpu.load_state_dict(ckpt['model_state_dict']);recheck=evaluate_qwop(cpu,envc)
                if recheck['frames']!=latest['frames'] or recheck['clear_rate']!=latest['clear_rate']:raise RuntimeError('Independent final replay mismatch')
                write(group/'final_recheck.json',recheck)
                if (output/'best.pt').exists():
                    best_checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
                    cpu.load_state_dict(best_checkpoint['model_state_dict']);best_recheck=evaluate_qwop(cpu,envc)
                    if not is_better_qwop_evaluation(best_recheck,None) or best_recheck['frames']!=best['frames']:
                        raise RuntimeError('Independent best replay mismatch')
                    write(group/'best_recheck.json',dict(best_recheck,checkpoint_sha256=hashlib.sha256((output/'best.pt').read_bytes()).hexdigest()))
            status=report('completed',force=True);status['final_eval']=latest
            if not preflight:write(output/'results.json',status)
            return status
    finally:
        if env is not None:env.close()


def pipeline(manifest):
    if any(k in manifest for k in ['resume','source_best','value_calibration','search_config']):raise ValueError('From scratch only')
    c=FastConfig(**manifest['fast_offpolicy_config']);c.validate()
    envc=EnvConfig(**manifest['jobs'][0]['env_config']);envc.validate()
    if envc.game!='qwop' or envc.qwop_action_repeat!=1:raise ValueError('Native QWOP repeat1 required')
    if c.completion_aligned and not envc.completion_time_objective:raise ValueError('Completion-aligned learner requires completion reward')
    if c.completion_aligned and envc.qwop_completion_horizon!=c.completion_horizon:raise ValueError('Completion horizon mismatch')
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.6)
    device=torch.device(manifest['jobs'][0]['device']);group=Path(manifest['group']);output=Path(manifest['jobs'][0]['output'])
    gate=MemoryGate(output/'run_support/memory_gate.json');gate.wait()
    from games.qwop.html.runtimes.chrome import ChromeRuntime
    from envs.qwop.html.backends import VectorProcessQWOPEnv
    old_eval=ChromeRuntime.eval;old_dispatch=VectorProcessQWOPEnv._dispatch
    def guarded_eval(runtime,code):gate.wait();return old_eval(runtime,code)
    def guarded_dispatch(runtime,command):gate.wait();return old_dispatch(runtime,command)
    ChromeRuntime.eval=guarded_eval;VectorProcessQWOPEnv._dispatch=guarded_dispatch
    try:
        if manifest.get('profile_only'):return profile(manifest,c,envc,device,gate)
        write(output/'config.json',dict(config=c.to_dict(),env_config=envc.to_dict(),differences=manifest['differences']))
        pre=run_phase(manifest,c,envc,device,gate,True);write(group/'preflight.json',pre)
        gc.collect();torch.cuda.empty_cache()
        result=run_phase(manifest,c,envc,device,gate,expected_hash=pre['initial_actor_sha256'])
        write(group/'study_status.json',dict(result,worker_exit_code=0))
        return 0
    except BaseException as e:
        write(group/'study_status.json',dict(state='failed',worker_pid=os.getpid(),error=repr(e)))
        raise
    finally:ChromeRuntime.eval=old_eval;VectorProcessQWOPEnv._dispatch=old_dispatch


def prepare(algorithm,frames,profile_only=False,completion_aligned=False,env_config=None,categorical_entropy_scale=None):
    c=FastConfig(total_timesteps=frames) if algorithm=='flashsac_discrete' else FastConfig.td3(total_timesteps=frames)
    if completion_aligned:
        c=replace(c,completion_aligned=True,gamma=1.,normalize_reward=False)
    if categorical_entropy_scale is not None:
        if algorithm!='flashsac_discrete' or completion_aligned:
            raise ValueError('Categorical entropy target applies to the maximum-entropy Flash discrete adapter only')
        c=replace(c,categorical_entropy_scale=categorical_entropy_scale)
    c.validate();root=PROJECT_ROOT;tag=datetime.now().strftime('%Y%m%d_%H%M%S')
    name=('fast_offpolicy_profile_' if profile_only else algorithm+'_')+tag
    group=resource_path('measurements')/name;output=(group/'probe_output' if profile_only else resource_path('RL/results/qwop')/name)
    group.mkdir(parents=True,exist_ok=False);(output/'run_support').mkdir(parents=True,exist_ok=True)
    source=root
    if not profile_only:
        source=output/'run_support/source';(source/'RL').mkdir(parents=True)
        from runtime.snapshot import freeze_sources
        freeze_sources(source)
    env=EnvConfig(**read(Path(env_config) if env_config else resource_path('RL/qwop_completion_time_env.json')))
    env.validate()
    if completion_aligned and not env.completion_time_objective:raise ValueError('Completion alignment needs completion reward')
    differences=['CPU replay capped at1M transitions; native128envs/6physics processes; FP32 eager on GTX1660SUPER; no CUDA compile or BF16 speed claim.',
        f'Native reward mode={env.qwop_reward_mode}; timeout semantics preserved; all fresh initialization; historical policies never loaded.',
        'Flash paper prose UTD2/1024 and public GPU script agree; appendix table2/2048 disagrees. Public script is authoritative for this adapter.',
        'Flash public GPU script n_step3 differs from paper table1: this adapter explicitly uses n_step1.',
        f'Flash categorical16 replaces tanh Gaussian continuous actor: entropy{c.categorical_entropy_scale}ln16 and repeated Gumbel noise are adaptations; exact-action C51 Bellman expectation replaces action sampling.',
        'TD3 four latent signs preserve all16 keys, but continuous policy gradients face discontinuous native action mapping; exploratory comparator, not recommended main learner.',
        'TD3[-250,250]/101bin support resolution5 is coarse for completion return near[-1,1]; retained public default for transparent baseline.']
    if completion_aligned:
        differences.append('QWOP objective adaptation: gamma1, raw completion reward, reward-only Bellman backup; actor entropy auxiliary <=10% of per-frame time cost, linearly annealed to0 at50% training budget. No temperature autotuning in this mode. Not original maximum-entropy FlashSAC.')
    if categorical_entropy_scale is not None:
        differences.append('Explicit from-scratch entropy-target experiment; all other learner and native environment hyperparameters retained. This is not a public-paper default.')
    manifest=dict(group=str(group),baseline=str(resource_path('RL/results/qwop/ppo_20261008_182107')),
        fast_offpolicy_config=c.to_dict(),profile_only=profile_only,profile_algorithms=['flashsac_discrete','fasttd3_keys'],
        jobs=[dict(key=algorithm,algorithm=algorithm,output=str(output),source_root=str(source),device='cuda',env_config=env.to_dict())],
        differences=differences,initialization='from_scratch_only',preflight_frames=131072,
        references={k:read(root/f'algorithms/licenses/{k}.provenance.json') for k in ['fasttd3','flashsac']})
    write(group/'manifest.json',manifest);write(group/'preview.json',dict(config=c.to_dict(),differences=differences,
        updates=collect_events(0,math.ceil(frames/128)*128,c),post_warmup_utd=c.updates_per_collect/c.collect_frames))
    if not profile_only:write(group/'source_sha256.json',{str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source.rglob('*') if p.is_file()})
    print(str(group/'manifest.json'),flush=True)
    return group/'manifest.json'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--algorithm',choices=['flashsac_discrete','fasttd3_keys'],default='flashsac_discrete')
    parser.add_argument('--frames',type=int,default=5_000_000);parser.add_argument('--profile-only',action='store_true')
    parser.add_argument('--completion-aligned',action='store_true')
    parser.add_argument('--env-config',type=Path)
    parser.add_argument('--categorical-entropy-scale',type=float)
    args=parser.parse_args();prepare(args.algorithm,args.frames,args.profile_only,args.completion_aligned,args.env_config,args.categorical_entropy_scale)
