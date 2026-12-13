"""Bounded mirrored rank ES on native greedy clean-landing fitness.

Uses the protected study launcher. No checkpoint resume, covariance matrix,
observation histories, posture reward, or critic learning. BMM screening never
qualifies a record: every saved best is independently replayed as one model.
"""

from runtime.paths import PROJECT_ROOT, resource_path
from dataclasses import dataclass,asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from configs.schema import EnvConfig
from models.mlp import build_model
from envs.qwop.html.env import VectorQWOPEnv, is_better_qwop_evaluation
from training.evaluators.qwop import evaluate_qwop
from runtime.memory import MemoryGate, read, write
from experiments.qwop.html.search_core import actor_layout, pack_actor, install_actor, noise, mirrored_gradient
from experiments.qwop.html.population_eval import evaluate_population, screening_metrics, verify_exported_candidate


@dataclass(frozen=True)
class SearchConfig:
    population: int = 32
    actor_backend: str = 'individual'
    center_update: str = 'rank_adam'
    search_scope: str = 'all_actor'
    learning_rate: float = .005
    sigma_grid: tuple = (.005,.02,.05)
    minimum_survival: float = .25
    seed: int = 2026
    total_physical_frames: int = 2_000_000
    maximum_generations: int = 128
    scale_floor: float = .001

    def validate(self):
        if self.actor_backend!='individual':raise ValueError('This native pilot uses single-model kernels for every candidate')
        if self.center_update not in ('rank_adam','verified_elite_only'):
            raise ValueError('Unsupported bounded center update')
        if self.search_scope not in ('all_actor','actor_head'):
            raise ValueError('Unsupported bounded parameter scope')
        if self.search_scope=='actor_head' and self.center_update!='verified_elite_only':
            raise ValueError('Head-only pilot requires verified elite-only updates')
        if type(self.population) is not int or not 4<=self.population<=64 or self.population%2:
            raise ValueError('Need4..64 even population members')
        if type(self.total_physical_frames) is not int or not 1<=self.total_physical_frames<=30_000_000:
            raise ValueError('Physical frame budget exceeds the pilot bound')
        if type(self.maximum_generations) is not int or not 1<=self.maximum_generations<=256:
            raise ValueError('Generation/log bound exceeded')
        if type(self.seed) is not int or not 0<=self.seed<2**32:
            raise ValueError('Need a bounded local RNG seed')
        if not 0<self.minimum_survival<=1:
            raise ValueError('Need a positive survival gate')
        if not 1<=len(self.sigma_grid)<=4 or any(not math.isfinite(s) or not 0<s<=.1 for s in self.sigma_grid):
            raise ValueError('Need1..4 bounded positive noise scales')
        if not math.isfinite(self.learning_rate) or not 0<self.learning_rate<=.02:
            raise ValueError('Normalized Adam step exceeds the search bound')
        if not math.isfinite(self.scale_floor) or not 0<self.scale_floor<=.01:
            raise ValueError('Invalid finite parameter-scale floor')


@torch.no_grad()
def parameter_scales(model,floor):
    fields=[];parameters=dict(model.named_parameters())
    for name,_,size in actor_layout(model):
        rms=float(parameters[name].double().square().mean().sqrt())
        fields.append(torch.full((size,),max(rms,floor),dtype=torch.float32))
    return torch.cat(fields)


@torch.no_grad()
def population_vectors(center,scales,seeds,sigma,*,anchor=None,active_indices=None):
    if center.shape!=scales.shape or center.device.type!='cpu' or scales.device.type!='cpu' or center.dtype!=torch.float32 or scales.dtype!=torch.float32 or not torch.isfinite(center).all() or not torch.isfinite(scales).all() or not (scales>0).all():
        raise ValueError('Invalid bounded normalized center/scales')
    if not 1<=len(seeds)<=32 or len(set(seeds))!=len(seeds):raise ValueError('Need bounded distinct mirrored directions')
    if not math.isfinite(sigma) or not 0<sigma<=.1:raise ValueError('Invalid bounded noise scale')
    if anchor is not None and (anchor.shape!=center.shape or anchor.dtype!=torch.float32
            or anchor.device.type!='cpu' or not torch.isfinite(anchor).all()):
        raise ValueError('Invalid exact parameter anchor')
    vectors=torch.empty((2*len(seeds),center.numel()),dtype=torch.float32)
    if active_indices is not None:
        if anchor is None or active_indices.device.type!='cpu' or active_indices.dtype!=torch.long or active_indices.ndim!=1 or not 1<=len(active_indices)<=center.numel() or not torch.all(active_indices[1:]>active_indices[:-1]) or active_indices[0]<0 or active_indices[-1]>=center.numel():
            raise ValueError('Need bounded sorted unique active indices and exact anchor')
        base=exact_center_vector(center,scales,anchor)
        vectors.copy_(base.unsqueeze(0).expand_as(vectors))
        for i,seed in enumerate(seeds):
            direction=noise(int(seed),len(active_indices))*sigma*scales[active_indices]
            vectors[i,active_indices]=base[active_indices]+direction
            vectors[i+len(seeds),active_indices]=base[active_indices]-direction
        return vectors
    for i,seed in enumerate(seeds):
        direction=noise(int(seed),center.numel())*sigma
        vectors[i]=(center+direction)*scales
        vectors[i+len(seeds)]=(center-direction)*scales
        if anchor is not None:
            vectors[i].add_(anchor);vectors[i+len(seeds)].add_(anchor)
    return vectors


def search_indices(model,scope):
    """Noise lives only in the selected coordinates; exports remain full models."""
    if scope=='all_actor':return None
    if scope!='actor_head':raise ValueError('Unsupported search scope')
    chunks=[];offset=0
    for name,_,size in actor_layout(model):
        if name.startswith('final.'):chunks.append(torch.arange(offset,offset+size))
        offset+=size
    return torch.cat(chunks)


@torch.no_grad()
def exact_center_vector(center,scales,anchor):
    # Preserve even signed zero bits when no update was taken. Avoid the old
    # theta/scale*scale roundtrip silently modifying an unchanged source.
    return anchor.clone() if not center.any() else anchor+center*scales


def step_center(center,optimizer,gradient):
    if gradient.shape!=center.shape or not torch.isfinite(gradient).all():
        raise ValueError('Invalid search gradient')
    if not gradient.any():return False  # Tied failures cannot cause momentum drift.
    before=center.detach().clone()
    optimizer.zero_grad();center.grad=-gradient  # Adam minimizes; fitness is maximized.
    optimizer.step()
    with torch.no_grad():
        # At most lr per coordinate, including effects of old momentum.
        lr=optimizer.param_groups[0]['lr']
        center.copy_(before+(center-before).clamp(-lr,lr))
    if not torch.isfinite(center).all():raise ValueError('Nonfinite updated center')
    return True


def preflight_seeds(seed,population,sigma_grid,selected_sigma):
    """Reconstruct a bounded earlier preflight bank without checkpoint resume."""
    if selected_sigma not in sigma_grid:raise ValueError('Selected scale is absent from the original bank')
    config=SearchConfig(seed=seed,population=population,sigma_grid=sigma_grid);config.validate()
    rng=np.random.default_rng(seed)
    for sigma in sorted(sigma_grid):
        seeds=rng.integers(0,2**63-1,population//2).tolist()
        if sigma==selected_sigma:return seeds


def verify_fastest_preflight(model,vectors,result,env_config,incumbent):
    """Potentially faster screening results are always independently replayed."""
    candidates=np.flatnonzero(result.success)
    if not len(candidates):return None,None,None
    index=int(candidates[np.argmin(result.frames[candidates])])
    if result.frames[index]>=incumbent['frames']:return None,None,None
    vector=vectors[index].clone()
    verified=verify_exported_candidate(model,vector,env_config)
    if not is_better_qwop_evaluation(verified,incumbent):return None,verified,index
    return vector,verified,index


def load_source(path,sha):
    path=Path(path)
    if path.name!='best.pt' or path.stat().st_size>32*2**20 or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Completed best source size/hash mismatch')
    result=read(path.parent/'results.json')
    if result.get('state')!='completed':raise ValueError('Never transfer an interrupted search/training source')
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('algorithm')=='ppo':
        from experiments.qwop.html.transfer import completed_source
        checkpoint=completed_source(path)
    elif checkpoint.get('algorithm')=='parameter_search':
        progress=result.get('global_step',0);target=result.get('total_timesteps',0)
        maximum=checkpoint['search_config']['population']*checkpoint['env_config']['qwop_completion_horizon']
        if not target<=progress<target+maximum:raise ValueError('Search source did not reach its complete frame budget')
    else:raise ValueError('Unsupported source learner')
    if not is_better_qwop_evaluation(checkpoint['eval'],None):raise ValueError('Source lacks a native clean landing')
    model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    actor_layout(model)
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite source model')
    return checkpoint,model


def checkpoint(path,model,vector,source,env,config,step,generation,metrics,optimizer=None):
    # Only verified native metrics may be stored; no population-screen certificates.
    if path.name=='best.pt' and not is_better_qwop_evaluation(metrics,None):
        raise ValueError('A best checkpoint requires independent native verification')
    exported=build_model(source['config']);exported.load_state_dict(model.state_dict());install_actor(exported,vector)
    value=dict(algorithm='parameter_search',config=source['config'],env_config=env.to_dict(),
        model_state_dict=exported.state_dict(),search_config=asdict(config),global_step=step,iteration=generation,
        eval=metrics,optimizer_state_dict=None if optimizer is None else optimizer.state_dict(),
        critic_trained_for_source_policy=False,scope='Native Chrome single-model greedy replay; reused PPO network architecture, parameter-search learner')
    tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);tmp.replace(path)


def comparison(manifest,env):
    rows=[]
    for key,path in [('original',Path(manifest['baseline'])/'best.pt'),
                     ('source',Path(manifest['source_best'])),
                     ('parameter_search',Path(manifest['jobs'][0]['output'])/'best.pt')]:
        saved=torch.load(path,map_location='cpu',weights_only=False)
        model=build_model(saved['config']);model.load_state_dict(saved['model_state_dict']);model.eval()
        metrics=evaluate_qwop(model,env)
        rows.append(dict(key=key,path=str(path),best_reevaluation=metrics,best_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report=dict(state='completed',time_basis='Native physical frames/30Hz; not original-browser RTA',runs=rows,
        qualification='One deterministic original-start replay per checkpoint; no independent stochastic success-rate estimate. All models evaluated under the same finite completion reward.')
    write(Path(manifest['group'])/'comparison.json',report)
    lines=['Native greedy parameter search comparison','','| Model |100m seconds|Clean landing seconds|','|---|---:|---:|']
    for row in rows:
        b=row['best_reevaluation'];lines.append(f"|{row['key']}|{b.get('time_100m_seconds')}|{b.get('finish_time_seconds')}|")
    (Path(manifest['group'])/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return report


def pipeline(manifest):
    from torch.utils.tensorboard import SummaryWriter
    from training.summary import model_diagram
    from games.qwop.html.runtimes.chrome import ChromeRuntime
    from envs.qwop.html.backends import VectorProcessQWOPEnv
    torch.set_num_threads(1)
    config=SearchConfig(**manifest['search_config']);config.validate()
    env_config=EnvConfig(**manifest['jobs'][0]['env_config']);env_config.validate()
    if not env_config.completion_time_objective or env_config.eval_episodes!=1 or env_config.qwop_action_repeat!=1:
        raise ValueError('Require one native finite-task verification, repeat1')
    group=Path(manifest['group']);output=Path(manifest['jobs'][0]['output']);support=output/'run_support'
    gate=MemoryGate(support/'memory_gate.json');gate.wait()
    original_eval=ChromeRuntime.eval;original_dispatch=VectorProcessQWOPEnv._dispatch
    def guarded_eval(runtime,code):gate.wait();return original_eval(runtime,code)
    def guarded_dispatch(runtime,command):gate.wait();return original_dispatch(runtime,command)
    ChromeRuntime.eval=guarded_eval;VectorProcessQWOPEnv._dispatch=guarded_dispatch
    env=None;status=dict(state='preflight',algorithm='parameter_search',global_step=0,total_timesteps=config.total_physical_frames,
        worker_pid=os.getpid(),generation=0,output=str(output),best_eval=None)
    write(output/'status.json',status);write(group/'study_status.json',dict(status,jobs=[dict(manifest['jobs'][0],pid=os.getpid())]))
    try:
        source,model=load_source(manifest['source_best'],manifest['source_best_sha256'])
        theta=pack_actor(model);scales=parameter_scales(model,config.scale_floor);initial=torch.zeros_like(theta)
        active_indices=search_indices(model,config.search_scope)
        resolved=dict(learner='mirrored_rank_ES_with_verified_elitist_recentering' if config.center_update=='rank_adam' else 'mirrored_verified_elite_hill_search',search_config=asdict(config),
            policy_config=source['config'],parameter_coordinates='normalized offset from exact actor anchor; legacy recovery keeps original absolute-coordinate arithmetic',parameter_count=sum(p.numel() for p in model.parameters()),
            searched_actor_parameters=theta.numel() if active_indices is None else len(active_indices),full_actor_parameters=theta.numel(),
            frozen_features=config.search_scope=='actor_head',diagram=model_diagram(model,env_config),env_config=env_config.to_dict(),
            value_function_used=False,action_selection='argmax',policy_config_usage='architecture and source provenance only; PPO rollout/discount/optimizer settings are not used by ES',source_best=manifest['source_best'],
            source_sha256=manifest['source_best_sha256'],optimizer_initialization='fresh Adam over normalized actor parameters; counters zero' if config.center_update=='rank_adam' else 'No gradient optimizer; fresh RNG/counters; only verified better candidates may replace center')
        write(support/'resolved_config.json',resolved);print(json.dumps(resolved),flush=True)
        baseline=evaluate_qwop(model,env_config)
        if not is_better_qwop_evaluation(baseline,None) or baseline['frames']!=source['eval']['frames']:
            raise RuntimeError('Initial exported source replay does not match completed source')
        write(output/'initial_evaluation.json',baseline)
        env=VectorQWOPEnv(config.population,env_config,'cpu')
        # Replicated center preflight checks the actual population runtime before mutation.
        duplicate=evaluate_population(model,theta.repeat(config.population,1),env,env_config,before_step=gate.wait,actor_backend=config.actor_backend)
        exact_baseline=np.all(duplicate.success)&np.all(duplicate.frames==int(baseline['frames']))
        if not exact_baseline:raise RuntimeError('Replicated center population differs from source single replay; screening preflight rejected')
        rng=np.random.default_rng(config.seed);preflight_rows=[];selected=None
        preflight_frames=duplicate.physical_frames
        preflight_best_vector=theta.clone();preflight_best=dict(baseline)
        preflight_best_origin='completed_source';preflight_verification_frames=0
        recovery=manifest.get('recover_preflight')
        if recovery:
            if config.search_scope!='all_actor':raise ValueError('Legacy full-actor recovery is incompatible with a frozen feature pilot')
            if recovery['population']!=config.population:raise ValueError('Recovery bank population must match its original count')
            old_source,old_model=load_source(recovery['source_best'],recovery['source_sha256'])
            if EnvConfig(**old_source['env_config']).to_dict()!=env_config.to_dict():
                raise ValueError('Recovery requires identical native environment/reward')
            old_theta=pack_actor(old_model);old_scales=parameter_scales(old_model,recovery['scale_floor'])
            old_seeds=preflight_seeds(recovery['seed'],recovery['population'],recovery['sigma_grid'],recovery['sigma'])
            old_vectors=population_vectors(old_theta/old_scales,old_scales,old_seeds,recovery['sigma'])
            old_result=evaluate_population(old_model,old_vectors,env,env_config,before_step=gate.wait,actor_backend=config.actor_backend)
            preflight_frames+=old_result.physical_frames
            vector,metrics,index=verify_fastest_preflight(old_model,old_vectors,old_result,env_config,preflight_best)
            if metrics is not None:preflight_verification_frames+=int(metrics['frames'])
            if vector is not None:
                preflight_best_vector=vector;preflight_best=metrics;preflight_best_origin='verified_previous_preflight_recovery'
            preflight_rows.append(dict(origin='previous_preflight_recovery',sigma=recovery['sigma'],seeds=old_seeds,
                clean_count=int(old_result.success.sum()),episodes=config.population,physical_frames=old_result.physical_frames,
                fastest_screening_seconds=min((old_result.frames[i]/30 for i in range(config.population) if old_result.success[i]),default=None),
                candidate_index=index,independent_verification=metrics))
            del old_vectors,old_result,old_theta,old_scales,old_model
        for sigma in sorted(config.sigma_grid):
            seeds=rng.integers(0,2**63-1,config.population//2).tolist()
            vectors=population_vectors(initial,scales,seeds,sigma,anchor=theta,active_indices=active_indices)
            result=evaluate_population(model,vectors,env,env_config,before_step=gate.wait,actor_backend=config.actor_backend)
            preflight_frames+=result.physical_frames
            ratio=float(result.success.mean())
            vector,metrics,index=verify_fastest_preflight(model,vectors,result,env_config,preflight_best)
            if metrics is not None:preflight_verification_frames+=int(metrics['frames'])
            if vector is not None:
                preflight_best_vector=vector;preflight_best=metrics;preflight_best_origin='verified_current_preflight_mutation'
            preflight_rows.append(dict(sigma=sigma,seeds=seeds,clean_count=int(result.success.sum()),episodes=config.population,
                physical_frames=result.physical_frames,fitness_mean=float(result.fitness.mean()),
                candidate_index=index,independent_verification=metrics,
                fastest_screening_seconds=min((result.frames[i]/30 for i in range(config.population) if result.success[i]),default=None)))
            if ratio>=config.minimum_survival:selected=sigma
            del vectors,result
        if selected is None:raise RuntimeError('All bounded perturbation scales failed the survival gate; no training started')
        write(group/'preflight.json',dict(state='passed',source_single_replay=baseline,replicated_population_matches_source=bool(exact_baseline),
            population=config.population,rows=preflight_rows,selected_sigma=selected,
            physical_frames=preflight_frames,
            verified_preflight_best=preflight_best,verified_preflight_best_origin=preflight_best_origin,
            preflight_verification_frames=preflight_verification_frames,
            caveat='Native screening gates do not prove a general success rate or all batched future policies numerically equivalent to exported models'))
        # Retain verified preflight improvements with explicit provenance. The
        # Rank-Adam starts at the completed source. Elite-only starts at the
        # independently verified preflight champion and cannot drift via gradients.
        rng=np.random.default_rng(config.seed+1)
        anchor=theta.clone() if config.center_update=='rank_adam' else preflight_best_vector.clone()
        center=torch.nn.Parameter(initial.clone())
        optimizer=torch.optim.Adam([center],lr=config.learning_rate) if config.center_update=='rank_adam' else None
        best_vector=preflight_best_vector.clone();best=dict(global_step=0,generation=0,origin=preflight_best_origin,**preflight_best)
        checkpoint(output/'best.pt',model,best_vector,source,env_config,config,0,0,best)
        started=time.perf_counter();frames=generation=0;verification_count=0;verification_frames=0
        status.update(state='running',best_eval=best,sigma=selected,preflight_physical_frames=preflight_frames,
                      preflight_verification_frames=preflight_verification_frames)
        write(output/'status.json',status);write(output/'config.json',dict(metadata=resolved,source_initialization='completed model weights only; fresh search state/step0'))
        with SummaryWriter(str(output/'tensorboard'),max_queue=100,flush_secs=10) as writer:
            def log_eval(metrics,step):
                for key in ['time_100m_seconds','finish_time_seconds','score','ep_return','clear_rate']:
                    if metrics.get(key) is not None:writer.add_scalar('eval/'+key,metrics[key],step)
            log_eval(baseline,0)
            while frames<config.total_physical_frames:
                if generation>=config.maximum_generations:
                    raise RuntimeError('Bounded generation limit reached before the frame goal; search is unsuccessful, not completed')
                generation+=1;gate.wait()
                seeds=rng.integers(0,2**63-1,config.population//2).tolist()
                vectors=population_vectors(center.detach(),scales,seeds,selected,anchor=anchor,active_indices=active_indices)
                result=evaluate_population(model,vectors,env,env_config,before_step=gate.wait,actor_backend=config.actor_backend)
                frames+=result.physical_frames
                gradient=None;updated=False
                if config.center_update=='rank_adam':
                    gradient=mirrored_gradient(seeds,result.fitness[:config.population//2],
                        result.fitness[config.population//2:],center.numel(),selected)
                    updated=step_center(center,optimizer,gradient)
                verified=[];relocation=None;current_vector=exact_center_vector(center.detach(),scales,anchor)
                # Replay only the best screening member plus the updated center.
                candidate=int(np.argmax(result.fitness));screen=screening_metrics(result,candidate)
                proposals=[('center',current_vector)]
                if screen['clear_rate']==1.:
                    proposals.append(('population',vectors[candidate]))
                center_metrics=None
                for label,vector in proposals:
                    metrics=verify_exported_candidate(model,vector,env_config);verification_count+=1
                    verification_frames+=int(metrics['frames'])
                    verified.append(dict(label=label,metrics=metrics))
                    if label=='center':center_metrics=metrics
                    if label=='center' and config.center_update=='verified_elite_only' and (
                            metrics['frames']!=best['frames'] or not is_better_qwop_evaluation(metrics,None)):
                        raise RuntimeError('Unchanged verified elite center replay mismatch')
                    if is_better_qwop_evaluation(metrics,best):
                        best_vector=vector.detach().clone();best=dict(global_step=frames,generation=generation,**metrics)
                        checkpoint(output/'best.pt',model,best_vector,source,env_config,config,frames,generation,metrics)
                        if label=='population':relocation=best_vector.clone()
                if relocation is not None:
                    anchor=relocation.clone()
                    with torch.no_grad():center.zero_()
                    optimizer=torch.optim.Adam([center],lr=config.learning_rate) if config.center_update=='rank_adam' else None
                elapsed=time.perf_counter()-started
                status.update(global_step=frames,physical_frames=frames,decision_steps=frames,generation=generation,iteration=generation,
                    best_eval=best,last_center_eval=center_metrics,elapsed_seconds=elapsed,
                    remaining_seconds_estimate=max(0,config.total_physical_frames-frames)/(frames/max(elapsed,1e-9)),
                    clean_screening_count=int(result.success.sum()),screening_episodes=config.population,
                    screening_fitness_mean=float(result.fitness.mean()),optimizer_step_taken=updated,
                    elite_recentering=relocation is not None,verification_count=verification_count,verification_frames=verification_frames)
                log_eval(center_metrics,frames)
                for key in ['screening_fitness_mean','clean_screening_count','global_step']:
                    writer.add_scalar('search/'+key,status[key],frames)
                writer.add_scalar('search/best_finish_time_seconds',best['finish_time_seconds'],frames)
                write(output/'status.json',status)
                write(group/'study_status.json',dict(status,jobs=[dict(manifest['jobs'][0],state='running',pid=os.getpid())]))
                with (support/'generations.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(generation=generation,frames=frames,seeds=seeds,sigma=selected,
                        screening_fitness=result.fitness.tolist(),screening_frames=result.frames.tolist(),
                        screening_success=result.success.tolist(),verified=verified,elite_recentering=relocation is not None))+'\n')
                print(json.dumps({k:status[k] for k in ['generation','global_step','screening_fitness_mean','best_eval']}),flush=True)
                del vectors,result,gradient,verified,proposals
            final_vector=exact_center_vector(center.detach(),scales,anchor)
            final=verify_exported_candidate(model,final_vector,env_config);verification_count+=1
            verification_frames+=int(final['frames'])
            if is_better_qwop_evaluation(final,best):
                best=dict(global_step=frames,generation=generation,**final)
                checkpoint(output/'best.pt',model,final_vector,source,env_config,config,frames,generation,final)
            checkpoint(output/'final.pt',model,final_vector,source,env_config,config,frames,generation,final,optimizer)
            status.update(state='completed',best_eval=best,final_eval=final,verification_count=verification_count,verification_frames=verification_frames,
                elapsed_seconds=time.perf_counter()-started,
                remaining_seconds_estimate=0.,completed_at=datetime.now().astimezone().isoformat())
            write(output/'status.json',status);write(output/'results.json',dict(metadata=resolved,**status))
        env.close();env=None
        comparison(manifest,env_config)
        write(group/'study_status.json',dict(status,state='completed',jobs=[dict(manifest['jobs'][0],state='completed',pid=os.getpid(),exit_code=0)]))
        return 0
    except BaseException as error:
        status.update(state='failed',error=repr(error))
        write(output/'status.json',status)
        write(group/'study_status.json',dict(status,jobs=[dict(manifest['jobs'][0],state='failed',pid=os.getpid(),exit_code=1)]))
        if not read(group/'preflight.json'):write(group/'preflight.json',dict(state='failed',error=repr(error)))
        raise
    finally:
        if env is not None:env.close()
        ChromeRuntime.eval=original_eval;VectorProcessQWOPEnv._dispatch=original_dispatch
