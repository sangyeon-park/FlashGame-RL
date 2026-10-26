"""Greedy15-point DuckLL matches with physics and policy inference on CUDA."""
import copy
import json
import time
import itertools

import numpy as np
import torch

from envs.pikachu_volleyball.evaluate import summarize_duckll_matches
from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
from games.pikachu_volleyball.fetch import ASSETS,verify_duckll_assets


@torch.no_grad()
def evaluate_cuda(model,config,*,seed=10001,profiles=None,initial_serve=None,detect_repetition=True):
    config.validate()
    if config.learner_side not in ('left','right') or config.eval_learner_side!=config.learner_side:
        raise ValueError('CUDA match evaluation requires the same fixed learner court')
    side=int(config.learner_side=='right')
    if initial_serve is not None and (initial_serve not in (0,1) or config.eval_episodes!=1):
        raise ValueError('An explicit initial serve is only supported for a single match per profile')
    if config.eval_episodes%2 and initial_serve is None:raise ValueError('Balanced initial serves require an even match count')
    provenance=verify_duckll_assets();suite=json.loads((ASSETS/'duckll_levels.json').read_text())
    all_profiles=[p['id'] for p in suite['profiles']]
    profiles=all_profiles if profiles is None else list(profiles)
    if not profiles or len(set(profiles))!=len(profiles) or not set(profiles)<=set(all_profiles):raise ValueError('Invalid profile set')
    selected=dict(suite,profiles=[next(p for p in suite['profiles'] if p['id']==name) for name in profiles])
    policy=copy.deepcopy(model).to('cuda').eval()
    count=config.eval_episodes;n=count*len(profiles)
    seeds=np.random.default_rng(seed).integers(1,2**32,size=count,dtype=np.uint64).tolist()
    serves=np.tile(np.arange(count)%2,len(profiles));ids=np.repeat([all_profiles.index(p) for p in profiles],count)
    if initial_serve is not None:serves.fill(initial_serve)
    sim=DuckLLCudaSimulator(n,'cuda',side=side,limit=config.eval_max_steps,autoreset=False,jitter=False)
    torch.cuda.synchronize();started=time.perf_counter()
    obs=sim.reset_matches(seeds*len(profiles),ids,serves)
    limit=(2*config.eval_winning_score-1)*config.eval_max_steps
    for frame in (range(limit+32) if config.eval_max_steps else itertools.count()):
        actions=policy(obs).argmax(-1)
        obs,stats=sim.step_matches(actions,winning_score=config.eval_winning_score)
        if detect_repetition and frame%4==3:sim.detect_repetition(actions)
        # Only a scalar completion check, once per32frames, crosses to the CPU.
        if frame%32==31 and bool(stats[:,4].all()):break
    else:raise RuntimeError('CUDA matches exceeded their score/rally timeout bound')
    stats=stats.cpu().numpy();periods=sim.cycle_periods.cpu().tolist();repeats=sim.cycle_repeats.cpu().tolist();rows=[]
    for i,r in enumerate(stats):
        left,right,frames,rallies,done,timeout,winner,rally_frames=map(int,r)
        rows.append(dict(opponent=profiles[i//count],side=config.learner_side,initial_serve=('left','right')[serves[i]],
            seed=int(seeds[i%count]),frames=frames,rallies=rallies,win=winner==side,loss=winner==1-side,
            timeout=bool(timeout),completed=winner!=-1,points_for=(left,right)[side],points_against=(left,right)[1-side],ep_return=1. if winner==side else -1.,
            termination_reason='repetition_timeout' if periods[i] else ('rally_timeout' if timeout else 'score'),
            repetition_period_frames=periods[i],repetition_count=repeats[i]))
    result=summarize_duckll_matches(rows,config,selected,provenance,started)
    result.update(evaluation_backend='cuda',policy_device='cuda',profiles_evaluated=profiles,
        eval_max_steps=config.eval_max_steps,evaluation_timeout_enabled=bool(config.eval_max_steps) or detect_repetition,
        evaluation_frame_timeout_enabled=bool(config.eval_max_steps),
        initial_serve_override=initial_serve,
        repetition_detection_enabled=detect_repetition,
        repetition_rule='Sample raw35features+greedy action every4frames;4repetitions,minimum256frames,no points;heuristic,not proof of infinite play',
        scope='Greedy15-point matches on CUDA versus pinned DuckLL rules; original starts; balanced initial serves; world/RNG memory preserved between rallies')
    return result


def stage_pair_passed(evaluation,profile,*,side='right'):
    """Exactly two complete15-point wins, one for each initial serve."""
    if side not in ('left','right'):raise ValueError('Expected a fixed learner court')
    rows=evaluation.get('episodes',[])
    if evaluation.get('winning_score')!=15 or len(rows)!=2 or evaluation.get('matches')!=2:
        raise ValueError('A stage gate requires exactly two15-point matches')
    if sorted(r.get('initial_serve','') for r in rows)!=['left','right']:
        raise ValueError('A stage gate must cover both initial serves')
    for r in rows:
        if (r.get('opponent')!=profile or r.get('side')!=side or
                any(type(r.get(k)) is not bool for k in ('win','loss','timeout','completed')) or
                sum(r[k] for k in ('win','loss','timeout'))!=1 or r['completed']!=(r['win'] or r['loss'])):
            raise ValueError('Malformed stage match')
        if r['win'] and (r.get('points_for')!=15 or not 0<=r.get('points_against',-1)<15):
            raise ValueError('A stage win must reach15 points')
    if any(evaluation.get(k)!=sum(r[f] for r in rows) for k,f in [('wins','win'),('losses','loss'),('timeouts','timeout')]):
        raise ValueError('Stage outcome summary mismatch')
    return all(r['win'] for r in rows)
