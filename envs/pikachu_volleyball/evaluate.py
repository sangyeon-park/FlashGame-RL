"""DuckLL's 13 fixed settings, full matches and per-setting/side statistics."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    # Always audit against pinned original JS/DuckLL, including CUDA-trained policies.
    if config.backend == 'cuda':
        config = replace(config,backend='node',duckll_sampling='uniform' if config.duckll_sampling=='cuda_mastery' else config.duckll_sampling)
    if config.eval_opponent == 'builtin':
        return evaluate_builtin(model, config, random_policy=random_policy, seed=seed)
    from games.pikachu_volleyball.fetch import ASSETS, verify_duckll_assets
    from games.pikachu_volleyball.runtime import NodeSimulator
    from envs.pikachu_volleyball.state import observations, actions_to_world
    config.validate()
    manifest = verify_duckll_assets()
    suite_path = ASSETS/'duckll_levels.json'
    suite = json.loads(suite_path.read_text(encoding='utf-8'))
    policy = None if random_policy else copy.deepcopy(model).cpu().eval()
    count = config.eval_episodes
    # At the default 20 matches: 10 per court, 5 per court/initial-serve cell.
    base_sides = np.arange(count,dtype=np.int64)%2
    base_serves = (np.arange(count,dtype=np.int64)//2)%2
    if config.eval_learner_side != 'alternate':
        base_sides.fill(int(config.eval_learner_side=='right'))
        base_serves = np.arange(count,dtype=np.int64)%2
    seeds = np.random.default_rng(seed).integers(1,2**32,size=count,dtype=np.uint64).tolist()
    rows = []
    started = time.perf_counter()
    groups = ([suite['profiles']] if config.eval_batch_profiles else
              [[profile] for profile in suite['profiles']])
    for profiles in groups:
        sides = np.tile(base_sides,len(profiles))
        serves = np.tile(base_serves,len(profiles))
        world_count = count*len(profiles)
        rngs = [np.random.default_rng(seed) for _ in profiles]
        options = dict(winning_score=config.eval_winning_score)
        if config.eval_batch_profiles:
            options['profiles'] = [p['id'] for p in profiles for _ in range(count)]
        else:
            options['profile'] = profiles[0]['id']
        runtime = NodeSimulator(world_count,config.eval_max_steps,module='duckll_matches.mjs',
            options=options)
        try:
            result = runtime.call(op='reset',seeds=seeds*len(profiles),sides=sides.tolist(),serves=serves.tolist())
            while True:
                done = np.array([r['done'] for r in result['matches']],dtype=bool)
                if done.all(): break
                actions = np.zeros(world_count,dtype=np.int64)
                if random_policy:
                    for j,rng in enumerate(rngs):
                        active = np.flatnonzero(~done[j*count:(j+1)*count])+j*count
                        actions[active] = rng.integers(18,size=len(active))
                else:
                    obs = observations(np.asarray(result['observations'],dtype=np.float32),sides)
                    actions[~done] = policy(torch.from_numpy(obs[~done])).argmax(-1).numpy()
                result = runtime.call(op='step',actions=actions_to_world(actions,sides).tolist())
            for i,match in enumerate(result['matches']):
                side = int(sides[i])
                win = match['winner'] == side
                rows.append(dict(opponent=profiles[i//count]['id'],side=('left','right')[side],
                    initial_serve=('left','right')[int(serves[i])],seed=int(seeds[i%count]),
                    frames=match['frames'],rallies=match['rallies'],win=win,
                    loss=match['winner'] == 1-side,timeout=match['timeout'],
                    completed=match['winner'] != -1,points_for=match['scores'][side],
                    points_against=match['scores'][1-side],ep_return=1. if win else -1.))
        finally:
            runtime.close()

    return summarize_duckll_matches(rows,config,suite,manifest,started)


def summarize_duckll_matches(rows,config,suite,manifest,started):
    from games.pikachu_volleyball.fetch import ASSETS
    suite_path=ASSETS/'duckll_levels.json'
    def summary(selected):
        wins = sum(r['win'] for r in selected)
        losses = sum(r['loss'] for r in selected)
        timeouts = sum(r['timeout'] for r in selected)
        points_for = sum(r['points_for'] for r in selected)
        points_against = sum(r['points_against'] for r in selected)
        total = len(selected)
        return dict(wins=wins,losses=losses,timeouts=timeouts,matches=total,
            completed_matches=wins+losses,win_rate=wins/total if total else None,
            timeout_rate=timeouts/total if total else None,
            points_for=points_for,points_against=points_against,
            point_win_rate=points_for/(points_for+points_against) if points_for+points_against else None,
            mean_point_difference=(points_for-points_against)/total if total else None,
            frames=sum(r['frames'] for r in selected)/total if total else None)

    by_opponent = {p['id']:dict(summary([r for r in rows if r['opponent']==p['id']]),
        by_side={s:summary([r for r in rows if r['opponent']==p['id'] and r['side']==s])
                 for s in ('left','right')},settings=p) for p in suite['profiles']}
    overall = summary(rows)
    macro = float(np.mean([v['win_rate'] for v in by_opponent.values()]))
    return dict(**overall,match_win_rate=overall['win_rate'],macro_match_win_rate=macro,
        selection_score=macro,selection_metric='duckll13_macro_match_win_rate',
        ep_return=float(np.mean([r['ep_return'] for r in rows])),
        clear_rate=overall['win_rate'],safe_frames=overall['frames'],
        by_side={s:summary([r for r in rows if r['side']==s]) for s in ('left','right')},
        by_side_serve={s+'_'+v:summary([r for r in rows if r['side']==s and r['initial_serve']==v])
                      for s in ('left','right') for v in ('left','right')},
        by_opponent=by_opponent,episodes=rows,suite_id=suite['id'],
        suite_sha256=hashlib.sha256(suite_path.read_bytes()).hexdigest(),
        duckll_commit=manifest['commit'],winning_score=config.eval_winning_score,
        learner_court_scope=config.eval_learner_side,
        serve_rule=('point winner serves; balanced initial serve and learner court'
            if config.eval_learner_side=='alternate' else
            'point winner serves; balanced initial serve; fixed learner '+config.eval_learner_side),
        levels_swept=sum(v['wins']==v['matches'] for v in by_opponent.values()),
        all_levels_swept=all(v['wins']==v['matches'] for v in by_opponent.values()),
        elapsed_seconds=time.perf_counter()-started,
        scope='Greedy full matches versus pinned DuckLL 8.0 L0-L10, L10+serve and L8+serve; no jitter; unresolved timeouts count as non-wins, without fabricated points')


@torch.no_grad()
def evaluate_builtin(model, config, *, random_policy=False, seed=10001):
    from envs.registry import make
    policy = None if random_policy else copy.deepcopy(model).cpu().eval()
    rng = np.random.default_rng(seed)
    rows = []
    # Cover all four side/serve cells; each cell gets eval_episodes rallies.
    for side in (('left','right') if config.eval_learner_side=='alternate' else (config.eval_learner_side,)):
        for serve in ('left','right'):
            fixed = replace(config,backend='node',opponent='builtin',learner_side=side,serve=serve,
                            initial_jitter=False,random_ball_x=False,own_court_penalty=0.,
                            frame_penalty=0.,duckll_sampling='uniform')
            env = make(config.game,config=fixed)
            try:
                for episode in range(config.eval_episodes):
                    obs,_ = env.reset(seed=seed+episode)
                    total = 0.
                    for frame in range(1,config.eval_max_steps+1):
                        action = int(rng.integers(18)) if random_policy else int(
                            policy(torch.from_numpy(obs)[None]).argmax(-1).item())
                        obs,reward,terminated,truncated,info = env.step(action)
                        total += reward
                        if terminated or truncated: break
                    capped = not (terminated or truncated)
                    rows.append(dict(side=side,serve=serve,seed=seed+episode,frames=frame,
                        ep_return=total,win=bool(info.get('episode_success',False)),
                        timeout=info.get('termination_reason') == 'task_timeout',
                        terminated=terminated,truncated=truncated or capped))
            finally:
                env.close()
    def summary(selected):
        if not selected:
            return dict(win_rate=None,timeout_rate=None,external_cap_rate=None,rallies=0)
        return dict(win_rate=float(np.mean([r['win'] for r in selected])),
                    timeout_rate=float(np.mean([r['timeout'] for r in selected])),
                    external_cap_rate=float(np.mean([r['truncated'] for r in selected])),
                    rallies=len(selected))
    return dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
        frames=float(np.mean([r['frames'] for r in rows])),
        safe_frames=float(np.mean([r['frames'] for r in rows])),
        clear_rate=float(np.mean([r['win'] for r in rows])),
        **summary(rows),by_side={s:summary([r for r in rows if r['side']==s]) for s in ('left','right')},
        by_side_serve={s+'_'+v:summary([r for r in rows if r['side']==s and r['serve']==v])
                      for s in ('left','right') for v in ('left','right')},
        episodes=rows,scope='Greedy model-only rallies versus original builtin AI; original starts; four side/serve cells; not 15-point matches')
