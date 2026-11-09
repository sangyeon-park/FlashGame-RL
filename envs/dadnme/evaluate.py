"""Greedy Dad 'n Me evaluation on fixed episode seeds."""
from dataclasses import replace
import copy
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    from .env import DadBatch
    n = config.eval_episodes
    task = replace(config, max_episode_steps=config.eval_max_steps, workers=min(config.workers, n))
    env = DadBatch(task, n, 'cpu', seed=seed, autoreset=False)
    rng = np.random.default_rng(seed)
    policy = None if model is None else copy.deepcopy(model).cpu().eval()
    rows = [None]*n
    try:
        obs = env.reset(options=dict(seeds=[seed + i for i in range(n)]))
        returns = np.zeros(n)
        active = np.ones(n, dtype=bool)
        for _ in range(config.eval_max_steps):
            if random_policy:
                actions = torch.as_tensor(rng.integers(env.action_dim, size=n))
            else:
                actions = policy(obs).argmax(-1)
            result = env.step(actions, active_mask=torch.as_tensor(active))
            returns += result.rewards.numpy()*active
            done = (result.terminated | result.truncated).numpy() & active
            for i in np.flatnonzero(done):
                steps = int(result.episode_frames[i])
                rows[i] = dict(seed=int(seed+i), steps=steps, ep_return=float(returns[i]),
                    success=bool(result.episode_success[i]), checkpoint=float(result.episode_distance[i]),
                    kills=float(result.episode_score[i]), terminated=bool(result.terminated[i]),
                    truncated=bool(result.truncated[i]), game_seconds=steps*config.action_repeat/45)
                if config.reward_mode != 'base_v1':
                    rows[i].update(base_return=float(result.episode_base_returns[i]),
                        combo_bonus=float(result.combo_bonus[i]), combo_coverage=float(result.combo_coverage[i]),
                        combo_counts=[int(x) for x in result.combo_counts[i]],
                        combo_types=int((result.combo_counts[i] > 0).sum()),
                        combo_damage=float(result.combo_damage[i]))
                    counts = result.combo_counts[i].double()
                    p = counts[counts > 0]/max(1.0, float(counts.sum()))
                    # Effective number of families (exp of the count entropy): 1 for one family, 9 for an even mix.
                    rows[i]['combo_effective'] = float(torch.exp(-(p*p.log()).sum())) if len(p) else 0.0
                    if config.reward_mode == 'combo_v3':
                        # Fraction of the bonus a perfectly rotated damage mix would earn (0: one family only).
                        rows[i]['combo_variety'] = rows[i]['combo_bonus']/max(1e-9, config.combo_scale*rows[i]['combo_damage'])
            active &= ~done
            if not active.any():
                break
            obs = result.obs
    finally:
        env.close()
    rows = [r for r in rows if r is not None]
    report = dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
        frames=float(np.mean([r['steps'] for r in rows])), checkpoint=float(np.mean([r['checkpoint'] for r in rows])),
        kills=float(np.mean([r['kills'] for r in rows])), clear_rate=float(np.mean([r['success'] for r in rows])),
        episodes=rows, scope=f"Dad 'n Me from the level start; seeds {seed}..{seed+n-1}; backend={config.backend}")

    if config.reward_mode != 'base_v1':
        from games.dadnme.combo_reward import COMBO_FAMILIES
        report.update(combo_registry=list(COMBO_FAMILIES),
            base_return=float(np.mean([r['base_return'] for r in rows])),
            combo_bonus=float(np.mean([r['combo_bonus'] for r in rows])),
            combo_coverage=float(np.mean([r['combo_coverage'] for r in rows])),
            combo_types=float(np.mean([r['combo_types'] for r in rows])),
            combo_damage=float(np.mean([r['combo_damage'] for r in rows])),
            combo_effective=float(np.mean([r['combo_effective'] for r in rows])))
        if config.reward_mode == 'combo_v3':
            report['combo_variety'] = float(np.mean([r['combo_variety'] for r in rows]))
        # Lexicographic for two seeds: each term's range is below the previous term's smallest
        # step of a mean (checkpoint 0..11, kills 0..38, coverage in 1/9 steps, speed 0..1).
        if config.reward_mode == 'combo_v5':
            # Variety before speed: effective families 0..9 (*0.5 < one kill step); speed only breaks near-ties.
            report['selection_score']=(1e6*report['clear_rate']+1000*report['checkpoint']+10*report['kills']
                +0.5*report['combo_effective']+0.01*(1-report['frames']/config.eval_max_steps))
            report['selection_rule']='clear rate, then checkpoint, then kills, then effective combo families, then fewer decisions'
        else:
            report['selection_score']=(1e6*report['clear_rate']+1000*report['checkpoint']+10*report['kills']
                +4*report['combo_coverage']+0.1*(1-report['frames']/config.eval_max_steps))
            report['selection_rule']='clear rate, then checkpoint, then kills, then combo coverage, then fewer decisions'
    return report
