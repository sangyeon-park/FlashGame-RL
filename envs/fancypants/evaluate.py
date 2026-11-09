"""Fancy Pants evaluation on fixed episode seeds: sampled actions (fixed torch seed) or greedy."""
from dataclasses import replace
import copy
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    from .env import FancyBatch
    n = config.eval_episodes
    task = replace(config, max_episode_steps=config.eval_max_steps, workers=min(config.workers, n))
    env = FancyBatch(task, n, 'cpu', seed=seed, autoreset=False)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    policy = None if model is None else copy.deepcopy(model).cpu().eval()
    rows = [None]*n
    try:
        obs = env.reset(options=dict(seeds=[seed + i for i in range(n)]))
        returns = np.zeros(n)
        active = np.ones(n, dtype=bool)
        for _ in range(config.eval_max_steps):
            if random_policy:
                actions = torch.as_tensor(rng.integers(env.action_dim, size=n))
            elif config.eval_policy == 'sampled':
                actions = torch.multinomial(torch.softmax(policy(obs), -1), 1, generator=generator)[:, 0]
            else:
                actions = policy(obs).argmax(-1)
            result = env.step(actions, active_mask=torch.as_tensor(active))
            returns += result.rewards.numpy()*active
            done = (result.terminated | result.truncated).numpy() & active
            for i in np.flatnonzero(done):
                steps = int(result.episode_frames[i])
                rows[i] = dict(seed=int(seed+i), steps=steps, ep_return=float(returns[i]),
                    success=bool(result.episode_success[i]), progress=float(result.episode_distance[i]),
                    rank=float(result.episode_rank[i]), squiggles=float(result.episode_score[i]),
                    terminated=bool(result.terminated[i]), truncated=bool(result.truncated[i]),
                    game_seconds=float(result.game_frames[i])/30)
            active &= ~done
            if not active.any():
                break
            obs = result.obs
    finally:
        env.close()
    rows = [r for r in rows if r is not None]
    report = dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
        frames=float(np.mean([r['steps'] for r in rows])), progress=float(np.mean([r['progress'] for r in rows])),
        rank=float(np.mean([r['rank'] for r in rows])), squiggles=float(np.mean([r['squiggles'] for r in rows])),
        clear_rate=float(np.mean([r['success'] for r in rows])), episodes=rows,
        scope=f'Fancy Pants World 1 from timed Level 1; clock seeds {seed}..{seed+n-1}; {config.eval_policy} actions')
    # Lexicographic: clear rate, then route progress (rank + fraction), then fewer decisions.
    report['selection_score'] = (1e6*report['clear_rate'] + 1000*report['progress']
                                 + 0.1*(1 - report['frames']/config.eval_max_steps))
    report['selection_rule'] = 'clear rate, then route progress, then fewer decisions'
    return report
