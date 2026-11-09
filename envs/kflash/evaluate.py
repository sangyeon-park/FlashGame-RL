"""Evaluation of a Korean flash game policy on fixed episode seeds: sampled actions (fixed torch seed) or greedy."""
from dataclasses import replace
import copy

import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    from .env import KFlashBatch
    n = config.eval_episodes
    task = replace(config, max_episode_steps=config.eval_max_steps, workers=min(config.workers, n))
    env = KFlashBatch(task, n, 'cpu', seed=seed, autoreset=False)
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
                rows[i] = dict(seed=int(seed+i), steps=int(result.episode_frames[i]), ep_return=float(returns[i]),
                    success=bool(result.episode_success[i]), score=float(result.episode_score[i]),
                    progress=float(result.episode_distance[i]), terminated=bool(result.terminated[i]),
                    truncated=bool(result.truncated[i]), game_frames=int(result.game_frames[i]))
            active &= ~done
            if not active.any():
                break
            obs = result.obs
    finally:
        env.close()
    rows = [r for r in rows if r is not None]
    report = dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
        frames=float(np.mean([r['steps'] for r in rows])), score=float(np.mean([r['score'] for r in rows])),
        progress=float(np.mean([r['progress'] for r in rows])), clear_rate=float(np.mean([r['success'] for r in rows])),
        episodes=rows, scope=f'{config.game}: seeds {seed}..{seed+n-1}; {"random" if random_policy else config.eval_policy} actions')
    # Lexicographic: clear rate, then mean score (progress = score / target).
    report['selection_score'] = 1e6*report['clear_rate'] + 1000*report['progress']
    report['selection_rule'] = 'clear rate, then mean score'
    return report
