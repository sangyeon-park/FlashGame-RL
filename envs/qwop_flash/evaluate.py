"""Greedy fresh-world Flash evaluation; report finish time separately from return."""
import copy
from dataclasses import replace
import time
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    from envs.qwop_flash.env import FlashBatch
    config = replace(config,max_episode_steps=config.eval_max_steps)
    policy = None if model is None else copy.deepcopy(model).cpu().eval()
    env = FlashBatch(config,config.eval_episodes,'cpu',autoreset=False)
    rng = np.random.default_rng(seed)
    rows = [None]*config.eval_episodes
    started = time.perf_counter()
    try:
        obs = env.reset()
        while any(row is None for row in rows):
            active = np.array([row is None for row in rows])
            actions = (torch.from_numpy(rng.integers(0,16,config.eval_episodes))
                if random_policy else policy(obs).argmax(-1))
            result = env.step(actions,active_mask=active)
            obs = result.obs
            for i in torch.where(result.terminated|result.truncated)[0].tolist():
                if rows[i] is None:
                    frames = int(result.episode_frames[i])
                    success = bool(result.episode_success[i])
                    rows[i] = dict(frames=frames,ep_return=float(result.episode_returns[i]),
                        distance_m=float(result.episode_distance[i]),score=float(result.episode_score[i]),
                        success=success,terminated=True,truncated=False,
                        frames_100m=int(result.first_100m_frame[i]),
                        finish_time_seconds=frames/30 if success else None)
    finally: env.close()
    mean = lambda key: float(np.mean([row[key] for row in rows]))
    times = [row['finish_time_seconds'] for row in rows if row['success']]
    return dict(frames=mean('frames'),safe_frames=mean('frames'),ep_return=mean('ep_return'),
        distance_m=mean('distance_m'),q=mean('distance_m'),score=mean('score'),
        clear_rate=mean('success'),finish_time_seconds=float(np.mean(times)) if times else None,
        terminated=True,truncated=False,evaluation_episodes=len(rows),evaluation_seed=seed,
        best_criterion='max_mean_episode_return',reward_mode='humanoid+speed',target_speed=config.target_speed,
        finish_time_basis='Original Flash clean landing; frame / 30Hz nominal game time',
        elapsed_seconds=time.perf_counter()-started,episodes=rows,
        scope=('SWF-derived original Box2D/game logic directly executed by Node.js; fresh worlds; finite parity validation against Ruffle' if config.backend=='direct' else 'Original downloaded Flash SWF Box2D bytecode in Ruffle; synchronous original event order; fresh worlds; not Adobe Flash Player'))
