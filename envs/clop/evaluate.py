"""Original-start CLOP evaluation with distance, score and time provenance."""
from dataclasses import replace
import copy
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, config, *, random_policy=False, seed=10001):
    from envs.registry import make
    task = replace(config, max_episode_steps=config.eval_max_steps)
    env = make('clop', config=task)
    rng = np.random.default_rng(seed)
    policy = None if model is None else copy.deepcopy(model).cpu().eval()
    rows = []
    try:
        for episode in range(config.eval_episodes):
            obs, _ = env.reset(seed=seed+episode)
            total = 0.
            for frame in range(1, config.eval_max_steps+1):
                action = int(rng.integers(16)) if random_policy else int(policy(torch.from_numpy(obs)[None]).argmax(-1).item())
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            rows.append(dict(frames=frame, ep_return=total, terminated=terminated, truncated=truncated,
                success=bool(info['episode_success']), distance_units=float(info['episode_distance']),
                game_score=float(info['episode_score']), physics_seconds=frame/60,
                original_timer_seconds=frame*.016))
    finally:
        env.close()
    return dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
        frames=float(np.mean([r['frames'] for r in rows])),
        safe_frames=float(np.mean([r['frames'] for r in rows])),
        distance_units=float(np.mean([r['distance_units'] for r in rows])),
        game_score=float(np.mean([r['game_score'] for r in rows])),
        clear_rate=float(np.mean([r['success'] for r in rows])), episodes=rows,
        scope=f'original-start CLOP; backend={config.backend}; goal trigger, before result-panel delay')
