"""Evaluate Fancy Pants checkpoints on more clock seeds than the in-training evaluation (two seeds).

Every checkpoint plays the same seeds, greedy (argmax) and sampled (fixed torch seed), in one batch
of environments. Per episode: return, furthest area rank, progress, and for Level 1 the shortest
route distance to its exit reached (progress = rank + 1/(1 + distance/1000), env_core.cjs). Episodes run
the full length by default (--stall-steps 0) so checkpoints trained under different rules compare by reach.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from envs.fancypants.config import FancyConfig
from envs.fancypants.env import FancyBatch
from models.mlp import build_model


def remaining(progress, rank):
    frac = progress - rank
    return round(1000 * (1 / frac - 1)) if rank == 0 and 0 < frac < 0.99 else None


def evaluate(checkpoint, seeds, mode, torch_seed, max_steps, stall_steps=0):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = build_model(ckpt['config']).eval()
    model.load_state_dict(ckpt['model_state_dict'])
    n = len(seeds)
    # The policy sees the observation of the reward mode it was trained with (returns use that reward too).
    reward_mode = ckpt.get('env_config', {}).get('reward_mode', 'route')
    env = FancyBatch(FancyConfig(workers=min(n, 10), max_episode_steps=max_steps, stall_steps=stall_steps,
                                 reward_mode=reward_mode), n, 'cpu', autoreset=False)
    generator = torch.Generator().manual_seed(torch_seed)
    returns, rows, active = np.zeros(n), [None] * n, np.ones(n, bool)
    try:
        obs = env.reset(options={'seeds': seeds})
        with torch.inference_mode():
            for _ in range(max_steps):
                logits = model(obs)
                chosen = (torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[:, 0]
                          if mode == 'sampled' else logits.argmax(-1))
                result = env.step(chosen, active_mask=torch.from_numpy(active))
                returns += result.rewards.numpy() * active
                done = (result.terminated | result.truncated).numpy() & active
                for i in np.flatnonzero(done):
                    progress, rank = float(result.episode_distance[i]), float(result.episode_rank[i])
                    rows[i] = dict(seed=seeds[i], ep_return=round(float(returns[i]), 3), rank=rank,
                                   progress=round(progress, 4), level1_remaining_px=remaining(progress, rank),
                                   success=bool(result.episode_success[i]), terminated=bool(result.terminated[i]))
                active &= ~done
                obs = result.obs
                if not active.any():
                    break
    finally:
        env.close()
    return dict(checkpoint=str(checkpoint), model=ckpt['config'].get('model', 'mlp'), reward_mode=reward_mode, global_step=ckpt['global_step'],
                mode=mode, episodes=rows,
                mean_return=float(np.mean([r['ep_return'] for r in rows])),
                mean_progress=float(np.mean([r['progress'] for r in rows])),
                max_rank=max(r['rank'] for r in rows), clear_rate=float(np.mean([r['success'] for r in rows])))


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=10, help='clock seeds 10001..10000+N')
    p.add_argument('--modes', default='greedy,sampled')
    p.add_argument('--torch-seed', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=9000)
    p.add_argument('--stall-steps', type=int, default=0)
    a = p.parse_args()
    seeds = list(range(10001, 10001 + a.seeds))
    results = []
    for checkpoint in a.checkpoints:
        for mode in a.modes.split(','):
            started = time.perf_counter()
            r = evaluate(checkpoint, seeds, mode, a.torch_seed, a.max_steps, a.stall_steps)
            r['wall_seconds'] = time.perf_counter() - started
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != 'episodes'}), flush=True)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(dict(seeds=seeds, results=results), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
