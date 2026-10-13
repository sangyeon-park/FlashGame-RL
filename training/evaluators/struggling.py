"""struggling evaluation from original starts."""
import copy
import time
import numpy as np
import torch
from dataclasses import replace
from envs.struggling.env import VectorStrugglingEnv
@torch.no_grad()
def evaluate_struggling(model, config, random_policy=False, seed=10001):
    import copy
    import time
    policy = copy.deepcopy(model).cpu().eval() if model is not None else None
    episodes = config.eval_episodes
    env = VectorStrugglingEnv(episodes, config, seed=seed)
    rng = np.random.default_rng(seed + 1)
    obs = env.reset()
    completed = np.zeros(episodes, dtype=bool)
    rows, counts, velocities = {}, np.zeros(2, dtype=int), [0.]
    started = time.perf_counter()
    limit = config.eval_max_steps or 12000
    for _ in range(limit):
        actions = (torch.from_numpy(rng.integers(2, size=episodes)) if random_policy
                   else policy(obs).argmax(dim=1))
        counts += np.bincount(actions.numpy()[~completed], minlength=2)
        outcome = env.step(actions)
        done = (outcome.terminated | outcome.truncated).numpy() & ~completed
        velocities.extend(outcome.velocity.numpy()[~completed].tolist())
        for i in np.flatnonzero(done):
            rows[int(i)] = dict(frames=int(outcome.episode_frames[i]),
                safe_frames=int(outcome.episode_safe_frames[i]), level=float(outcome.episode_q[i])-1,
                blocks=int(outcome.episode_distance[i]), ep_return=float(outcome.episode_returns[i]),
                score=int(outcome.episode_score[i]),
                cleared=bool(outcome.episode_success[i]), truncated=bool(outcome.truncated[i]))
        completed |= done
        obs = outcome.obs
        if completed.all():
            break
    for i in np.flatnonzero(~completed):
        rows[int(i)] = dict(frames=int(env.frames[i]), safe_frames=int(env.frames[i]),
            level=int(env.level[i]), blocks=int(env.blocks[i]), ep_return=float(env.returns[i]),
            score=int(env.coin_score.scores[i]),
            cleared=False, truncated=True)
    records = [rows[i] for i in range(episodes)]
    probabilities = counts / counts.sum()
    nonzero = probabilities[probabilities > 0]
    return dict(frames=float(np.mean([r["frames"] for r in records])),
        safe_frames=float(np.mean([r["safe_frames"] for r in records])),
        q=float(np.mean([r["level"]+1 for r in records])),
        distance_m=float(np.mean([r["blocks"] for r in records])),
        mean_blocks=float(np.mean([r["blocks"] for r in records])),
        score=float(np.mean([r["score"] for r in records])),
        ep_return=float(np.mean([r["ep_return"] for r in records])),
        clear_rate=float(np.mean([r["cleared"] for r in records])),
        evaluation_episodes=episodes, evaluation_seed=seed, episodes=records,
        terminated=bool(all(not r["truncated"] for r in records)),
        truncated=bool(any(r["truncated"] for r in records)), minimum_safe_margin=0.,
        v_min=min(velocities), v_max=max(velocities), v_abs_max=max(map(abs, velocities)),
        action_counts=counts.tolist(), action_entropy=float(-(nonzero*np.log(nonzero)).sum()),
        elapsed_seconds=time.perf_counter()-started,
        scope="struggling normal-mode full-internal-state model; clear=goFinish entry, not engine playback")

