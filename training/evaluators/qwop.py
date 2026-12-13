"""qwop evaluation from original starts."""
import copy
import time
import numpy as np
import torch
from dataclasses import replace
from envs.qwop.html.env import VectorQWOPEnv, BEST_CRITERION, RUN_BEST_CRITERION
@torch.no_grad()
def evaluate_qwop(model, config, random_policy=False, seed=10001):
    from dataclasses import replace
    policy = copy.deepcopy(model).cpu().eval() if model is not None else None
    # A cap makes random baselines and stalled running policies finite.
    config = replace(config, max_episode_steps=config.eval_max_steps or 7500)
    env = VectorQWOPEnv(config.eval_episodes, config, "cpu")
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    key_masks=tuple(range(16))
    episodes, counts = [None] * config.eval_episodes, np.zeros(len(key_masks), dtype=np.int64)
    frames_100m = [None] * config.eval_episodes
    try:
        obs = env.reset()
        while any(e is None for e in episodes):
            actions = (torch.from_numpy(rng.integers(0, len(key_masks), env.num_envs)) if random_policy
                       else policy(obs).argmax(dim=1))
            active = np.array([e is None for e in episodes])
            counts += np.bincount(actions.numpy()[active], minlength=len(key_masks))
            result = env.step(actions)
            obs = result.obs
            # Vectorised over the batch; only rows that newly crossed 100 m reach the Python loop.
            first_crossing = getattr(result,'first_100m_frame',None)
            crossing = (first_crossing.numpy().astype(np.int64) if first_crossing is not None else
                np.where(result.episode_distance.numpy() >= 100., result.episode_frames.numpy().astype(np.int64), -1))
            for i in np.flatnonzero(active & (crossing >= 0)).tolist():
                if frames_100m[i] is None:
                    frames_100m[i] = int(crossing[i])
            for i in torch.where(result.terminated | result.truncated)[0].tolist():
                if episodes[i] is None:
                    episodes[i] = dict(frames=int(result.episode_frames[i]),
                        distance_m=float(result.episode_distance[i]), score=float(result.episode_score[i]),
                        ep_return=float(result.episode_returns[i]), success=bool(result.episode_success[i]),
                        terminated=bool(result.terminated[i]), truncated=bool(result.truncated[i]))
                    episodes[i].update(frames_100m=frames_100m[i],
                        time_100m_seconds=None if frames_100m[i] is None else frames_100m[i]/30.,
                        finish_time_seconds=(int(result.episode_frames[i])/30.
                            if bool(result.episode_success[i]) and bool(result.terminated[i]) else None))
                    if config.humanoid_reward:
                        timeout = episodes[i]['truncated']
                        episodes[i].update(terminated=True, truncated=False,
                            termination_reason='task_timeout' if timeout else
                                'clean_landing' if episodes[i]['success'] else 'fall')
    finally:
        env.close()
    probs = counts[counts > 0] / counts.sum()
    mean = lambda key: float(np.mean([e[key] for e in episodes]))
    reached_times = [e['time_100m_seconds'] for e in episodes if e['time_100m_seconds'] is not None]
    finish_times = [e['finish_time_seconds'] for e in episodes if e['finish_time_seconds'] is not None]
    metrics = dict(frames=mean("frames"), safe_frames=mean("frames"), q=mean("distance_m"),
        reward_mode=config.qwop_reward_mode,
        mean_step_reward=sum(e['ep_return'] for e in episodes)/sum(e['frames'] for e in episodes),
        distance_m=mean("distance_m"), score=mean("score"), ep_return=mean("ep_return"),
        clear_rate=mean("success"), evaluation_episodes=len(episodes), evaluation_seed=seed,
        finish_time_seconds=float(np.mean(finish_times)) if finish_times else None,
        finish_time_basis="Clean landing game-ended frame / 30Hz; nominal game time",
        best_criterion=RUN_BEST_CRITERION if config.humanoid_reward else BEST_CRITERION,
        time_100m_seconds=float(np.mean(reached_times)) if reached_times else None,
        reach_100m_rate=len(reached_times)/len(episodes),
        time_100m_basis="First torso-distance >=100m frame / 30Hz; nominal game time, not evaluation wall time or Box2D dt",
        evaluation_max_steps=config.max_episode_steps,
        terminated=all(e["terminated"] for e in episodes), truncated=any(e["truncated"] for e in episodes),
        action_counts=counts.tolist(), action_entropy=float(-(probs*np.log(probs)).sum()),
        elapsed_seconds=time.perf_counter()-started, episodes=episodes,
        scope=(f"QWOP {config.qwop_backend} backend; original float64 Box2D, fresh original-start worlds; "
               "desktop game rules reconstructed for Chrome/MiniRacer backends; camera bounds retained"))
    if config.qwop_reward_mode == 'humanoid+time':
        metrics['time_cost_total'] = config.qwop_humanoid_time_cost * metrics['frames']
        metrics['humanoid_ep_return'] = metrics['ep_return'] + metrics['time_cost_total']
    return metrics

