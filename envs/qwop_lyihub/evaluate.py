"""Fresh original-start greedy evaluation with authoritative upstream time/score."""
import copy,time
import numpy as np,torch

@torch.no_grad()
def evaluate(model,config,*,random_policy=False,seed=10001):
    from .env import LYiHubBatch
    policy=None if model is None else copy.deepcopy(model).cpu().eval()
    env=LYiHubBatch(config,config.eval_episodes,'cpu',autoreset=False);rng=np.random.default_rng(seed)
    rows=[None]*config.eval_episodes;started=time.perf_counter()
    try:
        obs=env.reset()
        for _ in range(config.eval_max_steps+1):
            active=np.array([r is None for r in rows])
            if not active.any():break
            a=torch.from_numpy(rng.integers(0,16,config.eval_episodes)) if random_policy else policy(obs).argmax(-1)
            out=env.step(a,active_mask=active);obs=out.obs
            for i in torch.where(out.terminated|out.truncated)[0].tolist():
                if rows[i] is None:
                    ok=bool(out.episode_success[i]);clock=float(out.episode_time[i])
                    rows[i]=dict(frames=int(out.episode_frames[i]),ep_return=float(out.episode_returns[i]),
                        distance_m=float(out.episode_distance[i]),score=float(out.episode_score[i]),time_seconds=clock,
                        success=ok,terminated=bool(out.terminated[i]),truncated=bool(out.truncated[i]),
                        finish_time_seconds=clock if ok else None)
        if any(r is None for r in rows):raise RuntimeError('Upstream time limit failed to terminate evaluation')
    finally:env.close()
    mean=lambda k:float(np.mean([r[k] for r in rows]));times=[r['finish_time_seconds'] for r in rows if r['success']]
    return dict(frames=mean('frames'),safe_frames=mean('frames'),ep_return=mean('ep_return'),distance_m=mean('distance_m'),q=mean('distance_m'),
        score=mean('score'),clear_rate=mean('success'),finish_time_seconds=float(np.mean(times)) if times else None,
        terminated=all(r['terminated'] for r in rows),truncated=any(r['truncated'] for r in rows),
        evaluation_episodes=len(rows),evaluation_seed=seed,game_mode=config.game_mode,reward_profile=config.reward_profile,policy_encoding=config.policy_encoding,
        reward_mode=config.reward_mode,episode_limit_frames=config.max_episode_steps,
        finish_time_basis='LYiHub DLL sim_time; native classic jump_landed and failure rules',
        elapsed_seconds=time.perf_counter()-started,episodes=rows,scope='Unmodified pinned LYiHub physics DLL; '+('original native task' if config.reward_mode=='native' else 'explicit displacement-speed/upright task with height/control fixed1')+'; fresh greedy evaluation')
