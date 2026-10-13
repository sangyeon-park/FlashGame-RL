"""Bounded first-episode collector for finite QWOP PPO, including every failure."""

from runtime.paths import PROJECT_ROOT, resource_path
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class CompleteEpisodeBatch:
    next_obs: torch.Tensor
    episode_batch: np.ndarray
    physical_frames: int
    steps: int
    max_q: float
    velocity_min: float
    velocity_max: float


def collect_complete_episodes(agent,env,env_config,*,before_step=None):
    env_config.validate_training_objective(agent.config)
    if agent.valid_buf is None or agent.device.type!='cpu':
        raise ValueError('Complete-episode collector requires CPU masked PPO buffers')
    obs=env.reset()
    agent.begin_complete_batch()
    active=torch.ones(agent.config.num_envs,dtype=torch.bool,device=agent.device)
    batches=[]
    maximum=-float('inf');minimum_velocity=float('inf');maximum_velocity=-float('inf')
    for step in range(agent.config.num_steps):
        if before_step is not None:before_step()
        outcome=env.step(agent.act(step,obs,active),active_mask=active)
        durations=active.long()
        if outcome.transition_frames is not None and not torch.equal(outcome.transition_frames,durations):
            raise ValueError('Active worlds must execute exactly one frame and frozen worlds zero')
        done=(outcome.terminated|outcome.truncated)&active
        learning_terminal=env_config.learning_terminated(outcome.terminated,outcome.truncated)|~active
        agent.record_outcomes(step,torch.where(active,outcome.rewards,0.),learning_terminal,
                              outcome.truncated&active,None,durations)
        maximum=max(maximum,float(outcome.episode_q[active].max()))
        minimum_velocity=min(minimum_velocity,float(outcome.velocity[active].min()))
        maximum_velocity=max(maximum_velocity,float(outcome.velocity[active].max()))
        batches.append(torch.stack((done.to(env.dtype),(done&outcome.episode_success).to(env.dtype),
            torch.where(done,outcome.episode_returns,0.).to(env.dtype),
            torch.where(done,outcome.episode_score,0.).to(env.dtype),durations.to(env.dtype)),dim=1))
        obs=outcome.obs
        active=active&~done
        if not active.any():
            break
    if active.any():
        raise RuntimeError('Episode horizon reached without all native terminal/timeout flags; no censored batch is trained')
    episode_batch=torch.stack(batches).cpu().numpy()
    frames=int(episode_batch[...,4].sum())
    if int(episode_batch[...,0].sum())!=agent.config.num_envs or frames!=int(agent.valid_buf.sum()):
        raise RuntimeError('First-episode count or physical frame accounting mismatch')
    return CompleteEpisodeBatch(obs,episode_batch,frames,len(batches),maximum,minimum_velocity,maximum_velocity)


def sample_valid_observations(agent,rng,count):
    """Index the small subset before copying observations, never the whole 1GiB buffer."""
    indices=agent.valid_buf.flatten().nonzero().flatten().cpu().numpy()
    selected=rng.choice(indices,min(count,len(indices)),replace=False)
    return agent.obs_buf.reshape(-1,agent.config.observation_dim)[selected]
