"""Bounded native full-episode screening for deterministic parameter-search policies.

This module never starts a study. Population matrix products are screening:
only an independent exported single-model replay can qualify a saved record.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import copy
from dataclasses import dataclass
import numpy as np
import torch
from experiments.qwop.html.search_core import MAX_CANDIDATES, PreparedPopulationActor, install_actor, actor_layout


@dataclass
class PopulationEvaluation:
    fitness: np.ndarray
    frames: np.ndarray
    success: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    distance_m: np.ndarray
    score: np.ndarray
    frames_100m: np.ndarray
    actions: np.ndarray
    physical_frames: int
    actor_backend: str = 'bmm'


class IndividualPopulationActor:
    """One single-model forward per candidate, using the same kernel as export."""
    def __init__(self,model,vectors):
        layout=actor_layout(model);dimension=sum(size for _,_,size in layout)
        if vectors.ndim!=2 or not 1<=len(vectors)<=MAX_CANDIDATES or vectors.shape[1]!=dimension:
            raise ValueError('Invalid individual actor population')
        self.models=[]
        for vector in vectors:
            member=copy.deepcopy(model);install_actor(member,vector);member.eval();self.models.append(member)
        self.input_dim=layout[0][1][1];self.output_dim=model.final.out_features

    @torch.no_grad()
    def __call__(self,observations,active):
        if observations.shape!=(len(self.models),self.input_dim) or observations.dtype!=torch.float32 or observations.device.type!='cpu':
            raise ValueError('Invalid individual policy observations')
        if not torch.isfinite(observations[active]).all():raise ValueError('Nonfinite active observation')
        logits=torch.zeros((len(self.models),self.output_dim))
        for i in active.nonzero().flatten().tolist():logits[i]=self.models[i](observations[i:i+1])[0]
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite individual policy output')
        return logits


@torch.no_grad()
def evaluate_population(model,vectors,env,env_config,*,before_step=None,actor_backend='bmm'):
    env_config.validate()
    if not env_config.completion_time_objective or env_config.qwop_action_repeat!=1:
        raise ValueError('Population screening requires the finite completion task and repeat1')
    count=len(vectors);horizon=env_config.qwop_completion_horizon
    if not 1<=count<=MAX_CANDIDATES or env.num_envs!=count or not 1<=horizon<=7500:
        raise ValueError('Population/world count or finite horizon exceeds the bound')
    if env_config.max_episode_steps!=horizon:
        raise ValueError('Native episode deadline must match the finite reward horizon')
    if actor_backend not in ('bmm','individual'):raise ValueError('Unsupported population actor backend')
    policy=(IndividualPopulationActor(model,vectors) if actor_backend=='individual' else PreparedPopulationActor(model,vectors))
    observations=env.reset()
    active=torch.ones(count,dtype=torch.bool)
    lengths=torch.zeros(count,dtype=torch.long)
    fitness=torch.zeros(count,dtype=torch.float64)
    success=torch.zeros(count,dtype=torch.bool)
    terminated=torch.zeros(count,dtype=torch.bool);truncated=terminated.clone()
    distances=torch.zeros(count,dtype=torch.float64);scores=distances.clone()
    first100=torch.full((count,),-1,dtype=torch.long)
    # One byte/action; <=480kB, without observation histories or rollout buffers.
    history=np.zeros((horizon,count),dtype=np.uint8)
    for step in range(horizon):
        if before_step is not None:before_step()
        actions=(policy(observations,active) if actor_backend=='individual' else policy(observations)).argmax(-1)
        history[step,active.numpy()]=actions[active].numpy().astype(np.uint8)
        outcome=env.step(actions,active_mask=active)
        if outcome.transition_frames is not None and not torch.equal(outcome.transition_frames,active.long()):
            raise ValueError('Frozen worlds must execute zero frames and active worlds exactly one')
        lengths+=active.long()
        fitness+=torch.where(active,outcome.rewards,0.).double()
        crossing=active&(first100<0)&(outcome.episode_q>=100.)
        first100[crossing]=lengths[crossing]
        done=active&(outcome.terminated|outcome.truncated)
        success[done]=outcome.episode_success[done]
        terminated[done]=outcome.terminated[done];truncated[done]=outcome.truncated[done]
        distances[done]=outcome.episode_q[done].double();scores[done]=outcome.episode_score[done].double()
        if not torch.isfinite(fitness).all():raise ValueError('Nonfinite native episode fitness')
        active=active&~done;observations=outcome.obs
        if not active.any():break
    if active.any():raise RuntimeError('Native episode failed to end at the deadline; no censored fitness accepted')
    if (success&(~terminated|truncated)).any():raise RuntimeError('Clean landing requires native termination without timeout')
    return PopulationEvaluation(fitness.numpy(),lengths.numpy(),success.numpy(),terminated.numpy(),
        truncated.numpy(),distances.numpy(),scores.numpy(),first100.numpy(),history[:step+1],int(lengths.sum()),actor_backend)


def screening_metrics(result,index):
    if not 0<=index<len(result.frames):raise ValueError('Invalid candidate index')
    clean=bool(result.success[index]);frames=int(result.frames[index]);first=int(result.frames_100m[index])
    counts=np.bincount(result.actions[:frames,index],minlength=16).tolist()
    return dict(frames=float(frames),safe_frames=float(frames),q=float(result.distance_m[index]),
        distance_m=float(result.distance_m[index]),score=float(result.score[index]),
        ep_return=float(result.fitness[index]),clear_rate=float(clean),evaluation_episodes=1,
        terminated=bool(result.terminated[index]),truncated=bool(result.truncated[index]),
        finish_time_seconds=frames/30 if clean else None,time_100m_seconds=first/30 if first>=0 else None,
        best_criterion='population_screening_requires_single_model_replay',action_counts=counts,
        scope=f'Population {result.actor_backend} screening only; exported single-model native replay required before saving a record')


@torch.no_grad()
def verify_exported_candidate(model,vector,env_config,*,evaluator=None):
    """Copy the bounded network; screening cannot change the source or certify itself."""
    if evaluator is None:
        from training.evaluators.qwop import evaluate_qwop
        evaluator=evaluate_qwop
    actor_layout(model)  # Reject unsupported or oversized models before copying.
    exported=copy.deepcopy(model)
    install_actor(exported,vector)
    exported.eval()
    return evaluator(exported,env_config)
