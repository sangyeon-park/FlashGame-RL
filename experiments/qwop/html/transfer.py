"""Completed-policy transfer and bounded Monte Carlo value calibration.

Keep the learned actor/trunk exactly; refit only the scalar linear value head
when the episode objective changes. Never restore optimizer or step counters.
"""

from runtime.paths import PROJECT_ROOT, resource_path
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from configs.schema import EnvConfig
from models.mlp import build_model
from envs.qwop.html.env import VectorQWOPEnv, is_better_qwop_evaluation, BEST_CRITERION


def actor_digest(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):
        if name.startswith('value_head.'):continue
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_value_reuse(checkpoint,env_config):
    if EnvConfig(**checkpoint['env_config']).to_dict()!=env_config.to_dict() or checkpoint['config'].get('gamma')!=1.:
        raise ValueError('Reusing a critic requires the identical finite reward/environment and gamma1')


def completed_source(path):
    path=Path(path).resolve()
    if path.name!='best.pt':raise ValueError('Transfer requires a completed best.pt, never interrupted/latest')
    result=json.loads((path.parent/'results.json').read_text(encoding='utf8'))
    progress=result.get('global_step');target=result.get('total_timesteps')
    settings=result.get('metadata',{}).get('config',{})
    variable_completed=(settings.get('complete_episode_rollout') is True
        and isinstance(progress,int) and isinstance(target,int)
        and target<=progress<target+settings.get('num_steps',0)*settings.get('num_envs',0)
        and result.get('physical_frames')==progress and result.get('decision_steps')==progress)
    if result.get('state')!='completed' or (progress!=target and not variable_completed):
        raise ValueError('Transfer source training did not complete')
    if path.stat().st_size>32*2**20:raise ValueError('Transfer checkpoint exceeds the 32MiB safety bound')
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('algorithm')!='ppo' or checkpoint['env_config'].get('game')!='qwop':
        raise ValueError('Transfer source must be a completed QWOP PPO policy')
    if checkpoint['eval'].get('best_criterion') != BEST_CRITERION or not is_better_qwop_evaluation(checkpoint['eval'],None):
        raise ValueError('Transfer source must have a verified clean landing evaluation')
    return checkpoint


@torch.no_grad()
def fit_value_head(model,observations,targets,episode_ids,train_episodes=24,ridge=.001):
    if not torch.isfinite(observations).all() or not torch.isfinite(targets).all():
        raise ValueError('Nonfinite calibration observations/targets')
    if targets.abs().max()>2.:raise ValueError('Finite-task value calibration targets exceeded their bound')
    before=actor_digest(model.state_dict())
    features=model.forward_features(observations).double()
    design=torch.cat((features,torch.ones((len(features),1),dtype=torch.float64)),dim=1)
    train=episode_ids<train_episodes;valid=~train
    if not train.any() or not valid.any():raise ValueError('Calibration requires held-out episodes')
    y=targets.double();prediction_before=model.get_value(observations).flatten().double()
    gram=design[train].T@design[train]/train.sum()
    regularizer=torch.eye(gram.shape[0],dtype=torch.float64)*ridge;regularizer[-1,-1]=0.
    coefficients=torch.linalg.solve(gram+regularizer,design[train].T@y[train]/train.sum())
    prediction_after=design@coefficients
    mse=lambda p,mask:float(((p[mask]-y[mask])**2).mean())
    report=dict(train_samples=int(train.sum()),heldout_samples=int(valid.sum()),ridge=ridge,
        heldout_mse_before=mse(prediction_before,valid),heldout_mse_after=mse(prediction_after,valid),
        train_mse_after=mse(prediction_after,train),target_min=float(y.min()),target_max=float(y.max()))
    if not torch.isfinite(coefficients).all() or report['heldout_mse_after']>=report['heldout_mse_before']:
        raise ValueError(f'Value calibration did not improve held-out error: {report}')
    model.value_head.weight.copy_(coefficients[:-1].float().unsqueeze(0))
    model.value_head.bias.copy_(coefficients[-1:].float())
    if actor_digest(model.state_dict())!=before:raise AssertionError('Calibration changed the actor')
    report.update(actor_sha256=before,actor_unchanged=True)
    return report


@torch.no_grad()
def td_statistics(model,states,next_states,rewards,terminals,episode_ids):
    """A small MC fit error need not imply a small one-step Bellman error."""
    residual=(rewards.double()+(~terminals).double()*model.get_value(next_states).flatten().double()
              -model.get_value(states).flatten().double())
    valid=episode_ids>=24
    return dict(heldout_td_rms=float(residual[valid].square().mean().sqrt()),
                heldout_td_mean=float(residual[valid].mean()),
                heldout_td_max_abs=float(residual[valid].abs().max()))


@torch.no_grad()
def calibrate(manifest):
    from runtime.memory import MemoryGate, write
    torch.set_num_threads(1)
    options=manifest['value_calibration'];job=manifest['jobs'][0]
    source=Path(options['completed_best']);checkpoint=completed_source(source)
    model=build_model(checkpoint['config']).cpu().eval();model.load_state_dict(checkpoint['model_state_dict'])
    env_config=EnvConfig(**job['env_config']);env_config.validate()
    if not env_config.completion_time_objective or env_config.qwop_action_repeat!=1:
        raise ValueError('Calibration requires the finite completion-time reward and repeat1')
    if options.get('preserve_completed_value'):validate_value_reuse(checkpoint,env_config)
    episodes=32;stride=16;horizon=env_config.qwop_completion_horizon
    if horizon>7500:raise ValueError('Calibration horizon exceeds the bounded7500-frame data budget')
    gate=MemoryGate(Path(job['output'])/'run_support/calibration_memory_gate.json')
    gate.wait();torch.manual_seed(options.get('seed',2026))
    saved=[[] for _ in range(episodes)];prefix=np.zeros(episodes);completed=[None]*episodes
    active=np.ones(episodes,dtype=np.bool_);physical_frames=0
    with closing(VectorQWOPEnv(episodes,env_config,'cpu')) as env:
        obs=env.reset()
        for frame in range(horizon):
            gate.wait()
            if frame%stride==0:
                for i in np.flatnonzero(active):saved[i].append((obs[i].clone(),float(prefix[i])))
            actions=model.get_action_and_value(obs)[0]
            result=env.step(actions,active_mask=torch.from_numpy(active));physical_frames+=int(active.sum())
            prefix[active]=env._metrics[active,6]
            done=(result.terminated|result.truncated).numpy() & active
            if frame%stride==0:
                for i in np.flatnonzero(active):
                    saved[i][-1]+=(result.obs[i].clone(),float(env._metrics[i,0]),bool(done[i]))
            for i in np.flatnonzero(done):
                completed[i]=dict(frames=int(result.episode_frames[i]),success=bool(result.episode_success[i]),
                    return_value=float(prefix[i]))
                active[i]=False
            obs=result.obs
            if not active.any():break
    if any(e is None for e in completed):raise ValueError('Incomplete calibration episode')
    observations=[];targets=[];ids=[];next_states=[];rewards=[];terminals=[]
    for i,episode in enumerate(completed):
        for state,past_return,next_state,reward,terminal in saved[i]:
            observations.append(state);targets.append(episode['return_value']-past_return);ids.append(i)
            next_states.append(next_state);rewards.append(reward);terminals.append(terminal)
    observations=torch.stack(observations);targets=torch.tensor(targets,dtype=torch.float64)
    next_states=torch.stack(next_states);rewards=torch.tensor(rewards,dtype=torch.float64)
    terminals=torch.tensor(terminals,dtype=torch.bool);ids=torch.tensor(ids)
    if not torch.isfinite(observations).all() or not torch.isfinite(targets).all() or targets.abs().max()>2.:
        raise ValueError('Invalid or unbounded finite-task calibration data')
    td_before=td_statistics(model,observations,next_states,rewards,terminals,ids)
    if options.get('preserve_completed_value'):
        prediction=model.get_value(observations).flatten().double();heldout=ids>=24
        error=float((prediction[heldout]-targets[heldout]).square().mean())
        report=dict(heldout_mse_before=error,heldout_mse_after=error,value_reused=True,value_unchanged=True,
                    fit_attempted=False,actor_unchanged=True,actor_sha256=actor_digest(model.state_dict()),
                    train_samples=int((~heldout).sum()),heldout_samples=int(heldout.sum()),
                    target_min=float(targets.min()),target_max=float(targets.max()))
    else:
        report=fit_value_head(model,observations,targets,ids)
    report.update(td_before=td_before,td_after=td_statistics(model,observations,next_states,rewards,terminals,ids),
        transition_observation_storage_mib=(observations.numel()+next_states.numel())*observations.element_size()/2**20)
    report.update(at=datetime.now().astimezone().isoformat(),episodes=completed,
        calibration_physical_frames=physical_frames,observation_stride=stride,
        sample_storage_mib=observations.numel()*observations.element_size()/2**20,
        calibration_seed=options.get('seed',2026),
        sources=['https://arxiv.org/abs/1506.02438','https://arxiv.org/abs/1707.06347'])
    provenance=dict(kind=('completed_policy_model_transfer_same_objective' if options.get('preserve_completed_value')
                         else 'completed_policy_actor_transfer_calibrated_value'),completed_best=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        actor_sha256=actor_digest(checkpoint['model_state_dict']),optimizer_loaded=False,step_counter_loaded=False)
    torch.save(dict(model_state_dict=model.state_dict(),config=checkpoint['config'],provenance=provenance),
               job['model_initialization'])
    write(Path(job['output'])/'run_support/value_calibration.json',report)
    return report


def initialize_model(agent,path):
    if Path(path).stat().st_size>32*2**20:raise ValueError('Initializer exceeds the 32MiB safety bound')
    value=torch.load(path,map_location=agent.device,weights_only=False)
    provenance=value['provenance'];source=Path(provenance['completed_best'])
    checkpoint=completed_source(source)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=provenance['source_sha256']:
        raise ValueError('Completed transfer source changed')
    if actor_digest(value['model_state_dict'])!=actor_digest(checkpoint['model_state_dict']):
        raise ValueError('Transfer artifact actor differs from the completed source')
    if provenance.get('kind')=='completed_policy_model_transfer_same_objective':
        if any(not torch.equal(tensor.cpu(),checkpoint['model_state_dict'][name].cpu())
               for name,tensor in value['model_state_dict'].items()):
            raise ValueError('Same-objective transfer must preserve the entire completed model')
    if not all(torch.isfinite(tensor).all() for tensor in value['model_state_dict'].values()):
        raise ValueError('Transfer artifact contains nonfinite model weights')
    if agent.optimizer.state:raise ValueError('Transfer initialization requires a fresh optimizer')
    agent.model.load_state_dict(value['model_state_dict'])
    return dict(provenance,initializer=str(Path(path).resolve()),
                initializer_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
