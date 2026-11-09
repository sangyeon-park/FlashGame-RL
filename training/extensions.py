"""Generic discrete-game rollout runner; built-in experiments retain their runners."""
import argparse
import copy
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import torch


@torch.no_grad()
def evaluate_game(model, config, *, random_policy=False, seed=10001):
    from envs.registry import make
    env = make(config.game, config=config)
    policy = None if model is None else copy.deepcopy(model).cpu().eval()
    rng = np.random.default_rng(seed)
    episodes = getattr(config, 'eval_episodes', 1)
    cap = getattr(config, 'eval_max_steps', 1000)
    if type(episodes) is not int or episodes < 1 or type(cap) is not int or cap < 1:
        env.close()
        raise ValueError('Generic evaluation requires positive eval_episodes and eval_max_steps')
    rows = []
    try:
        with torch.random.fork_rng(devices=[]):
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed+episode)
                total = 0.
                for frame in range(1, cap+1):
                    action = int(rng.integers(env.action_space.n)) if random_policy else int(policy(torch.from_numpy(obs)[None]).argmax(-1).item())
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    if terminated or truncated: break
                capped = not (terminated or truncated)
                rows.append(dict(frames=frame, ep_return=total, terminated=terminated,
                                 truncated=truncated or capped, success=bool(info.get('episode_success', False))))
    finally:
        env.close()
    return dict(ep_return=float(np.mean([r['ep_return'] for r in rows])),
                frames=float(np.mean([r['frames'] for r in rows])),
                safe_frames=float(np.mean([r['frames'] for r in rows])),
                clear_rate=float(np.mean([r['success'] for r in rows])),
                episodes=rows, scope='registered-game original-start generic discrete evaluation')


def train(config, env_config, total_timesteps, output, device='cpu', *, memory_gate=None, resume_from=None, init_from=None):
    """Reuse existing PQN/PPO mathematics without game-specific state access.

    Contract: fixed rollouts, discrete actions, one physical frame per decision,
    no complete-episode pilot. Explicit checkpoint continuation starts fresh
    worlds at a completed PPO update boundary. Game-specific metrics may override
    GameDefinition.evaluate. Every new architecture declares model capabilities.
    """
    from algorithms.registry import make_algorithm
    from algorithms.pqn import linear_schedule
    from envs.registry import make_tensor_env, game_definition
    from models.registry import model_definition
    from runtime.snapshot import source_hashes
    from training.checkpoints import write_json, atomic_torch_save
    from training.metrics import measure_plasticity
    from training.progress import TrainingProgress
    from torch.utils.tensorboard import SummaryWriter
    if config.algorithm not in ('pqn', 'ppo'):
        raise ValueError('Generic rollout runner supports PQN/PPO; other algorithms supply their trainer')
    if getattr(config, 'complete_episode_rollout', False):
        raise ValueError('Generic runner supports fixed rollouts only')
    definition = game_definition(env_config.game)
    from gymnasium.spaces import Discrete, Box
    obs_space, action_space = definition.spaces(env_config)
    if not isinstance(action_space, Discrete) or not isinstance(obs_space, Box) or len(obs_space.shape) != 1:
        raise ValueError('PQN/PPO generic runner requires flat Box observations and Discrete actions')
    dim, actions = definition.dimensions(env_config)
    config = replace(config, observation_dim=dim, action_dim=actions)
    config.validate()
    if total_timesteps < config.batch_size: raise ValueError('Budget must include one complete rollout')
    model_definition(config.model, config.algorithm)
    if config.seed is not None:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
    agent = make_algorithm(config, device, game=env_config.game)
    resume = None
    if resume_from is not None:
        import hashlib
        resume_from=Path(resume_from)
        resume=torch.load(resume_from,map_location=device,weights_only=False)
        if config.algorithm!='ppo':raise ValueError('Checkpoint continuation currently supports PPO only')
        if resume['config']!=config.to_dict():raise ValueError('Resume requires identical learner configuration')
        old=dict(resume['env_config']);new=env_config.to_dict()
        if env_config.game=='qwop-flash':
            old.setdefault('policy_encoding','raw_v0')
        for values in (old,new):
            values.pop('backend',None);values.pop('runtime',None)
            if 'qwop_observation_features' in values:values['qwop_observation_features']=tuple(values['qwop_observation_features'])
        if env_config.game!='qwop-flash' or old!=new:
            raise ValueError('Only a Flash backend migration with an unchanged task is supported')
        if resume['global_step']!=resume['iteration']*config.batch_size:
            raise ValueError('Resume checkpoint is not at an update boundary')
        if not 0<resume['global_step']<total_timesteps:raise ValueError('Resume checkpoint is outside the requested budget')
        agent.model.load_state_dict(resume['model_state_dict'],strict=True)
        agent.optimizer.load_state_dict(resume['optimizer_state_dict'])
    init = None
    if init_from is not None:
        # Warm start: policy weights only; fresh optimizer, step count, schedule and evaluation history.
        import hashlib
        if resume is not None:raise ValueError('init_from and resume_from are exclusive')
        init_from=Path(init_from);init=torch.load(init_from,map_location=device,weights_only=False)
        if init['config']!=config.to_dict():raise ValueError('Warm start requires identical learner configuration')
        agent.model.load_state_dict(init['model_state_dict'],strict=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(config=config.to_dict(), env_config=env_config.to_dict(),
                    source_sha256=source_hashes(), requested_total_timesteps=total_timesteps,
                    scope='registered-game generic fixed-rollout trainer')
    from runtime.model_hash import model_hash
    metadata['initial_model_sha256'] = model_hash(agent.model)
    if init is not None:
        metadata['init_from']=dict(checkpoint=str(init_from.resolve()),sha256=hashlib.sha256(init_from.read_bytes()).hexdigest(),
            global_step=init['global_step'],env_config=init['env_config'],model_sha256=model_hash(agent.model),optimizer_restored=False)
    if resume is not None:
        metadata['resume']=dict(checkpoint=str(resume_from.resolve()),sha256=hashlib.sha256(resume_from.read_bytes()).hexdigest(),
            global_step=resume['global_step'],iteration=resume['iteration'],model_sha256=model_hash(agent.model),
            optimizer_restored=True,environment_state_restored=False,
            rng_restored=bool(resume.get('training_state')),
            scope='Same PPO configuration/model/optimizer/update count; fresh environment episodes. Legacy checkpoints lack RNG/world state.')
    write_json(output/'config.json', metadata)
    summary = str(agent.model)+'\n'+json.dumps(dict(config=config.to_dict(),env_config=env_config.to_dict()), indent=2)
    (output/'startup_summary.txt').write_text(summary, encoding='utf-8')
    print(summary, flush=True)
    diagnostic_rng = np.random.default_rng((config.seed or 0)^0x504C4153)
    started = time.perf_counter()
    progress = TrainingProgress(output)
    env = None
    step = resume['global_step'] if resume is not None else 0
    iteration = resume['iteration'] if resume is not None else 0
    start_step,start_iteration=step,iteration
    latest_eval, best_eval = None, None
    stop_reason = 'budget_exhausted'
    best_fast_eval = None
    track_finish_time = getattr(definition, 'track_finish_time', False)
    if resume is not None:
        import shutil
        for name in ('best.pt','best_fast.pt','best_fast.json'):
            source=resume_from.parent/name
            if source.exists():shutil.copy2(source,output/name)
        if (output/'best.pt').exists():best_eval=torch.load(output/'best.pt',map_location='cpu',weights_only=False)['eval']
        if (output/'best_fast.json').exists():best_fast_eval=json.loads((output/'best_fast.json').read_text(encoding='utf-8'))['eval']
    def score(evaluation):
        return evaluation.get('selection_score', evaluation['ep_return'])
    def save(name, evaluation):
        atomic_torch_save(dict(config=config.to_dict(), env_config=env_config.to_dict(),
            environment_training=getattr(env,'training_metadata',lambda:{})(),
            model_state_dict=agent.model.state_dict(), optimizer_state_dict=agent.optimizer.state_dict(),
            global_step=step, iteration=iteration, eval=evaluation,
            training_state=dict(torch_rng_state=torch.get_rng_state(),numpy_rng_state=np.random.get_state(),diagnostic_rng_state=diagnostic_rng.bit_generator.state)), output/name)
    def save_fast(evaluation):
        nonlocal best_fast_eval
        if track_finish_time:
            from training.fast_checkpoint import save_fast_checkpoint
            save_fast_checkpoint(output,evaluation,step,
                lambda path: save(path.name,evaluation))
            if (output/'best_fast.json').exists():
                record = json.loads((output/'best_fast.json').read_text(encoding='utf-8'))
                best_fast_eval = dict(record['eval'],global_step=record['global_step'])
    def apply_evaluation_to_sampling(evaluation):
        callback=getattr(env,'on_evaluation',None)
        update=callback(evaluation,global_step=step) if callback is not None else None
        if update is not None:
            evaluation['training_sampling_update']=update
            with (output/'sampling_history.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(update,ensure_ascii=False)+'\n')
        return update
    try:
        env = make_tensor_env(env_config.game, config.num_envs, device, config=env_config, seed=config.seed)
        policy_update = getattr(env, 'update_training_policy', None)
        on_global_step = getattr(env, 'on_global_step', None)
        if policy_update is not None:
            policy_update(agent.model, iteration=0)
        obs = env.reset(seed=config.seed)
        if resume is not None:
            training_state=resume.get('training_state')
            if training_state:
                torch.set_rng_state(training_state['torch_rng_state'].cpu())
                np.random.set_state(training_state['numpy_rng_state'])
                diagnostic_rng.bit_generator.state=training_state['diagnostic_rng_state']
            save('resume_start.pt',resume.get('eval'))
            write_json(output/'resume_audit.json',dict(metadata['resume'],loaded_model_sha256=model_hash(agent.model),
                environment_training=getattr(env,'training_metadata',lambda:{})()))
        with SummaryWriter(str(output/'tensorboard')) as writer:
            for iteration in range(start_iteration+1, total_timesteps//config.batch_size+1):
                if memory_gate is not None:
                    memory_gate.wait()
                if config.anneal_lr:
                    agent.optimizer.param_groups[0]['lr'] = config.learning_rate*(1-(iteration-1)/(total_timesteps//config.batch_size))
                cuda_episode_records = [] if torch.device(device).type == 'cuda' else None
                combo_records=[]
                for t in range(config.num_steps):
                    if config.algorithm == 'pqn':
                        epsilon = linear_schedule(config.start_epsilon, config.final_epsilon, config.exploration_fraction*total_timesteps, step)
                        action = agent.act(t, obs, epsilon)
                    else: action = agent.act(t, obs)
                    outcome = env.step(action)
                    if (getattr(env,'fixed_transition_frames',None) != 1 and
                            outcome.transition_frames is not None and not torch.all(outcome.transition_frames == 1)):
                        raise ValueError('Generic rollout runner requires one-frame decisions')
                    learning_terminated=getattr(env,'bootstrap_termination',lambda r:r.terminated)(outcome)
                    agent.record_outcomes(t, outcome.rewards, learning_terminated, outcome.truncated, outcome.final_obs)
                    obs = outcome.obs
                    step += config.num_envs
                    if on_global_step is not None:
                        on_global_step(step)
                    done = outcome.terminated | outcome.truncated
                    if getattr(outcome,'combo_counts',None) is not None:
                        combo_records.append((step,done,outcome.combo_counts,outcome.combo_bonus,outcome.episode_success))
                    if cuda_episode_records is not None:
                        # Keep fixed-size arrays on device; masked selection also
                        # synchronizes CUDA if performed inside the frame loop.
                        cuda_episode_records.append(torch.stack((done,outcome.episode_returns)))
                    else:
                        for value in outcome.episode_returns[done].cpu().tolist():
                            writer.add_scalar('train/episode_return', value, step)
                if cuda_episode_records is not None:
                    records=torch.stack(cuda_episode_records).cpu().numpy()
                    for t,(done,returns) in enumerate(records):
                        for value in returns[done.astype(bool)]:
                            writer.add_scalar('train/episode_return',float(value),
                                step-(config.num_steps-1-t)*config.num_envs)
                for at,done,counts,bonus,success in combo_records:
                    # Training-episode combo mix (sampled policy), one point per finished episode.
                    done=done.cpu();names=getattr(env,'combo_families',None) or [str(k) for k in range(counts.shape[1])]
                    for i in torch.nonzero(done).flatten().tolist():
                        c=counts[i].double().cpu();p=c[c>0]/max(1.0,float(c.sum()))
                        writer.add_scalar('combo/effective_families',float(torch.exp(-(p*p.log()).sum())) if len(p) else 0.0,at)
                        writer.add_scalar('combo/bonus',float(bonus[i]),at);writer.add_scalar('combo/success',float(success[i]),at)
                        for name,value in zip(names,c.tolist()):writer.add_scalar('combo/count_'+name,value,at)
                agent.learn(agent.compute_returns(obs))
                if track_finish_time and iteration == start_iteration+1:
                    save('latest.pt',None)
                if policy_update is not None:
                    policy_update(agent.model, iteration=iteration)
                for key, value in getattr(agent, 'last_learning_metrics', {}).items():
                    if isinstance(value, (float, int)) and np.isfinite(value):
                        writer.add_scalar('losses/'+key, value, step)
                if iteration == 1 or iteration % config.plasticity_interval == 0:
                    metrics = measure_plasticity(agent.model, agent.obs_buf, diagnostic_rng)
                    for key, value in metrics.items(): writer.add_scalar('plasticity/'+key, value, step)
                new_best = False
                if iteration % config.eval_interval == 0:
                    latest_eval = dict(definition.evaluate(agent.model, env_config), global_step=step)
                    sampling_update=apply_evaluation_to_sampling(latest_eval)
                    if sampling_update is not None:
                        writer.add_scalar('curriculum/active_profiles',len(sampling_update['active_profiles']),step)
                        writer.add_scalar('curriculum/cleared_profiles',len(sampling_update['cleared_profiles']),step)
                    writer.add_scalar('eval/episode_return', latest_eval['ep_return'], step)
                    if 'selection_score' in latest_eval:
                        writer.add_scalar('eval/selection_score',latest_eval['selection_score'],step)
                    for name, metrics in latest_eval.get('by_opponent', {}).items():
                        writer.add_scalar('eval/opponents/'+name+'/win_rate',metrics['win_rate'],step)
                    if best_eval is None or score(latest_eval) > score(best_eval):
                        best_eval, new_best = latest_eval, True
                        save('best.pt', best_eval)
                    save('latest.pt', latest_eval)
                    save_fast(latest_eval)
                    if track_finish_time and latest_eval.get('finish_time_seconds') is not None:
                        writer.add_scalar('eval/finish_time_seconds',latest_eval['finish_time_seconds'],step)
                training_metadata = getattr(env, 'training_metadata', lambda: {})()
                status = dict(state='running', algorithm=config.algorithm, global_step=step,
                    total_timesteps=total_timesteps, elapsed_seconds=time.perf_counter()-started,
                    latest_eval=latest_eval, best_eval=best_eval, environment_training=training_metadata)
                if track_finish_time:
                    status.update(iteration=iteration,best_fast_eval=best_fast_eval,
                        timesteps_per_second=(step-start_step)/max(status['elapsed_seconds'],1e-9),resume_global_step=start_step)
                write_json(output/'status.json', status)
                progress.publish(status, new_best=new_best)
                if getattr(env,'training_complete',False):
                    stop_reason='all_duckll_profiles_cleared'
                    break
        final = dict(definition.evaluate(agent.model, env_config), global_step=step)
        apply_evaluation_to_sampling(final)
        if getattr(env,'training_complete',False):stop_reason='all_duckll_profiles_cleared'
        save('final.pt', final)
        save_fast(final)
        if best_eval is None or score(final) > score(best_eval):
            best_eval = final
            save('best.pt', best_eval)
        result = dict(state='completed', algorithm=config.algorithm, global_step=step,
            stop_reason=stop_reason,
            total_timesteps=total_timesteps, final_eval=final, latest_eval=final, best_eval=best_eval,
            environment_training=getattr(env, 'training_metadata', lambda: {})(),
            elapsed_seconds=time.perf_counter()-started)
        if track_finish_time: result['best_fast_eval'] = best_fast_eval
        write_json(output/'status.json', result)
        progress.publish(result, force=True)
        print(json.dumps(result, indent=2), flush=True)
        return result
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt): save('interrupted.pt', latest_eval)
        write_json(output/'status.json', dict(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                   global_step=step, error=repr(error)))
        raise
    finally:
        if env is not None: env.close()


def train_main():
    from configs.schema import PQNConfig, PPOConfig
    from envs.registry import GAMES, resolve_config
    from models.registry import MODELS
    from runtime.paths import RUNS_ROOT
    parser = argparse.ArgumentParser(description='Registered-game generic PQN/PPO rollout runner')
    parser.add_argument('--algorithm', choices=('pqn','ppo'), default='pqn')
    parser.add_argument('--game', choices=tuple(GAMES), required=True)
    parser.add_argument('--model', choices=tuple(MODELS), default='mlp')
    parser.add_argument('--total-timesteps', type=int, required=True)
    parser.add_argument('--env-config', type=Path)
    parser.add_argument('--task')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--num-steps', type=int, default=32)
    parser.add_argument('--num-minibatches', type=int, default=4)
    parser.add_argument('--update-epochs', type=int, default=2)
    parser.add_argument('--hidden-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=2.5e-4)
    parser.add_argument('--gamma', type=float, default=.99)
    parser.add_argument('--eval-interval', type=int, default=100)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--layer-norm', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    defaults = PPOConfig() if args.algorithm == 'ppo' else PQNConfig()
    if args.torch_threads < 1: parser.error('--torch-threads must be positive')
    torch.set_num_threads(args.torch_threads)
    kwargs = {name:getattr(args, name) for name in ('model','seed','num_envs','num_steps','num_minibatches','update_epochs','hidden_size','learning_rate','gamma','eval_interval')}
    if args.layer_norm is not None: kwargs['layer_norm'] = args.layer_norm
    config = replace(defaults, **kwargs)
    env_config = resolve_config(args.game, args.env_config, task=args.task)
    output = args.output or RUNS_ROOT/args.game/f'{args.algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    return train(config, env_config, args.total_timesteps, output, args.device)
