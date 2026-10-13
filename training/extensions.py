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


def train(config, env_config, total_timesteps, output, device='cpu'):
    """Reuse existing PQN/PPO mathematics without game-specific state access.

    Contract: fixed rollouts, discrete actions, one physical frame per decision,
    no complete-episode pilot or resume. Game-specific metrics may override
    GameDefinition.evaluate. Every new architecture declares model capabilities.
    """
    from algorithms.registry import make_algorithm
    from algorithms.pqn import linear_schedule
    from envs.registry import make_tensor_env, game_definition
    from models.registry import model_definition
    from runtime.snapshot import source_hashes
    from training.checkpoints import write_json
    from training.metrics import measure_plasticity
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
    if config.seed is not None: torch.manual_seed(config.seed)
    agent = make_algorithm(config, device, game=env_config.game)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(config=config.to_dict(), env_config=env_config.to_dict(),
                    source_sha256=source_hashes(), requested_total_timesteps=total_timesteps,
                    scope='registered-game generic fixed-rollout trainer; no resume')
    write_json(output/'config.json', metadata)
    summary = str(agent.model)+'\n'+json.dumps(dict(config=config.to_dict(),env_config=env_config.to_dict()), indent=2)
    (output/'startup_summary.txt').write_text(summary, encoding='utf-8')
    print(summary, flush=True)
    diagnostic_rng = np.random.default_rng((config.seed or 0)^0x504C4153)
    started = time.perf_counter()
    env = None
    step = 0
    try:
        env = make_tensor_env(env_config.game, config.num_envs, device, config=env_config, seed=config.seed)
        obs = env.reset(seed=config.seed)
        with SummaryWriter(str(output/'tensorboard')) as writer:
            for iteration in range(1, total_timesteps//config.batch_size+1):
                if config.anneal_lr:
                    agent.optimizer.param_groups[0]['lr'] = config.learning_rate*(1-(iteration-1)/(total_timesteps//config.batch_size))
                for t in range(config.num_steps):
                    if config.algorithm == 'pqn':
                        epsilon = linear_schedule(config.start_epsilon, config.final_epsilon, config.exploration_fraction*total_timesteps, step)
                        action = agent.act(t, obs, epsilon)
                    else: action = agent.act(t, obs)
                    outcome = env.step(action)
                    if outcome.transition_frames is not None and not torch.all(outcome.transition_frames == 1):
                        raise ValueError('Generic rollout runner requires one-frame decisions')
                    agent.record_outcomes(t, outcome.rewards, outcome.terminated, outcome.truncated, outcome.final_obs)
                    obs = outcome.obs
                    step += config.num_envs
                    done = outcome.terminated | outcome.truncated
                    for value in outcome.episode_returns[done].cpu().tolist():
                        writer.add_scalar('train/episode_return', value, step)
                agent.learn(agent.compute_returns(obs))
                if iteration == 1 or iteration % config.plasticity_interval == 0:
                    metrics = measure_plasticity(agent.model, agent.obs_buf, diagnostic_rng)
                    for key, value in metrics.items(): writer.add_scalar('plasticity/'+key, value, step)
                write_json(output/'status.json', dict(state='running', global_step=step))
        final = definition.evaluate(agent.model, env_config)
        torch.save(dict(config=config.to_dict(), env_config=env_config.to_dict(),
                        model_state_dict=agent.model.state_dict(), optimizer_state_dict=agent.optimizer.state_dict(),
                        global_step=step, iteration=iteration, eval=final), output/'final.pt')
        result = dict(state='completed', global_step=step, final_eval=final, elapsed_seconds=time.perf_counter()-started)
        write_json(output/'status.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return result
    except BaseException as error:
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
    parser.add_argument('--layer-norm', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    defaults = PPOConfig() if args.algorithm == 'ppo' else PQNConfig()
    kwargs = {name:getattr(args, name) for name in ('model','seed','num_envs','num_steps','num_minibatches','update_epochs','hidden_size','learning_rate','gamma')}
    if args.layer_norm is not None: kwargs['layer_norm'] = args.layer_norm
    config = replace(defaults, **kwargs)
    env_config = resolve_config(args.game, args.env_config, task=args.task)
    output = args.output or RUNS_ROOT/args.game/f'{args.algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    return train(config, env_config, args.total_timesteps, output, args.device)
