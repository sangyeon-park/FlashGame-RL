"""Synchronized, disposable CPU/GPU simulation and real PPO benchmarks.

No training run is resumed; all benchmark models are discarded. Run as a module.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import time
from datetime import datetime

import numpy as np
import torch

from algorithms.ppo import PPOAgent
from configs.schema import PPOConfig
from envs.registry import make_tensor_env


def check_stork():
    """Fixed-action CPU/CUDA parity, outside timed regions."""
    cpu=make_tensor_env('walk-the-stork',128,'cpu')
    gpu=make_tensor_env('walk-the-stork',128,'cuda')
    try:
        cpu.reset(seed=1);gpu.reset(seed=1)
        rng=np.random.default_rng(5001)
        max_state_error,max_obs_error=0.,0.
        for _ in range(256):
            actions=torch.from_numpy(rng.integers(3,size=128))
            a,b=cpu.step(actions),gpu.step(actions.cuda())
            for name in ('rewards','terminated','truncated','episode_frames'):
                torch.testing.assert_close(getattr(a,name),getattr(b,name).cpu(),rtol=0,atol=0)
            gpu_state,gpu_obs=gpu.state.cpu(),b.obs.cpu()
            max_state_error=max(max_state_error,float((cpu.state-gpu_state).abs().max()))
            max_obs_error=max(max_obs_error,float((a.obs-gpu_obs).abs().max()))
            torch.testing.assert_close(cpu.state,gpu_state,rtol=1e-10,atol=1e-10)
            torch.testing.assert_close(a.obs,gpu_obs,rtol=1e-6,atol=1e-6)
        return dict(transitions=256*128,termination_reward_frames_exact=True,
                    max_state_abs_error=max_state_error,max_obs_abs_error=max_obs_error,
                    physics_dtype=str(cpu.dtype),state_rtol=1e-10,state_atol=1e-10)
    finally:cpu.close();gpu.close()


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def measure(game, backend, device, count, seed, *, steps=128, updates=4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    options = {} if game == 'walk-the-stork' else dict(backend=backend, opponent='current_selfplay')
    env = make_tensor_env(game, count, device, seed=seed, **options)
    try:
        obs = env.reset(seed=seed)
        action = torch.zeros(count, dtype=torch.long, device=device)
        # Environment only: includes observation/reward/autoreset, excludes actions.
        for _ in range(32):
            env.step(action)
        sync(device)
        start = time.perf_counter()
        for _ in range(steps):
            env.step(action)
        sync(device)
        env_seconds = time.perf_counter()-start
        dim, actions = env.observation_dim, env.action_dim
        config = replace(PPOConfig(), num_envs=count, num_steps=32,
                         num_minibatches=32, update_epochs=2, hidden_size=256,
                         observation_dim=dim, action_dim=actions, seed=seed)
        agent = PPOAgent(config, device)
        from runtime.model_hash import model_hash
        initial_hash=model_hash(agent.model)
        print(str(agent.model), flush=True)
        print(json.dumps(dict(game=game, backend=backend, device=device,
                              config=config.to_dict())), flush=True)
        records = []
        obs = env.reset(seed=seed)
        for iteration in range(2+updates):
            sync(device)
            start = time.perf_counter()
            for t in range(config.num_steps):
                out = env.step(agent.act(t, obs))
                agent.record_outcomes(t, out.rewards, out.terminated, out.truncated, out.final_obs)
                obs = out.obs
            sync(device)
            rollout_end = time.perf_counter()
            targets = agent.compute_returns(obs)
            sync(device)
            returns_end = time.perf_counter()
            loss, _ = agent.learn(targets)
            sync(device)
            end = time.perf_counter()
            if not np.isfinite(loss):
                raise AssertionError('Nonfinite PPO loss')
            assert agent.last_learning_metrics['ppo_optimizer_steps'] == 64
            if iteration >= 2:
                records.append(dict(rollout_s=rollout_end-start, gae_s=returns_end-rollout_end,
                                    optimizer_s=end-returns_end, total_s=end-start, loss=loss))
        return dict(game=game, backend=backend, device=device, num_envs=count, seed=seed,
                    environment_s=env_seconds, environment_frames=steps*count,
                    environment_fps=steps*count/env_seconds, config=config.to_dict(),
                    env_config=env.config.to_dict(), records=records,
                    initial_model_sha256=initial_hash,
                    buffers_on_device=all(v.device.type == device for k,v in vars(agent).items()
                                          if k.endswith('_buf') and isinstance(v,torch.Tensor)),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--game', choices=('walk-the-stork','pikachu-volleyball'), default='walk-the-stork')
    parser.add_argument('--counts', type=int, nargs='+', default=[128,1024,4096])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = dict(hardware=dict(cpu=platform.processor(), gpu=torch.cuda.get_device_name(),
                               torch=torch.__version__, cuda=torch.version.cuda, threads=1),
                  started_at=datetime.now().astimezone().isoformat(),
                  scope='Simulation incl. observations/rewards/reset; real PPO incl. GAE/optimizer/metrics; excludes evaluation/logging/checkpoints/setup. Same-step autoreset. Current selfplay counts learner streams, two per physical world.',
                  runs=[])
    sources = [Path(__file__),Path('algorithms/ppo.py'),Path('configs/schema.py'),
               Path('models/heads.py'),Path('models/mlp.py'),Path('training/optimizers.py')]
    sources += list(Path('games/walk_the_stork/simulator').glob('*.py'))
    sources += list(Path('envs/walk_the_stork').glob('*.py'))
    sources += list(Path('games/pikachu_volleyball').glob('*.cu'))
    sources += list(Path('games/pikachu_volleyball').glob('cuda*.py'))
    sources += list(Path('envs/pikachu_volleyball').glob('*.py'))
    sources += list(Path('games/pikachu_volleyball').glob('*.mjs'))
    sources += list(Path('games/pikachu_volleyball/assets/upstream').glob('*.js'))
    report['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if args.game=='walk-the-stork':report['cpu_cuda_parity']=check_stork()
    combinations = ([(d,'default') for d in ('cpu','cuda')] if args.game=='walk-the-stork'
                    else [('cpu','node'),('cuda','node'),('cuda','cuda')])
    for repeat in range(args.repeats):
        order = combinations if repeat%2==0 else combinations[::-1]
        for count in args.counts:
            for device,backend in order:
                if device == 'cuda': torch.cuda.reset_peak_memory_stats()
                row = measure(args.game, backend, device, count, 1701+repeat, updates=args.updates)
                report['runs'].append(row)
                report['benchmark_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                mean = np.mean([r['total_s'] for r in row['records']])
                print(json.dumps(dict(device=device,backend=backend,count=count,repeat=repeat,
                                      env_fps=row['environment_fps'],ppo_fps=count*32/mean)),flush=True)
    print(str(args.output/'results.json'),flush=True)


if __name__ == '__main__':
    main()
