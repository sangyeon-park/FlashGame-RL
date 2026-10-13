"""Synthetic PQN throughput probe; never reported as game training."""

from runtime.paths import PROJECT_ROOT, resource_path

import argparse
import json
import time

import torch

from algorithms.pqn import PQNAgent
from configs.schema import PQNConfig


def benchmark(device, iterations):
    config = PQNConfig()
    agent = PQNAgent(config, device)
    obs = torch.zeros(config.num_envs, 3, device=device)
    reward = torch.full((config.num_envs,), .01, device=device)
    terminated = torch.zeros(config.num_envs, dtype=torch.bool, device=device)
    for iteration in range(iterations + 5):
        if iteration == 5:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        for step in range(config.num_steps):
            agent.act(step, obs, .1)
            agent.record_outcomes(step, reward, terminated, terminated, None)
        agent.learn(agent.compute_returns(obs))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(device=device, iterations=iterations, elapsed_seconds=elapsed,
        seconds_per_iteration=elapsed/iterations,
        synthetic_timesteps_per_second=config.batch_size*iterations/elapsed,
        scope="synthetic PQN only, excludes environment and evaluation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [benchmark("cpu", args.iterations)]
    if torch.cuda.is_available():
        results.append(benchmark("cuda", args.iterations))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
