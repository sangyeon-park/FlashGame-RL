"""Measure end-to-end rollout/update throughput before choosing a device."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
import time
from dataclasses import replace

import torch

from algorithms.pqn import PQNAgent
from configs.schema import EnvConfig, PQNConfig, PPOConfig
from algorithms.ppo import PPOAgent
from envs.struggling.env import VectorStrugglingEnv


def main():
    torch.set_num_threads(1)
    results = []
    for algorithm, cls, config in (("pqn", PQNAgent, PQNConfig()), ("ppo", PPOAgent, PPOConfig())):
        for device in ("cpu", "cuda"):
            if device == "cuda" and not torch.cuda.is_available():
                continue
            config = replace(config, observation_dim=167, action_dim=2,
                             num_envs=128, num_steps=32, num_minibatches=32, update_epochs=2)
            agent = cls(config, device)
            env = VectorStrugglingEnv(128, EnvConfig(.01, -1., "divide_100", "float64", None, None, 16,
                                                   game="struggling"), device, seed=1)
            obs = env.reset()
            elapsed = []
            for iteration in range(7):
                started = time.perf_counter()
                for step in range(32):
                    actions = agent.act(step, obs, .5) if algorithm == "pqn" else agent.act(step, obs)
                    outcome = env.step(actions)
                    agent.record_outcomes(step, outcome.rewards, outcome.terminated, outcome.truncated, outcome.final_obs)
                    obs = outcome.obs
                agent.learn(agent.compute_returns(obs))
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed.append(time.perf_counter()-started)
            seconds = sum(elapsed[2:])/5
            row = dict(algorithm=algorithm, device=device, seconds_per_rollout=seconds,
                       timesteps_per_second=4096/seconds, seconds_24m=24000000*seconds/4096)
            results.append(row)
            print(json.dumps(row), flush=True)
    from pathlib import Path
    Path("measurements/struggling_probe/throughput.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
