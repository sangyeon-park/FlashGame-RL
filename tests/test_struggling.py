
from runtime.paths import PROJECT_ROOT, resource_path
import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from algorithms.pqn import PQNAgent
from configs.schema import EnvConfig, PQNConfig, PPOConfig
from models.mlp import build_model
from algorithms.ppo import PPOAgent
from envs.struggling.env import ENDING, VectorStrugglingEnv
from tools.benchmark.verify_struggling import verify


class StrugglingTests(unittest.TestCase):
    def setUp(self):
        self.config = EnvConfig(.01, -1., "divide_100", "float64", None, None, 16,
                                game="struggling")

    def env(self, **kwargs):
        return VectorStrugglingEnv(1, self.config, seed=1, **kwargs)

    def test_original_start_and_input_edges(self):
        env = self.env(fixed_pattern=[2])
        self.assertEqual(env.reset().shape, (1, 167))
        self.assertEqual(env.y[0], 365.)
        self.assertEqual(env.speed[0], 15.)
        env.step(np.array([1]))
        self.assertEqual(env.y[0], 338.5)
        self.assertEqual(env.dy[0], 26.5)
        env.step(np.array([1]))
        self.assertEqual(env.mode[0], 1)  # Holding is not a second click/shoot.
        self.assertEqual(env.dy[0], 23.)
        for _ in range(40):
            env.step(np.array([1]))
        self.assertEqual(env.mode[0], 0)
        self.assertTrue(env.button[0])
        self.assertFalse(env.click[0])  # Landing clears internal click only.
        env.step(np.array([0]))
        env.step(np.array([1]))
        self.assertEqual(env.mode[0], 1)

    def test_death_reward_and_autoreset(self):
        env = self.env(fixed_pattern=[1])
        for _ in range(100):
            result = env.step(np.array([0]))
            if result.terminated[0]:
                break
            self.assertAlmostEqual(float(result.rewards[0]), .01, places=7)
        self.assertTrue(result.terminated[0])
        self.assertFalse(result.episode_success[0])
        self.assertEqual(float(result.rewards[0]), -1.)
        self.assertEqual(env.frames[0], 0)
        self.assertAlmostEqual(float(result.episode_returns[0]),
                               .01*(int(result.episode_frames[0])-1)-1., places=6)

    def test_spin_callback_retained_after_status_becomes_jump(self):
        env = self.env(fixed_pattern=[2])
        env._spin(np.array([True]))
        env.dy[0], env.y[0] = 1., 200.
        env.step(np.array([0]))
        self.assertEqual(env.mode[0], 1)
        self.assertEqual(env.character[0], 3)
        self.assertEqual(env.dy[0], -4.25)
        env.step(np.array([0]))
        self.assertEqual(env.dy[0], -9.5)

    def test_truncation_has_final_observation(self):
        env = VectorStrugglingEnv(1, replace(self.config, max_episode_steps=1), seed=1)
        result = env.step(np.array([1]))
        self.assertTrue(result.truncated[0])
        self.assertFalse(result.terminated[0])
        self.assertNotEqual(result.final_obs[0, 0], result.obs[0, 0])
        self.assertEqual(env.frames[0], 0)

    def test_batch_resets_only_terminated_environment(self):
        env = VectorStrugglingEnv(2, self.config, seed=1, fixed_pattern=[2])
        env.character[1], env.y[1], env.dy[1] = 2, 470., -21.
        result = env.step(np.array([0, 0]))
        self.assertEqual(result.terminated.tolist(), [False, True])
        self.assertEqual(env.frames.tolist(), [1, 0])
        self.assertEqual(env.block_x[:, 0].tolist(), [-15., 0.])
        self.assertEqual(result.episode_frames.tolist(), [1, 1])

    def test_all_level_thresholds_and_finish_no_bonus(self):
        env = self.env(fixed_pattern=[2])
        observed_speeds = [15.]
        for _ in range(10000):
            old_level = env.level[0]
            result = env.step(np.array([0]), autoreset=False)
            if env.level[0] != old_level:
                observed_speeds.append(float(env.speed[0]))
                if env.level[0] == 6:
                    self.assertEqual(env.queue[0, :len(ENDING)].tolist(), ENDING)
            if result.terminated[0]:
                break
        self.assertEqual(observed_speeds, [15., 18., 21., 23., 25., 27., 27.])
        self.assertTrue(result.episode_success[0])
        self.assertEqual(env.blocks[0], 1061)
        self.assertAlmostEqual(float(result.rewards[0]), .01, places=7)

    @unittest.skipUnless((PROJECT_ROOT/'measurements/struggling_probe/stdout.log').exists(), 'recorded probe log is a local measurement, not in Git')
    def test_engine_recorded_transition(self):
        report = verify(PROJECT_ROOT/"measurements/struggling_probe/stdout.log")
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["compared_frames"], 134)

    @unittest.skipUnless((PROJECT_ROOT/'measurements/struggling_probe_flat/stdout.log').exists(), 'recorded probe log is a local measurement, not in Git')
    def test_engine_recorded_all_levels_and_ending_terrain(self):
        root = PROJECT_ROOT
        report = verify(root/"measurements/struggling_probe_flat/stdout.log", [2], {}, terrain_only=True)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["finish_frames"], [6938])


    def test_two_agents_rollout_and_checkpoint_dimensions(self):
        torch.set_num_threads(1)
        for cls, cfg in ((PQNAgent, PQNConfig()), (PPOAgent, PPOConfig())):
            cfg = replace(cfg, num_envs=2, num_steps=4, num_minibatches=2,
                          hidden_size=16, observation_dim=167, action_dim=2)
            agent = cls(cfg, "cpu")
            env = VectorStrugglingEnv(2, self.config, seed=1)
            obs = env.reset()
            for t in range(4):
                action = agent.act(t, obs, .5) if cfg.algorithm == "pqn" else agent.act(t, obs)
                result = env.step(action)
                agent.record_outcomes(t, result.rewards, result.terminated, result.truncated, result.final_obs)
                obs = result.obs
            loss, _ = agent.learn(agent.compute_returns(obs))
            self.assertTrue(np.isfinite(loss))
            restored = build_model(cfg.to_dict())
            restored.load_state_dict(agent.model.state_dict())
            self.assertEqual(restored(obs).shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
