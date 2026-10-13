
from runtime.paths import PROJECT_ROOT, resource_path
import json
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from configs.schema import EnvConfig
from envs.walk_the_stork.env import VectorStorkEnv, observations


class EnvTests(unittest.TestCase):
    def setUp(self):
        self.config = EnvConfig(**json.loads((resource_path('RL/approved_env.json')).read_text(encoding="utf-8")))

    def test_user_observation_scales_preserve_large_and_negative_values(self):
        state = torch.tensor([[-180., -4000., 4000.], [180., 1., 1.]],
                             dtype=torch.float64)
        expected = torch.tensor([[0., -40., 40.], [1., .01, .01]])
        torch.testing.assert_close(observations(state), expected, rtol=0, atol=0)

    def test_legacy_environment_preserves_checkpoint_scale(self):
        legacy = replace(self.config, observation_mode="divide_2000")
        env = VectorStorkEnv(1, legacy, "cpu")
        torch.testing.assert_close(env.reset(), torch.tensor([[.5, .0005, .0005]]),
                                   rtol=0, atol=0)
        legacy_state = torch.tensor([[0., -4000., 4000.]], dtype=torch.float64)
        torch.testing.assert_close(observations(legacy_state, legacy.observation_divisor),
                                   torch.tensor([[.5, -2., 2.]]), rtol=0, atol=0)

    def test_original_start_distance_order_and_autoreset(self):
        env = VectorStorkEnv(2, self.config, "cpu")
        env.state[1, 0] = 81.
        result = env.step(torch.tensor([1, 0]))
        self.assertEqual(result.terminated.tolist(), [False, True])
        torch.testing.assert_close(result.rewards, torch.tensor([.01, -1.]), rtol=0, atol=0)
        self.assertEqual(env.distance_pixels.tolist(), [0., 0.])
        self.assertEqual(env.frames.tolist(), [1, 0])
        torch.testing.assert_close(env.state[1], torch.tensor([0., 1., 1.],
            dtype=torch.float64), rtol=0, atol=0)
        env.step(torch.tensor([1, 1]))
        self.assertEqual(env.distance_pixels.tolist(), [3., 0.])

    def test_truncation_bootstraps_pre_reset_observation(self):
        env = VectorStorkEnv(1, replace(self.config, max_episode_steps=1), "cpu")
        result = env.step(torch.tensor([2]))
        self.assertTrue(result.truncated.item())
        self.assertFalse(result.terminated.item())
        self.assertNotEqual(result.final_obs[0, 0].item(), result.obs[0, 0].item())
        self.assertEqual(env.frames.item(), 0)

    def test_velocity_metadata_preserves_pre_reset_value(self):
        env = VectorStorkEnv(1, replace(self.config, max_episode_steps=1), "cpu")
        env.state[0, 1] = 4000.
        result = env.step(torch.tensor([2]))
        self.assertTrue(result.truncated.item())
        self.assertAlmostEqual(result.velocity.item(), 4001.002)
        self.assertEqual(env.state[0, 1].item(), 1.)


if __name__ == "__main__":
    unittest.main()
