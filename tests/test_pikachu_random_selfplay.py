"""Seeded random drops and two independent learners in actual self-play."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.registry import make_tensor_env


class RandomSelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seeded_full_width_drop_and_autoreset_without_player_jitter(self):
        config = PikachuConfig(opponent='current_selfplay', random_ball_x=True,
                               max_rally_frames=1)
        env = make_tensor_env(config.game, 250, config=config, seed=2)
        try:
            env.reset(seed=2)
            first = env.worlds.raw_observations.copy()
            x = first[:, 0, 26]
            self.assertTrue(np.all((20 <= x) & (x <= 432)))
            self.assertGreater(len(np.unique(x)), 60)
            self.assertTrue(np.any(x < 216) and np.any(x > 216))
            np.testing.assert_array_equal(first[:, 0, 0], 36)
            np.testing.assert_array_equal(first[:, 1, 0], 396)
            for index in (28, 30):
                np.testing.assert_array_equal(first[:, 0, index], x)
            np.testing.assert_array_equal(first[:, 0, 27], 0)
            np.testing.assert_array_equal(first[:, 0, 32], 0)
            np.testing.assert_array_equal(first[:, 0, 33], 1)
            env.reset(seed=2)
            np.testing.assert_array_equal(first, env.worlds.raw_observations)
            step = env.step(torch.zeros(250, dtype=torch.long))
            self.assertTrue(step.terminated.all())
            torch.testing.assert_close(step.rewards, -torch.ones(250))
            self.assertFalse(np.array_equal(x, env.worlds.raw_observations[:, 0, 26]))
            torch.testing.assert_close(step.obs[:, -1], torch.tensor([-1., 1.] * 125))
            # Both learners observe the same physical ball, mirrored for right.
            raw = env.worlds.raw_observations
            np.testing.assert_array_equal(raw[:, 0, 26], raw[:, 1, 26])
        finally:
            env.close()

    def test_builtin_evaluation_always_disables_random_training_start(self):
        from envs.pikachu_volleyball.evaluate import evaluate_builtin
        from envs.registry import make
        observed = []

        def recording_make(game, *, config):
            observed.append(config)
            return make(game, config=config)

        config = PikachuConfig(opponent='current_selfplay', random_ball_x=True,
                               eval_episodes=1, eval_max_steps=2)
        with mock.patch('envs.registry.make', side_effect=recording_make):
            evaluate_builtin(None, config, random_policy=True)
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(not c.random_ball_x and not c.initial_jitter for c in observed))
        # The DuckLL training adapter also supports explicitly requested random drops.
        replace(config, opponent='duckll13').validate()

    def test_real_paired_rollout_updates_both_independent_models_and_saves_optimizers(self):
        from training.extensions import train
        config = PPOConfig(model='pikachu_independent_courts', observation_dim=36,
            action_dim=18, hidden_size=16, num_envs=8, num_steps=8,
            num_minibatches=4, update_epochs=2, gamma=.99, gae_lambda=.95,
            learning_rate=1e-4, seed=2, eval_interval=1)
        env_config = PikachuConfig(opponent='current_selfplay', random_ball_x=True,
            max_rally_frames=4, eval_opponent='builtin', eval_max_steps=4, eval_episodes=1)
        torch.manual_seed(2)
        initial = make_algorithm(config, game=env_config.game).model
        before = {k: v.clone() for k, v in initial.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'run'
            result = train(config, env_config, 128, output)
            saved = torch.load(output / 'final.pt', weights_only=False)
            self.assertEqual(result['global_step'], 128)
            self.assertEqual(saved['config']['gamma'], .99)
            self.assertEqual(saved['config']['gae_lambda'], .95)
            self.assertEqual(set(saved['optimizer_state_dict']), {'left', 'right'})
            self.assertEqual(result['environment_training']['mode'], 'current_selfplay')
            self.assertTrue(saved['env_config']['random_ball_x'])
            for side in ('left', 'right'):
                prefix = 'court_models.' + side + '.'
                self.assertTrue(any(not torch.equal(v, before[k])
                    for k, v in saved['model_state_dict'].items() if k.startswith(prefix)))
                self.assertTrue(saved['optimizer_state_dict'][side]['state'])
                self.assertEqual(saved['global_step'] // 2, 64)


if __name__ == '__main__':
    unittest.main()
