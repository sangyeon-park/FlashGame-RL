"""Independent court curricula use only that court's training outcomes."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import flashgame_rl
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig


class SideCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_env(self, **kwargs):
        return flashgame_rl.make_tensor_env('pikachu-volleyball', 4,
            config=PikachuConfig(opponent='duckll13',
                duckll_sampling='curriculum_side_rehearsal', **kwargs), seed=7)

    def test_each_court_advances_independently_and_requires_enough_data(self):
        env = self.make_env()
        try:
            env.reset(seed=7)
            env.recent['L0', 0].extend([True] * 49)
            env._choose_profile(0)
            self.assertEqual(env.side_frontiers.tolist(), [0, 0])
            env.recent['L0', 0].append(True)
            env._choose_profile(0)
            self.assertEqual(env.side_frontiers.tolist(), [1, 0])
            self.assertEqual(env.frontier, 0)
            env.recent['L0', 1].extend([True] * 69 + [False] * 31)
            env._choose_profile(1)
            self.assertEqual(env.side_frontiers.tolist(), [1, 0])
            env.recent['L0', 1].clear()
            env.recent['L0', 1].extend([True] * 70 + [False] * 30)
            env._choose_profile(1)
            self.assertEqual(env.side_frontiers.tolist(), [1, 1])
            self.assertEqual(env.frontier, 1)
            self.assertEqual(env.training_metadata()['curriculum_frontier_by_side'],
                             {'left': 'L1', 'right': 'L1'})
            with self.assertRaises(ValueError):
                env._choose_profile()
        finally:
            env.close()

    def test_rehearsal_targets_weak_profiles_for_the_selected_court(self):
        env = self.make_env()
        try:
            env.reset(seed=7)
            env.side_frontiers[:] = 3
            for profile in ['L0', 'L1', 'L2']:
                for side in (0, 1):
                    env.recent[profile, side].extend([True] * 100)
            env.recent['L1', 0].clear()
            env.recent['L1', 0].extend([False] * 100)
            env.recent['L2', 1].clear()
            env.recent['L2', 1].extend([False] * 100)
            for side, weak, strong in [(0, 'L1', 'L2'), (1, 'L2', 'L1')]:
                draws = [env._choose_profile(side) for _ in range(4000)]
                self.assertGreater(draws.count('L3'), 2300)
                self.assertGreater(draws.count(weak), 700)
                self.assertLess(draws.count(strong), 160)
                self.assertTrue(set(env.profiles).issubset(draws))
            self.assertEqual(env.side_frontiers.tolist(), [3, 3])
        finally:
            env.close()

    def test_real_timeout_reset_selects_for_new_court_and_seed_reset_is_repeatable(self):
        env = self.make_env(duckll_match_training=True, max_rally_frames=1)
        try:
            initial = env.reset(seed=7)
            initial_profiles = env.assigned[:]
            calls = []
            def choose(side):
                calls.append(side)
                return 'L3' if side == 0 else 'L7'
            with mock.patch.object(env.raw, '_choose_profile', side_effect=choose):
                result = env.step(torch.zeros(4, dtype=torch.long))
            self.assertEqual(calls, env.sides.tolist())
            self.assertEqual(env.assigned, ['L3' if s == 0 else 'L7' for s in env.sides])
            torch.testing.assert_close(result.rewards, -torch.ones(4))
            self.assertTrue(result.terminated.all())
            self.assertFalse(result.truncated.any())
            torch.testing.assert_close(result.obs[:, -1], -initial[:, -1])
            env.side_frontiers[:] = [4, 8]
            env.recent['L0', 0].extend([True] * 100)
            torch.testing.assert_close(env.reset(seed=7), initial)
            self.assertEqual(env.side_frontiers.tolist(), [0, 0])
            self.assertEqual(env.assigned, initial_profiles)
        finally:
            env.close()

    def test_real_ppo_side_head_checkpoint_and_evaluation(self):
        from training.extensions import train
        config = PPOConfig(model='pikachu_side_heads', observation_dim=36, action_dim=18,
            hidden_size=16, num_envs=4, num_steps=8, num_minibatches=2,
            update_epochs=1, eval_interval=1, seed=1)
        env_config = PikachuConfig(opponent='duckll13',
            duckll_sampling='curriculum_side_rehearsal', duckll_match_training=True,
            max_rally_frames=12, eval_max_steps=12, eval_episodes=2, eval_batch_profiles=True)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'side_curriculum'
            result = train(config, env_config, 64, output)
            saved = torch.load(output / 'final.pt', weights_only=False)
            self.assertEqual(saved['env_config']['duckll_sampling'], 'curriculum_side_rehearsal')
            self.assertEqual(saved['config']['model'], 'pikachu_side_heads')
            self.assertEqual(result['global_step'], 64)
            self.assertEqual(result['final_eval']['matches'], 26)
            self.assertEqual(result['environment_training']['curriculum_frontier_by_side'],
                             {'left': 'L0', 'right': 'L0'})


if __name__ == '__main__':
    unittest.main()
