"""100m crossing uses terminal metrics even when the observation auto-resets."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from configs.schema import EnvConfig
from envs.qwop.html.env import BEST_CRITERION, is_better_qwop_evaluation
from training.evaluators.qwop import evaluate_qwop


class CrossingTimeTests(unittest.TestCase):
    def test_terminal_crossing_and_unreached_episode(self):
        class FakeEnv:
            num_envs = 2
            frame = 0
            closed = False

            def reset(self):
                return torch.zeros((2, 288))

            def step(self, actions):
                self.frame += 1
                return SimpleNamespace(
                    obs=torch.zeros((2, 288)),
                    episode_distance=torch.tensor([100. if self.frame == 2 else 99.9, 99.9]),
                    episode_frames=torch.tensor([self.frame, self.frame]),
                    terminated=torch.tensor([self.frame == 2, self.frame == 2]),
                    truncated=torch.tensor([False, False]),
                    episode_score=torch.tensor([100., 99.]),
                    episode_returns=torch.tensor([1., 0.]),
                    episode_success=torch.tensor([True, False]))

            def close(self):
                self.closed = True

        env = FakeEnv()
        settings = json.loads((resource_path('RL/qwop_env.json')).read_text())
        settings['eval_episodes'] = 2
        settings['qwop_reward_mode'] = 'completion_distance'
        with patch('training.evaluators.qwop.VectorQWOPEnv', return_value=env):
            result = evaluate_qwop(None, EnvConfig(**settings), random_policy=True)
        self.assertEqual(result['episodes'][0]['frames_100m'], 2)
        self.assertAlmostEqual(result['time_100m_seconds'], 2/30.)
        self.assertIsNone(result['episodes'][1]['time_100m_seconds'])
        self.assertEqual(result['reach_100m_rate'], .5)
        self.assertAlmostEqual(result['finish_time_seconds'], 2/30.)
        self.assertIsNone(result['episodes'][1]['finish_time_seconds'])
        self.assertFalse(is_better_qwop_evaluation(result, None))
        self.assertTrue(env.closed)

    def test_best_requires_clean_finishes_and_prefers_time_over_distance(self):
        def result(seconds, **kwargs):
            return dict(best_criterion=BEST_CRITERION, clear_rate=1., terminated=True,
                        truncated=False, finish_time_seconds=seconds, **kwargs)
        previous = result(60., distance_m=120.)
        self.assertTrue(is_better_qwop_evaluation(result(55., distance_m=100.), previous))
        self.assertFalse(is_better_qwop_evaluation(result(65., distance_m=140.), previous))
        self.assertFalse(is_better_qwop_evaluation(result(60.), previous))
        for seconds in (None, float('nan'), float('inf'), 0.):
            self.assertFalse(is_better_qwop_evaluation(result(seconds), previous))
        partial = result(30.)
        partial['clear_rate'] = .5
        self.assertFalse(is_better_qwop_evaluation(partial, previous))
        timeout = result(30.)
        timeout['truncated'] = True
        self.assertFalse(is_better_qwop_evaluation(timeout, None))
        self.assertTrue(is_better_qwop_evaluation(result(55.), {'clear_rate':1., 'distance_m':130.}))
