"""Cross-language environment integration checks, using downloaded real assets."""

from runtime.paths import node_executable
from runtime.paths import PROJECT_ROOT, resource_path

import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from configs.schema import EnvConfig
from envs.qwop.html.env import VectorQWOPEnv
from training.evaluators.qwop import evaluate_qwop

ROOT = PROJECT_ROOT


@unittest.skipUnless(node_executable() and (resource_path('RL/assets/qwop/assetbundle.parcel')).exists(),
                     'Download QWOP assets and install Node.js')
class QWOPTests(unittest.TestCase):
    def setUp(self):
        self.config = EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text()))

    def test_truncation_final_obs_and_reset(self):
        env = VectorQWOPEnv(2, replace(self.config,max_episode_steps=2), 'cpu')
        self.addCleanup(env.close)
        initial = env.reset()
        self.assertEqual(initial.shape, (2,253))
        env.step(torch.tensor([1,2]))
        result = env.step(torch.tensor([1,2]))
        self.assertTrue(result.truncated.all())
        self.assertFalse(result.terminated.any())
        self.assertTrue(torch.equal(result.obs, initial))
        self.assertFalse(torch.equal(result.final_obs, initial))
        self.assertTrue(torch.isfinite(result.final_obs).all())
        self.assertTrue((result.episode_frames == 2).all())
        self.assertFalse(env.step(torch.tensor([0,0])).truncated.any())

    def test_seeded_evaluation_and_budget(self):
        config = replace(self.config,eval_max_steps=10,eval_episodes=2)
        first = evaluate_qwop(None,config,True,123)
        second = evaluate_qwop(None,config,True,123)
        self.assertEqual(first['episodes'],second['episodes'])
        self.assertEqual(first['action_counts'],second['action_counts'])
        self.assertEqual(sum(first['action_counts']),20)
        self.assertFalse(first['truncated'])
        self.assertTrue(first['terminated'])
        self.assertEqual(first['episodes'][0]['termination_reason'],'task_timeout')
        self.assertEqual(first['clear_rate'],0)

    def test_mixed_terminal_and_truncation_batches(self):
        env = VectorQWOPEnv(2, replace(self.config,max_episode_steps=60), 'cpu')
        self.addCleanup(env.close)
        initial = env.reset().clone()
        for _ in range(47):
            result = env.step(torch.tensor([4,0]))
            self.assertFalse(result.terminated.any())
        result = env.step(torch.tensor([4,0]))
        self.assertEqual(result.terminated.tolist(), [True,False])
        self.assertFalse(result.truncated.any())
        self.assertIsNotNone(result.final_obs)
        self.assertFalse(torch.equal(result.final_obs[0],initial[0]))
        self.assertTrue(torch.equal(result.obs[0],initial[0]))
        self.assertFalse(torch.equal(result.obs[1],initial[1]))
        saved = result.obs.clone()
        for _ in range(12):result = env.step(torch.tensor([4,0]))
        self.assertEqual(result.truncated.tolist(), [False,True])
        self.assertEqual(result.episode_frames.tolist(), [12,60])
        self.assertTrue(torch.equal(result.obs[1],initial[1]))
        self.assertTrue(torch.isfinite(result.final_obs[1]).all())
        env.reset()
        self.assertTrue(torch.equal(saved[0],initial[0]))
        self.assertFalse(torch.equal(saved[1],initial[1]))
        env.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):env.reset()

    def test_invalid_actions(self):
        env = VectorQWOPEnv(1,self.config,'cpu')
        self.addCleanup(env.close)
        for actions in (torch.tensor([16]),torch.tensor([-1]),torch.tensor([.5]),torch.tensor([0,1])):
            with self.assertRaises(ValueError):
                env.step(actions)


if __name__ == '__main__':
    unittest.main()
