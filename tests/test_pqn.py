"""PQN return and optimizer checks against the pinned reference algorithm."""

from runtime.paths import PROJECT_ROOT, resource_path

import ast
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from algorithms.pqn import PQNAgent
from configs.schema import PQNConfig
from models.mlp import MLP


def reference_class(name, filename, namespace):
    tree = ast.parse((resource_path('RL/reference') / filename).read_text(
        encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


class PQNTests(unittest.TestCase):
    def test_finite_completion_bounds_and_gradients(self):
        from configs.schema import EnvConfig
        from models.mlp import build_model
        config=PQNConfig(gamma=1.,observation_dim=288,action_dim=16,
                         hidden_size=16,qwop_completion_q_bounds=True)
        env=EnvConfig(game='qwop',qwop_reward_mode='completion_time',qwop_potential_scale=1.,
                      max_episode_steps=7500,eval_max_steps=7500,alive_reward=0.,death_reward=-5.,
                      observation_mode='divide_100',physics_dtype='float64',eval_episodes=1)
        from envs.qwop.html.state import NATIVE_FEATURES
        env=replace(env,qwop_observation_features=NATIVE_FEATURES)
        env.validate_training_objective(config)
        model=build_model(config.to_dict())
        obs=torch.zeros(4,288)
        obs[:,0]=torch.tensor([-.5,0.,.5,1.2])
        obs[:,287]=torch.tensor([0.,.3,.8,1.])
        phi=obs[:,0:1].clamp(0,1)
        lower=-(1-obs[:,287:288])-phi
        upper=1-phi
        for bias in [-100.,0.,100.]:
            with torch.no_grad():model.final.bias.fill_(bias)
            q=model(obs)
            self.assertTrue((q>=lower).all() and (q<=upper).all())
        with torch.no_grad():model.final.bias.fill_(-4.)
        loss=(model(obs)-lower).square().mean();loss.backward()
        self.assertTrue(torch.isfinite(model.final.weight.grad).all())
        self.assertGreater(float(model.final.bias.grad.abs().sum()),0.)
        raw_features=model.forward_with_representation(obs)[0]
        torch.testing.assert_close(raw_features,model(obs))
        with self.assertRaises(ValueError):
            replace(config,gamma=.999).validate()
        with self.assertRaises(ValueError):
            replace(env,qwop_reward_mode='progress').validate_training_objective(config)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.config = replace(PQNConfig(), optimizer="adam", num_envs=4, num_steps=5,
            num_minibatches=2, hidden_size=16)
        self.agent = PQNAgent(self.config, "cpu")

    @unittest.skipUnless((resource_path('RL/reference')/'model.py').exists(), 'local reference checkout (third_party/) is not present')
    def test_requested_architecture_matches_reference(self):
        reference = reference_class("MLP", "model.py", {"nn": nn})
        expected = reference((3,), 3, hidden_size=16, layer_norm=True)
        expected.load_state_dict(self.agent.model.state_dict())
        obs = torch.randn(12, 3)
        torch.testing.assert_close(self.agent.model(obs), expected(obs), rtol=0, atol=0)
        self.assertEqual(sum(isinstance(x, nn.LayerNorm)
                             for x in self.agent.model.modules()), 2)
        self.assertEqual(sum(isinstance(x, nn.ReLU)
                             for x in self.agent.model.modules()), 2)

    @unittest.skipUnless((resource_path('RL/reference')/'agent.py').exists(), 'local reference checkout (third_party/) is not present')
    def test_returns_match_reference_including_episode_boundaries(self):
        agent = self.agent
        agent.rewards_buf.copy_(torch.randn(5, 4))
        agent.values_buf.copy_(torch.randn(5, 4))
        agent.trunc_bootstrap_values_buf.copy_(torch.randn(5, 4))
        agent.terminated_buf[0, 0] = True
        agent.terminated_buf[3, 1] = True
        agent.truncated_buf[1, 2] = True
        agent.truncated_buf[4, 3] = True
        reference = reference_class("PQNAgent", "agent.py", {"torch": torch})
        ref = SimpleNamespace(**{k: getattr(agent, k) for k in (
            "model", "rewards_buf", "values_buf", "terminated_buf",
            "truncated_buf", "trunc_bootstrap_values_buf")},
            gamma=self.config.gamma, q_lambda=self.config.q_lambda,
            num_steps=self.config.num_steps)
        obs = torch.randn(4, 3)
        actual = agent.compute_returns(obs)
        expected = reference.compute_returns(ref, obs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual[0, 0], agent.rewards_buf[0, 0])
        self.assertEqual(actual[4, 3], agent.rewards_buf[4, 3]
            + self.config.gamma * agent.trunc_bootstrap_values_buf[4, 3])

    @unittest.skipUnless((resource_path('RL/reference')/'agent.py').exists(), 'local reference checkout (third_party/) is not present')
    def test_optimizer_updates_match_reference(self):
        agent = self.agent
        agent.obs_buf.copy_(torch.randn(5, 4, 3))
        agent.actions_buf.copy_(torch.randint(0, 3, (5, 4)))
        returns = torch.randn(5, 4)
        model = MLP(16, True)
        model.load_state_dict(agent.model.state_dict())
        ref = SimpleNamespace(model=model,
            optimizer=torch.optim.Adam(model.parameters(), lr=self.config.learning_rate),
            obs_buf=agent.obs_buf, actions_buf=agent.actions_buf,
            num_envs=4, num_steps=5, loss_fn="mse", max_grad_norm=10.,
            training_error=[], q_values=[])
        reference = reference_class("PQNAgent", "agent.py", {"torch": torch,
            "np": np, "F": F})
        np.random.seed(7)
        expected_loss, expected_q = reference.learn(ref, returns, 2, 2)
        np.random.seed(7)
        actual_loss, actual_q = agent.learn(returns)
        self.assertAlmostEqual(actual_loss, expected_loss, places=6)
        self.assertAlmostEqual(actual_q, expected_q, places=6)
        for actual, expected in zip(agent.model.parameters(), model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
