"""Untied court networks, optimizer isolation and real PPO save/evaluation."""
import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from algorithms.registry import make_algorithm
from configs.schema import PPOConfig
from models.registry import build_model


class IndependentCourtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, **changes):
        values = dict(model='pikachu_independent_courts', observation_dim=36,
            action_dim=18, hidden_size=16, num_envs=4, num_steps=8,
            num_minibatches=2, update_epochs=2, eval_interval=1)
        values.update(changes)
        return PPOConfig(**values)

    def observations(self, count=8):
        obs = torch.randn(count, 36)
        obs[:, 35] = torch.tensor([-1., 1.] * (count//2))
        return obs

    def fill_rollout(self, agent, court=None):
        for t in range(agent.config.num_steps):
            obs = self.observations(agent.config.num_envs)
            if court is not None:
                obs[:, 35] = court
            agent.act(t, obs)
        # Deterministic, nonconstant targets exercise both policy and critic.
        advantage = torch.linspace(-1., 1., agent.config.batch_size).reshape_as(agent.values_buf)
        return advantage, agent.values_buf.detach().clone() + advantage

    def assert_same_state(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_same_state(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_same_state(x, y)
        elif torch.is_tensor(a):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            self.assertEqual(a, b)

    def test_routes_complete_networks_with_no_shared_parameters(self):
        model = build_model(self.config().to_dict())
        left, right = model.court_models.values()
        self.assertTrue(set(map(id, left.parameters())).isdisjoint(map(id, right.parameters())))
        self.assertEqual(left.linear[1].in_features, 35)
        self.assertEqual(right.linear[1].in_features, 35)
        obs = self.observations()
        with torch.no_grad():
            for network, action, value in [(left, 3, -2), (right, 7, 5)]:
                network.final.weight.zero_(); network.final.bias.zero_()
                network.final.bias[action] = 9
                network.value_head.weight.zero_(); network.value_head.bias.fill_(value)
        self.assertEqual(model(obs).argmax(-1).tolist(), [3, 7]*4)
        torch.testing.assert_close(model.get_value(obs).flatten(), torch.tensor([-2., 5.]*4))
        action, logprob, entropy, value = model.get_action_and_value(obs)
        lp, en, val, features = model.get_action_value_and_representations(obs, action)
        for a, b in [(lp, logprob), (en, entropy), (val, value)]:
            torch.testing.assert_close(a, b)
        self.assertEqual([tuple(z.shape) for z in features], [(4, 16), (4, 16)])
        obs[:, 35] = -1
        model.zero_grad(set_to_none=True)
        (-model.get_action_and_value(obs, torch.zeros(8, dtype=torch.long))[1].mean()
         + model.get_value(obs).square().mean()).backward()
        self.assertTrue(all(p.grad is None for p in right.parameters()))
        self.assertTrue(any(p.grad is not None for p in left.parameters()))

    def test_optimizer_momentum_and_weights_on_other_court_are_unchanged(self):
        agent = make_algorithm(self.config())
        agent.learn(self.fill_rollout(agent))
        before_weights = copy.deepcopy(agent.model.court_models['right'].state_dict())
        before_optimizer = copy.deepcopy(agent.optimizer.by_side['right'].state_dict())
        before_left = copy.deepcopy(agent.model.court_models['left'].state_dict())
        agent.learn(self.fill_rollout(agent, -1))
        self.assert_same_state(before_weights, agent.model.court_models['right'].state_dict())
        self.assert_same_state(before_optimizer, agent.optimizer.by_side['right'].state_dict())
        self.assertTrue(any(not torch.equal(before_left[k], v)
            for k, v in agent.model.court_models['left'].state_dict().items()))
        self.assertEqual(agent.last_learning_metrics['right_transitions'], 0)
        self.assertEqual(agent.last_learning_metrics['left_transitions'], 32)
        restored = make_algorithm(self.config())
        restored.optimizer.load_state_dict(agent.optimizer.state_dict())
        self.assert_same_state(agent.optimizer.state_dict(), restored.optimizer.state_dict())

    def test_gae_remains_temporal_across_terminal_court_changes(self):
        agent = make_algorithm(self.config(num_envs=2, num_steps=4, num_minibatches=2,
                                          gamma=1., gae_lambda=1.))
        agent.values_buf.zero_()
        agent.rewards_buf.copy_(torch.tensor([[.1, .2], [1., .3], [.4, 1.], [-1., -1.]]))
        agent.terminated_buf.copy_(torch.tensor([[False, False], [True, False],
                                                [False, True], [True, True]]))
        agent.obs_buf[:, :, 35] = torch.tensor([[-1., 1.], [-1., 1.], [1., 1.], [1., -1.]])
        next_obs = self.observations(2)
        _, returns = agent.compute_returns(next_obs)
        torch.testing.assert_close(returns, torch.tensor([[1.1, 1.5], [1., 1.3], [-.6, 1.], [-1., -1.]]))
        # Each sample's own stored court determines the update, not its world
        # column or the post-reset court in next_obs.
        agent.actions_buf.zero_()
        with torch.no_grad():
            flat = agent.obs_buf.reshape(-1, 36)
            agent.logprobs_buf.copy_(agent.model.get_action_and_value(flat,
                torch.zeros(8, dtype=torch.long))[1].reshape(4, 2))
        agent.learn((returns, returns))
        self.assertEqual(agent.last_learning_metrics['left_transitions'], 3)
        self.assertEqual(agent.last_learning_metrics['right_transitions'], 5)

    def test_other_court_loss_does_not_change_local_advantage_norm_or_gradient_clip(self):
        first = make_algorithm(self.config(max_grad_norm=.01))
        targets = self.fill_rollout(first)
        second = make_algorithm(self.config(max_grad_norm=.01))
        second.model.load_state_dict(first.model.state_dict())
        for name in ('obs_buf', 'actions_buf', 'values_buf', 'logprobs_buf'):
            getattr(second, name).copy_(getattr(first, name))
        changed = tuple(value.clone() for value in targets)
        right = first.obs_buf[:, :, -1] == 1
        second.obs_buf[:, :, :35][right] *= 100
        for value in changed:
            value[right] *= 1000
        np.random.seed(123)
        first.learn(targets)
        np.random.seed(123)
        second.learn(changed)
        self.assert_same_state(first.model.court_models['left'].state_dict(),
                               second.model.court_models['left'].state_dict())
        self.assert_same_state(first.optimizer.by_side['left'].state_dict(),
                               second.optimizer.by_side['left'].state_dict())
        self.assertTrue(any(not torch.equal(v, second.model.court_models['right'].state_dict()[key])
            for key, v in first.model.court_models['right'].state_dict().items()))

    def test_unbalanced_batches_and_plasticity_preserve_rng_and_modes(self):
        from training.metrics import measure_plasticity
        agent = make_algorithm(self.config(num_envs=4, num_steps=4, num_minibatches=4))
        targets = self.fill_rollout(agent, -1)
        agent.obs_buf[-1, -1, -1] = 1
        # One right sample cannot normalize an unbiased std; report and skip it.
        agent.learn(targets)
        self.assertEqual(agent.last_learning_metrics['right_ppo_optimizer_steps'], 0)
        self.assertTrue(np.isfinite(agent.last_learning_metrics['total_loss']))
        state = torch.random.get_rng_state().clone()
        weights = copy.deepcopy(agent.model.state_dict())
        report = measure_plasticity(agent.model, agent.obs_buf, np.random.default_rng(5))
        self.assertEqual(report['plasticity_sample_size'], 16)
        self.assertEqual(report['left_plasticity_sample_size'], 15)
        self.assertEqual(report['right_plasticity_sample_size'], 1)
        self.assertTrue(all(module.training for module in agent.model.modules()))
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        self.assert_same_state(weights, agent.model.state_dict())

    def test_real_match_training_checkpoint_and_duckll_evaluation(self):
        from envs.pikachu_volleyball.config import PikachuConfig
        from training.extensions import train
        env = PikachuConfig(opponent='duckll13', duckll_sampling='curriculum_side_rehearsal',
            duckll_match_training=True, max_rally_frames=12,
            eval_max_steps=12, eval_episodes=2, eval_batch_profiles=True)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory)/'run'
            result = train(self.config(), env, 64, output)
            saved = torch.load(output/'final.pt', weights_only=False)
            model = build_model(saved['config'])
            model.load_state_dict(saved['model_state_dict'], strict=True)
            agent = make_algorithm(self.config())
            agent.optimizer.load_state_dict(saved['optimizer_state_dict'])
            self.assertEqual(set(saved['optimizer_state_dict']), {'left', 'right'})
            self.assertEqual(result['global_step'], 64)
            self.assertEqual(result['final_eval']['matches'], 26)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
