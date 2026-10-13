
from runtime.paths import PROJECT_ROOT, resource_path
import unittest
import numpy as np
import torch
from configs.schema import PPOConfig
from algorithms.ppo import PPOAgent
from training.diagnostics import loss_interference


class DiagnosticTests(unittest.TestCase):
    def test_on_policy_gradient_probe_preserves_weights_gradients_rng_and_mode(self):
        torch.set_num_threads(1)
        agent=PPOAgent(PPOConfig(num_envs=4,num_steps=4,num_minibatches=2,hidden_size=8),'cpu')
        for step in range(4):agent.act(step,torch.randn(4,3))
        agent.model.eval()
        for parameter in agent.model.parameters():parameter.grad=torch.ones_like(parameter)*.123
        weights={k:v.clone() for k,v in agent.model.state_dict().items()}
        gradients=[p.grad.clone() for p in agent.model.parameters()]
        rng=torch.get_rng_state().clone();numpy_rng=np.random.get_state()
        targets=(torch.randn(4,4),torch.randn(4,4));rng=torch.get_rng_state().clone()
        report=loss_interference(agent,targets)
        self.assertEqual(report['samples'],16)
        self.assertGreater(report['shared_trunk_gradient_norms']['value'],0)
        self.assertEqual(report['scaled_entropy_gradient_norm'],.01*report['shared_trunk_gradient_norms']['entropy_unscaled'])
        self.assertFalse(agent.model.training);torch.testing.assert_close(torch.get_rng_state(),rng)
        np.testing.assert_array_equal(np.random.get_state()[1],numpy_rng[1])
        for k,v in agent.model.state_dict().items():torch.testing.assert_close(v,weights[k],rtol=0,atol=0)
        for p,g in zip(agent.model.parameters(),gradients):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        self.assertEqual(len(agent.optimizer.state),0)
