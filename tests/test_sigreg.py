"""Characteristic-function formula, encoder gradients, and PQN integration."""

from runtime.paths import PROJECT_ROOT, resource_path

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from algorithms.pqn import PQNAgent
from configs.schema import PQNConfig
from models.mlp import MLP
from training.regularization import SIGReg
from training.logging import TRAIN_TAGS, log_scalars


def official_loop(embeddings, num_slices=16, num_t=8, t_max=5.):
    """Scalar-grid oracle matching the pinned author's pqn.py SIGReg formula."""
    directions = torch.randn(num_slices, embeddings.shape[1], device=embeddings.device)
    directions = directions / (directions.norm(dim=1, keepdim=True) + 1e-12)
    projected = (embeddings @ directions.t()).t()
    real, imaginary = 0., 0.
    for frequency in torch.linspace(-t_max, t_max, num_t, device=embeddings.device):
        empirical_real = torch.cos(frequency * projected).mean(dim=1)
        empirical_imaginary = torch.sin(frequency * projected).mean(dim=1)
        real = real + ((empirical_real - torch.exp(-0.5 * frequency.square())) ** 2).mean()
        imaginary = imaginary + empirical_imaginary.square().mean()
    return (real + imaginary) / num_t, real / num_t, imaginary / num_t


class SIGRegTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    def check_formula_and_gradient(self, device):
        embeddings = torch.randn(128, 32, device=device, requires_grad=True)
        criterion = SIGReg(32).to(device)
        torch.manual_seed(123)
        actual = criterion(embeddings)
        actual_gradient, = torch.autograd.grad(actual[0], embeddings)
        torch.manual_seed(123)
        expected = official_loop(embeddings)
        expected_gradient, = torch.autograd.grad(expected[0], embeddings)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-5, atol=1e-7)

    def test_official_formula_and_gradient_cpu(self):
        self.check_formula_and_gradient("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_official_formula_and_gradient_cuda(self):
        self.check_formula_and_gradient("cuda")

    def test_standard_gaussian_beats_collapsed_or_shifted_embeddings(self):
        criterion = SIGReg(16)
        gaussian = torch.randn(8192, 16)
        torch.manual_seed(7)
        gaussian_loss = criterion(gaussian)[0]
        torch.manual_seed(7)
        collapsed_loss = criterion(torch.zeros_like(gaussian))[0]
        torch.manual_seed(7)
        shifted_loss = criterion(gaussian + 3.)[0]
        self.assertLess(gaussian_loss, collapsed_loss / 20.)
        self.assertLess(gaussian_loss, shifted_loss / 20.)
        # Collapsed embeddings have cos=1, sin=0 in every direction.
        expected = (1 - torch.exp(-0.5 * criterion.t_grid.square())).square().mean()
        torch.testing.assert_close(collapsed_loss, expected)

    def test_signed_representation_preserves_q_values_and_checkpoint_keys(self):
        for layer_norm in (False, True):
            model = MLP(hidden_size=16, layer_norm=layer_norm)
            inputs = torch.randn(64, 3)
            keys = list(model.state_dict())
            expected = model(inputs)
            actual, representation = model.forward_with_representation(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue((representation < 0).any())
            self.assertEqual(list(model.state_dict()), keys)
            SIGReg(16)(representation)[0].backward()
            self.assertTrue(model.linear[1].weight.grad.abs().sum() > 0)
            self.assertTrue(model.linear[4].weight.grad.abs().sum() > 0)
            self.assertIsNone(model.final.weight.grad)

    def check_updates(self, device):
        for optimizer in ("adam", "adamw", "kron"):
            with self.subTest(optimizer=optimizer, device=device):
                config = replace(PQNConfig(), optimizer=optimizer, sigreg_lambda=.2,
                    num_envs=4, num_steps=4, num_minibatches=2, update_epochs=1)
                agent = PQNAgent(config, device)
                before = agent.model.linear[4].weight.detach().clone()
                agent.obs_buf.normal_()
                agent.actions_buf.random_(0, 3)
                with contextlib.redirect_stdout(io.StringIO()):
                    loss, _ = agent.learn(torch.randn(4, 4, device=device))
                metrics = agent.last_learning_metrics
                self.assertEqual(metrics["td_loss"], loss)
                self.assertAlmostEqual(metrics["total_loss"], loss + metrics["sigreg_weighted_loss"], places=5)
                self.assertAlmostEqual(metrics["sigreg_loss"],
                    metrics["sigreg_real_loss"] + metrics["sigreg_imaginary_loss"], places=6)
                self.assertAlmostEqual(metrics["sigreg_weighted_loss"], .2 * metrics["sigreg_loss"])
                self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
                self.assertFalse(torch.equal(before, agent.model.linear[4].weight))
                self.assertTrue(all(torch.isfinite(p).all() for p in agent.model.parameters()))
                with tempfile.TemporaryDirectory() as directory:
                    with SummaryWriter(directory) as writer:
                        log_scalars(writer, metrics, TRAIN_TAGS, 4096)
                    events = EventAccumulator(directory).Reload()
                    for key, value in metrics.items():
                        logged, = events.Scalars(TRAIN_TAGS[key])
                        self.assertEqual(logged.step, 4096)
                        self.assertAlmostEqual(logged.value, value, places=6)

    def test_adam_and_kron_auxiliary_updates_cpu(self):
        self.check_updates("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_adam_and_kron_auxiliary_updates_cuda(self):
        self.check_updates("cuda")

    def test_disabled_and_old_config_defaults(self):
        legacy = PQNConfig().to_dict()
        for key in list(legacy):
            if key.startswith("sigreg_"):
                del legacy[key]
        agent = PQNAgent(PQNConfig(**legacy), "cpu")
        self.assertIsNone(agent.sigreg)
        self.assertEqual(agent.config.sigreg_lambda, 0.)

    def test_invalid_sigreg_configuration(self):
        for kwargs in (dict(sigreg_lambda=-1), dict(sigreg_lambda=float("nan")),
                       dict(sigreg_lambda=float("inf")), dict(sigreg_num_slices=0),
                       dict(sigreg_num_t=1), dict(sigreg_t_max=0),
                       dict(sigreg_t_max=float("inf"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(PQNConfig(), **kwargs).validate()


if __name__ == "__main__":
    unittest.main()
