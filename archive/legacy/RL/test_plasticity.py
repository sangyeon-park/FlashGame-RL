"""Analytic metric cases and non-invasive rollout/TensorBoard diagnostics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from .model import MLP
from .plasticity import effective_rank, measure_plasticity, unit_statistics, weight_norms
from .tensorboard_logging import TRAIN_TAGS, prepare_training_row, log_scalars


class PlasticityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_weight_norm_excludes_normalization_and_biases(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 1), torch.nn.LayerNorm(1),
            torch.nn.BatchNorm1d(1), torch.nn.SyncBatchNorm(1),
            torch.nn.GroupNorm(1, 1), torch.nn.InstanceNorm1d(1, affine=True),
            torch.nn.RMSNorm(1))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(1000.)
            model[0].weight.copy_(torch.tensor([[3., 4.]]))
        self.assertEqual(weight_norms(model), {"weight_norm_0": 5., "weight_norm": 5.})
        model.append(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model[-1].weight.fill_(12.)
        self.assertEqual(weight_norms(model)["weight_norm"], 13.)
        self.assertEqual(weight_norms(torch.nn.LayerNorm(2)), {"weight_norm": 0.})

    def test_rank_uses_uncentered_singular_values_not_variance_energy(self):
        self.assertEqual(effective_rank(torch.ones(256, 256)), 1)
        self.assertEqual(effective_rank(torch.zeros(256, 256)), 0)
        self.assertEqual(effective_rank(torch.eye(256)), 254)
        # Squaring these values would exceed .99 at k=1; srank requires k=2.
        self.assertEqual(effective_rank(torch.diag(torch.tensor([10., 1.]))), 2)
        self.assertEqual(effective_rank(torch.diag(torch.tensor([99., 1.]))), 1)

    def test_dormancy_and_sign_entropy_at_boundaries(self):
        pre = torch.tensor([[1., 0., -2., 1.], [-1., 0., -1., 1.]])
        dormant, entropy = unit_statistics(pre, pre.relu())
        torch.testing.assert_close(dormant, torch.tensor([0., 1., 1., 0.], dtype=torch.float64))
        torch.testing.assert_close(entropy, torch.tensor([1., 0., 0., 0.], dtype=torch.float64))
        self.assertEqual(dormant.mean().item(), .5)
        self.assertEqual(entropy.mean().item(), .25)
        dormant, entropy = unit_statistics(torch.zeros(10, 4), torch.zeros(10, 4))
        self.assertEqual(dormant.mean().item(), 1.)
        self.assertEqual(entropy.mean().item(), 0.)

    def test_sample_size_and_no_training_side_effects(self):
        model = MLP()
        model.train()
        # Nonuniform modes must survive diagnostics as well.
        model.final.eval()
        modes = [module.training for module in model.modules()]
        rollout = torch.randn(32, 128, 3)
        parameters = {key: value.clone() for key, value in model.state_dict().items()}
        model(rollout[0]).sum().backward()
        gradients = [parameter.grad.clone() for parameter in model.parameters()]
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        rng = np.random.default_rng(17)
        result = measure_plasticity(model, rollout, rng)
        replay = measure_plasticity(model, rollout, np.random.default_rng(17))
        self.assertEqual(result["plasticity_sample_size"], 256)
        self.assertTrue(0 <= result["effective_rank"] <= 256)
        for key, value in result.items():
            if key != "plasticity_seconds":
                self.assertEqual(value, replay[key])
                self.assertTrue(np.isfinite(value))
                if "ratio" in key or "entropy" in key:
                    self.assertTrue(0 <= value <= 1)
        self.assertEqual([module.training for module in model.modules()], modes)
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
        self.assertEqual(numpy_rng[2:], np.random.get_state()[2:])
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, parameters[key]))
        for parameter, expected in zip(model.parameters(), gradients):
            self.assertTrue(torch.equal(parameter.grad, expected))
        self.assertTrue(all(not module._forward_hooks for module in model.modules()))

    def test_recent_rollout_and_small_pool(self):
        model = MLP(hidden_size=4, layer_norm=False)
        # Features and sign statistics must use the observations supplied here.
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.fill_(1.)
                    module.bias.zero_()
        positive = measure_plasticity(model, torch.ones(1, 2, 3), np.random.default_rng(1))
        negative = measure_plasticity(model, -torch.ones(1, 2, 3), np.random.default_rng(1))
        self.assertEqual(positive["plasticity_sample_size"], 2)
        self.assertEqual(positive["effective_rank"], 1)
        self.assertEqual(positive["dormant_neuron_ratio"], 0)
        self.assertEqual(negative["effective_rank"], 0)
        self.assertEqual(negative["dormant_neuron_ratio"], 1)

    def test_tensorboard_tags_and_sparse_measurements(self):
        result = measure_plasticity(MLP(), torch.randn(32, 128, 3), np.random.default_rng(2))
        result["weight_decay"] = .02
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(directory) as writer:
                log_scalars(writer, prepare_training_row(result, "pqn"), TRAIN_TAGS, 4096)
                log_scalars(writer, {}, TRAIN_TAGS, 8192)
            events = EventAccumulator(str(Path(directory))).Reload()
            for key in ("effective_rank", "dormant_neuron_ratio", "average_unit_sign_entropy",
                        "dormant_neuron_ratio_layer_1", "dormant_neuron_ratio_layer_2",
                        "average_unit_sign_entropy_layer_1", "average_unit_sign_entropy_layer_2",
                        "weight_norm_critic"):
                recorded = events.Scalars(TRAIN_TAGS[key])
                self.assertEqual([item.step for item in recorded], [4096])
                self.assertAlmostEqual(recorded[0].value, prepare_training_row(result, "pqn")[key], delta=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_rollout_and_rng_preservation(self):
        model = MLP().cuda()
        rollout = torch.randn(32, 128, 3, device="cuda")
        random_state = torch.cuda.get_rng_state().clone()
        result = measure_plasticity(model, rollout, np.random.default_rng(4))
        self.assertEqual(result["plasticity_sample_size"], 256)
        self.assertTrue(all(np.isfinite(value) for value in result.values()))
        self.assertTrue(torch.equal(random_state, torch.cuda.get_rng_state()))
        self.assertTrue(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
