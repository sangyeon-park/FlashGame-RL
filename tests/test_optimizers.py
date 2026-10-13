"""Optimizer selection, real Kron updates/checkpoints, and startup notice."""

from runtime.paths import PROJECT_ROOT, resource_path

import contextlib
import copy
import gc
import io
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import torch
from kron_torch import Kron
from kron_torch import kron as kron_module

from algorithms.pqn import PQNAgent
from configs.schema import PQNConfig
from training.optimizers import KRON_LEARNING_RATE_NOTICE, create_optimizer, print_optimizer_notice


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_adamw_is_default_and_rate_and_decay_are_explicit(self):
        agent = PQNAgent(PQNConfig(), "cpu")
        self.assertIsInstance(agent.optimizer, torch.optim.AdamW)
        self.assertEqual(agent.optimizer.param_groups[0]["lr"], 2.5e-4)
        self.assertEqual(agent.optimizer.param_groups[0]["weight_decay"], 0.)
        adam = PQNAgent(replace(PQNConfig(), optimizer="adam"), "cpu")
        self.assertIsInstance(adam.optimizer, torch.optim.Adam)
        kron = PQNAgent(replace(PQNConfig(), optimizer="kron"), "cpu")
        self.assertIsInstance(kron.optimizer, Kron)
        self.assertEqual(kron.optimizer.param_groups[0]["lr"], 2.5e-4)
        kron.set_learning_rate(8.333333333333333e-5)
        self.assertEqual(kron.optimizer.param_groups[0]["lr"], 8.333333333333333e-5)

    def test_requested_notice_only_for_kron(self):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            print_optimizer_notice(PQNConfig())
            print_optimizer_notice(replace(PQNConfig(), optimizer="kron"))
        self.assertEqual(stream.getvalue(), KRON_LEARNING_RATE_NOTICE+"\n")

    def test_invalid_optimizer_and_rate(self):
        for kwargs in (dict(optimizer="other"), dict(learning_rate=0),
                       dict(learning_rate=float("nan")), dict(learning_rate=float("inf")),
                       dict(weight_decay=-.1), dict(weight_decay=float("nan")),
                       dict(weight_decay=float("inf"))):
            with self.assertRaises(ValueError):
                replace(PQNConfig(), **kwargs).validate()

    def check_weight_decay_updates(self, device):
        # Isolate decay from gradient/preconditioner updates with identical RNG.
        # Also test a nonzero gradient so this verifies decoupled decay, not just
        # an inert configuration value. Both optimizers exclude 1D terms.
        for optimizer in ("adamw", "kron"):
            for gradient in (0., .1):
                with self.subTest(optimizer=optimizer, gradient=gradient, device=device):
                    initial = [torch.tensor([[3., -4.], [1., 2.]], device=device),
                               torch.tensor([3., -4.], device=device)]
                    reference = [torch.nn.Parameter(value.clone()) for value in initial]
                    decayed = [torch.nn.Parameter(value.clone()) for value in initial]
                    config = replace(PQNConfig(), optimizer=optimizer, learning_rate=.02)
                    baseline = create_optimizer(reference, config)
                    candidate = create_optimizer(decayed, replace(config, weight_decay=.3))
                    self.assertEqual(candidate.param_groups[0]["weight_decay"], .3)
                    for parameter in reference + decayed:
                        parameter.grad = torch.full_like(parameter, gradient)
                    torch.manual_seed(19)
                    with contextlib.redirect_stdout(io.StringIO()):
                        baseline.step()
                        torch.manual_seed(19)
                        candidate.step()
                    for old, plain, actual in zip(initial, reference, decayed):
                        eligible = old.ndim >= 2
                        expected = plain.detach() - .02 * .3 * old if eligible else plain.detach()
                        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
                        if eligible:
                            self.assertFalse(torch.equal(actual, plain))
                        else:
                            torch.testing.assert_close(actual, plain, rtol=0, atol=0)

    def test_adamw_and_kron_weight_decay_cpu(self):
        self.check_weight_decay_updates("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_adamw_and_kron_weight_decay_cuda(self):
        self.check_weight_decay_updates("cuda")

    def test_adamw_groups_cover_model_and_exclude_biases_and_layernorm(self):
        config = replace(PQNConfig(), weight_decay=.3, learning_rate=.02)
        agent = PQNAgent(config, "cpu")
        groups = agent.optimizer.param_groups
        grouped = [p for group in groups for p in group["params"]]
        self.assertEqual(len(grouped), len(list(agent.model.parameters())))
        self.assertEqual(len({id(p) for p in grouped}), len(grouped))
        decay = {id(p): group["weight_decay"] for group in groups for p in group["params"]}
        before = {name: p.detach().clone() for name, p in agent.model.named_parameters()}
        for name, parameter in agent.model.named_parameters():
            self.assertEqual(decay[id(parameter)], .3 if parameter.ndim >= 2 else 0.)
            parameter.grad = torch.zeros_like(parameter)
        agent.optimizer.step()
        for name, parameter in agent.model.named_parameters():
            expected = before[name] * (1 - .02 * .3) if parameter.ndim >= 2 else before[name]
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        agent.set_learning_rate(.001)
        self.assertTrue(all(group["lr"] == .001 for group in groups))

    @unittest.skipUnless(os.name == "nt", "Windows eager workaround")
    def test_eager_step_matches_package_and_does_not_mutate_its_kernels(self):
        config = replace(PQNConfig(), optimizer="kron", hidden_size=8)
        originals = {name: getattr(kron_module, name) for name in
            ("_balance_Q", "_update_precond", "_precond_grad", "_clip_update_rms")}
        actual = PQNAgent(config, "cpu")
        reference_model = copy.deepcopy(actual.model)
        reference = Kron(reference_model.parameters(), lr=config.learning_rate)
        for name, function in originals.items():
            self.assertIs(getattr(kron_module, name), function)
        self.assertFalse(actual.optimizer.param_groups[0]["preconditioner_update_probability"]._compiled)
        for _ in range(25):
            for a, b in zip(actual.model.parameters(), reference_model.parameters()):
                a.grad = torch.randn_like(a) * .01
                b.grad = a.grad.clone()
            state = torch.get_rng_state()
            with contextlib.redirect_stdout(io.StringIO()):
                with torch.compiler.set_stance("force_eager"):
                    reference.step()
                torch.set_rng_state(state)
                actual.optimizer.step()
        for a, b in zip(actual.model.parameters(), reference_model.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            for q_a, q_b in zip(actual.optimizer.state[a]["Q"], reference.state[b]["Q"]):
                torch.testing.assert_close(q_a, q_b, rtol=0, atol=0)

    @unittest.skipUnless(os.name == "nt", "Windows eager workaround")
    def test_step_and_restored_schedule_bypass_compiler(self):
        config = replace(PQNConfig(), optimizer="kron", hidden_size=8)
        agent = PQNAgent(config, "cpu")
        saved = agent.optimizer.state_dict()
        # Old checkpoints reconstruct ProbScheduler with compilation enabled.
        saved["param_groups"][0]["preconditioner_update_probability"] = kron_module.ProbScheduler()
        self.assertTrue(saved["param_groups"][0]["preconditioner_update_probability"]._compiled)
        agent.optimizer.load_state_dict(saved)
        self.assertFalse(agent.optimizer.param_groups[0]["preconditioner_update_probability"]._compiled)
        for parameter in agent.model.parameters():
            parameter.grad = torch.ones_like(parameter) * .001
        with mock.patch.object(torch.compiler, "set_stance", side_effect=AssertionError("Dynamo stance entered")), \
             mock.patch.object(kron_module, "_precond_grad", side_effect=AssertionError("Compiled kernel called")), \
             contextlib.redirect_stdout(io.StringIO()):
            agent.optimizer.step()

    @unittest.skipUnless(os.name == "nt" and sys.version_info < (3, 12),
                         "None refcount regression for pre-immortal Python")
    def test_repeated_steps_do_not_deplete_none_reference_count(self):
        agent = PQNAgent(replace(PQNConfig(), optimizer="kron", hidden_size=4), "cpu")
        for parameter in agent.model.parameters():
            parameter.grad = torch.ones_like(parameter) * .001
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(100):
                agent.optimizer.step()
        gc.collect()
        before = sys.getrefcount(None)
        for _ in range(500):
            agent.optimizer.step()
        gc.collect()
        after = sys.getrefcount(None)
        # The old implementation loses 1,500 references over these 500 calls.
        self.assertGreater(after - before, -200)

    def check_real_update(self, device, optimizer="kron"):
        config = replace(PQNConfig(), optimizer=optimizer, learning_rate=2.5e-4/3,
                         weight_decay=.01,
                         num_envs=4, num_steps=4, num_minibatches=2, update_epochs=1)
        agent = PQNAgent(config, device)
        before = [parameter.detach().clone() for parameter in agent.model.parameters()]
        agent.obs_buf.normal_()
        agent.actions_buf.random_(0, 3)
        with contextlib.redirect_stdout(io.StringIO()):
            loss, mean_q = agent.learn(torch.randn(4, 4, device=device))
        self.assertTrue(torch.isfinite(torch.tensor([loss, mean_q])).all())
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, agent.model.parameters())))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in agent.model.parameters()))
        self.assertTrue(agent.optimizer.state)
        # This is the dictionary format saved by train_pqn, not pickling the
        # Windows wrapper instance. Confirm it also loads for policy playback.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"checkpoint.pt"
            torch.save(dict(model_state_dict=agent.model.state_dict(),
                            optimizer_state_dict=agent.optimizer.state_dict(),
                            config=config.to_dict()), path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            restored = PQNAgent(PQNConfig(**saved["config"]), "cpu")
            restored.model.load_state_dict(saved["model_state_dict"])
            restored.optimizer.load_state_dict(saved["optimizer_state_dict"])
            self.assertTrue(torch.isfinite(restored.model(torch.ones(1, 3))).all())
            self.assertEqual(restored.optimizer.param_groups[0]["lr"], config.learning_rate)
            self.assertEqual(restored.optimizer.param_groups[0]["weight_decay"], config.weight_decay)

    def test_real_adamw_cpu_update_and_checkpoint(self):
        self.check_real_update("cpu", "adamw")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_real_adamw_cuda_update_and_checkpoint(self):
        self.check_real_update("cuda", "adamw")

    def test_real_kron_cpu_update_and_checkpoint(self):
        self.check_real_update("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_real_kron_cuda_update_and_checkpoint(self):
        self.check_real_update("cuda")


if __name__ == "__main__":
    unittest.main()
