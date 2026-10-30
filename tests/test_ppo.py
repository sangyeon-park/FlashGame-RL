"""CleanRL reference parity and PPO boundaries; no training job is launched."""

from runtime.paths import PROJECT_ROOT, resource_path

import ast
import contextlib
import copy
import io
import os
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from configs.schema import EnvConfig, PPOConfig, PQNConfig
from models.mlp import build_model, MLP
from training.metrics import measure_plasticity
from algorithms.ppo import PPOAgent, clipped_losses
from models.heads import ActorCritic, SeparateActorCritic
from training.optimizers import create_optimizer
from training.logging import TRAIN_TAGS
from training.trainers.on_policy import train
from training.checkpoints import save_checkpoint

REFERENCE = Path(__file__).parent / 'reference/cleanrl_ppo.py'


def reference_objects():
    tree = ast.parse(REFERENCE.read_text(encoding="utf-8"))
    namespace = dict(np=np, torch=torch, nn=nn, Categorical=Categorical,
                     dataclass=dataclass, os=os, __file__=str(REFERENCE), __name__=__name__)
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in ("Args", "Agent", "layer_init")]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(REFERENCE), "exec"), namespace)
    return namespace, tree


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        np.random.seed(13)

    def test_defaults_match_pqn_and_remaining_cleanrl_parameters(self):
        namespace, _ = reference_objects()
        expected, actual = namespace["Args"](), PPOConfig()
        for name in ("num_envs", "num_steps", "gamma",
                     "gae_lambda", "num_minibatches", "update_epochs", "norm_adv",
                     "clip_coef", "clip_vloss", "ent_coef", "vf_coef",
                     "target_kl", "seed", "torch_deterministic"):
            self.assertEqual(getattr(actual, name), getattr(expected, name), name)
        for name in ("optimizer", "learning_rate", "anneal_lr", "weight_decay",
                     "max_grad_norm", "hidden_size"):
            self.assertEqual(getattr(actual, name), getattr(PQNConfig(), name), name)
        self.assertFalse(actual.layer_norm)
        self.assertTrue(PQNConfig().layer_norm)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in ActorCritic().modules()))
        self.assertEqual(sum(isinstance(m, nn.LayerNorm) for m in ActorCritic(layer_norm=True).modules()), 2)
        pqn_optimizer = create_optimizer(MLP().parameters(), PQNConfig())
        self.assertEqual(actual.adam_eps, pqn_optimizer.param_groups[0]["eps"])
        self.assertEqual(actual.network_architecture, "shared")

    def test_legacy_separate_model_matches_cleanrl_and_loads(self):
        namespace, _ = reference_objects()
        fake_env = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(3,)),
                                   single_action_space=SimpleNamespace(n=3))
        torch.manual_seed(9)
        reference = namespace["Agent"](fake_env)
        torch.manual_seed(9)
        actual = build_model(dict(algorithm="ppo", hidden_size=64, layer_norm=False))
        self.assertIsInstance(actual, SeparateActorCritic)
        self.assertEqual(list(reference.state_dict()), list(actual.state_dict()))
        for name, value in actual.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
        obs = torch.randn(32, 3)
        torch.manual_seed(7)
        expected = reference.get_action_and_value(obs)
        torch.manual_seed(7)
        output = actual.get_action_and_value(obs)
        for a, b in zip(output, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_shared_model_initialization_and_features_match_pqn(self):
        for layer_norm in (False, True):
            with self.subTest(layer_norm=layer_norm):
                torch.manual_seed(9)
                pqn = MLP(256, layer_norm)
                torch.manual_seed(9)
                actual = ActorCritic(256, layer_norm)
                for name, value in pqn.state_dict().items():
                    torch.testing.assert_close(value, actual.state_dict()[name], rtol=0, atol=0)
                obs = torch.randn(512, 3)
                torch.testing.assert_close(actual(obs), pqn(obs), rtol=0, atol=0)
                torch.testing.assert_close(actual.forward_features(obs), pqn.forward_features(obs), rtol=0, atol=0)
                torch.manual_seed(7)
                expected_action = Categorical(logits=pqn(obs)).sample()
                torch.manual_seed(7)
                action, _, _, value = actual.get_action_and_value(obs)
                torch.testing.assert_close(action, expected_action, rtol=0, atol=0)
                torch.testing.assert_close(value, actual.get_value(obs), rtol=0, atol=0)
                # Both losses must flow into the same hidden weights.
                actor_gradient = torch.autograd.grad(actual(obs).square().sum(), actual.linear[1].weight)[0]
                value_gradient = torch.autograd.grad(actual.get_value(obs).square().sum(), actual.linear[1].weight)[0]
                self.assertGreater(actor_gradient.abs().sum().item(), 0.)
                self.assertGreater(value_gradient.abs().sum().item(), 0.)
                pqn_metrics = measure_plasticity(pqn, obs, np.random.default_rng(6))
                ppo_metrics = measure_plasticity(actual, obs, np.random.default_rng(6))
                self.assertEqual(ppo_metrics["plasticity_sample_size"], 256)
                for name, expected in pqn_metrics.items():
                    if name not in ("plasticity_seconds", "weight_norm"):
                        self.assertEqual(ppo_metrics[name], expected, name)
                self.assertNotIn("effective_rank_actor", ppo_metrics)
                self.assertNotIn("effective_rank_critic", ppo_metrics)
                self.assertIn("weight_norm_value_head", ppo_metrics)

    def test_gae_matches_cleanrl_across_terminals(self):
        agent = PPOAgent(replace(PPOConfig(), num_envs=4, num_steps=5), "cpu")
        agent.rewards_buf.normal_()
        agent.values_buf.normal_()
        agent.terminated_buf[1, 0] = True
        agent.terminated_buf[4, 2] = True
        obs = torch.randn(4, 3)
        actual_advantages, actual_returns = agent.compute_returns(obs)
        namespace, tree = reference_objects()
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == "t")
        dones = torch.zeros_like(agent.rewards_buf)
        dones[1:] = agent.terminated_buf[:-1]
        namespace.update(args=agent.config, advantages=torch.zeros_like(agent.rewards_buf),
            lastgaelam=0, rewards=agent.rewards_buf, values=agent.values_buf, dones=dones,
            next_done=agent.terminated_buf[-1].float(), next_value=agent.model.get_value(obs).reshape(1, -1))
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(REFERENCE), "exec"), namespace)
        torch.testing.assert_close(actual_advantages, namespace["advantages"], rtol=0, atol=0)
        torch.testing.assert_close(actual_returns, namespace["advantages"]+agent.values_buf, rtol=0, atol=0)

    def test_truncation_bootstraps_final_state_and_stops_gae(self):
        config = replace(PPOConfig(), num_envs=2, num_steps=2, num_minibatches=1)
        agent = PPOAgent(config, "cpu")
        agent.model.get_value = lambda x: x[:, :1]
        agent.values_buf.fill_(10.)
        agent.record_outcomes(0, torch.tensor([1., 1.]), torch.tensor([False, True]),
            torch.tensor([True, False]), torch.tensor([[4., 0., 0.], [99., 0., 0.]]))
        agent.rewards_buf[1].fill_(100.)
        advantages, returns = agent.compute_returns(torch.tensor([[20., 0., 0.], [20., 0., 0.]]))
        torch.testing.assert_close(returns[0], torch.tensor([1.+.99*4., 1.]))
        torch.testing.assert_close(advantages[0], returns[0]-10.)

    def test_cpu_bootstrap_critic_pass_runs_only_with_truncation(self):
        config = replace(PPOConfig(), num_envs=2, num_steps=2, num_minibatches=1)
        agent = PPOAgent(config, "cpu")
        calls = []
        agent.model.get_value = lambda x: calls.append(len(x)) or x[:, :1]
        final = torch.tensor([[4., 0., 0.], [5., 0., 0.]])
        agent.record_outcomes(0, torch.ones(2), torch.zeros(2, dtype=torch.bool),
                              torch.zeros(2, dtype=torch.bool), final)
        self.assertEqual(calls, [])
        agent.record_outcomes(1, torch.ones(2), torch.zeros(2, dtype=torch.bool),
                              torch.tensor([False, True]), final)
        # Still one full-batch pass, so truncated rows keep the same values as before.
        self.assertEqual(calls, [2])
        torch.testing.assert_close(agent.trunc_bootstrap_values_buf[1], torch.tensor([4., 5.]))

    def test_gamma_lambda_one_uses_exact_episode_return_with_finite_timeout(self):
        config=replace(PPOConfig(),num_envs=2,num_steps=4,num_minibatches=1,gamma=1.,gae_lambda=1.)
        agent=PPOAgent(config,'cpu')
        agent.rewards_buf.copy_(torch.tensor([[.1,.2],[1.,-.1],[.3,-1.1],[.4,.5]]))
        agent.terminated_buf[1,0]=True
        # Finite-task timeout: native truncated, but learning terminated too.
        agent.terminated_buf[2,1]=True;agent.truncated_buf[2,1]=True
        agent.trunc_bootstrap_values_buf.fill_(1000.)
        agent.values_buf.fill_(7.)
        agent.model.get_value=lambda x: torch.full((2,1),99.)
        _,returns=agent.compute_returns(torch.zeros(2,3))
        torch.testing.assert_close(returns[:2,0],torch.tensor([1.1,1.]))
        torch.testing.assert_close(returns[:3,1],torch.tensor([-1.,-1.2,-1.1]))
        self.assertEqual(agent.rollout_terminal_coverage,5/8)
        # Completed returns are independent of critic/boundary bootstrap values.
        agent.values_buf.fill_(-12.)
        agent.model.get_value=lambda x: torch.full((2,1),31.)
        _,changed=agent.compute_returns(torch.zeros(2,3))
        torch.testing.assert_close(changed[:2,0],returns[:2,0])
        torch.testing.assert_close(changed[:3,1],returns[:3,1])
        self.assertNotEqual(changed[3,0],returns[3,0])
        # Critic cancellation cannot change a completed MC return target.
        agent.values_buf.fill_(1e6)
        _,large_baseline=agent.compute_returns(torch.zeros(2,3))
        torch.testing.assert_close(large_baseline[:2,0],returns[:2,0])
        torch.testing.assert_close(large_baseline[:3,1],returns[:3,1])

    def test_finite_horizon_099_never_bootstraps_reset_or_timeout_state(self):
        from envs.registry import resolve_config
        for task in ('run','humanoid+speed'):
            with self.subTest(task=task):
                env=resolve_config('qwop',task=task)
                config=replace(PPOConfig(),num_envs=1,num_steps=2,num_minibatches=1,
                               gamma=.99,gae_lambda=.95)
                agent=PPOAgent(config,'cpu')
                agent.model.get_value=lambda x:x[:,:1]
                agent.values_buf.fill_(10.)
                native_timeout=torch.tensor([True])
                learning_terminal=env.learning_terminated(torch.tensor([False]),native_timeout)
                agent.record_outcomes(0,torch.tensor([1.]),learning_terminal,native_timeout,
                                      torch.tensor([[4.,0.,0.]]))
                agent.rewards_buf[1].fill_(100.)
                _,returns=agent.compute_returns(torch.tensor([[20.,0.,0.]]))
                torch.testing.assert_close(returns[0],torch.tensor([1.]))
                # Neither a huge terminal critic nor rewards after autoreset can leak back.
                agent.trunc_bootstrap_values_buf[0].fill_(1e6)
                agent.rewards_buf[1].fill_(1e6)
                _,changed=agent.compute_returns(torch.tensor([[1e6,0.,0.]]))
                torch.testing.assert_close(changed[0],torch.tensor([1.]))

    def test_rollout_optimizer_updates_match_original_cleanrl_loop(self):
        config = replace(PPOConfig(), num_steps=4, update_epochs=2)
        agent = PPOAgent(config, "cpu")
        agent.obs_buf.normal_()
        with torch.no_grad():
            obs = agent.obs_buf.reshape(-1, 3)
            actions, logprob, _, values = agent.model.get_action_and_value(obs)
            agent.actions_buf.copy_(actions.reshape(4, 4))
            agent.logprobs_buf.copy_(logprob.reshape(4, 4))
            agent.values_buf.copy_(values.reshape(4, 4))
        advantages, returns = torch.randn(4, 4), torch.randn(4, 4)
        namespace, tree = reference_objects()
        # Execute the original PPO update loop on our shared model/optimizer.
        # Architecture and optimizer intentionally follow PQN, not CleanRL's Agent.
        reference = copy.deepcopy(agent.model)
        optimizer = create_optimizer(reference.parameters(), config)
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == "epoch")
        namespace.update(args=SimpleNamespace(**config.to_dict(), batch_size=16, minibatch_size=4),
            agent=reference, optimizer=optimizer, b_inds=np.arange(16), clipfracs=[],
            b_obs=obs, b_actions=actions, b_logprobs=logprob, b_values=values.flatten(),
            b_advantages=advantages.flatten(), b_returns=returns.flatten())
        np.random.seed(77)
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(REFERENCE), "exec"), namespace)
        np.random.seed(77)
        agent.learn((advantages, returns))
        for name, parameter in agent.model.state_dict().items():
            torch.testing.assert_close(parameter, reference.state_dict()[name], rtol=0, atol=0)

    def test_clipped_objectives_and_kl_early_stop(self):
        config = replace(PPOConfig(), norm_adv=False)
        ratio = torch.tensor([1.5, .5])
        result = clipped_losses(ratio.log(), torch.zeros(2), torch.tensor([.4, .6]),
            torch.tensor([[2.], [-2.]]), torch.zeros(2), torch.tensor([1., -1.]), torch.ones(2), config)
        self.assertAlmostEqual(result[1].item(), -.2, places=6)
        self.assertAlmostEqual(result[2].item(), 2.5, places=6)
        self.assertEqual(result[6].item(), 1.)
        agent = PPOAgent(replace(PPOConfig(), num_steps=2, target_kl=1e-6), "cpu")
        agent.obs_buf.normal_()
        agent.logprobs_buf.fill_(100.)
        agent.learn((torch.randn(2, 4), torch.randn(2, 4)))
        self.assertEqual(agent.last_learning_metrics["ppo_update_epochs"], 1)
        self.assertEqual(agent.last_learning_metrics["ppo_optimizer_steps"], 4)

    def check_updates_and_diagnostics(self, device):
        for optimizer in ("adam", "adamw", "kron"):
            with self.subTest(device=device, optimizer=optimizer):
                config = replace(PPOConfig(), optimizer=optimizer, weight_decay=.01,
                    sigreg_lambda=.1, hidden_size=8, num_steps=4, num_minibatches=2, update_epochs=1)
                agent = PPOAgent(config, device)
                before = {name: value.clone() for name, value in agent.model.state_dict().items()}
                for step in range(4):
                    agent.act(step, torch.randn(4, 3, device=device))
                    agent.record_outcomes(step, torch.randn(4, device=device),
                        torch.zeros(4, dtype=torch.bool, device=device),
                        torch.zeros(4, dtype=torch.bool, device=device), None)
                with contextlib.redirect_stdout(io.StringIO()):
                    agent.learn(agent.compute_returns(torch.randn(4, 3, device=device)))
                for branch in ("linear", "final", "value_head"):
                    self.assertTrue(any(not torch.equal(before[name], value)
                        for name, value in agent.model.state_dict().items() if name.startswith(branch)))
                self.assertTrue(all(torch.isfinite(p).all() for p in agent.model.parameters()))
                metrics = agent.last_learning_metrics
                self.assertAlmostEqual(metrics["total_loss"], metrics["policy_loss"]
                    -.01*metrics["policy_entropy"] + .5*metrics["value_loss"]
                    + metrics["sigreg_weighted_loss"], places=5)
                rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
                diagnostics = measure_plasticity(agent.model, agent.obs_buf, np.random.default_rng(4))
                self.assertEqual(diagnostics["plasticity_sample_size"], 16)
                self.assertNotIn("effective_rank_actor", diagnostics)
                self.assertNotIn("effective_rank_critic", diagnostics)
                self.assertTrue(all(key in metrics for key in ("policy_loss", "value_loss", "policy_entropy", "approx_kl", "clip_fraction", "explained_variance")))
                self.assertTrue(all(key in diagnostics for key in ("effective_rank", "dormant_neuron_ratio", "average_unit_sign_entropy", "weight_norm_final", "weight_norm_value_head")))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                if cuda_rng is not None:
                    self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
                self.assertTrue(all(not m._forward_hooks for m in agent.model.modules()))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)/"test.pt"
                    env = EnvConfig(.01, -1., "divide_100", "float64", None, 5, 1)
                    save_checkpoint(path, agent, config, env, 16, 1, {})
                    saved = torch.load(path, map_location="cpu", weights_only=False)
                    restored = build_model(saved["config"])
                    restored.load_state_dict(saved["model_state_dict"])
                    torch.testing.assert_close(restored(torch.ones(2, 3)), agent.model.cpu()(torch.ones(2, 3)))

    def test_cpu_all_optimizers_sigreg_and_checkpoint(self):
        self.check_updates_and_diagnostics("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_all_optimizers_sigreg_and_checkpoint(self):
        self.check_updates_and_diagnostics("cuda")

    def test_old_checkpoint_model_defaults_to_pqn(self):
        self.assertIsInstance(build_model(dict(hidden_size=16, layer_norm=True)), MLP)

    def test_optional_layernorm_representations_and_diagnostic_tags(self):
        model = ActorCritic(hidden_size=8, layer_norm=True)
        obs = torch.randn(16, 3)
        actions = torch.randint(0, 3, (16,))
        _, logprob, entropy, value = model.get_action_and_value(obs, actions)
        actual_logprob, actual_entropy, actual_value, representations = model.get_action_value_and_representations(obs, actions)
        for actual, expected in ((actual_logprob, logprob), (actual_entropy, entropy), (actual_value, value)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(all((z < 0).any() for z in representations))
        self.assertEqual(len(representations), 1)
        torch.testing.assert_close(representations[0], model.forward_with_representation(obs)[1], rtol=0, atol=0)
        model.value_head.eval()
        modes = [m.training for m in model.modules()]
        metrics = measure_plasticity(model, obs, np.random.default_rng(2))
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertTrue(all(key in metrics for key in ("effective_rank", "dormant_neuron_ratio", "average_unit_sign_entropy")))
        self.assertIn("weight_norm_linear_1", metrics)
        self.assertIn("weight_norm_final", metrics)
        self.assertIn("weight_norm_value_head", metrics)
        self.assertNotIn("weight_norm_linear_2", metrics)
        self.assertNotIn("weight_norm_linear_5", metrics)

    def test_invalid_config(self):
        for arguments in (dict(num_envs=0), dict(num_steps=0), dict(clip_coef=0),
                          dict(gae_lambda=2), dict(target_kl=-1), dict(ent_coef=float("nan")),
                          dict(num_envs=1, num_steps=1, num_minibatches=1),
                          dict(network_architecture="separate")):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                replace(PPOConfig(), **arguments).validate()

    def test_common_runner_logs_without_training_updates(self):
        import json
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        config = replace(PPOConfig(), num_envs=2, num_steps=2, num_minibatches=1,
                         hidden_size=8, eval_interval=1, plasticity_interval=1)
        env = EnvConfig(.01, -1., "divide_100", "float64", 2, 3, 1)
        console = io.StringIO()

        def no_learning(agent, targets):
            # The startup report must be emitted before the first update.
            self.assertIn("PPO MODEL", console.getvalue())
            self.assertIn("HYPERPARAMETERS / RUN SETTINGS", console.getvalue())
            agent.last_learning_metrics = dict(policy_loss=0., value_loss=0.,
                policy_entropy=1., approx_kl=0., clip_fraction=0., total_loss=0.)
            return 0., 0.

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(PPOAgent, "learn", no_learning), \
             contextlib.redirect_stdout(console):
            output = Path(directory)/"runner"
            status = train(config, env, 8, output, "calibration", "cpu")
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["global_step"], 8)
            metadata = json.loads((output/"config.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["algorithm"], "ppo")
            self.assertEqual(metadata["optimizer_info"]["adam_eps"], 1e-8)
            self.assertEqual(metadata["config"]["network_architecture"], "shared")
            summary = (output/"startup_summary.txt").read_text(encoding="utf-8")
            self.assertIn(summary, console.getvalue())
            self.assertIn("[Linear 3 -> 8]", summary)
            self.assertIn("[Actor: Linear 8 -> 3]", summary)
            self.assertIn("[Critic: Linear 8 -> 1]", summary)
            self.assertNotIn("[LayerNorm", summary)
            self.assertFalse(list(output.glob("*.csv")))
            events = EventAccumulator(str(output/"tensorboard")).Reload()
            self.assertEqual(len(events.Tensors("run/summary/text_summary")), 1)
            for key in ("policy_loss", "policy_entropy", "effective_rank",
                        "dormant_neuron_ratio", "average_unit_sign_entropy",
                        "weight_norm_actor", "weight_norm_critic"):
                self.assertEqual(len(events.Scalars(TRAIN_TAGS[key])), 2)
            self.assertNotIn("train/epsilon", events.Tags()["scalars"])
            self.assertNotIn("train/mean_q", events.Tags()["scalars"])
            self.assertEqual(len(events.Scalars("train/learning_rate")), 2)
            for scalar in events.Scalars("train/learning_rate"):
                self.assertAlmostEqual(scalar.value, 2.5e-4, places=9)
            checkpoint = torch.load(output/"final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["algorithm"], "ppo")


if __name__ == "__main__":
    unittest.main()
