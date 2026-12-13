
from runtime.paths import PROJECT_ROOT, resource_path
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from models.heads import ActorCritic
from experiments.qwop.html.transfer import actor_digest, fit_value_head, completed_source, initialize_model, td_statistics, validate_value_reuse
from configs.schema import PPOConfig, EnvConfig
from algorithms.ppo import PPOAgent
from envs.qwop.html.env import BEST_CRITERION


class TransferTests(unittest.TestCase):
    def test_learned_critic_reuse_requires_identical_value_objective(self):
        env=EnvConfig(**json.loads((resource_path('RL/qwop_completion_time_env.json')).read_text()))
        source=dict(env_config=env.to_dict(),config=dict(gamma=1.))
        validate_value_reuse(source,env)
        source['config']['gamma']=.99
        with self.assertRaisesRegex(ValueError,'identical'):validate_value_reuse(source,env)
        source['config']['gamma']=1.;source['env_config']['qwop_potential_scale']=.2
        with self.assertRaisesRegex(ValueError,'identical'):validate_value_reuse(source,env)

    def test_td_diagnostic_ignores_terminal_next_value_and_training_episodes(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=3)
        model.get_value=lambda x:x[:,:1]
        states=torch.tensor([[100.,0.,0.],[.7,0.,0.],[-.2,0.,0.]])
        following=torch.tensor([[10000.,0.,0.],[.5,0.,0.],[5000.,0.,0.]])
        report=td_statistics(model,states,following,torch.tensor([100.,.3,-1.]),
                             torch.tensor([False,False,True]),torch.tensor([0,24,25]))
        self.assertAlmostEqual(report['heldout_td_mean'],-.35,places=6)
        self.assertAlmostEqual(report['heldout_td_rms'],(.325)**.5,places=6)
        self.assertAlmostEqual(report['heldout_td_max_abs'],.8,places=6)

    def test_value_fit_changes_only_critic_and_uses_heldout_episodes(self):
        torch.set_num_threads(1);torch.manual_seed(2)
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=3)
        states=torch.randn(128,3)
        with torch.no_grad():
            target=.15*model.forward_features(states).sum(dim=1)+.3
            logits=model(states).clone();digest=actor_digest(model.state_dict())
        ids=torch.arange(128)%32
        report=fit_value_head(model,states,target,ids,ridge=1e-5)
        self.assertEqual(report['train_samples'],96);self.assertEqual(report['heldout_samples'],32)
        self.assertLess(report['heldout_mse_after'],report['heldout_mse_before'])
        self.assertLess(report['heldout_mse_after'],1e-4)
        self.assertEqual(actor_digest(model.state_dict()),digest)
        torch.testing.assert_close(model(states),logits,rtol=0,atol=0)

    def test_invalid_or_unbounded_value_data_does_not_modify_actor(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=3)
        states=torch.zeros(32,3);ids=torch.arange(32)
        before=actor_digest(model.state_dict())
        for targets in [torch.ones(32)*3,torch.ones(32)*float('nan')]:
            with self.assertRaises(ValueError):fit_value_head(model,states,targets,ids)
        self.assertEqual(actor_digest(model.state_dict()),before)

    def test_interrupted_source_is_rejected_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'results.json').write_text(json.dumps(dict(state='failed',global_step=10,total_timesteps=20)))
            with mock.patch('experiments.qwop.html.transfer.torch.load') as load:
                with self.assertRaisesRegex(ValueError,'never interrupted'):completed_source(root/'interrupted.pt')
                with self.assertRaisesRegex(ValueError,'did not complete'):completed_source(root/'best.pt')
                load.assert_not_called()

    def test_initializer_serialization_preserves_actor_and_keeps_optimizer_fresh(self):
        config=PPOConfig(hidden_size=8,observation_dim=3,action_dim=3,
                         num_envs=2,num_steps=2,num_minibatches=2)
        source_model=PPOAgent(config,'cpu').model
        states=torch.randn(16,3)
        original_logits=source_model(states).detach().clone()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'best.pt';initializer=root/'initializer.pt'
            (root/'results.json').write_text(json.dumps(dict(state='completed',global_step=4,total_timesteps=4)))
            torch.save(dict(algorithm='ppo',config=config.to_dict(),env_config=dict(game='qwop'),
                model_state_dict=source_model.state_dict(),
                eval=dict(best_criterion=BEST_CRITERION,clear_rate=1.,terminated=True,
                          truncated=False,finish_time_seconds=95.43)),source)
            with torch.no_grad():source_model.value_head.bias.fill_(.25)
            artifact=dict(model_state_dict=source_model.state_dict(),provenance=dict(
                completed_best=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            torch.save(artifact,initializer)
            agent=PPOAgent(config,'cpu')
            provenance=initialize_model(agent,initializer)
            torch.testing.assert_close(agent.model(states),original_logits,rtol=0,atol=0)
            self.assertEqual(len(agent.optimizer.state),0)
            self.assertEqual(agent.model.value_head.bias.item(),.25)
            self.assertEqual(provenance['initializer_sha256'],hashlib.sha256(initializer.read_bytes()).hexdigest())
            artifact['provenance']['kind']='completed_policy_model_transfer_same_objective'
            torch.save(artifact,initializer)
            with self.assertRaisesRegex(ValueError,'entire completed model'):initialize_model(PPOAgent(config,'cpu'),initializer)
            artifact['provenance'].pop('kind')
            artifact['model_state_dict']['value_head.bias'].fill_(float('nan'))
            torch.save(artifact,initializer)
            with self.assertRaisesRegex(ValueError,'nonfinite'):initialize_model(PPOAgent(config,'cpu'),initializer)
            artifact['model_state_dict']['value_head.bias'].fill_(.25)
            artifact['model_state_dict']['final.bias'].add_(1.)
            torch.save(artifact,initializer)
            with self.assertRaisesRegex(ValueError,'actor differs'):initialize_model(PPOAgent(config,'cpu'),initializer)
